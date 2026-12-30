import json

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import Settings
from safetyresearch.llm import BudgetExceeded, LLMClient

QUESTION = {"question": "安全生产法第41条", "evidence_source": "official", "generate": True}
POINT = {"answer": "生产经营单位应按风险等级采取相应的管控措施。", "ref": "S1"}


def setup_client(tmp_path, monkeypatch, outputs):
    cfg = Settings(db_path=tmp_path / "test.db", offline=True)
    calls = []
    monkeypatch.setattr(LLMClient, "available", property(lambda self: True))

    def fake(self, system, user, **kw):
        calls.append(json.loads(user))
        out = outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(LLMClient, "complete_json", fake)
    return TestClient(create_app(cfg)), calls


def test_citations_are_local(tmp_path, monkeypatch):
    client, calls = setup_client(
        tmp_path,
        monkeypatch,
        [
            {"points": [POINT, dict(POINT, ref="S2", answer="生产经营单位应当排查隐患。")]},
            {"supported": [True, False]},
        ],
    )
    with client:
        data = client.post("/research", json=QUESTION).json()
        assert len(calls) == 2 and len(calls[0]["articles"]) == 1
        assert data["generation_status"] == "generated"
        (point,) = data["generated_points"]
        assert point["quote"] == calls[0]["articles"][0]["sentences"]["S1"]
        assert point["citation"] == data["citations"][0]
        state = client.get("/runs/" + data["run_id"]).json()
        assert state["evidence"][0]["text"][point["start"] : point["end"]] == point["quote"]
        assert point["answer"] in data["report_markdown"]
        assert state["generated_points"] == [point]


@pytest.mark.parametrize(
    "outputs,status",
    [
        ([{"points": [dict(POINT, ref="S999")]}], "rejected"),
        ([{"points": [dict(POINT, answer="每年必须培训99次")]}], "rejected"),
        ([{"points": [dict(POINT, answer="该企业可以进入作业现场")]}], "rejected"),
        ([{"points": [dict(POINT, quote="假原文")]}], "rejected"),
        ([{"points": [POINT]}, {"supported": ["false"]}], "rejected"),
        ([{"points": [POINT]}, {"supported": []}], "rejected"),
        ([{"points": [POINT]}, {"supported": [False]}], "rejected"),
        ([{"points": [POINT]}, BudgetExceeded("stop")], "budget"),
        ([RuntimeError("sensitive-body")], "error"),
    ],
)
def test_no_unchecked_output(tmp_path, monkeypatch, outputs, status):
    client, calls = setup_client(tmp_path, monkeypatch, outputs)
    count = len(outputs)
    with client:
        data = client.post("/research", json=QUESTION).json()
        assert len(calls) == count and data["generation_status"] == status
        assert data["citations"] and not data["generated_points"]
        assert "仅展示原文" in data["report_markdown"]
        assert POINT["answer"] not in str(data) and "sensitive-body" not in str(data)


def test_abstention_and_opt_in(tmp_path, monkeypatch):
    client, calls = setup_client(tmp_path, monkeypatch, [])
    with client:
        for req, status in [
            (dict(QUESTION, generate=False), "off"),
            (dict(QUESTION, question="有限空间是否可以进入"), "abstained"),
            (dict(QUESTION, question="GB 30871-2022 特殊作业"), "abstained"),
        ]:
            assert client.post("/research", json=req).json()["generation_status"] == status
        assert not calls


def test_offline_portable(tmp_path):
    with TestClient(
        create_app(Settings(offline=True, portable=True, db_path=tmp_path / "test.db")),
        base_url="http://127.0.0.1:8000",
    ) as client:
        assert client.get("/health").json()["offline"]
        assert client.post("/research", json=QUESTION).json()["generation_status"] == "offline"
        assert (
            client.post(
                "/research", json=QUESTION, headers={"origin": "https://example.org"}
            ).status_code
            == 403
        )
