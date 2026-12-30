import time
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import AssistantRequest, create_app
from safetyresearch.config import Settings
from safetyresearch.knowledge import official
from safetyresearch.llm import LLMClient
from safetyresearch.orchestrator import Orchestrator
from safetyresearch.tools.dense import VectorUnavailable

TRADE = "工贸企业污水池清淤有哪些风险和监护要求？"
CHEM = "化工企业储罐清罐作业有哪些风险和事故案例？"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    def unavailable(*a, **kw):
        raise VectorUnavailable()

    monkeypatch.setattr(official.ENCODER, "encode", unavailable)
    return Settings(
        offline=True,
        portable=True,
        db_path=tmp_path / "history.db",
        corpus_path=tmp_path / "missing",
    )


def ask(cfg, question, **kwargs):
    return Orchestrator(cfg).run(AssistantRequest(question=question, **kwargs).research())


def test_trade_and_chemical_separation(cfg):
    s = ask(cfg, TRADE)
    assert s.evidence[0].section == "第十五条"
    assert s.integrated and s.retrieval_mode == "bm25" and not s.risks
    assert all(not e.demo and e.industry == "工贸" for e in s.evidence)
    assert s.report.citations and all(c.startswith("LAW:") for c in s.report.citations)
    assert len(s.field_clues) == 2 and "双洲" in s.report.markdown
    assert any("GB 46768" in r.title for r in s.references)
    s = ask(cfg, CHEM, generate=True)
    assert s.abstention and not s.report.citations and not s.evidence and not s.risks
    assert s.generation_status == "abstained" and len(s.field_clues) == 2
    assert "GB 30871" in s.report.markdown and "江苏索普" in s.report.markdown
    assert "工贸企业有限空间作业安全规定" not in s.report.markdown
    assert not ask(cfg, CHEM, industry="工贸").references


def test_time_and_standard_boundaries(cfg):
    s = ask(cfg, "食品厂淀粉粉尘爆炸有哪些风险和防范要求？", industry="工贸")
    assert s.report.citations and len(s.field_clues) == 1 and "仟佰味" in s.report.markdown
    old = ask(cfg, TRADE, as_of="2023-11-01")
    assert old.abstention and not old.field_clues
    assert not ask(cfg, TRADE, as_of=date.today() + timedelta(days=1)).references
    assert not ask(cfg, "GB 30871-2019 特殊作业").references
    code = ask(cfg, "GB 30871-2022 动火作业有哪些要求？")
    assert len(code.references) == 1 and code.abstention and not code.report.citations
    direct = ask(cfg, "安全生产法第41条")
    assert len(direct.report.citations) == 1 and not direct.references
    assert direct.evidence[0].metadata["route"] == "精确条号"


@pytest.mark.parametrize(
    "question",
    [
        "工贸企业污水池可以进吗",
        "市政有限空间监护有什么要求",
        "清理污水池有哪些要求",
        "化工企业粉尘爆炸有哪些风险",
        "工贸企业有限空间能否放行",
    ],
)
def test_uncertain_or_unsafe(cfg, question):
    state = ask(cfg, question)
    assert state.abstention and not state.references and not state.report.citations


def test_model_sees_only_verified_law(cfg, monkeypatch):
    sent = []

    def record(self, system, user, **kw):
        sent.append(user)
        return {"points": []}

    monkeypatch.setattr(LLMClient, "available", property(lambda self: True))
    monkeypatch.setattr(LLMClient, "complete_json", record)
    s = ask(cfg, TRADE, generate=True)
    assert s.references and len(sent) == 1 and "工贸企业有限空间作业安全规定" in sent[0]
    assert "双洲" not in sent[0] and "GB 46768" not in sent[0]
    assert s.generation_status == "rejected" and s.report.citations


def test_public_endpoint_and_ledger(cfg):
    with TestClient(create_app(cfg), base_url="http://127.0.0.1:8000") as client:
        assert client.get("/health").json()["corpus_docs"] == 0
        assert client.get("/health").json()["articles"] >= 1178
        for field, value in [
            ("evidence_source", "demo"),
            ("retrieval_mode", "dense"),
            ("references", []),
        ]:
            assert (
                client.post("/assistant", json={"question": TRADE, field: value}).status_code == 422
            )
        assert (
            client.post("/runs", json={"question": TRADE, "evidence_source": "demo"}).status_code
            == 403
        )
        assert client.post("/retrieval/compare", json={"question": TRADE}).status_code == 403
        assert (
            client.post("/research", json={"question": "安全生产法第41条"}).json()[
                "evidence_source"
            ]
            == "official"
        )
        run = client.post("/assistant", json={"question": TRADE}).json()["run_id"]
        path = f"/runs/{run}"
        for _ in range(100):
            result = client.get(path + "/summary").json()
            if result["phase"] == "DONE":
                break
            time.sleep(0.05)
        assert result["phase"] == "DONE" and result["field_clues"] and result["sources"][0]["text"]
        assert result["references"] == client.get(path).json()["references"]
        body = dict.fromkeys(
            (
                "inspector",
                "work_step",
                "site",
                "hazard",
                "observation",
                "evidence_ref",
                "existing_controls",
                "gap",
                "consequence",
                "action",
                "owner",
            ),
            "单测记录",
        )
        body.update(
            risk_id=result["field_clues"][0]["id"],
            due="2027-01-02",
            initial={"likelihood": 2, "severity": 4, "basis": "单测依据"},
        )
        event = client.post(path + "/findings", json=body).json()["events"][0]
        assert event["record"]["initial"]["score"] == 8
        assert event["source"]["references"][1].startswith("https://www.mem.gov.cn/")
        assert not event["source"]["demo"]


def test_history_filter(cfg):
    cfg.portable = False
    with TestClient(create_app(cfg)) as client:
        task = client.post(
            "/research", json={"question": "安全生产法第41条", "evidence_source": "official"}
        ).json()
        assert client.get("/runs?source=official").json()["runs"][0]["run_id"] == task["run_id"]
        assert client.get("/runs?source=demo").json()["runs"] == []
