"""Report contract for AI summaries, independent review and partial coverage."""

import json

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import Settings
from safetyresearch.llm import LLMClient
from safetyresearch.models import GeneratedPoint

POINT = {
    "ref": "S1",
    "answer": "生产经营单位应按风险等级采取相应的管控措施。",
    "brief": "生产经营单位应当分级管控风险。",
    "ask": "不同风险等级分别采取了哪些管控措施？",
}


def run(tmp_path, monkeypatch, flags, point=POINT):
    calls = []

    def fake(self, system, user, **kwargs):
        calls.append(json.loads(user))
        return {"points": [point]} if len(calls) == 1 else {"supported": flags}

    monkeypatch.setattr(LLMClient, "available", property(lambda self: True))
    monkeypatch.setattr(LLMClient, "complete_json", fake)
    with TestClient(create_app(Settings(offline=True, db_path=tmp_path / "db"))) as client:
        result = client.post(
            "/research",
            json={"question": "安全生产法第41条", "generate": True, "evidence_source": "official"},
        ).json()
        path = "/runs/" + result["run_id"]
        snapshot = client.get(path).json()
        assert result["report_markdown"] == client.get(path + "/report").text
        assert result["generated_points"] == snapshot["generated_points"]
        assert len(calls) == 2
        return result, calls[1]["items"], snapshot


def test_brief_is_evidence_bound(tmp_path, monkeypatch):
    result, reviews, _ = run(tmp_path, monkeypatch, [True] * 3)
    assert [r["kind"] for r in reviews] == ["answer", "brief", "ask"]
    (p,) = result["generated_points"]
    assert all(r["quote"] == p["quote"] for r in reviews)
    md = result["report_markdown"]
    assert md.index("简明回答") < md.index("分项解读") < md.index("现场待核实") < md.index("核验原文")
    assert all(POINT[k] in md for k in ("brief", "answer", "ask"))
    assert p["citation"] in result["citations"]
    legacy = GeneratedPoint.model_validate({k: v for k, v in p.items() if k not in ("brief", "ask")})
    assert not legacy.ask and not legacy.brief


@pytest.mark.parametrize("flags", [[False, True, True], [True], [True, True, "true"]])
def test_fail_closed(tmp_path, monkeypatch, flags):
    result, _, snapshot = run(tmp_path, monkeypatch, flags)
    assert result["generation_status"] == "rejected"
    assert not result["generated_points"] and result["citations"]
    assert POINT["brief"] not in str(snapshot) and POINT["ask"] not in str(snapshot)


def test_rejected_extras_are_removed(tmp_path, monkeypatch):
    result, _, snapshot = run(tmp_path, monkeypatch, [True, False, False])
    assert POINT["answer"] in result["report_markdown"]
    assert POINT["brief"] not in str(snapshot) and POINT["ask"] not in str(snapshot)
    assert "现场待核实" not in result["report_markdown"]


def test_unsafe_extras_never_reach_reviewer(tmp_path, monkeypatch):
    point = dict(POINT, brief="现在可以进入作业现场。", ask="是否已经落实998次检查？")
    result, reviews, snapshot = run(tmp_path, monkeypatch, [True], point)
    assert len(reviews) == 1 and result["generation_status"] == "generated"
    assert len(result["generation_filters"]) == 2
    for field in ("ask", "brief"):
        assert point[field] not in str(snapshot) + str(reviews)


def test_keep_action_qualifier():
    from safetyresearch.knowledge.generation import check_draft

    quote = "监护人员应当全程进行监护，与作业人员保持实时联络，不得离开作业现场或者进入有限空间参与作业。"
    assert check_draft(quote, "监护人员应全程监护、与作业人员保持实时联络，不得离开现场或进入有限空间。")
    assert not check_draft(quote, "监护人员不得离开现场或进入有限空间参与作业。")


def test_read_time_review_keeps_original(tmp_path, monkeypatch):
    from safetyresearch.knowledge.official import reviewed_view
    from safetyresearch.models import RunState

    _, _, snapshot = run(tmp_path, monkeypatch, [True, True, True])
    state = RunState.model_validate(snapshot)
    point = state.generated_points[0]
    point.brief = "未经核实的998次作业。"
    state.report.markdown += point.brief
    public = reviewed_view(state)
    assert point.brief not in public.report.markdown
    assert not public.generated_points[0].brief
    assert public.generated_points[0].answer == point.answer
    assert point.brief in state.report.markdown
    assert public.report.generated_at == state.report.generated_at
    assert public.report.citations == state.report.citations


def test_prefer_clear_reviewed_short_version():
    from safetyresearch.knowledge.generation import concise

    point = GeneratedPoint(
        brief="台账需注明场所数量。",
        answer="应写清每个场所有多少个、在哪里。",
        evidence_id="E1", quote="原文", citation="X", start=0, end=2,
    )
    selected = concise(point)
    assert selected.answer == point.brief and not selected.brief
    assert concise(selected) == selected
    assert concise(point.model_copy(update={"brief": ""})).answer == point.answer
