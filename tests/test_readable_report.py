import json

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import Settings
from safetyresearch.evaluation.brief import from_run
from safetyresearch.knowledge.official import reviewed_view
from safetyresearch.llm import LLMClient
from safetyresearch.models import RunState

POINTS = [
    {
        "ref": "S1",
        "brief": "生产经营单位应当分级管控风险。",
        "answer": "生产经营单位应按风险等级采取相应的管控措施。",
    },
    {"ref": "S2", "answer": "生产经营单位应当排查隐患。"},
]
OVERVIEW = "生产经营单位应按风险等级采取管控措施，同时排查隐患。"


def run_report(tmp_path, monkeypatch, flags, overview=OVERVIEW):
    calls = []

    def fake(self, system, user, **kw):
        calls.append(json.loads(user))
        return dict(overview=overview, points=POINTS) if len(calls) == 1 else dict(supported=flags)

    monkeypatch.setattr(LLMClient, "available", property(lambda self: True))
    monkeypatch.setattr(LLMClient, "complete_json", fake)
    with TestClient(create_app(Settings(offline=True, db_path=tmp_path / "r.db"))) as c:
        d = c.post("/assistant", json={"generate": True, "question": "安全生产法第41条解读"}).json()
        path = "/runs/" + d["run_id"]
        stream = c.get(path + "/stream").text
        summary = c.get(path + "/summary").json()
        assert len(calls) == 2
        assert summary["report_markdown"] == c.get(path + "/report").text
        assert (
            stream.index("generate.start")
            < stream.index("generate.review")
            < stream.index("run.finish")
        )
        assert overview not in stream
        state = RunState.model_validate(c.get(path).json())
        return state, summary, calls[-1]["items"]


def test_report_overview_and_readback(tmp_path, monkeypatch):
    state, summary, items = run_report(tmp_path, monkeypatch, [True] * 4)
    assert items[-1]["kind"] == "overview"
    assert [s["quote"] for s in items[-1]["sources"]] == [p.quote for p in state.generated_points]
    assert state.generated_overview == summary["generated_overview"] == OVERVIEW
    assert summary["report_markdown"].count(OVERVIEW) == 1
    assert any(f["text"] == OVERVIEW for f in from_run(state)["payload"]["fields"].values())
    state.generated_points[0].quote = "引用已改变"
    view = reviewed_view(state)
    assert not view.generated_overview and OVERVIEW not in view.report.markdown
    assert state.generated_overview == OVERVIEW


@pytest.mark.parametrize(
    "flags", [[True, True, True, False], [True, True, False, True], [True] * 3]
)
def test_partial_verdict_cannot_release_overview(tmp_path, monkeypatch, flags):
    state, summary, _ = run_report(tmp_path, monkeypatch, flags)
    assert OVERVIEW not in str(summary) + str(state)
    assert bool(state.generated_points) == (len(flags) == 4)


def test_unfounded_synthesis_is_filtered_before_review(tmp_path, monkeypatch):
    unsafe = "企业必须每年完成998次检查。"
    state, summary, items = run_report(tmp_path, monkeypatch, [True] * 3, unsafe)
    assert not state.generated_overview
    assert len(state.generated_points) == 2
    assert unsafe not in str(items) + str(summary) + str(state)
