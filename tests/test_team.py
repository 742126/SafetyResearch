"""Integrated team regression: evidence limits, recovery, calendar and generation isolation."""

import json

import pytest

from safetyresearch.agents import team
from safetyresearch.api import AssistantRequest, _summary
from safetyresearch.config import PROJECT_ROOT, Settings
from safetyresearch.knowledge import generation, official
from safetyresearch.knowledge.library import library
from safetyresearch.models import ClaimStatus, RunState
from safetyresearch.orchestrator import Orchestrator

CASES = [
    json.loads(x)
    for x in (PROJECT_ROOT / "data/eval/team.jsonl").read_text(encoding="utf8").splitlines()
]
DUST = "粉尘涉爆车间的专项检查表，请列出法规、标准和案例"
STOCK = "某化工企业准备开展一次危险化学品仓库专项安全检查，请结合相关法律法规、国家标准、历史事故案例，分析主要风险、检查重点，并形成一份有依据的安全检查表。"


def lookup(tmp_path, q=STOCK, industry="化工", day="2026-12-01", budget=1, limit=4):
    engine = Orchestrator(
        Settings(offline=True, db_path=tmp_path / "check.db", retrieve_top_k=limit)
    )
    req = AssistantRequest(question=q, industry=industry, as_of=day).research()
    req.retrieval_mode = "bm25"
    req.max_replans = budget
    state = engine.run(req)
    assert state.phase.value == "DONE", state.errors
    return state


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_targets_and_guards(case):
    s = RunState.new(
        AssistantRequest(
            question=case["question"], industry=case["industry"], as_of=case["as_of"]
        ).research()
    )
    s.retrieval_mode = "bm25"

    def trace(*_):
        pass

    qs = official.plan(s, trace)
    if case["group"] == "guard":
        assert s.abstention and not s.team
        return
    assert bool(s.team) == (case["group"] == "complex")
    items = (team.collect if s.team else official.retrieve)(s, qs, 4, trace)
    assert len(items) <= 4
    found = {
        official.contents()[e.doc_id, e.section]["n"]
        for e in items
        if e.title.endswith(case["title"])
    }
    assert set(case["targets"]) <= found


def test_reviewer_real_followup(tmp_path):
    direct = lookup(tmp_path, DUST, "工贸", budget=0)
    result = lookup(tmp_path, DUST, "工贸")
    assert direct.team.initial == result.team.initial
    assert len(direct.report.citations) < len(result.report.citations) == 4
    assert not direct.team.followups and result.replan_count == 1
    assert {p.label for p in result.team.points if p.source == "followup"} == set(
        result.team.followups
    )
    assert all(p.citation in result.report.citations for p in result.team.points)
    assert "分项核查" in result.report.markdown
    assert len(result.team.case_titles) == 1 and len(result.field_clues) == 1
    assert RunState.model_validate_json(result.model_dump_json()).team == result.team


def test_warehouse_supplements_not_claims(tmp_path):
    state = lookup(tmp_path)
    assert state.team.checklist and state.team.reviewed
    assert state.team.case_titles and "瑞海" in state.team.case_titles[0]
    assert all(c.startswith("LAW:") for c in state.report.citations)
    assert len(state.team.points) == 3
    if library().files.entries:
        assert state.team.pdf_hash and state.team.points[1].pdf_page == 6
        assert _summary(state)["team"]["pdf_hash"] == state.team.pdf_hash


def test_old_date_filters_supplements(tmp_path):
    s = lookup(tmp_path, DUST, "工贸", "2025-01-01")
    assert s.team and not s.team.case_titles
    assert not any(r.kind == "事故案例" for r in s.references)
    s = lookup(tmp_path, "工贸企业有限空间专项检查表", "工贸", "2025-01-01")
    assert s.team and not s.team.pdf_id and not any(p.pdf_page for p in s.team.points)


def test_missing_and_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(team.LawResearcher, "initial", lambda *_: [])
    missing = lookup(tmp_path, limit=1)
    assert len(missing.report.citations) == 1 and len(missing.team.followups) == 1
    assert any(p.source == "budget" for p in missing.team.points)
    generation.synthesize(missing, None, lambda *_: None)
    assert missing.generation_status == "rejected"
    missing.verifications[0].status = ClaimStatus.UNSUPPORTED
    team.finalize(missing, lambda *_: None)
    assert not any(p.citation for p in missing.team.points)


def test_no_model_exposure(tmp_path):
    s = lookup(tmp_path)

    class Stub:
        available = True

        def complete_json(self, system, user, **kw):
            payload = json.loads(user)
            assert set(payload) == {"question", "as_of", "articles"}
            assert all("危险化学品安全法" in a["title"] for a in payload["articles"])
            assert "瑞海" not in user and "GB 15603" not in user
            return {"points": []}

    generation.synthesize(s, Stub(), lambda *_: None)
    assert s.generation_status == "rejected"


@pytest.mark.parametrize(
    "q",
    [
        "安全生产法第21条",
        "危险化学品仓库的防火要求",
        "危化品存储违规怎么处罚",
        "危险化学品安全法第42条",
        "危险化学品储存和运输",
        "危化品仓库的入库和安全评价要求能否放行",
        "化工企业有限空间监护和培训",
        "GB 15603-2022 危化品仓库检查表",
    ],
)
def test_no_team_for_direct_or_restricted(q):
    s = RunState.new(AssistantRequest(question=q).research())
    official.plan(s, lambda *_: None)
    assert not s.team


def test_limit_and_gaps_survive_in_summary(tmp_path):
    s = lookup(tmp_path, "危化品仓库的出入库、标志、报警、专库和安全评价怎么查？", limit=4)
    assert len(s.team.points) == 5
    assert len(s.report.citations) == 4
    assert sum(p.source == "budget" for p in s.team.points) == 1
    assert any("预算" in g for g in _summary(s)["team"]["gaps"])
    assert not all(p.citation for p in s.team.points)
    assert "缺少已核验依据" in s.report.markdown


def test_reviewer_rejects_real_but_unrelated_article(tmp_path):
    s = lookup(tmp_path)
    first, second = s.team.points[:2]
    first.citation = second.citation
    team.finalize(s, lambda *_: None)
    assert not first.citation and first.source == "rejected"
    assert second.citation in s.report.citations


def test_small_pool_skips_ranking(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("all candidate articles fit in the review budget")

    monkeypatch.setattr(official, "rank", unexpected)
    s = lookup(tmp_path)
    assert len(s.report.citations) == 3
    assert all(e.metadata["route"] == "专题全量核对" for e in s.evidence)
