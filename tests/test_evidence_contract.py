from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from safetyresearch.agents import Extractor, Reporter, Verifier
from safetyresearch.config import Settings
from safetyresearch.evaluation.retrieval import fuse
from safetyresearch.evaluation.retrieval import run as retrieval_run
from safetyresearch.evaluation.runner import evaluate
from safetyresearch.evaluation.verification import run
from safetyresearch.llm import BudgetExceeded, LLMClient
from safetyresearch.models import (
    Claim,
    ClaimStatus,
    Evidence,
    Phase,
    ResearchRequest,
    RunState,
    SourceType,
)
from safetyresearch.orchestrator import Orchestrator

TEXT = "演示流程应当记录批次，示例编号为 123。"


def evidence():
    return Evidence(
        id="E1",
        doc_id="D1",
        source_type=SourceType.DOC,
        title="示例",
        citation="DOC:DEMO:1",
        text="提示。  " + TEXT,
    )


def test_labelled_replay():
    result = run()
    assert result["invalid"] >= 21
    assert result["false_accepts"] == 0
    assert all(row["accepted"] for row in result["cases"] if row["expected"])


@pytest.mark.parametrize("ids", [[], ["E1", "E2"], ["E2"]])
def test_unseen_references_survive_extraction_and_remain_invalid(ids):
    settings = Settings(offline=True)
    state = RunState(question="演示流程", evidence=[evidence()])
    payload = {"claims": [{"text": TEXT, "evidence_ids": ids}]}
    llm = SimpleNamespace(complete_json=lambda *a, **kw: payload)
    state.claims, _ = Extractor(settings, llm)._llm_extract(state)
    assert state.claims[0].evidence_ids == ids
    # A later retrieval can happen to allocate the ID originally invented by the model.
    state.evidence.append(evidence().model_copy(update={"id": "E2"}))
    check = Verifier(settings, llm).verify(state)[0]
    assert not check.rule_results["citation_exists"]
    assert check.status == ClaimStatus.UNSUPPORTED


def test_offsets_and_summary_selection():
    settings = Settings(offline=True)
    state = RunState(question="演示流程", evidence=[evidence()])
    state.claims = [Claim(id="C1", text=TEXT, evidence_ids=["E1"])]
    llm = SimpleNamespace(
        available=True, complete_json=lambda *a, **kw: {"claim_ids": ["C1"], "text": "伪造摘要"}
    )
    state.verifications = Verifier(settings, llm).verify(state)
    span = state.verifications[0].spans[0]
    assert state.evidence_map()[span.evidence_id].text[span.start : span.end] == TEXT[:-1]
    reporter = Reporter(settings, llm)
    for ids in (["C1"], ["C404"]):
        llm.complete_json = lambda *a, **kw: {"claim_ids": ids, "text": "伪造摘要"}
        report = reporter.build(state)
        assert TEXT + "（引用：DOC:DEMO:1）" in report.markdown
        assert "伪造摘要" not in report.markdown


def test_matching_prohibitions_do_not_conflict():
    claims = [Claim(id=str(i), text="不应删除演示记录") for i in range(2)]
    assert not Verifier.detect_contradictions(claims)


@pytest.mark.parametrize("rounds", [0, 1])
def test_replan_repairs_ids_only_when_enabled(tmp_path, rounds):
    engine = Orchestrator(Settings(offline=True, db_path=tmp_path / "demo.db"))

    def extract(state):
        ids = [state.evidence[0].id] if state.replan_count else ["missing"]
        return [Claim(id="C1", text=TEXT, evidence_ids=ids, round=state.replan_count)], []

    engine.extractor.extract = extract
    engine.retriever.retrieve = lambda *a: [evidence()]
    request = ResearchRequest(question="演示流程", max_replans=rounds)
    state = engine.run(request)
    assert state.phase == Phase.DONE
    assert state.replan_count == rounds
    assert len(state.supported_claims) == rounds
    assert len(state.claims) == 1
    assert bool(state.report.citations) == bool(rounds)
    assert engine.store.load(state.run_id).max_replans == rounds


def test_negative_limit_rejected():
    with pytest.raises(ValidationError):
        ResearchRequest(question="演示流程", max_replans=-1)


def test_budget_across_runs_approval_and_restart(tmp_path):
    settings = Settings(
        offline=True,
        db_path=tmp_path / "demo.db",
        max_llm_calls=1,
        run_token_budget=40,
        require_approval=True,
    )
    engine = Orchestrator(settings)
    original = engine.planner.plan

    def plan(state):
        engine.llm.check_budget()
        engine.llm._record_usage(SimpleNamespace(prompt_tokens=15, completion_tokens=25))
        return original(state)

    engine.planner.plan = plan
    for _ in range(2):
        state = engine.run(ResearchRequest(question="演示流程"))
        assert state.phase == Phase.AWAITING_APPROVAL and state.usage["calls"] == 1
    settings.max_llm_calls = 12
    settings.run_token_budget = 1000
    restarted = Orchestrator(settings)
    done = restarted.approve(state.run_id)
    assert done.phase == Phase.DONE
    assert done.usage == state.usage
    with pytest.raises(BudgetExceeded):
        restarted.llm.check_budget()
    restarted.llm.set_run_budget(max_tokens=done.run_token_budget, prior=done.usage)
    with pytest.raises(BudgetExceeded):
        restarted.llm.check_budget()


def test_single_mode_accounts_for_cost(tmp_path, monkeypatch):
    def complete(self, *args, **kwargs):
        self._record_usage(SimpleNamespace(prompt_tokens=100, completion_tokens=50))
        return "模拟响应"

    monkeypatch.setattr(LLMClient, "available", property(lambda self: True))
    monkeypatch.setattr(LLMClient, "complete", complete)
    settings = Settings(
        offline=True, db_path=tmp_path / "demo.db", price_input_per_1k=1, price_output_per_1k=2
    )
    result = evaluate(settings, limit=2, mode="single", output_dir=tmp_path)
    assert all(row["tokens"] == 150 and row["cost"] == 0.2 for row in result["scenarios"])


def test_retrieval_budget_and_fusion():
    assert fuse([["a", "b", "b"], ["a", "c"]], limit=2) == ["a", "b"]
    result = retrieval_run()
    assert set(result["summary"]) == {"direct", "planned", "mixed"}
    for row in result["rows"]:
        assert sum(t["slots"] for t in row["trace"]) == 16
        assert len(row["ranked"]) == len(set(row["ranked"])) <= 5
        assert row["pool_recall"] >= row["citation_recall"]


def test_comma_in_quantity_is_not_a_clause_boundary():
    settings = Settings(offline=True)
    doc = evidence().model_copy(update={"text": "示例批次数为 1,000。"})
    claim = Claim(id="C1", text="示例批次数为 1", evidence_ids=["E1"])
    check = Verifier(settings, LLMClient(settings)).verify_claim(claim, {"E1": doc}, "通用")
    assert check.status == ClaimStatus.UNSUPPORTED


def test_extra_equivalence_pairs():
    from safetyresearch.config import PROJECT_ROOT

    result = run(PROJECT_ROOT / "data/eval/equivalence.jsonl")
    assert result["false_accepts"] == result["false_rejects"] == 0


def test_report_quotes_source_after_conversion():
    settings = Settings(offline=True)
    llm = LLMClient(settings)
    doc = evidence().model_copy(update={"text": "单独说明。样件厚度为 10 毫米。"})
    claim = Claim(id="C1", text="样件厚度为1厘米。", evidence_ids=["E1"])
    state = RunState(question="样件厚度", evidence=[doc], claims=[claim])
    state.verifications = Verifier(settings, llm).verify(state)
    span = state.verifications[0].spans[0]
    assert span.method == "length" and doc.text[span.start : span.end] == "样件厚度为 10 毫米"
    report = Reporter(settings, llm).build(state)
    assert "样件厚度为 10 毫米" in report.markdown
    assert "样件厚度为1厘米" not in report.markdown
    assert state.claims[0].text == claim.text
