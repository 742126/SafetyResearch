from pathlib import Path

from safetyresearch.config import PROJECT_ROOT, Settings
from safetyresearch.models import Phase, ResearchRequest
from safetyresearch.orchestrator import Orchestrator


def settings_with_approval(tmp_path: Path) -> Settings:
    return Settings(
        offline=True,
        db_path=tmp_path / "approval.sqlite3",
        corpus_path=PROJECT_ROOT / "data" / "corpus",
        require_approval=True,
    )


def test_approval_required_and_approved(tmp_path):
    orchestrator = Orchestrator(settings_with_approval(tmp_path))
    state = orchestrator.run(
        ResearchRequest(question="受限空间作业有哪些安全要求？", industry="化工")
    )
    assert state.phase == Phase.AWAITING_APPROVAL
    assert state.report is not None
    assert state.report.markdown

    # 等待审批期间 resume 不会越过审批节点
    assert orchestrator.resume(state.run_id).phase == Phase.AWAITING_APPROVAL

    approved = orchestrator.approve(state.run_id, approved=True, note="内容符合预期")
    assert approved.phase == Phase.DONE
    assert approved.approved is True
    assert any("人工审批通过" in note for note in approved.review_notes)


def test_approval_rejected(tmp_path):
    orchestrator = Orchestrator(settings_with_approval(tmp_path))
    state = orchestrator.run(
        ResearchRequest(question="高处作业有哪些防护要求？", industry="建筑")
    )
    assert state.phase == Phase.AWAITING_APPROVAL

    rejected = orchestrator.approve(state.run_id, approved=False, note="引用不足")
    assert rejected.phase == Phase.FAILED
    assert rejected.approved is False
    assert any("人工审批未通过" in error for error in rejected.errors)


def test_approve_requires_waiting_state(tmp_path):
    orchestrator = Orchestrator(settings_with_approval(tmp_path))
    state = orchestrator.run(ResearchRequest(question="企业安全培训有哪些要求？"))
    orchestrator.approve(state.run_id, approved=True)

    import pytest

    with pytest.raises(ValueError):
        orchestrator.approve(state.run_id, approved=True)
