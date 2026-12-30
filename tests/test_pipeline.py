from pathlib import Path

from safetyresearch.config import PROJECT_ROOT, Settings
from safetyresearch.models import ResearchRequest
from safetyresearch.orchestrator import Orchestrator
from safetyresearch.tools.bm25 import CorpusIndex

CORPUS = PROJECT_ROOT / "data" / "corpus"


def offline_settings(tmp_path: Path) -> Settings:
    return Settings(
        offline=True,
        db_path=tmp_path / "runs.sqlite3",
        corpus_path=CORPUS,
        max_replans=2,
    )


def test_corpus_index_and_search():
    index = CorpusIndex.from_dir(CORPUS)
    assert index.size >= 20
    hits = index.search("受限空间 气体检测 专人监护", top_k=5, industry="化工")
    assert hits
    assert any(hit.citation == "STD:DEMO-GB-30871:6.2" for hit in hits[:3])


def test_full_pipeline_offline(tmp_path):
    settings = offline_settings(tmp_path)
    orchestrator = Orchestrator(settings)
    state = orchestrator.run(
        ResearchRequest(
            question="化工企业储罐清罐受限空间作业有哪些安全与合规要求？",
            industry="化工",
        )
    )

    assert state.phase.value == "DONE", state.errors
    assert len(state.evidence) >= 8
    assert len(state.claims) >= 4
    assert len(state.supported_claims) >= 1
    assert state.risks, "应至少生成一个风险项"
    assert state.replan_count <= settings.max_replans

    report = state.report
    assert report is not None
    assert "DEMO" in report.markdown
    assert report.citations
    allowed = {e.citation for e in state.evidence}
    assert set(report.citations) <= allowed
    assert "风险矩阵" in report.markdown

    stored = orchestrator.store.load(state.run_id)
    assert stored is not None
    assert stored.phase.value == "DONE"
    assert orchestrator.store.events(state.run_id)


def test_max_steps_guard(tmp_path):
    settings = offline_settings(tmp_path)
    settings.max_steps = 2
    orchestrator = Orchestrator(settings)
    state = orchestrator.run(ResearchRequest(question="企业隐患排查如何闭环管理？"))
    assert state.phase.value == "FAILED"
    assert any("最大步数" in err for err in state.errors)
