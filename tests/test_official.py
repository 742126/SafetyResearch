from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import Settings
from safetyresearch.knowledge import official
from safetyresearch.knowledge.library import Lookup, library
from safetyresearch.models import Phase, ResearchRequest, RunState
from safetyresearch.orchestrator import Orchestrator

DAY = "2026-06-01"


def request(q="安全生产法第41条", day=DAY, industry="通用", mode="bm25"):
    return ResearchRequest(
        question=q, evidence_source="official", as_of=day, industry=industry, retrieval_mode=mode
    )


def ignore(*_):
    pass


@pytest.mark.parametrize(
    "q,day,industry",
    [
        ("GB 30871-2022特殊作业", DAY, "化工"),
        ("安全生产法第五百条", DAY, "通用"),
        ("安全生产法第41条第2款", DAY, "通用"),
        ("消防法第十六条至第十七条", DAY, "通用"),
        ("地方消防法第十六条", DAY, "通用"),
        ("《错误的消防法》第十六条", DAY, "通用"),
        ("安全生产法第41条", "2021-08-31", "通用"),
        ("消防法第16条", date.today() + timedelta(days=1), "通用"),
        ("危险化学品安全法第二条", "2026-04-30", "化工"),
        ("煤矿安全规程第三条", DAY, "矿山"),
        ("工贸企业有限空间作业安全规定第五条", DAY, "化工"),
        ("有限空间是否可以进入", DAY, "工贸"),
        ("安全生产许可证条例第2条", DAY, "通用"),
        ("安全生产法第41条是否有效", DAY, "通用"),
        ("安全生产法第41条", "2020-01-01", "通用"),
    ],
)
def test_refusal(q, day, industry):
    state = RunState.new(request(q, day, industry))
    qs = official.plan(state, ignore)
    assert not official.retrieve(state, qs, 4, ignore)
    assert state.abstention and not official.report(state).citations


def test_default_demo_and_pinned_dates():
    assert RunState(question="旧快照").evidence_source == "demo"
    assert RunState.new(request(day=None)).as_of == date.today()
    docs = library().search(Lookup(scope="research", limit=30))
    assert docs["total"] == len(official.SCOPE) == docs["stats"]["research"]
    assert all(d["mode"] == "按条" and d["effective"] and d["researchable"] for d in docs["items"])


def test_official_never_falls_back_or_calls_llm(tmp_path, monkeypatch):
    cfg = Settings(offline=True, db_path=tmp_path / "state.db", corpus_path=tmp_path / "absent")
    engine = Orchestrator(cfg, enable_planner=False, enable_verifier=False)

    def fail(*a, **kw):
        pytest.fail("should not call a model for explicit citation")

    monkeypatch.setattr(engine.llm, "complete", fail)
    monkeypatch.setattr(engine.llm, "complete_json", fail)
    monkeypatch.setattr(official.ENCODER, "encode", fail)
    state = engine.run(request(day="2021-09-01", mode="hybrid"))
    assert state.phase == Phase.DONE and not state.risks
    assert state.report.citations == ["LAW:中华人民共和国安全生产法:2021-09-01:第四十一条"]
    assert state.evidence[0].metadata["route"] == "精确条号"
    assert not state.evidence[0].demo
    assert all(state.verifications[0].rule_results.values())
    assert len(state.evidence[0].text) == state.verifications[0].spans[0].end
    assert state.as_of == engine.store.load(state.run_id).as_of
    rejected = engine.run(request("GB 30871-2022 危化品特殊作业"))
    assert rejected.phase == Phase.DONE and rejected.abstention and not rejected.evidence
    assert not rejected.risks and not rejected.report.citations


def test_original_source_recheck_and_claim_swap():
    s = RunState.new(request())
    s.sub_questions = official.plan(s, ignore)
    s.evidence = official.retrieve(s, s.sub_questions, 4, ignore)
    s.evidence[0].id = "E001"
    s.claims = official.claims(s)
    assert official.verify(s, ignore)[0].status == "supported"
    for update in (
        {"demo": True},
        {"citation": "LAW:错误:v1:第1条"},
        {"text": "替换条文"},
        {"metadata": {"url": "https://example.org"}},
        {"version": "旧版"},
    ):
        changed = s.model_copy(deep=True)
        changed.evidence[0] = changed.evidence[0].model_copy(update=update)
        changed.claims = official.claims(changed)
        changed.verifications = official.verify(changed, ignore)
        assert not official.report(changed).citations
    s.sub_questions[0].text = "安全生产法第40条"
    assert not official.verify(s, ignore)[0].rule_results["requested_article"]


def test_approval_resume_and_snapshot_link(tmp_path):
    cfg = Settings(offline=True, require_approval=True, db_path=tmp_path / "state.db")
    with TestClient(create_app(cfg)) as client:
        data = client.post("/research", json=request().model_dump(mode="json")).json()
        assert data["evidence_source"] == "official" and data["phase"] == "AWAITING_APPROVAL"
        key = data["run_id"]
        assert data["sources"][0]["url"].startswith("https://www.mem.gov.cn/")
        response = client.post(f"/runs/{key}/approve", json={"approved": True})
        assert response.json()["phase"] == "DONE"
        params = {"run_id": key, "citation": data["citations"][0]}
        assert "安全风险分级管控" in client.get("/clause", params=params).json()["text"]
        assert client.get("/clause", params={**params, "run_id": "missing"}).status_code == 404
        assert (
            client.get("/clause", params={**params, "citation": "LAW:错:v:条"}).status_code == 404
        )
        assert client.get(f"/runs/{key}/summary").json()["as_of"] == DAY


def test_ranked_topic_excludes_metadata_and_demo(tmp_path):
    engine = Orchestrator(Settings(offline=True, db_path=tmp_path / "state.db"))
    state = engine.run(request("生产经营单位风险分级与隐患排查"))
    assert state.phase == Phase.DONE and state.report.citations
    assert any("第四十一条" in c for c in state.report.citations)
    assert all(not e.demo and e.metadata["source_sha256"] for e in state.evidence)
    assert "DEMO" not in state.report.markdown


def test_all_researchable_titles_and_endpoints():
    for doc in library().docs.values():
        if not doc["researchable"] or doc["effective"] > date.today().isoformat():
            continue
        for n in (1, doc["count"]):
            state = RunState.new(request(f"《{doc['title']}》第{n}条", day=None))
            questions = official.plan(state, ignore)
            hits = official.retrieve(state, questions, 4, ignore)
            assert len(hits) == 1 and hits[0].doc_id == doc["id"], doc["title"]
