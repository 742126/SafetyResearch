import json
from threading import Barrier, Event

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import Settings
from safetyresearch.jobs import Jobs
from safetyresearch.models import ResearchRequest
from safetyresearch.orchestrator import Orchestrator

QUESTION = {"question": "演示机械厂冲压设备的管理要求", "industry": "机械"}


def frames(resp):
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_replay_with_auth_and_approval(tmp_path):
    cfg = Settings(
        offline=True, api_key="example", db_path=tmp_path / "test.db", require_approval=True
    )
    with TestClient(create_app(cfg)) as client:
        assert client.get("/runs/unknown/stream").status_code == 401
        client.headers["X-API-Key"] = "example"
        assert client.get("/runs/unknown/stream").status_code == 404
        start = client.post("/runs", json=QUESTION)
        assert start.status_code == 202
        path = "/runs/" + start.json()["run_id"]
        events = frames(client.get(path + "/stream"))
        assert events[-1] == {"phase": "AWAITING_APPROVAL", "resumable": False}
        assert events[:-1] == client.get(path + "/events").json()["events"]
        assert any(e.get("event") == "stage.elapsed" for e in events)
        cursor = events[2]["id"]
        assert (
            frames(client.get(path + "/stream", headers={"Last-Event-ID": str(cursor)}))
            == events[3:]
        )
        assert client.get(path + "/stream?after=-1").status_code == 422
        assert client.post(path + "/approve", json={"approved": False}).status_code == 200
        tail = frames(client.get(path + "/stream?after=" + str(events[-2]["id"])))
        assert tail[0]["event"] == "approval.rejected"
        assert tail[-1]["phase"] == "FAILED"


def test_overload_and_duplicate_guard(tmp_path, monkeypatch):
    started, release = Event(), Event()
    resume = Orchestrator.resume

    def block(self, run_id):
        started.set()
        assert release.wait(12)
        return resume(self, run_id)

    monkeypatch.setattr(Orchestrator, "resume", block)
    settings = Settings(offline=True, db_path=tmp_path / "test.db", max_steps=1)
    with TestClient(create_app(settings)) as client:
        try:
            tasks = [client.post("/runs", json=QUESTION) for _ in range(8)]
            assert started.wait(3) and all(t.status_code == 202 for t in tasks)
            assert client.post("/runs", json=QUESTION).status_code == 429
            path = "/runs/" + tasks[0].json()["run_id"]
            assert client.post(path + "/resume").status_code == 409
            assert client.post(path + "/approve", json={}).status_code == 409
            assert client.get("/health").is_success
        finally:
            release.set()
        assert frames(client.get(path + "/stream"))[-1]["phase"] == "FAILED"


def test_concurrent_isolation(tmp_path, monkeypatch):
    barrier = Barrier(2)
    before = Orchestrator._on_init

    def synchronized(self, state, limit):
        barrier.wait(timeout=8)
        self.llm.usage.prompt_tokens += int(state.question[-1])
        before(self, state, limit)

    monkeypatch.setattr(Orchestrator, "_on_init", synchronized)
    jobs = Jobs(Settings(offline=True, db_path=tmp_path / "db"))
    try:
        work = [jobs.submit(ResearchRequest(question=f"机械设备安全要求{i}")) for i in (1, 2)]
        for i, (queued, future) in enumerate(work, 1):
            state = future.result(timeout=15)
            assert state.phase.value == "DONE"
            assert state.usage["prompt_tokens"] == i
            assert state.trace_id == queued.trace_id
            assert jobs.store.load(state.run_id).usage == state.usage
            assert not jobs.running(state.run_id)
        assert work[0][0].trace_id != work[1][0].trace_id
    finally:
        jobs.pool.shutdown()


def test_orphan_recovery(tmp_path):
    cfg = Settings(offline=True, db_path=tmp_path / "db")
    queued = Orchestrator(cfg).prepare(ResearchRequest(**QUESTION))
    path = "/runs/" + queued.run_id
    with TestClient(create_app(cfg)) as client:
        assert frames(client.get(path + "/stream"))[-1]["resumable"]
        assert client.post(path + "/resume").json()["phase"] == "DONE"
        assert not client.get(path + "/summary").json()["resumable"]


@pytest.mark.parametrize(
    "question,profile,day,status,ids",
    [
        ("有限空间", "工贸", "2026-04-30", "candidates", [3]),
        ("有限空间", "工贸", "2026-05-01", "candidates", [3, 5]),
        ("进罐", "化工", "2026-05-01", "candidates", [6]),
        ("有限空间", "未确认", None, "clarify", []),
        ("化工企业清罐", "工贸", "2026-05-01", "clarify", []),
        ("重大事故隐患", "化工", "2026-09-29", "abstain", []),
        ("重大事故隐患", "化工", "2026-09-30", "candidates", [7]),
        ("重大事故隐患", "工贸", "2026-09-30", "candidates", [4]),
        ("GB 30871-2014", "化工", "2026-05-01", "abstain", []),
        ("GB 30871-2022", "化工", "2022-09-30", "abstain", []),
        ("GB 30871", "化工", "2022-10-01", "candidates", [6]),
        ("GB/T 13861—2022", "其他", "2025-01-01", "candidates", [8]),
        ("事故调查报告", "其他", "2026-04-01", "abstain", []),
        ("双重预防", "工贸", None, "clarify", []),
        ("未知文档", "其他", "2026-01-01", "abstain", []),
        ("GB 30871-20221", "化工", "2026-01-01", "abstain", []),
    ],
)
def test_source_directory(question, profile, day, status, ids):
    from safetyresearch.catalog import SourceQuery, search_sources

    result = search_sources(SourceQuery(question=question, profile=profile, as_of=day))
    assert result["metadata_only"] and result["status"] == status
    assert sorted(item["source_id"] for item in result["candidates"]) == [
        f"SRC-{i:02d}" for i in ids
    ]
    assert all(
        x["type"] not in ("事故案例", "事故调查", "执法案例", "编制指南")
        for x in result["candidates"]
    )


def test_catalog_never_enqueues_or_returns_evidence(tmp_path):
    with TestClient(create_app(Settings(offline=True, db_path=tmp_path / "links.db"))) as client:
        req = {"question": "有限空间", "profile": "工贸", "as_of": "2026-05-01"}
        result = client.post("/sources/search", json=req).json()
        assert len(result["candidates"]) == 2
        assert len(result["references"]) == 2
        assert all(x["reason"] for x in result["excluded"])
        assert all(
            x["url"].startswith("https://") and "text" not in x for x in result["candidates"]
        )
        invalid = client.post(
            "/sources/search", json={**req, "question": "有限空间 GB 30871-20221"}
        )
        assert invalid.json()["status"] == "abstain"
        assert client.get("/runs").json()["runs"] == []


def test_sse_history_larger_than_one_batch(tmp_path):
    cfg = Settings(offline=True, db_path=tmp_path / "long.db")
    engine = Orchestrator(cfg)
    run = engine.prepare(ResearchRequest(**QUESTION))
    for i in range(205):
        engine.store.log_event(
            run_id=run.run_id,
            trace_id=run.trace_id,
            phase="INIT",
            agent="test",
            event="trace",
            detail=str(i),
        )
    with TestClient(create_app(cfg)) as client:
        rows = frames(client.get(f"/runs/{run.run_id}/stream?after=2"))
        assert [int(row["detail"]) for row in rows[:-1]] == list(range(2, 205))
        assert rows[-1]["resumable"]
