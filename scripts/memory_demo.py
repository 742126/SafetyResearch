"""Reproduce checkpoint recovery and isolated follow-ups on a temporary offline store."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from safetyresearch.api import AssistantRequest, create_app
from safetyresearch.config import Settings
from safetyresearch.models import Phase
from safetyresearch.orchestrator import Orchestrator

QUESTION = "粉尘涉爆车间的专项检查表，请列出法规、标准和案例"
DATE = "2026-12-01"


class Interruption(BaseException):
    """Simulate stopping the worker just before extraction."""


def recover(cfg: Settings) -> str:
    first = Orchestrator(cfg)
    request = AssistantRequest(question=QUESTION, industry="工贸", as_of=DATE).research()
    request.retrieval_mode = "bm25"
    request.max_replans = 1
    run = first.prepare(request)
    with patch.object(first.extractor, "extract", side_effect=Interruption):
        try:
            first.resume(run.run_id)
        except Interruption:
            pass
        else:
            raise AssertionError("Expected interruption at extraction")

    second = Orchestrator(cfg)
    saved = second.store.load(run.run_id)
    assert saved and saved.phase == Phase.EXTRACTING and saved.evidence
    with (
        patch.object(second.planner, "plan", side_effect=AssertionError("repeated planning")),
        patch.object(second.retriever, "retrieve", side_effect=AssertionError("repeated retrieval")),
    ):
        done = second.resume(run.run_id)
    assert done.phase == Phase.DONE and done.evidence == saved.evidence
    print(f"恢复同一个任务：{saved.phase.value} → {done.phase.value}，保留 {len(saved.evidence)} 条证据")
    return run.run_id


def compare_dates(client: TestClient, parent: str) -> None:
    source = client.get(f"/runs/{parent}/summary").json()
    assert source["follow_up_options"]
    question = "那检修作业和个体防护呢？"
    seen = {parent}
    for date, expected in [(DATE, 2), ("2020-02-01", 0)]:
        response = client.post(
            f"/runs/{parent}/follow-up", json={"question": question, "as_of": date}
        )
        assert response.status_code == 202, response.text
        child = response.json()["run_id"]
        assert child not in seen
        seen.add(child)
        path = f"/runs/{child}"
        assert "event: snapshot" in client.get(path + "/stream").text
        result = client.get(path + "/summary").json()
        assert result["phase"] == "DONE"
        assert result["follow_up"]["parent_run_id"] == parent
        assert result["as_of"] == date
        assert len(result["citations"]) == expected, result["citations"]
        if not expected:
            assert result["abstention"]
        print(f"另建追问任务：{date}，引用 {len(result['citations'])} 条")
    assert client.get(f"/runs/{parent}/summary").json()["citations"] == source["citations"]
    print("原任务引用保持不变。结果仅用于当前离线语料回归。")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        cfg = Settings(offline=True, db_path=Path(tmp) / "demo.sqlite3", retrieve_top_k=4)
        parent = recover(cfg)
        with TestClient(create_app(cfg)) as client:
            compare_dates(client, parent)
