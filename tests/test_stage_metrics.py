"""Regression tests for redaction, compatibility, and resume semantics."""

import json
import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest

from safetyresearch.config import Settings
from safetyresearch.models import Phase, ResearchRequest
from safetyresearch.orchestrator import Orchestrator
from safetyresearch.stage_metrics import main, summarize
from safetyresearch.store import RunStore


def test_legacy_events_and_privacy(tmp_path, capsys):
    db = tmp_path / "secret-snapshot.sqlite3"
    RunStore(db)
    with closing(sqlite3.connect(db)) as conn:
        conn.executemany(
            "INSERT INTO runs (run_id, phase, question, state_json, updated_at) "
            "VALUES (?, ?, 'secret-question', 'secret-body', ?)",
            [
                ("secret-a", "DONE", "2025-01-01"),
                ("secret-b", "secret-phase", "2025-01-02"),
                ("secret-c", "AWAITING_APPROVAL", "2025-01-03"),
            ],
        )
        # The event's phase has already advanced. Its detail holds the timed step.
        conn.executemany(
            "INSERT INTO events (run_id, trace_id, phase, agent, event, detail) "
            "VALUES ('secret-c', 'secret-trace', 'VERIFYING', 'orchestrator', 'stage.elapsed', ?)",
            [(f"EXTRACTING {n}.0 ms",) for n in range(20, 0, -1)]
            + [("SECRET 4.0 ms",), ("INIT 8.0 ms ok secret",), (None,)],
        )
        conn.execute(
            "INSERT INTO events (run_id, agent, event, detail) "
            "VALUES ('secret-c', 'other', 'stage.elapsed', 'PLANNING 1.0 ms ok')"
        )
        conn.commit()
    before = db.read_bytes()
    assert main(["--db", str(db), "--last", "2"]) == 0
    captured = capsys.readouterr()
    assert not captured.err and "secret" not in captured.out.lower()
    report = json.loads(captured.out)
    assert report["tasks"] == 2 and report["tasks_with_samples"] == 1
    assert report["task_states"]["UNKNOWN"] == report["task_states"]["AWAITING_APPROVAL"] == 1
    assert report["invalid_events"] == 3
    assert list(report["phases"]) == ["EXTRACTING"]
    stats = report["phases"]["EXTRACTING"]
    assert stats["attempts"] == stats["legacy"] == 20
    assert (stats["p50_ms"], stats["p95_ms"]) == (10.0, 19.0)
    assert db.read_bytes() == before


def test_resume_counts_one_task_and_both_attempts(tmp_path):
    class Interrupted(BaseException):
        pass

    cfg = Settings(offline=True, db_path=tmp_path / "replay.sqlite3")
    first = Orchestrator(cfg)
    request = ResearchRequest(question="合成问题")
    task = first.prepare(request)
    with patch.object(first, "_step", side_effect=Interrupted), pytest.raises(Interrupted):
        first.resume(task.run_id)
    assert summarize(cfg.db_path)["task_states"]["UNFINISHED"] == 1

    def complete(state, *, max_replans):
        state.phase = Phase.DONE

    second = Orchestrator(cfg)
    with patch.object(second, "_step", side_effect=complete):
        second.resume(task.run_id)
        second.resume(task.run_id)  # Already terminal.
    report = summarize(cfg.db_path)
    assert report["tasks"] == report["task_states"]["DONE"] == 1
    stats = report["phases"]["INIT"]
    assert stats["attempts"] == 2
    assert stats["interrupted"] == stats["ok"] == 1
    assert stats["failed"] == stats["legacy"] == 0


def test_failure_and_step_limit_are_distinct(tmp_path):
    cfg = Settings(offline=True, db_path=tmp_path / "failure.sqlite3")
    engine = Orchestrator(cfg)
    request = ResearchRequest(question="合成问题")
    with patch.object(engine, "_step", side_effect=RuntimeError("secret-reason")):
        engine.run(request)
    cfg.max_steps = 0
    engine.run(request)
    report = summarize(cfg.db_path)
    assert report["tasks"] == report["task_states"]["FAILED"] == 2
    assert report["tasks_with_samples"] == 1
    assert report["phases"]["INIT"]["failed"] == 1
    assert "secret" not in json.dumps(report)


def test_invalid_cli_never_creates_db_or_echoes_path(tmp_path, capsys):
    db = tmp_path / "secret-missing.sqlite3"
    for limit in ("-1", "1001", "2"):
        assert main(["--db", str(db), "--last", limit]) == 2
        captured = capsys.readouterr()
        assert not captured.out and "secret" not in captured.err
    assert not db.exists()
