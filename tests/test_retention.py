"""Use only temporary, synthetic databases, including for destructive paths."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from safetyresearch import retention
from safetyresearch.models import FollowUpContext, Phase, RunState
from safetyresearch.store import RunStore

NOW = datetime.now(timezone.utc).replace(microsecond=0)


def stamp(days):
    return (NOW - timedelta(days=days)).isoformat()


@pytest.fixture
def store(tmp_path):
    return RunStore(tmp_path / "测试 # offline.sqlite3")


def add(store, serial, *, age=90, phase=Phase.DONE, parent=None):
    context = None
    if parent:
        context = FollowUpContext(
            parent_run_id=parent,
            scope="工贸粉尘防爆",
            industry="工贸",
            parent_as_of=NOW.date(),
            as_of=NOW.date(),
            topics=("专项培训",),
        )
    run = RunState(
        run_id=f"{serial:032x}",
        question="synthetic-private",
        phase=phase,
        follow_up=context,
        created_at=stamp(age),
    )
    with patch("safetyresearch.store.utc_now", return_value=stamp(age)):
        store.save(run)
        store.log_event(
            run_id=run.run_id,
            trace_id=run.trace_id,
            phase=phase.value,
            agent="test",
            event="test",
            detail="synthetic-detail",
        )
    return run.run_id


def finding(store, run, changes, key="f"):
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        for version, (status, age) in enumerate(changes, 1):
            payload = {"status": status, "at": stamp(age), "version": version}
            conn.execute(
                "INSERT INTO finding_events VALUES (?,?,?,?)",
                (
                    run,
                    key,
                    version,
                    json.dumps(payload),
                ),
            )


def counts(store):
    with closing(sqlite3.connect(store.db_path)) as conn:
        return {
            name: conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            for name in ("runs", "events", "finding_events")
        }


def test_cli_preview_apply_and_repeat(store):
    expired = add(store, 1)
    finding(store, expired, [("open", 80), ("review", 75), ("closed", 70)])
    add(store, 2, phase=Phase.FAILED)
    keep = add(store, 3, age=5)
    command = [
        sys.executable,
        "-B",
        "-m",
        "safetyresearch.retention",
        "--db",
        str(store.db_path),
        "--days",
        "30",
    ]
    before = store.db_path.read_bytes()
    preview = subprocess.run(command, capture_output=True, check=True)
    report = json.loads(preview.stdout)
    assert b"synthetic" not in preview.stdout and expired.encode() not in preview.stdout
    assert report["mode"] == "preview"
    assert report["selected"] == {"runs": 2, "events": 2, "finding_events": 3}
    assert store.db_path.read_bytes() == before
    applied = json.loads(
        subprocess.run([*command, "--apply"], capture_output=True, check=True).stdout
    )
    assert applied["mode"] == "apply" and applied["selected"] == report["selected"]
    assert store.load(expired) is None and store.load(keep)
    assert counts(store) == {"runs": 1, "events": 1, "finding_events": 0}
    assert not any(retention.retain(store.db_path, 30, apply=True)["selected"].values())


def test_protect_all_retained_ancestors_but_not_expired_siblings(store):
    root = add(store, 1)
    child = add(store, 2, parent=root)
    recent = add(store, 3, age=1, parent=child)
    stale_sibling = add(store, 4, parent=root)
    expired = add(store, 5)
    add(store, 6, parent=expired)
    review_parent = add(store, 7)
    approval = add(store, 8, phase=Phase.AWAITING_APPROVAL, parent=review_parent)
    running = add(store, 9, phase=Phase.RETRIEVING)
    report = retention.retain(store.db_path, 30, apply=True)
    assert report["protected_ancestors"] == 3
    assert report["retained_runs"] == 6
    assert report["selected"] == {"runs": 3, "events": 3, "finding_events": 0}
    assert {r["run_id"] for r in store.list_runs()} == {
        root,
        child,
        recent,
        review_parent,
        approval,
        running,
    }
    assert not store.events(stale_sibling)


def test_recent_event_and_all_open_review_or_recently_closed_findings_pin_runs(store):
    runs = [add(store, n) for n in range(4)]
    store.log_event(run_id=runs[0], trace_id="test", phase="DONE", agent="test", event="last")
    finding(store, runs[1], [("open", 80)])
    finding(store, runs[1], [("open", 80), ("closed", 75)], key="another")
    finding(store, runs[2], [("open", 80), ("review", 70)])
    finding(store, runs[3], [("open", 80), ("review", 70), ("closed", 1)])
    before = counts(store)
    assert retention.retain(store.db_path, 30, apply=True)["selected"]["runs"] == 0
    assert counts(store) == before


def test_cutoff_is_strict_and_offset_aware(store, monkeypatch):
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz):
            return NOW

    monkeypatch.setattr(retention, "datetime", FixedClock)
    add(store, 1, age=30)
    add(store, 2, age=31)
    add(store, 3, age=60)
    local = (NOW - timedelta(days=30)).astimezone(timezone(timedelta(hours=-5)))
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute("UPDATE events SET ts=? WHERE run_id=?", (local.isoformat(), f"{3:032x}"))
    assert retention.retain(store.db_path, 30)["selected"]["runs"] == 1


def test_required_explicit_file_days_and_full_apply_flag(store, tmp_path):
    add(store, 1)
    args = ["--db", str(store.db_path), "--days", "30"]
    for invalid in (args[:2], args[2:], [*args, "--app"], [*args, "--apply=false"]):
        with pytest.raises(SystemExit) as exc:
            retention.main(invalid)
        assert exc.value.code == 2
    for days in ("0", "-30", "36501"):
        assert retention.main([*args[:-1], days, "--apply"]) == 1
    assert counts(store)["runs"] == 1
    missing = tmp_path / "never-create.db"
    for extra in ([], ["--apply"]):
        assert retention.main(["--db", str(missing), "--days", "30", *extra]) == 1
        assert not missing.exists()
    wrong = tmp_path / "wrong.db"
    with closing(sqlite3.connect(wrong)) as conn:
        conn.execute("CREATE TABLE unrelated (id INTEGER)")
    original = wrong.read_bytes()
    assert retention.main(["--db", str(wrong), "--days", "30", "--apply"]) == 1
    assert original == wrong.read_bytes()


def test_malformed_metadata_aborts_before_removing_any_row(store):
    add(store, 1)
    second = add(store, 2)
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute("UPDATE events SET ts='invalid' WHERE run_id=?", (second,))
    with pytest.raises(retention.Refuse):
        retention.retain(store.db_path, 30, apply=True)
    assert counts(store)["runs"] == 2


def test_transaction_rolls_back_all_rows_on_late_error(store, monkeypatch):
    run = add(store, 1)
    finding(store, run, [("open", 80), ("closed", 60)])
    before = counts(store)
    connect = sqlite3.connect
    deletes = []

    def authorize(action, table, *args):
        if action == sqlite3.SQLITE_DELETE:
            deletes.append(table)
            if table == "runs":
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def deny_last_delete(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_authorizer(authorize)
        return db

    monkeypatch.setattr(retention.sqlite3, "connect", deny_last_delete)
    with pytest.raises(sqlite3.DatabaseError):
        retention.retain(store.db_path, 30, apply=True)
    assert deletes == ["finding_events", "events", "runs"]
    assert counts(store) == before
