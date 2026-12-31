"""SQLite 持久化：run 状态快照（checkpoint / 可恢复）+ 事件日志（可观测）。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from uuid import uuid4

from .domain.findings import Change, Observation, register, summarize, transition
from .models import RunState, utc_now

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    trace_id   TEXT,
    question   TEXT,
    industry   TEXT,
    phase      TEXT,
    state_json TEXT,
    created_at TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id   TEXT,
    trace_id TEXT,
    ts       TEXT,
    phase    TEXT,
    agent    TEXT,
    event    TEXT,
    detail   TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
CREATE TABLE IF NOT EXISTS finding_events (
    run_id TEXT NOT NULL,
    finding_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (run_id, finding_id, version)
);
"""


class RunStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        if self.db_path.parent != Path(""):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------
    def save(self, state: RunState) -> None:
        state.updated_at = utc_now()
        payload = json.dumps(state.model_dump(mode="json"), ensure_ascii=False)
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO runs(run_id, trace_id, question, industry, phase,
                                 state_json, created_at, updated_at)
                VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(run_id) DO UPDATE SET
                    phase=excluded.phase,
                    state_json=excluded.state_json,
                    updated_at=excluded.updated_at
                """,
                (
                    state.run_id,
                    state.trace_id,
                    state.question,
                    state.industry,
                    state.phase.value,
                    payload,
                    state.created_at,
                    state.updated_at,
                ),
            )
            conn.commit()

    def load(self, run_id: str) -> RunState | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT state_json FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
        if not row:
            return None
        return RunState.model_validate(json.loads(row["state_json"]))

    def list_runs(self, limit: int = 20, source: str | None = None) -> list[dict[str, str | None]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT run_id, trace_id, question, industry, phase, created_at, updated_at,
                       json_extract(state_json, '$.follow_up.parent_run_id') AS parent_run_id
                FROM runs WHERE ? IS NULL OR COALESCE(json_extract(state_json,'$.evidence_source'),'demo')=?
                ORDER BY updated_at DESC LIMIT ?
                """,
                (source,source,limit),
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    def log_event(
        self,
        *,
        run_id: str,
        trace_id: str,
        phase: str,
        agent: str,
        event: str,
        detail: str = "",
    ) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO events(run_id, trace_id, ts, phase, agent, event, detail) "
                "VALUES(?,?,?,?,?,?,?)",
                (run_id, trace_id, utc_now(), phase, agent, event, detail[:2000]),
            )
            conn.commit()

    def events(self, run_id: str, limit: int = 200, *, after: int = 0) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, ts, phase, agent, event, detail FROM events "
                "WHERE run_id=? AND id>? ORDER BY id ASC LIMIT ?",
                (run_id, after, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _append_finding(conn: sqlite3.Connection, run_id: str, finding_id: str, event: dict) -> None:
        conn.execute(
            "INSERT INTO finding_events(run_id, finding_id, version, payload) VALUES(?,?,?,?)",
            (run_id, finding_id, event["version"], json.dumps(event, ensure_ascii=False)),
        )

    def register_finding(self, run_id: str, observation: Observation) -> dict:
        state = self.load(run_id)
        if state is None:
            raise KeyError(run_id)
        event = register(state, observation)
        finding_id = uuid4().hex
        with closing(self._connect()) as conn, conn:
            self._append_finding(conn, run_id, finding_id, event)
        return summarize(finding_id, [event], date.today())

    def update_finding(self, run_id: str, finding_id: str, change: Change) -> dict:
        with closing(self._connect()) as conn, conn:
            # Serialize read/check/append across processes. Stale versions return HTTP 409.
            conn.execute("BEGIN IMMEDIATE")
            events = [
                json.loads(row["payload"])
                for row in conn.execute(
                    "SELECT payload FROM finding_events WHERE run_id=? AND finding_id=? ORDER BY version",
                    (run_id, finding_id),
                )
            ]
            if not events:
                raise KeyError(finding_id)
            event = transition(events, change)
            self._append_finding(conn, run_id, finding_id, event)
        return summarize(finding_id, [*events, event], date.today())

    def findings(self, run_id: str) -> list[dict]:
        groups: dict[str, list[dict]] = {}
        with closing(self._connect()) as conn:
            for row in conn.execute(
                "SELECT finding_id, payload FROM finding_events WHERE run_id=? ORDER BY rowid",
                (run_id,),
            ):
                groups.setdefault(row["finding_id"], []).append(json.loads(row["payload"]))
        today = date.today()
        return [summarize(key, events, today) for key, events in reversed(groups.items())]
