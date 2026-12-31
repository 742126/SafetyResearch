"""Read-only, aggregate diagnostics for recent runs and stage attempts."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from .models import Phase

_STATES = ("DONE", "FAILED", "AWAITING_APPROVAL")
_STAGES = [phase.value for phase in Phase if phase.value not in _STATES]
_BUCKETS = {phase: phase for phase in _STATES} | dict.fromkeys(_STAGES, "UNFINISHED")
_TIMING = re.compile(r"([A-Z_]{1,24}) ([0-9]{1,12}\.[0-9]) ms(?: (ok|failed|interrupted))?")

# A single statement keeps task counts and their events on the same SQLite snapshot.
# Do not fetch raw inputs, snapshots, trace IDs, or unrelated agent messages.
_QUERY = """
SELECT recent.n, recent.phase, e.id, e.detail
FROM (
    SELECT rowid AS n, run_id, phase FROM runs
    ORDER BY updated_at DESC, rowid DESC LIMIT ?
) AS recent
LEFT JOIN events AS e ON e.run_id = recent.run_id
    AND e.agent = 'orchestrator' AND e.event = 'stage.elapsed'
"""


def summarize(db: Path, *, last: int = 100) -> dict:
    """Count each run once, but keep all valid attempts including retries."""
    if type(last) is not int or not 1 <= last <= 1000:
        raise ValueError("last must be in [1, 1000]")
    tasks = {}
    sampled = set()
    durations = defaultdict(list)
    counts = defaultdict(Counter)
    invalid = 0
    uri = db.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema = OFF")
        for n, phase, event_id, detail in conn.execute(_QUERY, (last,)):
            tasks[n] = _BUCKETS.get(phase, "UNKNOWN")
            if event_id is None:
                continue
            match = _TIMING.fullmatch(detail) if isinstance(detail, str) else None
            if not match or match[1] not in _STAGES:
                invalid += 1
                continue
            sampled.add(n)
            durations[match[1]].append(float(match[2]))
            counts[match[1]][match[3] or "legacy"] += 1

    phases = {}
    for stage in _STAGES:
        if stage not in durations:
            continue
        values = sorted(durations[stage])
        size = len(values)
        phases[stage] = {
            "attempts": size,
            **{key: counts[stage][key] for key in ("ok", "failed", "interrupted", "legacy")},
            # Nearest rank, translated to a zero-based index.
            "p50_ms": values[(size * 50 - 1) // 100],
            "p95_ms": values[(size * 95 - 1) // 100],
        }
    states = Counter(tasks.values())
    return {
        "tasks": len(tasks),
        "tasks_with_samples": len(sampled),
        "task_states": {key: states[key] for key in (*_STATES, "UNFINISHED", "UNKNOWN")},
        "invalid_events": invalid,
        "phases": phases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="只读汇总任务和阶段耗时。", allow_abbrev=False)
    parser.add_argument("--db", required=True, type=Path, help="现有 SafetyResearch SQLite 库文件")
    parser.add_argument("--last", default="100", help="最近更新的任务数（1 至 1000，默认 100）")
    args = parser.parse_args(argv)
    try:
        result = summarize(args.db, last=int(args.last))
    except (OSError, ValueError, sqlite3.Error):
        print("请检查任务库文件及 --last 取值范围（1 至 1000）。", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
