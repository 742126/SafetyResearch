"""Offline retention for an existing SafetyResearch SQLite store. Preview by default.

Keep this entry point independent of Settings and RunStore: it must not load .env,
initialize an application database, or create missing tables.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

MAX_DAYS = 36500
_COLUMNS = {
    "runs": "run_id trace_id question industry phase state_json created_at updated_at",
    "events": "id run_id trace_id ts phase agent event detail",
    "finding_events": "run_id finding_id version payload",
}


class Refuse(ValueError):
    """A fixed, non-sensitive diagnostic suitable for CLI output."""


def _timestamp(raw: str) -> datetime:
    if not isinstance(raw, str):
        raise Refuse("记录缺少时间戳，无法安全计算留存期限。")
    try:
        stamp = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        raise Refuse("时间戳格式异常，请先检查数据。") from None
    if stamp.tzinfo is None:
        raise Refuse("时间戳缺少时区，请先检查数据。")
    return stamp


def _validate_schema(db: sqlite3.Connection) -> None:
    tables = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT GLOB 'sqlite_*'"
        )
    }
    if (
        tables != _COLUMNS.keys()
        or db.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' LIMIT 1").fetchone()
    ):
        raise Refuse("库结构与当前版本不符，或存在额外表、触发器。")
    for table, columns in _COLUMNS.items():
        actual = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
        if actual != columns.split():
            raise Refuse("表结构与当前版本不符，请确认指定的数据库。")


def _plan(db: sqlite3.Connection, cutoff: datetime) -> tuple[set[str], dict]:
    """Read only metadata. A retained descendant pins its entire chain of parents."""
    parents = {}
    retained = set()
    for run, phase, updated, sid, sphase, supdated, link_type, parent in db.execute(
        """SELECT run_id, phase, updated_at,
                  json_extract(state_json,'$.run_id'),
                  json_extract(state_json,'$.phase'),
                  json_extract(state_json,'$.updated_at'),
                  json_type(state_json,'$.follow_up'),
                  json_extract(state_json,'$.follow_up.parent_run_id')
           FROM runs"""
    ):
        if (
            not isinstance(run, str)
            or not run
            or run in parents
            or (run, phase, updated) != (sid, sphase, supdated)
        ):
            raise Refuse("任务索引与快照不一致，请先检查数据。")
        if link_type not in (None, "null") and (
            link_type != "object" or not isinstance(parent, str) or not parent
        ):
            raise Refuse("追问来源不完整，请先检查数据。")
        parents[run] = parent
        if phase not in ("DONE", "FAILED") or _timestamp(updated) >= cutoff:
            retained.add(run)
    if any(parent and parent not in parents for parent in parents.values()):
        raise Refuse("追问引用的原任务缺失，请先检查数据。")

    events = Counter()
    for run, stamp in db.execute("SELECT run_id, ts FROM events"):
        events[run] += 1
        if run in parents and _timestamp(stamp) >= cutoff:
            retained.add(run)

    # Finding updates do not advance runs.updated_at. Protect recent activity and
    # the current status of EACH finding, including old, unresolved reviews.
    findings = Counter()
    for run, stamp, status, latest in db.execute(
        """SELECT f.run_id, json_extract(f.payload,'$.at'), json_extract(f.payload,'$.status'),
                  NOT EXISTS (SELECT 1 FROM finding_events AS n
                              WHERE n.run_id=f.run_id AND n.finding_id=f.finding_id
                              AND n.version>f.version)
           FROM finding_events AS f"""
    ):
        findings[run] += 1
        if run in parents and (_timestamp(stamp) >= cutoff or (latest and status != "closed")):
            retained.add(run)

    stack = list(retained)
    before = len(retained)
    while stack:
        parent = parents[stack.pop()]
        if parent and parent not in retained:
            retained.add(parent)
            stack.append(parent)
    selected = parents.keys() - retained
    return selected, {
        "retained_runs": len(retained),
        "protected_ancestors": len(retained) - before,
        "selected": {
            "runs": len(selected),
            "events": sum(events[key] for key in selected),
            "finding_events": sum(findings[key] for key in selected),
        },
    }


def retain(path: Path, days: int, *, apply: bool = False) -> dict:
    if type(days) is not int or not 1 <= days <= MAX_DAYS:
        raise Refuse(f"--days 必须是 1 至 {MAX_DAYS} 的整数。")
    if type(apply) is not bool:
        raise Refuse("请明确指定是否应用清理。")
    if path.is_symlink() or not path.is_file():
        raise Refuse("--db 必须指向已存在的数据库文件，不接受符号链接。")
    # mode=rw (not rwc) also fails closed if the file disappears after the check.
    uri = path.resolve(strict=True).as_uri() + ("?mode=rw" if apply else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True, timeout=2)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
        _validate_schema(db)
        cutoff = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(days=days)
        ids, plan = _plan(db, cutoff)
        if apply and ids:
            for table in ("finding_events", "events", "runs"):
                deleted = db.executemany(
                    f"DELETE FROM {table} WHERE run_id=?", ((run,) for run in ids)
                ).rowcount
                if deleted != plan["selected"][table]:
                    raise Refuse("删除行数与计划不一致，事务已回滚。")
    return {
        "mode": "apply" if apply else "preview",
        "days": days,
        "cutoff_utc": cutoff.isoformat(),
        **plan,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="离线清理过期研究任务。默认只读预览，实际执行前请先停服并备份。",
        allow_abbrev=False,
    )
    parser.add_argument("--db", required=True, type=Path, help="现有 SafetyResearch SQLite 库文件")
    parser.add_argument("--days", required=True, type=int, help=f"保留天数（1 至 {MAX_DAYS}）")
    parser.add_argument("--apply", action="store_true", help="重新检查并执行删除，操作不可撤销")
    args = parser.parse_args(argv)
    try:
        result = retain(args.db, args.days, apply=args.apply)
    except Refuse as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error, OverflowError):
        print("无法安全完成操作，请检查文件、库结构、数据完整性与写锁。", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
