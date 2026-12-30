"""Offline in-process ASGI benchmark. No provider calls or changes to the user's database."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient

from ..api import create_app
from ..config import Settings
from .runner import load_dataset


def bench(count: int = 12) -> dict:
    if count < 2:
        raise ValueError("至少需要两条题目")
    with TemporaryDirectory() as temp:
        settings = Settings(offline=True, db_path=Path(temp) / "bench.db")
        cases = load_dataset(settings.eval_dataset)[:count]
        with TestClient(create_app(settings)) as client:

            def one(case):
                started = perf_counter()
                response = client.post(
                    "/runs", json={"question": case.question, "industry": case.industry}
                )
                accepted = perf_counter()
                response.raise_for_status()
                path = "/runs/" + response.json()["run_id"]
                stream = client.get(path + "/stream")
                stream.raise_for_status()
                finished = perf_counter()
                frames = [
                    json.loads(line[6:])
                    for line in stream.text.splitlines()
                    if line.startswith("data: ")
                ]
                return {
                    "id": case.id,
                    "phase": frames[-1]["phase"],
                    "event_count": len(frames) - 1,
                    "accepted_ms": round((accepted - started) * 1000, 2),
                    "snapshot_ms": round((finished - started) * 1000, 2),
                }

            with ThreadPoolExecutor(max_workers=2) as clients:
                rows = list(clients.map(one, cases))
    summary = {"requests": len(rows), "done": sum(r["phase"] == "DONE" for r in rows)}
    for key in ("accepted_ms", "snapshot_ms"):
        values = sorted(r[key] for r in rows)
        summary[key] = {
            "p50": round(median(values), 2),
            "p95": values[math.ceil(0.95 * len(values)) - 1],
        }
    return {
        "config": {"offline": True, "clients": 2, "transport": "ASGI TestClient", "warmup": 0},
        "summary": summary,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    result = bench(args.count)
    print(json.dumps(result["summary"], indent=2))
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    if result["summary"]["done"] != result["summary"]["requests"]:
        raise SystemExit(1)
