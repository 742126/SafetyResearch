"""Time the fixed team cases offline without touching an existing task database."""

import json
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from safetyresearch.config import Settings
from safetyresearch.models import ResearchRequest
from safetyresearch.orchestrator import Orchestrator
from safetyresearch.stage_metrics import summarize

CASES = Path(__file__).resolve().parents[1] / "data" / "eval" / "team.jsonl"


def replay() -> int:
    with TemporaryDirectory() as tmp:
        cfg = Settings(offline=True, db_path=Path(tmp) / "demo.sqlite3", retrieve_top_k=4)
        engine = Orchestrator(cfg)
        cases = [
            json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line
        ]
        for case in cases:
            engine.run(
                ResearchRequest(
                    question=case["question"],
                    industry=case["industry"],
                    as_of=case["as_of"],
                    evidence_source="official",
                    integrated=True,
                    retrieval_mode="bm25",
                    generate=False,
                )
            )
        report = summarize(cfg.db_path, last=len(cases))
        print(json.dumps(report, indent=2))
        return int(
            report["task_states"]["DONE"] != len(cases)
            or report["tasks_with_samples"] != len(cases)
            or report["invalid_events"] > 0
        )


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        sys.exit(replay())
    except Exception:
        sys.exit("Offline replay failed. Check the dataset and local dependencies.")
