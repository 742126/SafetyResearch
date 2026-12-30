"""Compare two research policies on the same internal complex cases, without generation."""
import argparse
import json
import logging
from unittest.mock import patch

from safetyresearch.evaluation import team
from safetyresearch.evaluation.job import SUITES
from safetyresearch.knowledge import official


def compare(mode):
    trials = {}
    for policy, flags in (("per_topic", {"per_topic": True}), ("adaptive", {})):
        records = {}
        for suite in SUITES:
            def observe(row):
                row["observed"] = spy.call_count
                spy.reset_mock()

            with patch.object(official, "retrieve", wraps=official.retrieve) as spy:
                result = team.run(mode=mode, suite=suite, cohort="complex", observe=observe, **flags)

            for row in result["rows"]:
                key = (suite, row["id"])
                if key in records or row["calls"]:
                    raise ValueError(f"Unexpected comparison case {key}")
                records[key] = row
        trials[policy] = records
    a, b = trials.values()
    if not a or a.keys() != b.keys():
        raise ValueError("Unequal or empty cohorts")
    scoped = {key for key in a if "law_searches" in a[key]}
    if scoped != {key for key in b if "law_searches" in b[key]}:
        raise ValueError("Policies routed different cases")
    summary = {"mode": mode, "n": len(a), "scoped": len(scoped)}
    for policy, rows in trials.items():
        summary[policy] = {
            "covered": sum(r["exact"] for r in rows.values()),
            "equal_set": sum(r["exact"] and r["precision"] == 1 for r in rows.values()),
            "scoped_covered": sum(rows[k]["exact"] for k in scoped),
            "scoped_calls": sum(rows[k]["observed"] for k in scoped),
            "all_calls": sum(r["observed"] for r in rows.values()),
        }
    summary["changed_citations"] = [
        f"{s}/{i}" for s, i in a if a[s, i]["got"] != b[s, i]["got"]
    ]
    return summary


if __name__ == "__main__":
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["bm25", "hybrid"], default="bm25")
    print(json.dumps(compare(parser.parse_args().mode), indent=2))
