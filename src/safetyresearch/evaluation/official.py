"""离线逐题回放条文定位、专题命中与预期拒答。"""

import argparse
import json
import logging
import tempfile
from pathlib import Path

from ..config import PROJECT_ROOT, Settings
from ..knowledge.library import library
from ..models import ResearchRequest
from ..orchestrator import Orchestrator


def run(modes):
    cases = [
        json.loads(line)
        for line in (PROJECT_ROOT / "data/eval/official.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    lib = library()
    results = {}
    for mode in modes:
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            engine = Orchestrator(Settings(offline=True, db_path=Path(tmp) / "eval.db"))
            for case in cases:
                state = engine.run(
                    ResearchRequest(
                        question=case["question"],
                        industry=case["industry"],
                        as_of=case["as_of"],
                        retrieval_mode=mode,
                        evidence_source="official",
                    )
                )
                if state.phase.value != "DONE":
                    raise RuntimeError((case["id"], state.errors))
                target = case["number"]
                refs = state.report.citations
                expected = [
                    r
                    for r in lib.rows
                    if "text" in r
                    and r["n"] == target
                    and lib.docs[r["id"]]["title"].removeprefix("中华人民共和国") == case["title"]
                ]
                if target and len(expected) != 1:
                    raise ValueError(case["id"])
                matches = [
                    i
                    for i, e in enumerate(state.evidence, 1)
                    if target
                    and e.doc_id == expected[0]["id"]
                    and e.section == expected[0]["label"]
                    and e.text == expected[0]["text"]
                    and e.citation in refs
                ]
                group = (
                    "abstain" if not target else "direct" if "条" in case["question"] else "topic"
                )
                success = (
                    (bool(matches) and (group != "direct" or len(refs) == 1))
                    if target
                    else (bool(state.abstention) and not refs)
                )
                rows.append(
                    dict(
                        **case,
                        group=group,
                        ok=success,
                        rank=matches[0] if matches else None,
                        citations=refs,
                        abstention=state.abstention,
                    )
                )
        summary = {
            key: [
                sum(r["ok"] for r in rows if r["group"] == key),
                sum(r["group"] == key for r in rows),
            ]
            for key in ["direct", "topic", "abstain"]
        }
        print(mode, summary, [r["id"] for r in rows if not r["ok"]], flush=True)
        results[mode] = dict(summary=summary, rows=rows)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", default=["bm25"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    results = run(args.modes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
