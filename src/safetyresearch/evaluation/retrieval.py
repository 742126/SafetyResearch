"""Compare retrieval plans with a fixed 16 raw slots and at most 5 returned citations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from ..agents import Planner, Retriever
from ..config import Settings
from ..llm import LLMClient
from ..models import RunState
from ..tools.bm25 import CorpusIndex
from .metrics import citation_prf
from .runner import load_dataset


def fuse(batches: list[list[str]], limit: int = 5) -> list[str]:
    """RRF, k=60. Retain first occurrence on ties. Count each citation once per list."""
    scores: dict[str, float] = {}
    for batch in batches:
        for rank, key in enumerate(dict.fromkeys(batch), 1):
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)[:limit]


def run() -> dict:
    settings = Settings(offline=True)
    index = CorpusIndex.from_dir(settings.corpus_path)
    planner = Planner(settings, LLMClient(settings))
    rows = []
    for case in load_dataset(settings.eval_dataset):
        state = RunState(question=case.question, industry=case.industry)
        questions = planner.plan(state)
        if len(questions) != 4:
            raise ValueError("固定预算实验要求离线规划器生成四个子问题")
        sub = [" ".join([q.text, *q.focus_keywords]) for q in questions]
        plans = {
            "direct": [(case.question, 16)],
            "planned": [(q, 4) for q in sub],
            "mixed": [(case.question, 4)] + [(q, 3) for q in sub],
        }
        for mode, plan in plans.items():
            trace = []
            for query, slots in plan:
                hits = index.search(query, top_k=slots, industry=case.industry)
                trace.append(
                    {
                        "query": query,
                        "slots": slots,
                        "raw": [h.citation for h in hits],
                        "eligible": [
                            h.citation
                            for h in hits
                            if Retriever._industry_compatible(h.industry, case.industry)
                        ],
                    }
                )
            batches = [t["eligible"] for t in trace]
            pool = {key for batch in batches for key in batch}
            ranked = fuse(batches)
            gold = set(case.gold_citations)
            rows.append(
                {
                    "id": case.id,
                    "mode": mode,
                    "trace": trace,
                    "ranked": ranked,
                    "missing_from_pool": sorted(gold - pool),
                    "lost_at_cutoff": sorted((gold & pool) - set(ranked)),
                    "pool_recall": citation_prf(list(pool), case.gold_citations)["citation_recall"],
                    **citation_prf(ranked, case.gold_citations),
                }
            )
    metrics = ["pool_recall", "citation_precision", "citation_recall", "citation_f1"]
    summary = {
        mode: {
            key: round(mean(row[key] for row in rows if row["mode"] == mode), 4) for key in metrics
        }
        for mode in ("direct", "planned", "mixed")
    }
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(result["summary"], indent=2))
