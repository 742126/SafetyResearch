"""本地 RAG 对照实验。原问 Top-5 和多智能体最终引用分别评估。"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import tempfile
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from ..config import Settings
from ..models import ResearchRequest, RunState
from ..orchestrator import Orchestrator
from ..tools.bm25 import CorpusIndex
from ..tools.dense import MODEL, REVISION
from ..tools.ranking import MODES, POOL, RRF_K, rank
from .metrics import bootstrap_mean_ci, citation_prf
from .runner import load_dataset


def metrics(ids: list[str], gold: set[str]) -> dict:
    if not gold:
        raise ValueError("评测场景缺少 gold_citations")
    seen = set()
    hits = []
    for i, key in enumerate(ids[:5], 1):
        if key in gold and key not in seen:
            hits.append(i)
        seen.add(key)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), 5) + 1))
    return {
        "recall5": len(hits) / len(gold),
        "precision5": len(hits) / 5,
        "mrr5": 1 / hits[0] if hits else 0.0,
        "ndcg5": sum(1 / math.log2(i + 1) for i in hits) / ideal,
    }


def stage_losses(state: RunState, gold: set[str]) -> dict[str, list[str]]:
    """按第一次缺失的位置归类。原问直检独立评估，不当作规划链路的输入。"""
    evidence = {e.id: e.citation for e in state.evidence}
    extracted = {evidence[i] for c in state.claims for i in c.evidence_ids if i in evidence}
    supported = {evidence[i] for c in state.supported_claims for i in c.evidence_ids if i in evidence}
    cited = set(state.report.citations) if state.report else set()
    missing = gold - cited
    return {
        "retrieval": sorted(missing - set(evidence.values())),
        "extraction": sorted((missing & set(evidence.values())) - extracted),
        "verification": sorted((missing & extracted) - supported),
        "report": sorted(missing & supported),
    }


def summarize(rows: list[dict], mode: str) -> dict:
    keys = (
        "recall5",
        "precision5",
        "mrr5",
        "ndcg5",
        "citation_precision",
        "citation_recall",
        "citation_f1",
    )
    summary = {
        key: round(mean(r[mode][key] for r in rows), 4) for key in keys if key in rows[0][mode]
    }
    times = sorted(row[mode]["ms"] for row in rows)
    summary.update(p50_ms=round(median(times), 2), p95_ms=times[math.ceil(0.95 * len(times)) - 1])
    for key in ("recall5", "citation_f1"):
        if key not in summary:
            continue
        delta = [row[mode][key] - row["bm25"][key] for row in rows]
        summary[key + "_vs_bm25"] = {
            "mean": round(mean(delta), 4),
            "paired_ci95": bootstrap_mean_ci(delta),
            "better": [r["id"] for r, d in zip(rows, delta) if d > 0],
            "worse": [r["id"] for r, d in zip(rows, delta) if d < 0],
        }
    if "losses" in rows[0][mode]:
        summary["missing_counts"] = {
            stage: sum(len(row[mode]["losses"][stage]) for row in rows)
            for stage in rows[0][mode]["losses"]
        }
    return summary


def run(settings: Settings, *, full: bool) -> dict:
    if not settings.offline:
        raise ValueError("仅支持离线评测")
    index = CorpusIndex.from_dir(settings.corpus_path)
    cases = load_dataset(settings.eval_dataset)
    if not cases or not index.size:
        raise ValueError("语料或评测场景为空")
    started = perf_counter()
    index.dense.prepare(index.texts)
    build_ms = round((perf_counter() - started) * 1000, 1)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        engine = None
        if full:
            local = settings.model_copy(update={"db_path": Path(tmp) / "runs.db"})
            engine = Orchestrator(local, index=index)
        for case in cases:
            gold = set(case.gold_citations)
            row = {
                "id": case.id,
                "question": case.question,
                "industry": case.industry,
                "gold": sorted(gold),
            }
            for mode in MODES:
                start = perf_counter()
                hits = rank(index, case.question, case.industry, mode=mode, top_k=5)[mode]
                elapsed = round((perf_counter() - start) * 1000, 3)
                ids = [h.citation for h in hits]
                record = {
                    **metrics(ids, gold),
                    "ids": ids,
                    "missing": sorted(gold - set(ids)),
                    "ms": elapsed,
                    "scores": [h.score for h in hits],
                }
                if engine:
                    state = engine.run(
                        ResearchRequest(
                            question=case.question, industry=case.industry, retrieval_mode=mode
                        )
                    )
                    if not state.report or state.phase.value != "DONE":
                        raise RuntimeError(f"{case.id} {mode} {state.phase}: {state.errors}")
                    cited = state.report.citations
                    record.update(
                        citation_prf(cited, case.gold_citations),
                        report_ids=cited,
                        candidate_ids=[e.citation for e in state.evidence],
                        losses=stage_losses(state, gold),
                    )
                row[mode] = record
            rows.append(row)
    corpus = json.dumps([doc.model_dump(mode="json") for doc in index.documents], sort_keys=True)
    return {
        "config": {
            "model": MODEL,
            "revision": REVISION,
            "docs": index.size,
            "cases": len(rows),
            "rrf_k": RRF_K,
            "pool": POOL,
            "full": full,
            "build_ms": build_ms,
            "per_subquery": settings.retrieve_top_k,
            "dataset_sha256": hashlib.sha256(settings.eval_dataset.read_bytes()).hexdigest(),
            "corpus_sha256": hashlib.sha256(corpus.encode()).hexdigest(),
        },
        "summary": {mode: summarize(rows, mode) for mode in MODES},
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="同时运行离线多智能体报告")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    result = run(Settings(offline=True), full=args.full)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(result["summary"], indent=2))
