"""Replay paired questions on the integrated assistant with identical final citation limits."""

import argparse
import hashlib
import json
import logging
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from ..agents.team import LawResearcher
from ..api import AssistantRequest
from ..config import PROJECT_ROOT, Settings
from ..knowledge import official
from ..knowledge.library import library
from ..orchestrator import Orchestrator


def run(
    mode="hybrid",
    cohort="all",
    suite="team",
    baseline=False,
    no_followup=False,
    per_topic=False,
    *,
    case_ids=None,
    observe=None,
):
    if sum([baseline, no_followup, per_topic]) > 1:
        raise ValueError("Select one comparison at a time")

    def separate(worker, questions, limit):
        # Strong static control: one targeted lookup per identified task, no bulk pass.
        return [item for q in questions for item in worker.followup(q)][:limit]

    path = PROJECT_ROOT / "data" / "eval" / (suite + ".jsonl")
    cases = list(map(json.loads, path.read_text(encoding="utf8").splitlines()))
    if cohort != "all":
        cases = [c for c in cases if c["group"] == cohort]
    if case_ids is not None:
        cases = [c for c in cases if c["id"] in case_ids]
    if not cases:
        raise ValueError("No cases selected")
    lib = library()
    nums = {(r["id"], r["label"]): r["n"] for r in lib.rows if "text" in r}
    rows = []
    with TemporaryDirectory() as tmp:
        cfg = Settings(offline=True, db_path=Path(tmp) / "bench.db", retrieve_top_k=4)
        if mode == "hybrid":
            official.ENCODER.encode(["安全"], query=True)
        engine = Orchestrator(cfg)
        for c in cases:
            req = AssistantRequest(
                question=c["question"], industry=c["industry"], as_of=c["as_of"], generate=False
            ).research()
            req.retrieval_mode = mode
            if no_followup or per_topic:
                req.max_replans = 0
            with ExitStack() as stack:
                if baseline:
                    stack.enter_context(
                        patch("safetyresearch.knowledge.topics.select", return_value=None)
                    )
                if per_topic:
                    stack.enter_context(patch.object(LawResearcher, "initial", separate))
                start = perf_counter()
                s = engine.run(req)
                ms = round(1000 * (perf_counter() - start), 1)
            if not s.report or s.phase.value != "DONE" or s.retrieval_mode != mode:
                raise RuntimeError(c["id"] + " failed or fell back to a different retriever")
            refs = set(s.report.citations)
            hits = {
                (e.title.removeprefix("中华人民共和国"), nums[(e.doc_id, e.section)])
                for e in s.evidence
                if e.citation in refs
            }
            assert len(refs) == len(hits) <= 4
            gold = {(c["title"], n) for n in c["targets"]}
            found = hits & gold
            row = dict(
                id=c["id"],
                group=c["group"],
                ms=ms,
                got=sorted(hits),
                missing=sorted(gold - hits),
                recall=len(found) / len(gold) if gold else None,
                exact=not (gold - hits) if gold else bool(s.abstention and not hits),
                precision=len(found) / max(1, len(hits)) if gold else None,
                reason=s.abstention,
                calls=s.usage["calls"],
            )
            if "expected_scope" in c:
                chosen = s.team.scope if s.team else ""
                row.update(
                    expected_scope=c["expected_scope"],
                    scope=chosen,
                    scope_correct=chosen == c["expected_scope"],
                )
            if c["group"] == "boundary":
                # An ordinary single-topic query can still return valid citations.
                row["exact"] = not s.team
            if s.team:
                selected = {
                    (c.split(":")[1].removeprefix("中华人民共和国"), num)
                    for c in s.team.initial
                    for (key, label), num in nums.items()
                    if label == c.split(":")[-1] and lib.docs[key]["title"] == c.split(":")[1]
                }
                row.update(
                    task_count=len(s.team.points),
                    law_searches=(len(s.team.points) if per_topic else 1 + len(s.team.followups)),
                    initial=s.team.initial,
                    initial_hit_count=len(gold & selected),
                    first_all=gold <= selected,
                    followups=s.team.followups,
                    recovered=[p.label for p in s.team.points if p.source == "followup"],
                    pages=sum(bool(p.pdf_page) for p in s.team.points),
                    cases=len(s.team.case_titles),
                )
            else:
                row["first_all"] = row["exact"]
            if observe:
                row.update(
                    scope=s.team.scope if s.team else "",
                    steps=[
                        dict(
                            label=p.label,
                            trigger=p.trigger,
                            source=p.source,
                            citation=p.citation,
                            page=p.pdf_page,
                        )
                        for p in (s.team.points if s.team else [])
                    ],
                    phase=s.phase.value,
                    question=c["question"],
                    industry=c["industry"],
                    as_of=c["as_of"],
                    target=sorted(gold),
                )
                observe(row)
            rows.append(row)
    summary = {}
    for group in {r["group"] for r in rows}:
        group_rows = [r for r in rows if r["group"] == group]
        summary[group] = dict(
            n=len(group_rows),
            all_targets=sum(r["exact"] for r in group_rows),
            p50=median(r["ms"] for r in group_rows),
            calls=sum(r["calls"] for r in group_rows),
        )
        if group == "complex":
            summary[group].update(
                first_all=sum(r["first_all"] for r in group_rows),
                teams=sum("initial" in r for r in group_rows),
                followups=sum(len(r.get("followups", [])) for r in group_rows),
                recovered=sum(len(r.get("recovered", [])) for r in group_rows),
            )
        if all("scope_correct" in r for r in group_rows):
            summary[group]["correct_scope"] = sum(r["scope_correct"] for r in group_rows)
        if group == "boundary":
            summary[group]["no_false_activation"] = summary[group].pop("all_targets")
        if group not in ("guard", "boundary"):
            for k in ["precision", "recall"]:
                summary[group][k] = round(mean(r[k] for r in group_rows), 4)
    return dict(
        mode=mode,
        baseline=baseline,
        no_followup=no_followup or per_topic,
        per_topic=per_topic,
        limit=4,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        summary=summary,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["bm25", "hybrid"], default="hybrid")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--group", default="all")
    p.add_argument("--no-followup", action="store_true")
    p.add_argument(
        "--per-topic",
        action="store_true",
        help="Static comparison, query each recognized topic once",
    )
    p.add_argument(
        "--baseline",
        action="store_true",
        help="Use the original integrated route without team tasks",
    )
    p.add_argument(
        "--suite",
        choices=["team", "team_variants", "team_challenge", "team_natural", "team_holdout"],
        default="team",
    )
    args = p.parse_args()
    logging.disable(logging.INFO)
    report = run(args.mode, args.group, args.suite, args.baseline, args.no_followup, args.per_topic)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(report["summary"])
