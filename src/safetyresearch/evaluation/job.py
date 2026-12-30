"""Paired offline regression runner. Run in a dedicated process, never an API worker."""

import argparse
import hashlib
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from ..config import PROJECT_ROOT
from ..tools.dense import REVISION
from . import grounding, team

BASE = Path(__file__).with_name("job_baseline.json")
SAMPLE = Path(__file__).with_name("job_sample.json")
DATA = PROJECT_ROOT / "data" / "eval"
SUITES = ("team", "team_holdout", "team_variants", "team_challenge", "team_natural")
CHECKS = ("grounding", "grounding_holdout", "grounding_final")
QUICK = {"team": ["T15", "T25"], "team_holdout": ["H02", "H05", "H13", "H17"]}
PLANS = {"quick": QUICK, "focus": {"team_holdout": None}, "full": dict.fromkeys(SUITES)}
MODES = {"plain": {"baseline": True}, "split": {"no_followup": True}, "current": {}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    src = Path(__file__).resolve().parents[1]
    code = hashlib.sha256()
    for path in sorted(src.rglob("*.py")):
        code.update(path.relative_to(src).as_posix().encode())
        code.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return {
        "code": code.hexdigest(),
        "corpus": digest(src / "knowledge" / "official.jsonl"),
        "passages": digest(src / "knowledge" / "passages.jsonl"),
        "bge": REVISION,
        "baseline": digest(BASE),
    }


def changes(old, new):
    issues = []
    if old["exact"] and not new["exact"]:
        issues.append("原通过题未通过")
    if old.get("scope_correct") and not new.get("scope_correct"):
        issues.append("专题路由退步")
    if new["target"]:
        gold = set(map(tuple, new["target"]))

        def missing(r):
            return gold - set(map(tuple, r["got"]))

        if missing(new) - missing(old):
            issues.append("丢失原有目标条文")
        if len(set(map(tuple, new["got"])) - gold) > len(set(map(tuple, old["got"])) - gold):
            issues.append("额外引用增多，需复核")
    return issues


def diagnose(row, split):
    if row["group"] == "boundary":
        return "未误启专题" if row["exact"] else "误启专题"
    if row["group"] == "guard":
        return "按预期拒判" if row["exact"] else "拒判异常"
    if row["exact"]:
        if not split["exact"] and row.get("recovered"):
            return "补查找全"
        return "已找全"
    if not row["steps"] and row["group"] == "complex":
        return "未启用分项，检查路由"
    if row["first_all"]:
        return "初检命中，检查核验与采用"
    if row.get("followups"):
        return "补查后仍有缺口"
    return "检索遗漏，检查拆分和排序"


def collect(suite, runs, frozen):
    index = {}
    for key in MODES:
        r = runs[key]
        if r["sha256"] != frozen["sha256"] or r["mode"] != "hybrid" or r["limit"] != 4:
            raise ValueError("题集或检索配置变更，请核对基线")
        index[key] = {x["id"]: x for x in r["rows"]}
        if len(index[key]) != len(r["rows"]) or not index[key]:
            raise ValueError("题号重复或无结果")
        if any(x["calls"] or x["phase"] != "DONE" for x in r["rows"]):
            raise ValueError("不满足离线回放条件")
    if any(entries.keys() != index["current"].keys() for entries in index.values()):
        raise ValueError("配对题目不同")
    rows = []
    for key, row in index["current"].items():
        old = frozen["rows"][key]
        split = index["split"][key]
        issues = changes(old, row)
        rows.append(
            {
                **row,
                "suite": suite,
                "previous": old,
                "compare": {
                    mode: {k: idx[key][k] for k in ("got", "exact", "ms")}
                    for mode, idx in index.items()
                },
                "diagnosis": diagnose(row, split),
                "regressions": issues,
                "improved": not old["exact"] and row["exact"],
            }
        )
    return rows


def summarize(rows):
    if not rows:
        raise ValueError("没有样本")
    complex_rows = [r for r in rows if r["group"] == "complex"]
    scores = {}
    for key in MODES:
        results = [r["compare"][key] for r in complex_rows]
        latency = sorted(x["ms"] for x in results)
        scores[key] = {
            "n": len(results),
            "found": sum(x["exact"] for x in results),
            "p50": round(median(latency), 1),
            "p95": latency[math.ceil(0.95 * len(latency)) - 1],
        }
    groups = {}
    for key in ("complex", "simple", "guard", "boundary"):
        subset = [r for r in rows if r["group"] == key]
        if subset:
            groups[key] = dict(
                n=len(subset),
                passed=sum(r["exact"] for r in subset),
                previous=sum(r["previous"]["exact"] for r in subset),
            )
    return dict(
        scores=scores,
        groups=groups,
        followups=sum(len(r.get("followups", [])) for r in complex_rows),
        recovered=sum(r["diagnosis"] == "补查找全" for r in complex_rows),
        improved=sum(r["improved"] for r in rows),
        regressions=sum(bool(r["regressions"]) for r in rows),
    )


def check_sentences(frozen):
    out = []
    for name in CHECKS:
        result = grounding.run(DATA / (name + ".jsonl"))
        base = frozen[name]
        if result["sha256"] != base["sha256"]:
            raise ValueError("释义题集与基线不同")
        for p in result["rows"]:
            old = base["scores"][p["id"]]
            c = p["current"]
            out.append(
                {k: p[k] for k in ("id", "category", "quote", "faithful", "distorted")}
                | dict(
                    suite=name,
                    **c,
                    regressed=bool(
                        (not old[0] and c["false_reject"]) or (not old[1] and c["miss"])
                    ),
                )
            )
    return out


def protect_release(rows, checks, release):
    """Don't let later builds silently lose a fix that the older comparison lacked."""
    index = {(r["suite"], r["id"]): r for r in release["rows"]}
    for row in rows:
        ref = index[row["suite"], row["id"]]
        for reason in changes(ref, row):
            if reason not in row["regressions"]:
                row["regressions"].append(reason)
    previous = {(p["suite"], p["id"]): p for p in release["checks"]}
    for p in checks:
        old = previous[p["suite"], p["id"]]
        if any(p[k] and not old[k] for k in ("miss", "false_reject")):
            p["regressed"] = True


def run(plan, progress=None):
    base = json.loads(BASE.read_text(encoding="utf8"))
    files = PLANS[plan]
    expected = {k: set(keys or base["suites"][k]["rows"]) for k, keys in files.items()}
    total = sum(map(len, expected.values())) * len(MODES)
    rows = []
    done = 0
    snapshot = fingerprint()
    for suite, cases in files.items():
        paired = {}
        for mode, flags in MODES.items():

            def report(row, mode=mode, suite=suite):
                nonlocal done
                done += 1
                if progress:
                    progress(dict(done=done, total=total, mode=mode, suite=suite, case=row["id"]))

            paired[mode] = team.run(suite=suite, case_ids=cases, observe=report, **flags)
            if {r["id"] for r in paired[mode]["rows"]} != expected[suite]:
                raise ValueError("缺少配对样本")
        rows.extend(collect(suite, paired, base["suites"][suite]))
    checks = check_sentences(base["checks"])
    release = json.loads(SAMPLE.read_text(encoding="utf8"))
    if any(release["datasets"][k] != base["suites"][k]["sha256"] for k in files):
        raise ValueError("发布快照与基线题集不匹配")
    protect_release(rows, checks, release)
    summary = summarize(rows)
    if fingerprint() != snapshot:
        raise RuntimeError("代码或语料发生变化，请重跑")
    return dict(
        schema=1,
        plan=plan,
        completed=datetime.now(timezone.utc).isoformat(),
        version=base["version"],
        fingerprint=snapshot,
        datasets={k: base["suites"][k]["sha256"] for k in files},
        gate=not summary["regressions"] and not any(r["regressed"] for r in checks),
        summary=summary,
        rows=rows,
        checks=checks,
        runs=done,
        model_calls=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", choices=PLANS, default="quick")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error("请指定未使用的 JSON 文件名")
    logging.disable(logging.INFO)

    def emit(item):
        print(json.dumps(item), flush=True)

    result = run(args.plan, emit if args.progress else None)
    with args.output.open("x", encoding="utf8") as fp:
        json.dump(result, fp, ensure_ascii=False, separators=(",", ":"))
    if not args.progress:
        print(json.dumps(dict(summary=result["summary"], gate=result["gate"]), ensure_ascii=False))
    return 0 if result["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
