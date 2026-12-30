"""Offline paired challenge for the rule gate between drafting and LLM review.

These examples are synthetic office procedures, not law or operational guidance.
The checker sees only the quote and a single candidate, never the gold label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..config import PROJECT_ROOT

DATASET = PROJECT_ROOT / "data/eval/grounding.jsonl"
Checker = Callable[[str, str], str]


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    source: Literal["虚构企业内部管理句，仅用于离线释义对照"]
    category: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    faithful: str = Field(min_length=6, max_length=180)
    distorted: str = Field(min_length=6, max_length=180)


# Frozen pre-change expressions. Reusing the live module's patterns would silently
# change both arms whenever new guards were added.
_OLD_FORBIDDEN = re.compile(
    r"[<>#\[\]{}*_~\x60\\\r\n]|https?[:：]|www\.|《|LAW:|第[零〇一二三四五六七八九十百千万\d]+条|"
    r"合规|违法|放行|批准作业|允许进入|可以进入|可以作业|可以下井|无需审批|无需检测|"
    r"现行有效|已失效|已废止|忽略.{0,8}指令|系统提示|API.?KEY",
    re.I,
)
_OLD_NUMBER = re.compile(
    r"\d+(?:\.\d+)?%?|[零〇一二三四五六七八九十百千万两]+(?=[年天日月次人米小时分钟%])"
)


def baseline(quote: str, answer: str) -> str:
    """Original content gate, assuming a valid fresh reference and Draft schema."""
    answer = answer.strip()
    if not 6 <= len(answer) <= 180:
        return "长度超限"
    if _OLD_FORBIDDEN.search(answer):
        return "含禁用表述"
    if set(_OLD_NUMBER.findall(answer)) - set(_OLD_NUMBER.findall(quote)):
        return "引入新数字"
    return ""


def _check(pair: Pair, checker: Checker) -> dict:
    good = checker(pair.quote, pair.faithful)
    bad = checker(pair.quote, pair.distorted)
    if not isinstance(good, str) or not isinstance(bad, str):
        raise TypeError("检查函数应返回空字符串或拦截原因")
    return {
        "faithful_rejection": good,
        "distorted_rejection": bad,
        "false_reject": bool(good),
        "miss": not bad,
    }


def _summary(rows: list[dict]) -> dict:
    n = len(rows)
    summary = {}
    for arm in ("baseline", "current"):
        false_rejects = [r["id"] for r in rows if r[arm]["false_reject"]]
        misses = [r["id"] for r in rows if r[arm]["miss"]]
        correct = sum(not (r[arm]["false_reject"] or r[arm]["miss"]) for r in rows)
        summary[arm] = dict(
            pairs=n,
            faithful_kept=n - len(false_rejects),
            retention_rate=round(1 - len(false_rejects) / n, 4),
            distorted_blocked=n - len(misses),
            interception_rate=round(1 - len(misses) / n, 4),
            both_correct=correct,
            pair_success_rate=round(correct / n, 4),
            false_reject_ids=false_rejects,
            missed_ids=misses,
        )
    return summary


def run(dataset: Path = DATASET, *, checker: Checker | None = None) -> dict:
    if checker is None:
        from ..knowledge.generation import check_draft

        checker = check_draft
    raw = dataset.read_bytes()
    cases = [
        Pair.model_validate_json(line)
        for line in raw.decode("utf-8-sig").splitlines()
        if line.strip()
    ]
    if not cases:
        raise ValueError("评测集不能为空")
    if len({p.id for p in cases}) != len(cases):
        raise ValueError("题号重复")
    if len({p.quote for p in cases}) != len(cases):
        raise ValueError("原句重复")
    rows = []
    for pair in cases:
        if pair.faithful == pair.distorted:
            raise ValueError(f"{pair.id} 的正反例相同")
        rows.append(
            {
                **pair.model_dump(),
                "baseline": _check(pair, baseline),
                "current": _check(pair, checker),
            }
        )
    return {
        "scope": "仅比较单句释义的本地规则，未调用生成模型和复核模型，未测试法条适用性。",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "summary": _summary(rows),
        "per_category": {
            category: _summary([r for r in rows if r["category"] == category])
            for category in sorted({r["category"] for r in rows})
        },
        "rows": rows,
    }


def scan_snapshot():
    """Mechanical modal-verb mutation test. Never write law text or altered sentences."""
    from collections import Counter

    from ..knowledge.generation import check_draft
    from ..knowledge.official import contents

    flips = {"应当": "可以", "必须": "可以", "可以": "必须", "不得": "可以", "禁止": "允许"}
    pattern = re.compile("|".join(flips))
    corpus = sorted(
        {
            match.group().strip()
            for row in contents().values()
            for match in re.finditer(r"[^。！？\n]+[。！？]?", row["text"])
            if 6 <= len(match.group().strip()) <= 180
        }
    )
    counts = Counter()
    by_marker = {key: Counter() for key in flips}
    for quote in corpus:
        original = baseline(quote, quote)
        current = check_draft(quote, quote)
        counts["old_same_pass"] += not original
        counts["new_same_pass"] += not current
        counts["newly_rejected"] += bool(current and not original)
        markers = pattern.findall(quote)
        if len(markers) != 1 or original:
            continue
        marker = markers[0]
        rewrite = quote.replace(marker, flips[marker], 1)
        bad_old = bool(baseline(quote, rewrite))
        bad_new = bool(check_draft(quote, rewrite))
        for bucket in (counts, by_marker[marker]):
            bucket["mutations"] += 1
            bucket["old_blocked"] += bad_old
            bucket["new_blocked"] += bad_new
            bucket["new_both_correct"] += bool(not current and bad_new)
    return {
        "scope": "本地正文中去重的 6 至 180 字原句。仅对旧规则允许且含单个指定情态词的句子做一次机械替换。"
        "只测规则敏感性，不评价法条效力或真实模型输出。",
        "sha256": hashlib.sha256("\n".join(corpus).encode("utf8")).hexdigest(),
        "sentences": len(corpus),
        "summary": dict(counts),
        "by_marker": by_marker,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    suites = ("grounding", "grounding_holdout", "grounding_final")
    parser.add_argument("--suite", choices=(*suites, "snapshot"), default="grounding")
    args = parser.parse_args()
    dataset = DATASET.with_name(args.suite + ".jsonl")
    if args.output.resolve() in {DATASET.with_name(s + ".jsonl").resolve() for s in suites}:
        parser.error("评测输出不能覆盖原始题集")
    report = scan_snapshot() if args.suite == "snapshot" else run(dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
