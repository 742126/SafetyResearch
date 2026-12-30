"""评测指标：引用 P/R/F1、原因覆盖度、风险等级一致性与 Cohen's Kappa。"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Sequence

from ..domain.citation import parse_citation

HIGH_RISK = {"重大", "较大"}


def citation_prf(predicted: Iterable[str], gold: Iterable[str]) -> dict[str, float]:
    pred, gold_set = set(predicted), set(gold)
    tp = len(pred & gold_set)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold_set) if gold_set else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "citation_precision": round(precision, 4),
        "citation_recall": round(recall, 4),
        "citation_f1": round(f1, 4),
    }


def doc_key(citation: str) -> str:
    """把条款级引用折叠到文档级，用于更宽松的引用评测。"""
    parsed = parse_citation(citation)
    if parsed is None:
        return citation
    return f"{parsed.kind}:{parsed.parts[0]}"


def citation_prf_by_doc(predicted: Iterable[str], gold: Iterable[str]) -> dict[str, float]:
    """文档级引用 P/R/F1：只要引用了正确的法规/标准文档即算命中。"""
    result = citation_prf({doc_key(c) for c in predicted}, {doc_key(c) for c in gold})
    return {
        "doc_precision": result["citation_precision"],
        "doc_recall": result["citation_recall"],
        "doc_f1": result["citation_f1"],
    }


def cause_coverage(predicted: Iterable[str], gold: Iterable[str]) -> float:
    gold_set = set(gold)
    if not gold_set:
        return 1.0
    return round(len(gold_set & set(predicted)) / len(gold_set), 4)


def risk_binary(level: str) -> str:
    return "high" if level in HIGH_RISK else "low"


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """两个标注序列的一致度；单标签或完全一致时返回 1.0。"""
    if not labels_a or len(labels_a) != len(labels_b):
        return 0.0
    n = len(labels_a)
    categories = sorted(set(labels_a) | set(labels_b))
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    count_a, count_b = Counter(labels_a), Counter(labels_b)
    expected = sum((count_a[c] / n) * (count_b[c] / n) for c in categories)
    if expected >= 1.0:
        return 1.0
    return round((observed - expected) / (1 - expected), 4)


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    rounds: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> list[float]:
    """对场景级指标做有放回 bootstrap，返回均值的百分位 CI。

    注意：CI 只刻画“从同分布场景集中抽样”的不确定性，不覆盖 LLM 生成波动、
    标注者分歧或语料偏差；离线确定性规则下重采样的是场景本身。
    """
    n = len(values)
    if n == 0:
        return [0.0, 0.0]
    if n == 1:
        value = round(float(values[0]), 4)
        return [value, value]
    rng = random.Random(seed)
    samples = list(values)
    means: list[float] = []
    for _ in range(rounds):
        total = 0.0
        for _ in range(n):
            total += rng.choice(samples)
        means.append(total / n)
    means.sort()
    alpha = (1 - confidence) / 2
    lower_index = min(rounds - 1, max(0, int(alpha * rounds)))
    upper_index = min(rounds - 1, max(0, int((1 - alpha) * rounds) - 1))
    return [round(means[lower_index], 4), round(means[upper_index], 4)]
