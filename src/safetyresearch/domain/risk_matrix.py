"""5×5 风险矩阵：可能性 × 严重度 → 风险值与等级。"""

from __future__ import annotations

LEVELS: list[tuple[int, str]] = [
    (20, "重大"),
    (15, "较大"),
    (9, "一般"),
    (4, "低"),
    (1, "可接受"),
]

LEVEL_ORDER = ["可接受", "低", "一般", "较大", "重大"]


def clamp(value: int, low: int = 1, high: int = 5) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = low
    return max(low, min(high, value))


def risk_score(likelihood: int, severity: int) -> int:
    return clamp(likelihood) * clamp(severity)


def risk_level(score: int) -> str:
    for threshold, label in LEVELS:
        if score >= threshold:
            return label
    return "可接受"


def level_rank(label: str) -> int:
    return LEVEL_ORDER.index(label) if label in LEVEL_ORDER else 0


def max_level(labels: list[str]) -> str:
    return max(labels, key=level_rank) if labels else "可接受"


def matrix_table() -> list[list[str]]:
    """返回 5×5 矩阵（行=严重度 5→1，列=可能性 1→5），供文档/报表使用。"""
    rows: list[list[str]] = []
    for severity in range(5, 0, -1):
        row = [f"S{severity}"]
        for likelihood in range(1, 6):
            score = risk_score(likelihood, severity)
            row.append(f"{score}/{risk_level(score)}")
        rows.append(row)
    return rows
