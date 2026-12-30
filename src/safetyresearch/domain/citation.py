"""引用 ID 规范：LAW / STD / ACC / DOC 四类，可解析、可校验、可排序。

格式：
    LAW:<法规名>:<版本>:<条款>   （4 段）
    STD:<标准号>:<条款>          （3 段）
    ACC:<报告ID>:<章节>          （3 段）
    DOC:<文档ID>:<章节>          （3 段）
"""

from __future__ import annotations

from dataclasses import dataclass

KINDS: dict[str, int] = {"LAW": 4, "STD": 3, "ACC": 3, "DOC": 3}


@dataclass(frozen=True)
class Citation:
    kind: str
    parts: tuple[str, ...]

    @property
    def raw(self) -> str:
        return ":".join((self.kind, *self.parts))

    def __str__(self) -> str:  # pragma: no cover - 便捷
        return self.raw


def parse_citation(raw: str) -> Citation | None:
    """解析引用；格式不合法返回 None（不会抛异常）。"""
    if not raw or not isinstance(raw, str):
        return None
    segments = [s.strip() for s in raw.split(":")]
    kind = segments[0].upper()
    expected = KINDS.get(kind)
    if expected is None or len(segments) != expected:
        return None
    parts = tuple(segments[1:])
    if any(not p for p in parts):
        return None
    for part in parts:
        if any(ch in part for ch in "\n\r\t"):
            return None
    return Citation(kind=kind, parts=parts)


def is_valid_citation(raw: str) -> bool:
    return parse_citation(raw) is not None


def build_citation(kind: str, *parts: str) -> str:
    kind = kind.upper()
    expected = KINDS.get(kind)
    if expected is None:
        raise ValueError(f"未知引用类型: {kind}")
    cleaned = [str(p).strip() for p in parts]
    if len(cleaned) != expected - 1 or any(not p for p in cleaned):
        raise ValueError(f"{kind} 需要 {expected - 1} 段内容，收到 {cleaned}")
    return ":".join((kind, *cleaned))


def normalize_citation(raw: str) -> str | None:
    parsed = parse_citation(raw)
    return parsed.raw if parsed else None


def citation_sort_key(raw: str) -> tuple[int, str]:
    order = {"LAW": 0, "STD": 1, "DOC": 2, "ACC": 3}
    parsed = parse_citation(raw)
    kind = parsed.kind if parsed else "DOC"
    return (order.get(kind, 9), raw)


AUTHORITY_ORDER = [
    "法律",
    "行政法规",
    "部门规章",
    "国家标准",
    "行业标准",
    "事故报告",
    "企业文档",
]


def authority_rank(authority: str) -> int:
    """效力级别排序键：法律 > 行政法规 > 部门规章 > 国家标准 > 行业标准 > 事故 > 企业文档。"""
    return AUTHORITY_ORDER.index(authority) if authority in AUTHORITY_ORDER else len(
        AUTHORITY_ORDER
    )
