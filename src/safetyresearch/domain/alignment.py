"""Conservative extractive alignment. A lexical match alone cannot establish support."""

from __future__ import annotations

import re

from ..models import Evidence, EvidenceSpan
from .equivalence import equivalent_method
from .text import containment

_SENTENCE = re.compile(r"[^。；;！!？?\n]+")
_EXCEPTION = re.compile(r"但|除外|除非|仅限|例外|前提|另有|方可|除.*外|否则|当且仅当")
_NUMBER = re.compile(r"[+\-−]?\d+(?:\.\d+)?%?")
_MODAL = re.compile(r"不得不|不得|禁止|严禁|不应|不可|无需|无须|应当|必须|应|需|未|不")
# Keep case, units, comparison signs and internal whitespace between Latin tokens.
_SPACE = re.compile(r"(?<=[\u4e00-\u9fff，,])\s+|\s+(?=[\u4e00-\u9fff，,])")


def _canonical(text: str) -> str:
    return _SPACE.sub("", text.strip()).replace("，", ",")


def align(text: str, evidence: Evidence, threshold: float) -> tuple[EvidenceSpan | None, str]:
    """Prefer literal alignment. Allow only complete, typed equivalents as a fallback."""
    target = _canonical(text.rstrip("。；;！!？?\n "))
    if not target or not re.search(r"\w", target):
        return None, "声明为空或缺少可核对内容"
    equivalent = None
    best = -1.0
    closest = ""
    for match in _SENTENCE.finditer(evidence.text):
        source = match.group()
        normalized = _canonical(source)
        score = containment(target, normalized)
        if score > best:
            best, closest = score, normalized
        start = match.start() + len(source) - len(source.lstrip())
        if target != normalized and equivalent is None:
            method = equivalent_method(target, normalized)
            if method:
                equivalent = EvidenceSpan(
                    evidence_id=evidence.id,
                    method=method,
                    start=start,
                    end=match.start() + len(source.rstrip()),
                )
        if score < threshold:
            continue
        end = len(source)
        if target != normalized:
            suffix = normalized[len(target) :]
            if (
                not normalized.startswith(target + ",")
                or _EXCEPTION.search(suffix)
                or (target[-1].isdigit() and re.match(r",\d", suffix))
            ):
                continue
            # Map back to original offsets without counting normalized characters.
            end = next(
                m.start()
                for m in re.finditer("[，,]", source)
                if _canonical(source[: m.start()]) == target
            )
        stop = match.start() + len(source[:end].rstrip())
        return EvidenceSpan(evidence_id=evidence.id, start=start, end=stop), ""

    if equivalent is not None:
        return equivalent, ""
    if best < threshold:
        return None, f"证据支持度 {max(0, best):.2f} 低于阈值 {threshold:.2f}"
    if _NUMBER.findall(target) != _NUMBER.findall(closest):
        return None, "数值或顺序与最近原句不一致，需复核"
    if _MODAL.findall(target) != _MODAL.findall(closest):
        return None, "义务、禁止或否定表达与最近原句不一致，需复核"
    return None, "无法对齐原句，请复核主体、条件、单位或改写"
