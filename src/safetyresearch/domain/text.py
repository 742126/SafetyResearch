"""文本处理基础工具：中文 bigram、句切分、包含度计算。"""

from __future__ import annotations

import re

_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")
_SENT_SPLIT_RE = re.compile(r"[。；;！!？?\n]+")
_WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS_RE.sub("", (text or "").lower())


def han_chars(text: str) -> list[str]:
    return _HAN_RE.findall(text or "")


def bigrams(text: str) -> set[str]:
    """中文二元组 + 英文词，用于轻量语义重合度。"""
    norm = normalize(text)
    chars = han_chars(norm)
    grams = {"".join(chars[i : i + 2]) for i in range(max(0, len(chars) - 1))}
    grams.update(w.lower() for w in _ASCII_WORD_RE.findall(norm))
    return {g for g in grams if g}


def containment(part: str, whole: str) -> float:
    """part 的 bigram 有多大比例出现在 whole 中（0~1）。"""
    p = bigrams(part)
    if not p:
        return 0.0
    return len(p & bigrams(whole)) / len(p)


def tokenize(text: str) -> list[str]:
    """BM25 分词：汉字单字 + 二元组 + 英文/数字词。"""
    norm = normalize(text)
    chars = han_chars(norm)
    tokens = list(chars)
    tokens.extend("".join(chars[i : i + 2]) for i in range(max(0, len(chars) - 1)))
    tokens.extend(w.lower() for w in _ASCII_WORD_RE.findall(norm))
    return tokens or ["_empty_"]


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text or "")]
    return [p for p in parts if len(p) >= 8]
