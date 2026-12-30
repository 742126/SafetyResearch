"""知识入库：把 Markdown / 纯文本切块后写成统一 JSONL 语料。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..domain.citation import build_citation
from ..models import SourceType

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.M)
_MAX_CHARS = 800


def _split_long(text: str, max_chars: int = _MAX_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[。；;！!？?])", text)
    chunks: list[str] = []
    buffer = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(buffer) + len(sentence) > max_chars and buffer:
            chunks.append(buffer)
            buffer = sentence
        else:
            buffer += sentence
    if buffer:
        chunks.append(buffer)
    return chunks or [text[:max_chars]]


def ingest_text(
    text: str,
    *,
    doc_id: str,
    title: str,
    source_type: str = "DOC",
    industry: str = "通用",
    version: str = "",
    effective_date: str = "",
) -> list[dict[str, Any]]:
    """按 Markdown 标题切块；无标题时按长度切块。"""
    source_type = source_type.upper()
    sections: list[tuple[str, str]] = []
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        sections.append(("正文", text.strip()))
    else:
        for index, match in enumerate(matches):
            heading = match.group(2).strip()
            start = match.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            if body:
                sections.append((heading, body))

    records: list[dict[str, Any]] = []
    for section, body in sections:
        for piece in _split_long(body):
            if source_type == "LAW":
                citation = build_citation("LAW", title, version or "未标注", section)
            elif source_type == "STD":
                citation = build_citation("STD", doc_id, section)
            elif source_type == "ACC":
                citation = build_citation("ACC", doc_id, section)
            else:
                citation = build_citation("DOC", doc_id, section)
            records.append(
                {
                    "doc_id": doc_id,
                    "source_type": SourceType(source_type).value,
                    "title": title,
                    "version": version,
                    "effective_date": effective_date,
                    "industry": industry,
                    "section": section,
                    "text": piece,
                    "citation": citation,
                    "demo": False,
                }
            )
    return records


def write_jsonl(records: list[dict[str, Any]], output: Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output
