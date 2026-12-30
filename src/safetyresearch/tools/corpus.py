"""语料加载与校验：把 JSONL/JSON 语料变成 Evidence 列表。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..domain.citation import build_citation, is_valid_citation
from ..logging_utils import get_logger
from ..models import Evidence, SourceType

logger = get_logger(__name__)

_DEFAULT_AUTHORITY = {
    "LAW": "法律",
    "STD": "国家标准",
    "ACC": "事故报告",
    "DOC": "企业文档",
}


def _derive_citation(record: dict[str, Any]) -> str:
    source_type = str(record.get("source_type", "DOC")).upper()
    section = str(record.get("section") or "正文")
    doc_id = str(record.get("doc_id") or "DOC-UNKNOWN")
    if source_type == "LAW":
        name = str(record.get("name") or record.get("title") or doc_id)
        version = str(record.get("version") or "未标注")
        return build_citation("LAW", name, version, section)
    if source_type == "STD":
        number = str(record.get("standard_no") or doc_id)
        return build_citation("STD", number, section)
    if source_type == "ACC":
        return build_citation("ACC", doc_id, section)
    return build_citation("DOC", doc_id, section)


def _to_evidence(record: dict[str, Any], origin: str) -> Evidence:
    payload = dict(record)
    payload.setdefault("source_type", "DOC")
    payload["source_type"] = SourceType(str(payload["source_type"]).upper())
    citation = str(payload.get("citation") or "").strip()
    if not citation:
        citation = _derive_citation(payload)
    if not is_valid_citation(citation):
        raise ValueError(
            f"语料 {origin} 的引用格式不合法: {citation!r}"
            "（应为 LAW:x:y:z / STD:x:y / ACC:x:y / DOC:x:y）"
        )
    payload["citation"] = citation
    if not payload.get("doc_id"):
        payload["doc_id"] = f"{payload['source_type'].value}-{abs(hash(citation)) % 10000:04d}"
    if not payload.get("title"):
        payload["title"] = payload["doc_id"]
    payload.setdefault("authority", _DEFAULT_AUTHORITY.get(payload["source_type"].value, ""))
    payload.setdefault("demo", True)
    known = set(Evidence.model_fields.keys())
    return Evidence(**{k: v for k, v in payload.items() if k in known})


def load_corpus(corpus_path: Path) -> list[Evidence]:
    """读取目录下所有 *.jsonl / *.json。语料缺失时返回空列表并告警。"""
    corpus_path = Path(corpus_path)
    documents: list[Evidence] = []
    if not corpus_path.exists():
        logger.warning("语料目录不存在: %s", corpus_path)
        return documents

    for file in sorted(corpus_path.glob("*.jsonl")):
        with file.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{file.name}:{lineno} 不是合法 JSON: {exc}") from exc
                documents.append(_to_evidence(record, f"{file.name}:{lineno}"))

    for file in sorted(corpus_path.glob("*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        records = data.get("documents", []) if isinstance(data, dict) else data
        for index, record in enumerate(records):
            documents.append(_to_evidence(record, f"{file.name}#{index}"))

    logger.info("语料加载完成：%d 条证据", len(documents))
    return documents
