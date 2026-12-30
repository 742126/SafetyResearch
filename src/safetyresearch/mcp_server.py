"""MCP server：把本地安全语料库暴露为标准化工具（stdio 传输）。

启动：
    python -m safetyresearch.mcp_server

客户端配置示例（Claude Desktop / TRAE 等）：
    {"mcpServers": {"safetyresearch": {
        "command": "safetyresearch-mcp",
        "args": []
    }}}
"""

from __future__ import annotations

import sys
from typing import Any

from .config import Settings
from .domain.citation import is_valid_citation
from .logging_utils import setup_logging
from .tools.bm25 import CorpusIndex
from .tools.security import sanitize_evidence


def search_corpus(
    index: CorpusIndex, query: str, industry: str = "通用", top_k: int = 5
) -> list[dict[str, Any]]:
    hits = index.search(query, top_k=top_k, industry=industry)
    results: list[dict[str, Any]] = []
    for hit in hits:
        safe, flags = sanitize_evidence(hit)
        results.append(
            {
                "citation": safe.citation,
                "title": safe.title,
                "section": safe.section,
                "industry": safe.industry,
                "authority": safe.authority,
                "text": safe.text,
                "score": safe.score,
                "security_flags": flags,
            }
        )
    return results


def get_clause(index: CorpusIndex, citation: str) -> dict[str, Any]:
    for document in index.documents:
        if document.citation == citation:
            safe, flags = sanitize_evidence(document)
            return {
                "found": True,
                "citation": safe.citation,
                "title": safe.title,
                "section": safe.section,
                "authority": safe.authority,
                "effective_date": safe.effective_date,
                "industry": safe.industry,
                "text": safe.text,
                "security_flags": flags,
            }
    return {"found": False, "citation": citation}


def validate_citation(index: CorpusIndex, citation: str) -> dict[str, Any]:
    return {
        "citation": citation,
        "format_valid": is_valid_citation(citation),
        "exists_in_corpus": index.citation_exists(citation),
    }


def build_server(settings: Settings | None = None):
    """构建 FastMCP server；mcp 为可选依赖，未安装时给出明确提示。"""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - 依赖缺失
        raise RuntimeError('未安装 mcp，请执行: pip install -e ".[mcp]"') from exc

    settings = settings or Settings.from_env()
    index = CorpusIndex.from_dir(settings.corpus_path)
    server = FastMCP("safetyresearch-corpus")

    @server.tool()
    def search_safety_corpus(query: str, industry: str = "通用", top_k: int = 5) -> dict[str, Any]:
        """按关键词检索安全法规、标准与事故语料，返回可引用的条款片段。"""
        hits = search_corpus(index, query, industry, top_k)
        return {
            "query": query,
            "industry": industry,
            "count": len(hits),
            "results": hits,
        }

    @server.tool()
    def get_safety_clause(citation: str) -> dict[str, Any]:
        """按引用 ID（如 STD:DEMO-GB-30871:6.2）获取条款原文与元数据。"""
        return get_clause(index, citation)

    @server.tool()
    def validate_safety_citation(citation: str) -> dict[str, Any]:
        """校验引用 ID 格式，并确认其是否存在于本地语料库。"""
        return validate_citation(index, citation)

    return server


def _force_utf8_stdio() -> None:
    """确保 stdio 使用 UTF-8：Windows 管道默认可能是 GBK，会破坏 JSON-RPC。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):  # pragma: no cover - 流不支持重配置
            pass


def main() -> None:
    _force_utf8_stdio()
    setup_logging(stream="stderr")
    build_server().run()


if __name__ == "__main__":  # pragma: no cover
    main()
