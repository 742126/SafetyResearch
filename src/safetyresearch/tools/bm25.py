"""BM25 检索工具（离线、无外部依赖服务）。"""

from __future__ import annotations

from pathlib import Path

from rank_bm25 import BM25Plus

from ..domain.text import tokenize
from ..logging_utils import get_logger
from ..models import Evidence
from .corpus import load_corpus
from .dense import DenseIndex

logger = get_logger(__name__)


class CorpusIndex:
    """把语料建成内存 BM25 索引，支持按行业加权。"""

    def __init__(self, documents: list[Evidence]) -> None:
        self.documents = documents
        self.texts = [f"{d.title} {d.section} {d.text} {d.industry}" for d in documents]
        self._corpus_tokens = [tokenize(text) for text in self.texts]
        self.dense = DenseIndex()
        self._bm25 = BM25Plus(self._corpus_tokens) if self._corpus_tokens else None

    @classmethod
    def from_dir(
        cls, corpus_path: Path, extra_documents: list[Evidence] | None = None
    ) -> CorpusIndex:
        docs = load_corpus(Path(corpus_path))
        if extra_documents:
            docs.extend(extra_documents)
        return cls(docs)

    @property
    def size(self) -> int:
        return len(self.documents)

    def _industry_boost(self, document: Evidence, industry: str | None) -> float:
        if not industry or industry == "通用" or document.industry == "通用":
            return 1.0
        if document.industry == industry or industry in document.industry:
            return 1.15
        if document.industry in industry:
            return 1.10
        return 0.92

    def lexical_scores(self, query: str, industry: str | None) -> dict[int, float]:
        terms = set(tokenize(query))
        if not terms or not self._bm25:
            return {}
        scores = self._bm25.get_scores(tokenize(query))
        # BM25Plus 对零重叠文档也存在常数项，避免其靠行业加权进入候选。
        return {
            i: float(score) * self._industry_boost(self.documents[i], industry)
            for i, score in enumerate(scores)
            if not terms.isdisjoint(self._corpus_tokens[i])
        }

    def search(
        self, query: str, *, top_k: int = 6, industry: str | None = None
    ) -> list[Evidence]:
        if not self._bm25 or not self.documents:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            range(len(self.documents)),
            key=lambda i: scores[i] * self._industry_boost(self.documents[i], industry),
            reverse=True,
        )
        results: list[Evidence] = []
        for index in ranked[: max(1, top_k)]:
            doc = self.documents[index]
            item = doc.model_copy(deep=True)
            item.id = ""
            item.score = round(float(scores[index]), 4)
            results.append(item)
        return results

    def citation_exists(self, citation: str) -> bool:
        return any(d.citation == citation for d in self.documents)
