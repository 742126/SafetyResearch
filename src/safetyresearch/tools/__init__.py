"""工具层：语料加载与 BM25 检索。"""

from .bm25 import CorpusIndex
from .corpus import load_corpus

__all__ = ["CorpusIndex", "load_corpus"]
