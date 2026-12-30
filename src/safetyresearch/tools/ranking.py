"""同一候选边界下的词法、语义、RRF 融合与 token 级重排。"""

from __future__ import annotations

from ..models import Evidence, RetrievalMode
from .bm25 import CorpusIndex

POOL = 20
RRF_K = 10
MODES = ("bm25", "dense", "hybrid", "rerank")


def compatible(doc_industry: str, industry: str) -> bool:
    return (
        not doc_industry
        or doc_industry == "通用"
        or not industry
        or industry == "通用"
        or industry in doc_industry
        or doc_industry in industry
    )


def ranks(scores: dict[int, float]) -> dict[int, int]:
    order = sorted(scores, key=lambda i: (-scores[i], i))
    return {i: r for r, i in enumerate(order, 1)}


def fuse(*channels: dict[int, int], depth: int = POOL) -> dict[int, float]:
    result: dict[int, float] = {}
    for channel in channels:
        for i, rank in channel.items():
            if rank <= depth:
                result[i] = result.get(i, 0.0) + 1 / (RRF_K + rank)
    return result


def rank(
    index: CorpusIndex,
    query: str,
    industry: str,
    *,
    top_k: int,
    mode: RetrievalMode | None = None,
) -> dict[str, list[Evidence]]:
    """mode=None 时共享一次查询编码生成所有对照组。"""
    wanted = MODES if mode is None else (mode,)
    results = {name: [] for name in wanted}
    eligible = [i for i, doc in enumerate(index.documents) if compatible(doc.industry, industry)]
    if not eligible or not query.strip() or top_k < 1:
        return results
    scores = {}
    positions = {}
    if mode != "dense":
        lexical = index.lexical_scores(query, industry)
        scores["bm25"] = {i: lexical[i] for i in eligible if i in lexical}
        positions["bm25"] = ranks(scores["bm25"])
    if mode != "bm25":
        similarities, encoded = index.dense.score(index.texts, query)
        scores["dense"] = {i: float(similarities[i]) for i in eligible}
        positions["dense"] = ranks(scores["dense"])
    if mode in (None, "hybrid", "rerank"):
        depth = max(POOL, top_k)
        scores["hybrid"] = fuse(positions["bm25"], positions["dense"], depth=depth)
        positions["hybrid"] = ranks(scores["hybrid"])
        if mode != "hybrid":
            pool = list(positions["hybrid"])[:depth]
            scores["maxsim"] = {i: index.dense.late_score(encoded, i) for i in pool}
            positions["maxsim"] = ranks(scores["maxsim"])
            # 限定在融合前 N，池外条目不能靠前两路分数重新进入。
            combined = fuse(positions["bm25"], positions["dense"], positions["maxsim"], depth=depth)
            scores["rerank"] = {i: combined[i] for i in pool}
            positions["rerank"] = ranks(scores["rerank"])

    for name in wanted:
        for i in list(positions[name])[:top_k]:
            hit = index.documents[i].model_copy(deep=True)
            hit.id = ""
            hit.score = round(scores[name][i], 7)
            hit.metadata["retrieval_mode"] = name
            for channel, order in positions.items():
                if i in order:
                    hit.metadata[f"{channel}_rank"] = str(order[i])
                    hit.metadata[f"{channel}_score"] = str(round(scores[channel][i], 7))
            results[name].append(hit)
    return results
