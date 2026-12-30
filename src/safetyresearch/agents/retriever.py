"""Retriever Agent：多路检索，先按行业筛选、按文档去重。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..domain.text import normalize
from ..knowledge import official
from ..models import Evidence, RunState, SubQuestion
from ..tools.dense import VectorUnavailable
from ..tools.ranking import compatible, rank
from ..tools.security import sanitize_evidence
from . import team
from .base import Agent


class Retriever(Agent):
    name = "retriever"
    allowed_tools: list[str] = ["bm25_search", "dense_search", "rrf", "maxsim"]
    output_schema = "list[Evidence]"

    def retrieve(
        self, state: RunState, questions: list[SubQuestion], top_k: int | None = None
    ) -> list[Evidence]:
        if state.evidence_source == "official":
            limit = top_k or self.settings.retrieve_top_k
            retrieve = team.collect if state.team else official.retrieve
            try:
                return retrieve(state, questions, limit, self.emit)
            except VectorUnavailable:
                if not state.integrated or state.retrieval_mode == "bm25":
                    raise
                state.retrieval_mode = "bm25"
                self.emit("retrieve.fallback", "向量模型不可用，改用关键词检索")
                return retrieve(state, questions, limit, self.emit)
        if self.index is None:
            self.emit("retrieve.skip", "索引未初始化")
            return []
        top_k = top_k or self.settings.retrieve_top_k

        def fetch(question: SubQuestion) -> tuple[SubQuestion, list[Evidence]]:
            query = " ".join([question.text, *question.focus_keywords])
            hits = rank(self.index, query, state.industry, top_k=top_k, mode=state.retrieval_mode)
            return question, hits[state.retrieval_mode]

        self.emit("retrieve.mode", f"{state.retrieval_mode} · top_k={top_k}")
        # 子问题之间相互独立，可并行检索；BM25 只读，合并仍在主线程串行完成
        if len(questions) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(questions))) as pool:
                batches = list(pool.map(fetch, questions))
            self.emit("retrieve.parallel", f"并发子问题 {len(questions)} 个")
        else:
            batches = [fetch(question) for question in questions]

        collected: list[Evidence] = []
        seen: set[tuple[str, str]] = set()
        flagged: set[str] = set()
        for question, hits in batches:
            self.emit("retrieve", f"{question.id}: {len(hits)} 条命中")
            for raw_hit in hits:
                hit, injection_flags = sanitize_evidence(raw_hit)
                if injection_flags:
                    flagged.add(hit.citation)
                    self.emit(
                        "security.injection",
                        f"{hit.citation} 命中 {','.join(injection_flags)}，已隔离指令片段",
                    )
                key = (hit.doc_id, hit.section)
                if key in seen:
                    continue
                seen.add(key)
                collected.append(hit)
        if flagged:
            self.emit("security.injection_summary", f"风险证据 {len(flagged)} 条")
        self.emit("retrieve.done", f"新增候选证据 {len(collected)} 条")
        return collected

    _industry_compatible = staticmethod(compatible)

    @staticmethod
    def merge(state: RunState, items: list[Evidence]) -> int:
        """把新证据合并进 state，按标题+章节去重并分配稳定 ID。"""
        existing = {(e.doc_id, e.section) for e in state.evidence}
        existing_text = {normalize(e.text) for e in state.evidence}
        added = 0
        for item in items:
            key = (item.doc_id, item.section)
            if key in existing or normalize(item.text) in existing_text:
                continue
            item.id = f"E{len(state.evidence) + 1:03d}"
            state.evidence.append(item)
            existing.add(key)
            existing_text.add(normalize(item.text))
            added += 1
        return added
