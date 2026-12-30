"""Agent 基类：统一持有配置、LLM、检索索引与事件回调。"""

from __future__ import annotations

from collections.abc import Callable

from ..config import Settings
from ..llm import LLMClient
from ..models import RunState, TaskPackage
from ..tools.bm25 import CorpusIndex

EmitFn = Callable[[str, str, str], None]


class Agent:
    name = "agent"
    allowed_tools: list[str] = []

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        index: CorpusIndex | None = None,
        emit: EmitFn | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.index = index
        self._emit = emit

    # ------------------------------------------------------------------
    def emit(self, event: str, detail: str = "") -> None:
        if self._emit:
            self._emit(self.name, event, detail)

    def package(self, state: RunState, goal: str, output_schema: str) -> TaskPackage:
        """构造任务包：目标、精简上下文、工具白名单、输出 Schema、预算与 trace。"""
        return TaskPackage(
            goal=goal,
            context_summary=f"问题：{state.question}；行业：{state.industry}",
            allowed_tools=list(self.allowed_tools),
            output_schema=output_schema,
            trace_id=state.trace_id,
            token_budget=4000,
        )
