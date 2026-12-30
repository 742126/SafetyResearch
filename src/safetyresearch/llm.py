"""OpenAI 兼容的 LLM 客户端：JSON 输出、重试、token/成本统计、在线/离线双模式。"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import Settings
from .logging_utils import get_logger

logger = get_logger(__name__)


class LLMError(RuntimeError):
    """模型不可用或输出不可解析。"""


class BudgetExceeded(RuntimeError):
    """单次运行的调用次数或 token 预算耗尽（不应重试，直接降级规则实现）。"""


class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    cost: float = 0.0


_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def parse_json_object(text: str) -> dict[str, Any]:
    """从模型输出里稳健地取出第一个 JSON 对象。"""
    cleaned = strip_thinking(text or "")
    match = _FENCE_RE.search(cleaned)
    if match:
        cleaned = match.group(1).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(cleaned[start : end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError as exc:
            raise LLMError(f"模型输出不是合法 JSON: {exc}") from exc
    raise LLMError("模型输出中没有找到 JSON 对象")


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.usage = LLMUsage()
        self._client: Any | None = None
        # 单次 run 预算：基线是 set_run_budget 时的累计用量，None 表示不限
        self._budget_start_calls = 0
        self._budget_start_tokens = 0
        self._max_calls: int | None = None
        self._max_tokens: int | None = None
        self.budget_event: str = ""
        if settings.llm_available:
            try:
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=settings.llm_api_key,
                    base_url=settings.llm_base_url,
                    timeout=20.0 if settings.portable else 90.0,
                    max_retries=0 if settings.portable else 1,
                )
            except Exception as exc:  # pragma: no cover - 环境异常
                logger.warning("初始化 LLM 客户端失败，降级为离线模式: %s", type(exc).__name__)
                self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    def set_run_budget(
        self, max_calls: int = 0, max_tokens: int = 0, *, prior: dict[str, float] | None = None
    ) -> None:
        """开始一次 run 前重置预算基线；传 0 表示不限制该维度。"""
        prior = prior or {}
        self._budget_start_calls = self.usage.calls - int(prior.get("calls", 0))
        self._budget_start_tokens = (
            self.usage.prompt_tokens + self.usage.completion_tokens
            - int(prior.get("prompt_tokens", 0) + prior.get("completion_tokens", 0))
        )
        self._max_calls = max_calls if max_calls and max_calls > 0 else None
        self._max_tokens = max_tokens if max_tokens and max_tokens > 0 else None
        self.budget_event = ""

    def _budget_used_calls(self) -> int:
        return self.usage.calls - self._budget_start_calls

    def _budget_used_tokens(self) -> int:
        total = self.usage.prompt_tokens + self.usage.completion_tokens
        return total - self._budget_start_tokens

    def check_budget(self) -> None:
        """调用前检查；超限抛 BudgetExceeded，由 Agent 捕获后降级规则实现。"""
        if self._max_calls is not None and self._budget_used_calls() >= self._max_calls:
            self.budget_event = (
                f"LLM 调用次数达到单次运行上限 {self._max_calls}"
                f"（已用 {self._budget_used_calls()} 次）"
            )
            raise BudgetExceeded(self.budget_event)
        if self._max_tokens is not None and self._budget_used_tokens() >= self._max_tokens:
            self.budget_event = (
                f"LLM token 达到单次运行预算 {self._max_tokens}"
                f"（已用 {self._budget_used_tokens()} tokens）"
            )
            raise BudgetExceeded(self.budget_event)

    # ------------------------------------------------------------------
    @retry(
        retry=retry_if_not_exception_type(BudgetExceeded),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        self.check_budget()
        if self._client is None:
            raise LLMError("LLM 不可用")
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": (self.settings.temperature if temperature is None else temperature),
            "max_tokens": self.settings.max_tokens if max_tokens is None else max_tokens,
        }
        if (self.settings.llm_base_url.rstrip("/") in {"https://api.deepseek.com/v1", "https://api.deepseek.com"}
                and self.settings.llm_model in {"deepseek-flash", "deepseek-v4-pro"}):
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Never propagate provider response bodies (they can contain credentials).
            raise LLMError(f"LLM 接口调用失败 ({type(exc).__name__})") from None
        content = response.choices[0].message.content or ""
        self._record_usage(getattr(response, "usage", None))
        return strip_thinking(content)

    def _record_usage(self, usage: Any) -> None:
        self.usage.calls += 1
        if usage is None:
            return
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        self.usage.prompt_tokens += prompt
        self.usage.completion_tokens += completion
        self.usage.cost += (
            prompt / 1000 * self.settings.price_input_per_1k
            + completion / 1000 * self.settings.price_output_per_1k
        )

    # ------------------------------------------------------------------
    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        if not self.available:
            raise LLMError("LLM 不可用（未配置 API Key 或已开启离线模式）")
        return self._chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

    def complete_json(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        raw = self.complete(
            system,
            user,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        return parse_json_object(raw)

    def snapshot(self) -> dict[str, float]:
        return {
            "prompt_tokens": float(self.usage.prompt_tokens),
            "completion_tokens": float(self.usage.completion_tokens),
            "calls": float(self.usage.calls),
            "cost": round(self.usage.cost, 6),
        }
