import pytest

from safetyresearch.config import PROJECT_ROOT, Settings
from safetyresearch.llm import BudgetExceeded, LLMClient
from safetyresearch.models import ResearchRequest
from safetyresearch.orchestrator import Orchestrator


def _client() -> LLMClient:
    # 给一个形如 key 的值让 available=True；预算检查发生在真实网络调用之前
    return LLMClient(Settings(offline=False, llm_api_key="test-key"))


def test_call_count_budget_blocks_before_network():
    client = _client()
    client.set_run_budget(max_calls=1, max_tokens=0)
    client.usage.calls = 1
    with pytest.raises(BudgetExceeded, match="调用次数"):
        client.complete("system", "user")
    assert "调用次数" in client.budget_event


def test_token_budget_and_baseline():
    client = _client()
    client.usage.calls = 5
    client.usage.prompt_tokens = 1000
    client.usage.completion_tokens = 200
    client.set_run_budget(max_calls=0, max_tokens=500)

    # 基线之后新增 100+50 tokens，未超 500
    client.usage.prompt_tokens += 100
    client.usage.completion_tokens += 50
    client.check_budget()

    client.usage.completion_tokens += 400
    with pytest.raises(BudgetExceeded, match="token"):
        client.check_budget()


class _BudgetLLM:
    """模拟 Agent 调用模型时预算耗尽；验证编排层降级与事件留痕。"""

    available = True
    budget_event = "模拟：LLM 调用次数达到单次运行上限 0"

    def set_run_budget(self, *_args, **_kwargs) -> None:
        return None

    def complete(self, *_args, **_kwargs):
        raise BudgetExceeded(self.budget_event)

    def complete_json(self, *_args, **_kwargs):
        raise BudgetExceeded(self.budget_event)

    def snapshot(self):
        return {"prompt_tokens": 0.0, "completion_tokens": 0.0, "calls": 0.0, "cost": 0.0}


def test_orchestrator_falls_back_when_budget_exceeded(tmp_path):
    settings = Settings(
        offline=True,
        db_path=tmp_path / "budget.sqlite3",
        corpus_path=PROJECT_ROOT / "data" / "corpus",
    )
    orchestrator = Orchestrator(settings, llm=_BudgetLLM())
    state = orchestrator.run(
        ResearchRequest(question="粉尘防爆除尘系统有哪些要求？", industry="机械")
    )

    assert state.phase.value == "DONE", state.errors
    assert state.budget_events
    assert any("模型预算触发" in note for note in state.review_notes)
    events = orchestrator.store.events(state.run_id)
    assert any(event["event"] == "budget.exceeded" for event in events)
