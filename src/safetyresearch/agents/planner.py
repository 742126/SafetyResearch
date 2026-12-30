"""Planner Agent：把研究问题拆成带验收标准的子问题，并支持补充检索。"""

from __future__ import annotations

from ..knowledge import official
from ..logging_utils import get_logger
from ..models import Claim, RunState, SubQuestion
from .base import Agent

logger = get_logger(__name__)

_SYSTEM = """你是安全科学与工程领域的资深研究员。你的任务是把用户的安全合规研究问题拆解为 3-5 个可检索、可验收的子问题。
要求：
1. 覆盖四个维度：适用法律法规条款、相关标准强制要求、同类事故案例与原因、主要风险与管控措施。
2. 每个子问题给出验收标准（怎样算回答充分）。
3. 只输出 JSON，不要解释。格式：
{"sub_questions":[{"text":"...","acceptance":"...","focus_keywords":["..."]}]}"""


class Planner(Agent):
    name = "planner"
    allowed_tools: list[str] = ["bm25_search"]
    output_schema = "list[SubQuestion]"

    def plan(self, state: RunState) -> list[SubQuestion]:
        if state.evidence_source == "official":
            return official.plan(state, self.emit)
        self.emit("plan.start", f"industry={state.industry}")
        if self.llm.available:
            try:
                sub_questions = self._llm_plan(state)
                if sub_questions:
                    self.emit("plan.llm", f"{len(sub_questions)} 个子问题")
                    return sub_questions
            except Exception as exc:  # 模型异常不应中断研究流程
                logger.warning("Planner LLM 失败，降级规则拆解: %s", exc)
                self.emit("plan.fallback", str(exc)[:200])
        sub_questions = self._rule_plan(state)
        self.emit("plan.rule", f"{len(sub_questions)} 个子问题")
        return sub_questions

    def _llm_plan(self, state: RunState) -> list[SubQuestion]:
        user = f"研究问题：{state.question}\n行业：{state.industry}\n约束：{state.constraints}"
        data = self.llm.complete_json(_SYSTEM, user, temperature=0.1)
        raw_items = data.get("sub_questions", [])
        results: list[SubQuestion] = []
        for index, item in enumerate(raw_items[:5], start=1):
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if len(text) < 6:
                continue
            keywords = item.get("focus_keywords", [])
            results.append(
                SubQuestion(
                    id=f"Q{index}",
                    text=text,
                    acceptance=str(item.get("acceptance", "")).strip(),
                    priority=index,
                    focus_keywords=[str(k) for k in keywords][:6]
                    if isinstance(keywords, list)
                    else [],
                )
            )
        return results

    def _rule_plan(self, state: RunState) -> list[SubQuestion]:
        industry = state.industry or "通用"
        templates = [
            (
                f"{industry}场景下，{state.question} 涉及哪些现行有效的法律法规条款？",
                "至少给出 2 条可解析的法规引用，并说明版本与生效日期",
                ["安全生产法", "法规", "条款"],
            ),
            (
                f"相关国家标准或行业标准对「{state.question}」有哪些强制要求？",
                "至少给出 2 条标准条款，条款号可追溯",
                ["标准", "强制要求", "规程"],
            ),
            (
                f"是否存在与「{state.question}」相关的同类事故案例？直接原因与管理原因是什么？",
                "给出事故案例，并按五类原因分类给出原因",
                ["事故", "案例", "原因"],
            ),
            (
                "该场景的主要风险有哪些？应如何按风险矩阵分级并采取管控措施？",
                "给出风险项、可能性/严重度评分、等级与至少 3 条管控措施",
                ["风险", "隐患", "管控", "措施"],
            ),
        ]
        return [
            SubQuestion(
                id=f"Q{index}",
                text=text,
                acceptance=acceptance,
                priority=index,
                focus_keywords=keywords,
            )
            for index, (text, acceptance, keywords) in enumerate(templates, start=1)
        ]

    def replan(self, state: RunState, unsupported: list[Claim]) -> list[SubQuestion]:
        """针对未通过核验的声明生成补充检索子问题（REPLANNING 阶段）。"""
        if not unsupported:
            return []
        round_no = state.replan_count + 1
        questions: list[SubQuestion] = []
        for index, claim in enumerate(unsupported[:2], start=1):
            snippet = claim.text.strip()[:40]
            questions.append(
                SubQuestion(
                    id=f"R{round_no}-{index}",
                    text=f"补充检索并核实声明「{snippet}」的法规/标准依据与事故证据",
                    acceptance="找到可直接支撑该声明的原文条款，或确认应弃答",
                    priority=index,
                    focus_keywords=snippet.replace("，", " ").split()[:5],
                    round=round_no,
                )
            )
        self.emit("replan", f"round={round_no}, n={len(questions)}")
        return questions
