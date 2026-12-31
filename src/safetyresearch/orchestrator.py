"""Orchestrator：中心化 FSM 编排器。只负责调度、状态与持久化，不执行业务推理。

状态机：
    INIT → PLANNING → RETRIEVING → EXTRACTING → VERIFYING
         → (REPLANNING → RETRIEVING)* → REPORTING → REVIEW → DONE / FAILED
"""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

from .agents import Extractor, Planner, Reporter, Retriever, Verifier
from .config import Settings
from .llm import LLMClient
from .logging_utils import get_logger
from .models import (
    Claim,
    ClaimStatus,
    FollowUpContext,
    Phase,
    ResearchRequest,
    RunState,
    SubQuestion,
    Verification,
    utc_now,
)
from .store import RunStore
from .tools.bm25 import CorpusIndex

logger = get_logger(__name__)

TERMINAL_PHASES = {Phase.DONE, Phase.FAILED}


class Orchestrator:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        enable_planner: bool = True,
        enable_verifier: bool = True,
        store: RunStore | None = None,
        index: CorpusIndex | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.llm = llm or LLMClient(self.settings)
        self.store = store or RunStore(self.settings.db_path)
        self.index = index
        self.enable_planner = enable_planner
        self.enable_verifier = enable_verifier
        self._current_state: RunState | None = None

        def emit(agent: str, event: str, detail: str) -> None:
            self._emit(agent, event, detail)

        self.planner = Planner(self.settings, self.llm, self.index, emit)
        self.retriever = Retriever(self.settings, self.llm, self.index, emit)
        self.extractor = Extractor(self.settings, self.llm, self.index, emit)
        self.verifier = Verifier(self.settings, self.llm, self.index, emit)
        self.reporter = Reporter(self.settings, self.llm, self.index, emit)

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def run(self, request: ResearchRequest, run_id: str | None = None) -> RunState:
        state = self.prepare(request, run_id)
        self._loop(state)
        return state

    def prepare(
        self, request: ResearchRequest, run_id: str | None = None,
        *, follow_up: FollowUpContext | None = None,
    ) -> RunState:
        """Persist a resumable INIT snapshot before the client receives a task ID."""
        state = RunState.new(request)
        state.follow_up = follow_up
        if run_id:
            state.run_id = run_id
        self._set_limits(state)
        self.store.save(state)
        return state

    def resume(self, run_id: str) -> RunState:
        state = self.store.load(run_id)
        if state is None:
            raise KeyError(f"run 不存在: {run_id}")
        if state.phase in TERMINAL_PHASES:
            return state
        if state.phase == Phase.AWAITING_APPROVAL:
            return state
        self._loop(state)
        return state

    def approve(self, run_id: str, *, approved: bool = True, note: str = "") -> RunState:
        """人工审批：通过则继续 REVIEW → DONE，拒绝则标记 FAILED 并记录原因。"""
        state = self.store.load(run_id)
        if state is None:
            raise KeyError(f"run 不存在: {run_id}")
        if state.phase != Phase.AWAITING_APPROVAL:
            raise ValueError(f"当前阶段 {state.phase.value} 不在待审批状态")
        state.approval_note = note
        if not approved:
            state.errors.append(f"人工审批未通过: {note or '未填写原因'}")
            state.phase = Phase.FAILED
            self.store.save(state)
            self.store.log_event(run_id=state.run_id, trace_id=state.trace_id,
                phase=state.phase.value,agent="orchestrator",event="approval.rejected",detail=note[:200])
            return state
        state.approved = True
        state.phase = Phase.REVIEW
        self.store.save(state)
        self._loop(state)
        return state

    @property
    def corpus_size(self) -> int:
        self._ensure_index()
        return self.index.size if self.index else 0

    # ------------------------------------------------------------------
    def _set_limits(self, state: RunState) -> None:
        # Old snapshots may not yet contain the run limits.
        if state.max_replans is None:
            state.max_replans = self.settings.max_replans
        if state.max_llm_calls is None:
            state.max_llm_calls = self.settings.max_llm_calls
        if state.run_token_budget is None:
            state.run_token_budget = self.settings.run_token_budget

    def _loop(self, state: RunState) -> None:
        self._current_state = state
        self._set_limits(state)
        prior, baseline = state.usage.copy(), self.llm.snapshot()
        self.llm.set_run_budget(state.max_llm_calls, state.run_token_budget, prior=prior)

        def checkpoint() -> None:
            state.usage = {
                key: round(prior.get(key, 0) + value - baseline.get(key, 0), 6)
                for key, value in self.llm.snapshot().items()
            }
            budget_event = getattr(self.llm, "budget_event", "")
            if budget_event and budget_event not in state.budget_events:
                state.budget_events.append(budget_event)
                self._emit("budget", "budget.exceeded", budget_event)
            self.store.save(state)

        try:
            while state.phase not in TERMINAL_PHASES:
                if state.phase == Phase.AWAITING_APPROVAL:
                    self._emit("orchestrator", "approval.waiting", "等待人工审批")
                    break
                if state.step_count >= self.settings.max_steps:
                    state.errors.append(f"超过最大步数 {self.settings.max_steps}，终止以避免死循环")
                    state.phase = Phase.FAILED
                    break
                current = state.phase
                outcome = "interrupted"
                started = perf_counter()
                try:
                    self._step(state, max_replans=state.max_replans)
                    outcome = "failed" if state.phase == Phase.FAILED else "ok"
                except Exception as exc:  # 编排层兜底：单点异常不炸整个进程
                    outcome = "failed"
                    logger.exception("阶段执行失败: %s", current.value)
                    state.errors.append(f"{current.value}: {exc}")
                    state.phase = Phase.FAILED
                    break
                finally:
                    # The event's phase column may already point to the next step.
                    elapsed_ms = 1000 * (perf_counter() - started)
                    self._emit("orchestrator", "stage.elapsed",
                               f"{current.value} {elapsed_ms:.1f} ms {outcome}")
                state.step_count += 1
                state.updated_at = utc_now()
                checkpoint()
        finally:
            checkpoint()
            self._emit("orchestrator", "run.finish", f"phase={state.phase.value}")
            self._current_state = None

        logger.info(
            "run 结束 run_id=%s phase=%s steps=%s claims=%s",
            state.run_id,
            state.phase.value,
            state.step_count,
            len(state.claims),
        )

    def _step(self, state: RunState, *, max_replans: int) -> None:
        handlers: dict[Phase, Callable[[RunState, int], None]] = {
            Phase.INIT: self._on_init,
            Phase.PLANNING: self._on_planning,
            Phase.RETRIEVING: self._on_retrieving,
            Phase.EXTRACTING: self._on_extracting,
            Phase.VERIFYING: self._on_verifying,
            Phase.REPLANNING: self._on_replanning,
            Phase.REPORTING: self._on_reporting,
            Phase.REVIEW: self._on_review,
        }
        handler = handlers.get(state.phase)
        if handler is None:
            raise RuntimeError(f"未处理的状态: {state.phase}")
        handler(state, max_replans)

    # ------------------------------------------------------------------
    # 各阶段
    # ------------------------------------------------------------------
    def _on_init(self, state: RunState, _: int) -> None:
        if state.evidence_source == "official":
            self._emit("orchestrator", "corpus.official", f"法规条文 · {state.as_of}")
            state.phase = Phase.PLANNING
            return
        self._ensure_index()
        if not self.index or self.index.size == 0:
            raise RuntimeError(f"语料为空，请检查 {self.settings.corpus_path}")
        self._emit("orchestrator", "corpus.loaded", f"docs={self.index.size}")
        state.phase = Phase.PLANNING

    def _on_planning(self, state: RunState, _: int) -> None:
        if self.enable_planner or state.evidence_source == "official":
            state.sub_questions = self.planner.plan(state)
        else:
            state.sub_questions = [
                SubQuestion(
                    id="Q1",
                    text=state.question,
                    acceptance="给出可核验的法规/标准/事故证据",
                    focus_keywords=[],
                )
            ]
            self._emit("planner", "plan.disabled", "消融实验：跳过 Planner")
        if not state.sub_questions:
            raise RuntimeError("未能生成任何子问题")
        state.phase = Phase.RETRIEVING

    def _on_retrieving(self, state: RunState, _: int) -> None:
        pending = [q for q in state.sub_questions if q.id not in state.retrieved_question_ids]
        if not pending:
            state.phase = Phase.EXTRACTING
            return
        candidates = self.retriever.retrieve(state, pending)
        added = self.retriever.merge(state, candidates)
        state.retrieved_question_ids.extend(q.id for q in pending)
        self._emit("orchestrator", "evidence.merged", f"added={added}")
        state.phase = Phase.EXTRACTING

    def _on_extracting(self, state: RunState, _: int) -> None:
        claims, risks = self.extractor.extract(state)
        added = self._merge_claims(state, claims)
        state.risks = risks
        self._emit("orchestrator", "claims.merged", f"added={added}")
        if not state.claims and state.evidence_source != "official":
            raise RuntimeError("未能从证据中抽取任何声明")
        state.phase = Phase.VERIFYING

    def _on_verifying(self, state: RunState, max_replans: int) -> None:
        if self.enable_verifier or state.evidence_source == "official":
            state.verifications = self.verifier.verify(state)
        else:
            state.verifications = [
                Verification(
                    claim_id=claim.id,
                    status=ClaimStatus.SUPPORTED,
                    reasons=["核验已禁用（消融实验）"],
                    rule_results={"verification_disabled": True},
                )
                for claim in state.claims
            ]
            self._emit("verifier", "verify.disabled", "消融实验：跳过 Verifier")

        unsupported = state.unsupported_claims
        if state.evidence_source == "demo" and self.enable_verifier and unsupported and state.replan_count < max_replans:
            state.phase = Phase.REPLANNING
        else:
            state.phase = Phase.REPORTING

    def _on_replanning(self, state: RunState, max_replans: int) -> None:
        unsupported = state.unsupported_claims
        new_questions = self.planner.replan(state, unsupported)
        if not new_questions or state.replan_count >= max_replans:
            state.phase = Phase.REPORTING
            return
        state.sub_questions.extend(new_questions)
        state.replan_count += 1
        self._emit("orchestrator", "replan", f"round={state.replan_count}, n={len(new_questions)}")
        state.phase = Phase.RETRIEVING

    def _on_reporting(self, state: RunState, _: int) -> None:
        state.report = self.reporter.build(state)
        if self.settings.require_approval and not state.approved:
            state.phase = Phase.AWAITING_APPROVAL
            self._emit("orchestrator", "approval.required", "报告已生成，等待人工审批")
        else:
            state.phase = Phase.REVIEW

    def _on_review(self, state: RunState, _: int) -> None:
        notes: list[str] = []
        if state.report is None or not state.report.markdown.strip():
            raise RuntimeError("报告生成失败")
        total = len(state.claims)
        supported = len(state.supported_claims)
        notes.append(f"声明核验通过率 {supported}/{total}")
        if state.evidence_source == "official":
            notes.append(state.abstention or "已比对本地条文快照，适用范围和现行效力仍需人工核对。")
        elif not state.risks:
            notes.append("未生成风险项")
        if supported == 0 and state.evidence_source != "official":
            notes.append("全部声明弃答，请检查语料覆盖度")
        allowed = {e.citation for e in state.evidence}
        illegal = [c for c in state.report.citations if c not in allowed]
        if illegal:
            notes.append(f"报告存在未溯源引用: {illegal[:3]}")
        if state.approved:
            notes.append(f"人工审批通过：{state.approval_note or '无备注'}")
        budget_event = getattr(self.llm, "budget_event", "")
        if not budget_event and state.budget_events:
            budget_event = state.budget_events[-1]
        if budget_event:
            notes.append(f"模型预算触发，已降级规则模式：{budget_event}")
        state.review_notes = notes
        self._emit("orchestrator", "review", "；".join(notes))
        state.phase = Phase.DONE

    # ------------------------------------------------------------------
    def _merge_claims(self, state: RunState, new_claims: list[Claim]) -> int:
        # A later round may repair references for a previously rejected statement.
        existing = {c.text.strip(): c for c in state.claims}
        rejected = {c.id for c in state.unsupported_claims}
        added = 0
        for claim in new_claims:
            key = claim.text.strip()
            previous = existing.get(key)
            if previous is not None:
                if previous.id in rejected and claim.round > previous.round:
                    claim.id = previous.id
                    state.claims[state.claims.index(previous)] = claim
                    existing[key] = claim
                continue
            existing[key] = claim
            claim.id = f"C{len(state.claims) + 1:03d}"
            state.claims.append(claim)
            added += 1
        return added

    def _ensure_index(self) -> None:
        if self.index is None:
            self.index = CorpusIndex.from_dir(self.settings.corpus_path)
            self._rebind_index()

    def _rebind_index(self) -> None:
        for agent in (
            self.planner,
            self.retriever,
            self.extractor,
            self.verifier,
            self.reporter,
        ):
            agent.index = self.index

    def _emit(self, agent: str, event: str, detail: str) -> None:
        state = getattr(self, "_current_state", None)
        run_id = state.run_id if state else "bootstrap"
        trace_id = state.trace_id if state else "-"
        try:
            self.store.log_event(
                run_id=run_id,
                trace_id=trace_id,
                phase=state.phase.value if state else "INIT",
                agent=agent,
                event=event,
                detail=detail,
            )
        except Exception:  # 日志失败不影响主流程
            logger.debug("事件写入失败", exc_info=True)
