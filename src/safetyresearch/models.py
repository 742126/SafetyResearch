"""领域数据模型（pydantic v2），是全系统的结构化契约。"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Phase(str, Enum):
    INIT = "INIT"
    PLANNING = "PLANNING"
    RETRIEVING = "RETRIEVING"
    EXTRACTING = "EXTRACTING"
    VERIFYING = "VERIFYING"
    REPLANNING = "REPLANNING"
    REPORTING = "REPORTING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    REVIEW = "REVIEW"
    DONE = "DONE"
    FAILED = "FAILED"


class SourceType(str, Enum):
    LAW = "LAW"
    STD = "STD"
    ACC = "ACC"
    DOC = "DOC"


class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


RetrievalMode = Literal["bm25", "dense", "hybrid", "rerank"]


class ResearchRequest(BaseModel):
    """一次研究请求。"""

    question: str = Field(min_length=2)
    industry: str = "通用"
    retrieval_mode: RetrievalMode = "bm25"
    evidence_source: Literal["demo", "official"] = "demo"
    integrated: bool = False
    generate: bool = False
    as_of: date | None = None
    constraints: list[str] = Field(default_factory=list)
    max_replans: int | None = Field(default=None, ge=0)


class SubQuestion(BaseModel):
    id: str
    text: str
    acceptance: str = ""
    priority: int = 1
    focus_keywords: list[str] = Field(default_factory=list)
    round: int = 0


class Evidence(BaseModel):
    """一条可引用的证据（法规条款 / 标准条款 / 事故段落 / 内部文档）。"""

    id: str = ""
    doc_id: str
    source_type: SourceType
    title: str
    version: str = ""
    effective_date: str = ""
    industry: str = "通用"
    section: str = ""
    text: str
    citation: str
    authority: str = ""
    score: float = 0.0
    demo: bool = True
    metadata: dict[str, str] = Field(default_factory=dict)


class Claim(BaseModel):
    """从证据中抽取、可被核验的结论声明。"""

    id: str
    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    unseen_ids: list[str] = Field(default_factory=list)
    claim_type: str = "requirement"  # requirement | case_cause | risk
    causes: list[str] = Field(default_factory=list)
    round: int = 0


class EvidenceSpan(BaseModel):
    """Offsets refer to the retrieved, sanitized evidence, not the raw file."""

    evidence_id: str
    method: str = "literal"
    start: int
    end: int


class Verification(BaseModel):
    spans: list[EvidenceSpan] = Field(default_factory=list)
    claim_id: str
    status: ClaimStatus
    reasons: list[str] = Field(default_factory=list)
    rule_results: dict[str, bool] = Field(default_factory=dict)


class RiskItem(BaseModel):
    id: str
    hazard: str
    cause: str = ""
    consequence: str = ""
    likelihood: int = 3
    severity: int = 3
    score: int = 9
    level: str = "一般"
    controls: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class Report(BaseModel):
    markdown: str
    citations: list[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=utc_now)


class GeneratedPoint(BaseModel):
    answer: str
    brief: str = ""
    ask: str = ""
    evidence_id: str
    quote: str
    citation: str
    start: int
    end: int


class Reference(BaseModel):
    """Supplemental material. Never passed to the legal generator."""
    kind: Literal["事故案例", "标准入口", "专业资料"]
    title: str
    url: str
    description: str
    date: str = ""
    hazard: str = ""
    check: str = ""


class FieldClue(BaseModel):
    id: str
    hazard: str
    check: str
    source: str
    url: str
    evidence_ids: list[str] = Field(default_factory=list)


class ReviewPoint(BaseModel):
    label: str
    check: str
    trigger: str | None = None
    page_terms: list[str] = Field(default_factory=list)
    citation: str = ""
    source: Literal["pending", "initial", "followup", "missing", "budget", "rejected"] = "pending"
    pdf_page: int | None = None
    pdf_term: str = ""


class ResearchTeam(BaseModel):
    scope: str
    document: str
    checklist: bool
    points: list[ReviewPoint]
    standard: str = ""
    case_group: str = ""
    pdf_id: str = ""
    pdf_hash: str = ""
    pdf_title: str = ""
    initial: list[str] = Field(default_factory=list)
    followups: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    case_titles: list[str] = Field(default_factory=list)
    reviewed: bool = False


class FollowUpContext(BaseModel, frozen=True):
    """One-hop provenance and canonical selectors. Never a transcript or evidence cache."""

    parent_run_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    scope: str = Field(max_length=32)
    industry: str = Field(max_length=8)
    parent_as_of: date
    as_of: date
    topics: tuple[str, ...] = Field(min_length=1, max_length=4)


class RunState(BaseModel):
    """可序列化的运行状态，落 SQLite 作为 checkpoint。"""

    run_id: str = Field(default_factory=lambda: uuid4().hex)
    trace_id: str = Field(default_factory=lambda: uuid4().hex[:16])
    question: str
    industry: str = "通用"
    follow_up: FollowUpContext | None = None
    retrieval_mode: RetrievalMode = "bm25"
    evidence_source: Literal["demo", "official"] = "demo"
    integrated: bool = False
    generate: bool = False
    generation_status: Literal["off", "abstained", "offline", "budget", "error", "rejected", "generated"] = "off"
    references: list[Reference] = Field(default_factory=list)
    team: ResearchTeam | None = None
    field_clues: list[FieldClue] = Field(default_factory=list)
    scope_note: str = ""
    generation_filters: list[str] = Field(default_factory=list)
    generated_overview: str = ""
    generated_points: list[GeneratedPoint] = Field(default_factory=list)
    as_of: date | None = None
    constraints: list[str] = Field(default_factory=list)

    abstention: str = ""
    phase: Phase = Phase.INIT
    sub_questions: list[SubQuestion] = Field(default_factory=list)
    retrieved_question_ids: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    verifications: list[Verification] = Field(default_factory=list)
    risks: list[RiskItem] = Field(default_factory=list)
    report: Report | None = None

    max_replans: int | None = None
    max_llm_calls: int | None = None
    run_token_budget: int | None = None
    replan_count: int = 0
    step_count: int = 0
    approved: bool = False
    approval_note: str = ""
    review_notes: list[str] = Field(default_factory=list)
    budget_events: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    usage: dict[str, float] = Field(default_factory=dict)

    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)

    @classmethod
    def new(cls, request: ResearchRequest) -> RunState:
        return cls(
            question=request.question,
            industry=request.industry,
            retrieval_mode=request.retrieval_mode,
            evidence_source=request.evidence_source,
            integrated=request.integrated and request.evidence_source == "official",
            generate=request.generate and request.evidence_source == "official",
            as_of=(request.as_of or date.today()) if request.evidence_source == "official" else None,
            constraints=list(request.constraints),
            max_replans=request.max_replans,
        )

    # ---- 便捷视图 ----
    @property
    def research_query(self) -> str:
        """Resolve elliptical follow-ups from canonical labels only."""
        if self.follow_up is None:
            return self.question
        return self.follow_up.scope + "，请核对" + "、".join(self.follow_up.topics) + "的法规依据。"

    @property
    def supported_claims(self) -> list[Claim]:
        ok = {v.claim_id for v in self.verifications if v.status == ClaimStatus.SUPPORTED}
        return [c for c in self.claims if c.id in ok]

    @property
    def unsupported_claims(self) -> list[Claim]:
        bad = {v.claim_id for v in self.verifications if v.status != ClaimStatus.SUPPORTED}
        return [c for c in self.claims if c.id in bad]

    def evidence_map(self) -> dict[str, Evidence]:
        return {e.id: e for e in self.evidence}

    def verification_map(self) -> dict[str, Verification]:
        return {v.claim_id: v for v in self.verifications}


class TaskPackage(BaseModel):
    """主 Agent 下发给子 Agent 的任务包（面试考点：任务分解与交接）。"""

    task_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    goal: str
    context_summary: str = ""
    allowed_tools: list[str] = Field(default_factory=list)
    output_schema: str = ""
    timeout: float = 60.0
    token_budget: int = 4000
    trace_id: str = ""
