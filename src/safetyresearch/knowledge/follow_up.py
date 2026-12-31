"""Opt-in follow-ups on a reviewed research scope, with no transcript replay."""

from __future__ import annotations

import re
import unicodedata
from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from ..models import FollowUpContext, Phase, ResearchRequest, RunState
from . import topics


class FollowUpRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=2, max_length=240)
    industry: str | None = Field(default=None, max_length=8)
    as_of: date | None = None
    generate: bool = Field(default=False, strict=True)


class Unavailable(ValueError):
    """The requested source is not a completed, reviewed, scoped task."""


_SCOPES = {scope.label: scope for scope in topics.SCOPES}
_ALIASES = {
    "出入库登记": ("出入库", "入库登记"),
    "标志与场所管理": ("标志", "标识"),
    "通信报警": ("报警", "通信"),
    "辨识与台账": ("台账", "辨识"),
    "作业审批": ("审批", "作业票"),
    "全程监护": ("监护", "监护人", "监护人员"),
    "应急与演练": ("应急", "演练", "应急演练"),
    "发包管理": ("外包", "发包"),
    "专题培训": ("培训",),
    "专项培训": ("培训",),
    "粉尘清理": ("清扫", "清理", "清灰"),
    "应急预案": ("预案", "演练", "应急演练"),
    "检修作业": ("检修", "维修"),
    "个体防护": ("个人防护", "防护用品", "PPE"),
    "预案培训": ("培训",),
    "演练计划": ("演练",),
    "预案修订": ("修订",),
    "劳动防护用品": ("防护用品", "PPE"),
    "风险分级管控": ("风险分级",),
}


def options(parent: RunState, top_k: int) -> dict | None:
    """Single source of truth for both the UI and the POST eligibility check."""
    if (
        parent.phase != Phase.DONE
        or not parent.integrated
        or parent.abstention
        or parent.evidence_source != "official"
        or not parent.as_of
        or not parent.team
        or not parent.team.reviewed
        or not parent.report
        or not re.fullmatch(r"[a-f0-9]{32}", parent.run_id)
        or parent.industry not in {"通用", "工贸", "化工", "机械"}
        or top_k < 1
    ):
        return None
    scope = _SCOPES.get(parent.team.scope)
    if not scope or scope.document != parent.team.document:
        return None
    verified = {eid for claim in parent.supported_claims for eid in claim.evidence_ids}
    cited = {e.citation for e in parent.evidence if e.id in verified and not e.demo}
    if not cited.intersection(parent.report.citations).intersection(
        p.citation for p in parent.team.points
    ):
        return None
    return {
        "scope": scope.label,
        "industry": parent.industry,
        "as_of": parent.as_of,
        "topics": [topic.label for topic in scope.topics],
        "limit": min(4, top_k),
    }


def _parse(question: str, scope: topics.Scope, limit: int) -> tuple[str, ...]:
    # Match the WHOLE input. Unknown text could change scope, negate a topic,
    # ask for site approval, or include personal data. Never drop it silently.
    text = unicodedata.normalize("NFKC", question).upper().replace(" ", "")
    text = re.sub(
        r"^(?:那|请问|请|再|继续|只|补充|分别|帮我|核对|核查|查询|查|看|一下|,)*", "", text
    )
    phrases = {
        phrase: t.label for t in scope.topics for phrase in (t.label, *_ALIASES.get(t.label, ()))
    }
    # Longest match first, since a topic label itself can contain 与.
    names = sorted(phrases, key=len, reverse=True)
    picked = []
    while text:
        phrase = next((name for name in names if text.startswith(name)), None)
        if not phrase:
            break
        if phrases[phrase] not in picked:
            picked.append(phrases[phrase])
        text = text[len(phrase) :]
        if re.fullmatch(
            r"(?:的|有|哪些|什么|如何|怎么|需要|应当|规定|要求|法规|法律|依据|条文|核实|核查|核对|检查|查|呢|吗|[?。!])*",
            text,
        ):
            if len(picked) > limit:
                raise ValueError(f"一次追问最多核对 {limit} 个事项，请分次提交。")
            return tuple(picked)
        sep = re.match(r"以及|还有|[、,及和与]", text)
        if not sep:
            break
        text = text[sep.end() :]
    raise ValueError(
        "请使用当前专题的事项名称，用顿号分隔。更换专题、指定条号或另有条件请新建任务。"
    )


def prepare(parent: RunState, body: FollowUpRequest, top_k: int):
    offered = options(parent, top_k)
    if not offered:
        raise Unavailable("只能追问已完成且有核验引用的专题任务。")
    if body.industry is not None and body.industry != parent.industry:
        raise ValueError("行业与原任务不同，请新建任务以重新确认适用范围。")
    as_of = body.as_of or parent.as_of
    if as_of > date.today():
        raise ValueError("审查基准日不能晚于今天。")
    scope = _SCOPES[offered["scope"]]
    selected = _parse(body.question, scope, offered["limit"])
    context = FollowUpContext(
        parent_run_id=parent.run_id,
        scope=scope.label,
        industry=parent.industry,
        parent_as_of=parent.as_of,
        as_of=as_of,
        topics=selected,
    )
    request = ResearchRequest(
        question=body.question,
        industry=context.industry,
        as_of=context.as_of,
        integrated=True,
        evidence_source="official",
        retrieval_mode="hybrid",
        generate=body.generate,
    )
    return request, context


def assignment(state: RunState):
    """Resolve the pinned selection again on resume. Never fall back to another scope."""
    ctx = state.follow_up
    scope = _SCOPES.get(ctx.scope)
    if not scope or state.industry != ctx.industry or state.as_of != ctx.as_of:
        return None
    available = {topic.label: topic for topic in scope.topics}
    if not all(name in available for name in ctx.topics):
        return None
    return scope, [available[name] for name in ctx.topics], False
