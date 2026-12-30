"""现场观察与整改复查。所有评分由人输入，模型风险只作关联线索。"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ..models import Phase, RunState, utc_now
from .risk_matrix import risk_level, risk_score

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]
Rating = Annotated[int, Field(strict=True, ge=1, le=5)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Assessment(Input):
    likelihood: Rating
    severity: Rating
    basis: Text

    def assessed(self) -> dict:
        score = risk_score(self.likelihood, self.severity)
        return {**self.model_dump(), "score": score, "level": risk_level(score)}


class Observation(Input):
    risk_id: Name
    inspector: Name
    work_step: Text
    site: Text
    hazard: Text
    observation: Text
    evidence_ref: Text
    existing_controls: Text
    gap: Text
    consequence: Text
    initial: Assessment
    action: Text
    owner: Name
    due: date


class Change(Input):
    version: int = Field(strict=True, ge=1)
    action: Literal["submit", "return", "close"]
    actor: Name
    note: Text
    evidence_ref: Text
    residual: Assessment | None = None

    @model_validator(mode="after")
    def validate_residual(self) -> Change:
        if (self.action == "close") != (self.residual is not None):
            raise ValueError("仅在复查通过时填写剩余风险与评分理由")
        return self


def register(state: RunState, observation: Observation) -> dict:
    if state.phase != Phase.DONE or not state.report:
        raise ValueError("请先完成研究及所需审批")
    if any(v.rule_results.get("verification_disabled") for v in state.verifications):
        raise ValueError("不能从关闭核验的评测任务登记隐患")
    pool = state.field_clues if state.integrated else state.risks
    risk = next((r for r in pool if r.id == observation.risk_id), None)
    if risk is None:
        raise ValueError("当前报告没有该风险线索")
    evidence = state.evidence_map()
    return {
        "action": "register",
        "status": "open",
        "version": 1,
        "at": utc_now(),
        "record": {
            **observation.model_dump(mode="json"),
            "initial": observation.initial.assessed(),
        },
        "source": {
            "suggested_hazard": risk.hazard,
            "references": [risk.source, risk.url] if state.integrated else [
                evidence[i].citation for i in risk.evidence_ids if i in evidence
            ],
            "demo": any(e.demo for e in state.evidence),
            "matrix": "demo-5x5-v1",
        },
    }


def transition(events: list[dict], change: Change) -> dict:
    previous = events[-1]
    if change.version != previous["version"]:
        raise ValueError("记录已更新，请刷新台账")
    target = {
        ("open", "submit"): "review",
        ("review", "return"): "open",
        ("review", "close"): "closed",
    }.get((previous["status"], change.action))
    if not target:
        raise ValueError("当前阶段不支持此操作")
    owner = events[0]["record"]["owner"]
    # 演示签名仅用于角色分离提示，不提供身份认证。
    if (change.actor.casefold() == owner.casefold()) != (change.action == "submit"):
        raise ValueError("由整改责任人提交，其他人员复查")
    return {
        **change.model_dump(exclude={"residual"}),
        "version": change.version + 1,
        "at": utc_now(),
        "status": target,
        "residual": change.residual.assessed() if change.residual else None,
    }


def summarize(finding_id: str, events: list[dict], today: date) -> dict:
    last = events[-1]
    record = events[0]["record"]
    return {
        "id": finding_id,
        "version": last["version"],
        "status": last["status"],
        "overdue": last["status"] != "closed" and date.fromisoformat(record["due"]) < today,
        "events": events,
    }
