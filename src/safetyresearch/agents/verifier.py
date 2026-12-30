"""Verifier Agent：六条规则的确定性核验（不依赖 LLM，可审计）。"""

from __future__ import annotations

from datetime import date, datetime

from ..domain.alignment import align
from ..domain.cause_taxonomy import CAUSE_TAXONOMY
from ..domain.citation import parse_citation
from ..domain.text import containment
from ..knowledge import official
from ..models import Claim, ClaimStatus, Evidence, RunState, SourceType, Verification
from .base import Agent

NEGATIONS = ("禁止", "不得", "严禁", "不应", "不可")
DUTIES = ("必须", "应当", "应", "需", "务必")

RULE_NAMES = [
    "citation_exists",
    "version_effective",
    "industry_applicable",
    "claim_supported",
    "cause_consistent",
    "no_contradiction",
]


class Verifier(Agent):
    name = "verifier"
    allowed_tools: list[str] = []
    output_schema = "list[Verification]"

    def verify(self, state: RunState) -> list[Verification]:
        if state.evidence_source == "official":
            return official.verify(state, self.emit)
        evidence_map = state.evidence_map()
        contradictions = self.detect_contradictions(state.claims)
        results: list[Verification] = []
        for claim in state.claims:
            results.append(
                self.verify_claim(
                    claim,
                    evidence_map,
                    state.industry,
                    contradicting=contradictions.get(claim.id, set()),
                )
            )
        supported = sum(1 for v in results if v.status == ClaimStatus.SUPPORTED)
        self.emit("verify.done", f"supported={supported}/{len(results)}")
        return results

    # ------------------------------------------------------------------
    def verify_claim(
        self,
        claim: Claim,
        evidence_map: dict[str, Evidence],
        industry: str,
        contradicting: set[str] | None = None,
    ) -> Verification:
        reasons: list[str] = []
        rules: dict[str, bool] = {}
        refs = list(dict.fromkeys(claim.evidence_ids))
        evidence = [evidence_map[i] for i in refs if i in evidence_map]

        # Check every reference, including IDs that appear only in later retrieval rounds.
        unknown = set(claim.evidence_ids).difference(evidence_map) | set(claim.unseen_ids)
        rules["citation_exists"] = bool(evidence) and not unknown and all(
            (parsed := parse_citation(e.citation)) and parsed.kind == e.source_type.value
            for e in evidence
        )
        if unknown:
            reasons.append("缺失或抽取时不可见的证据 ID: " + ", ".join(sorted(unknown)))
        elif not rules["citation_exists"]:
            reasons.append("引用缺失、格式非法或类型不符")

        # 规则 2：法规/标准版本在有效期内
        rules["version_effective"] = self._version_effective(evidence, reasons)

        # 规则 3：适用于该行业
        rules["industry_applicable"] = self._industry_applicable(evidence, industry)
        if not rules["industry_applicable"]:
            reasons.append(f"证据适用行业与「{industry}」不匹配")

        # 每条引用独立对齐，不能用一条正确证据替其余引用背书。
        spans = []
        for item in evidence:
            span, reason = align(claim.text, item, self.settings.support_threshold)
            if span is None:
                reasons.append(f"{item.id}: {reason}")
            else:
                spans.append(span)
        rules["claim_supported"] = bool(spans) and len(spans) == len(refs) and not unknown

        # 规则 5：事故原因与证据一致
        rules["cause_consistent"] = self._cause_consistent(claim, evidence)
        if not rules["cause_consistent"]:
            reasons.append("事故原因分类与证据内容不一致")

        # 规则 6：无相互矛盾声明
        contradiction = contradicting or set()
        rules["no_contradiction"] = not contradiction
        if contradiction:
            reasons.append("与其它声明存在义务/禁止性冲突: " + ", ".join(sorted(contradiction)))

        if not rules["no_contradiction"]:
            status = ClaimStatus.CONTRADICTED
        elif all(rules.values()):
            status = ClaimStatus.SUPPORTED
        else:
            status = ClaimStatus.UNSUPPORTED

        return Verification(
            claim_id=claim.id,
            spans=spans,
            status=status,
            reasons=reasons,
            rule_results=rules,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _version_effective(evidence: list[Evidence], reasons: list[str]) -> bool:
        applicable = [e for e in evidence if e.source_type in (SourceType.LAW, SourceType.STD)]
        if not applicable:
            return True
        for item in applicable:
            raw = (item.effective_date or "").strip()
            if not raw:
                reasons.append(f"{item.citation} 缺少生效日期，无法核验版本有效性")
                return False
            try:
                effective = datetime.strptime(raw[:10], "%Y-%m-%d").date()
            except ValueError:
                reasons.append(f"{item.citation} 生效日期格式非法: {raw}")
                return False
            if effective > date.today():
                reasons.append(f"{item.citation} 尚未生效（生效日期 {raw}）")
                return False
        return True

    @staticmethod
    def _industry_applicable(evidence: list[Evidence], industry: str) -> bool:
        return bool(evidence) and all(
            not item.industry or item.industry == "通用" or industry == "通用"
            or industry in item.industry or item.industry in industry
            for item in evidence
        )

    @staticmethod
    def _cause_consistent(claim: Claim, evidence: list[Evidence]) -> bool:
        if claim.claim_type != "case_cause":
            return True
        if not claim.causes or not evidence:
            return False
        text = " ".join(e.text for e in evidence)
        return all(
            any(kw in text for kw in CAUSE_TAXONOMY.get(cause, []))
            for cause in claim.causes
        )

    # ------------------------------------------------------------------
    @staticmethod
    def detect_contradictions(claims: list[Claim]) -> dict[str, set[str]]:
        """高重合度且一方为禁止、另一方为义务的声明视为矛盾。"""
        conflicts: dict[str, set[str]] = {}
        for i, left in enumerate(claims):
            for right in claims[i + 1 :]:
                similarity = max(
                    containment(left.text, right.text),
                    containment(right.text, left.text),
                )
                if similarity < 0.75:
                    continue
                left_neg = any(w in left.text for w in NEGATIONS)
                left_duty = not left_neg and any(w in left.text for w in DUTIES)
                right_neg = any(w in right.text for w in NEGATIONS)
                right_duty = not right_neg and any(w in right.text for w in DUTIES)
                if (left_neg and right_duty) or (left_duty and right_neg):
                    conflicts.setdefault(left.id, set()).add(right.id)
                    conflicts.setdefault(right.id, set()).add(left.id)
        return conflicts
