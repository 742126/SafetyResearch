"""Reporter Agent：只使用「已核验」的声明生成报告，未核验内容进入弃答区。"""

from __future__ import annotations

from ..domain.citation import authority_rank, citation_sort_key
from ..knowledge import generation, official, practice
from ..logging_utils import get_logger
from ..models import Claim, Report, RunState
from .base import Agent

logger = get_logger(__name__)

_SYSTEM = """按研究问题的相关性从给定声明中选取最多 5 条。
仅返回 JSON，例如 {"claim_ids":["C001","C003"]}，不要改写声明。"""


class Reporter(Agent):
    name = "reporter"
    allowed_tools: list[str] = []
    output_schema = "Report"

    def build(self, state: RunState) -> Report:
        if state.evidence_source == "official":
            if state.team:
                from .team import finalize

                finalize(state, self.emit)
            if state.integrated:
                practice.attach_clues(state)
            if state.generate:
                generation.synthesize(state, self.llm, self.emit)
            return official.report(state)
        evidence_map = state.evidence_map()
        supported = []
        checks = state.verification_map()
        # 等义匹配仅用于判断是否有依据，展示仍使用原始证据措辞。
        for claim in state.supported_claims:
            for span in checks[claim.id].spans:
                if span.method != "literal":
                    quote = evidence_map[span.evidence_id].text[span.start : span.end]
                    claim = claim.model_copy(update={"text": quote})
                    break
            supported.append(claim)
        unsupported = state.unsupported_claims

        citations = sorted(
            {
                evidence_map[i].citation
                for claim in supported
                for i in claim.evidence_ids
                if i in evidence_map
            },
            key=citation_sort_key,
        )

        disabled = any(v.rule_results.get("verification_disabled") for v in state.verifications)
        label = "未核验" if disabled else "已核验"
        summary_lines = self._summary(state, supported, evidence_map)
        is_demo = any(e.demo for e in state.evidence)

        parts: list[str] = [f"# {state.question} — 安全研究报告", ""]
        if is_demo:
            parts += [
                "> 数据说明：本报告基于 **DEMO 演示语料** 生成，仅用于系统能力演示，"
                "不能作为真实合规依据。正式使用前须由专业人员复核。",
                "",
            ]
        parts += [
            "## 一、研究范围",
            "",
            f"- 研究问题：{state.question}",
            f"- 适用行业：{state.industry}",
            f"- 运行标识：run_id=`{state.run_id}`，trace_id=`{state.trace_id}`",
            f"- 流程统计：子问题 {len(state.sub_questions)} 个 / 证据 {len(state.evidence)} 条 / "
            f"声明 {len(state.claims)} 条（{label} {len(supported)} 条）/ 风险项 {len(state.risks)} 个 / "
            f"补充检索 {state.replan_count} 次",
            "",
            f"## 二、核心结论（{label}声明）",
            "",
        ]
        parts += summary_lines or ["- 本次研究未获得可核验的结论，已按弃答处理。"]
        parts += [
            "",
            "## 三、法规与标准依据",
            "",
            "| 引用 ID | 效力级别 | 来源 | 条款 | 支撑要点 |",
            "| --- | --- | --- | --- | --- |",
        ]
        rows = self._citation_rows(supported, evidence_map)
        parts += rows or ["| — | — | — | 无已核验引用 |"]
        parts += ["", "## 四、事故案例与原因分析", ""]
        parts += self._case_lines(supported, evidence_map)
        parts += ["", "## 五、风险矩阵与管控措施", ""]
        parts += ["> 风险评分和措施为待人工复核的建议，未经过声明级核验。", ""]
        parts += ["> 5×5 矩阵仅为演示分级。风险等级不代表事故隐患类别，也不构成作业许可。", ""]
        parts += self._risk_table(state)
        parts += ["", "## 六、未解决问题与弃答声明", ""]
        parts += ["消融实验未执行核验。"] if disabled else self._abstain_lines(state, unsupported)
        parts += ["", "## 七、核验范围", ""]
        if disabled:
            parts += ["> 消融实验已关闭核验，本报告不得用于审核。", ""]
        else:
            parts += [
                "- 检查了引用、来源类型、生效日期、行业和原文对应关系。",
                "- 仅检查生效日期，未核实文件是否废止或被替代。规则匹配不能代替专业判断。",
                "",
            ]

        markdown = "\n".join(parts)
        self.emit("report.done", f"chars={len(markdown)}, citations={len(citations)}")
        return Report(markdown=markdown, citations=citations)

    # ------------------------------------------------------------------
    def _summary(self, state: RunState, supported: list[Claim], evidence_map: dict) -> list[str]:
        if not supported:
            return []
        candidates = {c.id: c for c in supported[:8]}
        selected = list(candidates)
        if self.llm.available:
            try:
                blocks = [f"[{key}] {claim.text}" for key, claim in candidates.items()]
                user = f"研究问题：{state.question}\n声明：\n" + "\n".join(blocks)
                data = self.llm.complete_json(_SYSTEM, user, temperature=0.1, max_tokens=300)
                ids = data.get("claim_ids")
                if not isinstance(ids, list) or not ids or not all(i in candidates for i in ids):
                    raise ValueError("摘要选择了未知声明或返回格式无效")
                selected = list(dict.fromkeys(ids))[:5]
            except Exception as exc:
                logger.warning("Reporter 声明选择失败，使用模板: %s", exc)
                self.emit("report.fallback", str(exc)[:200])
        lines = []
        for key in selected:
            claim = candidates[key]
            refs = "；".join(
                evidence_map[i].citation for i in claim.evidence_ids if i in evidence_map
            )
            suffix = f"（引用：{refs}）" if refs else ""
            lines.append(f"- {claim.text}{suffix}")
        return lines

    # ------------------------------------------------------------------
    @staticmethod
    def _citation_rows(supported: list[Claim], evidence_map: dict) -> list[str]:
        unique = {}
        for claim in supported:
            for evidence_id in claim.evidence_ids:
                item = evidence_map.get(evidence_id)
                if item is not None and item.citation not in unique:
                    unique[item.citation] = (item, claim.text)
        ordered = sorted(
            unique.values(),
            key=lambda pair: (
                authority_rank(pair[0].authority),
                citation_sort_key(pair[0].citation),
            ),
        )
        rows: list[str] = []
        for item, text in ordered:
            highlight = text.replace("|", "｜")
            title = item.title.replace("|", "｜")
            authority = item.authority or "—"
            rows.append(
                f"| `{item.citation}` | {authority} | {title} | {item.section} | {highlight} |"
            )
        return rows

    @staticmethod
    def _case_lines(supported: list[Claim], evidence_map: dict) -> list[str]:
        lines: list[str] = []
        for claim in supported:
            if claim.claim_type not in {"case_cause", "case_fact"}:
                continue
            refs = "；".join(
                evidence_map[i].citation for i in claim.evidence_ids if i in evidence_map
            )
            causes = "、".join(claim.causes) if claim.causes else "事实描述（未作原因判定）"
            lines.append(f"- 案例依据：{claim.text}（引用：{refs}）")
            lines.append(f"  - 原因分类：{causes}")
        return lines or ["- 本次检索未获得可核验的事故案例结论。"]

    @staticmethod
    def _risk_table(state: RunState) -> list[str]:
        if not state.risks:
            return ["无风险项。"]
        lines = [
            "| 风险 | 可能性 | 严重度 | 风险值 | 等级 | 主要管控措施 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for risk in sorted(state.risks, key=lambda r: r.score, reverse=True):
            controls = "；".join(risk.controls[:3]).replace("|", "｜")
            hazard = risk.hazard.replace("|", "｜")
            lines.append(
                f"| {hazard} | {risk.likelihood} | {risk.severity} | {risk.score} | "
                f"{risk.level} | {controls} |"
            )
        return lines

    @staticmethod
    def _abstain_lines(state: RunState, unsupported: list[Claim]) -> list[str]:
        if not unsupported:
            return ["无。所有抽取声明均通过六条规则核验。"]
        verification_map = state.verification_map()
        lines = []
        for claim in unsupported[:10]:
            reasons = verification_map.get(claim.id)
            reason = "；".join(reasons.reasons) if reasons and reasons.reasons else "未通过核验"
            lines.append(f"- 声明「{claim.text[:80]}」未通过核验，已弃答（原因：{reason}）")
        return lines
