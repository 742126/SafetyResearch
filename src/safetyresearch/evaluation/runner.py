"""评测执行器：加载场景、运行系统/基线、计算指标并落盘。"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT, Settings
from ..domain.risk_matrix import max_level
from ..llm import LLMClient
from ..logging_utils import get_logger
from ..models import ResearchRequest, RunState
from ..orchestrator import Orchestrator
from ..tools.bm25 import CorpusIndex
from .metrics import (
    bootstrap_mean_ci,
    cause_coverage,
    citation_prf,
    citation_prf_by_doc,
    cohen_kappa,
    mean,
    risk_binary,
)

logger = get_logger(__name__)

MODES = ("full", "no_verifier", "no_planner", "single")
_CITATION_RE = re.compile(r"(?:LAW|STD|ACC|DOC):[^\s，。；;、）)]+")

_SINGLE_SYSTEM = """你是安全合规专家。请基于给定资料回答用户问题，并给出引用 ID。
只使用资料中的引用，不得编造。回答控制在 300 字以内。"""


@dataclass
class Scenario:
    id: str
    question: str
    industry: str
    gold_citations: list[str] = field(default_factory=list)
    gold_causes: list[str] = field(default_factory=list)
    expected_risk_level: str = "一般"
    notes: str = ""

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> Scenario:
        return cls(
            id=str(record["id"]),
            question=str(record["question"]),
            industry=str(record.get("industry", "通用")),
            gold_citations=[str(c) for c in record.get("gold_citations", [])],
            gold_causes=[str(c) for c in record.get("gold_causes", [])],
            expected_risk_level=str(record.get("expected_risk_level", "一般")),
            notes=str(record.get("notes", "")),
        )


def load_dataset(path: Path) -> list[Scenario]:
    scenarios: list[Scenario] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            scenarios.append(Scenario.from_record(json.loads(line)))
    return scenarios


# ----------------------------------------------------------------------
def _state_metrics(state: RunState, scenario: Scenario) -> dict[str, Any]:
    report = state.report
    citations = report.citations if report else []
    predicted_causes = sorted(
        {cause for claim in state.supported_claims for cause in claim.causes}
        | {risk.cause for risk in state.risks if risk.cause}
    )
    predicted_level = max_level([risk.level for risk in state.risks])
    total = len(state.claims)
    supported = len(state.supported_claims)
    return {
        "phase": state.phase.value,
        "success": 1.0 if state.phase.value == "DONE" else 0.0,
        **citation_prf(citations, scenario.gold_citations),
        **citation_prf_by_doc(citations, scenario.gold_citations),
        "cause_coverage": cause_coverage(predicted_causes, scenario.gold_causes),
        "predicted_causes": predicted_causes,
        "risk_level": predicted_level,
        "risk_expected": scenario.expected_risk_level,
        "risk_match": 1.0 if predicted_level == scenario.expected_risk_level else 0.0,
        "claims_total": total,
        "claims_supported": supported,
        "support_rate": round(supported / total, 4) if total else 0.0,
        "abstain_rate": round((total - supported) / total, 4) if total else 0.0,
        "replans": state.replan_count,
        "tokens": int(
            state.usage.get("prompt_tokens", 0) + state.usage.get("completion_tokens", 0)
        ),
        "cost": state.usage.get("cost", 0.0),
        "errors": state.errors,
    }


def _single_shot(
    settings: Settings, llm: LLMClient, index: CorpusIndex, scenario: Scenario
) -> dict[str, Any]:
    """基线：单次 LLM 回答（无规划/抽取/核验），或离线时的 Top-K 直出。"""
    hits = index.search(scenario.question, top_k=5, industry=scenario.industry)
    citations: list[str] = []
    answer = ""
    if llm.available:
        context = "\n".join(f"[{h.citation}] {h.text[:300]}" for h in hits)
        answer = llm.complete(
            _SINGLE_SYSTEM,
            f"问题：{scenario.question}\n\n资料：\n{context}",
            max_tokens=800,
        )
        allowed = {d.citation for d in hits}
        citations = [c for c in _CITATION_RE.findall(answer) if c in allowed]
    else:
        citations = [h.citation for h in hits]
    return {
        "phase": "SINGLE",
        "success": 1.0 if citations else 0.0,
        **citation_prf(citations, scenario.gold_citations),
        **citation_prf_by_doc(citations, scenario.gold_citations),
        "cause_coverage": cause_coverage([], scenario.gold_causes),
        "predicted_causes": [],
        "risk_level": "未知",
        "risk_expected": scenario.expected_risk_level,
        "risk_match": 0.0,
        "claims_total": 0,
        "claims_supported": 0,
        "support_rate": 0.0,
        "abstain_rate": 0.0,
        "replans": 0,
        "tokens": 0,
        "cost": 0.0,
        "errors": [],
    }


def _aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "success",
        "citation_precision",
        "citation_recall",
        "citation_f1",
        "doc_precision",
        "doc_recall",
        "doc_f1",
        "cause_coverage",
        "risk_match",
        "support_rate",
        "abstain_rate",
        "latency_ms",
        "cost",
        "tokens",
    ]
    aggregate = {key: mean([float(r.get(key, 0.0)) for r in results]) for key in keys}
    ci_keys = (
        "success",
        "citation_precision",
        "citation_recall",
        "citation_f1",
        "doc_precision",
        "doc_recall",
        "doc_f1",
        "cause_coverage",
        "risk_match",
        "latency_ms",
    )
    for key in ci_keys:
        aggregate[f"{key}_ci95"] = bootstrap_mean_ci([float(r.get(key, 0.0)) for r in results])
    paired = [
        (r["risk_level"], r["risk_expected"])
        for r in results
        if r.get("risk_level") not in (None, "未知")
    ]
    aggregate["risk_kappa"] = (
        cohen_kappa([risk_binary(a) for a, _ in paired], [risk_binary(b) for _, b in paired])
        if paired
        else 0.0
    )
    return aggregate


def _ci_cell(agg: dict[str, Any], key: str, kind: str = "num") -> str:
    interval = agg.get(f"{key}_ci95")
    if not interval:
        return "—"
    low, high = interval
    if kind == "pct":
        return f"[{low:.1%}, {high:.1%}]"
    if kind == "ms":
        return f"[{low:.0f}, {high:.0f}]"
    return f"[{low:.3f}, {high:.3f}]"


def format_markdown(result: dict[str, Any]) -> str:
    agg = result["aggregate"]
    lines = [
        f"# SafetyResearch 评测报告（mode={result['mode']}）",
        "",
        f"- 场景数：{len(result['scenarios'])}",
        f"- 生成时间：{result['generated_at']}",
        f"- 模型：{result['model']}（offline={result['offline']}）",
        "",
        "## 聚合指标",
        "",
        "| 指标 | 数值 | 95% CI（场景 bootstrap） |",
        "| --- | --- | --- |",
        f"| 任务成功率 | {agg['success']:.2%} | {_ci_cell(agg, 'success', 'pct')} |",
        f"| 引用 Precision | {agg['citation_precision']:.4f} | "
        f"{_ci_cell(agg, 'citation_precision')} |",
        f"| 引用 Recall | {agg['citation_recall']:.4f} | {_ci_cell(agg, 'citation_recall')} |",
        f"| 引用 F1 | {agg['citation_f1']:.4f} | {_ci_cell(agg, 'citation_f1')} |",
        f"| 文档级引用 Precision | {agg['doc_precision']:.4f} | {_ci_cell(agg, 'doc_precision')} |",
        f"| 文档级引用 Recall | {agg['doc_recall']:.4f} | {_ci_cell(agg, 'doc_recall')} |",
        f"| 文档级引用 F1 | {agg['doc_f1']:.4f} | {_ci_cell(agg, 'doc_f1')} |",
        f"| 事故原因覆盖度 | {agg['cause_coverage']:.4f} | {_ci_cell(agg, 'cause_coverage')} |",
        f"| 风险等级一致率 | {agg['risk_match']:.2%} | {_ci_cell(agg, 'risk_match', 'pct')} |",
        f"| 风险 Kappa | {agg['risk_kappa']:.4f} | — |",
        f"| 声明核验通过率 | {agg['support_rate']:.2%} | — |",
        f"| 弃答率 | {agg['abstain_rate']:.2%} | — |",
        f"| 平均延迟 (ms) | {agg['latency_ms']:.0f} | {_ci_cell(agg, 'latency_ms', 'ms')} |",
        f"| 平均成本 (元, 估算) | {agg['cost']:.6f} | — |",
        "",
        "> CI 由场景级指标有放回重采样 1000 次得到，只反映场景抽样不确定性；"
        "离线规则模式下不含模型波动，也不覆盖标注分歧与语料偏差。",
        "",
        "## 逐场景结果",
        "",
        "| 场景 | 行业 | 阶段 | 引用F1 | 原因覆盖 | 风险等级(预测/期望) | 延迟ms |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in result["scenarios"]:
        lines.append(
            f"| {row['id']} | {row['industry']} | {row['phase']} | "
            f"{row['citation_f1']:.3f} | {row['cause_coverage']:.3f} | "
            f"{row['risk_level']}/{row['risk_expected']} | {row['latency_ms']:.0f} |"
        )
    return "\n".join(lines) + "\n"


def evaluate(
    settings: Settings,
    *,
    dataset_path: Path | None = None,
    limit: int | None = None,
    mode: str = "full",
    output_dir: Path | None = None,
) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"mode 必须是 {MODES} 之一")
    dataset_path = dataset_path or settings.eval_dataset
    scenarios = load_dataset(dataset_path)
    if limit:
        scenarios = scenarios[:limit]

    index = CorpusIndex.from_dir(settings.corpus_path)
    llm = LLMClient(settings)
    orchestrator = Orchestrator(
        settings,
        enable_planner=mode != "no_planner",
        enable_verifier=mode != "no_verifier",
        index=index,
        llm=llm,
    )

    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        started = time.perf_counter()
        usage_before = llm.snapshot()
        if mode == "single":
            row = _single_shot(settings, llm, index, scenario)
        else:
            state = orchestrator.run(
                ResearchRequest(question=scenario.question, industry=scenario.industry)
            )
            row = _state_metrics(state, scenario)
        usage_after = llm.snapshot()
        row["tokens"] = int(
            usage_after["prompt_tokens"]
            + usage_after["completion_tokens"]
            - usage_before["prompt_tokens"]
            - usage_before["completion_tokens"]
        )
        row["cost"] = round(usage_after["cost"] - usage_before["cost"], 6)
        row["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        row["id"] = scenario.id
        row["industry"] = scenario.industry
        rows.append(row)
        logger.info(
            "eval %s: f1=%.3f reason_cov=%.3f risk=%s",
            scenario.id,
            row["citation_f1"],
            row["cause_coverage"],
            row["risk_level"],
        )

    result: dict[str, Any] = {
        "mode": mode,
        "model": settings.llm_model,
        "offline": not llm.available,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scenarios": rows,
        "aggregate": _aggregate(rows),
    }
    result["summary_markdown"] = format_markdown(result)

    out_dir = Path(output_dir) if output_dir else PROJECT_ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"{mode}_{stamp}.json"
    md_path = out_dir / f"{mode}_{stamp}.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(result["summary_markdown"], encoding="utf-8")
    result["json_path"] = str(json_path)
    result["markdown_path"] = str(md_path)
    return result
