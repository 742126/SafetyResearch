"""Offline labelled claim/evidence replay. No model calls and no production DB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..agents.verifier import Verifier
from ..config import PROJECT_ROOT, Settings
from ..llm import LLMClient
from ..models import Claim, ClaimStatus, Evidence, SourceType

DATASET = PROJECT_ROOT / "data/eval/verification.jsonl"


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    category: str
    evidence: str
    claim: str
    supported: bool
    ids: list[str] = Field(default_factory=lambda: ["E1"])
    second: str | None = None
    second_industry: str = "甲类"


def run(dataset: Path = DATASET) -> dict:
    settings = Settings(offline=True)
    verifier = Verifier(settings, LLMClient(settings))
    rows = []
    seen = set()
    for line in dataset.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        case = Case.model_validate_json(line)
        if case.id in seen:
            raise ValueError(f"重复用例 ID: {case.id}")
        seen.add(case.id)
        evidence = {}
        for key, text, industry in (
            ("E1", case.evidence, "甲类"),
            ("E2", case.second, case.second_industry),
        ):
            if text is not None:
                evidence[key] = Evidence(
                    id=key,
                    doc_id=key,
                    source_type=SourceType.DOC,
                    title="演示材料",
                    citation=f"DOC:DEMO:{key}",
                    text=text,
                    industry=industry,
                )
        claim = Claim(id=case.id, text=case.claim, evidence_ids=case.ids)
        result = verifier.verify_claim(claim, evidence, "甲类")
        rows.append(
            {
                "id": case.id,
                "category": case.category,
                "expected": case.supported,
                "accepted": result.status == ClaimStatus.SUPPORTED,
                "reasons": result.reasons,
                "methods": [span.method for span in result.spans],
            }
        )
    good = sum(row["expected"] for row in rows)
    bad = len(rows) - good
    if not good or not bad:
        raise ValueError("评测集必须同时含正确与错误声明")
    fa = sum(not row["expected"] and row["accepted"] for row in rows)
    fr = sum(row["expected"] and not row["accepted"] for row in rows)
    return {
        "valid": good,
        "invalid": bad,
        "false_accepts": fa,
        "false_rejects": fr,
        "false_accept_rate": fa / bad,
        "false_reject_rate": fr / good,
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.dataset)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(
        f"错误放行 {result['false_accepts']}/{result['invalid']} "
        f"({result['false_accept_rate']:.1%}) | "
        f"正确误拒 {result['false_rejects']}/{result['valid']} "
        f"({result['false_reject_rate']:.1%})"
    )


if __name__ == "__main__":
    main()
