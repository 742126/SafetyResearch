"""Official link discovery. The directory is never a source of claim evidence."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Plus

from .domain.text import normalize, tokenize

SOURCES = json.loads(Path(__file__).with_name("references.json").read_text(encoding="utf8"))
INDEX = BM25Plus([tokenize(" ".join([s["title"], *s["terms"]])) for s in SOURCES])
NUMBER = re.compile(r"(?:gb(?:/t)?|aq)\d{4,6}(?:[-—]\d{4})?(?![\d.—-])", re.I)


class SourceQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=2, max_length=600)
    profile: Literal["工贸", "化工", "未确认", "其他"] = "未确认"
    as_of: date | None = None


def search_sources(q: SourceQuery) -> dict:
    """Topic or explicit number → profile & date filters → BM25Plus within eligible results."""
    text = normalize(q.question).replace("—", "-").replace("－", "-")
    numbers = NUMBER.findall(text)
    has_code = re.search(r"(?:gb(?:/t)?|aq)\d", text)
    scores = INDEX.get_scores(tokenize(text))
    matches = []
    for s, score in zip(SOURCES, scores, strict=True):
        if has_code:
            code = NUMBER.match(normalize(s["title"]))
            terms = [n for n in numbers if code and (code[0] == n or code[0].split("-")[0] == n)]
        else:
            terms = [t for t in s["terms"] if t in text]
        if terms:
            matches.append((s, terms, float(score)))
    matches.sort(key=lambda m: -m[2])
    result = {
        "status": "abstain",
        "notice": "目录未覆盖此问题，请核对主管部门原文。",
        "candidates": [],
        "references": [],
        "excluded": [],
        "questions": [],
        "metadata_only": True,
        "as_of": q.as_of,
        "profile": q.profile,
    }
    if not matches:
        return result
    if q.profile == "未确认" and any(s["profile"] != "全部" for s, _, _ in matches):
        result["questions"].append("请确认企业业务及作业区域，再选择工贸或化工检索范围。")
    if (q.profile == "工贸" and "化工企业" in text) or (q.profile == "化工" and "工贸企业" in text):
        result["questions"].append("问题中的企业类型与筛选范围不一致，请核对后再检索。")
    if q.as_of is None:
        result["questions"].append("请填写审查基准日。事故复盘时请区分事发日与本次审查日。")
    if result["questions"]:
        result.update(status="clarify", notice="还缺少检索条件")
        return result
    for s, terms, score in matches:
        row = {
            k: s[k]
            for k in ("source_id", "title", "type", "url", "effective_date", "note", "usage")
        }
        row.update(matched=terms, score=round(score, 3))
        reason = ""
        if s["kind"] == "retired":
            reason = "旧版已废止，历史沿革未完整收录"
        elif s["profile"] not in ("全部", q.profile):
            reason = "与选择的检索范围不同"
        elif s["kind"] == "reference":
            result["references"].append(row)
            continue
        elif not s["effective_date"] or date.fromisoformat(s["effective_date"]) > q.as_of:
            reason = "该版本在基准日尚未实施或日期未知"
        if reason:
            result["excluded"].append({**row, "reason": reason})
        else:
            result["candidates"].append(row)
    if result["candidates"]:
        result.update(status="candidates", notice="待核对原文的文件")
    elif result["references"]:
        result.update(notice="只有参考资料，无法给出规范依据。")
    elif result["excluded"]:
        result.update(notice="匹配文件均已排除，不能据此确认适用依据。")
    return result
