"""Tests for the evaluator, independent of any particular detector score."""

import hashlib
import json
from collections import Counter

import pytest

from safetyresearch.evaluation import grounding


def test_original_gate():
    assert grounding.baseline("可更改流转记录。", "应当更改流转记录。") == ""
    assert grounding.baseline("档案保存3天。", "档案保留3年。") == ""
    assert grounding.baseline("档案保存3天。", "档案保留4天。")
    assert grounding.baseline("员工可参加分享会。", "员工可参加分享会并确认合规。")
    assert grounding.baseline("可归档。", "归档。")


def test_fixed_dataset_and_identical_controls():
    result = grounding.run(checker=grounding.baseline)
    assert result["sha256"] == hashlib.sha256(grounding.DATASET.read_bytes()).hexdigest()
    assert result["summary"]["baseline"] == result["summary"]["current"]
    assert Counter(p["category"] for p in result["rows"]) == {
        c: 6 for c in ("主体", "义务强度", "否定", "数量", "单位", "触发条件", "例外")
    }
    for cat in result["per_category"].values():
        assert cat["baseline"] == cat["current"]
        assert cat["baseline"]["pairs"] == 6


def test_each_pair_requires_both_labels_correct(tmp_path):
    raw = grounding.DATASET.read_text(encoding="utf8").splitlines()[:3]
    file = tmp_path / "three.jsonl"
    file.write_text("\n".join(raw), encoding="utf8")
    # One pair correct, one blocks both, one allows both.
    outcomes = iter(["", "语义变形", "误拒原句改写", "语义变形", "", ""])
    seen = []

    def check(quote, candidate):
        seen.append((quote, candidate))
        return next(outcomes)

    rows = list(map(json.loads, raw))
    result = grounding.run(file, checker=check)
    assert seen == [(r["quote"], r[k]) for r in rows for k in ("faithful", "distorted")]
    assert result["summary"]["current"] == {
        "pairs": 3,
        "faithful_kept": 2,
        "retention_rate": 0.6667,
        "distorted_blocked": 2,
        "interception_rate": 0.6667,
        "both_correct": 1,
        "pair_success_rate": 0.3333,
        "false_reject_ids": [rows[1]["id"]],
        "missed_ids": [rows[2]["id"]],
    }
    assert result["rows"][1]["current"]["faithful_rejection"] == "误拒原句改写"
    assert result["rows"][2]["current"]["miss"]


def test_invalid_or_corrupted_inputs_are_not_counted_as_success(tmp_path):
    file = tmp_path / "invalid.jsonl"
    line = grounding.DATASET.read_text(encoding="utf8").splitlines()[0]
    duplicate = json.loads(line)
    duplicate["distorted"] = duplicate["faithful"]
    for content in ("", line + "\n" + line, json.dumps(duplicate)):
        file.write_text(content, encoding="utf8")
        with pytest.raises(ValueError):
            grounding.run(file, checker=grounding.baseline)
    with pytest.raises(TypeError):
        grounding.run(checker=lambda *_: None)
