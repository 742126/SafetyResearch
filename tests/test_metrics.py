from safetyresearch.evaluation.metrics import (
    bootstrap_mean_ci,
    cause_coverage,
    citation_prf,
    citation_prf_by_doc,
    cohen_kappa,
    risk_binary,
)


def test_citation_prf():
    result = citation_prf(["A", "B", "X"], ["A", "B", "C"])
    assert result["citation_precision"] == 0.6667
    assert result["citation_recall"] == 0.6667
    assert result["citation_f1"] == 0.6667


def test_citation_prf_empty():
    assert citation_prf([], []) == {
        "citation_precision": 0.0,
        "citation_recall": 1.0,
        "citation_f1": 0.0,
    }


def test_document_level_citation_prf():
    predicted = ["STD:DEMO-GB-30871:6.2", "STD:DEMO-GB-30871:7.1", "LAW:演示消防法:2021:第16条"]
    gold = ["STD:DEMO-GB-30871:6.2"]
    result = citation_prf_by_doc(predicted, gold)
    assert result["doc_precision"] == 0.5  # 2 篇文档中命中 1 篇
    assert result["doc_recall"] == 1.0
    assert result["doc_f1"] == 0.6667


def test_cause_coverage():
    assert cause_coverage(["管理缺陷"], ["管理缺陷", "人的不安全行为"]) == 0.5
    assert cause_coverage(["管理缺陷"], []) == 1.0


def test_kappa():
    assert cohen_kappa(["high", "low", "high"], ["high", "low", "high"]) == 1.0
    assert cohen_kappa([], []) == 0.0
    assert -1.0 <= cohen_kappa(["high", "high"], ["low", "low"]) <= 1.0
    assert risk_binary("重大") == "high"
    assert risk_binary("一般") == "low"


def test_bootstrap_mean_ci():
    values = [0.2] * 10 + [0.8] * 10
    low, high = bootstrap_mean_ci(values, rounds=500)
    assert low <= 0.5 <= high
    assert low < high
    # 确定性随机种子：重复计算结果一致
    assert bootstrap_mean_ci(values, rounds=500) == [low, high]

    assert bootstrap_mean_ci([]) == [0.0, 0.0]
    assert bootstrap_mean_ci([0.42]) == [0.42, 0.42]
