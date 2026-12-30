from safetyresearch.domain.cause_taxonomy import classify_causes, primary_cause
from safetyresearch.domain.citation import authority_rank
from safetyresearch.domain.risk_matrix import matrix_table, max_level, risk_level, risk_score


def test_authority_rank():
    assert authority_rank("法律") < authority_rank("行政法规")
    assert authority_rank("行政法规") < authority_rank("国家标准")
    assert authority_rank("国家标准") < authority_rank("事故报告")
    assert authority_rank("未知") > authority_rank("企业文档")


def test_risk_score_and_level():
    assert risk_score(4, 5) == 20
    assert risk_level(20) == "重大"
    assert risk_level(16) == "较大"
    assert risk_level(12) == "一般"
    assert risk_level(6) == "低"
    assert risk_level(1) == "可接受"


def test_clamp_out_of_range():
    assert risk_score(9, -1) == 5  # 5 * 1
    assert risk_level(risk_score(0, 0)) == "可接受"


def test_max_level():
    assert max_level(["一般", "重大", "低"]) == "重大"
    assert max_level([]) == "可接受"


def test_matrix_shape():
    rows = matrix_table()
    assert len(rows) == 5 and len(rows[0]) == 6


def test_cause_classification():
    text = "作业人员未培训、违章操作，企业作业许可制度执行不到位，监护人擅自离岗"
    causes = classify_causes(text)
    assert "人的不安全行为" in causes
    assert "管理缺陷" in causes
    assert primary_cause(text) in {"人的不安全行为", "管理缺陷"}
    assert classify_causes("") == []
