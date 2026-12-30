from safetyresearch.domain.citation import (
    build_citation,
    is_valid_citation,
    normalize_citation,
    parse_citation,
)


def test_parse_law_citation():
    parsed = parse_citation("LAW:演示安全生产法:2021:第36条")
    assert parsed is not None
    assert parsed.kind == "LAW"
    assert parsed.parts == ("演示安全生产法", "2021", "第36条")


def test_parse_short_kinds():
    assert parse_citation("STD:DEMO-GB-30871:6.2").parts == ("DEMO-GB-30871", "6.2")
    assert parse_citation("ACC:DEMO-ACC-2023-017:原因分析").kind == "ACC"
    assert parse_citation("DOC:DEMO-CHECKLIST:闭环管理").kind == "DOC"


def test_invalid_citations():
    assert parse_citation("") is None
    assert parse_citation("LAW:只有两段:2021") is None
    assert parse_citation("UNKNOWN:a:b:c") is None
    assert parse_citation("STD:标准号:") is None
    assert is_valid_citation("随便写的引用") is False


def test_build_and_roundtrip():
    raw = build_citation("LAW", "演示安全生产法", "2021", "第28条")
    assert raw == "LAW:演示安全生产法:2021:第28条"
    assert normalize_citation(raw) == raw


def test_build_wrong_arity():
    import pytest

    with pytest.raises(ValueError):
        build_citation("STD", "只有一段")
