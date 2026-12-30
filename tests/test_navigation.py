from datetime import date, timedelta
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import Settings
from safetyresearch.knowledge.library import Lookup, library
from safetyresearch.navigation import destination


@pytest.mark.parametrize(
    "question,query",
    [
        ("查一下安全生产法第41条的原文", "安全生产法第41条"),
        ("安全生产法41条", "安全生产法第41条"),
        ("安全生产法在哪看", "安全生产法"),
        ("工贸企业有限空间作业安全规定", "工贸企业有限空间作业安全规定"),
        ("给我有限空间的官方来源", "有限空间"),
        ("我想查一下危险化学品储存的相关标准", "危险化学品储存"),
        ("查危化品存储的标准", "危险化学品存储"),
        ("查询 GB 30871-2022 原文", "GB30871-2022"),
        ("AQ/T 3034", "AQ/T3034"),
        ("有没有关于有限空间作业的法规和标准？", "有限空间作业"),
        ("工贸企业粉尘防爆有哪些标准", "粉尘防爆"),
        ("查看全部标准", ""),
    ],
)
def test_find_documents(question, query):
    lookup = destination(question)
    assert lookup and lookup["query"] == query
    assert library().search(Lookup(**lookup))["items"]


@pytest.mark.parametrize(
    "question",
    [
        "GB 30871-2022 对动火作业有何要求？",
        "化工企业危险品存储的要求",
        "有限空间作业有哪些要求，请附官方来源",
        "工贸企业有限空间监护人职责",
        "解释安全生产法第41条",
        "《安全生产法》第41条解读",
        "安全生产法第41条到第45条",
        "第41条",
        "安全生产法是否有效",
        "能否放行，请提供官方链接",
        "安全生产法第41条第二款",
        "《某省安全生产法》第41条",
    ],
)
def test_keep_research_or_clarification(question):
    assert destination(question) is None


def test_separate_browsing_from_advice(tmp_path, monkeypatch):
    spy = Mock(side_effect=AssertionError("not a model question"))
    monkeypatch.setattr("safetyresearch.intake.classify", spy)
    cfg = Settings(db_path=tmp_path / "r.db", llm_api_key="test-only")
    with TestClient(create_app(cfg)) as c:

        def request(q, **kw):
            r = c.post(
                "/assistant/clarify",
                json=dict(question=q, use_model=True, **kw),
                headers={"X-SR-Clarify": "1"},
            )
            assert r.status_code == 200
            return r.json()

        result = request("有限空间作业的官方来源")
        assert result["route"] == "documents" and result["related"]
        assert all(set(link) == {"title", "type", "url"} for link in result["related"])
        assert request("安全生产法第41条")["route"] == "documents"
        assert (
            request("安全生产法第41条", as_of=str(date.today() - timedelta(days=10)))["route"]
            == "research"
        )
        assert request("工贸企业污水池清淤的要求")["route"] == "research"
        assert request("第41条")["field"] == "document"
        assert request("仓库存储有什么要求")["field"] == "topic"
        spy.assert_not_called()


def test_group_before_paging_and_keep_document_browsing():
    lookup = library().search
    rows = lookup(Lookup(query="有限空间", group_by_file=True, limit=30))["items"]
    assert len(rows) == len({r["id"] for r in rows}) > 1
    assert (
        lookup(Lookup(query="有限空间", group_by_file=True, limit=1, offset=1))["items"][0]["id"]
        == rows[1]["id"]
    )
    law = lookup(Lookup(query="安全生产法"))["items"][0]
    assert len(lookup(Lookup(document=law["id"], group_by_file=True))["items"]) > 1
    assert not lookup(Lookup(**destination("GB 30871-2099")))["items"]
