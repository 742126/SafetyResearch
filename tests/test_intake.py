from datetime import date, timedelta
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from safetyresearch import intake
from safetyresearch.api import create_app
from safetyresearch.config import Settings


def check(question, **kwargs):
    return intake.resolve(intake.Intake(question=question, **kwargs), Settings(offline=True))


@pytest.mark.parametrize(
    "question,industry",
    [
        ("化工企业危险品存储的要求", "化工"),
        ("工贸企业污水池清淤有哪些风险和监护要求？", "工贸"),
        ("食品厂淀粉粉尘爆炸有哪些风险和防范要求？", "工贸"),
        ("安全生产法第41条", "通用"),
        ("企业应急预案的培训与演练要求", "通用"),
        ("GB 30871-2022 对动火作业有何要求？", "通用"),
        ("《工贸企业有限空间作业安全规定》第四条", "通用"),
        ("危险化学品仓库出入库登记要求", "通用"),
        ("煤矿粉尘防爆有哪些要求", "矿山"),
        ("建筑工地动火作业要求", "建筑"),
        ("有限空间现在能否放行？", "通用"),
    ],
)
def test_auto(question, industry):
    r = check(question)
    assert (r["field"], r["industry"], r["as_of"]) == ("ready", industry, date.today())


@pytest.mark.parametrize(
    "question,field",
    [
        ("污水池清淤注意事项", "industry"),
        ("有限空间作业前怎么检测", "industry"),
        ("粉尘涉爆车间怎么检查", "industry"),
        ("仓库储存有什么要求？", "topic"),
        ("有哪些安全规定？", "topic"),
        ("第41条说了什么", "document"),
        ("2022年事故发生时有哪些要求", "date"),
        ("2024年2月30日的要求", "date"),
        ("2021-03-20与2023-03-20分别怎么处理", "date"),
        ("工贸企业和化工企业如何清罐", "conflict"),
    ],
)
def test_missing(question, field):
    assert check(question)["field"] == field


def test_context():
    assert check("昨天的动火作业", industry="化工")["as_of"] == date.today() - timedelta(days=1)
    assert check("2023年4月7日工贸企业有限空间监护")["as_of"] == date(2023, 4, 7)
    assert check("2023年4月工贸企业有限空间监护", as_of="2023-04-20")["field"] == "ready"
    assert check("工贸企业有限空间作业", industry="化工")["field"] == "conflict"
    assert check("有限空间作业", industry="工贸")["field"] == "ready"
    assert check("职业健康检查", as_of=date.today() + timedelta(days=1))["field"] == "date"


def test_intake_does_not_submit_or_pay_for_clear_queries(tmp_path, monkeypatch):
    classify = Mock(side_effect=TimeoutError())
    submit = Mock(side_effect=AssertionError("premature retrieval"))
    monkeypatch.setattr(intake, "classify", classify)
    monkeypatch.setattr("safetyresearch.jobs.Jobs.submit", submit)
    cfg = Settings(llm_api_key="test-only", db_path=tmp_path / "r.db", api_key="test")
    with TestClient(create_app(cfg)) as c:
        url = "/assistant/clarify"
        body = {"question": "污水池清淤有哪些风险", "use_model": True}
        assert c.post(url, json=body).status_code == 401
        c.headers["X-API-Key"] = "test"
        assert c.post(url, json=body).status_code == 403
        c.headers["X-SR-Clarify"] = "1"
        assert (
            c.post(url, json={**body, "question": "食品厂污水池清淤"}).json()["industry"] == "工贸"
        )
        assert c.post(url, json={**body, "use_model": False}).json()["field"] == "industry"
        assert c.post(url, json={**body, "question": "应急预案演练要求"}).json()["field"] == "ready"
        classify.assert_not_called()
        r = c.post(url, json=body).json()
        assert r["field"] == "industry" and r["method"] == "fallback"
        assert (
            c.post(url, json={**body, "industry": "化工", "clarified": True}).json()["field"]
            == "ready"
        )
        classify.assert_called_once()
        submit.assert_not_called()


def test_model_hint_cannot_invent_scope(monkeypatch):
    cfg = Settings(llm_api_key="test-only")
    hint = intake.Hint(field="ready", sector="工贸", quote="不存在的企业")
    monkeypatch.setattr(intake, "classify", lambda *_: hint)
    result = intake.resolve(intake.Intake(question="有限空间作业", use_model=True), cfg)
    assert result["field"] == "industry" and result["industry"] == "通用"


def test_model_recognizes_grounded_industry(monkeypatch):
    cfg = Settings(llm_api_key="test-only")
    hint = intake.Hint(field="ready", sector="工贸", quote="啤酒厂")
    spy = Mock(return_value=hint)
    monkeypatch.setattr(intake, "classify", spy)
    result = intake.resolve(
        intake.Intake(question="我们啤酒厂污水池清淤要注意什么", use_model=True), cfg
    )
    assert (result["field"], result["industry"]) == ("ready", "工贸")
    spy.assert_called_once()


def test_industry_alone_is_not_material_or_topic():
    assert check("化工企业的仓库储存有什么要求")["field"] == "topic"
    assert check("工贸企业有哪些要求")["field"] == "topic"
    assert check("工贸企业机械制造车间粉尘防爆")["industry"] == "工贸"
    assert check("不是化工企业，有限空间适用什么要求")["field"] == "conflict"
