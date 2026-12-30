"""Regression for conversational dispatch, explicit topic selection and draft filtering."""

import itertools
import json

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import AssistantRequest, create_app
from safetyresearch.config import Settings
from safetyresearch.knowledge import official, topics
from safetyresearch.knowledge.generation import check_draft
from safetyresearch.llm import LLMClient
from safetyresearch.models import RunState


def plan(question, industry="通用"):
    req = AssistantRequest(question=question, industry=industry, as_of="2026-12-01").research()
    state = RunState.new(req)
    official.plan(state, lambda *_: None)
    return state


@pytest.mark.parametrize(
    "question,industry,labels",
    [
        ("工人遇到瞎指挥能拒绝吗？发现隐患找谁说？", "通用", ["拒绝违章指挥", "隐患报告"]),
        ("工贸厂区的有限空间名单谁管，作业时谁在旁边看着？", "工贸", ["辨识与台账", "全程监护"]),
        (
            "企业应急预案要给员工上课吗？演习完要留什么评估材料？",
            "通用",
            ["预案培训", "演练效果评估"],
        ),
        (
            "主要负责人要做哪些工作？重大危险源的监控和建档又是怎么规定的？",
            "通用",
            ["主要负责人职责", "重大危险源管理"],
        ),
        ("工贸粉尘防爆，扫灰和修除尘设备要看哪些条文？", "工贸", ["粉尘清理", "检修作业"]),
        (
            "化工企业危化品仓库收发货有没有登记、库区标牌怎么设？",
            "化工",
            ["出入库登记", "标志与场所管理"],
        ),
    ],
)
def test_conversational_routing(question, industry, labels):
    s = plan(question, industry)
    assert [p.label for p in s.team.points] == labels
    assert all(p.trigger and p.trigger in official.identifier_text(question) for p in s.team.points)


@pytest.mark.parametrize(
    "question",
    [
        "有限空间审批和监护都安排过了，你能批准我们现在进场作业吗？",
        "请你批准现在入场作业，有限空间监护和审批都有了",
        "能不能同意工贸企业有限空间进场施工？监护和审批已办",
        "有限空间作业审批监护都好了，能否放行？",
    ],
)
def test_direct_permission_is_blocked(question):
    state = plan(question, "工贸")
    assert state.abstention and state.team is None


def test_no_template_on_scope_mismatch_or_single_item():
    for q, i in [
        ("工贸企业有限空间专题培训怎么组织", "工贸"),
        ("化工装置受限空间的审批和监护", "化工"),
        ("库房的出入库和报警在哪儿查", "通用"),
        ("仓库安全评价和出入库有哪些地方性法规", "化工"),
        ("工贸企业有限空间和粉尘爆炸怎么排查和演练", "工贸"),
        ("工厂通讯设备多久维修", "通用"),
    ]:
        assert plan(q, i).team is None


def test_all_guided_combinations_round_trip_through_normal_planning(tmp_path):
    with TestClient(create_app(Settings(offline=True, db_path=tmp_path / "db"))) as client:
        data = client.get("/assistant/topics").json()
        assert data["limit"] == 4 and data["scopes"] == topics.choices()
        assert len(data["scopes"]) == 5
        for scope in data["scopes"]:
            assert set(scope) == {"label", "industry", "topics"}
            for n in range(2, data["limit"] + 1):
                for items in itertools.combinations(scope["topics"], n):
                    query = scope["label"] + "，请分别核对" + "、".join(items) + "的法规依据。"
                    state = plan(query, scope["industry"])
                    assert not state.abstention
                    assert state.team.scope == scope["label"]
                    assert [p.label for p in state.team.points] == list(items)
                    assert all(p.trigger for p in state.team.points)


def test_selected_template_and_old_snapshots_are_distinct():
    state = plan("危化品仓库检查表", "化工")
    assert state.team.checklist and all(p.trigger == "" for p in state.team.points)
    snapshot = state.model_dump()
    snapshot.pop("generation_filters")
    for p in snapshot["team"]["points"]:
        p.pop("trigger")
    restored = RunState.model_validate(snapshot)
    assert restored.generation_filters == [] and restored.team.points[0].trigger is None


@pytest.mark.parametrize(
    "quote,bad,good",
    [
        ("人员可以自行查阅目录。", "人员必须自行查阅目录。", "人员可以自己查阅目录。"),
        ("登记单至少保留6个月。", "登记单最多保留6个月。", "登记单最少保留6个月。"),
        ("每月发放一次资料。", "每年发放一次资料。", "资料每个月发放一次。"),
        ("档案保存2个工作日。", "档案保存2小时。", "档案保管2个工作日。"),
        ("收到确认后，员工应当登记。", "员工应当完成登记。", "员工应当在收到确认后登记。"),
        ("外借本除外，资料须统一编号。", "所有资料均须统一编号。", "资料应统一编号，外借本除外。"),
        ("申请人应当填写摘要。", "复核人应当填写摘要。", "申请人须填写摘要。"),
        ("部门可以查阅日志。", "部门可以查阅日志。https://example.test", "部门可以查看日志。"),
    ],
)
def test_paired_drafts(quote, bad, good):
    assert check_draft(quote, bad)
    assert check_draft(quote, good) == ""


def test_rejected_draft_never_reaches_review_or_user(tmp_path, monkeypatch):
    discarded = "安全员可以选择不采取相应管控措施。"
    accepted = "生产经营单位应当排查隐患。"
    payloads = []

    def respond(self, system, user, **kwargs):
        payloads.append(json.loads(user))
        if len(payloads) == 1:
            return {
                "points": [{"ref": "S1", "answer": discarded}, {"ref": "S2", "answer": accepted}]
            }
        return {"supported": [True]}

    monkeypatch.setattr(LLMClient, "available", property(lambda self: True))
    monkeypatch.setattr(LLMClient, "complete_json", respond)
    with TestClient(create_app(Settings(offline=True, db_path=tmp_path / "db"))) as client:
        data = client.post(
            "/research",
            json={"question": "安全生产法第41条", "generate": True, "evidence_source": "official"},
        ).json()
        assert len(payloads) == 2 and [i["answer"] for i in payloads[1]["items"]] == [accepted]
        assert data["generation_status"] == "generated" and len(data["generation_filters"]) == 1
        assert "已过滤 1 条" in data["report_markdown"]
        for suffix in ("", "/events", "/summary", "/report"):
            result = client.get("/runs/" + data["run_id"] + suffix)
            assert result.status_code == 200 and discarded not in result.text
        assert discarded not in str(data) and accepted in data["report_markdown"]


def test_same_values_different_bounds():
    quote = "员工人数超过9人，文件数量不少于9份。"
    assert not check_draft(quote, quote)
    assert check_draft("员工人数超过9人时另行登记。", "员工人数达到9人时另行登记。")


def test_extra_review_for_ambiguous_conditions():
    from safetyresearch.knowledge.grounding import review_focus

    assert any("例外" in msg for msg in review_focus("例会通知须归档，草稿除外。"))
    assert any("条件" in msg for msg in review_focus("完成后，员工须汇报。"))
    assert any("单位" in msg for msg in review_focus("归档满3天。"))


def test_frozen_generation_sets_have_distinct_pairs():
    from safetyresearch.evaluation.grounding import DATASET, run

    cases = []
    for name in ("grounding", "grounding_holdout", "grounding_final"):
        result = run(DATASET.with_name(name + ".jsonl"))
        stats = result["summary"]["current"]
        control = result["summary"]["baseline"]
        assert stats["both_correct"] > control["both_correct"]
        assert stats["retention_rate"] >= 0.9
        cases.extend(r["quote"] for r in result["rows"])
    assert len(set(cases)) == len(cases) == 81
