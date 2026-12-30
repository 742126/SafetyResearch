from datetime import date, timedelta

import pytest

from safetyresearch.api import AssistantRequest
from safetyresearch.config import Settings
from safetyresearch.knowledge import discovery, official
from safetyresearch.knowledge.library import Lookup, library
from safetyresearch.models import RunState
from safetyresearch.orchestrator import Orchestrator

DAY = "2026-06-01"


def query(question, day=DAY, industry="通用"):
    request = AssistantRequest(question=question, industry=industry, as_of=day).research()
    state = RunState.new(request)
    state.retrieval_mode = "bm25"

    def ignore(*_):
        pass

    state.sub_questions = official.plan(state, ignore)
    state.evidence = official.retrieve(state, state.sub_questions, 4, ignore)
    for i, e in enumerate(state.evidence):
        e.id = f"E{i}"
    state.claims = official.claims(state)
    state.verifications = official.verify(state, ignore)
    return state


@pytest.mark.parametrize(
    "q",
    [
        "化工企业危险品存储的要求",
        "危化品储存",
        "危险化学品仓库有哪些要求",
        "化工厂危险品怎么存放",
        "危化品贮存标准是什么",
        "实验室危化品储存要求",
    ],
)
def test_chemical(q):
    s = query(q)
    assert not s.abstention and len(s.supported_claims) == len(s.evidence) > 0
    assert s.evidence[0].section == "第四十一条"
    assert {"第四十二条", "第四十三条"} <= {e.section for e in s.evidence}
    assert all(not e.demo and e.title.endswith(discovery.CHEM) for e in s.evidence)
    assert any(r.title.startswith("GB 15603-2022") for r in s.references)


def test_storage_specificity():
    assert query("危化品出入库登记").evidence[0].section == "第四十二条"
    assert query("危险品储存要求", industry="化工").evidence[0].title.endswith(discovery.CHEM)
    assert all(e.title.endswith("安全生产法") for e in query("危险品储存要求").evidence)
    assert query("危险化学品安全法第41条").evidence[0].section == "第四十一条"
    assert query("民用爆炸物品安全管理条例第二条").evidence[0].section == "第二条"
    assert not query("危化品储存", "2026-04-30").evidence
    assert not query("危化品储存", date.today() + timedelta(days=1)).evidence


@pytest.mark.parametrize(
    "q", ["TNT", "tnt存储的要求", "梯恩梯的储存要求", "2,4,6-三硝基甲苯存放", "ＴＮＴ储存要求"]
)
def test_scope(q):
    s = query(q)
    assert not s.evidence and s.abstention and "梯恩梯" in s.scope_note
    assert len(s.references) == 3 and "2022" in s.references[0].description
    assert "运输" in s.references[0].description
    listing = library().search(Lookup(query=q))
    assert listing["total"] == 1 and listing["items"][0]["id"] == discovery.NOTICE


def test_rule_scope_and_no_generation(tmp_path):
    cfg = Settings(offline=True, db_path=tmp_path / "tmp.db")
    s = Orchestrator(cfg).run(AssistantRequest(question="TNT", generate=True, as_of=DAY).research())
    assert s.generation_status == "abstained" and "第三项" in s.report.markdown
    assert not s.report.citations and s.usage["calls"] == 0
    assert not any("2022" in r.description for r in query("TNT", "2021-01-01").references)


@pytest.mark.parametrize(
    "q",
    [
        "动火作业要求",
        "吊装作业",
        "临时用电作业",
        "劳动防护用品",
        "化学品安全技术说明书",
        "消防通道堵塞",
    ],
)
def test_beyond_old_topic_list(q):
    s = query(q)
    assert s.supported_claims and not s.abstention
    if q in {"动火作业要求", "吊装作业", "临时用电作业"}:
        assert any(e.section == "第四十三条" and e.title.endswith("安全生产法") for e in s.evidence)


@pytest.mark.parametrize(
    "q",
    [
        "量子纠缠的安全要求",
        "不知道什么名称",
        "火星飞船安全检查",
        "明天吃什么",
        "《不存在的法律》储存要求",
        "GB 15603-2019 仓库储存",
        "危化品储存是否合规",
    ],
)
def test_keep_refusal(q):
    assert query(q).abstention and not query(q).evidence


def test_catalog():
    assert query("高处作业有哪些注意事项").references
    assert query("气瓶存放要求").references
    data = library().search(Lookup(query="化工企业危险品存储的要求"))
    assert data["items"][0]["passage"]["n"] == 41
    for q in ["危化品储存", "气瓶存放要求", "危险化学品运输需要什么资质"]:
        assert library().search(Lookup(query=q))["total"]


@pytest.mark.parametrize(
    "question,title,number",
    [
        ("应急演练多久一次", "生产安全事故应急预案管理办法", 33),
        ("消防通道能不能堆东西", "消防法", 28),
        ("请帮我查一下《中华人民共和国安全生产法》第四十一条", "安全生产法", 41),
        ("安全生产法41条的内容", "安全生产法", 41),
        ("危化品怎么保管", "危险化学品安全法", 41),
        ("新职工入职安全教育", "安全生产法", 28),
        ("电工证到期怎么办", "特种作业人员安全技术培训考核管理规定", 27),
        ("焊工证过期了怎么办", "特种作业人员安全技术培训考核管理规定", 29),
        ("特种作业证有效期多久", "特种作业人员安全技术培训考核管理规定", 23),
        ("煤矿应急预案", "煤矿安全生产条例", 29),
        ("粉尘涉爆企业的清扫制度", "工贸企业粉尘防爆安全规定", 18),
        ("女职工职业病防护", "职业病防治法", 38),
        ("职业病体检", "职业病防治法", 35),
        ("PPE的要求", "安全生产法", 45),
        ("安全管理人员配备要求", "安全生产法", 24),
        ("SDS应该由谁提供", "危险化学品安全法", 31),
        ("安全员的职责", "安全生产法", 25),
        ("员工有权拒绝违章指挥吗", "安全生产法", 54),
    ],
)
def test_both_searches_match_intent(question, title, number):
    result = library().search(Lookup(query=question))["items"][0]
    assert result["title"].endswith(title) and result["passage"]["n"] == number
    state = query(question)
    assert state.evidence and len(state.supported_claims) == len(state.evidence)
    assert state.evidence[0].section == result["passage"]["label"]
    assert state.evidence[0].doc_id == result["id"]


@pytest.mark.parametrize(
    "q,code",
    [
        ("安全帽的国家标准是什么", "GB 2811"),
        ("脚手架搭设规范", "GB 55023"),
        ("危废暂存间", "GB 18597"),
        ("汽油的储存要求", "GB 17914"),
        ("gb15603 2022", "GB 15603-2022"),
        ("GB/T 13861-2022 是什么标准", "GB/T 13861-2022"),
        ("化工企业受限空间作业要求", "GB 30871"),
        ("化工企业动火作业要求", "GB 30871"),
    ],
)
def test_pointers_not_evidence(q, code):
    state = query(q)
    assert state.abstention and not state.evidence
    assert any(ref.title.startswith(code) for ref in state.references)
    assert any(
        row["title"].startswith(code)
        for row in library().search(Lookup(query=q, scope="standards"))["items"]
    )


@pytest.mark.parametrize(
    "q",
    [
        "安全生产法41条到42条",
        "安全生产法41条第1款",
        "消防法第28条和第60条",
        "危化品储存和运输",
        "化工企业粉尘防爆要求",
        "工伤事故多久上报",
        "受限空间作业要求",
        "动火安全作业票",
        "GB 15603（2014版）",
        "GB 15603-20221",
        "GB 15603-2022 和 GB 30871-2022",
    ],
)
def test_ambiguous_or_wrong_version(q):
    state = query(q)
    assert state.abstention and not state.evidence and not state.references
    listing = library().search(Lookup(query=q))
    assert not listing["total"] and listing["hint"]


def test_routing_bypasses_neither_date_nor_industry():
    assert not query("特种作业证复审", "2026-05-31").evidence
    assert not query("煤矿应急预案", industry="化工").evidence
    assert not query("危化品泄漏应急报告", industry="工贸").evidence
    assert not query("危化品仓库现在能否进入").evidence
    assert "未实施" in query("GB/T 13869-2026").abstention
    assert not library().search(Lookup(query="危废暂存间", scope="research"))["items"]


def test_penalty_and_duties_remain_separate():
    for q in ("危化品存储违规怎么处罚", "危险化学品安全法储存处罚"):
        s = query(q)
        assert s.supported_claims
        assert all("法律责任" in e.metadata["heading"] and "罚款" in e.text for e in s.evidence)
        assert all(
            "法律责任" in d["passage"]["heading"]
            for d in library().search(Lookup(query=q))["items"]
        )
    duty = query("危化品存储要求")
    assert all("法律责任" not in e.metadata["heading"] for e in duty.evidence)


def test_catalogue_identifiers_and_law_boundaries():
    from safetyresearch.knowledge.library import CODE

    lib = library()
    for key, doc in lib.docs.items():
        if doc["archive"]:
            continue
        if doc["researchable"]:
            last = max(row["n"] for row in lib.rows if row["id"] == key)
            for q, n in [
                (f"请帮我查一下《{official.short(doc)}》第1条", 1),
                (f"{official.short(doc)}{last}条的内容", last),
            ]:
                item = lib.search(Lookup(query=q))["items"][0]
                assert item["id"] == key and item["passage"]["n"] == n
                ev = query(q, date.today()).evidence
                assert (
                    len(ev) == 1
                    and ev[0].doc_id == key
                    and ev[0].section == item["passage"]["label"]
                )
        elif "标准" in doc["kind"] and (m := CODE.match(lib.names[key])):
            q = f"请查 {m[0]} 是什么标准"
            assert lib.search(Lookup(query=q))["items"][0]["id"] == key
            state = query(q, date.today())
            assert not state.evidence
            found = any(r.title == doc["title"] for r in state.references)
            assert found == (doc["effective"] <= date.today().isoformat()), q


def test_no_match_via_clipped_generic_word():
    assert not library().search(Lookup(query="外星人就业安全管理"))["items"]
