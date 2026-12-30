"""Find clauses beyond hand-written topics without turning fuzzy matches into evidence."""

from __future__ import annotations

import re
from functools import lru_cache

from ..models import Reference, SubQuestion

CHEM = "危险化学品安全法"
CIVIL = "民用爆炸物品安全管理条例"
NOTICE = "CN-33abb785afdc"
TNT = re.compile(r"(?<![A-Z])TNT(?![A-Z])|梯恩梯|三硝基甲苯")
CARGO = re.compile("危险品|危险物品|危化品|危险化学品|危险货物")
STORAGE = re.compile("存储|储存|贮存|储藏|仓储|库房|仓库|存放|入库|出库|库存|储放|保管")
STOPWORDS = re.compile(
    "请问|麻烦|帮我|查一下|搜索|查询|我想知道|给我|请查|需要|应该|应当|按照|怎么|如何|是否|可以|哪些|什么|相关|方面|"
    "法律法规|法规|标准|规定|要求|注意事项|注意|具体|有关|有何|有哪些|如何做|怎么办|怎样|关于|一般|管理要求|"
    "化工企业|工贸企业|生产经营单位|化工厂|企业|公司|单位|工厂|进行|的|和|与|及|了|呢|吗|该|要|有|[，,？。！：、;；]"
)
ALIASES = {
    "安全帽": "劳动防护用品",
    "劳保用品": "劳动防护用品",
    "个人防护用品": "劳动防护用品",
    "个体防护装备": "劳动防护用品",
    "PPE": "劳动防护用品",
    "安全通道": "疏散通道",
    "消防通道": "消防车通道",
    "灭火器": "消防器材",
    "吊车作业": "吊装",
    "吊装作业": "吊装",
    "动火作业": "动火",
    "临时用电作业": "临时用电",
    "外包作业": "发包",
    "职业健康体检": "职业健康检查",
    "特种作业证": "特种作业操作证",
    "应急演练": "应急预案演练",
    "MSDS": "安全技术说明书",
    "SDS": "安全技术说明书",
    "危化品": "危险化学品",
    "危化企业": "危险化学品企业",
    "民爆物品": "民用爆炸物品",
    "民爆品": "民用爆炸物品",
    "存储": "储存",
    "存放": "储存",
    "高空作业": "高处作业",
    "贮存": "储存",
}
FOCI = (
    "出入库",
    "安全技术说明书",
    "安全标签",
    "经营许可",
    "使用许可",
    "道路运输",
    "水路运输",
    "安全评价",
    "安全警示标志",
    "应急预案",
    "安全教育",
    "培训",
    "泄漏",
    "包装",
    "运输",
    "经营",
    "登记",
    "储存",
)
GENERIC = {
    "安全",
    "风险",
    "检查",
    "作业",
    "责任",
    "人员",
    "管理",
    "培训",
    "事故",
    "设备",
    "措施",
    "生产",
    "制度",
    "危险",
    "工业",
    "场所",
    "处罚",
    "防护",
    "化工",
    "监督",
    "现场",
    "处理",
    "建设",
    "行业",
    "操作",
    "防范",
    "条件",
    "防火",
    "隐患",
    "监护",
    "防爆",
    "时间",
    "消防",
    "仓库",
    "储存",
    "材料",
    "技术",
    "工作",
    "问题",
    "部门",
    "知识",
    "规程",
    "过程",
    "危险性",
    "法律",
    "违规",
    "劳动",
    "执行",
    "安全检查",
    "操作规程",
    "安全作业",
    "安全操作",
    "安全问题",
    "安全管理",
    "管理制度",
    "安全技术",
    "风险评估",
    "使用要求",
    "防护措施",
    "有关规定",
    "名称",
    "注意",
    "有关",
    "情况",
    "负责人",
    "一些",
    "上班",
    "相关",
    "了解",
    "标准",
    "单位",
    "企业",
    "办法",
    "条例",
    "主要",
    "个人",
    "产品",
    "方法",
    "场地",
    "危险品",
    "危险化学品",
    "物品",
    "人员的",
    "物质",
    "危险物品",
}


def normalize(q):
    for word, replacement in ALIASES.items():
        q = q.replace(word, replacement)
    return q


def storage_kind(q):
    if not STORAGE.search(q):
        return ""
    if re.search("民用爆炸物品|民爆物品|民爆品", q):
        return CIVIL
    if "危险化学品" in q or "危化" in q or ("化工" in q and CARGO.search(q)):
        return CHEM
    if re.search("危险品|危险物品", q):
        return "安全生产法"
    return ""


def special(state, q, lib):
    """A trade name alone cannot establish the governing storage regime."""
    day = state.as_of.isoformat()
    if not TNT.search(q):
        return False
    if day >= "2022-05-24":
        notice = lib.docs[NOTICE]
        state.references.append(
            Reference(
                kind="专业资料",
                title=notice["title"],
                url=notice["url"],
                description=notice["note"],
                date="2022-05-24",
            )
        )
    for name, article, why in [
        (CIVIL, "第二条", "核对非军事用途与品名表范围，不能仅凭名称推定适用环节。"),
        (CHEM, "第一百二十一条", "核对排除条款，不能把普通危化品仓库的规则直接用于民用爆炸物品。"),
    ]:
        doc = next(
            d for d in lib.docs.values() if d["title"].removeprefix("中华人民共和国") == name
        )
        if doc["effective"] <= day:
            state.references.append(
                Reference(
                    kind="专业资料",
                    title=name + " · " + article,
                    url=doc["url"],
                    description=why,
                    date=doc["effective"],
                )
            )
    state.scope_note = "已识别为梯恩梯（TNT、2,4,6-三硝基甲苯）。请先确认用途、产品类别及许可范围。"
    state.abstention = (
        "仅凭物质名称无法确定适用的储存规则。请由单位安全管理人员向主管部门核对适用依据。"
        if STORAGE.search(q)
        else "请区分具体管理环节，再核对下列文件的适用范围。"
    )
    return True


@lru_cache(maxsize=1)
def searchable():
    from .library import clean, library

    lib = library()
    return [
        (r["id"], r["n"], clean(r["text"]))
        for r in lib.rows
        if "text" in r and lib.docs[r["id"]]["researchable"]
    ]


@lru_cache(maxsize=1)
def phrases():
    # Fixed vocabulary from approved articles, no user text retained.
    return {
        t[i : i + n] for _, _, t in searchable() for n in (3, 4, 5) for i in range(len(t) - n + 1)
    }


GENERIC_SUFFIXES = sorted((s for s in GENERIC if len(s) >= 4), key=len, reverse=True)


def subject_text(text):
    for suffix in GENERIC_SUFFIXES:
        if text.endswith(suffix) and len(text) - len(suffix) >= 2:
            return text[: -len(suffix)]
    return text


def anchors(q):
    """Keep literal phrases and recognized paraphrases, discard generic safety vocabulary."""
    q = normalize(q)
    parts = [p for p in STOPWORDS.split(q) if len(p) >= 2 and p not in GENERIC]
    preferred = [
        v
        for v in dict.fromkeys(ALIASES.values())
        if v in q and v not in {"储存", "危险化学品", "危险化学品企业"}
    ]
    terms = []
    for part in parts[:12]:
        if len(part) > 64:
            continue
        if len(part) <= 18 and any(part in t for _, _, t in searchable()):
            terms.append(part)
        elif len(part) >= 4:
            # Avoid sliding across the boundary into a generic suffix such as 安全管理.
            part = subject_text(part)
            for n in range(min(5, len(part)), 3, -1):
                found = next(
                    (
                        w
                        for i in range(len(part) - n + 1)
                        if (w := part[i : i + n]) not in GENERIC
                        and w[1:] not in GENERIC
                        and w[:-1] not in GENERIC
                        and w in phrases()
                    ),
                    None,
                )
                if found:
                    terms.append(found)
                    break
    return list(dict.fromkeys(preferred or terms))[:6]


def lookup_terms(q):
    kind = storage_kind(q)
    if kind:
        return [
            "储存",
            "危险化学品" if kind == CHEM else "民用爆炸物品" if kind == CIVIL else "危险物品",
        ]
    if "气瓶" in q:
        return ["气瓶"]
    if "高处作业" in normalize(q):
        return ["高处作业"]
    if "危险化学品" in normalize(q):
        keys = [w for w in FOCI if w in normalize(q)]
        return ["危险化学品", *keys[:1]]
    return anchors(q)


def plan(query, state, explicit, names, policy, emit):
    """Select documents only from eligible snapshots. Full-text fallback uses a bounded shortlist."""
    from .practice import reference_for_code

    q = normalize(query)
    kind = storage_kind(query)
    if not explicit and kind == "安全生产法" and state.industry == "化工":
        kind = CHEM
    if explicit in ([CHEM], [CIVIL]) and STORAGE.search(q):
        kind = explicit[0]
    if explicit and kind and explicit[0] != kind:
        kind = ""
    topic = ""
    if kind and not ("仓储经营" in q or "经营许可" in q):
        if kind == CHEM and re.search("TNT|民爆|炸药|民用爆炸|烟花爆竹|放射性", q):
            state.abstention = "特殊物品需要另核适用范围，不能直接按普通危险化学品处理。"
            return []
        if kind == CHEM:
            state.scope_note = "按危险化学品储存检索。先核实物品分类、企业业务和基准日，其他危险物品可能适用不同规则。"
            if not explicit:
                state.references.extend(reference_for_code("GB15603", state.as_of.isoformat()))
        elif kind == "安全生产法":
            state.scope_note = (
                "“危险品”范围较广，以下仅为危险物品通用要求。请补充化学品类别或具体行业。"
            )
        if reason := policy(names[kind], state):
            state.abstention = reason
            return []
        topic = "储存专题"
        term = "储存"
        if kind == CHEM and any(t in q for t in ("出入库", "入库", "出库", "台账")):
            term = "出入库"
        selected = [(kind, [term])]
    elif (
        any(x in q for x in ("危险化学品", "安全技术说明书", "安全标签")) or explicit == [CHEM]
    ) and (not explicit or explicit == [CHEM]):
        if reason := policy(names[CHEM], state):
            state.abstention = reason
            return []
        keywords = [k for k in FOCI if k in q]
        if not keywords:
            if q not in (
                "危险化学品",
                "危险化学品的要求",
                "危险化学品有哪些要求",
                "什么是危险化学品",
                "危险化学品是什么",
            ):
                return []
            keywords = ["本法所称危险化学品"]
            state.scope_note = "这里先列出法定定义。可以继续查储存、出入库、运输或安全标签。"
        if "运输" in q and not any(t in q for t in ("道路", "水路", "铁路", "航空")):
            state.scope_note = "不同运输方式的适用要求有差异，请补充运输方式和具体环节。"
        topic = "正文关键词"
        selected = [(CHEM, [keywords[0]])]
    else:
        keys = anchors(query)
        if not keys:
            return []
        eligible = {
            d["id"]: n
            for n, d in names.items()
            if (not explicit or n in explicit)
            and (explicit or n not in (CIVIL, CHEM))
            and not policy(d, state)
            and (
                state.industry != "通用"
                or d["title"].removeprefix("中华人民共和国")
                in ("安全生产法", "消防法", "职业病防治法")
                or explicit
            )
        }
        matches = {}
        for k, _, body in searchable():
            if k not in eligible:
                continue
            found = [w for w in keys if w in body]
            if found:
                values = matches.setdefault(eligible[k], set())
                values.update(found)
        if not matches:
            return []
        selected = [
            (name, [w for w in keys if w in matches[name]])
            for name in sorted(matches, key=lambda n: -sum(len(w) for w in matches[n]))[:3]
        ]
        topic = "正文关键词"
        state.scope_note = "按相关关键词查找，结果可能仅覆盖部分问题。请对照条文核实适用条件。"
    emit("plan.discovery", topic + " · " + "、".join(n for n, _ in selected))
    return [
        SubQuestion(id=f"Q{i}", text=q, focus_keywords=[name, *words], acceptance=topic)
        for i, (name, words) in enumerate(selected, 1)
    ]


def matches(name, words, row, route):
    text = row["text"]
    if route == "储存专题":
        if name == CHEM:
            return "生产和储存安全" in row["heading"] and words[0] in text and "危险化学品" in text
        if name == CIVIL:
            return row["heading"].endswith("章储存")
        return "危险物品" in text and "储存" in text and "法律责任" not in row["heading"]
    return any(word in text for word in words)


def priority(name, query, text):
    if name == CHEM:
        if "出入库" in text and re.search("出库|入库|台账|登记", query):
            return -1
        if "专用储存场所" in text and "应当储存" in text:
            return 0
        if "出入库" in text or "专用储存场所" in text:
            return 1
        if "安全设施" in text:
            return 2
    if name == "安全生产法" and ("仓库" in text or "专门的安全管理制度" in text):
        return 0
    if name == CIVIL and text.startswith(("储存民用爆炸物品", "民用爆炸物品应当储存")):
        return 0
    return 3


def related(state, query, lib):
    """Show official source pointers even where there is no verified clause."""
    from .library import clean
    from .practice import reference_for_code

    q = normalize(query)
    day = state.as_of.isoformat()
    links = []
    for pattern, code in [
        ("高处作业|高空作业", "GB3608"),
        ("安全帽", "GB2811"),
        ("气瓶", "GB/T34525"),
        ("劳动防护用品", "GB39800.1"),
        ("安全标签", "GB15258"),
        ("重大危险源", "GB18218"),
        ("静电", "GB12158"),
        ("动火|临时用电|吊装|盲板抽堵|断路作业|动土作业", "GB30871"),
    ]:
        if re.search(pattern, q) or re.search(pattern, query):
            if (
                code == "GB30871"
                and state.industry != "化工"
                and not re.search("化工|危险化学品", q)
            ):
                continue
            links.extend(reference_for_code(code, day))
    if not links:
        # Allow exact domain phrases in document titles without treating titles as law.
        words = [p for p in STOPWORDS.split(q) if len(p) >= 4 and p not in GENERIC]
        for d in lib.docs.values():
            if d["archive"] or d["researchable"] or d["effective"] > day:
                continue
            if not any(p in clean(d["title"]) for p in words):
                continue
            links.append(
                Reference(
                    kind="标准入口" if "标准" in d["kind"] else "专业资料",
                    title=d["title"],
                    date=d["effective"],
                    url=d["url"],
                    description="相关文件线索，未核对全文及适用范围，请查官方原文。",
                )
            )
    state.references.extend(links[:3])
