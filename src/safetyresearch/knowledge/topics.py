"""Professional review tasks. Anchors select text; no section numbers or answers."""

import re
from dataclasses import dataclass

from . import intent
from .library import identifier_text

SPACE = "工贸企业有限空间作业安全规定"
DUST = "工贸企业粉尘防爆安全规定"


@dataclass(frozen=True)
class Topic:
    label: str
    pattern: str
    anchors: tuple[str, ...]
    check: str
    page_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class Scope:
    label: str
    document: str
    topics: tuple[Topic, ...]
    baseline: tuple[str, ...] = ()
    standard: str = ""
    cases: str = ""


WAREHOUSE = Scope(
    "危化品仓库",
    intent.CHEM,
    (
        Topic(
            "专用储存场所",
            "专用仓库|专用储存|(?:专门|单独)(?:的)?(?:存放|存储|储存)|(?:存放|储存)的(?:地方|位置)|(?:存放|储存)(?:地点|场所)(?!的?(?:标志|标识|牌子|标牌))|储存方式|储存条件|专库|(?:存放|放|存)(?:到|在)?哪(?:里|儿|种库)?|单独建库|专门的?(?:仓库|库房)",
            ("危险化学品应当储存", "专用仓库"),
            "核对场所用途、物品清单及管理责任记录",
            ("储存要求", "储存"),
        ),
        Topic(
            "出入库登记",
            "出入库|入库|出库|(?:收发货|收货|发货|进货|出货)(?:时|后|前)?(?:如何|怎么|要不要|是否|需要)?(?:核查|核对|查验|验收)(?:和|并|及|与)?登记|台账|台帐|(?:进出|出入|收发|收货|发货|进货|出货)(?:库房|仓库|货物|货|大门|库)?(?:怎么|要不要|有没有|是否|要不要求|需不需要|的)?(?:登记|记录|记账|记帐|对账|留痕)|进出库|进库|出入登记",
            ("出入库", "登记制度"),
            "抽查出入库记录与核查凭证能否对应",
            ("出入库", "出库", "入库"),
        ),
        Topic(
            "标志与场所管理",
            "标识|标志|标牌|警示牌|警告牌|挂.{0,3}牌|贴.{0,3}牌|立.{0,3}牌",
            ("专用储存场所应当", "明显的标志"),
            "比对场所标志、现场照片和巡查记录",
            ("标志", "标识"),
        ),
        Topic(
            "通信报警",
            "报警|通讯|通信|告警|报讯|联络设备",
            ("作业场所", "通信", "报警装置"),
            "核对通信报警设施清单及维护记录",
            ("报警",),
        ),
        Topic(
            "安全评价",
            "安全评价|安全评估|评价报告|安全性评价|(?:请|找|委托).{0,6}(?:机构|第三方).{0,5}评[价估]",
            ("储存危险化学品的企业", "资质条件", "安全评价"),
            "核实评价报告、委托机构及后续整改记录",
            ("安全评价",),
        ),
    ),
    ("专用储存场所", "出入库登记", "标志与场所管理"),
    "GB15603",
    "危化品仓库",
)

CONFINED = Scope(
    "工贸有限空间",
    SPACE,
    (
        Topic(
            "辨识与台账",
            "台账|台帐|辨识|识别|建档|(?:这些地方|这些场所|有限空间|受限空间|点位|场所)(?:的)?(?:名单|清单|名册|目录|登记|造册|摸排|底数)|(?:列|造|登记|梳理|建).{0,2}(?:个|份|张)?清单|摸底|登记造册|逐个登记",
            ("应当对有限空间进行辨识", "管理台账"),
            "抽查有限空间辨识记录和台账更新情况",
            ("辨识", "台账"),
        ),
        Topic(
            "作业审批",
            "审批|作业票|批准程序|谁(?:来|负责)?(?:签字|批|签批)|谁审|签批|报批|找谁.{0,2}签|办票",
            ("风险大小", "明确审批要求"),
            "核对审批记录、审批人和授权范围",
            ("审批", "作业票"),
        ),
        Topic(
            "全程监护",
            "监护|看护|看守|监看|旁站|(?:有人|派人|谁|专人|人要|要不要|全程|一直|得有|入口|外面|旁边|外头|洞口).{0,7}(?:守着|盯着|看着|盯住|值守|守在|盯人|在外面守)|盯岗",
            ("监护人员应当全程", "实时联络"),
            "比对监护分工、联络方式与在岗记录",
            ("监护人", "监护"),
        ),
        Topic(
            "应急与演练",
            "应急|处置方案|演练|救援|救人|演习|应对突发",
            ("现场处置方案", "演练效果评估"),
            "查阅现场处置方案、演练记录与评估记录",
            ("演练", "应急"),
        ),
        Topic(
            "发包管理",
            "外包|承包|发包|外协|外委|包给|委外|交给外",
            ("依法发包", "承包单位"),
            "对照合同与双方安全管理职责",
            ("承包", "发包"),
        ),
        Topic(
            "专题培训",
            "培训|教育|上课|讲课|授课|岗前学习|专门学习|办班|教哪些",
            ("专题安全培训", "审批人"),
            "核对培训对象、课程及考核记录",
            ("培训",),
        ),
        Topic(
            "警示标志",
            "标志|标识|标牌|警示|警告牌|提醒牌|挂牌|挂.{0,3}牌|立.{0,3}牌|入口.{0,4}提示",
            ("出入口", "安全警示标志"),
            "对照位置台账检查警示标志记录",
            ("警示标志", "警示"),
        ),
    ),
    ("辨识与台账", "作业审批", "全程监护", "应急与演练"),
    "GB46768",
    "工贸有限空间",
)

POWDER = Scope(
    "工贸粉尘防爆",
    DUST,
    (
        Topic(
            "专项培训",
            "培训|教育|上课|讲课|授课|安全课|岗前学习|专门学习",
            ("粉尘防爆专项安全生产教育和培训", "从业人员"),
            "核对涉粉岗位培训名单及记录",
            ("培训",),
        ),
        Topic(
            "隐患排查",
            "隐患|排查清单|排查制度|排查周期|查哪些问题|排查哪些问题|定期排查",
            ("建立事故隐患排查清单", "排查周期"),
            "检查排查清单、责任分工及整改记录",
            ("隐患", "检查"),
        ),
        Topic(
            "粉尘清理",
            "清理|清扫|扫灰|清灰|积尘|清洁|打扫|积灰|扫尘|清除粉尘|扫粉",
            ("粉尘清理制度", "清理范围"),
            "抽查清理制度与清扫记录的一致性",
            ("清扫", "清理"),
        ),
        Topic(
            "应急预案",
            "预案|应急|演练|演习",
            ("粉尘爆炸事故应急救援预案", "定期组织演练"),
            "核对预案和演练记录",
            ("应急", "演练"),
        ),
        Topic(
            "检修作业",
            "检修|维修|修理|维护作业|保养|修(?:除尘|机器|设备)|除尘.{0,5}停机修",
            ("检修维修作业", "除尘系统"),
            "核对检修作业审批与检修记录",
            ("检修", "维修"),
        ),
        Topic(
            "个体防护",
            "劳动防护|劳保|个体防护|个人防护|防护用品|防护用具|防护装备|PPE",
            ("粉尘作业岗位", "劳动防护用品"),
            "对照岗位核查防护用品配备和发放记录",
            ("个体防护", "防护用品"),
        ),
        Topic(
            "危险因素辨识",
            "危险因素|危险辨识|风险辨识|危险源辨识|危害辨识|辨识风险|危险源识别|风险识别|风险点|识别危险",
            ("定期辨识", "点燃源"),
            "核对危险因素辨识清单是否覆盖相关场所",
            ("辨识", "点燃源"),
        ),
    ),
    ("专项培训", "隐患排查", "粉尘清理", "应急预案"),
    "GB15577",
    "粉尘",
)

DRILLS = Scope(
    "企业应急预案",
    intent.DRILL,
    (
        Topic(
            "预案培训",
            "培训|教育|上课|讲课|授课|宣讲|教给|员工.{0,3}学习|组织.{0,4}学习|给.{0,4}讲|要学什么",
            ("生产经营单位应当组织开展", "应急预案", "培训"),
            "抽查预案培训记录和参加人员",
        ),
        Topic(
            "演练计划",
            "(?:演习|演练)(?:计划|频|周期|安排)|(?:演练|演习).{0,5}(?:多久|几次|多长时间|多频繁)|(?:多久|几次|多长时间|每年|一年).{0,7}(?:演练|演习|演一次)|(?:组织|安排).{0,3}(?:演练|演习)|培训和演练(?!后|评估|总结)",
            ("生产经营单位应当制定", "演练计划"),
            "比对演练计划和演练台账",
        ),
        Topic(
            "演练效果评估",
            "(?:演练|演习|演完|练完)(?:(?!定期|预案|周期).){0,9}(?:评估|评价|总结|复盘|打分|效果|写报告)|评估(?:演练|演习)|演练总结|演习总结|演练评估报告",
            ("演练结束后", "演练评估报告"),
            "核对演练评估报告和改进意见",
        ),
        Topic(
            "预案定期评估",
            "定期评估|预案评估|评估周期|定期评价|预案.{0,4}(?:审视|重评|定期复核)|(?:多长时间|多久|几年).{0,5}评估|评估.{0,4}(?:几年|多久)",
            ("预案编制单位", "定期评估制度"),
            "核对评估周期和最近一次评估记录",
        ),
        Topic(
            "预案修订",
            "修订|修编|更新条件|改版|修正预案|修改预案|改预案|重编|(?:什么时候|何时|哪些情况|什么情况).{0,7}(?:改|更新)|预案.{0,3}(?:修改|重写)",
            ("及时修订", "归档"),
            "核对触发修订的变化和归档记录",
        ),
    ),
    ("预案培训", "演练计划", "演练效果评估", "预案定期评估"),
)

GENERAL = Scope(
    "企业安全管理",
    intent.SAFETY,
    (
        Topic(
            "主要负责人职责",
            "主要负责人|一把手",
            ("主要负责人对本单位", "负有下列职责"),
            "核查主要负责人履职材料",
        ),
        Topic(
            "安全管理人员职责",
            "安全员|安全生产管理人员|安全管理人员|安全管理岗|安全管理员",
            ("安全生产管理人员履行下列职责",),
            "核对安全管理人员岗位职责与履职记录",
        ),
        Topic(
            "安全管理人员配备",
            "(?:安全员|安全生产管理人员|安全管理人员).{0,4}(?:配备|设置|人数|配几|几个|几名)|配备.{0,4}安全员|(?:配|设置|聘用|安排)专职(?:安全员|安全管理人员|安全生产管理人员)",
            ("配备专职", "安全生产管理人员"),
            "核实行业、规模及安全管理人员配备情况",
        ),
        Topic(
            "入职教育",
            "入职|新员工|新职工|新工人|新人|新入厂|新来的|刚入厂|刚进厂|岗前|上岗前",
            ("从业人员进行安全生产教育和培训", "上岗"),
            "抽查新员工培训和考核记录",
        ),
        Topic(
            "劳动防护用品",
            "防护用品|劳保|PPE|个人防护|防护装备|防护用具",
            ("必须为从业人员提供", "劳动防护用品"),
            "核查防护用品发放和使用培训记录",
        ),
        Topic(
            "重大危险源管理",
            "重大危险源",
            ("重大危险源应当登记建档", "监控"),
            "查看重大危险源登记和监控记录",
        ),
        Topic(
            "风险分级管控",
            "风险分级|隐患排查治理|双重预防|风险分等|风险.{0,4}分级|隐患排查制度|排查.{0,3}治理隐患",
            ("建立安全风险分级管控制度", "隐患排查治理"),
            "对照风险清单与隐患治理台账",
        ),
        Topic(
            "拒绝违章指挥",
            "违章指挥|强令冒险|强迫冒险|违规指挥|(?:瞎指挥|乱指挥|违章干|违规操作|冒险干|冒险作业|违规干|违反规程).{0,8}(?:拒绝|不干|不做|不听|拒不|不执行)|(?:拒绝|不干|不服从).{0,8}(?:瞎指挥|乱指挥|冒险|违章)",
            ("有权拒绝", "违章指挥"),
            "核对员工权利告知记录",
        ),
        Topic(
            "隐患报告",
            "报告.{0,3}隐患|隐患.{0,3}报告|上报隐患|隐患上报|隐患.{0,8}(?:找谁|给谁说|跟谁|告诉|报给|向谁|和谁说|通知谁|谁反映|谁汇报|怎么报)|(?:跟谁|向谁|找谁|谁来).{0,4}(?:报|说|讲|反映).{0,3}隐患",
            ("从业人员发现事故隐患", "立即向"),
            "抽查隐患报告及处理记录",
        ),
    ),
    ("主要负责人职责", "安全管理人员职责", "入职教育", "风险分级管控"),
)

SCOPES = (WAREHOUSE, CONFINED, POWDER, DRILLS, GENERAL)
INSPECTION = re.compile(
    "检查表|检查清单|核查清单|核对清单|专项(?:安全)?检查|排查表|综合研究|深度研究|专项排查|检查方案|检查要点"
)


def choices():
    """Public labels only. The browser composes text, never trusted retrieval instructions."""
    return [
        {
            "label": scope.label,
            "industry": "化工"
            if scope is WAREHOUSE
            else "工贸"
            if scope in (CONFINED, POWDER)
            else "通用",
            "topics": [t.label for t in scope.topics],
        }
        for scope in SCOPES
    ]


def select(state):
    q = identifier_text(state.question)
    # A contractor at an explicitly industrial site is not automatically a
    # construction-site query. Keep every other industry exclusion intact.
    restricted = q
    if (
        state.industry == "工贸"
        and re.search("有限空间|受限空间", q)
        and re.search("发包|承包|外包|委外", q)
        and not re.search("工地|建设工程|建筑|市政|项目部", q)
    ):
        restricted = q.replace("施工队", "作业队")
    if re.search(
        "处罚|追责|罚款|违法|事故调查|判定|放行|能否进|能不能进|能不能干|可以进|允许|合规|限值|运输|经营许可|复审|(?<!存放的)(?<!储存的)(?<!存放)(?<!储存)地方|地方(?:法|标准|规定|要求|政策|性)|许可|细则|办法|标准号|现行|有效性|废止|修订版|版本|条例|第.{0,10}条|应急管理部门|政府|监管|消防|矿山|煤矿|建筑|施工|烟花|民爆|炸药|危险废物|危废|放射性|气瓶|剧毒|泄漏|泄露|混存|混放|混储|存多少|间距|上限|温度|爆炸物|具体参数|[0-9]",
        restricted,
    ):
        return None
    if re.search(r"(?:能否|可否|可以|是否能)(?!拒绝)", q) and not INSPECTION.search(q):
        return None
    space = bool(re.search("有限空间|受限空间|清淤|清罐|污水池", q))
    dust = bool(re.search("粉尘涉爆|粉尘防爆|粉尘爆炸|可燃粉尘|涉爆粉尘", q))
    chem = bool(intent.HAZMAT.search(q) or "化工" in q or state.industry == "化工")
    if (
        sum([space, dust, chem]) > 1
        or ("工贸" in q and chem)
        or state.industry not in ("通用", "化工", "工贸", "机械")
    ):
        return None
    if chem:
        if not (intent.STOCK.search(q) and (intent.HAZMAT.search(q) or "危险品" in q)):
            return None
        scope = WAREHOUSE
    elif space or dust:
        if state.industry not in ("工贸", "通用") or not ("工贸" in q or state.industry == "工贸"):
            return None
        scope = CONFINED if space else POWDER
    elif "应急预案" in q:
        scope = DRILLS
    else:
        if re.search("职业病|职业健康|女职工|特种作业|动火|违章处罚|事故上报|事故报告", q):
            return None
        scope = GENERAL
    selected = [t for t in scope.topics if re.search(t.pattern, q)]
    if scope is GENERAL:
        if not re.search("培训|教育|上课|授课|安全课|岗前学习|先学|岗前考核", q):
            selected = [t for t in selected if t.label != "入职教育"]
        if not re.search(
            "岗位说明|职责|负责什么|负责哪些|负什么责|履职|责任分工|工作内容|做什么|做哪些|干什么|干哪些|管什么|管哪些|哪些事|哪些工作|有什么责任|分工|各自负责",
            q,
        ):
            selected = [t for t in selected if "职责" not in t.label]
        if any(t.label == "安全管理人员配备" for t in selected) and not re.search(
            r"(?:安全员|安全生产管理人员|安全管理人员)(?:[，,？?、。 ]*(?:这个|该|这一)岗位的?|(?:(?!负责人|企业|发包方|承包方).){0,8})(?:职责|岗位说明|工作内容|履职)"
            r"|(?:配备|配了|配齐).{0,9}(?:负责什么|负责哪些|做什么|做哪些|干什么|做啥|管什么)",
            q,
        ):
            selected = [t for t in selected if t.label != "安全管理人员职责"]
    checklist = bool(INSPECTION.search(q))
    if checklist and len(selected) < 2:
        if scope is GENERAL and not re.search("企业安全管理|安全生产管理|企业安全生产", q):
            return None
        selected.extend(t for t in scope.topics if t.label in scope.baseline and t not in selected)
    if len(selected) < 2:
        return None
    return scope, selected, checklist


def plan(state, scope, selected, checklist):
    from ..models import ResearchTeam, ReviewPoint, SubQuestion

    question = identifier_text(state.question)

    def triggered(t):
        hit = re.search(t.pattern, question)
        return hit.group(0) if hit else ""

    state.team = ResearchTeam(
        scope=scope.label,
        document=scope.document,
        checklist=checklist,
        standard=scope.standard,
        case_group=scope.cases,
        points=[
            ReviewPoint(
                label=t.label, check=t.check, trigger=triggered(t), page_terms=list(t.page_terms)
            )
            for t in selected
        ],
    )
    state.scope_note = "只核对下列已识别事项。核查问题为辅助建议，不能据此判断现场合规。"
    if checklist:
        state.scope_note += " 清单按本地专题模板组织，未覆盖全部检查项目。"
    return [
        SubQuestion(
            id=f"Q{i}",
            text=t.label,
            acceptance="主题精筛",
            focus_keywords=[scope.document, *t.anchors],
        )
        for i, t in enumerate(selected, 1)
    ]
