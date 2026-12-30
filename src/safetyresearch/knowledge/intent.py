"""Shared intent filters for the public assistant and the document catalogue.

Select a source and literal anchors, never an answer or a preassigned article number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SAFETY = "安全生产法"
HEALTH = "职业病防治法"
CHEM = "危险化学品安全法"
CERT = "特种作业人员安全技术培训考核管理规定"
DRILL = "生产安全事故应急预案管理办法"
FIRE = "消防法"
HAZMAT = re.compile("危险化学品|危化品|危化企业|(?:化工厂|化工企业).*危险品")
STOCK = re.compile("保管|仓储|仓库|贮存|储存|存储|存放|库房|出入库|库存")


@dataclass(frozen=True)
class Intent:
    document: str = ""
    # The article, including its heading, must contain every expression.
    terms: tuple[str, ...] = ()
    links: tuple[str, ...] = ()
    note: str = ""
    clarification: str = ""


def resolve(q, industry="通用"):
    def search(pattern):
        return re.search(pattern, q)

    if search(r"第.{0,10}[条款项]|(?:19|20)\d{2}年?(?:版|修订|修正)|地方性法规"):
        return None
    if search("条例|实施细则|管理办法|地方标准|地方规定|管理规定"):
        return None
    if search("危废|危险废物") and search("危化|危险化学品"):
        return Intent(
            clarification="问题同时涉及危险废物和危险化学品，请说明物料状态及所处环节，分开核对。"
        )
    if search("工贸|有限空间|受限空间|清罐|污水池|污泥池|粉尘爆炸|粉尘涉爆|粉尘防爆"):
        if search("化工|危化|危险化学品") and search("粉尘|工贸"):
            return Intent(clarification="请区分化工和工贸场景，不能跨行业套用规定。")
        if search("受限空间|有限空间|清罐") and (
            industry == "化工" or search("化工|危化|危险化学品")
        ):
            return Intent(links=("GB30871",))
        if (
            search("粉尘涉爆|粉尘防爆|粉尘爆炸")
            and search("清扫|清理|积尘")
            and industry in ("通用", "工贸")
            and not search("化工|危化")
        ):
            return Intent("工贸企业粉尘防爆安全规定", ("粉尘清理制度", "清理范围"))
        if search("受限空间|清罐") and industry == "通用" and not search("工贸|有限空间"):
            return Intent(
                clarification="请说明企业类型，例如工贸或化工，再查询适用的空间作业要求。"
            )
        if (
            search("粉尘爆炸")
            and search("预防|防范")
            and industry in ("通用", "工贸")
            and not search("矿山|煤矿|化工|危化|建筑")
        ):
            return Intent(
                "工贸企业粉尘防爆安全规定",
                ("粉尘涉爆企业应当", "粉尘爆炸风险"),
                ("GB15577",),
                note="按工贸企业防爆管理检索，请先核实行业。",
            )
        if search("受限空间|有限空间|清罐|污水池|污泥池|粉尘"):
            return None
    if search("仓库|库房|仓储") and search("防火") and not search("处罚|罚款"):
        return Intent(
            links=("仓库防火安全管理规则", "GB55037"),
            clarification="以下仅为仓库防火相关文件线索，需另行核对仓库类别、适用标准和文件效力。",
        )
    if search(r"危废|危险废物") and search("暂存|贮存|仓储|存储|储存|库房|存放|仓库|保管"):
        return Intent(
            links=("GB18597",),
            clarification="危险废物贮存需要单独核对污染控制要求。请核对标准原页及适用范围。",
        )
    if search("动火|吊装|临时用电|盲板抽堵|断路作业|动土作业") and (
        industry == "化工" or search("化工|危化|危险化学品")
    ):
        return Intent(
            links=("GB30871",),
            clarification="以下为化工特殊作业标准入口，库内专项条款尚未逐条校核，请核实企业类型并查阅原文。",
        )
    if search("动火|吊装|临时用电") and search("作业票|票证|许可证") and not search("处罚"):
        return Intent(clarification="请说明企业类型和作业环节，通用条文不足以核对具体票证要求。")
    if search("脚手架"):
        return Intent(links=("GB55023",))
    if search("高空作业|高处作业") and search("建筑|施工|工地"):
        return Intent(links=("JGJ80", "GB3608"))
    if search("叉车|锅炉|压力容器|电梯"):
        return Intent(
            links=("特种设备安全法", "特种设备安全监察条例"),
            clarification="请先核对设备类别、用途和参数是否属于特种设备目录。现有资料只能提供文件入口。",
        )
    if search("防护罩|机械防护装置"):
        return Intent(links=("GB/T8196", "GB/T15706"))
    if search("报警器|检测报警仪|报警装置") and search("气体|有毒|可燃"):
        return Intent(
            links=("GB/T50493", "GB12358") if search("石油化工|石化") else ("GB12358",),
            clarification="找到仪器通用技术标准入口，不能据此确定具体场所的安装、布点或报警参数。",
        )
    if search("安全帽") and search("有效|更换|年限|到期|寿命|多久|报废|周期"):
        return Intent(
            links=("GB2811",),
            clarification="找到安全帽产品标准入口。库内没有可核对的产品更换周期，请查标准原文及具体产品说明。",
        )
    if search("安全帽") and (search("标准|国标|规范") or q == "安全帽"):
        return Intent(links=("GB2811",))
    if search("灭火器") and search("周期|年限|检查|检验|更换|多久|报废|频次"):
        return Intent(
            links=("GB55036",),
            clarification="可查阅消防设施通用规范。缺少核定具体型号、场所和检查周期的依据。",
        )
    if search("特种作业操作证|特种作业证|电工证|焊工证") and search(
        "换领|换证|到期|有效期|复审|过期|延期|年审"
    ):
        terms = ("申请换证", "有效期届满")
        if search("延期"):
            terms = ("提出延期换证申请",)
        elif search("过期|已到期|失效"):
            terms = ("届满时失效",)
        elif search("有效期") and not search("换证|到期|复审"):
            terms = ("特种作业操作证有效期为",)
        return Intent(
            CERT,
            terms,
            note="按特种作业操作证的换证条文查找。请先核对发证机关和证件类型，其他证书不能直接套用。",
        )
    if search("孕期|女职工|哺乳期") and search("职业病|职业危害") and not search("处罚|罚款"):
        return Intent(HEALTH, ("女职工", "孕期", "哺乳期"))
    if search("职业健康体检|职业病体检|职业体检|职业健康检查|职业病检查|职业病查体") and not search(
        "处罚|罚款"
    ):
        return Intent(
            HEALTH,
            ("职业健康检查", "上岗前"),
            ("GBZ188",),
            note="按职业健康检查检索，请核实岗位的职业病危害接触情况。",
        )
    if search("应急(?:救援)?(?:预案)?演练|应急预案.*演练|演练.*应急") and not search(
        "处罚|罚款|评估|政府|部门|消防"
    ):
        return Intent(
            DRILL,
            ("生产经营单位应当制定", "演练计划"),
            note="按生产经营单位的预案演练查询，具体频次还须核对单位类型和专项规定。",
        )
    if search("煤矿") and search("应急(?:救援)?预案") and not search("处罚|罚款|职责|演练"):
        return Intent("煤矿安全生产条例", ("煤矿企业应当依法制定", "应急救援预案"))
    if search("矿井瓦斯|煤矿瓦斯") and not search("超限|处罚|重大事故隐患"):
        return Intent("煤矿安全生产条例", ("井工煤矿", "瓦斯"))
    if search("安全员|安全生产管理人员|安全管理人员") and not search(
        "建筑|施工|工地|煤矿|消防|矿山|道路|处罚|罚款"
    ):
        if search("职责|工作内容|干什么|做什么|履职"):
            return Intent(SAFETY, ("安全生产管理人员履行下列职责",))
        if search("多少|配备|设置|配几|人数|专职"):
            return Intent(SAFETY, ("配备专职", "安全生产管理人员"))
    if (
        search("新员工|新职工|新入职|新工人|入职|上岗前")
        and search("培训|教育")
        and not search("特种|煤矿|消防|职业病")
    ):
        return Intent(
            SAFETY,
            ("从业人员进行安全生产教育和培训", "上岗"),
            note="以下为一般培训要求，不能据此确定专项培训的具体学时。",
        )
    if search("工伤") and search("上报|报告|申报|多久|认定"):
        return Intent(
            clarification="请区分工伤认定申请和生产安全事故报告，二者主体和期限不同。请明确要查询的手续。"
        )
    if search("生产安全事故|安全生产事故") and search("报告|上报") and not search("调查|处罚|瞒报"):
        return Intent(
            SAFETY,
            ("事故现场有关人员", "报告"),
            ("生产安全事故报告和调查处理条例",),
            note="仅核对一般报告义务。如需具体时限，请查事故报告专项条例和行业规定。",
        )
    if (
        search("疏散通道|安全出口|消防车通道|消防通道")
        and search("上锁|锁闭|占用|堆|堵|封闭|占道")
        and not search("处罚|罚款")
    ):
        return Intent(FIRE, ("不得占用", "疏散通道", "消防车通道"))
    if search("拒绝|有权") and search("违章指挥|冒险作业"):
        return Intent(SAFETY, ("有权拒绝", "违章指挥"))
    if search("SDS|安全技术说明书") and search("格式|编写|项目|标准|内容"):
        return Intent(links=("GB/T16483",))
    if search("SDS|安全技术说明书") and not search("处罚|罚款|仓库|存储|储存"):
        return Intent(CHEM, ("安全技术说明书", "提供", "进口企业"), ("GB/T16483",))
    if (
        search("劳保用品|劳动防护用品|PPE|个体防护装备")
        and (search("提供|发放|配备|谁发|谁买|谁出") or re.fullmatch("PPE(?:的)?(?:要求)?", q))
        and not search("处罚|罚款")
    ):
        return Intent(SAFETY, ("必须为从业人员提供", "劳动防护用品"), ("GB39800.1",))
    if HAZMAT.search(q) and not search("民爆|炸药|烟花爆竹|放射性"):
        if STOCK.search(q) and search("运输|运送") and not search("运输途中"):
            return Intent(clarification="问题同时涉及储存和运输。请分开核对，并说明具体运输方式。")
        if search("仓储经营|经营许可") and STOCK.search(q) and not search("处罚|罚款"):
            return Intent(CHEM, ("仓储经营", "许可"))
        if STOCK.search(q) and search("处罚|罚款|法律责任"):
            return Intent(
                CHEM,
                ("法律责任", "储存", "罚款"),
                note="不同违法行为的处罚条件不同，请对照具体行为和主管部门核实。",
            )
        if search("泄漏|泄露") and search("应急|处置|报告") and not search("运输|道路|水路"):
            return Intent(
                CHEM,
                ("事故应急救援", "事故单位主要负责人"),
                note="只列事故报告及组织救援的职责，不能据此推断具体介质的现场处置步骤。",
            )
        if search("台账|出入库|入库登记|出库登记") and not search("生产台账|运输|经营许可"):
            return Intent(
                CHEM,
                ("出入库", "登记制度"),
                ("GB15603",),
                note="按储存环节的出入库记录检索，其他业务台账需要另行核对。",
            )
    if STOCK.search(q) and not search(
        "气瓶|民用爆炸物品|民爆|炸药|烟花爆竹|放射性|危险品|危险物品|危化|危险化学品"
    ):
        if search("汽油|乙醇|酒精|丙酮|甲苯|液氨|氨水|盐酸|硫酸|甲醇|化学品"):
            codes = ("GB15603", "GB/T16483")
            if search("汽油|乙醇|酒精|丙酮|甲苯|甲醇"):
                codes += ("GB17914",)
            return Intent(
                links=codes,
                clarification="请先核对具体产品的安全技术说明书、分类及使用场景。以下仅为可能相关的标准入口，不能从品名推断适用性或具体储存条件。",
            )
    return None


def matches(row, terms):
    if not row or not row.get("text") or not terms:
        return False
    heading = row.get("heading", "")
    if "法律责任" in heading and "法律责任" not in terms:
        return False
    return all(term in heading + row["text"] for term in terms)


def documents(choice, lib, day):
    from .library import code_matches

    for link in choice.links:
        for key, doc in lib.docs.items():
            if (
                doc["archive"]
                or doc["effective"] > day
                or (doc.get("expires") and doc["expires"] <= day)
            ):
                continue
            if (
                code_matches(link, lib.names[key])
                or doc["title"].removeprefix("中华人民共和国") == link
            ):
                yield doc
