"""Supplement public legal research with dated case summaries and review prompts."""

import re
from datetime import date

from ..models import FieldClue, Reference
from .library import ARTICLE, clean, code_matches, identifier_text, library, standard_code

SPACE = "https://www.mem.gov.cn/xw/yjglbgzdt/202312/t20231212_471660.shtml"
CHEM = "https://www.mem.gov.cn/fw/jsxx/202309/t20230928_464622.shtml"
DUST = "https://www.mem.gov.cn/xw/yjglbgzdt/202602/t20260210_594635.shtml"
GUIDE = "https://www.mem.gov.cn/gk/tzgg/tz/202010/W020201030650925503111.pdf"
# Editorial summaries. Dates below are publication dates, not the date of the accident.
CASES = {
    "危化品仓库": [
        Reference(
            kind="事故案例",
            title="天津港瑞海公司 · 2015 年危险品仓库事故",
            url="https://www.cneb.gov.cn/2016/02/05/ARTI1454663644347592.shtml",
            date="2016-02-05",
            description="调查披露了经营资质、场所用途与安全管理方面的问题。港口场景仅供类比，不能直接推定其他仓库的风险。",
            hazard="经营范围或场所用途与实际业务不一致",
            check="能否提供与场所用途和实际经营范围一致的审批、许可及变更记录？",
        )
    ],
    "工贸有限空间": [
        Reference(
            kind="事故案例",
            title="东莞双洲纸业 · 2019 年污水调节池清淤事故",
            url=SPACE,
            date="2023-12-12",
            description="清淤人员受到硫化氢危害，随后无防护的救援使伤亡进一步扩大。案例还记录了审批和监护环节的缺失。",
            hazard="清淤中毒及救援伤亡扩大",
            check="本次作业的审批记录、监护分工和应急救援安排能否逐项核实？",
        ),
        Reference(
            kind="事故案例",
            title="成都邑丰食品 · 2021 年污水处理站事故",
            url=SPACE,
            date="2023-12-12",
            description="抽排准备阶段已有人员吸入有毒气体并坠池。事故通报指出危险辨识、警示和现场监护均存在缺口。",
            hazard="准备阶段有毒气体暴露与坠落",
            check="风险辨识是否覆盖准备阶段及池边区域？有哪些现场记录？",
        ),
    ],
    "化工受限空间": [
        Reference(
            kind="事故案例",
            title="江苏索普 · 2015 年闪蒸罐清灰事故",
            url=CHEM,
            date="2023-09-28",
            description="检修翻动积灰时发生自热和氧化反应，罐内出现一氧化碳等危害。该案例涉及闪蒸罐，不能据此认定其他罐体的介质。",
            hazard="清理残留物时的气体暴露",
            check="罐内历史介质、残留物性质及作业中气体变化有哪些可核对的记录？",
        ),
        Reference(
            kind="事故案例",
            title="湖北红岩湾化工厂 · 2013 年循环槽事故",
            url=CHEM,
            date="2023-09-28",
            description="清槽过程中逸出的硫化氢造成中毒，缺乏合适防护的施救人员随后也受到伤害。",
            hazard="中毒后的次生伤害",
            check="能否核对救援人员职责、演练记录与现场防护条件？",
        ),
    ],
    "粉尘": [
        Reference(
            kind="事故案例",
            title="青岛仟佰味 · 2025 年食品配料车间事故",
            url=DUST,
            date="2026-02-10",
            description="混合设备调试时金属碎片摩擦引燃物料，首轮爆炸扬起周边粉料，继而发生第二次爆炸。",
            hazard="调试期间点火及次生粉尘爆炸",
            check="设备改造调试方案是否识别点火源及周边积尘影响？",
        ),
    ],
}


def duty_subject(question):
    if re.search("处罚|罚款|监管|监督检查|追责|事故调查|培训|备案", question):
        return None
    for subject in ("监护人员", "主要负责人", "用人单位", "生产经营单位", "从业人员", "作业人员"):
        if subject in question:
            return subject
    if "监护" in question:
        return "监护人员"
    return None


def duty_priority(subject, text):
    duty = re.escape(subject) + r"(?:应当|必须|不得|负责|有权|禁止|应)"
    if re.match(duty, text.strip()):
        return 0
    if re.search(duty, text):
        return 1
    return 2


def reference_for_code(code, day):
    for doc in library().docs.values():
        if doc["archive"] or not code_matches(code, clean(doc["title"])):
            continue
        if doc["effective"] and doc["effective"] > day:
            continue
        yield Reference(
            kind="标准入口",
            title=doc["title"],
            url=doc["url"],
            date=doc["effective"],
            description="本地 PDF 仅供查阅，请对照原页核实。"
            if doc["id"] in library().files.entries
            else f"{doc['mode']}。仅供查阅，不能据此推断条款要求或现行效力。",
        )


def prepare(state):
    """Enrich topic queries only. Never rewrite named files, numbered or restricted queries."""
    from .discovery import TNT
    from .official import CODE as ANY_CODE
    from .official import STOP

    state.references = []
    state.scope_note = ""
    q = identifier_text(state.question)

    if TNT.search(q) or not state.as_of or state.as_of > date.today() or STOP.search(q):
        return q
    day = state.as_of.isoformat()
    code = ANY_CODE.search(q)
    if code:
        if identifier := standard_code(q):
            state.references = list(reference_for_code(identifier, day))[:3]
        return q
    if re.search(
        r"(?:能否|能不能|可否|是否能|是否允许).{0,6}(?:进|入|开工|作业|干活|施工|操作|下井|放行|动火)|能进|准入|可以进|可以下|可以干|可以作业|能下井|安全吗",
        q,
    ):
        state.abstention = "不能据远程描述作出现场放行或作业许可判断，请由现场负责人核实。"
        return q
    if ARTICLE.search(q) or re.search(
        r"《|条例|办法|规定|标准|是否有效|废止|是否仍然有效|版本|现行有效|法第|第.{0,6}款",
        state.question,
    ):
        return q
    chemical = state.industry == "化工" or any(t in q for t in ("化工", "危化", "危险化学品"))
    trade = state.industry == "工贸" or "工贸" in q
    if chemical and trade:
        state.scope_note = "问题中的行业与选定范围冲突，请分别核对工贸和化工场景。"
        state.abstention = state.scope_note
        return q
    if state.industry not in {"通用", "化工", "工贸"}:
        return q
    dust = any(t in q for t in ("粉尘爆炸", "粉尘防爆", "粉尘涉爆", "可燃粉尘", "淀粉粉尘"))
    space = any(
        t in q
        for t in (
            "有限空间",
            "受限空间",
            "污水池",
            "污水调节池",
            "清淤",
            "清罐",
            "清槽",
            "入罐",
            "罐内清理",
            "污泥池",
        )
    )
    if (space or dust) and re.search("煤矿|矿山|建筑施工|市政|隧道|建设工程", q):
        state.abstention = "该场景需要行业专项依据，不能直接引用工贸规定。"
        return q
    if not (space or dust):
        return q
    if dust and space:
        state.abstention = "问题同时涉及粉尘和空间作业，请分开核对各自的适用条件。"
        return q
    if chemical and dust:
        state.abstention = "尚未核对化工企业粉尘作业的专项依据，不能套用工贸规定。"
        return q
    if space and not (chemical or trade or "有限空间" in q):
        state.abstention = (
            "请在可选条件里选择工贸或化工，或在问题中说明企业类型，以便区分适用依据。"
        )
        return q
    if chemical:
        topic, code = "化工受限空间", "GB30871"
        state.scope_note = (
            "以下为化工事故类比资料。专项标准尚未逐条校核，请核对企业类别、介质和实际作业条件。"
        )
        state.abstention = "需要人工对照标准原页核实化工清罐或受限空间作业的具体要求。"
    elif dust:
        topic, code = "粉尘", "GB15577"
        if not any(t in q for t in ("粉尘防爆", "粉尘涉爆", "粉尘爆炸")):
            q += "粉尘防爆"
    else:
        topic, code = "工贸有限空间", "GB46768"
        if "有限空间" not in q:
            q += "有限空间"
        if day >= "2020-10-30":
            state.references.append(
                Reference(
                    kind="专业资料",
                    title="应急管理部 · 有限空间作业安全指导手册",
                    url=GUIDE,
                    description="2020 年版培训参考，可对照手册的风险辨识和案例分析。请另核对后续修订。",
                )
            )
    if not trade and not chemical:
        state.scope_note = "目前仅检索工贸场景。企业类别未确认，请核对适用范围。"
    state.references.extend(reference_for_code(code, day))
    state.references.extend(case for case in CASES[topic] if case.date <= day)
    if chemical and not any(ref.kind == "事故案例" for ref in state.references):
        state.scope_note = "基准日内没有已收录的相关化工事故摘要，需另行核对专项依据。"
    return q


def attach_clues(state):
    state.field_clues = [
        FieldClue(id=f"F{i}", hazard=ref.hazard, check=ref.check, source=ref.title, url=ref.url)
        for i, ref in enumerate(state.references, 1)
        if ref.kind == "事故案例"
    ]


def report_sections(state):
    lines = []
    if state.scope_note:
        lines.extend(["> " + state.scope_note, ""])
    for kind in ("事故案例", "标准入口", "专业资料"):
        group = [ref for ref in state.references if ref.kind == kind]
        if not group:
            continue
        lines.extend(["## " + kind + "（辅助资料）", ""])
        if kind == "事故案例":
            lines.extend(["公开事故资料摘要。以下为类比核查线索，不能证明本现场存在相同隐患。", ""])
        for ref in group:
            lines.extend([ref.title, "", ref.description, ""])
            if ref.check:
                lines.extend(["现场核查问题　" + ref.check, ""])
            lines.extend([ref.url, ""])
    return lines
