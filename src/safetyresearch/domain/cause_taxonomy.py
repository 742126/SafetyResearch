"""事故原因分类法：把文本映射到五类原因（用于原因覆盖度评测）。"""

from __future__ import annotations

from .text import normalize

CAUSE_TAXONOMY: dict[str, list[str]] = {
    "人的不安全行为": [
        "违章", "违规", "擅自", "未佩戴", "未穿戴", "操作失误", "误操作",
        "未培训", "无证", "监护不到位", "冒险", "疲劳",
    ],
    "物的不安全状态": [
        "失效", "泄漏", "腐蚀", "破损", "缺陷", "无防护", "故障", "老化",
        "未设置", "缺少", "损坏", "磨损", "断裂", "超标", "积尘", "不防爆", "短路",
    ],
    "管理缺陷": [
        "制度", "规程", "培训", "审批", "作业许可", "交底", "检查", "责任制",
        "预案", "演练", "验收", "台账", "监督",
    ],
    "环境因素": [
        "通风", "高温", "低温", "潮湿", "照明", "噪声", "有毒", "缺氧",
        "粉尘", "空间狭小", "雷雨",
    ],
    "技术缺陷": [
        "设计", "选型", "计算", "工艺", "参数", "联锁", "报警", "选材",
        "安全系数", "布局",
    ],
}


def classify_causes(text: str) -> list[str]:
    """返回命中的原因类别，按命中次数降序。"""
    norm = normalize(text)
    if not norm:
        return []
    scored: list[tuple[int, str]] = []
    for label, keywords in CAUSE_TAXONOMY.items():
        hits = sum(1 for kw in keywords if kw in norm)
        if hits:
            scored.append((hits, label))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [label for _, label in scored]


def primary_cause(text: str) -> str | None:
    causes = classify_causes(text)
    return causes[0] if causes else None
