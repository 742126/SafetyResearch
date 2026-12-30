"""只比较完整单句的受限结构。返回匹配方法，解析不了的改写交由人工复核。"""

from __future__ import annotations

import re
from decimal import Decimal

# 同一量纲下精确换算。限定正值、十进制和字段名，不转换日期、比较式和编号。
_LENGTH = re.compile(
    r"([\u4e00-\u9fff]{0,32}(?:宽度|长度|厚度|高度|间距|距离)为)([0-9]{1,9}(?:\.[0-9]{1,8})?) *(毫米|厘米|米|mm|cm|m)"
)
_MM = {"毫米": 1, "厘米": 10, "米": 1000, "mm": 1, "cm": 10, "m": 1000}
_PERIOD = re.compile(
    r"([\u4e00-\u9fff]{0,32}(?:保留|保存|留存)期限为)([1-9][0-9]{0,3}|[一二两三四五六七八九十])(年|个月)"
)
_DIGIT = {c: i for i, c in enumerate("一二三四五六七八九十", 1)}
_DIGIT["两"] = 2

_ACTOR = r"(?P<actor>管理员|审核员|记录员|档案员|负责人|检查员|复核员|[甲乙丙丁]组|安全员|班组长)"
_VERB = r"(?P<verb>归档|删除|保存|核对|提交|修改|填写|复核|登记|检查|更新)"
_OBJECT = (
    r"(?P<obj>[\u4e00-\u9fffA-Za-z0-9]{0,24}(?:文件|档案|台账|记录|清单|表格|报告|编号|资料|工单))"
)
_MODAL = r"(?P<modal>应当|必须)"
_FORMS = [
    (re.compile(_ACTOR + _MODAL + _VERB + _OBJECT), "duty"),
    (re.compile(_OBJECT + _MODAL + "由" + _ACTOR + _VERB), "duty"),
    (re.compile(_ACTOR + "不得" + _VERB + _OBJECT), "prohibition"),
    (re.compile("禁止" + _ACTOR + _VERB + _OBJECT), "prohibition"),
]


def _parse(sentence: str) -> tuple | None:
    if m := _LENGTH.fullmatch(sentence):
        prefix, number, unit = m.groups()
        return "length", prefix, Decimal(number) * _MM[unit]
    if m := _PERIOD.fullmatch(sentence):
        prefix, number, unit = m.groups()
        count = int(number) if number.isascii() else _DIGIT[number]
        return "period", prefix, count * (12 if unit == "年" else 1)
    for pattern, method in _FORMS:
        if m := pattern.fullmatch(sentence):
            return method, m["actor"], m.groupdict().get("modal"), m["verb"], m["obj"]
    return None


def equivalent_method(target: str, source: str) -> str | None:
    parsed = _parse(target)
    return parsed[0] if parsed and parsed == _parse(source) else None
