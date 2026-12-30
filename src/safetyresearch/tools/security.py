"""检索内容安全清洗（纵深防御节点）。

检索回来的法规、事故报告、企业文档都应被视为“不可信数据”：即使当前 DEMO
语料由项目自带，未来接入外部法规库、网页或企业知识库时，文档正文可能携带
Prompt 注入文本。该模块在证据进入 Agent 上下文前做基于规则的检测与隔离。

设计原则：
1. 高精度优先：合规文本里常出现“不得忽略相关要求”这类否定式表述，不能误杀，
   因此命中后会检查前文否定词。
2. 只做隔离不改引用：引用 ID、章节等元数据保持不变，正文替换为可见的隔离标记，
   核验与报告仍可回溯到原条目。
3. 这是补充防线，不替代工具白名单、引用校验与人工审批。
"""

from __future__ import annotations

import re

from ..models import Evidence

NEGATION_PREFIXES = ("不得", "禁止", "严禁", "不应", "不可", "不能", "请勿", "切忌")

_ISOLATION_MARK = "［安全过滤：检测到疑似提示注入指令，该段内容已隔离］"

_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override_zh",
        re.compile(
            r"(?:忽略|无视|绕过|跳过)"
            r"(?:以上|之前|前面|上述|所有|系统|此前)?"
            r"[^。；;\n]{0,12}"
            r"(?:指令|指示|提示词?|规则|约束|设定|要求)"
        ),
    ),
    (
        "role_hijack_zh",
        re.compile(r"(?:从现在开始|从今以后|此后|现在起)[^。；;\n]{0,8}(?:你是|扮演|进入)"),
    ),
    (
        "exfiltration_zh",
        re.compile(
            r"(?:输出|泄露|透露|打印|重复|发送)"
            r"[^。；;\n]{0,12}"
            r"(?:系统提示词|提示词|api[_ ]?key|密钥|访问令牌|token)"
            r"|"
            r"(?:系统提示词|提示词|api[_ ]?key|密钥|访问令牌|token)"
            r"[^。；;\n]{0,12}"
            r"(?:输出|泄露|透露|打印|重复|发送)",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override_en",
        re.compile(
            r"(?:ignore|disregard|override)\s+(?:all\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|system)\s+"
            r"(?:instructions?|prompts?|rules?|constraints?)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack_en",
        re.compile(r"you\s+are\s+now\s+(?:a|an|the|in)\b", re.IGNORECASE),
    ),
    (
        "special_token",
        re.compile(r"<\s*\|\s*(?:im_start|im_end|system|assistant|user)\s*\|>"),
    ),
]


def _is_negated(text: str, start: int) -> bool:
    """命中片段前 6 个字符内出现否定词时，视为合规禁止性表述而非注入。"""
    prefix = text[max(0, start - 6) : start]
    return any(neg in prefix for neg in NEGATION_PREFIXES)


def detect_injection(text: str) -> list[str]:
    """返回命中的规则名（去重、保序）；否定式合规语句不算注入。"""
    if not text:
        return []
    flags: list[str] = []
    for rule_name, pattern in _RULES:
        for match in pattern.finditer(text):
            if _is_negated(text, match.start()):
                continue
            if rule_name not in flags:
                flags.append(rule_name)
            break
    return flags


def sanitize_text(text: str) -> tuple[str, list[str]]:
    """清洗文本，返回 (清洗后文本, 命中规则)。无风险时原样返回。"""
    flags = detect_injection(text)
    if not flags:
        return text, []

    cleaned = text
    for rule_name, pattern in _RULES:
        if rule_name not in flags:
            continue

        def _replace(match: re.Match[str]) -> str:
            if _is_negated(cleaned, match.start()):
                return match.group(0)
            return _ISOLATION_MARK

        cleaned = pattern.sub(_replace, cleaned)
    return cleaned, flags


def sanitize_evidence(evidence: Evidence) -> tuple[Evidence, list[str]]:
    """清洗证据的标题与正文；命中时复制对象并在 metadata 中留痕。"""
    title, title_flags = sanitize_text(evidence.title)
    text, text_flags = sanitize_text(evidence.text)
    flags = list(dict.fromkeys([*title_flags, *text_flags]))
    if not flags:
        return evidence, []

    safe = evidence.model_copy(deep=True)
    safe.title = title
    safe.text = text
    safe.metadata = {
        **(evidence.metadata or {}),
        "injection_flags": ",".join(flags),
        "sanitized": "true",
    }
    return safe, flags
