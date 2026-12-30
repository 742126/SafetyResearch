"""Conservative vetoes for visible discrepancies. They cannot establish entailment."""

import re
import unicodedata

_VALUE = r"(?:\d+(?:\.\d+)?|[零〇一二三四五六七八九十百千万两]+)"
_QUANTITY = re.compile(
    rf"({_VALUE})(?:个)?(工作日|自然日|工作周|小时|分钟|个月|公里|千米|千克|公斤|米|厘米|毫米|"
    r"兆字节|千字节|吉字节|字节|MB|KB|GB|平方米|平方厘米|立方米|毫升|升|年|季度|月|周|天|日|秒|次|人|名|吨|份|张|页|批|件(?!事)|套|盒|袋|箱|瓶|支|包|台|本|册|分贝|元|%)"
)
_UNIT = {"册": "本", "日": "天", "名": "人", "个月": "月", "千米": "公里", "千克": "公斤"}
_INTERVAL = re.compile(r"每(?:一|个)?(半年|季度|小时|年|月|周|天|日)")
_MIN = re.compile(r"至少|不少于|不低于|不得少于|不得低于|下限|最低(?:为|值)|最少")
_MAX = re.compile(r"最多|至多|不得多于|不得超过|不超过|不得高于|上限|最高(?:为|值)")

# Match whole markers before their substrings. Avoid e.g. 应急, 许可, 负责人员.
_FORCE = re.compile(
    r"(?P<exempt>可以不|可不必|无需|无须|不必|不用|不需要|不要求|免于)|"
    r"(?P<ban>不得|严禁|禁止|不准|不许|不允许|不应当?|不能|不可以|不(?=负责|承担|属于|纳入|计入|参加|收取|受理|提供|包含|承认))|"
    r"(?P<right>可以|允许|有权|有权利|可(?=由|自行|选择|向|直接|对|委托|拒绝|进行|申请|根据))|"
    r"(?P<advice>建议|宜(?=由|在|按|采用|设置|选择)|鼓励|提倡)|"
    r"(?P<duty>应当|必须|务必|只能|仅限|须|有义务|需要|(?<!相|响|适|对|供|反|答)应(?!急|用|力|对|答))"
)
# Compare explicitly named actors only. Job titles take priority over organizations
# in phrases like “生产经营单位的主要负责人应当 …”.
_ROLES = (
    "主要负责人|单位负责人|企业负责人|第一责任人|负责人",
    "安全生产管理人员|安全管理人员|安全员",
    "安全生产管理机构|安全管理机构",
    "监护人员|监护人|监护员",
    "审批人员|审批人",
    "作业人员|从业人员|劳动者|员工|职工|工人|工作人员",
    "生产经营单位|用人单位|生产单位|工贸企业|企业|公司|单位",
    "发包单位|发包方",
    "承包单位|承包方",
    "建设单位",
    "施工单位",
    "班组长",
    "工会",
    "申请人|申请者|申报人",
    "审核人|审核员|复核员|复核人|审核人员|复核人员",
    "人事专员|人事人员|人事部",
    "档案管理员|档案员|档案管理人员",
    "组织部门|组织单位|组织者|主办方|主办单位",
    "实习生|实习人员",
    "经办人|经办人员",
    "财务部门|财务人员|财务部",
    "项目经理",
    "人民政府|政府",
    "应急管理部门|监管部门|主管部门|监督管理部门|行政机关|监管机构",
    "甲方|甲",
    "乙方|乙",
)
_ROLE_IDS = {alias: n for n, group in enumerate(_ROLES) for alias in group.split("|")}
_ROLE = "(?:" + "|".join(sorted(_ROLE_IDS, key=len, reverse=True)) + ")"
_ACTOR = re.compile(
    _ROLE + r"(?=依法|按规定|负责(?!人)|各自|统一|承担|履行|须由|" + _FORCE.pattern + ")"
)
_PASSIVE = re.compile(r"(?<=由)" + _ROLE + r"(?!的|向|和|与|负责人|主要负责人)")

_EXCEPTION = re.compile(r"除外|例外|另有规定|除[^,。;]{1,40}外|除非|不适用|不包括|但书|豁免")
_TRIGGER = re.compile(
    r"仅当|仅在|只有|如果|若|一旦|如遇|如发现|如有|遇有|(?<!应)当[^,。;]{1,30}时|"
    r"(?<!小|及|同|随|平|届|暂|定|准|按)时(?=,|应|须|必须|不得|方可)|"
    r"情况下|情形下|情形之一|方可|才能|未经|未取得|未达到|未履行|"
    r"(?:批准|审批|许可|合格|确认|签字|同意|核准|授权|备案|完成)后|在[^,。;]{1,30}期间"
)
_RESTATED = re.compile(
    r"前提|条件是|无论|不论|在.+期间|(?:只有|仅|唯独|仅限|须先|需要先|先要)|"
    r"(?:申请|参加|办理|从事|通过|完成).{1,16}的" + _ROLE
)
_EVENT = re.compile(
    r"发生|发现|出现|遇到|超过|达到|批准|审批|合格|取得|期间|之后|以前|以后|一旦|同意|核准|授权|经.{1,10}许可"
)
_UNCONDITIONAL = re.compile(r"无例外|没有例外|不设例外|无一例外|一律|无条件|不论.{0,10}都")
_RESTRICTED = re.compile(r"(?:参加|参与|从事|符合|取得|持有|经过|承担|负责)[^,。;]{1,20}的" + _ROLE)
_ALL = re.compile(r"(?:全体|全部|所有|每位|每一位)" + _ROLE)
_THRESHOLD = re.compile(
    r"(?<!不)(?<!不得)(超过|高于|大于|达到|不少于|不低于)([0-9]+(?:[.][0-9]+)?)"
)


def _thresholds(text):
    return {(value, op in {"超过", "高于", "大于"}) for op, value in _THRESHOLD.findall(text)}


_SMALL_COUNTS = {ch: str(i) for i, ch in enumerate("零一二三四五六七八九十")}
_SMALL_COUNTS.update({"两": "2", "〇": "0"})


def _units(text):
    # No conversions across dimensions or between working days and calendar days.
    # A calendar reference such as 下一个月 is not a duration of one month.
    text = re.sub(r"(上|下|这)一(?:个)?(周|月|季度|年)", r"\1\2", text)
    text = text.replace("首个工作日", "第一个工作日")
    values = {(_SMALL_COUNTS.get(n, n), _UNIT.get(u, u)) for n, u in _QUANTITY.findall(text)}
    # Distributive classifiers can be worded as 每份 or 每一份.
    values.update(("1", unit) for unit in re.findall("(?:每|单)([份张件套页批])", text))
    return values


def _intervals(text):
    intervals = {_UNIT.get(u, u) for u in _INTERVAL.findall(text)}
    intervals.update(re.findall(r"([年月周季])度", text))
    if "季" in intervals:
        intervals.discard("季")
        intervals.add("季度")
    return intervals


def _actors(text):
    return {_ROLE_IDS[m.group()] for pattern in (_ACTOR, _PASSIVE) for m in pattern.finditer(text)}


def _forces(text):
    # Numeric bounds such as “不得超过” do not independently prohibit an action.
    return {m.lastgroup for m in _FORCE.finditer(_MAX.sub("", _MIN.sub("", text)))}


_EXCLUDED_GROUP = re.compile(r"除([^,。;]{2,32}?)外(?=[,。;]|$)|(?:^|[,。;])([^,。;]{2,32}?)除外")
_EXCEPTION_WORDING = re.compile(
    r"(?:仅|只有|其余|其他|之外|唯独).{0,25}(?:不能|不适用|免|无需|不必|可以不)|"
    r"(?:可以不|免于|不必|无需).{0,20}(?:其余|其他|另行)"
)


def _retains_exception(q, a):
    if _UNCONDITIONAL.search(a) and not _UNCONDITIONAL.search(q):
        return False
    if _EXCEPTION.search(a):
        return True
    if re.search(r"(?:和|以及|与|、|及)[^,;。]{1,10}(?:可以不|免于|无需|不必)", a):
        return False
    if not _EXCEPTION_WORDING.search(a):
        return False
    # A negative word alone is insufficient. An identifiable exception subject
    # must still be present. Ambiguous cases go through the model verifier.
    groups = [m[1] or m[2] for m in _EXCLUDED_GROUP.finditer(q)]
    return bool(groups) and all(
        any(group[i : i + 2] in a for i in range(len(group) - 1)) for group in groups
    )


# Track the action as well as the set of actors. A sentence can contain both
# people but reverse who performs a named action. Allow unknown paraphrases
# to reach model review when no explicit role/action pair is preserved.
_ROLE_ACTION = re.compile(
    r"([一-龥]{1,7}(?:员|经理|负责人|责任人|主管|专员|助理|经办人|申请人|主持人|复核人|部门|单位))"
    r"(?:负责|应当|应|必须|须)?(核实|审查|批准|审核|确认|归档|复核|登记|收回|汇总|签发|签字|验收|检查)"
)
_CALENDAR = re.compile(r"次月|下月|下个月|次日|次年|下周")
_CURRENT = re.compile(r"本月|当月|本日|当天|当年|本周")
_OPENS = re.compile(r"开始受理|起开放|起受理|开始办理|起生效|开放时间")
_CLOSES = re.compile(r"截止|截至|最迟|最后期限|到期")


def _swapped_responsibility(q, a):
    by_verb = {}
    for actor, verb in _ROLE_ACTION.findall(q):
        by_verb.setdefault(verb, set()).add(actor[-3:])
    for actor, verb in _ROLE_ACTION.findall(a):
        if verb in by_verb and actor[-3:] not in by_verb[verb] and actor[-3:] in q:
            return True
    return False


def review_focus(quote: str) -> list[str]:
    """Fixed extra checks only. They confer no trust or automatic approval."""
    q = unicodedata.normalize("NFKC", quote)
    fields = []
    if _TRIGGER.search(q) or _EVENT.search(q):
        fields.append("核对触发条件和时间先后，特别是条件换序或条件省略")
    if _EXCEPTION.search(q):
        fields.append("核对例外对象与范围，不得扩展或缩小")
    if _QUANTITY.search(q) or _INTERVAL.search(q):
        fields.append("核对频次、数量单位和上下界方向")
    if len(_actors(q)) > 1:
        fields.append("逐项核对每个动作与责任主体的对应关系")
    return fields


def mismatch(quote: str, answer: str) -> str:
    """Flag explicit contradictions; leave free paraphrases to the model reviewer."""
    q, a = (re.sub(r"\s+", "", unicodedata.normalize("NFKC", s)) for s in (quote, answer))
    if _units(a) - _units(q) or _intervals(a) - _intervals(q):
        return "数量单位或频次与原句不符"
    if (_MIN.search(q) and _MAX.search(a) and not _MAX.search(q)) or (
        _MAX.search(q) and _MIN.search(a) and not _MIN.search(q)
    ):
        return "数量上下限方向与原句不符"
    # Identical values may have different bounds for two objects in the same
    # source sentence. Reject only a direction not present in the source.
    bounds = _thresholds(q)
    if any((value, not strict) in bounds for value, strict in _thresholds(a) - bounds):
        return "数量临界条件有变化"
    if _EXCEPTION.search(q) and not _retains_exception(q, a):
        return "可能遗漏例外情形"
    if _RESTRICTED.search(q) and _ALL.search(a) and not _RESTRICTED.search(a):
        return "可能扩大适用人群"
    if _TRIGGER.search(q) and not (_TRIGGER.search(a) or _EVENT.search(a) or _RESTATED.search(a)):
        return "可能遗漏适用条件"
    if (
        _CALENDAR.search(q)
        and not _CURRENT.search(q)
        and _CURRENT.search(a)
        and not _CALENDAR.search(a)
    ):
        return "可能改变时间范围"
    if _OPENS.search(q) and not _CLOSES.search(q) and _CLOSES.search(a) and not _OPENS.search(a):
        return "可能混淆开始和截止时间"
    original, proposed = _forces(q), _forces(a)
    if _EXCEPTION.search(q) and not _EXCEPTION.search(a) and _EXCEPTION_WORDING.search(a):
        proposed = proposed - {"ban", "exempt"}
    if (original and proposed - original) or (original in ({"ban"}, {"exempt"}) and not proposed):
        return "义务强度或否定含义有变化"
    actors = _actors(q)
    if (actors and _actors(a) - actors) or _swapped_responsibility(q, a):
        return "责任或权利主体与原句不符"
    return ""
