"""Choose between a document lookup and research before starting a run."""

import re
from datetime import date

from .catalog import SourceQuery, search_sources
from .knowledge.library import (
    ARTICLE,
    STD,
    article_query,
    identifier_text,
    library,
    standard_code,
)
from .knowledge.official import STOP

# Preserve substantive questions, even when they mention a file or ask for citations.
EXPLAIN = re.compile(
    r"解释|解读|分析|对比|比较|举例|什么意思|通俗|如何|为什么|怎么做|检查表|"
    r"有哪些要求|什么要求|有哪些风险|注意事项|适用|是否|有效|废止|能不能|可以吗|合规|总结|概括"
)
LINK = re.compile(
    r"(?:在?哪(?:里|儿)?(?:能|可以)?(?:查到|找到|查看|查|看|下载))|官网|官方(?:网站|页面|入口|原文|链接|来源|出处)?|下载|出处|链接|网址|原文|全文|PDF|来源"
)
LIST = re.compile(
    r"(?:法规和标准|法律法规|法规标准|标准和法规|标准和规范)|(?:有哪些|有什么|相关|查找|列出|列一下|搜索|查查|查一下)(?:相关的?|的)?(?:法规|标准|法律|规范|文件|资料)|(?:法规|标准|法律|规范|文件|资料)(?:有哪些|清单|目录|列表)|(?:查询|查一下|查查|查找|搜索|列出|有没有|有哪些|哪些|找一下).+(?:标准|法规|资料|规范)$"
)
PREFIX = re.compile(
    r"^(?:请帮我|帮我|请给我|给我|我要|我想|一下|查一下|查找|查查|找找|找一下|搜索|查看|浏览|列出|列一下|查询|看看|请问|请|找|查|看|下载|有没有|有哪些|有什么|关于|相关的?)+"
)


def destination(question):
    """Return a normalized Lookup request, or None to keep the research workflow."""
    q = identifier_text(question)
    if not q or len(q) > 160 or STOP.search(q) or EXPLAIN.search(q):
        return None
    if re.search(r"第.{1,10}条(?:[至到及和]|第|\d)|第.{0,6}(?:款|项)", q):
        return None
    links = bool(LINK.search(q))
    listing = bool(LIST.search(q) or re.search(r"(?:法规|标准|规范|国家标准|行业标准)$", q))
    text = PREFIX.sub("", q)
    if links:
        text = LINK.sub("", text)
        text = PREFIX.sub("", text)
        text = re.sub(
            r"(?:在哪(?:里|儿)?|哪里(?:能|可以)?(?:查|看|找到)?|是什么|发我|给我|的|地址|入口|在哪下载)+$",
            "",
            text,
        )
    if STD.search(q):
        # Do not silently choose one edition out of several identifiers.
        code = standard_code(q)
        if not code:
            return dict(query=q, scope="core")
        if (
            text == code
            or links
            or text in {code + "标准", code + "标准号", code + "是什么", code + "的标准"}
        ):
            return dict(query=code, scope="core")
        return None
    names = library().names.values()
    if re.search(r"[一二三四五六七八九十百零〇\d]条", text):
        exact = article_query(text, names)
        match = ARTICLE.search(exact)
        if not match or match.end() != len(exact) or len(ARTICLE.findall(exact)) != 1:
            return None
        title = exact[: match.start()]
        if title in names or "中华人民共和国" + title in names:
            return dict(query=exact, scope="core")
        return None
    if text in names or "中华人民共和国" + text in names:
        return dict(query=text, scope="core")
    if len(text) >= 5 and any(
        STD.sub("", name, count=1) == text for name in names if STD.match(name)
    ):
        return dict(query=text, scope="standards")
    if text in {"全部标准", "所有标准", "专业标准", "标准目录", "标准列表", "标准库", "标准"}:
        return dict(query="", scope="standards")
    if text in {
        "法规标准库",
        "全部法规标准",
        "全部文件",
        "法规目录",
        "法规列表",
        "所有法规",
        "全部法规",
        "法规",
    }:
        return dict(
            query="", scope="articles" if text in {"所有法规", "全部法规", "法规"} else "core"
        )
    if text in {"历史目录", "历史文件", "历史法规目录", "历史法规"}:
        return dict(query="", scope="archive")
    if text in {"本地标准全文", "本地标准", "本地标准库"}:
        return dict(query="", scope="fulltext")
    if not (links or listing):
        return None
    if re.search("要求|职责|应当|责任|注意什么|措施|步骤|条件|如何|能否|怎么|为什么", text):
        return None
    topic = re.sub(
        r"(?:的|有哪[些几]|有什么|相关|法规|法律|标准|规范|清单|目录|文件|列表|资料|和|及)+$",
        "",
        text,
    )
    topic = re.sub(r"^(?:工贸企业|化工企业|企业)的?", "", topic) or topic
    topic = re.sub(r"(?:国家|行业|相关|的)+$", "", topic)
    topic = topic.replace("危化品", "危险化学品")
    if len(topic) < 2:
        return None
    return dict(query=topic, scope="standards" if "标准" in text and "法规" not in text else "core")


def reference_links(query, industry, day):
    # A general request can browse several sectors. Label them rather than choosing one.
    profiles = (
        ["工贸", "化工"]
        if industry == "通用"
        else [industry if industry in {"化工", "工贸"} else "其他"]
    )
    links = {}
    for profile in profiles:
        hits = search_sources(SourceQuery(question=query, profile=profile, as_of=day))
        for group in ("candidates", "references"):
            for row in hits[group]:
                if row["effective_date"] and row["effective_date"] > day.isoformat():
                    continue
                links[row["url"]] = {k: row[k] for k in ("title", "type", "url")}
    return list(links.values())


def direct(data, day, sectors):
    if day != date.today():
        return None
    lookup = destination(data.question)
    if not lookup:
        return None
    industry = data.industry
    if industry == "通用" and len(sectors) == 1:
        industry = sectors[0]
    if len(sectors) > 1 or sectors and industry not in sectors:
        return None
    query = lookup["query"]
    related = []
    if (
        len(query) >= 2
        and not ARTICLE.search(query)
        and not STD.search(query)
        and lookup["scope"] == "core"
        and query not in library().names.values()
        and "中华人民共和国" + query not in library().names.values()
    ):
        related = reference_links(query, industry, day)
    return dict(
        field="ready",
        method="local",
        industry=industry,
        as_of=day,
        route="documents",
        lookup=lookup,
        related=related,
    )
