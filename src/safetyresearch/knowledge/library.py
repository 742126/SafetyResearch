"""只读专业资料检索。按条正文、PDF 页码索引、题录与历史目录分级。"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import unicodedata
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .standards import StandardFiles

ROOT = Path(__file__).parent
ARTICLE = re.compile(r"第([一二三四五六七八九十百零〇]+|[0-9]+)条")
CODE = re.compile(r"^(?:GBZ?|AQ|KA|YJ|XF|JGJ|MT)(?:/?T)?\d+(?:\.\d+)?(?:-\d{4})?")


# 文件主题仅用于限定检索范围，不推定企业法律身份。行业不明时不得跨领域替代。
SCOPE = {
    "安全生产法": "通用",
    "危险化学品安全法": "通用",
    "民用爆炸物品安全管理条例": "通用",
    "消防法": "通用",
    "职业病防治法": "通用",
    "生产安全事故应急条例": "通用",
    "生产安全事故应急预案管理办法": "通用",
    "特种作业人员安全技术培训考核管理规定": "通用",
    "安全评价检测检验机构管理办法": "通用",
    "生产安全事故罚款处罚规定": "通用",
    "安全生产违法行为行政处罚办法": "通用",
    "工贸企业有限空间作业安全规定": "工贸",
    "工贸企业粉尘防爆安全规定": "工贸",
    "工贸企业重大事故隐患判定标准": "工贸",
    "冶金企业和有色金属企业安全生产规定": "工贸",
    "危险化学品登记管理办法": "化工",
    "化学品物理危险性鉴定与分类管理办法": "化工",
    "矿山安全法": "矿山",
    "煤矿安全生产条例": "矿山",
    "煤矿安全培训规定": "矿山",
    "建设工程质量检测管理办法": "建筑",
    "建筑施工企业主要负责人、项目负责人和专职安全生产管理人员安全生产管理规定": "建筑",
    "高层民用建筑消防安全管理规定": "建筑",
}


class Lookup(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(default="", max_length=160)
    scope: Literal["core", "articles", "pages", "standards", "archive", "research", "fulltext"] = (
        "core"
    )
    document: str | None = Field(default=None, pattern=r"^CN-[a-f0-9]{12}$")
    offset: int = Field(default=0, ge=0, le=50000)
    limit: int = Field(default=12, ge=1, le=30)
    group_by_file: bool = False


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).upper().replace("—", "-").replace("–", "-")
    return re.sub(r"[\s《》？?，。、“”]", "", text)


# Match the full identifier including any supplied year before removing spaces.
# Never silently substitute a different edition for an unrecognized version.
STD = re.compile(r"(?<![A-Z])(?:GBZ?|AQ|KA|YJ|XF|JGJ|MT)(?:/?T)?\d+(?:\.\d+)?(?:-\d{4})?")
STANDARD_YEAR = re.compile(
    r"((?:GBZ?|AQ|KA|YJ|XF|JGJ|MT)\s*(?:/?T)?\s*\d+(?:\.\d+)?)\s+((?:19|20)\d\d)(?!\d)"
)
REQUEST = re.compile(
    r"^(?:请问|请帮我|帮忙|帮我|麻烦|请|搜索|查询|查一下|查找|查阅|核对|解释|看看|根据|依据|我想了解|我想知道|查)+"
)
SUFFIX = re.compile(
    r"^(?:的|内容|原文|全文|是什么|什么意思|要求|条文|规定|了什么|有哪些|讲了什么|解读|怎么说|一下|具体|写了什么|怎么理解|说了什么)*$"
)


def identifier_text(raw):
    text = unicodedata.normalize("NFKC", raw).upper()
    text = re.sub(r"(\d)\s*\(\s*((?:19|20)\d\d)\s*(?:年)?(?:版)?\s*\)", r"\1-\2", text)
    return clean(STANDARD_YEAR.sub(r"\1-\2", text))


def standard_code(q):
    matches = list(STD.finditer(q))
    if len(matches) != 1:
        return None
    m = matches[0]
    if re.match(r"[-.\d/]|[A-Z]", q[m.end() :]):
        return None
    if re.search(r"(?:19|20)\d{2}(?:年|版|修订|修正)", q[: m.start()] + q[m.end() :]):
        return None
    return m[0]


def article_query(q, names):
    """Rewrite conversational wrappers around one exact, known title only."""
    plain = REQUEST.sub("", q, count=1)
    match = re.fullmatch(r"(.+?)(?:的)?第?([零〇一二三四五六七八九十百\d]+)条(.*)", plain)
    if not match or not SUFFIX.fullmatch(match[3]):
        return q
    title = match[1]
    if title not in names and "中华人民共和国" + title not in names:
        return q
    return title + "第" + match[2] + "条"


def ambiguous_article(q):
    # A single number without 第 is canonicalized only for a known full/short title.
    return bool(
        re.search(
            r"[一二三四五六七八九十百零〇\d]条(?:之|至|到|和|及|与|第|[-~]|[一二三四五六七八九十百零〇\d])",
            q,
        )
    )


def terms(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"(?=([一-鿿]{2}))", text)))


def code_matches(query: str, title: str) -> bool:
    code = CODE.match(title)
    return bool(code and query in (code[0], code[0].split("-")[0]))


class Library:
    def __init__(self, root: Path = ROOT):
        self.lock = threading.Lock()
        self.docs = {}
        self.names = {}
        self.rows = []
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("CREATE VIRTUAL TABLE pieces USING fts5(tokens,content='')")
        for line in (root / "official.jsonl").read_text(encoding="utf8").splitlines():
            doc = json.loads(line)
            key = doc["id"]
            doc["researchable"] = bool(
                not doc["archive"]
                and doc["mode"] == "按条"
                and doc["effective"]
                and doc.get("source_sha256")
                and doc["title"].removeprefix("中华人民共和国") in SCOPE
            )
            self.docs[key] = doc
            self.names[key] = clean(doc["title"])
        with (root / "passages.jsonl").open(encoding="utf8") as f, self.db:
            for line in f:
                row = json.loads(line)
                tokens = row.pop("terms", None)
                if tokens is None:
                    tokens = " ".join(terms(clean(row["text"])))
                self.rows.append(row)
                self.db.execute(
                    "INSERT INTO pieces(rowid,tokens) VALUES(?,?)", (len(self.rows), tokens)
                )
        self.files = StandardFiles(root.parents[2] / "data" / "standards", self.docs)
        self.stats = {
            "fulltext": len(self.files.entries),
            "pdf_pages": sum(len(p) for p in self.files.pages.values()),
            "research": sum(d["researchable"] for d in self.docs.values()),
            "core": sum(not d["archive"] for d in self.docs.values()),
            "archive": sum(d["archive"] for d in self.docs.values()),
            "articles": sum("text" in r for r in self.rows),
            "pages": sum("text" not in r for r in self.rows),
        }

    def _hits(self, text: str) -> dict[int, float]:
        words = terms(text)[:48]
        if not words:
            return {}
        # Only Chinese bigrams reach FTS syntax. Rank still requires an explicit scope check.
        with self.lock:
            return dict(
                self.db.execute(
                    "SELECT rowid, -rank FROM pieces WHERE pieces MATCH ?",
                    (" AND ".join(words),),
                )
            )

    def search(self, request: Lookup) -> dict:
        today = date.today().isoformat()
        q = identifier_text(request.query)
        hint = ""

        def empty(message):
            return {"items": [], "total": 0, "stats": self.stats, "date": today, "hint": message}

        if ambiguous_article(q):
            return empty("请一次查一条，暂不支持范围、并列条号或指定款项。")
        original = q
        if request.document in self.files.entries:
            key = request.document
            doc = self.docs[key]
            pages = self.files.pages[key]
            if q:
                selected = [
                    h["n"] for h in self.files.locate(key, q, limit=len(pages), strict=True)
                ]
            else:
                selected = range(1, len(pages) + 1)
            listed = []
            for n in selected[request.offset : request.offset + request.limit]:
                page = pages[n - 1]
                passage = {
                    "n": n,
                    "label": f"PDF 第{n}页",
                    "body": page["body"],
                    "ocr": page["method"] == "ocr",
                }
                listed.append(
                    {
                        **doc,
                        "passage": passage,
                        "local_pdf": self.files.info(key),
                        "status": "未到实施日" if doc["effective"] > today else "待核对效力",
                    }
                )
            return {
                "items": listed,
                "total": len(selected),
                "stats": self.stats,
                "date": today,
                "hint": "识别文本仅用于定位，请回到 PDF 核对表格、数字及上下文。"
                if listed
                else "未找到连续匹配文字，请缩短关键词或查看完整 PDF。",
            }
        if not request.document:
            q = article_query(q, self.names.values())
            if STD.search(q):
                code = standard_code(q)
                if not code:
                    return empty("请只输入一个完整标准编号，并确认版本年份。")
                q = code
        article = ARTICLE.search(q)
        if article:
            if len(ARTICLE.findall(q)) != 1 or q[article.end() :]:
                return empty("请指定一份文件和一个条号，暂不支持指定款项。")
            q = q[: article.start()]
        code = CODE.fullmatch(q)
        if re.match(r"^(?:GBZ?|AQ|KA|YJ|XF|JGJ|MT)(?:/?T)?\d", q) and not code:
            # Reject malformed years, but accept a full official title pasted from a result.
            code = None
            if q not in self.names.values():
                return {"items": [], "total": 0, "stats": self.stats, "date": today}

        def allowed(d):
            if request.document:
                return d["id"] == request.document
            if d["archive"]:
                return request.scope == "archive"
            return {
                "fulltext": d["id"] in self.files.entries,
                "core": True,
                "research": d["researchable"],
                "articles": d["mode"] == "按条",
                "pages": "页定位" in d["mode"],
                "standards": "标准" in d["kind"],
                "archive": False,
            }[request.scope]

        eligible = {k for k, d in self.docs.items() if allowed(d)}
        if code:
            eligible = {k for k in eligible if code_matches(q, self.names[k])}
        if article and q:
            eligible = {k for k in eligible if q in self.names[k]}
        items = []

        def add(k, score, row=None):
            doc = self.docs[k]
            day = doc["effective"]
            status = "未到实施日" if day and day > today else "待核对效力"
            items.append((score, {**doc, "status": status, "passage": row}))

        browse = bool(request.document or article)
        from . import discovery, intent

        query_words = set(terms(q))
        subject_words = set(terms(discovery.subject_text(q)))
        if not browse:
            for k in self.docs:
                if k not in eligible:
                    continue
                name = self.names[k]
                if not q or code or q in name:
                    add(k, 100 + int(name == q) + int(name == "中华人民共和国" + q))
                elif len(query_words) >= 3:
                    overlap = len(query_words.intersection(terms(name))) / len(query_words)
                    if overlap >= 0.5 and subject_words.intersection(terms(name)):
                        add(k, 14 * overlap)
        exact_titles = {k for k in eligible if q and self.names[k] in (q, "中华人民共和国" + q)}
        if exact_titles and not browse:
            items = [(score, d) for score, d in items if d["id"] in exact_titles]
        if browse or (q and not exact_titles and not code and request.scope != "archive"):
            hits = self._hits(q) if q and not article else {}
            for i, row in enumerate(self.rows, 1):
                k = row["id"]
                if k not in eligible:
                    continue
                if article:
                    if row.get("text") and (
                        row["label"] == article[0] or str(row["n"]) == article[1]
                    ):
                        add(k, 1, row)
                elif not q:
                    add(k, 1, row)
                elif i in hits:
                    exact = q in clean(row.get("text", ""))
                    if "text" in row and not exact:
                        continue
                    add(k, min(hits[i], 30) + 35 * exact, row)
        # Preserve exact file/version routing. Expand ordinary-language searches only.
        if not browse and q and not code and not exact_titles and request.scope != "archive":
            if discovery.TNT.search(q):
                # Chinese bigram matches for "储存" alone do not establish a TNT hit.
                items = [
                    (score, d)
                    for score, d in items
                    if discovery.TNT.search(
                        clean(d["title"] + (d.get("passage") or {}).get("text", ""))
                    )
                ]
                if discovery.NOTICE in eligible:
                    add(discovery.NOTICE, 200)
            elif (choice := intent.resolve(q)) and not any(
                (name := self.names[k].removeprefix("中华人民共和国")) in q
                and name != clean(choice.document)
                for k in self.names
                if not self.docs[k]["archive"]
            ):
                items.clear()
                hint = choice.clarification or choice.note
                for row in self.rows:
                    k = row["id"]
                    if (
                        k in eligible
                        and self.docs[k]["title"].removeprefix("中华人民共和国") == choice.document
                        and intent.matches(row, choice.terms)
                    ):
                        add(k, 150, row)
                for doc in intent.documents(choice, self, today):
                    if doc["id"] in eligible:
                        add(doc["id"], 120)
            elif not re.search(r"(?:GBZ?|AQ|KA|YJ|XF|JGJ|MT)(?:/?T)?\d", q) and (
                not items or discovery.storage_kind(q)
            ):
                keys = discovery.lookup_terms(q)
                kind = discovery.storage_kind(q)
                if keys:
                    seen = {(d["id"], (d.get("passage") or {}).get("n")) for _, d in items}
                    for k in sorted(eligible):
                        name = self.names[k]
                        if (k, None) not in seen and all(w in name for w in keys):
                            add(k, 79)
                    for row in self.rows:
                        k = row["id"]
                        if k not in eligible or "text" not in row or (k, row["n"]) in seen:
                            continue
                        name = self.docs[k]["title"].removeprefix("中华人民共和国")
                        if kind and name == kind and discovery.matches(name, keys, row, "储存专题"):
                            add(k, 90 - discovery.priority(name, q, row["text"]), row)
                        elif all(w in row["text"] for w in keys):
                            add(k, 35 if self.docs[k]["researchable"] else 22, row)
        if (
            request.scope == "fulltext"
            and not browse
            and not code
            and q
            and not exact_titles
            and not discovery.TNT.search(q)
        ):
            # Scan the local transcriptions, including pages missing from older OCR indexes.
            existing = {d["id"] for _, d in items}
            for key in sorted(eligible - existing):
                if self.files.locate(key, q, 1, strict=True):
                    add(key, 55)
        if not items and code:
            hint = "当前范围内没有匹配该编号和版本的标准，请核对年份或检索范围。"
        if not items and article and not hint:
            hint = "未找到指定条文，请核对完整文件名和条号，或先按文件名查找。"
        items.sort(key=lambda pair: -pair[0])
        if request.scope == "fulltext" or (request.group_by_file and not request.document):
            unique = {}
            for score, item in items:
                unique.setdefault(item["id"], (score, item))
            items = list(unique.values())
        for _, item in items[request.offset : request.offset + request.limit]:
            key = item["id"]
            if key in self.files.entries:
                item["local_pdf"] = {
                    **self.files.info(key),
                    "hits": self.files.locate(key, original),
                }
                item["note"] = "本机已收录完整 PDF，供人工查阅。匹配片段可能存在识别误差。"
        return {
            "items": [x for _, x in items[request.offset : request.offset + request.limit]],
            "total": len(items),
            "hint": hint,
            "stats": self.stats,
            "date": today,
        }


@lru_cache(maxsize=1)
def library() -> Library:
    return Library()
