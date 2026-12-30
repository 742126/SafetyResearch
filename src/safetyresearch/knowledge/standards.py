"""Optional local PDF collection. Page transcriptions are for navigation only."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("标准文件校验失败")
    return data


class StandardFiles:
    def __init__(self, folder: Path, docs):
        self.folder = folder
        self.entries = {}
        self.pages = {}
        self.urls = {}
        manifest = folder / "manifest.json"
        if not manifest.exists():
            return
        try:
            rows = json.loads(manifest.read_text(encoding="utf8"))
            if not isinstance(rows, list):
                raise ValueError("清单格式错误")
        except (OSError, ValueError):
            logging.warning("标准清单不可读，保留目录检索")
            return
        for record in rows:
            try:
                key = record["id"]
                doc = docs[key]
                if (
                    not re.fullmatch("CN-[a-f0-9]{12}", key)
                    or doc["archive"]
                    or "标准" not in doc["kind"]
                    or record["title"] != doc["title"]
                    or record["official"] != doc["url"]
                    or (doc.get("source_sha256") and doc["source_sha256"] != record["sha256"])
                ):
                    raise ValueError("题录与版本不一致")
                if not verified(folder / (key + ".pdf"), record["sha256"]).startswith(b"%PDF-"):
                    raise ValueError("缺少 PDF")
                pages = json.loads(verified(folder / (key + ".json"), record["index_sha256"]))
                if (
                    not pages
                    or len(pages) != record["pages"]
                    or not all(
                        isinstance(p["body"], str) and p["method"] in ("layer", "ocr")
                        for p in pages
                    )
                ):
                    raise ValueError("页索引错误")
                self.entries[key] = record
                self.pages[key] = pages
                self.urls[doc["url"]] = key
            except (OSError, ValueError, KeyError, TypeError):
                logging.warning("跳过缺少原件、损坏或未与目录对齐的标准")

    def pdf(self, key):
        entry = self.entries[key]
        return verified(self.folder / (key + ".pdf"), entry["sha256"])

    def info(self, key):
        record = self.entries[key]
        return {"id": key, "pages": record["pages"], "sha256": record["sha256"]}

    def locate(self, key, q, limit=3, *, strict=False):
        """Prefer printable body pages over cover/contents. No fuzzy numeric matching."""
        from .library import STD, clean

        query = STD.sub("", q)
        query = (
            query.replace("危化品", "危险化学品")
            .replace("危废", "危险废物")
            .replace("存储", "储存")
        )
        if self.entries[key]["title"].startswith("GB 18597-"):
            query = query.replace("储存", "贮存")
        if self.entries[key]["title"].startswith("GB 30871-"):
            query = query.replace("有限空间", "受限空间")
        phrases = list(
            dict.fromkeys(
                re.findall(
                    "出入库|入库|出库|装卸|检查|验收|储存|贮存|仓库|受限空间|有限空间|动火|作业票|监护人|监护|灭火器|脚手架|搭设|拆除|应急|通风|粉尘|清扫|重大危险源|辨识|分级|选址|标志|包装|培训|管理制度|报警|防火|风险评估",
                    query,
                )
            )
        )
        if "出入库" in query:
            phrases.extend(["入库", "出库"])
        if re.search(r"\d", query):
            phrases = []
        if strict and not query:
            return []
        hits = []
        for n, p in enumerate(self.pages[key], 1):
            body = clean(p["body"])
            exact = bool(query and query in body)
            found = [w for w in phrases if w in body]
            if strict and query == "出入库" and "出库" in body and "入库" in body:
                exact = True
            if not exact and (strict or not found):
                continue
            anchor = query if query and query in body else max(found, key=len)
            pos = body.index(anchor)
            snippet = body[max(0, pos - 36) : pos + len(anchor) + 54]
            front = n == 1 or "目次" in body[:32] or "目录" in body[:32] or "前言" in body[:32]
            score = (exact, not front, len(found), body.count(anchor), -n)
            hits.append((score, {"n": n, "snippet": snippet, "ocr": p["method"] == "ocr"}))
        return [h for _, h in sorted(hits, reverse=True)[:limit]]

    def reference(self, ref, question):
        from .library import identifier_text

        key = self.urls.get(ref.url)
        if key and ref.title == self.entries[key]["title"]:
            return {**self.info(key), "hits": self.locate(key, identifier_text(question))}
        return None
