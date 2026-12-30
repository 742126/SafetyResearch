from collections import Counter
from datetime import date
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import Settings
from safetyresearch.knowledge.library import Lookup, library
from safetyresearch.tools.bm25 import CorpusIndex


def search(query, **kw):
    return library().search(Lookup(query=query, **kw))


def test_snapshot_integrity():
    lib = library()
    assert lib.stats["core"] >= 180 and lib.stats["articles"] >= 2800
    assert lib.stats["pages"] > 1000
    assert len({(p["id"], p["n"]) for p in lib.rows}) == len(lib.rows)
    counts = Counter(p["id"] for p in lib.rows)
    for doc in lib.docs.values():
        for url in [doc["url"], *doc.get("other_urls", [])]:
            parsed = urlsplit(url)
            assert parsed.scheme == "https" and parsed.hostname.endswith(".gov.cn")
        if doc["effective"]:
            date.fromisoformat(doc["effective"])
        assert doc["count"] == counts[doc["id"]]
        if doc["mode"] == "按条":
            parts = [p for p in lib.rows if p["id"] == doc["id"]]
            assert [p["n"] for p in parts] == list(range(1, len(parts) + 1))
            assert all(p["text"] and "\ufffd" not in p["text"] for p in parts)
        elif doc["mode"] == "题录":
            assert doc["count"] == 0


@pytest.mark.parametrize(
    "q,n",
    [
        ("《安全生产法》第41条", 41),
        ("消防法第十六条", 16),
        ("职业病防治法第八十八条", 88),
        ("工贸企业有限空间作业安全规定第22条", 22),
        ("安全生产违法行为行政处罚办法第90条", 90),
    ],
)
def test_article_locator(q, n):
    data = search(q)
    assert data["total"] == 1
    hit = data["items"][0]
    assert hit["passage"]["n"] == n and hit["passage"]["text"]
    if n == 41:
        assert "安全风险分级管控" in hit["passage"]["text"]


def test_code_lookup_no_version_substitution():
    assert search("GB 30871-2014")["total"] == 0
    assert search("GB 30871-20221")["total"] == 0
    assert search("GB 30871")["items"][0]["mode"] == "题录"
    assert search("GB/T 33000—2025")["items"][0]["effective"] == "2025-10-31"
    assert search("GB 6441-2025")["items"][0]["effective"] == "2026-07-01"
    assert not search("GB 6441-2025", scope="articles")["items"]


def test_pages_keywords_and_archive_boundaries():
    doc = search("AQ/T 3034")["items"][0]
    assert doc["mode"] == "PDF页定位"
    p = search("风险", document=doc["id"])["items"][0]["passage"]
    assert p["n"] > 0 and "text" not in p and "terms" not in p
    assert search("有限空间")["items"][0]["title"] == "工贸企业有限空间作业安全规定"
    assert all(r["archive"] for r in search("", scope="archive")["items"])
    assert all(not r["archive"] for r in search("")["items"])
    assert search("安全生产法第999条")["total"] == 0
    assert search("接触限值", scope="standards")["total"] > 0


def test_api_does_not_mix_demo_or_create_runs(tmp_path):
    cfg = Settings(offline=True, db_path=tmp_path / "test.sqlite3", api_key="unit-test")
    assert all(d.demo for d in CorpusIndex.from_dir(cfg.corpus_path).documents)
    with TestClient(create_app(cfg)) as client:
        assert client.post("/library/search", json={}).status_code == 401
        client.headers["X-API-Key"] = "unit-test"
        data = client.post("/library/search", json={"query": "安全生产法"}).json()
        doc = data["items"][0]
        assert doc["count"] == 119
        result = client.post("/library/search", json={"document": doc["id"], "offset": 40}).json()
        assert result["items"][0]["passage"]["n"] == 41
        assert client.post("/library/search", json={"limit": 500}).status_code == 422
        assert client.get("/runs").json()["runs"] == []
