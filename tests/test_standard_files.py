import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import AssistantRequest, _summary, create_app
from safetyresearch.config import Settings
from safetyresearch.knowledge.library import Lookup, library
from safetyresearch.knowledge.standards import StandardFiles
from safetyresearch.orchestrator import Orchestrator


def test_manifest_and_hash_guard(tmp_path):
    key = "CN-123456abcdef"
    doc = dict(title="测试标准", url="https://www.mem.gov.cn/", archive=False, kind="行业标准")
    assert not StandardFiles(tmp_path, {key: doc}).entries
    file = tmp_path / (key + ".pdf")
    file.write_bytes(b"%PDF-1.7")
    raw = json.dumps([{"body": "测试关键词", "method": "layer"}]).encode()
    (tmp_path / (key + ".json")).write_bytes(raw)
    record = dict(
        id=key,
        title=doc["title"],
        official=doc["url"],
        pages=1,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        index_sha256=hashlib.sha256(raw).hexdigest(),
    )
    (tmp_path / "manifest.json").write_text(json.dumps([record]))
    files = StandardFiles(tmp_path, {key: doc})
    assert files.locate(key, "关键词")[0]["n"] == 1
    file.write_bytes(b"%PDF-1.8")
    with pytest.raises(ValueError):
        files.pdf(key)
    assert not StandardFiles(tmp_path, {key: doc}).entries


@pytest.mark.skipif(not library().files.entries, reason="本地标准集未安装")
@pytest.mark.parametrize(
    "code,query",
    [
        ("15603-2022", "出入库"),
        ("30871-2022", "动火"),
        ("46768-2025", "监护"),
        ("15577-2018", "粉尘"),
        ("18597-2023", "贮存"),
        ("55023-2022", "搭设"),
        ("55036-2022", "灭火器"),
        ("18218-2018", "重大危险源"),
    ],
)
def test_page_evidence_is_separate(code, query):
    lib = library()
    result = lib.search(Lookup(query=f"GB {code} {query}", scope="fulltext"))
    assert result["total"] == 1
    row = result["items"][0]
    assert not row["researchable"] and row["local_pdf"]["hits"]
    if code == "15603-2022":
        assert row["local_pdf"]["hits"][0]["n"] == 6
    hit = lib.search(Lookup(document=row["id"], query=query))["items"][0]["passage"]
    assert hit["body"] and "text" not in hit


@pytest.mark.skipif(not library().files.entries, reason="本地标准集未安装")
def test_pdf_and_assistant(tmp_path):
    cfg = Settings(offline=True, db_path=tmp_path / "test.sqlite3", api_key="unit-test")
    state = Orchestrator(cfg).run(
        AssistantRequest(question="GB 30871-2022 动火", generate=True).research()
    )
    summary = _summary(state)
    assert not summary["sources"] and not summary["generated_points"]
    ref = summary["standard_pages"][summary["references"][0]["url"]]
    assert ref["hits"] and state.usage["calls"] == 0
    with TestClient(create_app(cfg)) as client:
        path = "/library/pdf/" + ref["id"]
        assert client.get(path).status_code == 401
        headers = {"X-API-Key": "unit-test"}
        assert client.get("/library/pdf/unknown", headers=headers).status_code == 404
        r = client.get(path, headers=headers)
        assert (
            r.headers["content-type"] == "application/pdf"
            and hashlib.sha256(r.content).hexdigest() == ref["sha256"]
        )
    assert not library().search(Lookup(query="GB 30871-2014", scope="fulltext"))["total"]
