from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import PROJECT_ROOT, Settings


def make_settings(tmp_path, **overrides) -> Settings:
    defaults = dict(
        offline=True,
        db_path=tmp_path / "web.sqlite3",
        corpus_path=PROJECT_ROOT / "data" / "corpus",
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_web_console_served(tmp_path):
    client = TestClient(create_app(make_settings(tmp_path)))
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "no-cache" in response.headers["cache-control"]
    assert "SafetyResearch" in response.text
    assert "运行研究" in response.text


def test_run_summary_and_clause_endpoints(tmp_path):
    client = TestClient(create_app(make_settings(tmp_path)))
    created = client.post(
        "/research",
        json={"question": "受限空间作业前气体检测与监护要求是什么？", "industry": "化工"},
    ).json()
    run_id = created["run_id"]

    summary = client.get(f"/runs/{run_id}/summary")
    assert summary.status_code == 200
    payload = summary.json()
    assert payload["run_id"] == run_id
    assert payload["report_markdown"]
    assert payload["citations"]

    citation = "STD:DEMO-GB-30871:6.2"
    clause = client.get("/clause", params={"citation": citation})
    assert clause.status_code == 200
    data = clause.json()
    assert data["found"] is True
    assert data["citation"] == citation
    assert "氧含量" in data["text"]

    missing = client.get("/clause", params={"citation": "STD:NOPE:1"})
    assert missing.status_code == 404


def test_api_key_auth(tmp_path):
    settings = make_settings(tmp_path, api_key="test-secret")
    client = TestClient(create_app(settings))

    # 控制台与健康检查保持可访问，便于探测和输入 Key
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200

    assert client.get("/runs").status_code == 401
    assert client.get("/runs", headers={"X-API-Key": "wrong"}).status_code == 401
    ok = client.get("/runs", headers={"X-API-Key": "test-secret"})
    assert ok.status_code == 200

    bearer = client.get("/runs", headers={"Authorization": "Bearer test-secret"})
    assert bearer.status_code == 200
