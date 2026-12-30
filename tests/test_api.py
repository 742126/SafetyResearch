from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import PROJECT_ROOT, Settings


def make_client(tmp_path) -> TestClient:
    settings = Settings(
        offline=True,
        db_path=tmp_path / "api.sqlite3",
        corpus_path=PROJECT_ROOT / "data" / "corpus",
    )
    return TestClient(create_app(settings))


def test_health(tmp_path):
    client = make_client(tmp_path)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["offline"] is True
    assert payload["corpus_docs"] > 0


def test_research_endpoint(tmp_path):
    client = make_client(tmp_path)
    response = client.post(
        "/research",
        json={"question": "危险化学品仓库储存有哪些合规要求？", "industry": "化工"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["phase"] == "DONE"
    assert payload["citations"]
    assert payload["report_markdown"].startswith("#")

    run_id = payload["run_id"]
    assert client.get(f"/runs/{run_id}").status_code == 200
    report = client.get(f"/runs/{run_id}/report")
    assert report.status_code == 200
    assert "安全研究报告" in report.text
    events = client.get(f"/runs/{run_id}/events").json()["events"]
    assert events


def test_unknown_run_404(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/runs/not-exist").status_code == 404
    assert client.get("/runs/not-exist/report").status_code == 404


def test_approval_endpoint(tmp_path):
    settings = Settings(
        offline=True,
        db_path=tmp_path / "api-approval.sqlite3",
        corpus_path=PROJECT_ROOT / "data" / "corpus",
        require_approval=True,
    )
    client = TestClient(create_app(settings))

    created = client.post(
        "/research", json={"question": "危化品泄漏如何应急处置？", "industry": "化工"}
    ).json()
    assert created["phase"] == "AWAITING_APPROVAL"

    run_id = created["run_id"]
    approved = client.post(f"/runs/{run_id}/approve", json={"approved": True, "note": "通过"})
    assert approved.status_code == 200
    assert approved.json()["phase"] == "DONE"
    assert approved.json()["approved"] is True

    # 重复审批应返回 409
    assert client.post(f"/runs/{run_id}/approve", json={"approved": True}).status_code == 409
