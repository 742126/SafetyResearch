from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import Settings
from safetyresearch.domain.findings import Change
from safetyresearch.store import RunStore

ASSESS = {"likelihood": 3, "severity": 4, "basis": "模拟观察"}
RECORD = {
    "inspector": "排查员",
    "site": "实训点",
    "work_step": "核对记录",
    "hazard": "模拟设备",
    "observation": "缺签",
    "evidence_ref": "练习材料1",
    "existing_controls": "记录表",
    "gap": "不完整",
    "consequence": "无法确认",
    "initial": ASSESS,
    "action": "补查",
    "owner": "林工",
    "due": (date.today() - timedelta(days=1)).isoformat(),
}
SUBMIT = {
    "version": 1,
    "actor": "林工",
    "action": "submit",
    "note": "已补查",
    "evidence_ref": "练习材料2",
}
CLOSE = {
    **SUBMIT,
    "version": 2,
    "actor": "范工",
    "action": "close",
    "residual": {**ASSESS, "likelihood": 2},
}


@pytest.fixture
def session(tmp_path):
    settings = Settings(offline=True, db_path=tmp_path / "practice.db", require_approval=True)
    client = TestClient(create_app(settings))
    body = client.post(
        "/research",
        json={"question": "机械厂冲压设备作业的主要风险与安全管理要求是什么？", "industry": "机械"},
    ).json()
    path = "/runs/" + body["run_id"]
    payload = {**RECORD, "risk_id": body["risks"][0]["id"]}
    assert client.post(path + "/findings", json=payload).status_code == 409
    assert client.post(path + "/approve", json={"approved": True}).status_code == 200
    return settings, client, path + "/findings", payload


def test_finding_lifecycle(session):
    settings, client, path, payload = session
    for v in [0, 6, 1.9, True, "3"]:
        assert (
            client.post(path, json={**payload, "initial": {**ASSESS, "likelihood": v}}).status_code
            == 422
        )
    assert client.post(path, json={**payload, "observation": "  "}).status_code == 422
    assert client.post(path, json={**payload, "risk_id": "unknown"}).status_code == 409
    created = client.post(path, json=payload)
    assert created.status_code == 201
    entry = created.json()
    assert entry["overdue"] and entry["status"] == "open"
    assert entry["events"][0]["record"]["initial"]["score"] == 12
    url = path + "/" + entry["id"] + "/events"
    assert client.post(url, json={**CLOSE, "version": 1}).status_code == 409
    assert client.post(url, json={**SUBMIT, "actor": "外人"}).status_code == 409
    assert client.post(url, json=SUBMIT).json()["status"] == "review"
    assert client.post(url, json=SUBMIT).status_code == 409
    assert client.post(url, json={**CLOSE, "actor": "林工"}).status_code == 409
    assert client.post(url, json={**CLOSE, "residual": None}).status_code == 422
    assert (
        client.post(url, json={**CLOSE, "action": "return", "residual": None}).json()["status"]
        == "open"
    )
    assert client.post(url, json={**SUBMIT, "version": 3}).json()["status"] == "review"
    closed = client.post(url, json={**CLOSE, "version": 4}).json()
    assert closed["status"] == "closed" and not closed["overdue"]
    assert closed["events"][-1]["residual"]["score"] == 8
    assert client.post(url, json={**SUBMIT, "version": 5}).status_code == 409
    assert TestClient(create_app(settings)).get(path).json()["findings"] == [closed]
    assert (
        client.post("/runs/other/findings/" + entry["id"] + "/events", json=SUBMIT).status_code
        == 404
    )


def test_concurrent_review(session):
    settings, client, path, payload = session
    run_id = path.split("/")[2]
    fid = client.post(path, json=payload).json()["id"]
    store = RunStore(settings.db_path)
    store.update_finding(run_id, fid, Change(**SUBMIT))

    def update(actor):
        try:
            return store.update_finding(run_id, fid, Change(**{**CLOSE, "actor": actor}))["status"]
        except ValueError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(update, ["甲", "乙"])) == ["closed", "conflict"]
    assert len(store.findings(run_id)[0]["events"]) == 3
