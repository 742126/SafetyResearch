"""Integration and failure checks for the local evaluation console."""

import json
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import Settings
from safetyresearch.evaluation import job, lab
from safetyresearch.knowledge import topics
from safetyresearch.models import RunState


@pytest.mark.parametrize(
    "industry,question,expected",
    [
        ("化工", "危险化学品仓库发货后如何核对登记，通信设施呢？", {"出入库登记", "通信报警"}),
        ("工贸", "工贸污水池清淤外包给施工队，发包和监护怎么管？", set()),
        ("工贸", "工贸有限空间清淤外包给施工队，发包和监护怎么管？", {"发包管理", "全程监护"}),
        (
            "通用",
            "企业何时需配专职安全员，该岗位职责是什么？",
            {"安全管理人员职责", "安全管理人员配备"},
        ),
        ("通用", "工贸有限空间施工队监护和承包管理", set()),
        ("建筑", "工地有限空间外包给施工队，监护呢", set()),
        ("工贸", "建筑工地有限空间外包给施工队，监护呢", set()),
        ("工贸", "施工队在有限空间监护和审批", set()),
        ("通用", "何时配专职安全员？", set()),
        ("化工", "危化品仓库收发货时怎么核查登记？", set()),
    ],
)
def test_scope(industry, question, expected):
    result = topics.select(RunState(question=question, industry=industry))
    assert ({x.label for x in result[1]} if result else set()) == expected


def test_wrong_assignment_not_attributed_to_safety_officer():
    result = topics.select(RunState(question="何时需要配专职安全员，主要负责人职责有哪些？"))
    assert result and "安全管理人员职责" not in {x.label for x in result[1]}


def test_gate_does_not_hide_tradeoffs():
    old = dict(exact=False, got=[["L", 1]], scope_correct=True)
    new = dict(
        exact=False, got=[["L", 2], ["L", 4]], target=[["L", 1], ["L", 2]], scope_correct=False
    )
    assert len(job.changes(old, new)) == 3
    assert job.changes({"exact": True, "got": []}, {"exact": False, "got": [], "target": []})


def test_snapshot():
    report = json.loads(job.SAMPLE.read_text(encoding="utf8"))
    assert report["runs"] == 372 and report["model_calls"] == 0
    assert job.summarize(report["rows"]) == report["summary"]
    assert len(report["checks"]) == 81
    assert len({(x["suite"], x["id"]) for x in report["rows"]}) == 124
    base = json.loads(job.BASE.read_text(encoding="utf8"))
    assert report["fingerprint"]["baseline"] == job.digest(job.BASE)
    assert report["datasets"] == {k: r["sha256"] for k, r in base["suites"].items()}
    assert all(
        job.digest(job.DATA / (k + ".jsonl")) == r["sha256"] for k, r in base["suites"].items()
    )


def test_unpaired_or_changed_replay_refused():
    row = dict(id="test", calls=0, phase="DONE")
    frozen = dict(sha256="A")
    runs = {k: dict(sha256="A", mode="hybrid", limit=4, rows=[deepcopy(row)]) for k in job.MODES}
    runs["plain"]["rows"][0]["id"] = "other"
    with pytest.raises(ValueError, match="配对"):
        job.collect("test", runs, frozen)
    runs["plain"]["sha256"] = "B"
    with pytest.raises(ValueError, match="题集"):
        job.collect("test", runs, frozen)


def test_api_boundaries(tmp_path, monkeypatch):
    def forbidden(*args, **kw):
        pytest.fail("should not start")

    monkeypatch.setattr(lab.Lab, "start", forbidden)
    cfg = Settings(offline=True, db_path=tmp_path / "db", api_key="key")
    with TestClient(create_app(cfg)) as client:
        assert client.get("/evaluation").status_code == 200
        assert client.get("/evaluation/result").status_code == 401
        client.headers["x-api-key"] = "key"
        assert client.get("/evaluation/status").json()["state"] == "idle"
        assert client.get("/evaluation/result").json()["source"] == "sample"
        url = "/evaluation/start"
        assert client.post(url, json={"plan": "quick"}).status_code == 403
        client.headers["x-sr-eval"] = "1"
        for payload in ({"plan": "no"}, {"plan": "quick", "output": "unexpected"}):
            assert client.post(url, json=payload).status_code == 422
        assert (
            client.post(
                url, json={"plan": "quick"}, headers={"sec-fetch-site": "cross-site"}
            ).status_code
            == 403
        )


def test_only_one_job():
    from fastapi import HTTPException

    queue = lab.Lab()
    queue.active = object()
    with pytest.raises(HTTPException) as err:
        queue.start("quick")
    assert err.value.status_code == 409


def test_release_detects_loss_of_recent_fix():
    release = json.loads(job.SAMPLE.read_text(encoding="utf8"))
    row = deepcopy(next(r for r in release["rows"] if r["improved"]))
    row.update(exact=False, got=deepcopy(row["previous"]["got"]))
    job.protect_release([row], [], release)
    assert "原通过题未通过" in row["regressions"]
