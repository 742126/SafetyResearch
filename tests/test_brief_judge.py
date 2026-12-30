from copy import deepcopy
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from safetyresearch.api import create_app
from safetyresearch.config import Settings
from safetyresearch.evaluation import brief


def good(case):
    return dict(
        fields=dict.fromkeys(case["payload"]["fields"], "ok"),
        coverage={"R1": ["F1"], "R2": ["F3"], "R3": ["F8"], "R4": ["F5"]},
        missing=[],
    )


@pytest.mark.parametrize("name", ["complete", "scope", "frequency"])
def test_local_veto(name):
    case = brief.sample(name)
    result = brief.evaluate(case, good(case))
    assert result["passed"] == (name == "complete")
    assert all(k not in case["payload"] for k in ("expected", "checks", "change", "name"))


def test_coverage_needs_body():
    case = brief.sample("complete")
    v = good(case)
    v["coverage"]["R3"] = []
    assert not brief.evaluate(case, v)["passed"]
    v["coverage"]["R3"] = ["F9"]
    with pytest.raises(ValueError):
        brief.evaluate(case, v)


@pytest.mark.parametrize("edit", ["remove", "duplicate", "foreign", "label", "extra", "untrusted"])
def test_invalid_verdict(edit):
    case = brief.sample("complete")
    v = good(case)
    if edit == "remove":
        v["fields"].pop("F1")
    if edit == "duplicate":
        v["missing"] = ["S1", "S1"]
    if edit == "foreign":
        v["missing"] = ["S99"]
    if edit == "label":
        v["fields"]["F1"] = "wrong"
    if edit == "extra":
        v["reason"] = "free prose"
    if edit == "untrusted":
        v["coverage"]["R2"] = ["F42"]
    with pytest.raises(ValueError):
        brief.validate_output(case["payload"], v)


def test_offsets_and_date():
    source = brief.fixture()
    row = source["cases"]["original"]["points"][0]
    for date, p in [
        (source["as_of"], dict(row, start=1)),
        ("2010-01-01", row),
        (source["as_of"], dict(row, quote=row["quote"][:-1], end=row["end"] - 1)),
    ]:
        with pytest.raises(ValueError):
            brief.prepare(
                source["question"],
                source["industry"],
                date,
                [p],
                [row["citation"]],
                source["rubric"],
            )


def test_cache_and_consent(monkeypatch, tmp_path):
    base = deepcopy(brief.fixture())
    base.pop("records", None)
    monkeypatch.setattr(brief, "fixture", lambda: base)
    calls = []

    def fake(settings, payload):
        calls.append(payload)
        return dict(verdict=good({"payload": payload}), model="stub", tokens=123, ms=7, at="demo")

    monkeypatch.setattr(brief, "request_once", fake)
    cfg = Settings(offline=True, db_path=tmp_path / "db")
    with TestClient(create_app(cfg)) as c:
        assert c.get("/brief-eval").status_code == 200
        path = "/evaluation/brief/complete"
        d = c.get(path).json()
        assert "result" not in d and not calls
        args = dict(digest=d["digest"], confirm="send_once")
        assert c.post(path, json=args).status_code == 403
        c.headers["X-SR-Eval"] = "1"
        assert c.post(path, json=dict(args, question="untrusted")).status_code == 422
        assert c.post(path, json=dict(args, confirm=True)).status_code == 422
        assert c.post(path, json=args).status_code == 409
        assert c.post(path, headers={"sec-fetch-site": "cross-site"}, json=args).status_code == 403
        assert c.get("/evaluation/brief/" + "e" * 32).status_code == 422
    judge = brief.Judge(SimpleNamespace(llm_available=True), None)
    with pytest.raises(HTTPException):
        judge.rate("complete", brief.Consent(digest="a" * 64, confirm="send_once"))
    request = brief.Consent(**args)
    assert judge.rate("complete", request)["result"]["passed"]
    assert judge.rate("complete", request)["source"] == "cache"
    assert len(calls) == 1 and calls[0] == d["payload"]


def test_no_retry_or_provider_text(monkeypatch):
    base = brief.fixture()
    base.pop("records", None)
    monkeypatch.setattr(brief, "fixture", lambda: base)
    judge = brief.Judge(SimpleNamespace(llm_available=True), None)
    calls = []

    def fail(*_):
        calls.append(1)
        raise ValueError("secret-text")

    monkeypatch.setattr(brief, "request_once", fail)
    with pytest.raises(HTTPException) as err:
        judge.rate(
            "original",
            brief.Consent(digest=brief.sample("original")["digest"], confirm="send_once"),
        )
    assert len(calls) == 1 and not judge.cache and not judge.busy
    assert err.value.status_code == 502 and "secret-text" not in err.value.detail


def test_frozen_calibration(monkeypatch):
    # Never use a paid request in CI, including when credentials are available.
    def forbidden(*args):
        pytest.fail("model called while replaying a frozen result")

    monkeypatch.setattr(brief, "request_once", forbidden)
    judge = brief.Judge(SimpleNamespace(llm_available=True), None)
    results = {}
    for k in brief.fixture()["cases"]:
        case = judge.load(k)
        assert case["source"] == "snapshot"
        again = judge.rate(k, brief.Consent(digest=case["digest"], confirm="send_once"))
        assert again["result"] == case["result"]
        results[k] = case["result"]
    assert results["original"]["uncovered"] == ["R3"]
    assert results["complete"]["passed"]
    assert results["scope"]["fields"]["F3"] == "ok" and "F3" in results["scope"]["local"]
    assert results["frequency"]["fields"]["F2"] == "invented"
    assert [k for k, r in results.items() if r["passed"]] == ["complete"]


def test_different_prompt_invalidates_stored_result(monkeypatch):
    monkeypatch.setattr(brief, "SYSTEM", "changed")
    judge = brief.Judge(SimpleNamespace(llm_available=False), None)
    assert "result" not in judge.load("complete")


def test_run_uses_saved_points_not_history_or_model(tmp_path, monkeypatch):
    from safetyresearch.llm import LLMClient

    outputs = [
        {"points": [{"ref": "S1", "answer": "生产经营单位应按风险等级采取相应的管控措施。"}]},
        {"supported": [True]},
    ]
    monkeypatch.setattr(LLMClient, "available", property(lambda _: True))
    monkeypatch.setattr(LLMClient, "complete_json", lambda *a, **kw: outputs.pop(0))
    with TestClient(create_app(Settings(offline=True, db_path=tmp_path / "runs.db"))) as c:
        d = c.post(
            "/research",
            json=dict(question="安全生产法第41条", generate=True, evidence_source="official"),
        ).json()
        assert d["generation_status"] == "generated"
        response = c.get("/evaluation/brief/" + d["run_id"])
        assert response.status_code == 200
        view = response.json()
        assert not view["fixed"] and not view["enabled"]
        assert view["payload"]["fields"]["F1"]["quote"] == d["generated_points"][0]["quote"]
        assert "report_markdown" not in str(view) and "trace_id" not in str(view)
        assert "result" not in view
