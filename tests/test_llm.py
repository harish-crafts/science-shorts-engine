"""Tests for the Gemini client: JSON parsing, retry delays, model fallback, daily limit."""
import json
from datetime import datetime

import pytest

import llm


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text or json.dumps(self._payload)

    def json(self):
        return self._payload


def ok_response(text):
    return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})


# --- extract_json ---------------------------------------------------------------
@pytest.mark.parametrize("raw, expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('```\n[1, 2, 3]\n```', [1, 2, 3]),
    ('Sure! Here is the result: {"scenes": ["x"]} Hope this helps.', {"scenes": ["x"]}),
    ('  \n {"nested": {"b": [1, {"c": 2}]}}  ', {"nested": {"b": [1, {"c": 2}]}}),
])
def test_extract_json_valid(raw, expected):
    assert llm.extract_json(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "no json here", "{broken: json,}"])
def test_extract_json_invalid_returns_none(raw):
    assert llm.extract_json(raw) is None


# --- _retry_delay ---------------------------------------------------------------
def test_retry_delay_uses_google_hint():
    res = FakeResponse(429, {"error": {"details": [{"retryDelay": "50s"}]}})
    assert llm._retry_delay(res, 45.0) == 50.0


def test_retry_delay_never_below_default():
    res = FakeResponse(429, {"error": {"details": [{"retryDelay": "3s"}]}})
    assert llm._retry_delay(res, 45.0) == 45.0


def test_retry_delay_capped_at_120():
    res = FakeResponse(429, {"error": {"details": [{"retryDelay": "900s"}]}})
    assert llm._retry_delay(res, 45.0) == 120.0


def test_retry_delay_bad_body_falls_back():
    class Broken(FakeResponse):
        def json(self):
            raise ValueError("not json")
    assert llm._retry_delay(Broken(503), 30.0) == 30.0


# --- generate: model fallback -----------------------------------------------------
def test_generate_without_key_returns_none(fresh_llm, monkeypatch):
    monkeypatch.setattr(fresh_llm, "GEMINI_KEY", None)
    assert fresh_llm.generate("hi", models=["m1"]) is None


def test_generate_parses_json(fresh_llm, monkeypatch):
    monkeypatch.setattr(fresh_llm, "_post", lambda m, b, t: ok_response('{"ok": true}'))
    assert fresh_llm.generate("hi", models=["m1"]) == {"ok": True}


def test_generate_plain_text_mode(fresh_llm, monkeypatch):
    monkeypatch.setattr(fresh_llm, "_post", lambda m, b, t: ok_response("  hello  "))
    assert fresh_llm.generate("hi", json_mode=False, models=["m1"]) == "hello"


def test_generate_falls_back_after_429(fresh_llm, monkeypatch):
    calls = []

    def fake_post(model, body, timeout):
        calls.append(model)
        if model == "m1":
            return FakeResponse(429, {"error": {}})
        return ok_response('{"from": "m2"}')

    monkeypatch.setattr(fresh_llm, "_post", fake_post)
    assert fresh_llm.generate("hi", models=["m1", "m2"]) == {"from": "m2"}
    assert calls == ["m1", "m2"]
    assert fresh_llm.last_status["m1"] == 429
    assert "m1" in fresh_llm._cooldown          # m1 is resting


def test_generate_marks_missing_model_dead(fresh_llm, monkeypatch):
    def fake_post(model, body, timeout):
        if model == "old-model":
            return FakeResponse(404, text="models/old-model is not found")
        return ok_response('{"ok": 1}')

    monkeypatch.setattr(fresh_llm, "_post", fake_post)
    fresh_llm.generate("hi", models=["old-model", "m2"])
    assert "old-model" in fresh_llm._dead_models


def test_generate_skips_dead_model_on_later_calls(fresh_llm, monkeypatch):
    fresh_llm._dead_models.add("m1")
    calls = []

    def fake_post(model, body, timeout):
        calls.append(model)
        return ok_response('{"ok": 1}')

    monkeypatch.setattr(fresh_llm, "_post", fake_post)
    fresh_llm.generate("hi", models=["m1", "m2"])
    assert calls == ["m2"]


def test_generate_retries_invalid_json_then_gives_up(fresh_llm, monkeypatch):
    calls = []

    def fake_post(model, body, timeout):
        calls.append(model)
        return ok_response("not json at all")

    monkeypatch.setattr(fresh_llm, "_post", fake_post)
    assert fresh_llm.generate("hi", models=["m1"], attempts=3) is None
    assert len(calls) == 3


def test_generate_survives_network_error(fresh_llm, monkeypatch):
    def fake_post(model, body, timeout):
        if model == "m1":
            raise ConnectionError("boom")
        return ok_response('{"ok": 1}')

    monkeypatch.setattr(fresh_llm, "_post", fake_post)
    assert fresh_llm.generate("hi", models=["m1", "m2"]) == {"ok": 1}


def test_generate_sends_json_mime_type(fresh_llm, monkeypatch):
    seen = {}

    def fake_post(model, body, timeout):
        seen.update(body)
        return ok_response('{"ok": 1}')

    monkeypatch.setattr(fresh_llm, "_post", fake_post)
    fresh_llm.generate("hi", models=["m1"], temperature=0.2)
    cfg = seen["generationConfig"]
    assert cfg["responseMimeType"] == "application/json"
    assert cfg["temperature"] == 0.2
    assert seen["contents"][0]["parts"] == [{"text": "hi"}]


# --- daily limit -------------------------------------------------------------------
def test_daily_limit_counts_calls(fresh_llm):
    fresh_llm._check_daily_limit()
    fresh_llm._check_daily_limit()
    with open(fresh_llm.USAGE_FILE) as f:
        usage = json.load(f)
    assert usage["calls"] == 2
    assert usage["date"] == datetime.now().strftime("%Y-%m-%d")


def test_daily_limit_resets_on_new_day(fresh_llm):
    with open(fresh_llm.USAGE_FILE, "w") as f:
        json.dump({"date": "2000-01-01", "calls": 999}, f)
    fresh_llm._check_daily_limit()
    with open(fresh_llm.USAGE_FILE) as f:
        assert json.load(f)["calls"] == 1


def test_daily_limit_exits_when_reached(fresh_llm):
    today = datetime.now().strftime("%Y-%m-%d")
    with open(fresh_llm.USAGE_FILE, "w") as f:
        json.dump({"date": today, "calls": fresh_llm.MAX_DAILY_CALLS}, f)
    with pytest.raises(SystemExit):
        fresh_llm._check_daily_limit()
