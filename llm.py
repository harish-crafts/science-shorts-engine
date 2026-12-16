"""Gemini client: JSON-mode text calls, multimodal (image) calls, rate limits.

GitHub Models was removed: that service was retired on 2026-07-30, so every
run used to waste time on a dead endpoint before reaching Gemini.
"""
import base64
import json
import os
import re
import sys
import time
from datetime import datetime

from config import (GEMINI_KEY, GEMINI_MODELS, MAX_DAILY_CALLS, USAGE_FILE,
                    MIN_SECONDS_BETWEEN_CALLS)
import requests

# Plain session for Gemini: our own loop handles 429/5xx by switching models, so
# urllib3's automatic retries (which ended in "RetryError") are not wanted here.
session = requests.Session()

_API = "https://generativelanguage.googleapis.com/v1beta/models"
_last_call = 0.0
_dead_models = set()
last_status = {}       # model -> last HTTP status (used to stop calling quota-less models)
_cooldown = {}         # model -> time.time() until which it is skipped (after 429/503)


def _retry_delay(res, default):
    """Seconds Google asks us to wait (error.details[].retryDelay like "11s"), else default."""
    try:
        for d in res.json().get("error", {}).get("details", []):
            v = str(d.get("retryDelay", ""))
            if v.endswith("s"):
                return max(default, min(120.0, float(v[:-1])))
    except Exception:
        pass
    return default


def _check_daily_limit():
    today = datetime.now().strftime("%Y-%m-%d")
    usage = {"date": today, "calls": 0}
    if os.path.exists(USAGE_FILE):
        try:
            with open(USAGE_FILE) as f:
                saved = json.load(f)
            if saved.get("date") == today:
                usage = saved
        except Exception:
            pass
    if usage["calls"] >= MAX_DAILY_CALLS:
        print(f"🚨 Daily API limit reached ({MAX_DAILY_CALLS}). Exiting safely.")
        sys.exit(0)
    usage["calls"] += 1
    with open(USAGE_FILE, "w") as f:
        json.dump(usage, f)


def _throttle():
    global _last_call
    wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()


def extract_json(raw):
    if not raw:
        return None
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except Exception:
                pass
    return None


def _post(model, body, timeout):
    url = f"{_API}/{model}:generateContent"
    return session.post(url, json=body, timeout=timeout,
                        headers={"x-goog-api-key": GEMINI_KEY or ""})


def generate(parts, *, json_mode=True, temperature=0.7, timeout=120,
             models=None, extra_config=None, attempts=3):
    """Call Gemini with a list of parts. Returns text (or parsed JSON if json_mode)."""
    if not GEMINI_KEY:
        print("🚨 GEMINI_KEY is not set.")
        return None
    if isinstance(parts, str):
        parts = [{"text": parts}]

    config = {"temperature": temperature}
    if json_mode:
        config["responseMimeType"] = "application/json"
    if extra_config:
        config.update(extra_config)
    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": config}

    _check_daily_limit()
    pool = models or GEMINI_MODELS
    for attempt in range(attempts):
        for model in pool:
            if model in _dead_models or _cooldown.get(model, 0) > time.time():
                continue
            _throttle()
            try:
                res = _post(model, body, timeout)
            except Exception as exc:
                print(f"   ⚠️ {model}: request failed ({exc.__class__.__name__})")
                continue
            if res.status_code in (400, 404) and "not found" in res.text.lower():
                print(f"   ⚠️ {model} unavailable, skipping it from now on.")
                _dead_models.add(model)
                continue
            if res.status_code in (429, 503):
                # 429 = our quota/rate limit, 503 = Google overloaded ("high demand").
                # Either way: rest this model for a while and use the next one.
                last_status[model] = res.status_code
                wait = _retry_delay(res, 45.0 if res.status_code == 429 else 30.0)
                _cooldown[model] = time.time() + wait
                why = "rate limited" if res.status_code == 429 else "busy (503)"
                print(f"   ⏳ {model} {why}; resting it {wait:.0f}s, using the next model")
                continue
            if res.status_code != 200:
                print(f"   ⚠️ {model}: HTTP {res.status_code} {res.text[:200]}")
                continue
            data = res.json()
            try:
                cand = data["candidates"][0]
                out_parts = cand.get("content", {}).get("parts", [])
            except (KeyError, IndexError):
                print(f"   ⚠️ {model}: empty response {str(data)[:200]}")
                continue
            if extra_config and "responseModalities" in extra_config:
                return out_parts  # caller handles image parts
            text = "".join(p.get("text", "") for p in out_parts if not p.get("thought"))
            if not json_mode:
                return text.strip()
            parsed = extract_json(text)
            if parsed is not None:
                return parsed
            print(f"   ⚠️ {model}: response was not valid JSON, retrying.")
        if attempt + 1 < attempts:
            # every model is resting or failed: wait for the first one to come back
            live = [_cooldown.get(m, 0) for m in pool if m not in _dead_models]
            soonest = min(live) - time.time() if live else 0
            time.sleep(min(60.0, max(8.0 * (attempt + 1), soonest)))
    return None


def image_part(path_or_bytes, mime="image/jpeg"):
    data = path_or_bytes
    if isinstance(path_or_bytes, str):
        with open(path_or_bytes, "rb") as f:
            data = f.read()
    return {"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode()}}
