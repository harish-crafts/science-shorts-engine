"""Shared test setup: make the project importable and keep tests offline."""
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# feedparser is only needed for live RSS fetching; stub it so unit tests run
# without the full dependency set (torch, kokoro, manim ...).
try:
    import feedparser  # noqa: F401
except ImportError:
    sys.modules["feedparser"] = types.ModuleType("feedparser")


@pytest.fixture
def fresh_llm(monkeypatch, tmp_path):
    """llm module with clean state, a fake key, no sleeping and a temp usage file."""
    import llm
    monkeypatch.setattr(llm, "GEMINI_KEY", "test-key")
    monkeypatch.setattr(llm, "USAGE_FILE", str(tmp_path / "usage.json"))
    monkeypatch.setattr(llm, "MIN_SECONDS_BETWEEN_CALLS", 0)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    llm._dead_models.clear()
    llm._cooldown.clear()
    llm.last_status.clear()
    return llm
