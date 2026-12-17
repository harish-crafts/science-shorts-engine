"""Tests for config helpers, theme selection and the download helper."""
import config
import net
import style


# --- config._env / _env_bool ---------------------------------------------------
def test_env_returns_first_non_empty(monkeypatch):
    monkeypatch.setenv("A_KEY", "   ")
    monkeypatch.setenv("B_KEY", "  value  ")
    assert config._env("A_KEY", "B_KEY") == "value"


def test_env_default_when_missing(monkeypatch):
    monkeypatch.delenv("MISSING_ONE", raising=False)
    assert config._env("MISSING_ONE", default="d") == "d"


def test_env_bool(monkeypatch):
    for raw, expected in [("1", True), ("TRUE", True), ("yes", True), ("on", True),
                          ("0", False), ("no", False), ("off", False)]:
        monkeypatch.setenv("FLAG", raw)
        assert config._env_bool("FLAG", default=None) is expected
    monkeypatch.setenv("FLAG", "  ")
    assert config._env_bool("FLAG", default=True) is True


# --- style.set_theme -------------------------------------------------------------
def test_theme_is_deterministic_per_article():
    a = style.set_theme("https://example.com/story-1")
    b = style.set_theme("https://example.com/story-1")
    assert a is b and style.theme() is a
    assert a in config.THEMES


# --- net.download ------------------------------------------------------------------
class FakeStream:
    def __init__(self, status, chunks):
        self.status_code = status
        self._chunks = chunks

    def iter_content(self, size):
        yield from self._chunks

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_download_writes_file(monkeypatch, tmp_path):
    monkeypatch.setattr(net.session, "get", lambda *a, **k: FakeStream(200, [b"x" * 2048]))
    path = tmp_path / "f.bin"
    assert net.download("https://e.com/f", str(path)) is True
    assert path.read_bytes() == b"x" * 2048


def test_download_rejects_bad_status(monkeypatch, tmp_path):
    monkeypatch.setattr(net.session, "get", lambda *a, **k: FakeStream(404, []))
    assert net.download("https://e.com/f", str(tmp_path / "f")) is False


def test_download_rejects_oversize(monkeypatch, tmp_path):
    monkeypatch.setattr(net.session, "get", lambda *a, **k: FakeStream(200, [b"x" * 600] * 3))
    assert net.download("https://e.com/f", str(tmp_path / "f"), max_bytes=1000) is False


def test_download_rejects_tiny_file(monkeypatch, tmp_path):
    monkeypatch.setattr(net.session, "get", lambda *a, **k: FakeStream(200, [b"tiny"]))
    assert net.download("https://e.com/f", str(tmp_path / "f")) is False


def test_download_handles_exception(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise TimeoutError()
    monkeypatch.setattr(net.session, "get", boom)
    assert net.download("https://e.com/f", str(tmp_path / "f")) is False
