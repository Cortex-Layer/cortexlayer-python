"""The ``cortex`` command: login, library clone, status."""

import hashlib
import os

import httpx
import pytest

from cortexlayer._cli import api as api_module
from cortexlayer._cli import config, library
from cortexlayer._cli.main import main
from cortexlayer.errors import CortexError

LIB = "a" * 32
TEXT, BLOB = "# Streaks\r\nré\n", b"\x89PNG\x00"


def _file(number, path, kind, data):
    return {"id": str(number) * 32, "path": path, "kind": kind, "version": 2,
            "sha256": hashlib.sha256(data).hexdigest()}


class Server:
    def __init__(self):
        self.files = [_file(1, "games/Streaks.md", "text", TEXT.encode()),
                      _file(2, "icons/a.png", "blob", BLOB)]
        self.limited = 0

    def __call__(self, request):
        path = request.url.path
        if request.headers["authorization"] != "Bearer good":
            return httpx.Response(401, json={"error": "unauthorized"})
        if self.limited:
            self.limited -= 1
            return httpx.Response(429, json={"error": "rate_limited"}, headers={"retry-after": "3"})
        if path == "/v1/libraries":
            return httpx.Response(200, json={"libraries": [{"id": LIB, "name": "Research"}]})
        if path == f"/v1/libraries/{LIB}/files":
            return httpx.Response(200, json={"files": self.files, "cursor": 7})
        if path == f"/v1/files/{'1' * 32}":
            return httpx.Response(200, json={"content": TEXT})
        if path.startswith(f"/v1/libraries/{LIB}/blobs/"):
            return httpx.Response(200, content=BLOB)
        return httpx.Response(404, json={"error": "library not found"})


@pytest.fixture
def server(tmp_path, monkeypatch):
    server = Server()
    real = httpx.Client
    monkeypatch.setattr(api_module.httpx, "Client",
                        lambda **kw: real(**{**kw, "transport": httpx.MockTransport(server)}))
    monkeypatch.setenv("CORTEX_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("CORTEX_API_KEY", raising=False)
    monkeypatch.delenv("CORTEX_BASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    return server


def _login(monkeypatch, key):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO(key + "\n"))
    return main(["login"])


def test_login_clone_status(server, tmp_path, monkeypatch, capsys):
    assert _login(monkeypatch, "good") == 0
    if os.name == "posix":
        assert config.config_path().stat().st_mode & 0o777 == 0o600
    assert main(["library", "clone", "research", "copy"]) == 0
    copy = tmp_path / "copy"
    assert (copy / "games/Streaks.md").read_bytes() == TEXT.encode()
    assert (copy / "icons/a.png").read_bytes() == BLOB
    assert (copy / ".cortex/state.db").is_file()
    assert (copy / ".cortex/base" / ("1" * 32)).read_bytes() == TEXT.encode()
    clean = library.status(copy / "games")  # from a subfolder too
    assert (clean["cursor"], clean["new"], clean["modified"], clean["deleted"]) == (7, [], [], [])

    os.utime(copy / "games/Streaks.md", ns=(1, 1))  # touched, same content
    (copy / "icons/a.png").write_bytes(b"changed")
    (copy / "Plan (conflict, laptop, 2026-12-05).md").write_text("x")
    (copy / ".obsidian").mkdir()
    (copy / ".obsidian/app.json").write_text("{}")
    changed = library.status(copy)
    assert changed["modified"] == ["icons/a.png"]
    assert changed["new"] == changed["conflicts"] == ["Plan (conflict, laptop, 2026-12-05).md"]
    (copy / "games/Streaks.md").unlink()
    capsys.readouterr()
    assert main(["status", "copy"]) == 0
    out = capsys.readouterr().out
    assert "Cursor:  7" in out and "Pending uploads: 3" in out and "Conflicts: 1" in out


def test_clear_errors(server, tmp_path, monkeypatch, capsys):
    def error(*argv):
        assert main(list(argv)) == 1
        return capsys.readouterr().err

    assert "not logged in" in error("library", "list")
    assert _login(monkeypatch, "bad") == 1 and not config.config_path().exists()
    assert "rejected the API key" in capsys.readouterr().err
    assert _login(monkeypatch, "good") == 0
    assert "no library named 'nope' (found: Research)" in error("library", "clone", "nope")
    assert "do not have access" in error("library", "clone", "b" * 32, "x")
    assert "not logged in to https://other.example" in error(
        "library", "list", "--url", "https://other.example")
    assert "https://" in error("library", "list", "--url", "http://other.example")
    (tmp_path / "full").mkdir()
    (tmp_path / "full/keep").write_text("mine")
    assert "not an empty folder" in error("library", "clone", "Research", "full")
    assert "not inside a cloned library" in error("status", "full")


@pytest.mark.parametrize("change", [
    {"path": "../escape.md"}, {"path": "/etc/x.md"}, {"path": ".cortex/state.db"},
    {"path": "a\\..\\b.md"}, {"sha256": "0" * 64}, {"id": "../x"},
])
def test_a_bad_download_leaves_nothing_behind(server, tmp_path, change):
    server.files[0].update(change)
    api = api_module.LibraryApi("https://x.example", "good")
    (tmp_path / "work").mkdir()
    with pytest.raises(CortexError):
        library.clone(api, LIB, tmp_path / "work/copy")
    assert list((tmp_path / "work").iterdir()) == []


def test_waits_out_the_rate_limit(server):
    waits = []
    server.limited = 2
    api = api_module.LibraryApi("https://x.example", "good", sleep=waits.append)
    assert api.libraries()[0]["name"] == "Research" and waits == [3.0, 3.0]
