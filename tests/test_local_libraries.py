"""Turning on sync for libraries that lived only on this computer."""

import json
import platform
import sqlite3
import threading

import httpx
import pytest

from cortexlayer._cli import api as api_module
from cortexlayer._cli import desktop, library, local, sync
from cortexlayer.errors import ConnectionError as ServerUnreachable

from test_desktop import wait_for
from test_sync import Server

ME = "user-1"


class Cloud:
    """An account whose new libraries start with the server's own AGENTS.md."""

    def __init__(self):
        self.names, self.servers, self.lose_reply = {}, {}, False

    def make(self, name):
        library_id = f"{len(self.names) + 1:032x}"
        self.names[library_id], self.servers[library_id] = name, Server()
        self.servers[library_id].count = len(self.names) * 1000
        self.servers[library_id].add("AGENTS.md", b"# server rules\n")
        return library_id

    def by_name(self, name):
        found = [i for i, n in self.names.items() if n == name]
        assert len(found) == 1, f"{name}: {self.names}"
        return self.servers[found[0]]

    def __call__(self, request):
        parts = request.url.path.strip("/").split("/")
        if parts == ["v1", "orgs"]:
            return httpx.Response(200, json={"orgs": []})
        if parts == ["v1", "libraries"]:
            if request.method == "GET":
                return httpx.Response(200, json={"libraries": [
                    {"id": i, "name": n, "project_id": None} for i, n in self.names.items()]})
            made = self.make(json.loads(request.content)["name"])
            if self.lose_reply:
                self.lose_reply = False
                raise httpx.ReadError("connection lost")
            return httpx.Response(201, json={"id": made, "name": self.names[made], "project_id": None})
        if parts[1] == "libraries":
            return self.servers[parts[2]](request)
        return next(s for s in self.servers.values() if parts[2] in s.files)(request)


@pytest.fixture
def cloud():
    return Cloud()


def make_api(cloud):
    return api_module.LibraryApi("https://x.example", "k", transport=httpx.MockTransport(cloud))


def make_local(root, name, files, owner=ME):
    folder = root / name
    (folder / ".cortex").mkdir(parents=True)
    (folder / ".cortex" / "local.json").write_text(json.dumps({"id": "f" * 32, "name": name, "owner": owner}))
    for path, data in {"AGENTS.md": b"# my rules\n", **files}.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(data)
    return folder


def publish_and_sync(cloud, folder, here=frozenset()):
    api = make_api(cloud)
    [(_, about)] = [x for x in local.local_libraries(folder.parent, ME) if x[0] == folder]
    made = local.publish(api, folder, about, set(here))
    syncer = sync.Syncer(folder, api)
    try:
        syncer.round()
        syncer.round()
    finally:
        syncer.close()
    return made


def contents(folder):
    return {p: f.read_bytes() for p, f in library.local_files(folder, library.ignore_rules(folder))}


def test_every_file_arrives_once_and_our_rules_win(cloud, tmp_path):
    files = {"Plan.md": b"# Plan\n", "deep/er/Idea.md": b"idea\n", "pic.png": b"\x89PNG\xff\x00"}
    folder = make_local(tmp_path, "Research", files)
    made = publish_and_sync(cloud, folder)
    expected = {"AGENTS.md": b"# my rules\n", **files}
    assert made["name"] == "Research"
    assert cloud.by_name("Research").contents() == expected
    assert contents(folder) == expected
    assert not (folder / ".cortex" / "local.json").exists()
    assert desktop.cloned(tmp_path) == {made["id"]: folder}
    assert local.local_libraries(tmp_path, ME) == []


def test_a_library_without_rules_gets_the_servers(cloud, tmp_path):
    folder = make_local(tmp_path, "Research", {"Plan.md": b"x\n"})
    (folder / "AGENTS.md").unlink()
    publish_and_sync(cloud, folder)
    assert contents(folder) == {"AGENTS.md": b"# server rules\n", "Plan.md": b"x\n"}


def test_a_name_the_account_already_has_is_told_apart(cloud, tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "node", lambda: "laptop.lan")
    theirs = cloud.make("research")
    cloud.servers[theirs].add("Theirs.md", b"theirs\n")
    folder = make_local(tmp_path, "Research", {"Mine.md": b"mine\n"})
    assert publish_and_sync(cloud, folder)["name"] == "Research (laptop)"
    assert "Mine.md" not in cloud.servers[theirs].contents()
    assert "Theirs.md" not in contents(folder)
    assert local.free_name("a" * 100, {"a" * 100}) == "a" * 91 + " (laptop)"
    assert local.free_name("R", {"r", "r (laptop)"}) == "R (laptop 2)"


def test_a_lost_reply_does_not_make_the_library_twice(cloud, tmp_path):
    folder = make_local(tmp_path, "Research", {"Plan.md": b"x\n"})
    cloud.lose_reply = True
    with pytest.raises(ServerUnreachable):
        publish_and_sync(cloud, folder)
    assert contents(folder) == {"AGENTS.md": b"# my rules\n", "Plan.md": b"x\n"}
    publish_and_sync(cloud, folder)
    assert list(cloud.names.values()) == ["Research"]
    assert cloud.by_name("Research").contents()["Plan.md"] == b"x\n"


def test_a_retry_never_takes_over_a_library_with_files(cloud, tmp_path):
    folder = make_local(tmp_path, "Research", {"Plan.md": b"x\n"})
    about = json.loads((folder / ".cortex" / "local.json").read_text())
    (folder / ".cortex" / "local.json").write_text(json.dumps({**about, "publishing": "Research"}))
    theirs = cloud.make("Research")
    cloud.servers[theirs].add("Theirs.md", b"theirs\n")
    publish_and_sync(cloud, folder)
    assert "Plan.md" not in cloud.servers[theirs].contents()
    assert len(cloud.names) == 2


def run_desktop(cloud, root, owner):
    events = []
    app = desktop.Desktop(root, lambda: make_api(cloud), events.append, owner)
    thread = threading.Thread(target=app.run)
    thread.start()
    return app, thread, events


def test_the_desktop_uploads_only_its_owners_libraries(cloud, tmp_path):
    make_local(tmp_path, "Mine", {"a.md": b"a\n"})
    make_local(tmp_path, "Other", {"b.md": b"b\n"}, owner="someone-else")
    app, thread, events = run_desktop(cloud, tmp_path, ME)
    try:
        wait_for(lambda: "Mine" in cloud.names.values() and cloud.by_name("Mine").live("a.md"))
        wait_for(lambda: events[-1].get("state") == "idle")
        assert [entry["name"] for entry in events[-1]["libraries"]] == ["Mine"]
    finally:
        app.finish()
        thread.join(15)
    assert list(cloud.names.values()) == ["Mine"]
    assert [f.name for f, _ in local.local_libraries(tmp_path, "someone-else")] == ["Other"]


def test_without_an_owner_nothing_local_is_uploaded(cloud, tmp_path):
    make_local(tmp_path, "Mine", {"a.md": b"a\n"})
    app, thread, events = run_desktop(cloud, tmp_path, None)
    try:
        wait_for(lambda: events and events[-1].get("state") == "idle")
    finally:
        app.finish()
        thread.join(15)
    assert cloud.names == {}


def test_a_broken_marker_is_ignored(tmp_path):
    folder = make_local(tmp_path, "Mine", {})
    (folder / ".cortex" / "local.json").write_text("{not json")
    assert local.local_libraries(tmp_path, ME) == []


def test_the_prepared_state_has_the_shape_of_a_clone(cloud, tmp_path):
    folder = make_local(tmp_path / "x", "Research", {})
    publish_and_sync(cloud, folder)
    library.clone(make_api(cloud), "Research", tmp_path / "clone")

    def shape(root):
        db = sqlite3.connect(root / ".cortex" / "state.db")
        try:
            return (sorted(r[0] for r in db.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")),
                    sorted(r[0] for r in db.execute("SELECT key FROM meta")))
        finally:
            db.close()

    assert shape(folder) == shape(tmp_path / "clone")
