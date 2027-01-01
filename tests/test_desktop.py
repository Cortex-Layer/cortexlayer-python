"""``cortex desktop``: every library the account reaches, in one folder."""

import threading
import time

import httpx
import pytest

from cortexlayer._cli import api as api_module
from cortexlayer._cli import desktop

from test_sync import Server

MINE, NOTES, HIVE = "a" * 32, "b" * 32, "c" * 32


class Account:
    """A personal library, a personal library called Notes and a hive mind's library
    with the same name as the personal one; each its own test_sync.Server."""

    def __init__(self):
        self.servers = {MINE: Server(), NOTES: Server(), HIVE: Server()}
        for number, server in enumerate(self.servers.values()):
            server.count = number * 1000  # file ids unique across the account
        self.servers[MINE].add("Plan.md", b"mine\n")
        self.servers[NOTES].add("Groceries.md", b"# Groceries\n")
        self.servers[HIVE].add("shared/Idea.md", b"hive\n")
        self.token = "good"
        self.lock = threading.Lock()

    def __call__(self, request):
        if request.headers["authorization"] != f"Bearer {self.token}":
            return httpx.Response(401, json={"error": "unauthorized"})
        path = request.url.path
        if path == "/v1/orgs":
            return httpx.Response(200, json={"orgs": [{"org_id": "o1", "name": "CR"}]})
        if path == "/v1/libraries":
            if request.url.params.get("project_id") == "o1":
                listed = [{"id": HIVE, "name": "Research", "project_id": "o1"}]
            else:
                listed = [{"id": MINE, "name": "Research", "project_id": None},
                          {"id": NOTES, "name": "Notes", "project_id": None}]
            return httpx.Response(200, json={"libraries": listed})
        parts = path.strip("/").split("/")
        if parts[1] == "libraries":
            return self.servers[parts[2]](request)
        owner = next(s for s in self.servers.values() if parts[2] in s.files)
        return owner(request)


@pytest.fixture
def account():
    return Account()


def wait_for(check, seconds=6):
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def start(account, root):
    events = []
    app = desktop.Desktop(
        root, lambda: api_module.LibraryApi("https://x.example", account.token,
                                            transport=httpx.MockTransport(account)),
        events.append)
    result = {}
    thread = threading.Thread(target=lambda: result.update(code=app.run()))
    thread.start()
    return app, thread, events, result


def test_folder_names_are_safe_and_distinct(tmp_path):
    assert desktop.folder_name('a/b:c*') == "a-b-c-"
    assert desktop.folder_name("CON") == "library CON"
    assert desktop.folder_name(".hidden") == "library hidden"
    taken = {"research"}
    item = {"name": "Research", "hive_mind": "CR"}
    assert desktop.choose_folder(tmp_path, item, taken).name == "Research (CR)"
    # a library once called a Notes library is named like any other (cortexlayer-python#6)
    assert desktop.choose_folder(tmp_path, {"name": "Notes"}, set()).name == "Notes"
    assert desktop.choose_folder(tmp_path, {"name": "Notes", "hive_mind": "CR"}, {"notes"}).name == "Notes (CR)"


def test_every_library_syncs_into_its_own_folder(account, tmp_path):
    root = tmp_path / "cortexlayer"
    app, thread, events, result = start(account, root)
    try:
        wait_for(lambda: (root / "Research (CR)" / "shared" / "Idea.md").exists())
        assert (root / "Research" / "Plan.md").read_bytes() == b"mine\n"
        assert (root / "Notes" / "Groceries.md").read_bytes() == b"# Groceries\n"
        wait_for(lambda: events[-1]["type"] == "status" and events[-1]["state"] == "idle")
        assert {e["folder"] for e in events[-1]["libraries"]} == {
            str(root / "Research"), str(root / "Notes"), str(root / "Research (CR)")}

        (root / "Notes" / "Todo.md").write_bytes(b"# Todo\n")
        wait_for(lambda: account.servers[NOTES].live("Todo.md"))
        with account.servers[HIVE].lock:
            account.servers[HIVE].add("shared/New.md", b"new\n")
        wait_for(lambda: (root / "Research (CR)" / "shared" / "New.md").exists())
    finally:
        app.finish()
        thread.join(15)
    assert not thread.is_alive()
    assert result["code"] == 0


def test_a_revoked_credential_stops_and_keeps_the_files(account, tmp_path):
    root = tmp_path / "cortexlayer"
    app, thread, events, result = start(account, root)
    try:
        wait_for(lambda: (root / "Notes" / "Groceries.md").exists())
        wait_for(lambda: events[-1].get("state") == "idle")
        (root / "Notes" / "Groceries.md").write_bytes(b"# Groceries\nmilk\n")
        account.token = "revoked"
        thread.join(15)
    finally:
        app.finish()
        thread.join(15)
    assert result["code"] == desktop.SIGNED_OUT_EXIT
    assert events[-1]["state"] == "signed_out"
    assert (root / "Notes" / "Groceries.md").read_bytes() == b"# Groceries\nmilk\n"


def test_offline_start_still_syncs_what_is_here(account, tmp_path):
    root = tmp_path / "cortexlayer"
    app, thread, events, _ = start(account, root)
    wait_for(lambda: len(desktop.cloned(root)) == 3)
    app.finish()
    thread.join(15)

    def offline(request):
        raise httpx.ConnectError("no network")

    events = []
    app = desktop.Desktop(root, lambda: api_module.LibraryApi(
        "https://x.example", "good", transport=httpx.MockTransport(offline)), events.append)
    runner = threading.Thread(target=app.run)
    runner.start()
    try:
        wait_for(lambda: events and events[-1]["state"] == "offline" and len(events[-1]["libraries"]) == 3)
    finally:
        app.finish()
        runner.join(15)
    assert not runner.is_alive()


def test_a_notes_library_synced_into_an_old_notes_folder_stays_there(account, tmp_path):
    root = tmp_path / "cortexlayer"
    app, thread, events, result = start(account, root)
    try:
        wait_for(lambda: (root / "Notes" / "Groceries.md").exists())
        wait_for(lambda: events[-1].get("state") == "idle")
    finally:
        app.finish()
        thread.join(15)
    (root / "Notes").rename(root / "notes")  # where older versions put it
    app, thread, events, result = start(account, root)
    try:
        wait_for(lambda: events and events[-1].get("type") == "status" and events[-1].get("state") == "idle")
        (root / "notes" / "Todo.md").write_bytes(b"# Todo\n")
        wait_for(lambda: account.servers[NOTES].live("Todo.md"))
        assert not (root / "Notes").exists()
        status = [e for e in events if e.get("type") == "status"][-1]  # the newest event may be another type
        assert str(root / "notes") in {e["folder"] for e in status["libraries"]}
    finally:
        app.finish()
        thread.join(15)
