"""``cortex sync`` against an in-memory server that follows the library rules."""

import hashlib
import json
import threading
import time

import httpx
import pytest

from cortexlayer._cli import api as api_module
from cortexlayer._cli import library, sync

LIB = "a" * 32


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Server:
    """Enough of the real one: versions, stale writes become copies, 409s."""

    def __init__(self):
        self.files, self.blobs, self.seq, self.count = {}, {}, 0, 0
        self.lock = threading.Lock()

    def live(self, path):
        return next((f for f in self.files.values() if not f["deleted"] and f["path"] == path), None)

    def contents(self):
        return {f["path"]: f["data"] for f in self.files.values() if not f["deleted"]}

    def add(self, path, data, kind="text"):
        self.count += 1
        file = {"id": f"{self.count:032x}", "path": path, "kind": kind, "version": 0, "deleted": False}
        self.files[file["id"]] = file
        return self.change(file, data=data)

    def change(self, file, **fields):
        file.update(fields, version=file["version"] + 1)
        self.seq += 1
        return file

    def public(self, file):
        return {**{k: v for k, v in file.items() if k != "data"}, "sha256": sha(file["data"])}

    def stale(self, file, data, kind):
        copy = self.add(f"copy {self.count} (conflict, pc, 2026-01-01).md", data, kind)
        return {**self.public(file), "conflict": self.public(copy)}

    def __call__(self, request):
        with self.lock:
            return self.handle(request)

    def handle(self, request):
        parts = request.url.path.strip("/").split("/")[1:]
        method, query = request.method, request.url.params

        def reply(body, status=200):
            return httpx.Response(status, json=body)

        if parts == ["libraries"]:
            return reply({"libraries": []})
        if parts[-1] == "changes":
            return reply({"changes": [{}] if self.seq > int(query["since"]) else [], "cursor": self.seq})
        if len(parts) > 2 and parts[2] == "blobs":
            if method == "PUT":
                self.blobs[parts[3]] = request.content
                return reply({})
            return httpx.Response(200, content=self.blobs[parts[3]])
        body = json.loads(request.content) if request.content else {}
        data = body["content"].encode() if "content" in body else self.blobs.get(body.get("sha256"))
        if parts[0] == "libraries":
            if method == "GET":
                live = [self.public(f) for f in self.files.values() if not f["deleted"]]
                return reply({"files": live, "cursor": self.seq})
            old = self.live(body["path"])
            if old is None:
                return reply(self.public(self.add(body["path"], data, body["kind"])), 201)
            return reply(self.public(old) if old["data"] == data else self.stale(old, data, body["kind"]))
        file = self.files[parts[1]]
        if method == "GET":
            return reply({"content": file["data"].decode()})
        base = int(query.get("base_version") or body["base_version"])
        if method == "PUT":
            if file["deleted"]:
                return reply({"error": "file was deleted"}, 409)
            if file["data"] != data:
                if base != file["version"]:
                    return reply(self.stale(file, data, file["kind"]))
                self.change(file, data=data)
        elif base != file["version"] and not file["deleted"]:
            return reply({"error": "stale"}, 409)
        elif method == "PATCH":
            self.change(file, path=body["path"])
        elif not file["deleted"]:
            self.change(file, deleted=True)
        return reply(self.public(file))


@pytest.fixture
def server():
    return Server()


def make_api(server):
    return api_module.LibraryApi("https://x.example", "k", transport=httpx.MockTransport(server))


@pytest.fixture
def clones(server, tmp_path):
    server.add("notes/Plan.md", b"one\n")
    made = []

    def clone(name):
        root = tmp_path / name
        library.clone(make_api(server), LIB, root)
        made.append(sync.Syncer(root, make_api(server)))
        return root, made[-1]

    yield clone("a"), clone("b")
    for syncer in made:
        syncer.close()


def both(first, second):
    first.round()
    second.round()
    first.round()


def tree(root):
    ignored = library.ignore_rules(root)
    return {name: path.read_bytes() for name, path in library.local_files(root, ignored)}


def test_create_edit_move_delete_reach_the_other_clone(server, clones):
    (a, sa), (b, sb) = clones
    (a / "new").mkdir()
    (a / "new/Idea.md").write_bytes(b"idea\r\n")
    (a / "new/pic.png").write_bytes(b"\x89\x00\xff")
    (a / "notes/Plan.md").write_bytes(b"two\n")
    both(sa, sb)
    assert tree(a) == tree(b) == server.contents()
    file_id = server.live("new/Idea.md")["id"]
    (b / "new/Idea.md").rename(b / "Idea.md")
    (b / "notes/Plan.md").unlink()
    both(sb, sa)
    assert tree(a) == tree(b) == server.contents()
    assert sorted(tree(a)) == ["Idea.md", "new/pic.png"]
    assert server.live("Idea.md")["id"] == file_id  # a move, not a delete and create
    assert not (a / "notes").exists()
    state = library.status(a)
    assert state["modified"] == state["new"] == state["deleted"] == []


def test_two_edits_at_once_lose_nothing(server, clones):
    (a, sa), (b, sb) = clones
    (a / "notes/Plan.md").write_bytes(b"from a\n")
    (b / "notes/Plan.md").write_bytes(b"from b\n")
    both(sa, sb)
    sb.round()
    assert tree(a) == tree(b) == server.contents()
    assert sorted(tree(a).values()) == [b"from a\n", b"from b\n"]


@pytest.mark.parametrize("deleter_goes_first", [True, False])
def test_an_edit_beats_a_delete(server, clones, deleter_goes_first):
    (a, sa), (b, sb) = clones
    (a / "notes/Plan.md").unlink()
    (b / "notes/Plan.md").write_bytes(b"still wanted\n")
    first, second = (sa, sb) if deleter_goes_first else (sb, sa)
    both(first, second)
    second.round()
    assert tree(a) == tree(b) == {"notes/Plan.md": b"still wanted\n"}


def test_ignored_files_stay_put(server, clones):
    (a, sa), (b, sb) = clones
    (a / ".obsidian").mkdir()
    (a / ".obsidian/app.json").write_text("{}")
    (a / "scratch.local").write_text("x")
    (a / "draft.md.swp").write_text("x")
    (a / ".cortexignore").write_text("*.local\nnotes/\n")
    (a / "notes/Plan.md").write_bytes(b"local only\n")
    both(sa, sb)
    assert sorted(server.contents()) == [".cortexignore", "notes/Plan.md"]
    assert server.contents()["notes/Plan.md"] == b"one\n"  # ignored: not deleted, not changed
    assert (a / "notes/Plan.md").read_bytes() == b"local only\n"


def test_a_lost_reply_does_not_duplicate(server, clones):
    (a, sa), _ = clones
    (a / "x.md").write_bytes(b"x")
    server.add("x.md", b"x")  # the create arrived, the answer did not
    sa.round()
    assert sorted(server.contents()) == ["notes/Plan.md", "x.md"]


def test_the_daemon_sends_and_receives_quickly(server, clones):
    (a, _), _ = clones
    stop = threading.Event()
    daemon = threading.Thread(target=sync.run, args=(a, lambda: make_api(server), lambda m: None, stop))
    daemon.start()

    def wait_for(check):
        deadline = time.monotonic() + 4
        while not check():
            assert time.monotonic() < deadline
            time.sleep(0.05)

    try:
        time.sleep(0.3)
        (a / "local.md").write_bytes(b"l")
        wait_for(lambda: server.live("local.md"))
        with server.lock:
            server.add("remote.md", b"r")
        wait_for(lambda: (a / "remote.md").exists())
        assert not sync.Lock(a).acquire()
    finally:
        stop.set()
        (a / "wake.md").write_bytes(b"w")  # wakes the loop so it can end
        daemon.join(10)
    assert not daemon.is_alive()
