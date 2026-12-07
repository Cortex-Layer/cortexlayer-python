"""Keeps a cloned library and the server the same.

Each round sends local changes first, then brings the server's in. A file with
unsent changes is never overwritten, and the server never discards content (it
merges, or keeps a conflicted copy), so a crash or an offline spell loses nothing:
the next round compares the folder with ``state.db`` again.
"""

from __future__ import annotations

import hashlib
import os
import platform
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from ..errors import AuthenticationError, ConflictError, CortexError, NotFoundError
from ..errors import ConnectionError as ServerUnreachable
from .api import LibraryApi
from .library import STATE_DIR, _safe_parts, ignore_rules, local_files

QUIET_SECONDS = 1.0
MAX_BUSY_SECONDS = 10.0
SCAN_SECONDS = 300.0
RETRY_SECONDS = 5.0


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Syncer:
    """One library folder. Use from a single thread."""

    def __init__(self, root: Path, api: LibraryApi, log: Callable[[str], None] = lambda message: None) -> None:
        self.root, self.api, self.log = root, api, log
        self.db = sqlite3.connect(root / STATE_DIR / "state.db", isolation_level=None)
        self.db.row_factory = sqlite3.Row
        meta = dict(self.db.execute("SELECT key, value FROM meta"))
        self.library_id = meta["library_id"]
        self.cursor = int(meta["cursor"])
        self._reported: set = set()

    def close(self) -> None:
        self.db.close()

    def round(self) -> None:
        self.push()
        self.pull()

    # --- local files and state ---

    def _path(self, relative: str) -> Path:
        path = self.root.joinpath(*_safe_parts(relative))
        # A symlinked folder must not lead a write or delete out of the library.
        real, root = path.parent.resolve(), self.root.resolve()
        if real != root and root not in real.parents:
            raise CortexError(f"{relative}: its folder points outside the library")
        return path

    def _hash(self, relative: str) -> Optional[str]:
        path = self._path(relative)
        if path.is_symlink() or not path.is_file():
            return None
        return _digest(path.read_bytes())

    def _remember(self, file_id: str, relative: str, kind: str, version: int, sha256: str,
                  stat: Optional[os.stat_result] = None) -> None:
        # No stat means "hash it next time".
        self.db.execute("DELETE FROM files WHERE path = ? AND id != ?", (relative, file_id))
        self.db.execute(
            "INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?, ?, ?)",
            (file_id, relative, kind, version, sha256,
             stat.st_size if stat else -1, stat.st_mtime_ns if stat else -1))

    def _forget(self, file_id: str) -> None:
        self.db.execute("DELETE FROM files WHERE id = ?", (file_id,))
        base = self.root / STATE_DIR / "base" / file_id
        if base.exists():
            base.unlink()

    def _problem(self, relative: str, error: Exception) -> None:
        message = f"{relative}: {error}"
        if message not in self._reported:
            self._reported.add(message)
            self.log(f"not synced: {message}")

    # --- local changes to the server ---

    def push(self) -> None:
        ignored = ignore_rules(self.root)
        known = {row["path"]: row for row in self.db.execute("SELECT * FROM files")
                 if not ignored(row["path"])}
        changed, new = [], {}
        for relative, path in local_files(self.root, ignored):
            row = known.pop(relative, None)
            try:
                stat = path.stat()
                if row and (stat.st_size, stat.st_mtime_ns) == (row["size"], row["mtime_ns"]):
                    continue
                data = path.read_bytes()
            except FileNotFoundError:
                continue  # went away while we looked; the next round sees it
            except OSError as e:
                self._problem(relative, e)
                continue
            if row is None:
                new[relative] = (data, stat)
            elif _digest(data) == row["sha256"]:
                self._remember(row["id"], relative, row["kind"], row["version"], row["sha256"], stat)
            else:
                changed.append((row, data, stat))
        missing = list(known.values())

        # A file that vanished and one with the same content that appeared is a move.
        for relative, (data, stat) in list(new.items()):
            row = next((r for r in missing if r["sha256"] == _digest(data) and r["version"]), None)
            if row is None:
                continue
            try:
                result = self.api.move(row["id"], row["version"], relative)
            except CortexError as e:
                if not isinstance(e, ConflictError) and e.status != 400:
                    raise
                continue  # send it as a new file and a delete instead
            missing.remove(row)
            del new[relative]
            self._remember(row["id"], relative, row["kind"], result["version"], row["sha256"], stat)
            self.log(f"moved {row['path']} -> {relative}")

        # Deletes go before creates, so a path can change between file and folder.
        for row in missing:
            if row["version"]:
                try:
                    self.api.delete(row["id"], row["version"])
                    self.log(f"deleted {row['path']}")
                except ConflictError:
                    self.log(f"{row['path']} changed on the server, so it comes back")
                except NotFoundError:
                    pass
            self._forget(row["id"])

        for row, data, stat in changed:
            self._send(row["path"], data, stat, row)
        for relative, (data, stat) in new.items():
            self._send(relative, data, stat, None)

    def _send(self, relative: str, data: bytes, stat: os.stat_result, row: Optional[sqlite3.Row]) -> None:
        sha256 = _digest(data)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        try:
            if row is not None and row["version"]:
                kind, version = row["kind"], row["version"]
                body = {"base_version": version, "client": platform.node()}
                if kind == "text":
                    if text is None:
                        raise CortexError("a text file must be UTF-8", status=400)
                    body["content"] = text
                else:
                    self.api.put_blob(self.library_id, sha256, data)
                    body["sha256"] = sha256
                try:
                    result = self.api.edit(row["id"], body)
                except (ConflictError, NotFoundError):
                    self._forget(row["id"])  # deleted on the server: our edit brings it back
                    self._send(relative, data, stat, None)
                    return
            else:
                result, kind = self._create(relative, data, sha256, text)
                version = 0
        except (AuthenticationError, ServerUnreachable):
            raise
        except CortexError as e:
            if e.status not in (400, 409, 413):
                raise
            self._problem(relative, e)  # this file only; the others still sync
            return

        if result["sha256"] == sha256 and not result.get("conflict"):
            self._remember(result["id"], relative, kind, result["version"], sha256, stat)
        else:
            # Merged or set aside as a conflicted copy: the server has our content, so
            # count ours as sent at the old version and let pull() bring in the result.
            self._remember(result["id"], relative, result["kind"], version, sha256)
        conflict = result.get("conflict")
        self.log(f"sent {relative}" + (f" (conflict: kept as {conflict['path']})" if conflict else ""))

    def _create(self, relative: str, data: bytes, sha256: str, text: Optional[str]) -> tuple:
        body = {"path": relative, "client": platform.node()}
        if text is not None:
            try:
                return self.api.create(self.library_id, {**body, "kind": "text", "content": text}), "text"
            except CortexError as e:
                if e.status != 400 or "not a text file" not in str(e):
                    raise
        self.api.put_blob(self.library_id, sha256, data)
        return self.api.create(self.library_id, {**body, "kind": "blob", "sha256": sha256}), "blob"

    # --- server changes to local files ---

    def pull(self) -> None:
        listing = self.api.files(self.library_id)
        ignored = ignore_rules(self.root)
        remote = {f["id"] for f in listing["files"]}

        for row in self.db.execute("SELECT * FROM files").fetchall():
            if row["id"] in remote or ignored(row["path"]):
                continue
            if self._hash(row["path"]) == row["sha256"]:
                self._remove(row["path"])
                self.log(f"removed {row['path']}")
            self._forget(row["id"])  # an edited file stays, and is sent as new

        complete = True
        for file in listing["files"]:
            if ignored(file["path"]):
                continue
            try:
                self._apply(file)
            except OSError as e:
                self._problem(file["path"], e)
                complete = False

        if complete:  # otherwise keep the old cursor, so it is tried again
            self.cursor = int(listing["cursor"])
            self.db.execute("UPDATE meta SET value = ? WHERE key = 'cursor'", (str(self.cursor),))

    def _row(self, file_id: str) -> Optional[sqlite3.Row]:
        return self.db.execute("SELECT * FROM files WHERE id = ?", (file_id,)).fetchone()

    def _apply(self, file: dict) -> None:
        relative = file["path"]
        row = self._row(file["id"])
        if row and row["path"] != relative:  # moved on the server
            old, target = self._path(row["path"]), self._path(relative)
            if not old.is_file() or (target.exists() and not os.path.samefile(old, target)):
                return  # moved or occupied here too: push() settles it first
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(old, target)
            self._prune(old.parent)
            self.db.execute("UPDATE files SET path = ? WHERE id = ?", (relative, file["id"]))
            row = self._row(file["id"])
        if row and row["version"] == file["version"]:
            return

        local = self._hash(relative)
        received = local != file["sha256"]
        if received:
            if row is None and self._path(relative).exists():
                return  # an untracked file is in the way: push() sends it first
            if row is not None and local != row["sha256"]:
                return  # unsent edit or delete here: push() goes first
            data = self._download(file)
            if self._hash(relative) != local:
                return  # edited while downloading
            self._write(relative, data)
        if file["kind"] == "text":
            base = self.root / STATE_DIR / "base" / file["id"]
            base.parent.mkdir(exist_ok=True)
            base.write_bytes(self._path(relative).read_bytes())
        self._remember(file["id"], relative, file["kind"], file["version"], file["sha256"],
                       self._path(relative).stat())
        if received:
            self.log(f"received {relative}")

    def _download(self, file: dict) -> bytes:
        if file["kind"] == "text":
            data = self.api.text(file["id"], file["version"]).encode("utf-8")
        else:
            data = self.api.blob(self.library_id, file["sha256"])
        if _digest(data) != file["sha256"]:
            raise CortexError(f"{file['path']}: the download does not match its checksum")
        return data

    def _write(self, relative: str, data: bytes) -> None:
        target = self._path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = self.root / STATE_DIR / "partial"
        partial.write_bytes(data)
        os.replace(partial, target)  # never a half-written file

    def _remove(self, relative: str) -> None:
        path = self._path(relative)
        path.unlink()
        self._prune(path.parent)

    def _prune(self, folder: Path) -> None:
        while folder != self.root:
            try:
                folder.rmdir()  # only succeeds when empty
            except OSError:
                return
            folder = folder.parent


class Lock:
    """Held by the one daemon of a folder; the operating system drops it if that dies."""

    def __init__(self, root: Path) -> None:
        self.path, self._file = root / STATE_DIR / "sync.lock", None

    def acquire(self) -> bool:
        handle = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._file = handle
        return True

    def release(self) -> None:
        if self._file:
            self._file.close()
            self._file = None


def run(root: Path, make_api: Callable[[], LibraryApi], log: Callable[[str], None],
        stop: Optional[threading.Event] = None,
        on_state: Callable[[str, str], None] = lambda state, detail: None) -> None:
    """Sync until ``stop`` is set: on local edits, server changes and every few minutes.

    ``on_state(state, detail)`` hears ``syncing``, ``idle``, ``offline`` or ``error``
    as each round starts and ends (for a status display)."""
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError as e:
        raise CortexError('syncing needs: pip install "cortexlayer[sync]"') from e

    stop = stop or threading.Event()
    wake, pulled = threading.Event(), threading.Event()
    edited = [0.0]

    class Edits(FileSystemEventHandler):
        def on_any_event(self, event) -> None:
            if event.event_type in ("opened", "closed_no_write"):
                return  # our own reads would wake us again
            if STATE_DIR not in Path(os.fsdecode(event.src_path)).parts:
                edited[0] = time.monotonic()
                wake.set()

    lock = Lock(root)
    if not lock.acquire():
        raise CortexError(f"{root} is already being synced")
    syncer = observer = None
    try:
        syncer = Syncer(root, make_api(), log)
        observer = Observer()
        observer.schedule(Edits(), str(root), recursive=True)
        observer.start()

        def listen() -> None:
            api = make_api()
            unreachable = False
            while not stop.is_set():
                since = syncer.cursor
                try:
                    changes = api.changes(syncer.library_id, since, 30)["changes"]
                    if unreachable:  # back online: a round sends what waited
                        unreachable = False
                        wake.set()
                    if not changes:
                        continue
                except CortexError as e:
                    if isinstance(e, ServerUnreachable) and not unreachable:
                        unreachable = True
                        on_state("offline", str(e))
                    if e.status != 410:
                        stop.wait(RETRY_SECONDS)
                        continue
                pulled.clear()
                wake.set()
                if syncer.cursor == since:
                    pulled.wait(RETRY_SECONDS)

        threading.Thread(target=listen, daemon=True).start()
        # Setting ``stop`` ends the wait below at once.
        threading.Thread(target=lambda: (stop.wait(), wake.set()), daemon=True).start()
        log(f"syncing {root}")
        while not stop.is_set():
            wake.clear()
            on_state("syncing", "")
            try:
                syncer.round()
                delay = SCAN_SECONDS
                on_state("idle", "")
            except (AuthenticationError, NotFoundError):
                raise  # a revoked key or lost access will not fix itself
            except ServerUnreachable as e:
                log(f"will retry: {e}")
                delay = RETRY_SECONDS
                on_state("offline", str(e))
            except (CortexError, OSError, sqlite3.Error) as e:
                log(f"will retry: {e}")
                delay = RETRY_SECONDS
                on_state("error", str(e))
            pulled.set()
            wake.wait(delay)
            # Let a burst of writes finish before reading half-written files.
            started = time.monotonic()
            while (time.monotonic() - edited[0] < QUIET_SECONDS
                   and time.monotonic() - started < MAX_BUSY_SECONDS):
                if stop.wait(0.1):
                    break
    finally:
        stop.set()
        if observer and observer.is_alive():
            observer.stop()
            observer.join()
        if syncer:
            syncer.close()
        lock.release()
