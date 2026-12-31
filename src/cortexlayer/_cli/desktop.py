"""``cortex desktop``: keep every library the account can reach in one folder.

What the desktop app runs (bundled, so users never install Python). Each library
the account can reach, private or in a hive mind, gets a folder directly inside
the root (``~/cortexlayer/Research``, ``~/cortexlayer/Notes``...) and its own
:func:`sync.run` thread. The list is checked again every minute, so new libraries
and hive minds appear without a restart.

The credential comes from ``CORTEX_API_KEY`` (never an argument). Progress goes to
stdout as one JSON object per line::

    {"type": "status", "state": "idle", "libraries": [{"id", "name", "hive_mind",
     "folder", "state", "detail"}]}
    {"type": "log", "message": "..."}

``state`` is ``starting``, ``syncing``, ``idle``, ``offline``, ``error`` or
``signed_out``. The process ends when stdin closes or reads ``quit``, and with
exit code 3 when the server refuses the credential. Nothing in the folder is ever
deleted because access ended: that library simply stops syncing.

With ``--local-owner <user id>``, libraries that account kept only on this computer (see
:mod:`local`) are uploaded first and then sync like the rest.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import threading
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..errors import AuthenticationError, CortexError, NotFoundError
from ..errors import ConnectionError as ServerUnreachable
from . import library, local, sync
from .api import LibraryApi

DISCOVER_SECONDS = 60.0
SIGNED_OUT_EXIT = 3

_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_NAMES = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE)


def folder_name(name: str) -> str:
    """A library name as a folder name that works on Linux, Mac and Windows."""
    cleaned = _UNSAFE.sub("-", unicodedata.normalize("NFC", name)).strip().rstrip(". ")
    if not cleaned or cleaned.startswith(".") or _WINDOWS_NAMES.match(cleaned):
        cleaned = f"library {cleaned.lstrip('.')}".strip()
    return cleaned[:100]


def _key(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()  # Mac and Windows ignore case


def cloned(root: Path) -> Dict[str, Path]:
    """Library id -> folder, for the libraries already inside ``root``."""
    found: Dict[str, Path] = {}
    if not root.is_dir():
        return found
    for folder in sorted(root.iterdir()):
        state = folder / library.STATE_DIR / "state.db"
        if folder.is_symlink() or not state.is_file():
            continue
        try:
            db = sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)
            try:
                meta = dict(db.execute("SELECT key, value FROM meta"))
            finally:
                db.close()
        except sqlite3.Error:
            continue
        found.setdefault(meta.get("library_id", ""), folder)
    found.pop("", None)
    return found


def choose_folder(root: Path, item: dict, taken: set) -> Path:
    """A new library's folder: its name, then told apart by owner, then numbered."""
    base = folder_name(item["name"])
    owner = folder_name(item["hive_mind"]) if item.get("hive_mind") else "personal"
    candidates = [base, f"{base} ({owner})"]
    base = candidates[-1]
    candidates += [f"{base} {n}" for n in range(2, 1000)]
    for name in candidates:
        if _key(name) not in taken and not (root / name).exists():
            return root / name
    raise CortexError(f"no free folder name for {item['name']!r}")


class Desktop:
    def __init__(self, root: Path, make_api: Callable[[], LibraryApi],
                 emit: Callable[[dict], None], local_owner: Optional[str] = None) -> None:
        self.root, self.make_api, self.emit = root, make_api, emit
        self.local_owner = local_owner
        self.stop = threading.Event()
        self.signed_out = threading.Event()
        self.lock = threading.Lock()
        self.libraries: Dict[str, dict] = {}  # id -> what the status shows
        self.threads: Dict[str, threading.Thread] = {}
        self.stops: Dict[str, threading.Event] = {}
        self.reachable: Optional[bool] = None  # not asked yet

    # --- status ---

    def _set(self, library_id: str, state: str, detail: str = "") -> None:
        with self.lock:
            entry = self.libraries.get(library_id)
            if entry is None or (entry["state"], entry["detail"]) == (state, detail):
                return
            entry["state"], entry["detail"] = state, detail
            if state == "idle":
                self.reachable = True  # a round just reached the server
        self.report()

    def overall(self) -> str:
        if self.signed_out.is_set():
            return "signed_out"
        states = {entry["state"] for entry in self.libraries.values()}
        if self.reachable is None:
            return "starting"
        if not self.reachable or "offline" in states:
            return "offline"
        for state in ("syncing", "starting", "error"):
            if state in states:
                return state
        return "idle"

    def report(self) -> None:
        with self.lock:
            listed = [dict(entry, folder=str(entry["folder"])) for entry in self.libraries.values()]
            state = self.overall()
        listed.sort(key=lambda e: (e["hive_mind"] or "", e["name"].casefold()))
        self.emit({"type": "status", "state": state, "root": str(self.root), "libraries": listed})

    def log(self, message: str) -> None:
        self.emit({"type": "log", "message": message})

    # --- which libraries ---

    def reachable_libraries(self, api: LibraryApi) -> List[dict]:
        """Every library the account can reach: its own, then each hive mind's."""
        found = [dict(item, hive_mind=None) for item in api.libraries()]
        for org in api.orgs():
            try:
                listed = api.libraries(org["org_id"])
            except NotFoundError:
                continue  # left the hive mind a moment ago
            found += [dict(item, hive_mind=org["name"]) for item in listed]
        return found

    def publish_local(self, api: LibraryApi) -> None:
        """Upload the libraries kept only on this computer. One that fails is tried again at
        the next discovery; until then it stays as it is."""
        if not self.local_owner:
            return
        for folder, about in local.local_libraries(self.root, self.local_owner):
            if self.stop.is_set():
                return
            try:
                made = local.publish(api, folder, about, set(cloned(self.root)))
                self.log(f"uploading {folder} as {made['name']}")
            except (AuthenticationError, ServerUnreachable):
                raise
            except (CortexError, OSError) as e:
                self.log(f"cannot upload {folder}: {e}")

    def discover(self) -> None:
        api = self.make_api()
        try:
            self.publish_local(api)
            wanted = self.reachable_libraries(api)
            self.reachable = True
        except AuthenticationError:
            raise
        except CortexError as e:
            if self.reachable:
                self.log(f"cannot list libraries: {e}")
            self.reachable = False
            wanted = None
        try:
            here = cloned(self.root)
            if wanted is None:
                # Offline: keep syncing what is already here; it catches up later.
                for library_id, folder in here.items():
                    self._start(library_id, {"name": folder.name, "hive_mind": None}, folder)
                return
            ids = {item["id"] for item in wanted}
            for library_id in list(self.threads):
                if library_id not in ids:
                    self._end(library_id, "no access")
            taken = {_key(p.name) for p in here.values()}
            for item in wanted:
                if self.stop.is_set():
                    return
                folder = here.get(item["id"])
                if folder is None:
                    folder = self._clone(api, item, taken)
                    if folder is None:
                        continue
                    taken.add(_key(folder.name))
                self._start(item["id"], item, folder)
        finally:
            api.close()
            self.report()

    def _clone(self, api: LibraryApi, item: dict, taken: set) -> Optional[Path]:
        try:
            folder = choose_folder(self.root, item, taken)
            self.root.mkdir(parents=True, exist_ok=True)
            _, count = library.clone(api, item["id"], folder, item.get("project_id"))
            self.log(f"downloaded {item['name']} into {folder} ({count} files)")
            return folder
        except AuthenticationError:
            raise
        except CortexError as e:
            self.log(f"cannot download {item['name']}: {e}")
            return None

    # --- one thread per library ---

    def _start(self, library_id: str, item: dict, folder: Path) -> None:
        with self.lock:
            entry = self.libraries.get(library_id)
            if entry is None:
                entry = self.libraries[library_id] = {
                    "id": library_id, "state": "starting", "detail": ""}
            entry.update(name=item["name"], hive_mind=item.get("hive_mind"), folder=folder)
            running = self.threads.get(library_id)
            if running is not None and running.is_alive():
                return
            stop = self.stops[library_id] = threading.Event()
            thread = threading.Thread(target=self._sync, args=(library_id, folder, stop), daemon=True)
            self.threads[library_id] = thread
        thread.start()

    def _end(self, library_id: str, why: str) -> None:
        with self.lock:
            self.threads.pop(library_id, None)
            stop = self.stops.pop(library_id, None)
            entry = self.libraries.pop(library_id, None)
        if stop:
            stop.set()
        if entry:
            self.log(f"stopped syncing {entry['name']}: {why}; its folder is kept")

    def finish(self) -> None:
        self.stop.set()
        with self.lock:
            stops = list(self.stops.values())
        for stop in stops:
            stop.set()

    def _sync(self, library_id: str, folder: Path, stop: threading.Event) -> None:
        if self.stop.is_set():
            return
        try:
            sync.run(folder, self.make_api, self.log, stop,
                     lambda state, detail: self._set(library_id, state, detail))
        except AuthenticationError:
            self.signed_out.set()
            self.finish()
        except NotFoundError:
            self._end(library_id, "no access")
        except CortexError as e:  # for example another `cortex sync` holds the folder
            self._set(library_id, "error", str(e))
            with self.lock:
                self.threads.pop(library_id, None)  # tried again at the next discovery
        except Exception as e:  # noqa: BLE001 — one library must not take the others down
            self._set(library_id, "error", f"{type(e).__name__}: {e}")
            with self.lock:
                self.threads.pop(library_id, None)

    def run(self) -> int:
        self.root.mkdir(parents=True, exist_ok=True)
        self.report()
        while not self.stop.is_set():
            try:
                self.discover()
            except AuthenticationError:
                self.signed_out.set()
                break
            self.stop.wait(DISCOVER_SECONDS)
        self.finish()
        for thread in list(self.threads.values()):
            thread.join(10)
        if self.signed_out.is_set():
            self.report()
            return SIGNED_OUT_EXIT
        return 0


def _write_line(lock: threading.Lock, message: dict) -> None:
    with lock:
        try:
            sys.stdout.write(json.dumps(message) + "\n")
            sys.stdout.flush()
        except (OSError, ValueError):
            pass  # the app went away; stdin closing ends us


def main(root: Path, url: str, key: str, local_owner: Optional[str] = None) -> int:
    out = threading.Lock()
    desktop = Desktop(root, lambda: LibraryApi(url, key, notify=desktop.log),
                      lambda message: _write_line(out, message), local_owner)

    def control() -> None:
        for line in sys.stdin:
            if line.strip() == "quit":
                break
        desktop.finish()  # also when the app dies and stdin closes

    threading.Thread(target=control, daemon=True).start()
    try:
        return desktop.run()
    except ServerUnreachable:
        return 1
