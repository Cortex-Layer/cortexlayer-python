"""Libraries that live only on this computer, and turning one into a synced library.

The desktop app makes them (cortexlayer-notes ``electron/local/``): an ordinary folder whose
``.cortex/local.json`` holds ``{"id", "name", "owner"}``; ``owner`` is the account it belongs
to. Nothing in one is sent anywhere until its owner turns on sync. Then :func:`publish` makes
the library on the server and writes ``state.db``, and from there it syncs like any other.
"""

from __future__ import annotations

import json
import os
import platform
import sqlite3
from pathlib import Path
from typing import List, Tuple

from ..errors import CortexError
from .api import LibraryApi
from .library import _SCHEMA, STATE_DIR

LOCAL_FILE = "local.json"
RULES_PATH = "AGENTS.md"
MAX_NAME_CHARS = 100


def local_libraries(root: Path, owner: str) -> List[Tuple[Path, dict]]:
    """``(folder, what local.json says)`` of ``owner``'s local libraries directly in ``root``."""
    found = []
    if not root.is_dir():
        return found
    for folder in sorted(root.iterdir()):
        state = folder / STATE_DIR
        if folder.is_symlink() or (state / "state.db").exists():
            continue
        try:
            about = json.loads((state / LOCAL_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(about, dict) and about.get("owner") == owner and isinstance(about.get("name"), str):
            found.append((folder, about))
    return found


def _save(folder: Path, about: dict) -> None:
    partial = folder / STATE_DIR / f"{LOCAL_FILE}.partial"
    partial.write_text(json.dumps(about), encoding="utf-8")
    os.replace(partial, folder / STATE_DIR / LOCAL_FILE)


def free_name(name: str, taken: set) -> str:
    """``name``, or told apart by this computer's name if the account has one called that."""
    tail, number = "", 1
    while True:
        candidate = name[:MAX_NAME_CHARS - len(tail)].rstrip() + tail
        if candidate.casefold() not in taken:
            return candidate
        computer = platform.node().split(".")[0][:40] or "this computer"
        tail = f" ({computer})" if number == 1 else f" ({computer} {number})"
        number += 1


def _made_before(api: LibraryApi, listed: list, name: str, here: set) -> dict | None:
    """The library an interrupted publish made: ours by name, on no folder here, still empty."""
    for item in listed:
        if item["name"] == name and item["id"] not in here:
            if all(f["path"] == RULES_PATH for f in api.files(item["id"])["files"]):
                return item
    return None


def publish(api: LibraryApi, folder: Path, about: dict, here: set) -> dict:
    """Make ``folder`` a library of the account and return it. ``here``: ids of the libraries
    already synced on this computer. The files are sent by the first sync round. Safe to
    repeat after any failure: the name is written down first, so a library that was made
    without us hearing back is found again instead of made twice."""
    listed = api.libraries()
    made = _made_before(api, listed, about["publishing"], here) if about.get("publishing") else None
    if made is None:
        name = free_name(about["name"], {item["name"].casefold() for item in listed})
        _save(folder, {**about, "publishing": name})
        made = api.create_library(name)

    # The server starts a library with its own AGENTS.md. Counting that as already synced
    # makes ours an ordinary edit of it, not a second file that clashes.
    listing = api.files(made["id"])
    state = folder / STATE_DIR
    (state / "base").mkdir(exist_ok=True)
    partial = state / "state.db.partial"
    partial.unlink(missing_ok=True)
    db = sqlite3.connect(partial)
    try:
        with db:
            db.executescript(_SCHEMA)
            db.executemany("INSERT INTO meta VALUES (?, ?)", [
                ("library_id", made["id"]), ("library_name", made["name"]),
                ("base_url", api.base_url), ("cursor", str(int(listing["cursor"])))])
            # Only files we have too: one missing here would look deleted, and be deleted there.
            db.executemany("INSERT INTO files VALUES (?, ?, ?, ?, ?, -1, -1)", [
                (f["id"], f["path"], f["kind"], f["version"], f["sha256"])
                for f in listing["files"] if (folder / f["path"]).is_file()])
    except sqlite3.Error as e:
        raise CortexError(f"cannot prepare {folder} for syncing: {e}") from e
    finally:
        db.close()
    os.replace(partial, state / "state.db")  # from here on it is a synced library
    (state / LOCAL_FILE).unlink(missing_ok=True)
    return made
