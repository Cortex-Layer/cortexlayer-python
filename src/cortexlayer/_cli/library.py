"""A local copy of a library: the files, and ``.cortex/`` recording what was synced.

``.cortex/state.db`` holds one row per file and the change cursor;
``.cortex/base/<file id>`` is the last synced text, for merging later.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
import tempfile
from fnmatch import fnmatch
from pathlib import Path
from typing import Callable, Optional

from ..errors import CortexError, NotFoundError
from .api import LibraryApi

STATE_DIR = ".cortex"
SKIPPED_FOLDERS = frozenset({STATE_DIR, ".obsidian"})
_ID = re.compile(r"^[0-9a-f]{32}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CONFLICT = re.compile(r" \(conflict(, [^/]*)?, \d{4}-\d{2}-\d{2}(, \d+)?\)(\.[^./]*)?$")

_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE files (
    id TEXT PRIMARY KEY, path TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, version INTEGER NOT NULL,
    sha256 TEXT NOT NULL, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL);
"""


def _safe_parts(path: str) -> list:
    """The server checks paths too, but nothing it sends may escape the folder."""
    parts = path.split("/")
    for part in parts:
        if part in ("", ".", "..") or part.casefold() in SKIPPED_FOLDERS or any(c in part for c in '\\:\0'):
            raise CortexError(f"the server sent an unsafe path: {path!r}")
    return parts


def resolve(api: LibraryApi, wanted: str, project_id: Optional[str] = None) -> dict:
    """A library by name (private, or in ``project_id``'s hive mind) or by id."""
    listed = api.libraries(project_id)
    matches = [x for x in listed if x["id"] == wanted] or [
        x for x in listed if x["name"].casefold() == wanted.casefold()]
    if len(matches) > 1:
        ids = ", ".join(x["id"] for x in matches)
        raise CortexError(f"more than one library is named {wanted!r}; use an id: {ids}")
    if matches:
        return matches[0]
    if _ID.match(wanted):  # a hive mind's library: the id alone is enough
        return {"id": wanted, "name": wanted}
    names = ", ".join(sorted(x["name"] for x in listed)) or "none"
    hint = "" if project_id else " For a hive mind's library, add --project <hive mind id> or use the library id."
    raise NotFoundError(f"no library named {wanted!r} (found: {names}).{hint}")


def clone(api: LibraryApi, wanted: str, target: Path, project_id: Optional[str] = None,
          progress: Callable[[int, int], None] = lambda done, total: None) -> tuple:
    """``(library, file count)``. All or nothing: a failed clone leaves ``target`` as it was."""
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise CortexError(f"{target} already exists and is not an empty folder")
    library = resolve(api, wanted, project_id)
    try:
        listing = api.files(library["id"])
    except NotFoundError as e:
        raise NotFoundError(f"no library {wanted!r}, or you do not have access to it", status=404) from e

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".cortex-clone-", dir=target.parent))
    try:
        base = staging / STATE_DIR / "base"
        base.mkdir(parents=True)
        rows = []
        for number, file in enumerate(listing["files"], 1):
            if not _ID.match(file["id"]) or not _SHA256.match(file["sha256"]):
                raise CortexError("the server sent a malformed file entry")
            local = staging.joinpath(*_safe_parts(file["path"]))
            if file["kind"] == "text":
                data = api.text(file["id"], file["version"]).encode("utf-8")
            else:
                data = api.blob(library["id"], file["sha256"])
            if hashlib.sha256(data).hexdigest() != file["sha256"]:
                raise CortexError(f"{file['path']}: the download does not match its checksum")
            local.parent.mkdir(parents=True, exist_ok=True)
            with open(local, "xb") as out:  # never overwrite: two names may be one on this disk
                out.write(data)
            if file["kind"] == "text":
                (base / file["id"]).write_bytes(data)
            rows.append((file["id"], file["path"], file["kind"], file["version"], file["sha256"],
                         len(data), local.stat().st_mtime_ns))
            progress(number, len(listing["files"]))

        db = sqlite3.connect(staging / STATE_DIR / "state.db")
        try:
            with db:
                db.executescript(_SCHEMA)
                db.executemany("INSERT INTO meta VALUES (?, ?)", [
                    ("library_id", library["id"]), ("library_name", library["name"]),
                    ("base_url", api.base_url), ("cursor", str(int(listing["cursor"])))])
                db.executemany("INSERT INTO files VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        finally:
            db.close()

        target.mkdir(exist_ok=True)
        # .cortex goes last: only a complete copy looks like a clone.
        for entry in sorted(staging.iterdir(), key=lambda p: p.name == STATE_DIR):
            os.rename(entry, target / entry.name)
    except OSError as e:
        raise CortexError(f"cannot write the library: {e}") from e
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return library, len(rows)


def find_root(start: Path) -> Path:
    for folder in (start.resolve(), *start.resolve().parents):
        if (folder / STATE_DIR / "state.db").is_file():
            return folder
    raise CortexError(f"{start} is not inside a cloned library")


# Editor and operating system droppings; .cortexignore can re-include with "!".
DEFAULT_IGNORES = ("*.swp", "*.swx", "*~", ".#*", ".DS_Store", "Thumbs.db", "desktop.ini")


def ignore_rules(root: Path) -> Callable[[str], bool]:
    """Says whether a relative path is left out of syncing."""
    try:
        own = (root / ".cortexignore").read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        own = []
    try:
        import pathspec
    except ImportError as e:
        if own:  # guessing could upload files that were meant to stay on this machine
            raise CortexError('reading .cortexignore needs: pip install "cortexlayer[sync]"') from e
        return lambda path: any(fnmatch(path.rsplit("/", 1)[-1], p) for p in DEFAULT_IGNORES)
    spec = pathspec.GitIgnoreSpec.from_lines([*DEFAULT_IGNORES, *own])

    def ignored(path: str) -> bool:
        return any(p.casefold() in SKIPPED_FOLDERS for p in path.split("/")) or spec.match_file(path)

    return ignored


def _unreadable(error: OSError) -> None:
    # A folder that cannot be listed must not look like its files were deleted.
    raise CortexError(f"cannot read {error.filename}: {error.strerror}")


def local_files(root: Path, ignored: Callable[[str], bool]):
    """``(relative path with /, absolute path)`` of everything that would sync."""
    for folder, folders, names in os.walk(root, onerror=_unreadable):
        folders[:] = [d for d in folders if d.casefold() not in SKIPPED_FOLDERS]
        for name in names:
            path = Path(folder) / name
            relative = path.relative_to(root).as_posix()
            if not ignored(relative) and not path.is_symlink() and path.is_file():
                yield relative, path


def status(start: Path) -> dict:
    """Compares the folder with what was last synced. Reads only; no network."""
    root = find_root(start)
    db = sqlite3.connect((root / STATE_DIR / "state.db").as_uri() + "?mode=ro", uri=True)
    try:
        meta = dict(db.execute("SELECT key, value FROM meta"))
        known = {row[0]: row[1:] for row in db.execute("SELECT path, sha256, size, mtime_ns FROM files")}
    finally:
        db.close()

    new, modified, conflicts = [], [], []
    ignored = ignore_rules(root)
    known = {path: row for path, row in known.items() if not ignored(path)}
    for relative, path in local_files(root, ignored):
        if _CONFLICT.search(relative):
            conflicts.append(relative)
        if relative not in known:
            new.append(relative)
            continue
        sha256, size, mtime_ns = known.pop(relative)
        info = path.stat()
        if (info.st_size, info.st_mtime_ns) != (size, mtime_ns):
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
                modified.append(relative)
    return {
        "root": str(root), "library": meta["library_name"], "library_id": meta["library_id"],
        "server": meta["base_url"], "cursor": int(meta["cursor"]), "new": sorted(new),
        "modified": sorted(modified), "deleted": sorted(known), "conflicts": sorted(conflicts),
    }
