"""``cortex``: log in, clone a library, see what has changed."""

from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from ..client import API_KEY_ENV, BASE_URL_ENV, DEFAULT_BASE_URL
from ..errors import CortexError
from . import config, desktop, library, sync
from .api import LibraryApi


def _say(message: str) -> None:
    print(message, file=sys.stderr)


def _login(args: argparse.Namespace) -> None:
    url = config.check_url(args.url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL)
    # Asked for or piped in, never an argument: arguments end up in shell history.
    if sys.stdin.isatty():
        key = getpass.getpass("API key (cortexlayer.net, under Keys): ").strip()
    else:
        key = sys.stdin.readline().strip()
    if not key or not key.isascii() or any(c.isspace() for c in key):
        raise CortexError("that is not an API key")
    api = LibraryApi(url, key, notify=_say)
    try:
        api.libraries()  # checks the key before saving it
    finally:
        api.close()
    print(f"Logged in to {url}. Key saved in {config.save(url, key)}")


def _clone(args: argparse.Namespace) -> None:
    url, key = config.load(args.url)
    api = LibraryApi(url, key, notify=_say)
    target = Path(args.directory or args.library).expanduser()

    def progress(done: int, total: int) -> None:
        if done == total or done % 25 == 0:
            _say(f"{done}/{total} files")

    try:
        found, count = library.clone(api, args.library, target, args.project, progress)
    finally:
        api.close()
    print(f"Cloned {found['name']!r} into {target} ({count} files)")


def _hive_mind(api: LibraryApi, wanted: Optional[str]) -> Optional[str]:
    """A hive mind's id, from its id or its name (as `cortex library create --hive-mind`)."""
    if not wanted:
        return None
    hives = api.orgs()
    matches = [h for h in hives if h["org_id"] == wanted] or [
        h for h in hives if h["name"].casefold() == wanted.casefold()]
    if len(matches) > 1:
        ids = ", ".join(h["org_id"] for h in matches)
        raise CortexError(f"more than one hive mind is named {wanted!r}; use an id: {ids}")
    if not matches:
        names = ", ".join(sorted(h["name"] for h in hives)) or "none"
        raise CortexError(f"you are not in a hive mind named {wanted!r} (found: {names})")
    return matches[0]["org_id"]


def _free_folder(name: str) -> Path:
    """The default --clone folder: the library's name, numbered when that is taken here."""
    base = desktop.folder_name(name)
    for candidate in [base] + [f"{base} {n}" for n in range(2, 1000)]:
        target = Path(candidate)
        if not target.exists() or (target.is_dir() and not any(target.iterdir())):
            return target
    raise CortexError(f"no free folder name for {name!r} here")


def _create(args: argparse.Namespace) -> None:
    url, key = config.load(args.url)
    # An explicit folder is checked first, so a library is never made that then cannot be cloned.
    target = Path(args.clone).expanduser() if args.clone else None
    if target is not None and target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise CortexError(f"{target} already exists and is not an empty folder")
    api = LibraryApi(url, key, notify=_say)
    try:
        project_id = _hive_mind(api, args.hive_mind)
        made = api.create_library(args.name, project_id)
        print(made["id"])
        if args.clone is None:
            return
        target = target or _free_folder(made["name"])
        _, count = library.clone(api, made["id"], target, project_id)
        _say(f"Cloned {made['name']!r} into {target} ({count} files)")
    finally:
        api.close()


def _library_list(args: argparse.Namespace) -> None:
    url, key = config.load(args.url)
    api = LibraryApi(url, key, notify=_say)
    try:
        for item in api.libraries(args.project):
            print(f"{item['id']}  {item['name']}")
    finally:
        api.close()


def _status(args: argparse.Namespace) -> None:
    result = library.status(Path(args.directory).expanduser())
    print(f"Library: {result['library']} ({result['server']})")
    print(f"Folder:  {result['root']}")
    print(f"Cursor:  {result['cursor']}")
    pending = [(label, p) for label in ("new", "modified", "deleted") for p in result[label]]
    print(f"Pending uploads: {len(pending)}")
    for label, path in pending:
        print(f"  {label:<9} {path}")
    print(f"Conflicts: {len(result['conflicts'])}")
    for path in result["conflicts"]:
        print(f"  {path}")


def _log(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, file=sys.stderr, flush=True)


def _sync(args: argparse.Namespace) -> None:
    root = library.find_root(Path(args.directory).expanduser())
    # Only ever the server this folder was cloned from.
    url, key = config.load(library.status(root)["server"])

    def make_api() -> LibraryApi:
        return LibraryApi(url, key, notify=_log)

    if not (args.ensure or args.once):
        sync.run(root, make_api, _log)
        return
    lock = sync.Lock(root)
    if not lock.acquire():
        if args.ensure:
            return  # already running
        raise CortexError(f"{root} is already being synced")
    if args.ensure:
        lock.release()
        _start_in_background(root)
        return
    try:
        syncer = sync.Syncer(root, make_api(), _log)
        try:
            syncer.round()
            syncer.round()  # settle merges and conflicted copies from the first
        finally:
            syncer.close()
    finally:
        lock.release()


def _desktop(args: argparse.Namespace) -> None:
    # Only from the environment: the desktop app passes its credential there.
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise CortexError(f"cortex desktop needs {API_KEY_ENV}")
    url = config.check_url(args.url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL)
    raise SystemExit(desktop.main(Path(args.root).expanduser(), url, key, args.local_owner))


def _start_in_background(root: Path) -> None:
    log = root / library.STATE_DIR / "sync.log"
    if log.exists() and log.stat().st_size > 1_000_000:
        log.unlink()
    options: dict = {}
    if os.name == "nt":
        options["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    with open(log, "ab") as out:
        subprocess.Popen([sys.executable, "-m", "cortexlayer._cli.main", "sync", str(root)],
                         stdin=subprocess.DEVNULL, stdout=out, stderr=out, **options)
    _say(f"sync started in the background (log: {log})")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="cortex", description="Cortex libraries from the command line.")
    commands = root.add_subparsers(dest="command", required=True)

    login = commands.add_parser("login", help="save your API key")
    login.add_argument("--url", help=f"server address (default {DEFAULT_BASE_URL})")
    login.set_defaults(run=_login)

    libraries = commands.add_parser("library", help="work with libraries").add_subparsers(
        dest="action", required=True)
    listing = libraries.add_parser("list", help="list libraries")
    listing.set_defaults(run=_library_list)
    clone = libraries.add_parser("clone", help="make a local copy")
    clone.add_argument("library", help="library name or id")
    clone.add_argument("directory", nargs="?", help="folder to create (default: the library's name or id)")
    clone.set_defaults(run=_clone)
    for sub in (listing, clone):
        sub.add_argument("--project", help="hive mind id (default: your private libraries)")
        sub.add_argument("--url", help="server address")
    create = libraries.add_parser("create", help="make a new library and print its id")
    create.add_argument("name", help="any name; it need not be unique")
    create.add_argument("--hive-mind", "--project", dest="hive_mind",
                        help="hive mind id or name (default: a private library)")
    create.add_argument("--clone", nargs="?", const="", metavar="PATH",
                        help="also clone it, into PATH or a new folder named after it")
    create.add_argument("--url", help="server address")
    create.set_defaults(run=_create)

    syncing = commands.add_parser("sync", help="keep a cloned library in step with the server")
    syncing.add_argument("directory", nargs="?", default=".")
    mode = syncing.add_mutually_exclusive_group()
    mode.add_argument("--ensure", action="store_true", help="start in the background unless already running")
    mode.add_argument("--once", action="store_true", help="sync now and exit")
    syncing.set_defaults(run=_sync)

    everything = commands.add_parser(
        "desktop", help="sync every library you can reach into one folder (used by the desktop app)")
    everything.add_argument("root", nargs="?", default=str(Path.home() / "cortexlayer"))
    everything.add_argument("--url", help="server address")
    everything.add_argument("--local-owner", metavar="USER_ID",
                            help="also upload the libraries this account kept only on this computer")
    everything.set_defaults(run=_desktop)

    state = commands.add_parser("status", help="what changed in a cloned library")
    state.add_argument("directory", nargs="?", default=".")
    state.set_defaults(run=_status)
    return root


def main(argv: Optional[List[str]] = None) -> int:
    args = parser().parse_args(argv)
    try:
        args.run(args)
    except CortexError as e:
        _say(f"cortex: {e}")
        return 1
    except KeyboardInterrupt:
        _say("cortex: interrupted")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
