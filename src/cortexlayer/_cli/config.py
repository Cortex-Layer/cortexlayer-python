"""Where ``cortex login`` keeps the server address and API key."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlsplit

from ..client import API_KEY_ENV, BASE_URL_ENV, DEFAULT_BASE_URL
from ..errors import CortexConfigError


def config_path() -> Path:
    if os.environ.get("CORTEX_CONFIG_DIR"):
        return Path(os.environ["CORTEX_CONFIG_DIR"]) / "config.json"
    if os.name == "nt":
        root = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    else:
        root = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(root) / "cortex" / "config.json"


def check_url(url: str) -> str:
    """The key is only ever sent over https, or to this machine."""
    parts = urlsplit(url)
    local = parts.hostname in ("localhost", "127.0.0.1", "::1")
    if not parts.hostname or not (parts.scheme == "https" or (parts.scheme == "http" and local)):
        raise CortexConfigError("the server address must start with https:// (http:// only for localhost)")
    return url.rstrip("/")


def save(base_url: str, api_key: str) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    if partial.exists():
        partial.unlink()
    # Created private, so the key is never readable by others, even briefly.
    handle = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        json.dump({"base_url": base_url, "api_key": api_key}, out)
    os.replace(partial, path)
    return path


def _saved() -> dict:
    try:
        return json.loads(config_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise CortexConfigError(f"cannot read {config_path()}: run `cortex login` again") from e


def load(base_url: Optional[str] = None) -> Tuple[str, str]:
    """``(base_url, api_key)``: arguments and environment first, then the saved login."""
    saved = _saved()
    url = check_url(base_url or os.environ.get(BASE_URL_ENV) or saved.get("base_url") or DEFAULT_BASE_URL)
    key = os.environ.get(API_KEY_ENV)
    if not key and saved.get("base_url") == url:  # never send a saved key to another server
        key = saved.get("api_key")
    if not key:
        raise CortexConfigError(f"not logged in to {url}: run `cortex login` or set {API_KEY_ENV}")
    return url, key.strip()
