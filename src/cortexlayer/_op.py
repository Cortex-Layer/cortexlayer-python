"""The request type shared by the client and ``client.libraries``."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional


class Op:
    """One prepared request: what to send and how to read the answer."""

    __slots__ = ("method", "path", "params", "json", "parse", "retryable", "write", "library")

    def __init__(
        self,
        method: str,
        path: str,
        parse: Callable[[Any], Any],
        *,
        params: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        retryable: bool = False,
        write: bool = False,
        library: bool = False,
    ) -> None:
        self.method = method
        self.path = path
        self.parse = parse
        self.params = params
        self.json = json
        # Only safe, side-effect-free calls are retried on transport errors and
        # 502/503/504: a retried write could apply twice.
        self.retryable = retryable
        self.write = write
        self.library = library
