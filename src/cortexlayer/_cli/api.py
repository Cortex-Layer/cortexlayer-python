"""The library endpoints the command line needs."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional
from urllib.parse import quote

import httpx

from .._version import __version__
from ..errors import AuthenticationError, ConnectionError, CortexError, NotFoundError

MAX_RATE_LIMIT_WAITS = 20


class LibraryApi:
    def __init__(self, base_url: str, api_key: str, *, transport: Optional[httpx.BaseTransport] = None,
                 notify: Callable[[str], None] = lambda message: None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.base_url = base_url
        self._notify, self._sleep = notify, sleep
        self._http = httpx.Client(
            base_url=base_url, transport=transport, timeout=60.0,
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": f"cortexlayer-python/{__version__}"})

    def _get(self, path: str, **params: Any) -> httpx.Response:
        for _ in range(MAX_RATE_LIMIT_WAITS):
            try:
                response = self._http.get(path, params={k: v for k, v in params.items() if v is not None})
            except httpx.HTTPError as e:
                raise ConnectionError(f"cannot reach {self.base_url}: {e}") from e
            if response.status_code != 429:
                break
            try:
                wait = min(float(response.headers.get("retry-after", 5)), 60.0)
            except ValueError:
                wait = 5.0
            self._notify(f"server rate limit: waiting {wait:.0f}s")
            self._sleep(wait)
        status = response.status_code
        if status == 200:
            return response
        if status == 401:
            raise AuthenticationError("the server rejected the API key", status=401)
        try:
            detail = response.json()["error"]
        except (ValueError, KeyError, TypeError):
            detail = response.reason_phrase
        if status == 404:
            raise NotFoundError(detail, status=404)
        raise CortexError(f"server answered {status}: {detail}", status=status)

    def _json(self, path: str, **params: Any) -> Any:
        try:
            return self._get(path, **params).json()
        except ValueError as e:
            raise CortexError("the server sent something that is not JSON") from e

    def libraries(self, project_id: Optional[str] = None) -> list:
        try:
            return self._json("/v1/libraries", project_id=project_id)["libraries"]
        except NotFoundError as e:
            raise CortexError(f"{self.base_url} does not have libraries turned on", status=404) from e

    def files(self, library_id: str) -> dict:
        return self._json(f"/v1/libraries/{quote(library_id, safe='')}/files")

    def text(self, file_id: str, version: int) -> str:
        return self._json(f"/v1/files/{quote(file_id, safe='')}", version=version)["content"]

    def blob(self, library_id: str, sha256: str) -> bytes:
        return self._get(f"/v1/libraries/{quote(library_id, safe='')}/blobs/{quote(sha256, safe='')}").content

    def close(self) -> None:
        self._http.close()
