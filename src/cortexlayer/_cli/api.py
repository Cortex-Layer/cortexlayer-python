"""The library endpoints the command line needs."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional
from urllib.parse import quote

import httpx

from .._version import __version__
from ..errors import AuthenticationError, ConflictError, ConnectionError, CortexError, NotFoundError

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
        return self._send("GET", path, params={k: v for k, v in params.items() if v is not None})

    def _send(self, method: str, path: str, **request: Any) -> httpx.Response:
        # Every library write is safe to repeat, so a 429 is simply waited out.
        for _ in range(MAX_RATE_LIMIT_WAITS):
            try:
                response = self._http.request(method, path, **request)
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
        if status in (200, 201):
            return response
        if status == 401:
            raise AuthenticationError("the server rejected the API key", status=401)
        try:
            detail = response.json()["error"]
        except (ValueError, KeyError, TypeError):
            detail = response.reason_phrase
        if status == 404:
            raise NotFoundError(detail, status=404)
        if status == 409:
            raise ConflictError(detail)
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

    def create_library(self, name: str, project_id: Optional[str] = None) -> dict:
        """A new library (``{id, name, project_id}``). Names need not be unique."""
        try:
            return self._send("POST", "/v1/libraries", json={"name": name, "project_id": project_id}).json()
        except NotFoundError as e:
            raise CortexError(f"{self.base_url} does not have libraries turned on", status=404) from e

    def orgs(self) -> list:
        """The hive minds the account belongs to: ``[{org_id, name, ...}]``."""
        return self._json("/v1/orgs")["orgs"]

    def files(self, library_id: str) -> dict:
        return self._json(f"/v1/libraries/{quote(library_id, safe='')}/files")

    def text(self, file_id: str, version: int) -> str:
        return self._json(f"/v1/files/{quote(file_id, safe='')}", version=version)["content"]

    def blob(self, library_id: str, sha256: str) -> bytes:
        return self._get(f"/v1/libraries/{quote(library_id, safe='')}/blobs/{quote(sha256, safe='')}").content

    def changes(self, library_id: str, since: int, wait: float) -> dict:
        return self._json(f"/v1/libraries/{quote(library_id, safe='')}/changes", since=since, wait=wait)

    def put_blob(self, library_id: str, sha256: str, data: bytes) -> None:
        self._send("PUT", f"/v1/libraries/{quote(library_id, safe='')}/blobs/{sha256}", content=data)

    def create(self, library_id: str, body: dict) -> dict:
        return self._send("POST", f"/v1/libraries/{quote(library_id, safe='')}/files", json=body).json()

    def edit(self, file_id: str, body: dict) -> dict:
        return self._send("PUT", f"/v1/files/{quote(file_id, safe='')}", json=body).json()

    def move(self, file_id: str, base_version: int, path: str) -> dict:
        return self._send("PATCH", f"/v1/files/{quote(file_id, safe='')}",
                          json={"path": path, "base_version": base_version}).json()

    def delete(self, file_id: str, base_version: int) -> None:
        self._send("DELETE", f"/v1/files/{quote(file_id, safe='')}", params={"base_version": base_version})

    def close(self) -> None:
        self._http.close()
