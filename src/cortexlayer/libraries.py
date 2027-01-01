"""``client.libraries``: list, search, read and write the files in your libraries.

An operation is a generator of requests (``_Op``) shared by the sync and async classes, which
differ only in how they send each one.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Generator, List, Optional
from urllib.parse import quote

from . import _markdown
from ._op import Op
from ._validate import need_int, need_str
from .errors import ConflictError, InvalidRequestError, NotFoundError
from .library_types import FileContent, HiveMind, Library, LibraryFile, LibraryHit, WriteResult

MAX_SEARCH_LIMIT = 50  # server: limit 1..50
Flow = Generator[Op, Any, Any]


def _path(kind: str, id: str, suffix: str = "") -> str:
    return f"/v1/{kind}/{quote(need_str(id, 'id'), safe='')}{suffix}"


def _op(method: str, path: str, parse: Callable[[Any], Any], **request: Any) -> Op:
    return Op(method, path, parse, retryable=method == "GET", library=True, **request)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str):  # an empty file is fine
        raise InvalidRequestError(f"{name} must be a string")
    return value


def _summarized(path: str, content: str, summary: Optional[str]) -> str:
    if summary is None:
        return content
    need_str(summary, "summary")
    if not _markdown.can_carry_summary(path):
        raise InvalidRequestError("only markdown files can have a summary (and not AGENTS.md)")
    return _markdown.with_summary(content, summary)


def hive_minds_op() -> Op:
    return Op("GET", "/v1/orgs", lambda d: [HiveMind.from_dict(o) for o in d["orgs"]], retryable=True)


def _list(project_id: Optional[str]) -> Flow:
    params = {} if project_id is None else {"project_id": need_str(project_id, "project_id")}
    return (yield _op("GET", "/v1/libraries",
                      lambda d: [Library.from_dict(x) for x in d["libraries"]], params=params))


def _files(library_id: str) -> Flow:
    return (yield _op("GET", _path("libraries", library_id, "/files"),
                      lambda d: [LibraryFile.from_dict(f) for f in d["files"]]))


def _find(library_id: str, path: str) -> Flow:
    wanted = need_str(path, "path").casefold()
    for file in (yield from _files(library_id)):
        if file.path.casefold() == wanted:
            return file
    raise NotFoundError(f"no file {path!r} in this library", status=404)


def _search(query: str, library_id: Optional[str], path_prefix: Optional[str],
            project_id: Optional[str], limit: int, expand_links: bool) -> Flow:
    params: Dict[str, Any] = {
        "q": need_str(query, "query"), "limit": need_int(limit, "limit", 1, MAX_SEARCH_LIMIT),
        "links": "1" if expand_links else "0"}
    if library_id is not None:
        params["library"] = need_str(library_id, "library_id")
    if path_prefix is not None:
        params["path_prefix"] = _text(path_prefix, "path_prefix")
    if project_id is not None:  # "" is a scope of its own: personal libraries only
        params["project_id"] = _text(project_id, "project_id")
    return (yield _op("GET", "/v1/libraries/search",
                      lambda d: [LibraryHit.from_dict(r) for r in d["results"]], params=params))


def _read(file_id: str, version: Optional[int]) -> Flow:
    params = {} if version is None else {"version": need_int(version, "version", 1)}
    return (yield _op("GET", _path("files", file_id), FileContent.from_dict, params=params))


def _create(library_id: str, path: str, content: str, summary: Optional[str]) -> Flow:
    need_str(path, "path")
    content = _summarized(path, _text(content, "content"), summary)
    return (yield _op("POST", _path("libraries", library_id, "/files"), WriteResult.from_dict,
                      json={"path": path, "kind": "text", "content": content}))


def _put(file_id: str, content: str, base_version: int) -> Op:
    return _op("PUT", _path("files", file_id), WriteResult.from_dict,
               json={"content": content, "base_version": base_version})


def _edit(file_id: str, content: str, base_version: int, summary: Optional[str]) -> Flow:
    _text(content, "content")
    need_int(base_version, "base_version", 1)
    if summary is not None:  # whether the file can carry one depends on its path
        content = _summarized((yield from _read(file_id, None)).path, content, summary)
    return (yield _put(file_id, content, base_version))


def _edit_section(file_id: str, heading: str, body: str, base_version: Optional[int],
                  summary: Optional[str]) -> Flow:
    need_str(heading, "heading")
    _text(body, "body")
    if base_version is not None:
        need_int(base_version, "base_version", 1)
    file = yield from _read(file_id, None)
    if file.content is None:
        raise InvalidRequestError(f"{file.path} is not a text file")
    if base_version not in (None, file.version):
        raise ConflictError(f"file is at version {file.version}: read it again")
    text = _markdown.replace_section(file.content, heading, body)
    return (yield _put(file_id, _summarized(file.path, text, summary), file.version))


class Libraries:
    """Library calls on a :class:`CortexClient`, reached as ``client.libraries``."""

    def __init__(self, call: Callable[[Op], Any]) -> None:
        self._call = call

    def _run(self, flow: Flow) -> Any:
        result = None
        try:
            while True:
                result = self._call(flow.send(result))
        except StopIteration as done:
            return done.value

    def list(self, *, project_id: Optional[str] = None) -> List[Library]:
        """Your personal libraries, or one hive mind's (``project_id`` from
        :meth:`CortexClient.hive_minds`)."""
        return self._run(_list(project_id))

    def files(self, library_id: str) -> List[LibraryFile]:
        """Every file in a library that your key may read, without the text."""
        return self._run(_files(library_id))

    def find(self, library_id: str, path: str) -> LibraryFile:
        """The file at ``path`` (ignoring case). Raises :class:`NotFoundError` if there is none.
        Fetches the library's file list, so keep the id if you need the file again."""
        return self._run(_find(library_id, path))

    def search(self, query: str, *, library_id: Optional[str] = None,
               path_prefix: Optional[str] = None, project_id: Optional[str] = None,
               limit: int = 10, expand_links: bool = True) -> List[LibraryHit]:
        """Sections of files that match by keywords or meaning, in every library you can reach.
        Narrow it with ``library_id``, ``path_prefix`` (a folder or file) or ``project_id``
        (a hive mind, or ``""`` for personal libraries only). ``expand_links`` adds a few files
        that name the same people, places or things."""
        return self._run(_search(query, library_id, path_prefix, project_id, limit, expand_links))

    def read(self, file_id: str, *, version: Optional[int] = None) -> FileContent:
        """A file with its text, as it is now or at an earlier ``version``."""
        return self._run(_read(file_id, version))

    def create(self, library_id: str, path: str, content: str, *,
               summary: Optional[str] = None) -> WriteResult:
        """Add a text file. If ``path`` already holds a different file, that file is not
        replaced: see :class:`WriteResult`. ``summary``, one sentence on what a markdown file
        covers, is saved in its frontmatter and shown by search."""
        return self._run(_create(library_id, path, content, summary))

    def edit(self, file_id: str, content: str, *, base_version: int,
             summary: Optional[str] = None) -> WriteResult:
        """Replace a file's text. ``base_version`` is the version you read: if the file changed
        since, :class:`WriteResult` says whether your edit was merged or kept as a copy."""
        return self._run(_edit(file_id, content, base_version, summary))

    def edit_section(self, file_id: str, heading: str, body: str, *,
                     base_version: Optional[int] = None, summary: Optional[str] = None) -> WriteResult:
        """Replace everything under one heading (given without # marks) of a markdown file,
        subsections included. Raises :class:`InvalidRequestError` if the heading is missing or
        repeated, and :class:`ConflictError` if you pass ``base_version`` and the file changed
        since. ``body`` does not include the heading."""
        return self._run(_edit_section(file_id, heading, body, base_version, summary))


class AsyncLibraries:
    """Asynchronous twin of :class:`Libraries` (same methods, ``await`` them)."""

    def __init__(self, call: Callable[[Op], Any]) -> None:
        self._call = call

    async def _run(self, flow: Flow) -> Any:
        result = None
        while True:
            try:
                op = flow.send(result)
            except StopIteration as done:
                return done.value
            result = await self._call(op)

    async def list(self, *, project_id: Optional[str] = None) -> List[Library]:
        return await self._run(_list(project_id))

    async def files(self, library_id: str) -> List[LibraryFile]:
        return await self._run(_files(library_id))

    async def find(self, library_id: str, path: str) -> LibraryFile:
        return await self._run(_find(library_id, path))

    async def search(self, query: str, *, library_id: Optional[str] = None,
                     path_prefix: Optional[str] = None, project_id: Optional[str] = None,
                     limit: int = 10, expand_links: bool = True) -> List[LibraryHit]:
        return await self._run(
            _search(query, library_id, path_prefix, project_id, limit, expand_links))

    async def read(self, file_id: str, *, version: Optional[int] = None) -> FileContent:
        return await self._run(_read(file_id, version))

    async def create(self, library_id: str, path: str, content: str, *,
                     summary: Optional[str] = None) -> WriteResult:
        return await self._run(_create(library_id, path, content, summary))

    async def edit(self, file_id: str, content: str, *, base_version: int,
                   summary: Optional[str] = None) -> WriteResult:
        return await self._run(_edit(file_id, content, base_version, summary))

    async def edit_section(self, file_id: str, heading: str, body: str, *,
                           base_version: Optional[int] = None,
                           summary: Optional[str] = None) -> WriteResult:
        return await self._run(_edit_section(file_id, heading, body, base_version, summary))
