"""Result types for libraries. Like :mod:`cortexlayer.types`: plain frozen dataclasses that
ignore fields they do not know."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .types import _dict, _list, _s


def _opt(d: Dict[str, Any], key: str) -> Optional[str]:
    v = d.get(key)
    return v if isinstance(v, str) else None


@dataclass(frozen=True)
class HiveMind:
    """A hive mind (shared space) your account belongs to. Pass ``id`` as ``project_id``."""

    id: str
    name: str
    role: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HiveMind":
        return cls(id=d["org_id"], name=_s(d, "name"), role=_s(d, "role"))


@dataclass(frozen=True)
class Library:
    """A folder of files. ``project_id`` is the hive mind it is shared with, None if personal."""

    id: str
    name: str
    project_id: Optional[str] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Library":
        return cls(id=d["id"], name=_s(d, "name"), project_id=_opt(d, "project_id"))


@dataclass(frozen=True)
class LibraryFile:
    """One file, without its text. ``kind`` is ``"text"`` or ``"blob"`` (images, PDFs...)."""

    id: str
    library_id: str
    path: str
    version: int
    kind: str = "text"
    size: int = 0
    sha256: str = ""
    updated: str = ""

    @classmethod
    def _fields(cls, d: Dict[str, Any]) -> Dict[str, Any]:
        return dict(
            id=d["id"], library_id=_s(d, "library"), path=d["path"], version=int(d["version"]),
            kind=_s(d, "kind", "text"), size=int(d.get("size") or 0), sha256=_s(d, "sha256"),
            updated=_s(d, "updated"),
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LibraryFile":
        return cls(**cls._fields(d))


@dataclass(frozen=True)
class FileContent(LibraryFile):
    """A file with its text. ``content`` is None for a blob."""

    content: Optional[str] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FileContent":
        return cls(**cls._fields(d), content=_opt(d, "content"))


@dataclass(frozen=True)
class WriteResult:
    """What a create or edit did. ``file`` is the file as it now is on the server.

    ``merged``: someone had changed the file since your version and both changes were kept in
    it; read it again before editing further. ``conflict``: both changed the same lines, so
    ``file`` is as they left it and your text was saved as this separate copy next to it.
    """

    file: LibraryFile
    merged: bool = False
    conflict: Optional[LibraryFile] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WriteResult":
        copy = d.get("conflict")
        return cls(
            file=LibraryFile.from_dict(d),
            merged=bool(d.get("merged", False)),
            conflict=LibraryFile.from_dict(copy) if isinstance(copy, dict) else None,
        )


@dataclass(frozen=True)
class LibraryHit:
    """A section of a file that matches a search, best first.

    ``via`` is ``"direct"``, or ``"link"`` for a file added because it names the same people,
    places or things (``shared``) as the hit in file ``linked_from``.
    """

    file_id: str
    library_id: str
    path: str
    heading: str
    snippet: str
    score: float
    version: int
    start_line: int = 0
    end_line: int = 0
    summary: Optional[str] = None
    via: str = "direct"
    linked_from: Optional[str] = None
    shared: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LibraryHit":
        link = _dict(d, "via")
        return cls(
            file_id=d["file_id"], library_id=_s(d, "library"), path=d["path"],
            heading=_s(d, "heading"), snippet=_s(d, "snippet"), score=float(d.get("score") or 0.0),
            version=int(d.get("version") or 0), start_line=int(d.get("start_line") or 0),
            end_line=int(d.get("end_line") or 0), summary=_opt(d, "summary"),
            via="link" if link else "direct", linked_from=_opt(link, "from"),
            shared=_list(link, "shared"),
        )
