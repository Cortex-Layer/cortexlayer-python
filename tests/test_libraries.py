"""``client.libraries``: requests, parsing and errors, against ``httpx.MockTransport``."""

import asyncio

import httpx
import pytest
from test_client import BASE, J, Recorder, aclient, client

from cortexlayer import (
    ConflictError, InvalidRequestError, NotFoundError, PermissionDeniedError, PlanLimitError,
    _markdown,
)
from cortexlayer.libraries import AsyncLibraries, Libraries

FILE = {"id": "f1", "library": "l1", "path": "Work/plan.md", "kind": "text", "version": 3,
        "sha256": "ab", "size": 5, "updated": "2026-12-31", "future_field": "ignored"}
NOTE = "# Plan\n\n## Budget\n\nold\n\n## Dates\n\nMay\n"


def test_lists_and_search_requests():
    rec = Recorder(J({"libraries": [{"id": "l1", "name": "research", "project_id": None}]}))
    assert client(rec).libraries.list()[0].name == "research"
    assert str(rec.last.url) == f"{BASE}/v1/libraries"
    client(rec).libraries.list(project_id="org 1")
    assert rec.last.url.params["project_id"] == "org 1"

    rec = Recorder(J({"orgs": [{"org_id": "o1", "name": "team", "role": "owner"}]}))
    assert client(rec).hive_minds()[0].id == "o1"

    hit = {"library": "l1", "file_id": "f1", "path": "a.md", "heading": "A", "start_line": 2,
           "end_line": 4, "version": 1, "snippet": "s", "score": 1.0, "summary": None}
    linked = {**hit, "file_id": "f2", "via": {"type": "entity", "from": "f1", "shared": ["Ann"]}}
    rec = Recorder(J({"results": [hit, linked]}))
    first, second = client(rec).libraries.search("budget", library_id="l1", expand_links=False)
    assert dict(rec.last.url.params) == {
        "q": "budget", "limit": "10", "links": "0", "library": "l1"}
    assert (first.via, first.linked_from) == ("direct", None)
    assert (second.via, second.linked_from, second.shared) == ("link", "f1", ["Ann"])


def test_find_ignores_case_and_says_when_there_is_none():
    rec = Recorder(J({"files": [FILE]}))
    assert client(rec).libraries.find("l1", "work/PLAN.md").id == "f1"
    with pytest.raises(NotFoundError):
        client(rec).libraries.find("l1", "other.md")


def test_edit_reports_a_merge_or_a_conflict_copy():
    copy = {**FILE, "id": "f9", "path": "Work/plan (conflict, 2026-12-31).md"}
    rec = Recorder(J({**FILE, "merged": True}), J({**FILE, "conflict": copy}), J(FILE))
    edit = client(rec).libraries.edit
    assert edit("f1", "x", base_version=1).merged
    assert rec.body() == {"content": "x", "base_version": 1}
    assert edit("f1", "y", base_version=1).conflict.id == "f9"
    last = edit("f1", "z", base_version=3)
    assert (last.merged, last.conflict, last.file.version) == (False, None, 3)


def test_edit_section_reads_then_writes_that_version():
    rec = Recorder(J({**FILE, "content": NOTE}), J({**FILE, "version": 4}))
    client(rec).libraries.edit_section("f1", "Budget", "new", summary="A plan")
    assert [r.method for r in rec.requests] == ["GET", "PUT"]
    assert rec.body() == {"base_version": 3, "content":
                          "---\nsummary: A plan\n---\n# Plan\n\n## Budget\nnew\n\n## Dates\n\nMay\n"}


def test_edit_section_refuses_without_writing():
    rec = Recorder(J({**FILE, "content": NOTE}))
    with pytest.raises(ConflictError):
        client(rec).libraries.edit_section("f1", "Budget", "x", base_version=2)
    with pytest.raises(InvalidRequestError):
        client(rec).libraries.edit_section("f1", "Missing", "x")
    with pytest.raises(InvalidRequestError):
        client(Recorder(J({**FILE, "content": None}))).libraries.edit_section("f1", "A", "x")
    assert {r.method for r in rec.requests} == {"GET"}


def test_summaries_are_for_markdown_only():
    rec = Recorder(J(FILE, 201))
    for path in ("a.txt", "AGENTS.md"):
        with pytest.raises(InvalidRequestError):
            client(rec).libraries.create("l1", path, "x", summary="s")
    assert rec.requests == []
    client(rec).libraries.create("l1", "a.md", "", summary="s")
    assert rec.body()["content"] == "---\nsummary: s\n---\n"


def test_errors_a_caller_can_tell_apart():
    def fails(response):
        with pytest.raises(Exception) as e:
            client(Recorder(response)).libraries.edit("f1", "x", base_version=1)
        return e.value

    assert type(fails(J({"error": "no"}, 403))) is PermissionDeniedError
    plan = fails(J({"error": "Needs Sync", "code": "plan_required"}, 402))
    assert type(plan) is PlanLimitError and plan.code == "plan_required" and str(plan) == "Needs Sync"
    assert fails(J({"error": "Full", "code": "storage_full"}, 413)).code == "storage_full"
    missing = fails(J({"error": "file not found"}, 404))
    assert type(missing) is NotFoundError and missing.message == "file not found"
    assert "libraries turned on" in fails(httpx.Response(404, text="Not Found")).message


def test_writes_are_sent_once_and_reads_retried():
    rec = Recorder(J({"error": "down"}, 503))
    with pytest.raises(Exception):
        client(rec).libraries.create("l1", "a.md", "x")
    assert len(rec.requests) == 1
    rec = Recorder(J({"error": "down"}, 503), J({**FILE, "content": "x"}))
    assert client(rec).libraries.read("f1").content == "x"


@pytest.mark.parametrize("text, expected", [
    ("Hi\n", "---\nsummary: New\n---\nHi\n"),
    ("---\ntags: x\n---\nHi\n", "---\ntags: x\nsummary: New\n---\nHi\n"),
    ("---\nsummary: old\n  more\ntags: x\n---\nHi\n", "---\nsummary: New\ntags: x\n---\nHi\n"),
    ("---\nsummary: old\n\n  more\n\ntags: x\n---\n", "---\nsummary: New\n\ntags: x\n---\n"),
    ("---\n---\nHi\n", "---\nsummary: New\n---\n---\n---\nHi\n"),
    ("---\nJust a rule\n---\nHi\n", "---\nsummary: New\n---\n---\nJust a rule\n---\nHi\n"),
    ("---\r\ntags: x\r\n---\r\nHi\r\n", "---\r\ntags: x\r\nsummary: New\r\n---\r\nHi\r\n"),
])
def test_summary_goes_into_the_frontmatter(text, expected):
    assert _markdown.with_summary(text, " New ") == expected


def test_summary_is_quoted_when_yaml_needs_it():
    assert _markdown.with_summary("", 'Plan: "a"') == '---\nsummary: "Plan: \\"a\\""\n---\n'
    assert 'summary: "yes"' in _markdown.with_summary("", "yes")


def test_replace_section():
    replace = _markdown.replace_section
    assert replace("# A\nx\n## B\ny\n# C\nz\n", "A", "new\n") == "# A\nnew\n\n# C\nz\n"
    assert replace("# A", "A", "new") == "# A\nnew\n"
    assert replace("# A\r\nx\r\n# B\r\n", "A", "1\n2") == "# A\r\n1\r\n2\r\n\r\n# B\r\n"
    fenced = "# A\n```\n# B\n```\n# B\nx\n"
    assert replace(fenced, "B", "new") == "# A\n```\n# B\n```\n# B\nnew\n"
    with pytest.raises(InvalidRequestError, match="2 times"):
        replace("# A\n# A\n", "A", "x")


def test_async_has_the_same_methods_and_runs_a_two_step_edit():
    def public(cls):
        return {n for n in dir(cls) if not n.startswith("_")}

    assert public(AsyncLibraries) == public(Libraries)
    rec = Recorder(J({**FILE, "content": NOTE}), J({**FILE, "version": 4}))
    done = asyncio.run(aclient(rec).libraries.edit_section("f1", "Budget", "new"))
    assert done.file.version == 4 and [r.method for r in rec.requests] == ["GET", "PUT"]
