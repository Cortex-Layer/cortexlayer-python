"""Changing one part of a markdown file: the text under a heading, or the ``summary:`` field.

The same rules as the server's MCP tools (``sections.py`` and ``summaries/sentences.py`` in
the backend), so a file written from Python looks like one written by an agent.
"""

from __future__ import annotations

import json
import re

from .errors import InvalidRequestError

MAX_SUMMARY_CHARS = 400
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_FIELD = re.compile(r"[\w-]+[ \t]*:(?:\s|$)|#")
_PLAIN = re.compile(r"[^\W\d_][\w ,.()/'’%&+;-]*")
_YAML_WORDS = ("true", "false", "yes", "no", "on", "off", "null", "y", "n")


def _newline(text: str) -> str:
    return "\r\n" if text.split("\n", 1)[0].endswith("\r") else "\n"


def replace_section(text: str, heading: str, body: str) -> str:
    """``text`` with everything under ``heading`` (subsections too) replaced by ``body``."""
    found, offset, fenced = [], 0, False
    for line in text.split("\n"):
        if line.startswith(("```", "~~~")):
            fenced = not fenced
        match = None if fenced else _HEADING.match(line)
        if match:
            found.append((len(match[1]), match[2], offset, offset + len(line)))
        offset += len(line) + 1
    matches = [h for h in found if h[1] == heading]
    if len(matches) != 1:
        raise InvalidRequestError(
            f"heading {heading!r} appears {len(matches)} times; it must appear once" if matches
            else f"no heading {heading!r} in the file (give it without the # marks)")
    level, _, begin, end = matches[0]
    start = min(end + 1, len(text))
    stop = next((h[2] for h in found if h[2] > begin and h[0] <= level), len(text))
    newline = _newline(text)
    body = newline.join(body.rstrip("\r\n").splitlines())
    lead = newline if start == len(text) and not text.endswith("\n") else ""
    tail = newline if stop < len(text) else ""
    return text[:start] + lead + body + newline + tail + text[stop:]


def can_carry_summary(path: str) -> bool:
    """Markdown files only, and never the library's rules file."""
    return path.lower().endswith((".md", ".markdown")) and path.casefold() != "agents.md"


def _quote(summary: str) -> str:
    """``summary`` as a YAML value: bare when that is safe, else in double quotes."""
    if _PLAIN.fullmatch(summary) and summary.lower() not in _YAML_WORDS:
        return summary
    return json.dumps(summary, ensure_ascii=False)


def with_summary(text: str, summary: str) -> str:
    """``text`` with ``summary`` in its frontmatter: replaced, added, or in new frontmatter."""
    newline = _newline(text)
    line = f"summary: {_quote(' '.join(summary.split())[:MAX_SUMMARY_CHARS].rstrip())}"
    front = _FRONTMATTER.match(text)
    first = next((row for row in front.group(1).splitlines() if row.strip()), "") if front else ""
    # A document may open with a "---" rule instead: only lines that look like fields count.
    if front is None or (first and not _FIELD.match(first)):
        return f"---{newline}{line}{newline}---{newline}{text}"
    rows = front.group(1).splitlines()
    at = next((n for n, row in enumerate(rows) if row.startswith("summary:")), None)
    if at is None:
        rows = [*rows, line] if front.group(1).strip() else [line]
    else:
        end = at + 1
        for n in range(at + 1, len(rows)):  # a long value continues on indented lines
            if rows[n][:1] in (" ", "\t"):
                end = n + 1
            elif rows[n].strip():
                break
        rows[at:end] = [line]
    return text[:front.start(1)] + newline.join(rows) + text[front.end(1):]
