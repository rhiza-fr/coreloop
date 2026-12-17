"""Context templates: Markdown files that give an agent the message history it starts with.

A template is written as that history. Optional TOML frontmatter between ``---`` lines
holds ``params`` (as in a ``[config.agents]`` table) and ``system``; the body is one
``## user`` or ``## assistant`` heading per message::

    ---
    [params]
    criteria = "The acceptance criteria"
    files = { description = "Files touched", type = "array" }
    ---
    ## user

    Review the change against: {{criteria}}

    ## assistant

    - bash: git diff
    - read: { path = "{{files}}", each = true }

    ## user

    Give your verdict.

Text before the first heading is a user message. In an assistant section each
``- TOOL: ARGS`` line is a tool call the harness makes; ``ARGS`` is a TOML inline table
of the arguments (plus ``each`` and ``optional``) or a bare string for the tool's one
required parameter. The harness writes each call's result after its message.
Placeholders: ``{{param}}``, ``{{env:VAR}}`` and ``{{coreloop:name}}`` (as in skills).
"""

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING = re.compile(r"^## (user|assistant)\s*$", re.MULTILINE)
_CALL = re.compile(r"^- (\w+):\s*(.+?)\s*$")
_NAMESPACED = re.compile(r"\{\{(env|coreloop):(\w+)\}\}")
BARE = "_"  # the key of a bare-string argument until the tool's schema names it


@dataclass
class Entry:
    """One message of a template: its role, its text and (assistant only) its calls,
    each a dict like a ``preload`` entry: ``tool``, ``each``, ``optional`` and the
    arguments (``BARE`` for a bare string)."""

    role: str
    text: str
    calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Template:
    path: Path
    meta: dict[str, Any]
    entries: list[Entry]


def parse_template(path: Path) -> Template:
    """Read and parse a template; raises ``ValueError`` (or ``OSError``) for a bad one."""
    text = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    if m := _FRONTMATTER.match(text):
        try:
            meta = tomllib.loads(m.group(1))
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"{path}: frontmatter: {exc}") from exc
        text = text[m.end() :]
    if unknown := sorted(meta.keys() - {"params", "system"}):
        raise ValueError(f"{path}: unknown frontmatter keys {', '.join(unknown)}")
    parts = _HEADING.split(text)  # [before, role, body, role, body, ...]
    sections = [("user", parts[0]), *zip(parts[1::2], parts[2::2], strict=True)]
    entries = [_entry(path, role, body) for role, body in sections]
    return Template(path, meta, [e for e in entries if e.text or e.calls])


def _entry(path: Path, role: str, body: str) -> Entry:
    if role == "user":
        return Entry(role, body.strip())
    lines, calls = [], []
    for line in body.splitlines():
        if m := _CALL.match(line):
            calls.append(_call(path, m.group(1), m.group(2)))
        else:
            lines.append(line)
    return Entry(role, "\n".join(lines).strip(), calls)


def _call(path: Path, tool: str, args: str) -> dict[str, Any]:
    if not args.startswith("{") or args.startswith("{{"):
        return {"tool": tool, BARE: args}
    try:
        table = tomllib.loads(f"a = {args}")["a"]
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: - {tool}: {exc}") from exc
    if "tool" in table:
        raise ValueError(f"{path}: - {tool}: 'tool' is not an argument")
    return {"tool": tool, **table}


def fill_namespaced(text: str, coreloop: dict[str, str]) -> str:
    """*text* with ``{{env:VAR}}`` and ``{{coreloop:name}}`` filled in; unknown names stay."""

    def value(m: re.Match[str]) -> str:
        found = os.environ.get(m.group(2)) if m.group(1) == "env" else coreloop.get(m.group(2))
        return m.group(0) if found is None else found

    return _NAMESPACED.sub(value, text)
