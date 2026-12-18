"""Context templates: Markdown files that give an agent the message history it starts with.

A template is written as that history. Optional TOML frontmatter between ``---`` lines
holds ``params`` (the subagent tool's arguments) and ``system``; the body is one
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

import json
import os
import re
import shlex
import tomllib
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .types import FunctionCall, Message, ToolCall

if TYPE_CHECKING:
    from .tool_registry import ToolInfo

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING = re.compile(r"^## (user|assistant)\s*$", re.MULTILINE)
_CALL = re.compile(r"^- ([\w-]+):\s*(.+?)\s*$")
_NAMESPACED = re.compile(r"\{\{(env|coreloop):(\w+)\}\}")
BARE = "_"  # the key of a bare-string argument until the tool's schema names it
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
CALL_KEYS = frozenset({"tool", "optional", "each"})  # a call's other keys are its arguments


@dataclass
class Entry:
    """One message of a template: its role, its text and (assistant only) its calls,
    each a dict: ``tool``, ``each``, ``optional`` and the
    arguments (``BARE`` for a bare string)."""

    role: str
    text: str
    calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Template:
    path: Path
    meta: dict[str, Any]
    entries: list[Entry]


def parse_template(path: Path, text: str | None = None) -> Template:
    """Read and parse a template, or parse *text* (then *path* only names it in errors);
    raises ``ValueError`` (or ``OSError``) for a bad one."""
    if text is None:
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
    return Template(path, meta, parse_body(text, path))


def parse_body(text: str, path: Path) -> list[Entry]:
    """The messages of a template body (no frontmatter); *path* names it in errors."""
    parts = _HEADING.split(text)  # [before, role, body, role, body, ...]
    sections = [("user", parts[0]), *zip(parts[1::2], parts[2::2], strict=True)]
    entries = [_entry(path, role, body) for role, body in sections]
    return [e for e in entries if e.text or e.calls]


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
        if tool == "bash":
            _check_quoting(path, args)
        return {"tool": tool, BARE: args}
    try:
        table = tomllib.loads(f"a = {args}")["a"]
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: - {tool}: {exc}") from exc
    if "tool" in table:
        raise ValueError(f"{path}: - {tool}: 'tool' is not an argument")
    if tool == "bash" and isinstance(table.get("command"), str):
        _check_quoting(path, table["command"])
    return {"tool": tool, **table}


def _check_quoting(path: Path, command: str) -> None:
    """Refuse a ``{{param}}`` inside quotes or backticks in a bash command: each value
    is quoted as one shell argument, which is safe only for a bare placeholder (in
    ``echo '{{x}}'``, x = ``; id;`` would run ``id``)."""
    quote, i = "", 0
    while i < len(command):
        c = command[i]
        if quote and (m := PLACEHOLDER.match(command, i)):
            raise ValueError(
                f"{path}: - bash: put {m.group(0)} outside quotes;"
                " each value is already quoted as one shell argument"
            )
        if c == "\\" and quote != "'":
            i += 2
            continue
        if not quote and c in "'\"`":
            quote = c
        elif c == quote:
            quote = ""
        i += 1


def fill_namespaced(text: str, coreloop: dict[str, str]) -> str:
    """*text* with ``{{env:VAR}}`` and ``{{coreloop:name}}`` filled in; unknown names stay."""

    def value(m: re.Match[str]) -> str:
        found = os.environ.get(m.group(2)) if m.group(1) == "env" else coreloop.get(m.group(2))
        return m.group(0) if found is None else found

    return _NAMESPACED.sub(value, text)


def refs(call: dict[str, Any]) -> list[str]:
    """The parameters a call's string arguments name."""
    return [
        r
        for k, v in call.items()
        if k not in CALL_KEYS and isinstance(v, str)
        for r in PLACEHOLDER.findall(v)
    ]


def fill(text: str, values: dict[str, Any], *, quote: bool) -> str:
    """*text* with ``{{key}}`` replaced by *values* (a list: one item per line); with
    *quote*, each value is one shell argument (a list: one argument per item), since
    the values come from a model."""

    def value(match: re.Match[str]) -> str:
        v = values.get(match.group(1)) or ""
        items = v if isinstance(v, list) else [v]
        if quote:
            return " ".join(shlex.quote(str(i)) for i in items)
        return "\n".join(map(str, items))

    return PLACEHOLDER.sub(value, text)


def prepared_message(
    calls: list[dict[str, Any]],
    values: dict[str, Any],
    tools: "dict[str, ToolInfo] | None" = None,
    names: dict[str, str] | None = None,
) -> Message | None:
    """The prepared assistant message for *calls*, with ``{{key}}`` filled in string
    arguments and one call per item for ``each``; None when no call is left. The
    agent runs them before its next LLM call (``Agent.events()``). With *names*,
    ``{{coreloop:...}}`` and ``{{env:...}}`` are filled too; a bare-string call
    (``BARE``) needs *tools*, the agent's, to name its one required argument."""
    tool_calls, optional = [], []
    for call in calls:
        args = {k: v for k, v in call.items() if k not in CALL_KEYS}
        if BARE in args:
            args = {_only_required(tools or {}, call["tool"]): args.pop(BARE), **args}
        if names is not None:
            args = {
                k: fill_namespaced(v, names) if isinstance(v, str) else v for k, v in args.items()
            }
        rounds = [values]
        if call.get("each"):
            names_used = refs(call)
            key = next((r for r in names_used if isinstance(values.get(r), list)), None)
            if key is None and (not names_used or any(values.get(r) for r in names_used)):
                raise ValueError(f"- {call['tool']}: each needs an array parameter")
            rounds = [{**values, key: item} for item in values[key]] if key else []
        for vals in rounds:
            filled = {
                k: fill(v, vals, quote=call["tool"] == "bash" and k == "command")
                if isinstance(v, str)
                else v
                for k, v in args.items()
            }
            tc = ToolCall(
                id=f"call_{uuid.uuid4().hex[:24]}",
                function=FunctionCall(
                    name=call["tool"], arguments=json.dumps(filled, ensure_ascii=False)
                ),
            )
            tool_calls.append(tc)
            if call.get("optional"):
                optional.append(tc.id)
    if not tool_calls:
        return None
    return Message(
        role="assistant", tool_calls=tool_calls, meta={"prepared": True, "optional": optional}
    )


def _only_required(tools: "dict[str, ToolInfo]", tool: str) -> str:
    """The one required parameter of *tool*, for a bare-string call."""
    if tool not in tools:
        raise ValueError(f"the template calls {tool}, which the agent does not have")
    required = tools[tool].parameters.get("required", [])
    if len(required) != 1:
        raise ValueError(f"{tool} has {len(required)} required arguments: give them as a table")
    return required[0]


def render(
    entries: list[Entry],
    values: dict[str, Any],
    tools: "dict[str, ToolInfo]",
    names: dict[str, str],
) -> list[Message]:
    """The messages of *entries*: user messages, fixed assistant text and prepared
    assistant messages, with *names* (``{{coreloop:...}}``, ``{{env:...}}``) and then
    *values* (``{{key}}``) filled in; *tools* are the agent's."""
    messages = []
    for entry in entries:
        text = fill(fill_namespaced(entry.text, names), values, quote=False)
        msg = prepared_message(entry.calls, values, tools, names) if entry.calls else None
        if msg is not None and text:
            msg = msg.model_copy(update={"content": text})
        elif msg is None and text:
            msg = Message(role="user" if entry.role == "user" else "assistant", content=text)
        if msg is not None:
            messages.append(msg)
    return messages
