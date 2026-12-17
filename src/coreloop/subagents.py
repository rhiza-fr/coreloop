"""Subagents declared in the config: ``[config.agents.<name>]`` tables become tools.

A profile that lists the name in ``tools`` gets a tool that delegates a task to a
fresh agent built from the table at each call::

    [config.agents.explore]
    description = "Search the code base read-only; answers with file:line findings"
    profile = "qq"                     # model and endpoint (default: the caller's)
    tools = ["read", "ls", "grep"]     # default: the profile's tools, else the caller's
    system = "..."                     # default: the profile's, else one for the tools
    context = ["docs/cli.md"]          # files under the root, sent before the task
    params = { criteria = "The acceptance criteria" }      # the tool's arguments (default: task)
    preload = [{ tool = "bash", command = "git diff" }]  # calls made before its first turn
    template = "templates/review.md"   # or: its starting history from a file (templates.py)
    permissions = { deny = ["bash"] }  # default: the caller's rules
    max_turns = 20
    timeout = 1800                     # seconds per call (default: the caller's tool_timeout)

The child works in the caller's root, writes to the caller's trace sink (so a front
end sees its events, tagged with ``depth``), and is linked to the caller like an
``Agent.as_tool()`` child. Its own ``permissions`` replace the caller's rules, but
the caller's ``deny`` rules still apply.

The built-in ``subagent`` tool (``make_adhoc_subagent_tool``) lets the model design a one-off
child in the call instead: a name, the task, and optionally some of its own tools, a
system prompt, a profile name from the config and extra deny rules.
"""

import asyncio
import json
import re
import shlex
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .hooks import AgentHooks, MaxTurnsHook
from .permissions import Permissions
from .profiles import config_path, get_config, profile_names
from .templates import BARE, Template, fill_namespaced, parse_template
from .tool_registry import RunContext, ToolInfo
from .tools.skill import placeholders
from .types import FunctionCall, Message, ToolCall, ToolResult

if TYPE_CHECKING:
    from .agent import Agent

KEYS = frozenset(
    {
        "description",
        "profile",
        "tools",
        "system",
        "context",
        "params",
        "preload",
        "template",
        "permissions",
        "max_turns",
        "timeout",
    }
)
PRELOAD_KEYS = frozenset({"tool", "optional", "each"})  # the other keys are its arguments
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
TASK = {
    "type": "string",
    "description": "The task, with everything needed to do it: "
    "the subagent does not see this conversation.",
}
SUBAGENT_NOTE = (
    "You are a subagent: another agent gave you a task. Your final reply is all it "
    "sees of your work, so make it complete and to the point."
)


def check_spec(name: str, spec: Any) -> dict[str, Any]:
    """The table of subagent *name*, checked; raises ``TypeError`` when it is not a
    table and ``ValueError`` for a bad one."""
    from .toolset import BUILTIN_TOOL_NAMES

    if name in BUILTIN_TOOL_NAMES:
        raise ValueError(f"config.agents.{name}: {name} is a built-in tool; rename the table")
    if not isinstance(spec, dict):
        raise TypeError(f"config.agents.{name} must be a table")
    if unknown := sorted(spec.keys() - KEYS):
        raise ValueError(f"config.agents.{name}: unknown keys {', '.join(unknown)}")
    if not isinstance(spec.get("description"), str) or not spec["description"].strip():
        raise ValueError(f"config.agents.{name} needs a description")
    texts: list[str] = []
    if "template" in spec:
        if clash := sorted(spec.keys() & {"params", "preload", "context"}):
            raise ValueError(f"config.agents.{name}: template replaces {', '.join(clash)}")
        try:
            tpl = _template(spec)
        except (OSError, ValueError) as exc:
            raise ValueError(f"config.agents.{name}: template: {exc}") from exc
        spec = {**spec, "params": tpl.meta.get("params", {})}
        preload = [c for e in tpl.entries for c in e.calls]
        texts = [e.text for e in tpl.entries]
    else:
        preload = spec.get("preload", [])
    if not isinstance(preload, list) or not all(
        isinstance(c, dict) and isinstance(c.get("tool"), str) for c in preload
    ):
        raise ValueError(f"config.agents.{name}: preload must be a list of tables with a tool")
    tools = spec.get("tools")
    if isinstance(tools, list) and (
        missing := sorted({c["tool"] for c in preload} - {str(t) for t in tools})
    ):
        raise ValueError(f"config.agents.{name}: preload calls {', '.join(missing)}, not in tools")
    params = spec.get("params", {})
    if not isinstance(params, dict) or not all(_good_param(k, p) for k, p in params.items()):
        raise ValueError(
            f"config.agents.{name}: params must map names to a description, or to a table "
            'with description, type ("string" or "array") and optional'
        )
    kinds = {k: _param(p)["type"] for k, p in params.items()} or {"task": "string"}
    for call in preload:
        refs = _refs(call)
        if unknown := sorted(set(refs) - kinds.keys()):
            raise ValueError(f"config.agents.{name}: preload uses unknown {', '.join(unknown)}")
        if call.get("each") and len({r for r in refs if kinds[r] == "array"}) != 1:
            raise ValueError(
                f"config.agents.{name}: a preload call with each needs one array parameter"
            )
    if texts:
        used = {r for t in texts for r in PLACEHOLDER.findall(t)} | {
            r for c in preload for r in _refs(c)
        }
        if unknown := sorted(used - kinds.keys()):
            raise ValueError(f"config.agents.{name}: template uses unknown {', '.join(unknown)}")
        if unused := sorted(kinds.keys() - used):
            raise ValueError(f"config.agents.{name}: template never uses {', '.join(unused)}")
    return spec


def _template(spec: dict[str, Any]) -> Template:
    """The agent's template file, relative to the config file's directory."""
    path = Path(spec["template"]).expanduser()
    return parse_template(path if path.is_absolute() else config_path().parent / path)


def _good_param(key: str, value: Any) -> bool:
    if not key.isidentifier() or key == "ctx":
        return False
    if isinstance(value, str):
        return True
    return (
        isinstance(value, dict)
        and isinstance(value.get("description"), str)
        and value.get("type", "string") in ("string", "array")
        and value.keys() <= {"description", "type", "optional"}
    )


def _param(value: str | dict[str, Any]) -> dict[str, Any]:
    """A ``params`` entry as a JSON Schema property (arrays hold strings)."""
    p = {"description": value} if isinstance(value, str) else value
    if p.get("type") == "array":
        return {"type": "array", "items": {"type": "string"}, "description": p["description"]}
    return {"type": "string", "description": p["description"]}


def _refs(call: dict[str, Any]) -> list[str]:
    """The parameters a preload call's string arguments name."""
    return [
        r
        for k, v in call.items()
        if k not in PRELOAD_KEYS and isinstance(v, str)
        for r in PLACEHOLDER.findall(v)
    ]


def make_subagent_tool(
    name: str, spec: dict[str, Any], profile: dict[str, Any] | None = None
) -> ToolInfo:
    """The tool for subagent *name* (a ``[config.agents.<name>]`` table).

    *profile* is the caller's merged profile; its ``[config.tool.*]`` settings
    configure the child's tools when the table names no profile of its own.
    """
    params = check_spec(name, spec).get("params") or {}

    async def run(ctx: RunContext, **values: Any) -> ToolResult:
        from .agent import delegate

        parent = ctx.agent
        tpl = _template(spec) if "template" in spec else None  # read at each call
        system = spec.get("system") or (tpl.meta.get("system") if tpl else None)
        child = _build({**spec, "system": system}, parent, profile)
        return await delegate(
            child,
            _render(params, values),
            ctx,
            hooks=lambda caller: _hooks(spec, caller),
            prepare=lambda text, caller: (
                _from_template(tpl, values, child) if tpl else _prepare(spec, values, text, caller)
            ),
        )

    properties = {k: _param(p) for k, p in params.items()} or {"task": TASK}
    optional = {k for k, p in params.items() if isinstance(p, dict) and p.get("optional")}
    return ToolInfo(
        name=name,
        description=spec["description"].strip(),
        parameters={
            "type": "object",
            "properties": properties,
            "required": [k for k in properties if k not in optional],
            "additionalProperties": False,
        },
        fn=run,
        context_param="ctx",
        timeout=spec.get("timeout"),
    )


def _build(spec: dict[str, Any], parent: "Agent", profile: dict[str, Any] | None) -> "Agent":
    from .agent import Agent
    from .toolset import build_tools, default_system

    tools = spec.get("tools")
    if spec.get("profile"):
        overrides: dict[str, Any] = {"root": parent.root}
        if spec.get("system"):
            overrides["system"] = spec["system"]
        child = Agent.from_profile(spec["profile"], tools=tools, **overrides)
    else:
        built = (
            build_tools(tools, parent.root, profile)
            if tools is not None
            else list(parent.tools.values())
        )
        system = spec.get("system") or (
            default_system(built, parent.root) if tools is not None else parent.system
        )
        child = parent._spawn(tools=built, system=system)
    if not spec.get("system"):
        child.system = f"{child.system}\n\n{SUBAGENT_NOTE}" if child.system else SUBAGENT_NOTE
    child.trace = parent.trace  # the caller's front end sees the child's events
    return child


def _hooks(spec: dict[str, Any], parent: "Agent") -> list[AgentHooks]:
    hooks: list[AgentHooks] = []
    inherited = Permissions.of(parent)
    if "permissions" in spec:
        own = Permissions.from_config(
            spec["permissions"], asker=inherited.asker if inherited else None
        )
        if inherited is not None:
            for mode, rule in inherited.rules:
                if mode == "deny":
                    own.add("deny", rule)
        hooks.append(own)
    elif inherited is not None:
        hooks.append(inherited)
    if spec.get("max_turns"):
        hooks.append(MaxTurnsHook(int(spec["max_turns"])))
    return hooks


def _render(params: dict[str, Any], values: dict[str, Any]) -> str:
    """The child's task message: the task, or each given parameter under its name."""
    if not params:
        return values["task"]
    parts = []
    for key in params:
        value = values.get(key)
        if value:
            text = "\n".join(map(str, value)) if isinstance(value, list) else str(value)
            parts.append(f"{key}:\n{text}")
    return "\n\n".join(parts)


def _prepare(
    spec: dict[str, Any], values: dict[str, Any], text: str, parent: "Agent"
) -> list[Message]:
    messages = [Message(role="user", content=_with_context(spec, text, parent))]
    if spec.get("preload") and (calls := _preload(spec["preload"], values)):
        messages.append(calls)
    return messages


def _from_template(tpl: Template, values: dict[str, Any], child: "Agent") -> list[Message]:
    """The child's starting history from *tpl*: user messages, fixed assistant text and
    prepared assistant messages whose calls the child runs first (``Agent.events()``)."""
    names = placeholders(child)
    messages = []
    for entry in tpl.entries:
        text = _fill(fill_namespaced(entry.text, names), values, quote=False)
        msg = _preload(entry.calls, values, child, names) if entry.calls else None
        if msg is not None and text:
            msg = msg.model_copy(update={"content": text})
        elif msg is None and text:
            msg = Message(role="user" if entry.role == "user" else "assistant", content=text)
        if msg is not None:
            messages.append(msg)
    return messages


def _preload(
    calls: list[dict[str, Any]],
    values: dict[str, Any],
    child: "Agent | None" = None,
    names: dict[str, str] | None = None,
) -> Message | None:
    """The prepared assistant message for *calls*, with ``{{key}}`` filled in string
    arguments and one call per item for ``each``; None when no call is left. The
    child runs them before its first turn (``Agent.events()``). A template's calls
    also fill *names* (``{{coreloop:...}}``, ``{{env:...}}``) and may give a bare
    string, the one required argument of the *child*'s tool."""
    tool_calls, optional = [], []
    for call in calls:
        args = {k: v for k, v in call.items() if k not in PRELOAD_KEYS}
        if BARE in args and child is not None:
            args = {_only_required(child, call["tool"]): args.pop(BARE), **args}
        if names is not None:
            args = {
                k: fill_namespaced(v, names) if isinstance(v, str) else v for k, v in args.items()
            }
        rounds = [values]
        if call.get("each"):
            key = next((r for r in _refs(call) if isinstance(values.get(r), list)), None)
            rounds = [{**values, key: item} for item in values[key]] if key else []
        for vals in rounds:
            filled = {
                k: _fill(v, vals, quote=call["tool"] == "bash" and k == "command")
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


def _only_required(child: "Agent", tool: str) -> str:
    """The one required parameter of the child's *tool*, for a bare-string call."""
    if tool not in child.tools:
        raise ValueError(f"the template calls {tool}, which the agent does not have")
    required = child.tools[tool].parameters.get("required", [])
    if len(required) != 1:
        raise ValueError(f"{tool} has {len(required)} required arguments: give them as a table")
    return required[0]


def _fill(text: str, values: dict[str, Any], *, quote: bool) -> str:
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


def _with_context(spec: dict[str, Any], task: str, parent: "Agent") -> str:
    files = spec.get("context") or []
    if not files:
        return task
    root = Path(parent.root or ".").resolve()
    parts = []
    for name in files:
        path = (root / Path(name).expanduser()).resolve()
        text = path.read_text(encoding="utf-8", errors="replace")
        parts.append(f'<file path="{name}">\n{text}\n</file>')
    body = "\n\n".join(parts)
    return f"Context:\n\n{body}\n\nTask: {task}"


def make_adhoc_subagent_tool(settings: dict[str, Any] | None = None) -> ToolInfo:
    """The ``subagent`` tool: the model designs a subagent in the call.

    Guardrails: ``tools`` must be a subset of the caller's tools (default: all of
    them); ``profile`` must name a profile in the config, never an endpoint; the
    caller's permissions always apply and the call can only add ``deny`` rules; the
    depth limit of ``delegate()`` holds. At most ``[config.tool.subagent] max_parallel``
    (default 4) children of one agent run at once; further calls wait. *settings* is
    the caller's merged profile.
    """
    limit = int(get_config("tool.subagent.max_parallel", settings, 4) if settings else 4)
    slots: dict[int, asyncio.Semaphore] = {}  # by id() of the calling agent

    async def run(
        name: str,
        task: str,
        ctx: RunContext,
        tools: list[str] | None = None,
        system: str | None = None,
        profile: str | None = None,
        deny: list[str] | None = None,
    ) -> ToolResult:
        from .agent import delegate

        parent = ctx.agent
        if missing := [t for t in tools or [] if t not in parent.tools]:
            return _refuse(
                f"subagent can only give tools you have ({', '.join(parent.tools)}), "
                f"not {', '.join(missing)}."
            )
        if profile and profile not in (known := profile_names()):
            return _refuse(f"subagent takes a profile name ({', '.join(known)}), not {profile!r}.")
        chosen = tools if tools is not None else list(parent.tools)
        spec = {"tools": [parent.tools[t] for t in chosen], "system": system, "profile": profile}
        slot = slots.setdefault(id(parent), asyncio.Semaphore(limit))
        async with slot:
            child = _build(spec, parent, settings)
            return await delegate(child, task, ctx, hooks=lambda caller: _adhoc_hooks(deny, caller))

    def string_list(text: str) -> dict[str, Any]:
        return {"type": "array", "items": {"type": "string"}, "description": text}

    return ToolInfo(
        name="subagent",
        description=(
            "Hand a self-contained task to a new subagent you design, and get its final "
            "reply. It does not see this conversation, so the task must say everything it "
            "needs. Give it only the tools it needs."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "A short name, such as auditor."},
                "task": {"type": "string", "description": "The task, standing on its own."},
                "tools": string_list("Some of your own tools (default: all of them)."),
                "system": {
                    "type": "string",
                    "description": "Its system prompt (default: one for its tools).",
                },
                "profile": {
                    "type": "string",
                    "description": "A profile name from the config, for another model "
                    "(default: yours).",
                },
                "deny": string_list(
                    'Permission rules it may not use, such as "bash" or "edit:src/*".'
                ),
            },
            "required": ["name", "task"],
            "additionalProperties": False,
        },
        fn=run,
        context_param="ctx",
    )


def _refuse(text: str) -> ToolResult:
    return ToolResult(content=f"Error: {text}", is_error=True)


def _adhoc_hooks(deny: list[str] | None, parent: "Agent") -> list[AgentHooks]:
    inherited = Permissions.of(parent)
    if not deny:
        return [inherited] if inherited is not None else []
    own = Permissions(
        default=inherited.default if inherited else "allow",
        asker=inherited.asker if inherited else None,
    )
    own.rules = [*(inherited.rules if inherited else []), *(("deny", r) for r in deny)]
    return [own]
