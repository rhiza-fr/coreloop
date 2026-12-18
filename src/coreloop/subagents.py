"""Subagents declared in the config: ``[config.agents.<name>]`` tables become tools.

A profile that lists the name in ``tools`` gets a tool that delegates a task to a
fresh agent built from the table at each call::

    [config.agents.explore]
    description = "Search the code base read-only; answers with file:line findings"
    profile = "qq"                     # model and endpoint (default: the caller's)
    tools = ["read", "ls", "grep"]     # default: the profile's tools, else the caller's
    system = "..."                     # default: the profile's, else one for the tools
    context = ["docs/cli.md"]          # files under the root, sent before the task
    template = "templates/review.md"   # or: its starting history, a file or the text (templates.py)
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
import math
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from .hooks import AgentHooks, MaxTurnsHook
from .permissions import Permissions
from .profiles import config_path, get_config, profile_names
from .templates import PLACEHOLDER, Template, parse_template, refs, render
from .tool_registry import RunContext, ToolInfo
from .tools.skill import placeholders
from .types import Message, ToolResult

if TYPE_CHECKING:
    from .agent import Agent

KEYS = frozenset(
    {
        "description",
        "profile",
        "tools",
        "system",
        "context",
        "template",
        "permissions",
        "max_turns",
        "timeout",
    }
)
TASK = {
    "type": "string",
    "description": "The task, with everything needed to do it: "
    "the subagent does not see this conversation.",
}
SUBAGENT_NOTE = (
    "You are a subagent: another agent gave you a task. Your final reply is all it "
    "sees of your work, so make it complete and to the point."
)


def check_spec(name: str, spec: Any, agents: Collection[str] = ()) -> dict[str, Any]:
    """The table of subagent *name*, checked; raises ``TypeError`` when it is not a
    table and ``ValueError`` for a bad one. *agents* are the names of the config's
    subagents, which a template may not call (nor ``subagent``): that would start a
    child before the parent's first turn."""
    from .toolset import BUILTIN_TOOL_NAMES

    if name in BUILTIN_TOOL_NAMES:
        raise ValueError(f"config.agents.{name}: {name} is a built-in tool; rename the table")
    if not isinstance(spec, dict):
        raise TypeError(f"config.agents.{name} must be a table")
    if unknown := sorted(spec.keys() - KEYS):
        raise ValueError(f"config.agents.{name}: unknown keys {', '.join(unknown)}")
    if not isinstance(spec.get("description"), str) or not spec["description"].strip():
        raise ValueError(f"config.agents.{name} needs a description")
    if "template" not in spec:
        return spec
    if "context" in spec:
        raise ValueError(f"config.agents.{name}: template replaces context")
    try:
        tpl = _template(spec)
    except (OSError, ValueError) as exc:
        raise ValueError(f"config.agents.{name}: template: {exc}") from exc
    spec = {**spec, "params": tpl.meta.get("params", {})}
    calls = [c for e in tpl.entries for c in e.calls]
    if children := sorted({c["tool"] for c in calls} & ({"subagent"} | set(agents))):
        raise ValueError(f"config.agents.{name}: a template cannot call {', '.join(children)}")
    tools = spec.get("tools")
    if isinstance(tools, list) and (
        missing := sorted({c["tool"] for c in calls} - {str(t) for t in tools})
    ):
        raise ValueError(f"config.agents.{name}: template calls {', '.join(missing)}, not in tools")
    params = spec.get("params", {})
    if not isinstance(params, dict) or not all(_good_param(k, p) for k, p in params.items()):
        raise ValueError(
            f"config.agents.{name}: template params must map names to a description, or to a table "
            'with description, type ("string" or "array") and optional'
        )
    kinds = {k: _param(p)["type"] for k, p in params.items()} or {"task": "string"}
    used = {r for e in tpl.entries for r in PLACEHOLDER.findall(e.text)} | {
        r for c in calls for r in refs(c)
    }
    if unknown := sorted(used - kinds.keys()):
        raise ValueError(f"config.agents.{name}: template uses unknown {', '.join(unknown)}")
    if unused := sorted(kinds.keys() - used):
        raise ValueError(f"config.agents.{name}: template never uses {', '.join(unused)}")
    for call in calls:
        if call.get("each") and len({r for r in refs(call) if kinds[r] == "array"}) != 1:
            raise ValueError(
                f"config.agents.{name}: a template call with each needs one array parameter"
            )
    return spec


def _template(spec: dict[str, Any]) -> Template:
    """The agent's template: the text itself when it has a line break, else a file
    relative to the config file's directory."""
    if "\n" in spec["template"]:
        return parse_template(Path("template"), spec["template"])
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


def make_subagent_tool(
    name: str, spec: dict[str, Any], profile: dict[str, Any] | None = None
) -> ToolInfo:
    """The tool for subagent *name* (a ``[config.agents.<name>]`` table).

    *profile* is the caller's merged profile; its ``[config.tool.*]`` settings
    configure the child's tools when the table names no profile of its own.
    """
    agents = (get_config("agents", profile) or {}) if profile is not None else {}
    params = check_spec(name, spec, agents).get("params") or {}  # agents: an early error

    async def run(ctx: RunContext, **values: Any) -> ToolResult:
        from .agent import delegate

        parent = ctx.agent
        tpl = _template(spec) if "template" in spec else None  # read at each call
        system = spec.get("system") or (tpl.meta.get("system") if tpl else None)
        child = await _build({**spec, "system": system}, parent, profile)
        if tpl and (children := _agent_calls(tpl, child.tools)):
            # The file is read at each call and the config can change, so check again.
            return _refuse(f"the {name} template cannot call {', '.join(children)}.")
        return await delegate(
            child,
            _render(params, values),
            ctx,
            hooks=lambda caller: _hooks(spec, caller),
            prepare=lambda text, caller: (
                render(tpl.entries, values, child.tools, placeholders(child))
                if tpl
                else [
                    Message(
                        role="user",
                        content=_with_context(spec, text, caller),
                        meta={"pinned": True} if spec.get("context") else {},
                    )
                ]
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


async def _build(spec: dict[str, Any], parent: "Agent", profile: dict[str, Any] | None) -> "Agent":
    from .agent import Agent
    from .toolset import build_tools, default_system

    tools = spec.get("tools")
    if spec.get("profile"):
        overrides: dict[str, Any] = {"root": parent.root}
        if spec.get("system"):
            overrides["system"] = spec["system"]
        child = Agent.from_profile(spec["profile"], tools=tools, **overrides)
        # Perhaps another model: its own window sizes the result cap and compaction.
        await child.discover_context_window()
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
            for kind, rule in inherited.rules:
                if kind in ("protect", "except", "deny"):
                    own.add(kind, rule)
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


def _with_context(spec: dict[str, Any], task: str, parent: "Agent") -> str:
    files = spec.get("context") or []
    if not files:
        return task
    root = Path(parent.root or ".").resolve()
    perms = Permissions.of(parent)
    parts = []
    for name in files:
        path = (root / Path(name).expanduser()).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"context file {name!r} is outside the root {root}")
        if perms and perms.decide("read", {"path": str(path)}, root)[0] == "deny":
            raise ValueError(f"the permission rules deny reading context file {name!r}")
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
    (default 4) children of one agent run at once; further calls wait. A child's
    timeout, ``[config.tool.subagent] timeout`` or else the caller's ``tool_timeout``,
    starts when it gets a slot. *settings* is the caller's merged profile.
    """
    limit = int(get_config("tool.subagent.max_parallel", settings, 4) if settings else 4)
    own_timeout = get_config("tool.subagent.timeout", settings, None) if settings else None
    slots: WeakKeyDictionary[Agent, asyncio.Semaphore] = WeakKeyDictionary()  # by caller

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
        slot = slots.setdefault(parent, asyncio.Semaphore(limit))
        async with slot:
            timeout = float(own_timeout) if own_timeout is not None else parent.tool_timeout
            try:
                async with asyncio.timeout(timeout):
                    child = await _build(spec, parent, settings)
                    return await delegate(
                        child, task, ctx, hooks=lambda caller: _adhoc_hooks(deny, caller)
                    )
            except TimeoutError:
                return _refuse(f"subagent {name!r} timed out after {timeout}s.")

    def string_list(text: str) -> dict[str, Any]:
        return {"type": "array", "items": {"type": "string"}, "description": text}

    return ToolInfo(
        name="subagent",
        description=(
            "Hand a self-contained task to a new subagent you design, and get its final "
            "reply. It does not see this conversation, so the task must say everything it "
            "needs. Give it only the tools it needs. Several calls in one reply run in "
            f"parallel, at most {limit} at once (more wait for a slot)"
            + (f", each for at most {float(own_timeout):g}s" if own_timeout is not None else "")
            + ". Subagents nest at most 3 levels deep."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "A short name, such as auditor."},
                "task": {"type": "string", "description": "The task, standing on its own."},
                "tools": string_list(
                    "Some of your own tools, never others (default: all of them)."
                ),
                "system": {
                    "type": "string",
                    "description": "Its system prompt (default: a coding prompt listing its tools).",
                },
                "profile": {
                    "type": "string",
                    "description": "A profile name from the config, for another model "
                    f"(default: yours): {', '.join(profile_names())}.",
                },
                "deny": string_list(
                    'Extra rules, tool or tool:path-glob, it may not use, such as "bash" or '
                    '"edit:src/*". Your own permissions still apply to it.'
                ),
            },
            "required": ["name", "task"],
            "additionalProperties": False,
        },
        fn=run,
        context_param="ctx",
        timeout=math.inf,  # run() times the child from when it gets a slot
    )


def is_agent_tool(info: ToolInfo) -> bool:
    """Whether calling *info* runs a subagent."""
    return getattr(info.fn, "__module__", None) in ("coreloop.subagents", "coreloop.agent")


def _agent_calls(tpl: Template, tools: "dict[str, ToolInfo]") -> list[str]:
    """The tools *tpl* calls that run a subagent: templates prepare context, they do
    not orchestrate."""
    called = {c["tool"] for e in tpl.entries for c in e.calls}
    return sorted(n for n in called if n in tools and is_agent_tool(tools[n]))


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
