"""Subagents declared in the config: ``[config.agents.<name>]`` tables become tools.

A profile that lists the name in ``tools`` gets a tool that delegates a task to a
fresh agent built from the table at each call::

    [config.agents.explore]
    description = "Search the code base read-only; answers with file:line findings"
    profile = "qq"                     # model and endpoint (default: the caller's)
    tools = ["read", "ls", "grep"]     # default: the profile's tools, else the caller's
    system = "..."                     # default: the profile's, else one for the tools
    context = ["docs/cli.md"]          # files under the root, sent before the task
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
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .hooks import AgentHooks, MaxTurnsHook
from .permissions import Permissions
from .profiles import get_config, profile_names
from .tool_registry import RunContext, ToolInfo
from .types import Message, ToolResult

if TYPE_CHECKING:
    from .agent import Agent

KEYS = frozenset(
    {"description", "profile", "tools", "system", "context", "permissions", "max_turns", "timeout"}
)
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
    return spec


def make_subagent_tool(
    name: str, spec: dict[str, Any], profile: dict[str, Any] | None = None
) -> ToolInfo:
    """The tool for subagent *name* (a ``[config.agents.<name>]`` table).

    *profile* is the caller's merged profile; its ``[config.tool.*]`` settings
    configure the child's tools when the table names no profile of its own.
    """
    check_spec(name, spec)

    async def run(task: str, ctx: RunContext) -> ToolResult:
        from .agent import delegate

        parent = ctx.agent
        child = _build(spec, parent, profile)
        return await delegate(
            child,
            task,
            ctx,
            hooks=lambda caller: _hooks(spec, caller),
            prepare=lambda task, caller: _prepare(spec, task, caller),
        )

    return ToolInfo(
        name=name,
        description=spec["description"].strip(),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The task, with everything needed to do it: "
                    "the subagent does not see this conversation.",
                }
            },
            "required": ["task"],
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


def _prepare(spec: dict[str, Any], task: str, parent: "Agent") -> list[Message]:
    files = spec.get("context") or []
    if not files:
        return [Message(role="user", content=task)]
    root = Path(parent.root or ".").resolve()
    parts = []
    for name in files:
        path = (root / Path(name).expanduser()).resolve()
        text = path.read_text(encoding="utf-8", errors="replace")
        parts.append(f'<file path="{name}">\n{text}\n</file>')
    body = "\n\n".join(parts)
    return [Message(role="user", content=f"Context:\n\n{body}\n\nTask: {task}")]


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
