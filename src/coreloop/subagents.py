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
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from .hooks import AgentHooks, MaxTurnsHook
from .permissions import Permissions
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
