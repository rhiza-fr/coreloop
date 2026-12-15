"""Tool permissions: allow, ask or deny each tool call by tool name and path.

A ``Permissions`` hook checks every tool call before it runs::

    perms = Permissions(ask=["edit", "write", "bash"], deny=["*:~/.ssh/*"], asker=my_asker)
    agent = Agent(..., hooks=perms)

A rule is a tool name (``"edit"``; ``*`` and ``?`` match like in file names), optionally
followed by ``:`` and a path glob (``"edit:~/.coreloop/*"``). The path of a call is its
``path`` argument (``workdir`` for ``bash``), resolved against the agent's root; ``~`` and
relative paths in a rule are expanded the same way, and ``*`` also matches ``/``. A rule
with a path does not match a call without one.

A call is decided by:

1. any matching ``deny`` rule: denied;
2. else the most specific matching ``allow`` or ``ask`` rule: an exact path beats a
   glob, a glob beats a bare tool name, and on a tie ``ask`` wins;
3. else *default* (``"allow"``).

To ask, the hook awaits ``asker(Request)``. The ``Decision`` allows the call once,
allows it for the rest of the session (``always``: an exact ``allow`` rule is added), or
denies it with a *reason* the model reads. Without an asker, a call that needs asking
is denied. Calls made in parallel ask one at a time if the asker serialises them.
"""

import fnmatch
import os
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .hooks import AgentHooks, Deny, HookChain, ToolDecision
from .types import ToolCall

if TYPE_CHECKING:
    from .agent import Agent

Mode = Literal["allow", "ask", "deny"]
_PATH_ARGS = ("path", "workdir")


@dataclass(frozen=True)
class Request:
    """A tool call that needs the user's answer."""

    tool: str
    args: dict[str, Any]
    path: Path | None  # the resolved path the call touches, if it names one
    call: ToolCall | None = None


@dataclass(frozen=True)
class Decision:
    """The user's answer: *allow* the call, *always* for this session, or deny it with
    a *reason* for the model."""

    allow: bool
    always: bool = False
    reason: str = ""


Asker = Callable[[Request], Awaitable[Decision]]


@dataclass(frozen=True)
class Rule:
    """One rule: a tool-name pattern and an optional path pattern (absolute, expanded)."""

    mode: Mode
    tool: str
    path: str = ""

    @property
    def rank(self) -> int:
        """How specific the rule is: 0 any path, 1 a glob, 2 an exact path."""
        if not self.path:
            return 0
        return 1 if any(c in self.path for c in "*?[") else 2

    def matches(self, tool: str, path: Path | None) -> bool:
        if not fnmatch.fnmatchcase(tool, self.tool):
            return False
        if not self.path:
            return True
        return path is not None and fnmatch.fnmatch(str(path), self.path)


def _expand(pattern: str, root: Path) -> str:
    return os.path.abspath(root / os.path.expanduser(pattern))


@dataclass
class Permissions(AgentHooks):
    """Allow, ask or deny tool calls by rule (see the module docstring)."""

    allow: Iterable[str] = ()
    ask: Iterable[str] = ()
    deny: Iterable[str] = ()
    default: Mode = "allow"
    asker: Asker | None = None
    rules: list[tuple[Mode, str]] = field(init=False)

    def __post_init__(self) -> None:
        self.rules = [("deny", r) for r in self.deny]
        self.rules += [("ask", r) for r in self.ask]
        self.rules += [("allow", r) for r in self.allow]

    @classmethod
    def from_config(
        cls, settings: dict[str, Any] | None, asker: Asker | None = None
    ) -> "Permissions":
        """From a ``[config.permissions]`` table: ``default``, ``allow``, ``ask``, ``deny``."""
        s = settings or {}
        default = s.get("default", "allow")
        if default not in ("allow", "ask", "deny"):
            raise ValueError(f"permissions.default must be allow, ask or deny, not {default!r}")
        return cls(s.get("allow", ()), s.get("ask", ()), s.get("deny", ()), default, asker)

    @staticmethod
    def of(agent: "Agent") -> "Permissions | None":
        """The agent's ``Permissions`` hook (also inside a hook chain), or None."""
        todo: list[Any] = [getattr(agent, "hooks", None)]
        while todo:
            h = todo.pop()
            if isinstance(h, Permissions):
                return h
            if isinstance(h, HookChain):
                todo += h.hooks
        return None

    def add(self, mode: Mode, rule: str) -> None:
        """Add a rule, such as ``add("ask", "edit:~/.coreloop/*")``."""
        self.rules.append((mode, rule))

    def call_path(self, args: dict[str, Any], root: Path) -> Path | None:
        """The resolved path a call with *args* touches, if it names one."""
        for key in _PATH_ARGS:
            value = args.get(key)
            if isinstance(value, str) and value:
                return (root / os.path.expanduser(value)).resolve()
        return None

    def decide(self, tool: str, args: dict[str, Any], root: Path) -> tuple[Mode, Path | None]:
        """The mode for a call of *tool* with *args*, and the path it touches."""
        path = self.call_path(args, root)
        best: Rule | None = None
        for mode, text in self.rules:
            name, _, pattern = text.partition(":")
            rule = Rule(mode, name.strip(), _expand(pattern.strip(), root) if pattern else "")
            if not rule.matches(tool, path):
                continue
            if mode == "deny":
                return "deny", path
            if best is None or rule.rank > best.rank or (rule.rank == best.rank and mode == "ask"):
                best = rule
        return (best.mode if best else self.default), path

    async def on_before_tool(
        self, agent: "Agent", name: str, args: dict[str, Any], call: ToolCall
    ) -> ToolDecision:
        root = Path(agent.root or os.getcwd()).resolve()
        mode, path = self.decide(name, args, root)
        target = f"{name} on {path}" if path else name
        if mode == "allow":
            return None
        if mode == "deny":
            return Deny(f"Not run: the permission rules deny {target}.")
        if self.asker is None:
            return Deny(f"Not run: {target} needs the user's approval, and no one can be asked.")
        answer = await self.asker(Request(name, args, path, call))
        if answer.always:
            self.add("allow", f"{name}:{path}" if path else name)
        if answer.allow:
            return None
        if answer.reason:
            return Deny(f"Not run: the user declined and said: {answer.reason}")
        return Deny("Not run: the user declined.")
