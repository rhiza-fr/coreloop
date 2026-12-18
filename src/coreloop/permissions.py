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

The *protect* rules are deny rules added before the others; by default they cover
``~/.ssh``, ``~/.claude`` and coreloop's saved sessions, for every tool. A protect rule
that starts with ``!`` is an exception to them (not to ``deny`` rules): by default
``read``, ``ls`` and ``grep`` may reach Claude Code's ``skills``, ``agents``,
``commands``, ``output-styles`` and ``CLAUDE.md`` in ``~/.claude``.

A ``bash`` call is also checked by the paths its command names: ``~`` and ``$HOME``,
absolute paths (on Windows also Git Bash's ``/d/...``), and paths with a ``..`` part. A
``deny`` rule matching any of them denies the call, whether or not the path exists. A path
outside the root asks (a bare ``/x/y`` only if it or its parent directory exists, so a
regex or URL path does not), unless an ``allow`` rule with a path matches it (a bare
``allow = ["bash"]`` does not), so with no asker (``core -p``) it is denied. This catches
the obvious cases only: ``cd ..``, variables and ``python -c`` get past it.

To ask, the hook awaits ``asker(Request)``. The ``Decision`` allows the call once,
allows it for the rest of the session (``always``: an exact ``allow`` rule is added, or
for a call without a path a rule for the tool that also wins over a bare ``ask``), or
denies it with a *reason* the model reads. Without an asker, a call that needs asking
is denied. Calls made in parallel ask one at a time if the asker serialises them.
"""

import fnmatch
import glob
import os
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .hooks import AgentHooks, Deny, ToolDecision, find_hook
from .profiles import home_dir
from .types import ToolCall

if TYPE_CHECKING:
    from .agent import Agent

Mode = Literal["allow", "ask", "deny"]
# How a rule is kept in Permissions.rules: protect rules and their "!" exceptions apart.
# "always" is an allow rule from the user's answer, which wins a tie with ask.
Kind = Literal["protect", "except", "deny", "ask", "allow", "always"]
_TIE = {"allow": 0, "ask": 1, "always": 2}  # which kind wins between equally specific rules
# Appended to denials: models read an error as a problem to fix and try another route.
BOUNDARY = (
    "This is a boundary, not an error to work around: do not try to reach it with another"
    " tool, command or path; tell the user what you need instead."
)
_PATH_ARGS = ("path", "workdir")
# Words of a shell command: split at blanks, quotes and shell operators, and at = so
# --file=/x and VAR=/x give /x.
_WORD = re.compile(r"""[^\s'"`;|&<>()=]+""")


def default_protected() -> list[str]:
    """The default *protect* rules: SSH keys, Claude Code's files, coreloop's sessions;
    and ``!`` exceptions that let read, ls and grep reach Claude Code's skills, agents,
    commands, output styles and CLAUDE.md."""
    dirs = ["~/.ssh", "~/.claude", glob.escape(str(home_dir() / "sessions"))]
    rules = [rule for d in dirs for rule in (f"*:{d}", f"*:{d}/*")]
    shared = ["skills", "agents", "commands", "output-styles"]
    readable = [f"~/.claude/{d}{tail}" for d in shared for tail in ("", "/*")]
    readable.append("~/.claude/CLAUDE.md")
    return rules + [f"!{tool}:{p}" for tool in ("read", "ls", "grep") for p in readable]


def command_paths(command: str, cwd: Path, *, missing: bool = False) -> list[Path]:
    """The resolved paths a shell *command* names (see the module docstring). *missing*
    keeps a bare ``/x/y`` when neither it nor its parent exists."""
    # Also read the words as the shell joins them, so ~/".ssh" and ~/.s\sh are ~/.ssh.
    unquoted = re.sub(r"['\"]", "", command)
    unescaped = re.sub(r"\\(.)", r"\1", unquoted)
    texts = (command, unquoted, unescaped)
    words = dict.fromkeys(word for text in texts for word in _WORD.findall(text))
    paths = (_word_path(word, cwd, missing) for word in words)
    return [p for p in paths if p is not None]


def _word_path(word: str, cwd: Path, missing: bool) -> Path | None:
    word = re.sub(r"^\$\{?HOME\}?(?=/|$)", "~", word)
    if word == "~" or word.startswith("~/"):
        return Path(os.path.expanduser(word)).resolve()
    if re.match(r"[A-Za-z]:[\\/]", word):
        return Path(word).resolve()
    if word.startswith("/"):
        if word.startswith("/dev/"):
            return None
        mount = re.match(r"/([A-Za-z])(?:/(.*))?$", word)
        if os.name == "nt" and mount:  # Git Bash: /d/ai is D:\ai
            if mount[2] is None:
                return None  # /c, /F: a switch (cmd /c, taskkill /F), not a drive
            path = Path(f"{mount[1]}:/{mount[2]}").resolve()
        else:
            path = Path(word).resolve()
        if missing:
            return path
        parent = path.parent
        return path if path.exists() or (parent.exists() and parent != parent.parent) else None
    if ".." in re.split(r"[\\/]", word):
        return (cwd / word).resolve()
    return None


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
        literal = re.sub(r"\[[*?[]\]", "", self.path)  # without glob.escape()d characters
        return 1 if any(c in literal for c in "*?[") else 2

    def matches(self, tool: str, path: Path | None) -> bool:
        if not fnmatch.fnmatchcase(tool, self.tool):
            return False
        if not self.path:
            return True
        return path is not None and fnmatch.fnmatch(str(path), self.path)


def _expand(pattern: str, root: Path) -> str:
    """*pattern* as an absolute glob; *root* and the home directory are literal in it."""
    if re.match(r"~(?=[\\/]|$)", pattern):
        pattern = glob.escape(os.path.expanduser("~")) + pattern[1:]
    return os.path.abspath(os.path.join(glob.escape(str(root)), os.path.expanduser(pattern)))


@dataclass
class Permissions(AgentHooks):
    """Allow, ask or deny tool calls by rule (see the module docstring)."""

    allow: Iterable[str] = ()
    ask: Iterable[str] = ()
    deny: Iterable[str] = ()
    default: Mode = "allow"
    asker: Asker | None = None
    protect: Iterable[str] | None = None  # None: default_protected()
    rules: list[tuple[Kind, str]] = field(init=False)

    def __post_init__(self) -> None:
        # A bare string is one rule, not an iterable of one-letter rules.
        protect = default_protected() if self.protect is None else self.protect
        deny, ask, allow, protect = (
            [r] if isinstance(r, str) else r for r in (self.deny, self.ask, self.allow, protect)
        )
        self.rules = [("except", r[1:]) if r.startswith("!") else ("protect", r) for r in protect]
        self.rules += [("deny", r) for r in deny]
        self.rules += [("ask", r) for r in ask]
        self.rules += [("allow", r) for r in allow]

    @classmethod
    def from_config(
        cls, settings: dict[str, Any] | None, asker: Asker | None = None
    ) -> "Permissions":
        """From a ``[config.permissions]`` table: ``default``, ``allow``, ``ask``, ``deny``,
        ``protect``."""
        s = settings or {}
        default = s.get("default", "allow")
        if default not in ("allow", "ask", "deny"):
            raise ValueError(f"permissions.default must be allow, ask or deny, not {default!r}")
        return cls(
            s.get("allow", ()),
            s.get("ask", ()),
            s.get("deny", ()),
            default,
            asker,
            s.get("protect"),
        )

    @staticmethod
    def of(agent: "Agent") -> "Permissions | None":
        """The agent's ``Permissions`` hook (also inside a hook chain), or None."""
        return find_hook(getattr(agent, "hooks", None), Permissions)

    def add(self, mode: Kind, rule: str) -> None:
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
        best = self._match(tool, path, root)
        mode = best.mode if best else self.default
        command = args.get("command")
        if mode == "deny" or tool != "bash" or not isinstance(command, str):
            return mode, path
        for named in command_paths(command, path or root, missing=True):
            rule = self._match(tool, named, root)
            if rule and rule.mode == "deny":
                return "deny", named
        for named in command_paths(command, path or root):
            rule = self._match(tool, named, root)
            if named.is_relative_to(root) or (rule and rule.mode == "allow" and rule.rank):
                continue
            mode, path = "ask", named
        return mode, path

    def _match(self, tool: str, path: Path | None, root: Path) -> Rule | None:
        """The deciding rule for *tool* on *path*: a deny or a protect rule no exception
        lifts, else the most specific."""
        best: Rule | None = None
        best_key = (-1, -1)
        excepted: bool | None = None  # whether an exception matches, worked out once
        for kind, text in self.rules:
            if kind == "except":
                continue
            mode: Mode = "deny" if kind == "protect" else "allow" if kind == "always" else kind
            name, _, pattern = text.partition(":")
            rule = Rule(mode, name.strip(), _expand(pattern.strip(), root) if pattern else "")
            if not rule.matches(tool, path):
                continue
            if kind == "protect":
                if excepted is None:
                    excepted = self._excepted(tool, path, root)
                if not excepted:
                    return rule
                continue
            if mode == "deny":
                return rule
            if (key := (rule.rank, _TIE[kind])) > best_key:
                best, best_key = rule, key
        return best

    def _excepted(self, tool: str, path: Path | None, root: Path) -> bool:
        """Whether a ``!`` protect exception matches *tool* on *path*."""
        for kind, text in self.rules:
            if kind == "except":
                name, _, pattern = text.partition(":")
                rule = Rule(
                    "allow", name.strip(), _expand(pattern.strip(), root) if pattern else ""
                )
                if rule.matches(tool, path):
                    return True
        return False

    async def on_before_tool(
        self, agent: "Agent", name: str, args: dict[str, Any], call: ToolCall
    ) -> ToolDecision:
        root = Path(agent.root or os.getcwd()).resolve()
        mode, path = self.decide(name, args, root)
        target = f"{name} on {path}" if path else name
        if path and not path.is_relative_to(root):
            target += f", outside the project root {root}"
        if mode == "allow":
            return None
        if mode == "deny":
            return Deny(f"Not run: the permission rules deny {target}. {BOUNDARY}")
        if self.asker is None:
            return Deny(
                f"Not run: {target} needs the user's approval, and no one can be asked. {BOUNDARY}"
            )
        answer = await self.asker(Request(name, args, path, call))
        if answer.always:
            if path:
                self.add("allow", f"{name}:{glob.escape(str(path))}")
            else:
                self.add("always", name)
        if answer.allow:
            return None
        if answer.reason:
            return Deny(f"Not run: the user declined and said: {answer.reason}")
        return Deny("Not run: the user declined.")
