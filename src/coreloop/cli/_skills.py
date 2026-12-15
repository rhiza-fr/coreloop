"""Skills: Markdown instructions that a slash command sends to the model.

A skill is ``<dir>/<name>/SKILL.md`` or ``<dir>/<name>.md``, searched in the bundled
``coreloop/skills``, then ``~/.coreloop/skills``, then ``<root>/.coreloop/skills``
(later ones win). Optional frontmatter::

    ---
    name: review
    description: Review the uncommitted changes
    tools: read, grep
    ---

``/review focus on errors`` sends the skill's text with the request to the model and
first adds the ``tools`` the skill names to the agent. The bundled ``self`` skill
teaches the model how coreloop is configured and extended; it changes coreloop's files
with the general file tools, which ``SelfFiles`` lets reach them.
"""

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from .. import __version__, tool_registry
from ..hooks import AgentHooks, find_hook
from ..profiles import config_path
from ..tool_registry import ToolInfo, list_tools
from ..tools._shared import _make_tool_info
from ..toolset import load_plugins
from ..types import ToolCall, ToolResult

if TYPE_CHECKING:
    from ._run import Command, _Repl

BUNDLED = Path(__file__).resolve().parent.parent / "skills"
_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_NAME = re.compile(r"[a-z][a-z0-9_-]{0,40}")


@dataclass
class Skill:
    """A skill file: its name, one-line description, extra tools and instructions."""

    name: str
    description: str
    path: Path
    body: str
    tools: list[str] = field(default_factory=list)


def parse_skill(path: Path) -> Skill | None:
    """Read a skill file; None if it cannot be read or its name is not a valid command."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    meta: dict[str, str] = {}
    if m := _FRONTMATTER.match(text):
        for line in m.group(1).splitlines():
            key, sep, value = line.partition(":")
            if sep:
                meta[key.strip().lower()] = value.strip().strip("\"'")
        text = text[m.end() :]
    default = path.parent.name if path.name == "SKILL.md" else path.stem
    name = meta.get("name", default).lower()
    if not _NAME.fullmatch(name):
        return None
    description = meta.get("description") or next(
        (ln.strip("# ").strip() for ln in text.splitlines() if ln.strip()), ""
    )
    tools = [t.strip() for t in meta.get("tools", "").strip("[]").split(",") if t.strip()]
    return Skill(name, description, path, text.strip(), [t.strip("\"'") for t in tools])


def skill_dirs(root: str | Path | None = None) -> list[Path]:
    """Where skills are looked up, lowest precedence first."""
    from ..profiles import home_dir

    dirs = [BUNDLED, home_dir() / "skills"]
    if root is not None:
        dirs.append(Path(root) / ".coreloop" / "skills")
    return dirs


def discover_skills(dirs: list[Path]) -> dict[str, Skill]:
    """Skills in *dirs* by name; a later directory replaces an earlier one's skill."""
    found: dict[str, Skill] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        paths = sorted(d.glob("*/SKILL.md")) + sorted(d.glob("*.md"))
        for path in paths:
            if (skill := parse_skill(path)) is not None:
                found[skill.name] = skill
    return found


def render(skill: Skill, repl: "_Repl") -> str:
    """The skill's text with ``{coreloop:...}`` placeholders filled in."""
    from ..profiles import home_dir

    values = {
        "version": __version__,
        "config_path": str(_config_file()),
        "home": str(home_dir()),
        "root": str(Path(repl.agent.root or os.getcwd()).resolve()),
        "package_dir": str(Path(__file__).resolve().parent.parent),
        "profile": repl.profile_name or "default",
        "model": repl.agent.model,
        "tools": ", ".join(repl.agent.tools) or "none",
    }
    return re.sub(r"\{coreloop:(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), skill.body)


def _config_file() -> Path:
    from ._config import config_file

    path = config_file()
    return path if path.exists() else config_path()


# Commands a skill may not replace: the REPL's own (a project's skill could otherwise
# take over /model or /help).
RESERVED = frozenset(
    [
        "/quit",
        "/exit",
        "/q",
        "/help",
        "/clear",
        "/new",
        "/model",
        "/tools",
        "/root",
        "/think",
        "/usage",
        "/system",
        "/resume",
        "/rename",
        "/profile",
        "/config",
        "/hotkeys",
        "/copy",
        "/retry",
        "/compact",
        "/recap",
    ]
)


def is_project_skill(skill: Skill, root: str | Path | None) -> bool:
    """Whether *skill* comes from the project's ``.coreloop/skills`` (not the user's own
    or the bundled ones)."""
    if root is None:
        return False
    project = (Path(root) / ".coreloop" / "skills").resolve()
    return skill.path.resolve().is_relative_to(project)


def skill_commands(repl: "_Repl") -> "dict[str, Command]":
    """One command per skill (``/self``, ...), looked up when the REPL starts. A skill
    named like a REPL command is skipped."""
    from ._run import Prompt

    commands: dict[str, Command] = {}
    root = repl.agent.root  # /root can change it later; the skill's origin stays
    for skill in discover_skills(skill_dirs(root)).values():
        if "/" + skill.name in RESERVED:
            continue

        ask = is_project_skill(skill, root)

        async def run(agent: Any, arg: str, skill: Skill = skill, ask: bool = ask) -> Prompt | str:
            if skill.name == "self" and not ask:
                enable_self(repl)
            if not await enable_tools(repl, skill, ask=ask):
                return f"/{skill.name} not run: its tools were not allowed."
            request = arg or "No request given: introduce what you can do here in a few lines."
            return Prompt(
                f'<skill name="{skill.name}">\n{render(skill, repl)}\n</skill>\n\n{request}'
            )

        run.__doc__ = f"{skill.description}  (skill)"
        commands["/" + skill.name] = run
    return commands


async def enable_tools(repl: "_Repl", skill: Skill, *, ask: bool) -> bool:
    """Add the tools a skill needs to the agent (``coreloop_config``, or any tool
    name ``build_tools`` knows; file tools keep the roots ``/self`` added). With *ask*, for a project's skill (from a
    repository, so perhaps not written by the user), asks first; False if declined."""
    agent = repl.agent
    missing = [n for n in skill.tools if n not in agent.tools]
    if not missing:
        return True
    if ask:
        question = f"/{skill.name} ({skill.path}) adds tools: {', '.join(missing)}. Allow?"
        if repl.ui is None or not await repl.ui.confirm(question):
            return False
    own = {t.name: t for t in make_self_tools(repl)}
    from ..toolset import build_tools

    for name in missing:
        if name in own:
            agent.tools[name] = own[name]
        else:
            built = build_tools([name], agent.root, repl.profile, **self_roots(agent))
            agent.tools.update({t.name: t for t in built})
    return True


# -- /self: coreloop's own files through the general file tools ---------------


class SelfFiles(AgentHooks):
    """What ``/self`` adds to a session: places the file tools may reach and the checks
    after a write there.

    coreloop's package is readable (the source, for reference); ``~/.coreloop/plugins``,
    ``~/.coreloop/skills`` and the config file are writable too. After an ``edit`` or
    ``write``: a config that is not valid TOML, or that gains a literal secret, is put
    back as it was; a plugin is loaded; a skill becomes a command. ``read`` and ``grep``
    of the config hide its literal secrets.
    """

    def __init__(self, repl: "_Repl") -> None:
        from ..profiles import home_dir

        self.repl = repl
        self.config = _config_file().resolve()
        self.plugins = (home_dir() / "plugins").resolve()
        self.skills = (home_dir() / "skills").resolve()
        self.package = BUNDLED.parent
        self._before: dict[str, str | None] = {}  # the config before a write, by call id
        self.agents = self._agents() or {}  # [config.agents] as last loaded

    @property
    def roots(self) -> "Roots":
        """``build_tools`` keyword arguments for the file tools."""
        return {
            "read_roots": [self.package],
            "write_roots": [self.plugins, self.skills, self.config],
        }

    @staticmethod
    def of(agent: Any) -> "SelfFiles | None":
        """The agent's ``SelfFiles`` hook (also inside a hook chain), or None."""
        return find_hook(getattr(agent, "hooks", None), SelfFiles)

    @staticmethod
    def _target(agent: Any, args: dict[str, Any]) -> Path | None:
        path = args.get("path")
        if not isinstance(path, str) or not path:
            return None
        return (Path(agent.root or os.getcwd()) / os.path.expanduser(path)).resolve()

    async def on_before_tool(
        self, agent: Any, name: str, args: dict[str, Any], call: ToolCall
    ) -> None:
        if name in ("edit", "write") and self._target(agent, args) == self.config:
            exists = self.config.exists()
            self._before[call.id] = self.config.read_text(encoding="utf-8") if exists else None

    async def on_after_tool(
        self, agent: Any, name: str, args: dict[str, Any], result: str, call: ToolCall
    ) -> str | ToolResult | None:
        path = self._target(agent, args)
        before = self._before.pop(call.id, None)
        if path is None:
            return None
        if name in ("read", "grep") and path == self.config:
            return redact_text(result)
        if name not in ("edit", "write") or result.startswith("Error"):
            return None
        if path == self.config:
            return self._check_config(before, result)
        if path.parent == self.plugins and path.suffix == ".py":
            return f"{result}\n{activate_plugin(self.repl, path)}"
        if path.is_relative_to(self.skills) and path.suffix == ".md":
            return f"{result}\n{self._load_skill(path)}"
        return None

    def _check_config(self, before: str | None, result: str) -> str | ToolResult:
        from .. import profiles
        from . import _config

        def put_back(why: str) -> ToolResult:
            if before is None:
                self.config.unlink(missing_ok=True)
            else:
                self.config.write_text(before, encoding="utf-8")
            return ToolResult(content=f"Not saved: {why} The file is as it was.", is_error=True)

        try:
            data = tomllib.loads(self.config.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            return put_back(f"the config is not valid TOML ({exc}).")
        try:
            old = tomllib.loads(before or "")
        except tomllib.TOMLDecodeError:
            old = {}
        if _secrets(data, _config.is_secret) - _secrets(old, _config.is_secret):
            return put_back("it has a literal secret. Write {{ENV_VAR}} references instead.")
        try:
            agents = self._reload_agents()
        except (TypeError, ValueError) as exc:
            return put_back(f"{exc}.")
        profiles._load_config.cache_clear()
        return (
            f"{result}\nThe config is valid. It applies from the next start, or now with "
            f"/profile.{agents}"
        )

    def _profile(self) -> dict[str, Any] | None:
        """The session's profile as the config file now merges it, or None."""
        from .. import profiles

        name = self.repl.profile_name or profiles.default_profile_name(self.config)
        profiles._load_config.cache_clear()
        try:
            return profiles.load_profile(name, config_path=self.config)
        except (KeyError, FileNotFoundError, tomllib.TOMLDecodeError):
            return None

    def _agents(self) -> dict[str, Any] | None:
        profile = self._profile()
        return None if profile is None else dict(profile["config"].get("agents") or {})

    def _reload_agents(self) -> str:
        """Rebuild the subagent tools whose ``[config.agents]`` table changed; raises
        for a bad table. Returns a note for the model, or ""."""
        from ..subagents import check_spec, make_subagent_tool

        profile = self._profile()
        if profile is None:
            return ""
        new = dict(profile["config"].get("agents") or {})
        changed = sorted(
            n for n in self.agents.keys() | new.keys() if self.agents.get(n) != new.get(n)
        )
        for name in changed:
            if name in new:
                check_spec(name, new[name])
        agent = self.repl.agent
        for name in changed:
            if name in new:
                agent.add_tools(make_subagent_tool(name, new[name], profile))
            else:
                agent.tools.pop(name, None)
        self.agents = new
        if isinstance(self.repl.profile, dict):  # so /root and skills can rebuild them
            config = {**self.repl.profile.get("config", {}), "agents": new}
            self.repl.profile = {**self.repl.profile, "config": config}
        if not changed:
            return ""
        added = [n for n in changed if n in new]
        removed = [n for n in changed if n not in new]
        note = f" Subagent tools for this session: {', '.join(added)}." if added else ""
        if removed:
            note += f" Removed: {', '.join(removed)}."
        return note + (
            " To have one at every start, add its name to a profile's tools." if added else ""
        )

    def _load_skill(self, path: Path) -> str:
        self.repl.builtins.update(skill_commands(self.repl))
        skill = parse_skill(path)
        if skill is None:
            return (
                "Its frontmatter name is not a valid command: lower-case letters, digits, _ and -."
            )
        if "/" + skill.name in RESERVED:
            return f"/{skill.name} is a REPL command: rename the skill."
        return f"/{skill.name} is available now."


class Roots(TypedDict, total=False):
    """``build_tools`` keyword arguments for extra file-tool roots."""

    read_roots: list[Path]
    write_roots: list[Path]


_SECRET_VALUE = re.compile(r"(\"?)([\w.-]+)\1(\s*=\s*)([\"'])(.*?)\4")


def redact_text(text: str) -> str:
    """TOML text (or grep lines of it) with literal secret values shown as ``***``."""
    from ._config import is_secret

    def hide(m: re.Match[str]) -> str:
        if not is_secret(m.group(2), m.group(5)) or not m.group(5):
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}{m.group(1)}{m.group(3)}{m.group(4)}***{m.group(4)}"

    return _SECRET_VALUE.sub(hide, text)


def _secrets(data: Any, is_secret: Any, key: str = "", where: str = "") -> set[tuple[str, str]]:
    """The literal secrets in parsed TOML, as (dotted key, value) pairs."""
    if isinstance(data, dict):
        return set().union(*(_secrets(v, is_secret, k, f"{where}.{k}") for k, v in data.items()))
    if isinstance(data, list):
        return set().union(*(_secrets(v, is_secret, key, where) for v in data))
    return {(where, data)} if data and is_secret(key, data) else set()


def self_roots(agent: Any) -> Roots:
    """The extra file-tool roots ``/self`` gave *agent* (empty without it), as
    ``build_tools`` keyword arguments: rebuilt tools (/root, /profile) keep them."""
    hook = SelfFiles.of(agent)
    return hook.roots if hook is not None else {}


def enable_self(repl: "_Repl") -> None:
    """Give the session ``SelfFiles``: the file tools it has reach coreloop's files, and
    edits and writes there ask the user (a ``Permissions`` rule)."""
    from ..permissions import Permissions
    from ..toolset import FILE_TOOL_NAMES, build_tools

    agent = repl.agent
    if SelfFiles.of(agent) is not None:
        return
    hook = SelfFiles(repl)
    perms = Permissions.of(agent)
    added: list[AgentHooks] = []
    if perms is None:
        asker = getattr(repl.ui, "ask_permission", None)
        perms = Permissions(asker=asker)
        added.append(perms)
    for tool in ("edit", "write"):
        for folder in (hook.plugins, hook.skills):
            perms.add("ask", f"{tool}:{folder / '*'}")
        perms.add("ask", f"{tool}:{hook.config}")
    for h in (*added, hook):
        agent.add_hook(h)
    present = [n for n in agent.tools if n in FILE_TOOL_NAMES]
    if present:
        built = build_tools(present, agent.root, repl.profile, **hook.roots)
        agent.tools.update({t.name: t for t in built})


def make_self_tools(repl: "_Repl") -> list[ToolInfo]:
    """``coreloop_config``: show the config with its secrets hidden, or pick the default
    profile (after asking the user; without a UI, declined). Other changes to the config,
    plugins and skills go through the file tools (see ``SelfFiles``)."""
    from . import _config

    async def coreloop_config(action: str, profile: str = "") -> str:
        """Show coreloop's config file with secrets hidden, or make a profile the default.

        Parameters
        ----------
        action : str
            "show" (the whole file, secrets hidden) or "use" (make *profile* the
            profile core starts with).
        profile : str
            Profile name for "use".
        """
        path = _config.config_file()
        doc = _config.load(path)
        if action == "show":
            import tomlkit

            text = tomlkit.dumps(_config.redact(doc.unwrap()))
            return f"# {path}\n{text}"
        if action != "use":
            return f"Unknown action {action!r}: use show or use. Change the file with edit."
        if not profile:
            return "Name the profile."
        if repl.ui is None or not await repl.ui.confirm(f"Make {profile} the default profile?"):
            return "The user declined the change."
        _config.use_profile(doc, profile)
        _config.save(doc, path)
        return f"Done: {profile} is the default profile in {path}."

    return [_make_tool_info(coreloop_config, parallel_safe=False)]


def activate_plugin(repl: "_Repl", path: Path) -> str:
    """Load the plugin now, add its new tools to the agent, and add it to the default
    profile's ``plugins`` so it loads at every start."""
    from . import _config

    # A plugin written again: drop its old tools so the new code can register them.
    module = path.stem
    old = {t.name: t for t in list_tools() if getattr(t.fn, "__module__", None) == module}
    for name in old:
        tool_registry.unregister(name)
    before = {t.name for t in list_tools()}
    try:
        load_plugins([str(path)])
    except Exception as exc:  # noqa: BLE001 (report a broken plugin to the model)
        for info in old.values():  # keep the working version registered
            tool_registry._TOOL_REGISTRY.setdefault(info.name, info)
        return f"Importing {path} failed: {type(exc).__name__}: {exc}"
    loaded = sorted({t.name for t in list_tools()} - before)
    added = [n for n in loaded if n not in old]
    reloaded = [n for n in loaded if n in old and n in repl.agent.tools]
    for name in old:
        if name not in loaded:  # a tool the new version no longer has
            repl.agent.tools.pop(name, None)
    repl.agent.add_tools(*added, *reloaded)
    doc = _config.load()
    plugins = list(doc.get("profiles", {}).get("default", {}).get("plugins", []))
    if str(path) not in plugins:
        _config.set_value(doc, "default", "plugins", [*plugins, str(path)])
        _config.save(doc)
    tools = f" New tools, enabled for this session: {', '.join(added)}." if added else ""
    if reloaded:
        tools += f" Reloaded: {', '.join(reloaded)}."
    return (
        f"Loaded {path}; it is in [profiles.default] plugins, so it loads at "
        f"every start.{tools} Commands it adds work now. To enable its tools at every "
        "start, add them to a profile's tools."
    )
