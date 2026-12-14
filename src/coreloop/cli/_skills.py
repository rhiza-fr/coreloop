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
teaches the model how coreloop is configured and extended, and brings two tools to
do it: ``coreloop_config`` and ``coreloop_extensions``.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import __version__, tool_registry
from ..profiles import config_path
from ..tool_registry import ToolInfo, list_tools
from ..tools._shared import _make_tool_info
from ..toolset import load_plugins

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
    from ._tui import home_dir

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
    from ._tui import home_dir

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
    """Add the tools a skill needs to the agent (the ``coreloop_*`` self tools, or
    any tool name ``build_tools`` knows). With *ask*, for a project's skill (from a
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
            agent.tools.update({t.name: t for t in build_tools([name], agent.root, repl.profile)})
    return True


# -- the self tools -----------------------------------------------------------


def make_self_tools(repl: "_Repl") -> list[ToolInfo]:
    """``coreloop_config`` and ``coreloop_extensions``: let the model read and change
    coreloop's own configuration, plugins and skills. Every change asks the user
    first (in the terminal UI; without one, changes are refused)."""
    from . import _config
    from ._tui import home_dir

    async def approve(question: str, preview: str = "", lexer: str = "toml") -> bool:
        ui = repl.ui
        if ui is None:
            return False
        if preview:
            from rich.syntax import Syntax

            ui.print(Syntax(preview, lexer, theme="ansi_dark", word_wrap=True))
        return await ui.confirm(question)

    async def coreloop_config(
        action: str, profile: str = "", key: str = "", value: str = ""
    ) -> str:
        """Read or change coreloop's config file (profiles and settings).

        Parameters
        ----------
        action : str
            "show" (the whole file, secrets hidden), "set" (key = value in a profile),
            "unset" (remove a key), "add_profile" (new profile; value is a TOML inline
            table such as {model = "x", base_url = "http://..."}), "use" (make the
            profile the default one).
        profile : str
            Profile name for set, unset, add_profile and use.
        key : str
            Key in the profile, dotted for nested settings: "model", "tools",
            "config.tool.read.max_lines".
        value : str
            A TOML value: "120", "true", '["read", "ls"]', or a plain string.
        """
        path = _config.config_file()
        doc = _config.load(path)
        if action == "show":
            import tomlkit

            text = tomlkit.dumps(_config.redact(doc.unwrap()))
            return f"# {path}\n{text}"
        if action not in ("set", "unset", "add_profile", "use"):
            return f"Unknown action {action!r}: use show, set, unset, add_profile or use."
        if not profile:
            return "Name the profile."
        if action == "set":
            if not key:
                return "Name the key."
            parsed = _config.parse_value(value)
            if _config.is_secret(key, value) or _config.redact(parsed, key) != parsed:
                return "Refused: write secrets as {{ENV_VAR}} references, not literal values."
            _config.set_value(doc, profile, key, parsed)
            what = f"set {key} = {value} in profile {profile}"
        elif action == "unset":
            if not _config.unset_value(doc, profile, key):
                return f"{key} is not set in profile {profile}."
            what = f"remove {key} from profile {profile}"
        elif action == "add_profile":
            values = _config.parse_value(value or "{}")
            if not isinstance(values, dict):
                return 'value must be a TOML inline table: {model = "x"}'
            if _config.redact(values) != values:
                return "Refused: write secrets as {{ENV_VAR}} references, not literal values."
            _config.add_profile(doc, profile, values)
            what = f"add profile {profile}"
        else:
            _config.use_profile(doc, profile)
            what = f"make {profile} the default profile"
        if not await approve(f"Config: {what}?", _config.format_profile(doc, profile)):
            return "The user declined the change."
        _config.save(doc, path)
        return f"Done: {what} in {path}. It applies from the next start (or /profile {profile})."

    async def coreloop_extensions(
        action: str, kind: str = "", name: str = "", content: str = ""
    ) -> str:
        """List, read or write coreloop plugins (Python) and skills (Markdown).

        Parameters
        ----------
        action : str
            "list", "read" or "write".
        kind : str
            "plugin" or "skill" (for read and write).
        name : str
            File name without extension: letters, digits, "_" and "-".
        content : str
            For write: the whole file. A plugin is a Python module that registers
            @tool functions and slash commands; a skill is Markdown with name and
            description frontmatter.
        """
        plugins_dir, skills_dir = home_dir() / "plugins", home_dir() / "skills"
        if action == "list":
            lines = [f"Plugins ({plugins_dir}):"]
            lines += [f"  {p.stem}" for p in sorted(plugins_dir.glob("*.py"))] or ["  none"]
            lines.append("Skills:")
            for s in discover_skills(skill_dirs(repl.agent.root)).values():
                lines.append(f"  {s.name}: {s.description}  ({s.path})")
            return "\n".join(lines)
        if kind not in ("plugin", "skill") or not re.fullmatch(r"[A-Za-z0-9_-]+", name or ""):
            return 'Give kind ("plugin" or "skill") and a name of letters, digits, "_" and "-".'
        if kind == "skill" and not _NAME.fullmatch(name):
            return 'A skill name is its command: lower-case letters, digits, "_" and "-".'
        if kind == "plugin":
            path = plugins_dir / f"{name.replace('-', '_')}.py"
        else:
            path = skills_dir / name / "SKILL.md"
        if action == "read":
            if not path.exists() and kind == "skill":
                bundled = discover_skills([BUNDLED]).get(name)
                path = bundled.path if bundled else path
            return path.read_text(encoding="utf-8") if path.exists() else f"{path} does not exist."
        if action != "write":
            return f"Unknown action {action!r}: use list, read or write."
        if kind == "plugin":
            try:
                compile(content, str(path), "exec")
            except SyntaxError as exc:
                return f"Not written: syntax error on line {exc.lineno}: {exc.msg}"
        verb = "Replace" if path.exists() else "Create"
        lexer = "python" if kind == "plugin" else "markdown"
        question = f"{verb} {kind} {path}?"
        if kind == "plugin":
            question = f"{verb} plugin {path}, load it now and at every start?"
        if not await approve(question, content, lexer):
            return "The user declined the change."
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        if kind == "skill":
            skill = parse_skill(path)
            repl.builtins.update(skill_commands(repl))
            if skill is None:
                return f"Wrote {path}, but its frontmatter name is not a valid command."
            if "/" + skill.name in RESERVED:
                return f"Wrote {path}, but /{skill.name} is a REPL command: rename the skill."
            return f"Wrote {path}. /{skill.name} is available now."
        return activate_plugin(repl, path)

    return [
        _make_tool_info(coreloop_config, parallel_safe=False),
        _make_tool_info(coreloop_extensions, parallel_safe=False),
    ]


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
        return f"Wrote {path}, but importing it failed: {type(exc).__name__}: {exc}"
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
        f"Wrote and loaded {path}; it is in [profiles.default] plugins, so it loads at "
        f"every start.{tools} Commands it adds work now. To enable its tools at every "
        "start, add them to a profile's tools."
    )
