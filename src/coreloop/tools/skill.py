"""skill: the model loads a skill, Markdown instructions for a kind of task.

A skill is ``<dir>/<name>/SKILL.md`` or ``<dir>/<name>.md``, searched in the bundled
``coreloop/skills``, then ``~/.coreloop/skills``, then ``<root>/.coreloop/skills``
(later ones win). Optional frontmatter::

    ---
    name: review
    description: Review the uncommitted changes
    tools: read, grep
    ---

The tool's description lists the skills found when it is built. Loading one returns its
text. Adding the ``tools`` a skill names is the front end's job (the ``core`` REPL asks
first for a project's skill): it sets ``SkillLoader.opener``. Without one the text comes
back with a note naming the tools the session lacks.
"""

import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import __version__
from ..tool_registry import RunContext, ToolInfo
from ._shared import _fail, _make_tool_info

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
    """Read a skill file; None if it cannot be read or its name is not valid."""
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


def project_skills_dir(root: str | Path | None = None) -> Path | None:
    """The project's skills folder: ``.coreloop/skills`` in *root*, by default the working
    directory. None when that is the user's own folder (a root of ``~``)."""
    from ..profiles import home_dir

    project = Path(root or os.getcwd()) / ".coreloop" / "skills"
    return None if project.resolve() == (home_dir() / "skills").resolve() else project


def skill_dirs(root: str | Path | None = None) -> list[Path]:
    """Where skills are looked up, lowest precedence first."""
    from ..profiles import home_dir

    project = project_skills_dir(root)
    return [BUNDLED, home_dir() / "skills", *([project] if project else [])]


def scan_skills(dirs: list[Path]) -> list[tuple[Path, Skill | None]]:
    """Every skill file in *dirs*, in lookup order, with its skill (None if unusable)."""
    found: list[tuple[Path, Skill | None]] = []
    for d in dirs:
        if d.is_dir():
            paths = sorted(d.glob("*/SKILL.md")) + sorted(d.glob("*.md"))
            found += [(path, parse_skill(path)) for path in paths]
    return found


def discover_skills(dirs: list[Path]) -> dict[str, Skill]:
    """Skills in *dirs* by name; a later directory replaces an earlier one's skill."""
    return {skill.name: skill for _, skill in scan_skills(dirs) if skill is not None}


def fill(skill: Skill, values: dict[str, str]) -> str:
    """The skill's text with its ``{coreloop:<key>}`` placeholders filled from *values*."""
    return re.sub(r"\{coreloop:(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), skill.body)


def placeholders(agent: Any) -> dict[str, str]:
    """The placeholder values an agent alone gives: version, home, root, package_dir,
    model, tools."""
    from ..profiles import home_dir

    return {
        "version": __version__,
        "home": str(home_dir()),
        "root": str(Path(agent.root or os.getcwd()).resolve()),
        "package_dir": str(BUNDLED.parent),
        "model": str(agent.model),
        "tools": ", ".join(agent.tools) or "none",
    }


SkillOpener = Callable[[Skill, Any], Awaitable[str]]
_INTRO = (
    "Load a skill: instructions for a kind of task, from the user or the project. When one "
    "fits the task, load it before you start and follow it. Loading one may add the tools "
    "it needs."
)


class SkillLoader:
    """The skills found in *root* and the optional front-end *opener*; ``skill`` is the
    tool function."""

    def __init__(self, root: str | Path | None = None, opener: SkillOpener | None = None):
        self.root = root
        self.opener = opener
        self.skills = discover_skills(skill_dirs(root))

    def description(self) -> str:
        """The tool description: what a skill is, then each skill's name and description."""
        listing = "\n".join(f"- {s.name}: {s.description}" for s in self.skills.values())
        return f"{_INTRO}\n\nSkills:\n{listing or '(none)'}"

    async def skill(self, name: str, ctx: RunContext) -> str:
        """Load a skill.

        Parameters
        ----------
        name : str
            The skill's name, from the list.
        """
        found = self.skills.get(name)
        if found is None:
            return _fail(f"No skill named {name}. Skills: {', '.join(sorted(self.skills))}")
        if self.opener is not None:
            return await self.opener(found, ctx.agent)
        text = f'<skill name="{name}">\n{fill(found, placeholders(ctx.agent))}\n</skill>'
        if missing := [t for t in found.tools if t not in ctx.agent.tools]:
            text += f"\nThis skill expects tools this session lacks: {', '.join(missing)}."
        return text

    @staticmethod
    def of(agent: Any) -> "SkillLoader | None":
        """The ``SkillLoader`` behind the agent's ``skill`` tool, or None."""
        info = getattr(agent, "tools", {}).get("skill")
        owner = getattr(getattr(info, "fn", None), "__self__", None)
        return owner if isinstance(owner, SkillLoader) else None


def make_skill_tool(root: str | Path | None = None) -> ToolInfo:
    """Build the ``skill`` tool for the skills in *root* (and the bundled and user ones)."""
    loader = SkillLoader(root)
    info = _make_tool_info(loader.skill, parallel_safe=False)
    info.description = loader.description()
    return info
