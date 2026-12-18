"""Build tool sets from names and profile settings, and load plugin modules.

`build_tools` is what both `Agent` and the `core` CLI use to turn tool names into
`ToolInfo` objects, so a profile builds the same tools in either.
"""

import importlib
import importlib.util
import os
import platform
import sys
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from .profiles import get_config
from .tool_registry import ToolInfo, get_tool

FILE_TOOL_NAMES = frozenset({"read", "ls", "edit", "write", "grep"})
WEB_TOOL_NAMES = frozenset({"web_search", "web_fetch"})
BUILTIN_TOOL_NAMES = (
    FILE_TOOL_NAMES
    | WEB_TOOL_NAMES
    | {
        "bash",
        "python",
        "ask_user",
        "subagent",
        "skill",
    }
)

# make_tools() keyword -> [config] key. Only keys present in the profile are passed,
# so the factory defaults apply otherwise.
_FILE_SETTINGS = {
    "read_max_lines": "tool.read.max_lines",
    "read_max_bytes": "tool.read.max_bytes",
    "ls_max_entries": "tool.ls.max_entries",
    "edit_max_bytes": "tool.edit.max_bytes",
    "search_max_chars": "tool.grep.max_chars",
    "search_timeout": "tool.grep.timeout",
}
_BASH_SETTINGS = {
    "max_chars": "tool.bash.max_chars",
    "max_raw_bytes": "tool.bash.max_raw_bytes",
    "default_timeout": "tool.bash.default_timeout",
    "max_timeout": "tool.bash.max_timeout",
    "dangerous_patterns": "tool.bash.dangerous_patterns",
}

# Rules for the default system prompt, included only when the tool they mention is enabled.
_TOOL_RULES = {
    "write": "To create a file or change a short file, write the whole new file with write.",
    "edit": "Use edit for small changes to long files. old_text must match the file exactly, "
    "including indentation, and appear exactly once.",
    "bash": "Use bash to run code and tests and check your work.",
    "subagent": "Use subagent for a self-contained side task, or several at once; its task must "
    "say everything it needs, since it does not see this conversation.",
    "ask_user": "When you cannot go on without the user's decision, ask with ask_user. "
    "Otherwise do not stop to ask.",
}
# Tools that can change files, and tools that can read them.
_CHANGING_TOOLS = frozenset({"edit", "write", "bash", "python"})
_READING_TOOLS = frozenset({"read", "bash", "python"})


def _settings(profile: dict[str, Any] | None, keys: dict[str, str]) -> dict[str, Any]:
    if profile is None:
        return {}
    found = {kw: get_config(key, profile) for kw, key in keys.items()}
    return {kw: v for kw, v in found.items() if v is not None}


def split_names(names: str | Iterable[str]) -> list[str]:
    """Split a comma-separated string (or clean a list) into tool names."""
    items = names.split(",") if isinstance(names, str) else names
    return [n.strip() for n in items if n.strip()]


def build_tools(
    tools: "str | Sequence[str | ToolInfo]",
    root: str | Path | None = None,
    profile: dict[str, Any] | None = None,
    *,
    searxng_url: str | None = None,
    read_roots: Sequence[str | Path] = (),
    write_roots: Sequence[str | Path] = (),
) -> list[ToolInfo]:
    """Resolve tool names and ``ToolInfo`` objects into a list of tools.

    *tools* is a comma-separated string or a list mixing names and ``ToolInfo``.
    Names resolve to built-in tools (file tools and bash scoped to *root*), then to
    the profile's subagents (``[config.agents.<name>]``, see ``coreloop.subagents``),
    then to globally registered ``@tool`` functions. *profile* is a merged profile from
    ``load_profile()``; its ``[config.tool.*]`` settings configure the built-ins.
    Later entries win on name collisions. *read_roots* and *write_roots* give the file
    tools more places (see ``make_tools``). Raises ``ValueError`` for an unknown name
    and ``ImportError`` when web tools are asked for without the ``[web]`` extra.
    """
    items: list[str | ToolInfo] = (
        list(split_names(tools)) if isinstance(tools, str) else list(tools)
    )
    names = {i for i in items if isinstance(i, str)}
    built: dict[str, ToolInfo] = {}

    if names & FILE_TOOL_NAMES:
        from .tools import make_tools

        settings = _settings(profile, _FILE_SETTINGS)
        files = make_tools(root, read_roots=read_roots, write_roots=write_roots, **settings)
        built |= {t.name: t for t in files}
    if "bash" in names:
        from .tools.bash import make_bash_tool

        workdir = str(Path(root).resolve()) if root else "."
        built["bash"] = make_bash_tool(workdir, **_settings(profile, _BASH_SETTINGS))
    if "ask_user" in names:
        from .tools.ask import make_ask_tool

        built["ask_user"] = make_ask_tool()
    if "skill" in names:
        from .tools.skill import make_skill_tool

        built["skill"] = make_skill_tool(root)
    if "subagent" in names:
        from .subagents import make_adhoc_subagent_tool

        built["subagent"] = make_adhoc_subagent_tool(profile)
    if "python" in names:
        from .tools.code import make_code_tool

        built["python"] = make_code_tool(
            **_settings(profile, {"max_chars": "tool.python.max_chars"})
        )
    if names & WEB_TOOL_NAMES:
        try:
            from .web_tools import make_web_tools
        except ImportError as exc:
            msg = 'web_search and web_fetch need the web extra: pip install "coreloop[web]"'
            raise ImportError(msg) from exc
        url = searxng_url or get_config("tool.web_search.url", profile)
        max_chars = get_config("tool.web_fetch.max_chars", profile)
        built |= {t.name: t for t in make_web_tools(searxng_url=url, max_chars=max_chars)}

    agents = (get_config("agents", profile) or {}) if profile is not None else {}
    resolved: dict[str, ToolInfo] = {}
    for item in items:
        if isinstance(item, ToolInfo):
            resolved[item.name] = item
        elif item in agents:  # before built-ins, so check_spec refuses a built-in name
            from .subagents import make_subagent_tool

            resolved[item] = make_subagent_tool(item, agents[item], profile)
        elif item in built:
            resolved[item] = built[item]
        elif (info := get_tool(item)) is not None:
            resolved[item] = info
        else:
            msg = (
                f"Unknown tool {item!r}. Built-ins: {', '.join(sorted(BUILTIN_TOOL_NAMES))}; "
                "a [config.agents.<name>] subagent; "
                "or register one with @tool (and load its module with plugins)."
            )
            raise ValueError(msg)
    return list(resolved.values())


def default_system(tools: Sequence[ToolInfo], root: str | Path | None = None) -> str:
    """System prompt for a coding agent with *tools*, used when none is configured."""
    names = {t.name for t in tools}
    where = str(Path(root).resolve()) if root else str(Path.cwd())
    head = (
        f"You are a coding agent for the project in {where}. "
        f"Today is {date.today().isoformat()}; the computer runs {platform.system()}."
    )
    if not tools:
        return (
            f"{head} You have no tools, "
            "so you cannot read or change its files: work from what the user gives you."
        )
    listing = "\n".join(f"- {t.name}: {t.description.partition('\n')[0]}" for t in tools)
    rules = [rule for name, rule in _TOOL_RULES.items() if name in names]
    if names & _CHANGING_TOOLS:
        rules.append("Make changes only with tool calls. Code in a text reply is not saved.")
    guides = [n for n in ("CLAUDE.md", "AGENTS.md") if (Path(where) / n).is_file()]
    if guides and names & _READING_TOOLS:
        rules.append(
            f"Before you start, read {' and '.join(guides)}: the project's commands and "
            "conventions."
        )
    rules.append(
        "A question to the user must make sense on its own: name the file, option or "
        "decision it is about, since the user may not have followed your work."
    )
    rules.append("When the task is done, reply with a short summary.")
    body = "\n".join(f"- {rule}" for rule in rules)
    return f"{head} Your tools:\n{listing}\n\nRules:\n{body}"


def _import_plugin(name: str) -> None:
    if name.endswith(".py"):
        path = Path(name).resolve()
        if not path.is_file():
            raise ImportError(f"no such file: {path}")
        taken = sys.modules.get(path.stem)
        if taken is not None and getattr(taken, "__file__", None) != str(path):
            raise ImportError(f"module name {path.stem!r} is already in use; rename the file")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)
        return
    # Like `python -m`, also look in the current directory: console scripts such as
    # `core` do not put it on sys.path.
    cwd = os.getcwd()
    added = cwd not in sys.path
    if added:
        sys.path.append(cwd)
    try:
        importlib.import_module(name)
    finally:
        if added:
            sys.path.remove(cwd)


def load_plugins(modules: str | Iterable[str] | None) -> None:
    """Import plugin modules so their ``@tool`` functions and REPL commands register.

    Each entry is a dotted module name (found on sys.path or in the current
    directory) or a path to a ``.py`` file. Accepts a comma-separated string or a
    list; the profile key is ``plugins``.
    """
    for name in split_names(modules or []):
        try:
            _import_plugin(name)
        except ImportError as exc:
            raise ImportError(f"cannot load plugin {name!r}: {exc}") from exc
