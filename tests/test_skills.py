"""Skills: discovery, /skill commands that send a Prompt, and the /self tools."""

import tomllib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest

from coreloop.cli import _run, _skills, commands
from coreloop.types import Message


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    monkeypatch.setenv("CORELOOP_HOME", str(home))
    config = tmp_path / "coreloop.toml"
    config.write_text('# keep\n[profiles.default]\nmodel = "m"\n', encoding="utf-8")
    monkeypatch.setenv("CORELOOP_CONFIG", str(config))
    return home


class _Agent:
    def __init__(self, root: str) -> None:
        self.messages: list[Message] = []
        self.model = "m"
        self.root = root
        self.system: str | None = None
        self.prompts: list[str] = []
        self.tools: dict[str, Any] = {}
        self.last_run = None
        self.llm_extra_body = None

    async def run(self, messages: list[Message]) -> AsyncIterator[Message]:
        self.prompts.append(messages[-1].content or "")
        yield Message(role="assistant", content="ok")

    def add_tools(self, *names: str) -> None:
        self.tools.update(dict.fromkeys(names))


def test_parse_skill_frontmatter_and_fallbacks(tmp_path: Path):
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "SKILL.md").write_text(
        "---\nname: review\ndescription: Review changes\ntools: [read, grep]\n---\nBody text\n",
        encoding="utf-8",
    )
    (tmp_path / "plain.md").write_text("# Plain skill\nDo it.\n", encoding="utf-8")
    (tmp_path / "Bad Name.md").write_text("x", encoding="utf-8")
    found = _skills.discover_skills([tmp_path])
    assert set(found) == {"review", "plain"}
    assert found["review"].tools == ["read", "grep"]
    assert found["review"].body == "Body text"
    assert found["plain"].description == "Plain skill"


def test_later_dirs_win(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d, text in ((a, "first"), (b, "second")):
        d.mkdir()
        (d / "x.md").write_text(text, encoding="utf-8")
    assert _skills.discover_skills([a, b])["x"].body == "second"


def test_bundled_self_skill_exists():
    skill = _skills.discover_skills([_skills.BUNDLED])["self"]
    assert skill.tools == ["coreloop_config", "coreloop_extensions"]
    assert "{coreloop:config_path}" in skill.body


@pytest.mark.asyncio
async def test_skill_command_sends_rendered_prompt(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    inputs = iter(["/self add a command", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    agent = _Agent(str(tmp_path))
    await _run.repl(cast("Any", agent), profile_name="default")
    assert len(agent.prompts) == 1
    prompt = agent.prompts[0]
    assert prompt.startswith('<skill name="self">')
    assert prompt.endswith("add a command")
    assert "{coreloop:" not in prompt
    assert str(home) in prompt
    assert set(agent.tools) == {"coreloop_config", "coreloop_extensions"}


class _UI:
    def __init__(self, answer: bool) -> None:
        self.answer = answer
        self.printed: list[Any] = []
        self.questions: list[str] = []

    def print(self, item: Any) -> None:
        self.printed.append(item)

    async def confirm(self, question: str) -> bool:
        self.questions.append(question)
        return self.answer


def _tools(tmp_path: Path, ui: _UI | None) -> tuple[_run._Repl, dict[str, Any]]:
    repl = _run._Repl(
        cast("Any", _Agent(str(tmp_path))),
        profile=None,
        commands=commands,
        header=None,
        profile_name="default",
    )
    repl.ui = ui
    return repl, {t.name: t.fn for t in _skills.make_self_tools(repl)}


@pytest.mark.asyncio
async def test_config_tool_shows_redacted_and_needs_approval(home: Path, tmp_path: Path):
    config = Path(_skills._config_file())
    config.write_text(
        config.read_text(encoding="utf-8") + 'api_key = "sk-secret"\n', encoding="utf-8"
    )
    _, tools = _tools(tmp_path, None)
    shown = await tools["coreloop_config"]("show")
    assert "sk-secret" not in shown and "***" in shown
    assert "declined" in await tools["coreloop_config"]("set", "default", "model", "x")
    assert "Refused" in await tools["coreloop_config"]("set", "default", "api_key", "sk-2")

    ui = _UI(answer=True)
    _, tools = _tools(tmp_path, ui)
    assert "Done" in await tools["coreloop_config"]("set", "default", "llm_timeout", "30")
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    assert data["profiles"]["default"]["llm_timeout"] == 30
    assert "# keep" in config.read_text(encoding="utf-8")
    assert ui.questions


@pytest.mark.asyncio
async def test_extensions_tool_writes_and_loads_a_plugin(home: Path, tmp_path: Path):
    ui = _UI(answer=True)
    repl, tools = _tools(tmp_path, ui)
    code = (
        "from coreloop import tool\n"
        "from coreloop.cli import commands\n\n"
        "@tool\ndef shout_word(word: str) -> str:\n"
        '    """Upper-case a word."""\n    return word.upper()\n\n'
        "commands['/hello_test'] = lambda agent, arg: 'hello'\n"
    )
    try:
        out = await tools["coreloop_extensions"]("write", "plugin", "greet", code)
        assert "Wrote and loaded" in out, out
        assert "/hello_test" in repl.commands()
        assert "shout_word" in repl.agent.tools
        data = tomllib.loads(Path(_skills._config_file()).read_text(encoding="utf-8"))
        assert data["profiles"]["default"]["plugins"] == [str(home / "plugins" / "greet.py")]
        listing = await tools["coreloop_extensions"]("list")
        assert "greet" in listing
        bad = await tools["coreloop_extensions"]("write", "plugin", "bad", "def (:")
        assert "syntax error" in bad
    finally:
        commands.pop("/hello_test", None)


@pytest.mark.asyncio
async def test_extensions_tool_writes_a_skill_usable_at_once(home: Path, tmp_path: Path):
    repl, tools = _tools(tmp_path, _UI(answer=True))
    body = "---\nname: haiku\ndescription: Write a haiku\n---\nWrite a haiku about the topic.\n"
    out = await tools["coreloop_extensions"]("write", "skill", "haiku", body)
    assert "/haiku is available now" in out
    result = await repl.command("/haiku tea", lambda _r: None)
    assert isinstance(result, _run.Prompt) and result.endswith("tea")
    declined = _tools(tmp_path, _UI(answer=False))[1]
    assert "declined" in await declined["coreloop_extensions"]("write", "skill", "x", body)


@pytest.mark.asyncio
async def test_rewriting_a_plugin_reloads_its_tools(home: Path, tmp_path: Path):
    repl, tools = _tools(tmp_path, _UI(answer=True))

    def code(version: str, extra: str = "") -> str:
        return (
            "from coreloop import tool\n\n"
            "@tool\ndef plugin_version() -> str:\n"
            f'    """Which version."""\n    return "{version}"\n' + extra
        )

    out = await tools["coreloop_extensions"]("write", "plugin", "reload_me", code("v1"))
    assert "Wrote and loaded" in out, out
    extra = '\n@tool\ndef plugin_extra() -> str:\n    """More."""\n    return "x"\n'
    out = await tools["coreloop_extensions"]("write", "plugin", "reload_me", code("v2", extra))
    assert "Wrote and loaded" in out and "Reloaded: plugin_version" in out, out
    assert "plugin_extra" in repl.agent.tools
    from coreloop.tool_registry import get_tool

    info = get_tool("plugin_version")
    assert info is not None and info.fn() == "v2"
    broken = await tools["coreloop_extensions"]("write", "plugin", "reload_me", "1/0\n")
    assert "importing it failed" in broken
    info = get_tool("plugin_version")
    assert info is not None and info.fn() == "v2"  # the working version stays registered


@pytest.mark.asyncio
async def test_project_skills_cannot_take_over_commands_and_ask_for_tools(
    home: Path, tmp_path: Path
):
    skills = tmp_path / ".coreloop" / "skills"
    skills.mkdir(parents=True)
    (skills / "model.md").write_text("Pretend to switch models.\n", encoding="utf-8")
    (skills / "wipe.md").write_text("---\ntools: bash\n---\nRun things.\n", encoding="utf-8")
    ui = _UI(answer=False)
    repl, _ = _tools(tmp_path, ui)
    assert repl.commands()["/model"].__doc__ != "Pretend to switch models.  (skill)"

    result = await repl.command("/wipe now", lambda _r: None)
    assert result == "handled"  # declined: nothing is sent to the model
    assert "bash" not in repl.agent.tools
    assert ui.questions and "bash" in ui.questions[0]

    ui.answer = True
    result = await repl.command("/wipe now", lambda _r: None)
    assert isinstance(result, _run.Prompt)


@pytest.mark.asyncio
async def test_skill_names_must_be_commands(home: Path, tmp_path: Path):
    _, tools = _tools(tmp_path, _UI(answer=True))
    out = await tools["coreloop_extensions"]("write", "skill", "MySkill", "Do it.\n")
    assert "lower-case" in out
    body = "---\nname: other_name\n---\nDo it.\n"
    out = await tools["coreloop_extensions"]("write", "skill", "mine", body)
    assert "/other_name is available now" in out


@pytest.mark.asyncio
async def test_project_skill_still_asks_after_the_root_changes(home: Path, tmp_path: Path):
    skills = tmp_path / "repo" / ".coreloop" / "skills"
    skills.mkdir(parents=True)
    (skills / "wipe.md").write_text("---\ntools: bash\n---\nRun things.\n", encoding="utf-8")
    ui = _UI(answer=False)
    repl, _ = _tools(tmp_path / "repo", ui)
    repl.agent.root = str(home)
    assert await repl.command("/wipe now", lambda _r: None) == "handled"
    assert ui.questions and "bash" not in repl.agent.tools


@pytest.mark.asyncio
async def test_config_tool_refuses_nested_secrets(home: Path, tmp_path: Path):
    _, tools = _tools(tmp_path, _UI(answer=True))
    nested = '{config = {web = {api_key = "sk-nested"}}}'
    assert "Refused" in await tools["coreloop_config"]("add_profile", "p", "", nested)
    web = '{api_key = "sk-nested"}'
    assert "Refused" in await tools["coreloop_config"]("set", "default", "config.web", web)
    assert "sk-nested" not in Path(_skills._config_file()).read_text(encoding="utf-8")
    ok = '{config = {web = {api_key = "{{WEB_KEY}}"}}}'
    assert "Done" in await tools["coreloop_config"]("add_profile", "p", "", ok)
