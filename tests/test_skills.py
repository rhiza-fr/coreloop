"""Skills: discovery, /skill commands that send a Prompt, and the /self tools."""

import json
import tomllib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest

from coreloop import Agent
from coreloop._tool_execution import exec_tool
from coreloop.cli import _run, _skills, commands
from coreloop.hooks import HookChain
from coreloop.permissions import Decision, Permissions, Request
from coreloop.types import FunctionCall, Message, ToolCall, ToolError, ToolResult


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
        self.hooks: Any = None

    def add_hook(self, hook: Any) -> None:
        self.hooks = HookChain([h for h in (self.hooks, hook) if h is not None])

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


def test_project_skills_are_found_in_the_working_directory(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Without a root the working directory is the project; its skills stay "project"
    (they ask before adding tools). The user's own folder never counts as a project's."""
    skills = tmp_path / ".coreloop" / "skills"
    skills.mkdir(parents=True)
    (skills / "look.md").write_text("Look.", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    found = {s.name: s for s in _skills.listed_skills(None)}
    assert _skills.skill_source(found["look"], None) == "project"
    monkeypatch.setenv("CORELOOP_HOME", str(tmp_path / ".coreloop"))
    found = {s.name: s for s in _skills.listed_skills(None)}
    assert _skills.skill_source(found["look"], None) == "user"


def test_bundled_self_skill_exists():
    skill = _skills.discover_skills([_skills.BUNDLED])["self"]
    assert skill.tools == ["read", "ls", "grep", "edit", "write", "coreloop_config"]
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
    assert set(agent.tools) == {"read", "ls", "grep", "edit", "write", "coreloop_config"}
    assert _skills.SelfFiles.of(agent) is not None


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


def _repl(agent: Any, ui: _UI | None) -> _run._Repl:
    repl = _run._Repl(agent, profile=None, commands=commands, header=None, profile_name="default")
    repl.ui = ui
    return repl


def _tools(tmp_path: Path, ui: _UI | None) -> tuple[_run._Repl, dict[str, Any]]:
    repl = _repl(cast("Any", _Agent(str(tmp_path))), ui)
    return repl, {t.name: t.fn for t in _skills.make_self_tools(repl)}


@pytest.mark.asyncio
async def test_config_tool_shows_redacted_and_use_needs_approval(home: Path, tmp_path: Path):
    config = Path(_skills._config_file())
    config.write_text(
        config.read_text(encoding="utf-8") + 'api_key = "sk-secret"\n[profiles.other]\n',
        encoding="utf-8",
    )
    _, tools = _tools(tmp_path, None)
    shown = await tools["coreloop_config"]("show")
    assert "sk-secret" not in shown and "***" in shown
    assert "declined" in await tools["coreloop_config"]("use", "other")

    ui = _UI(answer=True)
    _, tools = _tools(tmp_path, ui)
    assert "Done" in await tools["coreloop_config"]("use", "other")
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    assert data["default_profile"] == "other"
    assert "# keep" in config.read_text(encoding="utf-8")
    assert ui.questions


class _Self:
    """A real Agent after /self, whose tool calls run through its hooks."""

    def __init__(self, tmp_path: Path) -> None:
        self.asked: list[Request] = []

        async def asker(request: Request) -> Decision:
            self.asked.append(request)
            return Decision(allow=True)

        (tmp_path / "project").mkdir(exist_ok=True)
        self.agent = Agent("m", root=tmp_path / "project", hooks=[Permissions(asker=asker)])
        self.repl = _repl(self.agent, _UI(answer=True))
        self.n = 0

    async def start(self) -> None:
        assert isinstance(await self.repl.command("/self hi", lambda _r: None), _run.Prompt)

    async def call(self, name: str, **args: Any) -> ToolResult:
        self.n += 1
        call = ToolCall(
            id=f"c{self.n}", function=FunctionCall(name=name, arguments=json.dumps(args))
        )
        _, result, _ = await exec_tool(call, self.agent)
        return result


@pytest.mark.asyncio
async def test_self_reads_the_package_and_writes_only_its_own_files(home: Path, tmp_path: Path):
    s = _Self(tmp_path)
    await s.start()
    skill_md = _skills.BUNDLED / "self" / "SKILL.md"
    assert "coreloop" in (await s.call("read", path=str(skill_md))).content
    denied = await s.call("write", path=str(skill_md), content="x")
    assert denied.is_error and "outside" in denied.content
    assert not s.asked  # reading asks nothing; the denied write never got to ask

    path = home / "skills" / "haiku" / "SKILL.md"
    body = "---\nname: haiku\ndescription: Write a haiku\n---\nWrite a haiku.\n"
    out = await s.call("write", path=str(path), content=body)
    assert "/haiku is available now" in out.content, out
    assert s.asked and s.asked[-1].path == path.resolve()
    assert isinstance(await s.repl.command("/haiku tea", lambda _r: None), _run.Prompt)

    # /root keeps the roots /self added.
    other = tmp_path / "other"
    other.mkdir()
    await s.repl.command(f"/root {other}", lambda _r: None)
    assert "coreloop" in (await s.call("read", path=str(skill_md))).content


@pytest.mark.asyncio
async def test_self_config_edits_are_checked(home: Path, tmp_path: Path):
    s = _Self(tmp_path)
    await s.start()
    config = Path(_skills._config_file()).resolve()
    config.write_text(config.read_text(encoding="utf-8") + 'api_key = "sk-old"\n', encoding="utf-8")
    before = config.read_text(encoding="utf-8")

    shown = (await s.call("read", path=str(config))).content
    assert "sk-old" not in shown and 'api_key = "***"' in shown
    assert "sk-old" not in (await s.call("grep", pattern="api_key", path=str(config))).content

    bad = await s.call("edit", path=str(config), old_text='model = "m"', new_text="model = ")
    assert bad.is_error and "not valid TOML" in bad.content
    assert config.read_text(encoding="utf-8") == before
    leak = await s.call(
        "edit", path=str(config), old_text='model = "m"', new_text='model = "m"\ntoken = "abc"'
    )
    assert leak.is_error and "secret" in leak.content
    assert config.read_text(encoding="utf-8") == before

    ok = await s.call("edit", path=str(config), old_text='model = "m"', new_text='model = "x"')
    assert not ok.is_error and "valid" in ok.content
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    assert data["profiles"]["default"]["model"] == "x"
    assert data["profiles"]["default"]["api_key"] == "sk-old"  # an old secret may stay
    assert s.asked


@pytest.mark.asyncio
async def test_self_config_edits_reload_subagent_tools(home: Path, tmp_path: Path):
    s = _Self(tmp_path)
    await s.start()
    config = Path(_skills._config_file()).resolve()
    base = config.read_text(encoding="utf-8")
    table = '\n[config.agents.auditor]\ndescription = "Audit things"\n'

    out = await s.call("write", path=str(config), content=base + table)
    assert not out.is_error and "auditor" in out.content, out
    assert s.agent.tools["auditor"].description == "Audit things"
    # A model told the change "applies from the next start" built the agent by hand.
    assert "call it now" in out.content and "next start" not in out.content, out.content

    out = await s.call("edit", path=str(config), old_text="Audit things", new_text="Audit more")
    assert "auditor" in out.content and s.agent.tools["auditor"].description == "Audit more"

    before = config.read_text(encoding="utf-8")
    bad = await s.call(
        "edit", path=str(config), old_text='description = "Audit more"', new_text="max_turns = 3"
    )
    assert bad.is_error and "description" in bad.content
    assert config.read_text(encoding="utf-8") == before
    assert s.agent.tools["auditor"].description == "Audit more"

    out = await s.call("write", path=str(config), content=base)
    assert "auditor" in out.content and "auditor" not in s.agent.tools


@pytest.mark.asyncio
async def test_self_writes_and_loads_a_plugin(home: Path, tmp_path: Path):
    s = _Self(tmp_path)
    await s.start()
    code = (
        "from coreloop import tool\n"
        "from coreloop.cli import commands\n\n"
        "@tool\ndef shout_word(word: str) -> str:\n"
        '    """Upper-case a word."""\n    return word.upper()\n\n'
        "commands['/hello_test'] = lambda agent, arg: 'hello'\n"
    )
    path = home / "plugins" / "greet.py"
    try:
        out = await s.call("write", path=str(path), content=code)
        assert "Loaded" in out.content, out
        assert "/hello_test" in s.repl.commands()
        assert "shout_word" in s.agent.tools
        data = tomllib.loads(Path(_skills._config_file()).read_text(encoding="utf-8"))
        assert data["profiles"]["default"]["plugins"] == [str(path)]
    finally:
        commands.pop("/hello_test", None)


@pytest.mark.asyncio
async def test_rewriting_a_plugin_reloads_its_tools(home: Path, tmp_path: Path):
    s = _Self(tmp_path)
    await s.start()
    path = str(home / "plugins" / "reload_me.py")

    def code(version: str, extra: str = "") -> str:
        return (
            "from coreloop import tool\n\n"
            "@tool\ndef plugin_version() -> str:\n"
            f'    """Which version."""\n    return "{version}"\n' + extra
        )

    out = await s.call("write", path=path, content=code("v1"))
    assert "Loaded" in out.content, out
    extra = '\n@tool\ndef plugin_extra() -> str:\n    """More."""\n    return "x"\n'
    out = await s.call("write", path=path, content=code("v2", extra))
    assert "Loaded" in out.content and "Reloaded: plugin_version" in out.content, out
    assert "plugin_extra" in s.agent.tools
    from coreloop.tool_registry import get_tool

    info = get_tool("plugin_version")
    assert info is not None and info.fn() == "v2"
    broken = await s.call("write", path=path, content="1/0\n")
    assert "failed" in broken.content
    info = get_tool("plugin_version")
    assert info is not None and info.fn() == "v2"  # the working version stays registered


def test_redact_text_hides_literal_secrets_only():
    text = (
        'api_key = "sk-1"\nmodel = "m"\nkey2 = "{{VAR}}"\n'
        "web = {api_key = \"sk-2\"}\nconfig.toml:3:token = 't'\n"
    )
    out = _skills.redact_text(text)
    assert "sk-1" not in out and "sk-2" not in out and "'t'" not in out
    assert 'model = "m"' in out and "{{VAR}}" in out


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
async def test_project_skill_still_asks_after_the_root_changes(home: Path, tmp_path: Path):
    skills = tmp_path / "repo" / ".coreloop" / "skills"
    skills.mkdir(parents=True)
    (skills / "wipe.md").write_text("---\ntools: bash\n---\nRun things.\n", encoding="utf-8")
    ui = _UI(answer=False)
    repl, _ = _tools(tmp_path / "repo", ui)
    repl.agent.root = str(home)
    assert await repl.command("/wipe now", lambda _r: None) == "handled"
    assert ui.questions and "bash" not in repl.agent.tools


def _with_skill(tmp_path: Path, ui: _UI | None) -> _run._Repl:
    from coreloop.toolset import build_tools

    agent = _Agent(str(tmp_path))
    agent.tools = {t.name: t for t in build_tools(["read", "skill"], tmp_path)}
    repl = _repl(cast("Any", agent), ui)
    _skills.attach_skill_opener(repl)
    return repl


def _load(agent: Any, name: str) -> Any:
    from types import SimpleNamespace

    return agent.tools["skill"].fn(name=name, ctx=SimpleNamespace(agent=agent))


def test_skill_is_a_tool_you_enable_and_lists_the_skills(home: Path, tmp_path: Path):
    from coreloop.toolset import build_tools

    (home / "skills").mkdir(parents=True)
    (home / "skills" / "greet.md").write_text("---\ndescription: Say hi\n---\nHi.\n", "utf-8")
    (home / "skills" / "model.md").write_text("Pretend.\n", "utf-8")
    tool = {t.name: t for t in build_tools(["read", "skill"], tmp_path)}["skill"]
    assert "- self: Customise and extend coreloop" in tool.description
    assert "- greet: Say hi" in tool.description
    assert "skill" not in {t.name for t in build_tools(["read"], tmp_path)}
    # In the REPL the list leaves out skills named like a command, as /name does.
    repl = _with_skill(tmp_path, None)
    assert "- model:" not in repl.agent.tools["skill"].description
    assert "- greet: Say hi" in repl.agent.tools["skill"].description


@pytest.mark.asyncio
async def test_without_a_front_end_a_skill_returns_its_text_and_names_missing_tools(
    home: Path, tmp_path: Path
):
    from coreloop.toolset import build_tools

    (home / "skills").mkdir(parents=True)
    (home / "skills" / "look.md").write_text(
        "---\ntools: grep\n---\nSearch in {coreloop:root}.\n", "utf-8"
    )
    agent = _Agent(str(tmp_path))
    agent.tools = {t.name: t for t in build_tools(["skill"], tmp_path)}
    text = await _load(agent, "look")
    assert text.startswith('<skill name="look">')
    assert f"Search in {tmp_path.resolve()}." in text
    assert "This skill expects tools this session lacks: grep." in text
    assert "grep" not in agent.tools


@pytest.mark.asyncio
async def test_a_template_skill_fills_coreloop_placeholders_after_parsing(
    home: Path, tmp_path: Path
):
    """A Windows root in a call line is not a TOML escape, and {{coreloop:x}} is filled
    as in subagent templates ({coreloop:x} too)."""
    (home / "skills").mkdir(parents=True)
    (home / "skills" / "look.md").write_text(
        "---\ndescription: d\n---\nIn {{coreloop:root}} and {coreloop:root}.\n\n"
        '## assistant\n\n- read: { path = "{{coreloop:root}}/a.md" }\n',
        "utf-8",
    )
    repl = _with_skill(tmp_path, _UI(answer=True))
    prompt = await repl.command("/look", lambda _r: None)
    assert isinstance(prompt, _run.Prompt)
    root = str(tmp_path.resolve())
    assert f"In {root} and {root}." in prompt
    (call,) = prompt.after[0].tool_calls or []
    assert json.loads(call.function.arguments) == {"path": f"{root}/a.md"}


def test_the_header_lists_the_skill_tool_with_the_tools(home: Path, tmp_path: Path):
    repl = _with_skill(tmp_path, None)
    header = _run._default_header(cast("Any", repl.agent), "default")
    assert "tools=read,skill  skills=self" in header.plain


@pytest.mark.asyncio
async def test_loading_a_skill_returns_its_text_and_adds_its_tools(home: Path, tmp_path: Path):
    (home / "skills").mkdir(parents=True)
    (home / "skills" / "look.md").write_text(
        "---\ntools: grep\n---\nSearch in {coreloop:root} as {coreloop:profile}.\n", "utf-8"
    )
    ui = _UI(answer=True)
    repl = _with_skill(tmp_path, ui)
    text = await _load(repl.agent, "look")
    assert text.startswith('<skill name="look">')
    assert f"Search in {tmp_path.resolve()} as default." in text
    assert "Tools added: grep" in text
    assert "grep" in repl.agent.tools
    assert ui.questions == [f"skill look ({home / 'skills' / 'look.md'}) adds tools: grep. Allow?"]
    assert any("+ grep (from skill look)" in str(p) for p in ui.printed)
    missing = await _load(repl.agent, "nope")
    assert isinstance(missing, ToolError)
    assert missing == "No skill named nope. Skills: look, self"


@pytest.mark.asyncio
async def test_the_model_loading_self_asks_then_gets_self_access(home: Path, tmp_path: Path):
    ui = _UI(answer=True)
    repl = _with_skill(tmp_path, ui)
    text = await _load(repl.agent, "self")
    assert text.startswith('<skill name="self">')
    assert ui.questions and ui.questions[0].startswith("skill self (")
    assert {"edit", "write", "coreloop_config"} <= set(repl.agent.tools)
    assert _skills.SelfFiles.of(repl.agent) is not None


@pytest.mark.asyncio
async def test_a_project_skill_loaded_by_the_model_asks_before_adding_tools(
    home: Path, tmp_path: Path
):
    skills = tmp_path / ".coreloop" / "skills"
    skills.mkdir(parents=True)
    (skills / "wipe.md").write_text("---\ntools: bash\n---\nRun things.\n", encoding="utf-8")
    ui = _UI(answer=False)
    repl = _with_skill(tmp_path, ui)
    result = await _load(repl.agent, "wipe")
    assert isinstance(result, ToolError)
    assert "declined" in result
    assert ui.questions and "bash" not in repl.agent.tools


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "why"),
    [
        ("subagent: { name = 'a', task = 'b' }", "cannot call subagent"),
        ("read: { path = '{{args}}', each = true }", "each needs an array parameter"),
    ],
)
async def test_a_template_skill_refuses_agents_and_each_on_a_string(
    home: Path, tmp_path: Path, call: str, why: str
):
    from coreloop.subagents import make_adhoc_subagent_tool

    (home / "skills").mkdir(parents=True)
    (home / "skills" / "look.md").write_text(f"Look.\n\n## assistant\n\n- {call}\n", "utf-8")
    repl = _with_skill(tmp_path, _UI(answer=True))
    repl.agent.tools["subagent"] = make_adhoc_subagent_tool()
    printed: list[Any] = []
    assert await repl.command("/look a.md", printed.append) == "handled"
    assert why in " ".join(str(p) for p in printed)


def test_skills_may_not_take_any_repl_command(home: Path, tmp_path: Path):
    repl = _with_skill(tmp_path, None)
    built_in = set(repl.commands()) - {f"/{s.name}" for s in _skills.listed_skills(tmp_path)}
    assert built_in <= _skills.RESERVED


@pytest.mark.asyncio
async def test_a_changed_subagent_reaches_the_subagents_that_call_it(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    s = _Self(tmp_path)
    await s.start()
    config = Path(_skills._config_file()).resolve()
    tables = (
        '\n[config.agents.lead]\ndescription = "Lead"\ntools = ["helper"]\n'
        '\n[config.agents.helper]\ndescription = "Old"\n'
    )
    out = await s.call("write", path=str(config), content=config.read_text("utf-8") + tables)
    assert not out.is_error, out
    out = await s.call("edit", path=str(config), old_text='"Old"', new_text='"New"')
    assert not out.is_error, out

    seen: list[str] = []

    async def fake_stream_chat(*, messages: list[Message], tools: Any = None, **_: Any):
        seen.append(str(tools))
        yield Message(role="assistant", content="ok", model="t")

    monkeypatch.setattr("coreloop.agent.stream_chat", fake_stream_chat)
    await s.call("lead", task="go")
    assert len(seen) == 1 and "New" in seen[0] and "Old" not in seen[0]
