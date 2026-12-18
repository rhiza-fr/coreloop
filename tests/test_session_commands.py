"""/profile, /config, /think, /resume and /rename, and print_http_error."""

import dataclasses
import os
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from coreloop import Agent, profiles
from coreloop.cli import _run
from coreloop.permissions import Permissions
from coreloop.toolset import build_tools, default_system
from coreloop.types import Message

_CONFIG = """\
[profiles.default]
base_url = "http://default:1/v1"
model = "base-model"
tools = "read, ls, bash"

[profiles.fast]
base_url = "http://fast:2/v1"
model = "fast-model"
api_key = "sk-literal-secret"
tools = ["read"]
llm_extra_body = {reasoning_effort = "low"}
llm_timeout = 12.0

[profiles.fast.config.ui.core]
tool_result_preview = 7

[profiles.plain]
model = "plain-model"
system = "Be brief."
llm_extra_body = {top_k = 20}

[profiles.broken]
tools = "read, nope"
"""


class _Agent:
    def __init__(self, root: str) -> None:
        self.model = "base-model"
        self.base_url = "http://default:1/v1"
        self.api_key: str | None = None
        self.llm_extra_body: dict[str, Any] | None = None
        self.llm_timeout: float | None = None
        self.http_request_timeout: float | None = None
        self.tool_timeout: float | None = None
        self.root = root
        tools = build_tools("read,ls,bash", root)
        # A tool the session added (as an MCP server does): a profile switch keeps it.
        tools.append(dataclasses.replace(tools[0], name="srv__search"))
        self.tools: dict[str, Any] = {t.name: t for t in tools}
        self.system: str | None = default_system(tools, root)
        self.messages: list[Message] = [Message(role="user", content="keep me")]
        self.last_run = None
        self.started: list[list[Message]] = []

    def start(self, messages: list[Message]) -> None:
        self.started.append(messages)
        self.messages = list(messages)

    def reset(self) -> None:
        self.messages = []


@pytest.fixture
def config() -> Path:
    path = profiles.config_path()
    path.write_text(_CONFIG, encoding="utf-8")
    profiles._load_config.cache_clear()
    return path


def _repl(tmp_path: Path) -> tuple[_Agent, _run._Repl]:
    agent = _Agent(str(tmp_path))
    repl = _run._Repl(
        cast("Any", agent),
        profile=profiles.load_profile("default"),
        commands={},
        header=None,
        profile_name="default",
    )
    return agent, repl


async def _cmd(repl: _run._Repl, text: str, *, status_line: bool = False) -> str:
    out: list[Any] = []
    assert await repl.command(text, out.append, status_line=status_line) == "handled"
    return "\n".join(str(o) for o in out)


@pytest.mark.asyncio
async def test_profile_lists_and_loads_the_whole_profile(config: Path, tmp_path: Path):
    agent, repl = _repl(tmp_path)
    listing = await _cmd(repl, "/profile")
    assert "default: base-model  (current)" in listing
    assert "fast: fast-model" in listing and "fast: fast-model  (current)" not in listing

    out = await _cmd(repl, "/profile fast", status_line=True)
    assert (
        "Profile changed to fast: fast-model at http://fast:2/v1, tools: srv__search, read" in out
    )
    assert (agent.model, agent.base_url, agent.api_key) == (
        "fast-model",
        "http://fast:2/v1",
        "sk-literal-secret",
    )
    assert agent.llm_extra_body == {"reasoning_effort": "low"}
    assert agent.llm_timeout == 12.0
    # The profile's tools replace the old profile's; a tool the session added stays.
    assert sorted(agent.tools) == ["read", "srv__search"]
    # The default system prompt is rebuilt for the new tools.
    assert agent.system == default_system(list(agent.tools.values()), agent.root)
    assert repl.profile_name == "fast"
    assert repl.profile is not None and repl.profile["model"] == "fast-model"
    assert repl.preview_chars == 7
    assert agent.messages[0].content == "keep me"  # history is kept
    assert "model=fast-model" in out  # the status line
    assert "fast: fast-model  (current)" in await _cmd(repl, "/profile")

    await _cmd(repl, "/profile default")
    assert sorted(agent.tools) == ["bash", "ls", "read", "srv__search"]
    await _cmd(repl, "/new")  # the profile's tools are the ones /new keeps
    assert sorted(agent.tools) == ["bash", "ls", "read", "srv__search"]


@pytest.mark.asyncio
async def test_profile_keeps_the_session_effort_unless_it_sets_one(config: Path, tmp_path: Path):
    agent, repl = _repl(tmp_path)
    agent.llm_extra_body = {"reasoning_effort": "high", "seed": 1}
    await _cmd(repl, "/profile plain")
    assert agent.llm_extra_body == {"top_k": 20, "reasoning_effort": "high"}
    assert agent.system == "Be brief."  # the profile's own prompt
    await _cmd(repl, "/profile fast")
    assert agent.llm_extra_body == {"reasoning_effort": "low"}  # the profile's effort wins
    assert agent.system == "Be brief."  # not a default prompt, so kept


@pytest.mark.asyncio
async def test_bad_profile_changes_nothing(config: Path, tmp_path: Path):
    agent, repl = _repl(tmp_path)
    before = (agent.model, agent.base_url, dict(agent.tools), agent.system)
    assert "Error in /profile: KeyError" in await _cmd(repl, "/profile nope")
    assert "Error in /profile: ValueError" in await _cmd(repl, "/profile broken")
    assert (agent.model, agent.base_url, dict(agent.tools), agent.system) == before
    assert repl.profile_name == "default"


@pytest.mark.asyncio
async def test_config_summary_show_and_use(config: Path, tmp_path: Path):
    _agent, repl = _repl(tmp_path)
    summary = await _cmd(repl, "/config")
    assert f"Config: {config}" in summary
    assert "Default profile: default" in summary
    assert "  fast" in summary

    shown = await _cmd(repl, "/config show fast")
    assert "fast-model" in shown and "sk-literal-secret" not in shown

    assert "Default profile: fast" in await _cmd(repl, "/config use fast")
    assert profiles.default_profile_name() == "fast"  # saved, and the cache cleared
    assert "Default profile: fast" in await _cmd(repl, "/config")


@pytest.mark.asyncio
async def test_config_edit_runs_the_editor_and_reloads(
    config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _agent, repl = _repl(tmp_path)
    assert profiles.load_profile("fast")["model"] == "fast-model"  # cached
    calls: list[list[str]] = []

    def editor(argv: list[str]) -> int:
        calls.append(argv)
        Path(argv[-1]).write_text(_CONFIG.replace("fast-model", "edited"), encoding="utf-8")
        return 0

    monkeypatch.setenv("VISUAL", "myeditor --wait")
    monkeypatch.setattr(_run.subprocess, "call", editor)
    out = await _cmd(repl, "/config edit")
    assert calls == [["myeditor", "--wait", str(config)]]
    assert f"Edited {config}" in out
    assert profiles.load_profile("fast")["model"] == "edited"


@pytest.mark.asyncio
async def test_config_edit_reports_a_missing_editor(
    config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _agent, repl = _repl(tmp_path)

    def missing(argv: list[str]) -> int:
        raise FileNotFoundError(2, "The system cannot find the file specified")

    monkeypatch.setenv("VISUAL", "noeditor")
    monkeypatch.setattr(_run.subprocess, "call", missing)
    out = await _cmd(repl, "/config edit")
    assert "Could not start editor 'noeditor': The system cannot find the file specified" in out
    assert "Set $EDITOR" in out
    assert "Error in /config" not in out


@pytest.mark.parametrize(
    ("platform", "ssh", "found", "expected"),
    [
        ("win32", False, {"nano"}, "notepad"),
        ("win32", True, {"nano", "vim"}, "nano"),
        ("win32", True, set(), "vi"),
        ("linux", False, {"nano"}, "nano"),
        ("linux", True, set(), "vi"),
    ],
)
def test_editor_default_prefers_a_terminal_editor_over_ssh(
    monkeypatch: pytest.MonkeyPatch, platform: str, ssh: bool, found: set[str], expected: str
):
    for var in ("VISUAL", "EDITOR", "SSH_CONNECTION", "SSH_TTY"):
        monkeypatch.delenv(var, raising=False)
    if ssh:
        monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 5000 10.0.0.2 22")
    monkeypatch.setattr(_run.sys, "platform", platform)
    monkeypatch.setattr(_run.shutil, "which", lambda name: name if name in found else None)
    assert _run.editor_command() == [expected]


@pytest.mark.asyncio
async def test_think_shows_and_sets_effort_keeping_other_keys(tmp_path: Path):
    agent, repl = _repl(tmp_path)
    agent.llm_extra_body = {"top_k": 20}
    assert "Thinking: server default" in await _cmd(repl, "/think")
    assert "Thinking: high" in await _cmd(repl, "/think high")
    assert agent.llm_extra_body == {"top_k": 20, "reasoning_effort": "high"}
    assert "Thinking: high  (" in await _cmd(repl, "/think")


@pytest.mark.asyncio
async def test_resume_by_number_name_and_path(config: Path, tmp_path: Path):
    agent, repl = _repl(tmp_path)
    assert "No saved sessions" in await _cmd(repl, "/resume")
    agent.messages = [
        Message(role="user", content="first question\nsecond line"),
        Message(role="assistant", content="answer"),
    ]
    saved = repl.save_session()
    assert saved is not None

    listing = await _cmd(repl, "/resume")
    assert "  1: " in listing and "first question" in listing and "second line" not in listing
    assert "(current)" in listing

    for arg in ("1", saved.stem, str(saved)):
        await _cmd(repl, "/new")
        assert f"Resumed 2 messages from {saved}" in await _cmd(repl, f"/resume {arg}")
        assert [m.content for m in agent.started[-1]] == ["first question\nsecond line", "answer"]
    assert "No saved session: 9" in await _cmd(repl, "/resume 9")


@pytest.mark.asyncio
async def test_rename_moves_the_session_file(config: Path, tmp_path: Path):
    agent, repl = _repl(tmp_path)
    assert "not saved yet" in await _cmd(repl, "/rename")
    first = repl.save_session()
    assert first is not None
    assert "Session renamed to bug1" in await _cmd(repl, "/rename bug1")
    named = _run._sessions_dir() / "bug1.jsonl"
    assert not first.exists() and _run._saved_sessions() == [named]
    assert repl.session_path == named == repl.save_session()
    assert f"Session: {named}" in await _cmd(repl, "/rename")

    _run.save_messages([Message(role="user", content="other")], named.with_name("taken.jsonl"))
    assert "already exists" in await _cmd(repl, "/rename taken")
    assert "a position in the /resume list" in await _cmd(repl, "/rename 2")
    assert "is not a session name" in await _cmd(repl, "/rename ../up")
    assert repl.session_path == named

    # Before anything is said, the name is kept for the first save.
    agent.messages = []
    repl.session_path = None
    await _cmd(repl, "/rename later")
    assert not named.with_name("later.jsonl").exists()
    agent.messages = [Message(role="user", content="hi")]
    assert repl.save_session() == named.with_name("later.jsonl")


@pytest.mark.asyncio
async def test_autosave_new_resume_and_resume_hint(config: Path, tmp_path: Path):
    agent, repl = _repl(tmp_path)
    first = repl.save_session()
    assert first is not None and first.parent == _run._sessions_dir()
    assert repl.save_session() == first  # the same file each time
    hint = repl.resume_hint(first)
    assert f"Session saved to {first}" in hint
    assert f"Resume with: core --resume {first.stem}" in hint
    assert _run.session_file(first.stem) == first

    # /new saves the old conversation, then the next save goes to a new file.
    agent.messages = [Message(role="user", content="more")]
    await _cmd(repl, "/new")
    assert [m.content for m in _run.load_messages(first)] == ["more"]
    assert repl.session_path is None
    assert repl.save_session() is None  # nothing to save after /new

    # A resumed session is saved back to its own file.
    await _cmd(repl, "/resume 1")
    assert repl.session_path == first
    repl.profile_name = "fast"
    assert "core --profile fast --resume" in repl.resume_hint(first)


@pytest.mark.asyncio
async def test_autosave_off_saves_only_named_sessions(config: Path, tmp_path: Path):
    _agent, repl = _repl(tmp_path)
    repl.autosave = False
    assert repl.save_session() is None
    await _cmd(repl, "/rename keep")
    assert repl.save_session() == _run._sessions_dir() / "keep.jsonl"


@pytest.mark.asyncio
async def test_resume_saves_the_conversation_it_replaces(config: Path, tmp_path: Path):
    agent, repl = _repl(tmp_path)
    other = tmp_path / "other.jsonl"
    _run.save_messages([Message(role="user", content="other")], other)
    assert "No saved session" in await _cmd(repl, "/resume missing")
    assert _run._saved_sessions() == []  # nothing replaced, nothing saved
    await _cmd(repl, f"/resume {other}")
    assert [m.content for m in agent.messages] == ["other"]
    assert repl.session_path == other
    (saved,) = _run._saved_sessions()
    assert [m.content for m in _run.load_messages(saved)] == ["keep me"]


@pytest.mark.asyncio
async def test_resume_by_number_means_the_listed_file(config: Path, tmp_path: Path):
    agent, repl = _repl(tmp_path)
    listed = _run._sessions_dir() / "listed.jsonl"
    _run.save_messages([Message(role="user", content="listed")], listed)
    await _cmd(repl, "/resume 1")  # saving the current conversation makes a newer file
    assert [m.content for m in agent.messages] == ["listed"]
    assert repl.session_path == listed


@pytest.mark.asyncio
async def test_resume_uses_the_current_system_prompt(config: Path, tmp_path: Path):
    path = tmp_path / "s.jsonl"
    old = [Message(role="system", content="old"), Message(role="user", content="hi")]
    _run.save_messages(old, path)
    agent = Agent(model="m", system="new")
    repl = _run._Repl(agent, profile=None, commands=None, header=None)
    await _cmd(repl, f"/resume {path}")
    assert [m.content for m in agent.messages] == ["new", "hi"]


@pytest.mark.skipif(os.name != "nt", reason="Windows quoting")
def test_editor_path_in_quotes(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VISUAL", r'"C:\Program Files\Ed\ed.exe" --wait')
    assert _run.editor_command() == [r"C:\Program Files\Ed\ed.exe", "--wait"]


def test_first_prompt_of_an_unreadable_session_is_empty(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n", encoding="utf-8")
    assert _run._first_prompt(bad) == ""
    assert _run._first_prompt(tmp_path / "missing.jsonl") == ""


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, '{"error": "bad key"}', ["HTTP 401 from http://x/v1/chat", '{"error": "bad key"}']),
        (429, "", ["HTTP 429", "Hint: Rate limited."]),
        (503, "down", ["HTTP 503", "  down", "Hint: Server error."]),
        (418, "", ["HTTP 418"]),
    ],
)
def test_print_http_error(
    status: int, body: str, expected: list[str], capsys: pytest.CaptureFixture[str]
):
    request = httpx.Request("POST", "http://x/v1/chat")
    response = httpx.Response(status, text=body, request=request)
    _run.print_http_error(httpx.HTTPStatusError("e", request=request, response=response))
    err = capsys.readouterr().err
    for part in expected:
        assert part in err
    if status == 418:
        assert "Hint" not in err


@pytest.mark.asyncio
async def test_profile_switch_applies_its_permissions(config: Path, tmp_path: Path):
    text = _CONFIG + '\n[profiles.fast.config.permissions]\ndeny = ["*:secret/*"]\n'
    config.write_text(text, encoding="utf-8")
    profiles._load_config.cache_clear()
    agent, repl = _repl(tmp_path)
    perms = Permissions.from_config(None)
    cast("Any", agent).hooks = perms
    perms.add("allow", "bash:/tmp/*")  # an answer "always" given in the session

    def mode() -> str:
        return perms.decide("read", {"path": "secret/key"}, tmp_path)[0]

    assert mode() == "allow"
    await _cmd(repl, "/profile fast")
    assert mode() == "deny" and perms.rules[-1] == ("allow", "bash:/tmp/*")
    await _cmd(repl, "/profile plain")
    assert mode() == "allow"


@pytest.mark.asyncio
async def test_retry_keeps_the_prepared_calls_of_a_template_skill():
    from coreloop.cli._ui_commands import ui_commands

    prepared = Message(role="assistant", meta={"prepared": True})
    result = Message(role="tool", content="diff", tool_call_id="c1", name="bash")
    asked = [Message(role="user", content="review"), prepared, result]
    sent: list[list[Message]] = []

    class UI:
        async def run_agent(self, messages: list[Message]) -> None:
            sent.append(messages)

    class Retried:
        def __init__(self) -> None:
            self.messages = [*asked, Message(role="assistant", content="reply")]

    await ui_commands(cast("Any", UI()))["/retry"](Retried(), "")
    assert sent == [asked]
