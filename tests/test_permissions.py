"""Permissions: which tool calls run, which ask the user, which are denied."""

import os
from pathlib import Path
from typing import Any

import pytest

from coreloop import Agent, AgentHooks, Message, ToolCall
from coreloop.hooks import Deny, MaxTurnsHook
from coreloop.permissions import Decision, Permissions, Request, command_paths
from coreloop.tools import make_tools
from coreloop.types import FunctionCall


def decide(perms: Permissions, tool: str, root: Path, **args: Any) -> str:
    return perms.decide(tool, args, root)[0]


def test_rules_by_tool_and_path(tmp_path: Path):
    perms = Permissions(
        allow=["read", "edit:docs/*"],
        ask=["edit", "bash"],
        deny=["*:secrets/*"],
    )
    assert decide(perms, "read", tmp_path, path="a.txt") == "allow"
    assert decide(perms, "edit", tmp_path, path="a.txt") == "ask"
    assert decide(perms, "edit", tmp_path, path="docs/x.md") == "allow"  # a glob beats a name
    assert decide(perms, "read", tmp_path, path="secrets/key") == "deny"  # deny always wins
    assert decide(perms, "bash", tmp_path, command="ls") == "ask"
    assert decide(perms, "ls", tmp_path, path=".") == "allow"  # the default


def test_an_exact_path_beats_a_glob_and_ask_wins_a_tie(tmp_path: Path):
    perms = Permissions(ask=["write:~/.coreloop/*"], default="deny")
    home = Path("~/.coreloop/plugins/p.py").expanduser()
    assert decide(perms, "write", tmp_path, path=str(home)) == "ask"
    perms.add("allow", f"write:{home}")
    assert decide(perms, "write", tmp_path, path=str(home)) == "allow"
    perms.add("allow", "write:~/.coreloop/*")
    assert decide(perms, "write", tmp_path, path=str(home.with_name("q.py"))) == "ask"
    assert decide(perms, "write", tmp_path, path="elsewhere.txt") == "deny"


@pytest.mark.asyncio
async def test_brackets_in_the_root_or_an_allowed_path_are_literal(tmp_path: Path):
    root = tmp_path / "a[b]"
    perms = Permissions(deny=["*:secrets/*"], ask=["edit", "edit:app/*"])
    assert decide(perms, "read", root, path="secrets/key") == "deny"

    async def always(_request: Request) -> Decision:
        return Decision(True, always=True)

    perms.asker = always
    args = {"path": "app/[id]/page.tsx"}
    assert await perms.on_before_tool(Agent("m", root=str(root)), "edit", args, CALL) is None
    assert decide(perms, "edit", root, **args) == "allow"
    assert decide(perms, "edit", root, path="app/i/page.tsx") == "ask"


def test_a_rule_with_a_path_does_not_match_a_call_without_one(tmp_path: Path):
    perms = Permissions(deny=["bash:/tmp/*"])
    assert decide(perms, "bash", tmp_path, command="ls") == "allow"


def test_from_config_checks_the_default():
    perms = Permissions.from_config({"ask": ["bash"], "default": "allow"})
    assert perms.rules[-1] == ("ask", "bash")
    assert ("protect", "*:~/.ssh/*") in perms.rules  # the default protect rules
    with pytest.raises(ValueError, match="allow, ask or deny"):
        Permissions.from_config({"default": "maybe"})


def test_of_finds_the_hook_in_a_chain():
    perms = Permissions()
    assert Permissions.of(Agent("m", hooks=[MaxTurnsHook(3), perms])) is perms
    assert Permissions.of(Agent("m")) is None


CALL = ToolCall.model_validate(
    {"id": "1", "type": "function", "function": {"name": "edit", "arguments": "{}"}}
)


@pytest.mark.asyncio
async def test_asking_allows_once_always_or_denies_with_a_reason(tmp_path: Path):
    answers = [Decision(True), Decision(False, reason="use b.txt"), Decision(True, always=True)]
    answers.append(Decision(False))
    asked: list[Request] = []

    async def asker(request: Request) -> Decision:
        asked.append(request)
        return answers.pop(0)

    perms = Permissions(ask=["edit"], asker=asker)
    agent = Agent("m", root=str(tmp_path))
    args = {"path": "a.txt", "old_text": "x", "new_text": "y"}
    assert await perms.on_before_tool(agent, "edit", args, CALL) is None
    denied = await perms.on_before_tool(agent, "edit", args, CALL)
    assert isinstance(denied, Deny) and "use b.txt" in denied.reason
    assert await perms.on_before_tool(agent, "edit", args, CALL) is None  # always
    assert await perms.on_before_tool(agent, "edit", args, CALL) is None  # not asked again
    assert len(asked) == 3
    assert asked[0].path == (tmp_path / "a.txt").resolve()
    other = await perms.on_before_tool(agent, "edit", {**args, "path": "b.txt"}, CALL)
    assert isinstance(other, Deny) and other.reason == "Not run: the user declined."
    assert len(asked) == 4  # always covered a.txt only


@pytest.mark.asyncio
async def test_always_covers_later_calls_without_a_path(tmp_path: Path):
    """ "always" on a bash call beats a bare ask rule, but not a more specific one, a deny
    or the check of paths outside the root."""
    asked: list[Request] = []

    async def asker(request: Request) -> Decision:
        asked.append(request)
        return Decision(True, always=True)

    root, outside = tmp_path / "repo", tmp_path / "other"
    root.mkdir()
    outside.mkdir()
    perms = Permissions(ask=["bash", "bash:sub/*"], deny=["write"], asker=asker)
    agent = Agent("m", root=str(root))
    assert await perms.on_before_tool(agent, "bash", {"command": "echo 1"}, CALL) is None
    assert await perms.on_before_tool(agent, "bash", {"command": "echo 2"}, CALL) is None
    assert len(asked) == 1
    assert decide(perms, "bash", root, command="ls", workdir="sub/x") == "ask"
    assert decide(perms, "bash", root, command=f"ls {outside.as_posix()}") == "ask"
    perms.add("deny", "bash")
    assert decide(perms, "bash", root, command="echo 3") == "deny"


@pytest.mark.asyncio
async def test_without_an_asker_a_call_that_needs_asking_is_denied(tmp_path: Path):
    perms = Permissions(ask=["bash"])
    denied = await perms.on_before_tool(Agent("m", root=str(tmp_path)), "bash", {}, CALL)
    assert isinstance(denied, Deny) and "no one can be asked" in denied.reason


class Scripted(AgentHooks):
    """Plays the model: one write call, then a final answer."""

    def __init__(self) -> None:
        self.replies = [
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        function=FunctionCall(
                            name="write", arguments='{"path": "a.txt", "content": "hi"}'
                        ),
                    )
                ],
            ),
            Message(role="assistant", content="done"),
        ]

    async def on_before_llm(self, agent: Agent) -> Message | None:
        return self.replies.pop(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [None, Decision(True)])
async def test_a_real_write_runs_only_when_allowed(tmp_path: Path, answer: Decision | None):
    async def asker(request: Request) -> Decision:
        assert answer is not None
        return answer

    perms = Permissions(ask=["write"], asker=asker if answer else None)
    agent = Agent("m", root=str(tmp_path), tools=make_tools(tmp_path), hooks=[Scripted(), perms])
    async for _ in agent.run([Message(role="user", content="write it")]):
        pass
    result = next(m for m in agent.messages if m.role == "tool")
    if answer is None:
        assert not (tmp_path / "a.txt").exists()
        assert result.is_error and "no one can be asked" in (result.content or "")
    else:
        assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "hi"


def test_a_single_string_is_one_rule(tmp_path: Path):
    perms = Permissions.from_config({"deny": "bash", "ask": "edit"})
    assert decide(perms, "bash", tmp_path, command="ls") == "deny"
    assert decide(perms, "edit", tmp_path, path="a.txt") == "ask"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def test_protected_paths_are_denied_for_every_tool(tmp_path: Path, home: Path):
    tmp_path = tmp_path / "project"  # home is outside it
    perms = Permissions(allow=["*"])
    assert decide(perms, "read", tmp_path, path=str(home / ".claude" / "settings.json")) == "deny"
    assert decide(perms, "bash", tmp_path, command="cat ~/.ssh/id_rsa") == "deny"
    assert decide(perms, "bash", tmp_path, command='grep -r x "$HOME/.claude/projects"') == "deny"
    assert decide(Permissions(protect=[]), "bash", tmp_path, command="cat ~/.ssh/id_rsa") == "ask"


def test_the_protected_directories_themselves_are_denied(tmp_path: Path, home: Path):
    root = tmp_path / "project"
    perms = Permissions(allow=["*"])
    assert decide(perms, "grep", root, path=str(home / ".ssh"), pattern=".") == "deny"
    assert decide(perms, "ls", root, path=str(home / ".claude")) == "deny"
    assert decide(perms, "bash", root, command="grep -r BEGIN ~/.ssh") == "deny"
    assert decide(perms, "bash", root, command="tar cf - ~/.claude") == "deny"


def test_claude_skills_and_agents_are_readable_but_not_writable(tmp_path: Path, home: Path):
    root = tmp_path / "project"
    skill = str(home / ".claude" / "skills" / "x" / "SKILL.md")
    perms = Permissions(allow=["*"])
    assert decide(perms, "read", root, path=skill) == "allow"
    assert (
        decide(perms, "grep", root, path=str(home / ".claude" / "skills"), pattern="a") == "allow"
    )
    assert decide(perms, "ls", root, path=str(home / ".claude" / "agents")) == "allow"
    assert decide(perms, "read", root, path=str(home / ".claude" / "CLAUDE.md")) == "allow"
    assert decide(perms, "write", root, path=skill) == "deny"
    assert decide(perms, "bash", root, command=f"cat {skill}") == "deny"
    assert decide(perms, "read", root, path=str(home / ".claude" / "settings.json")) == "deny"
    # the exceptions lift only protect rules, never the user's own denies
    mine = Permissions(deny=["read:~/.claude/skills/*"])
    assert decide(mine, "read", root, path=skill) == "deny"
    # and protect = [...] replaces them with the defaults
    assert decide(Permissions(protect=["*:~/.claude/*"]), "read", root, path=skill) == "deny"


def test_a_config_subagent_with_its_own_rules_keeps_protect_and_its_exceptions(
    tmp_path: Path, home: Path
):
    from coreloop.subagents import _hooks

    parent = Agent("m", root=str(tmp_path), hooks=Permissions())
    (child,) = _hooks({"permissions": {"allow": ["read"]}}, parent)
    assert isinstance(child, Permissions)
    skill = str(home / ".claude" / "skills" / "x.md")
    assert decide(child, "read", tmp_path, path=skill) == "allow"
    assert decide(child, "read", tmp_path, path=str(home / ".claude" / "x.json")) == "deny"


def test_command_switches_are_not_drive_paths(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    perms = Permissions(allow=["bash"])
    for command in ["cmd /c dir", "taskkill /F /PID 12", "sed -i '/x/d' a.txt"]:
        assert decide(perms, "bash", root, command=command) == "allow", command


def test_bash_paths_outside_the_root_ask(tmp_path: Path, home: Path):
    root, other = tmp_path / "project", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    perms = Permissions(allow=["bash"])
    for command in [
        f"sed -n 1p {other}/x.py",
        f"cat {other.as_posix()}/x.py 2>/dev/null",
        "ls ../other",
        f"find . -newer={other}",
    ]:
        assert decide(perms, "bash", root, command=command) == "ask", command
    for command in [
        "ls -la",
        f"cat {root}/a.py",
        'grep -rn "/api/v1" src 2>/dev/null',
        "sed 's/a/b/' x.txt",
        "curl https://example.com/a/b",
    ]:
        assert decide(perms, "bash", root, command=command) == "allow", command
    assert perms.decide("bash", {"command": f"cat {other}/x.py"}, root)[1] == other / "x.py"
    perms.add("allow", f"bash:{other}/*")
    assert decide(perms, "bash", root, command=f"cat {other}/x.py") == "allow"


def test_deny_rules_match_bash_paths_that_do_not_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)  # on Windows /x is on the current drive
    command = "mkdir -p /nowhere/a/b"
    assert (
        decide(Permissions(deny=["bash:/nowhere/*"]), "bash", tmp_path, command=command) == "deny"
    )
    assert (
        decide(Permissions(protect=["*:/nowhere/*"]), "bash", tmp_path, command=command) == "deny"
    )
    # without a deny rule it may be a regex or a URL path, so it does not ask
    assert decide(Permissions(), "bash", tmp_path, command=command) == "allow"


def test_quoted_pieces_of_a_bash_word_are_one_path(tmp_path: Path, home: Path):
    root = tmp_path / "project"
    root.mkdir()
    perms = Permissions(allow=["bash"])
    for command in [
        'cat ~/".ssh"/id_rsa',
        "cat ~/'.ssh'/id_rsa",
        'cat "$HOME"/.ssh/id_rsa',
        "cat ~/.s\\sh/id_rsa",
        'bash -c "cat ~/.ssh/id_rsa"',
    ]:
        assert decide(perms, "bash", root, command=command) == "deny", command


@pytest.mark.skipif(os.name != "nt", reason="Git Bash drive paths")
def test_git_bash_drive_paths_are_windows_paths(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    drive, rest = tmp_path.drive[0].lower(), tmp_path.as_posix()[3:]
    assert command_paths(f"ls /{drive}/{rest}", root) == [tmp_path.resolve()]
    assert decide(Permissions(), "bash", root, command=f"ls /{drive}/{rest}") == "ask"


@pytest.mark.asyncio
async def test_an_outside_path_without_an_asker_is_denied_as_a_boundary(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    agent = Agent("m", root=str(root))
    denied = await Permissions().on_before_tool(agent, "bash", {"command": "ls .."}, CALL)
    assert isinstance(denied, Deny)
    assert "outside the project root" in denied.reason and "not an error" in denied.reason
