"""What the REPL promises, as scenarios: keys typed, what the user then sees.

Each scenario runs through ``coreloop.cli.repl()`` (``_tui_harness.play``) in the
terminal UI's inline and full-screen modes, with real keystrokes, unless it says
otherwise; ``modes=ALL`` adds piped stdin (``plain``), one line per Enter. ``covers`` names the rows of the key and
command tables (and the ``!cmd``/``@path`` bullets) in ``docs/cli.md`` that it checks;
``test_every_documented_key_and_command_has_a_scenario`` fails when a documented row
has none, so a new key or command needs a scenario.

To add one: write what the user does and sees, run it, watch it fail, then fix the code.
"""

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from _tui_harness import (
    ALT_ENTER,
    CTRL_C,
    CTRL_D,
    CTRL_J,
    CTRL_L,
    CTRL_O,
    CTRL_T,
    DOWN,
    ENTER,
    ESC,
    MODES,
    SHIFT_TAB,
    TAB,
    UP,
    Check,
    FakeAgent,
    Hidden,
    Script,
    See,
    Sent,
    Step,
    end,
    paste,
    play,
    reply,
    wait_for_abort,
)

from coreloop.cli import _recap_panel, _tui
from coreloop.cli._live import live_area
from coreloop.events import Compacted, LLMDelta, LLMEnd, RunEnd, RunStart, ToolEnd, ToolStart
from coreloop.types import FunctionCall, Message, ToolCall, Usage

DOCS = Path(__file__).parent.parent / "docs" / "cli.md"

Setup = Callable[[pytest.MonkeyPatch, Path], Any]

TERMINAL = ("inline", "fullscreen")
ALL = MODES  # also piped stdin


@dataclass
class Scenario:
    name: str
    covers: tuple[str, ...]
    steps: list[Step]
    script: Script = reply
    modes: tuple[str, ...] = TERMINAL
    setup: Setup | None = None  # runs first; its return value is Session.data


# -- model scripts and setups -----------------------------------------------------------


async def read_tool(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """Calls read once; the result has 10 lines."""
    call = ToolCall(
        id="c1", function=FunctionCall(name="read", arguments=json.dumps({"path": "a"}))
    )
    yield LLMEnd(run_id="r", message=Message(role="assistant", tool_calls=[call]))
    yield ToolStart(run_id="r", call=call)
    content = "\n".join(f"line {i}" for i in range(10))
    yield ToolEnd(run_id="r", call=call, result=Message(role="tool", name="read", content=content))
    yield LLMEnd(run_id="r", message=Message(role="assistant", content="done"))
    yield end()


def asks_user(question: str, options: list[str]) -> Script:
    """First run: gets the ask_user tool and says "ready". Later runs ask *question*
    with *options* and reply "You chose <answer>"."""

    async def script(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
        from coreloop.tools.ask import make_ask_tool

        if "ask_user" not in agent.tools:
            agent.tools["ask_user"] = make_ask_tool()
            yield LLMEnd(run_id="r", message=Message(role="assistant", content="ready"))
            yield end()
            return
        args = {"question": question, "options": options}
        call = ToolCall(id="q1", function=FunctionCall(name="ask_user", arguments=json.dumps(args)))
        yield LLMEnd(run_id="r", message=Message(role="assistant", tool_calls=[call]))
        yield ToolStart(run_id="r", call=call)
        answer = await agent.tools["ask_user"].fn(**args)
        yield ToolEnd(
            run_id="r", call=call, result=Message(role="tool", name="ask_user", content=answer)
        )
        yield LLMEnd(run_id="r", message=Message(role="assistant", content=f"You chose {answer}"))
        yield end()

    return script


def _call(i: int, name: str = "read") -> ToolCall:
    args = json.dumps({"path": f"f{i}"})
    return ToolCall(id=f"c{i}", function=FunctionCall(name=name, arguments=args))


async def thinks_then_reads_twice(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """A typical agent turn: thinks, calls read twice (10-line results), answers."""
    calls = [_call(1), _call(2)]
    msg = Message(role="assistant", reasoning="plan the reads", tool_calls=calls)
    yield LLMEnd(run_id="r", message=msg)
    for i, call in enumerate(calls, 1):
        yield ToolStart(run_id="r", call=call)
        content = "\n".join(f"f{i} line {n}" for n in range(10))
        result = Message(role="tool", name="read", content=content)
        yield ToolEnd(run_id="r", call=call, result=result)
    yield LLMEnd(run_id="r", message=Message(role="assistant", content="done"))
    yield end()


async def streams_then_waits(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    yield LLMDelta(
        run_id="r", message=Message(role="assistant", content="partial words", partial=True)
    )
    await agent.aborted.wait()
    yield end(reason="aborted")


async def compacts_then_answers(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """Compacts on its own (812k -> 6k tokens) before it answers."""
    yield Compacted(
        run_id="r", reason="auto", tokens_before=812 * 1024, tokens_after=6 * 1024, summary="sum"
    )
    yield LLMEnd(run_id="r", message=Message(role="assistant", content="answer"))
    yield end()


async def thinks(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    msg = Message(role="assistant", content="answer", reasoning="deep thoughts")
    yield LLMEnd(run_id="r", message=msg)
    yield end()


def shell(output: str, code: int = 0) -> Setup:
    """``!cmd`` prints *output* (prefixed with the command for ``ran``)."""

    def setup(mp: pytest.MonkeyPatch, root: Path) -> None:
        def run(cmd: str, _root: Path) -> tuple[int, str]:
            return code, output.replace("{cmd}", cmd)

        mp.setattr(_tui, "run_shell", run)

    return setup


def file_in_root(mp: pytest.MonkeyPatch, root: Path) -> None:
    (root / "a.txt").write_text("alpha", encoding="utf-8")


def files_to_mention(mp: pytest.MonkeyPatch, root: Path) -> None:
    (root / "a.txt").write_text("alpha", encoding="utf-8")
    (root / "my notes.txt").write_text("beta", encoding="utf-8")
    (root / "sub").mkdir()


async def reads_big_file(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """Calls read once; the result is 2,400 characters (about 600 tokens)."""
    call = _call(1)
    yield LLMEnd(run_id="r", message=Message(role="assistant", tool_calls=[call]))
    yield ToolStart(run_id="r", call=call)
    result = Message(role="tool", name="read", tool_call_id=call.id, content="x" * 2400)
    yield ToolEnd(run_id="r", call=call, result=result)
    yield LLMEnd(run_id="r", message=Message(role="assistant", content="done"))
    yield end()


async def delegates(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """Calls the explore subagent, which reads notes.md (asking permission first);
    the subagent's events reach the UI through the trace sink, as a real one's do."""
    from coreloop.permissions import Permissions, Request

    args = json.dumps({"task": "find the notes " + "and more " * 20 + "TAIL\nin detail"})
    call = ToolCall(id="e1", function=FunctionCall(name="explore", arguments=args))
    yield LLMEnd(run_id="r", message=Message(role="assistant", tool_calls=[call]))
    yield ToolStart(run_id="r", call=call)
    assert agent.trace is not None
    agent.trace(RunStart(run_id="s1", depth=1, model="m1", parent_call_id="e1"))
    inner = _call(7)
    agent.trace(ToolStart(run_id="s1", depth=1, call=inner))
    perms = Permissions.of(cast("Any", agent))
    allowed = True
    if perms is not None and perms.asker is not None:
        decision = await perms.asker(Request("read", {"path": "f7"}, None, inner))
        allowed = decision.allow
    result = Message(role="tool", name="read", content="the notes body" if allowed else "denied")
    agent.trace(ToolEnd(run_id="s1", depth=1, call=inner, result=result))
    agent.trace(RunEnd(run_id="s1", depth=1, reason="done", usage=Usage()))
    found = Message(role="tool", name="explore", content="notes are in f7")
    yield ToolEnd(run_id="r", call=call, result=found)
    yield LLMEnd(run_id="r", message=Message(role="assistant", content="all done"))
    yield end()


async def delegates_in_parallel(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """Two subagents, alpha and beta, run at once: their tool calls finish in turn,
    and alpha's last call, with long arguments, runs until a step sets agent.released.
    Both then end, and their results come back once a step sets agent.collected."""

    def sub(cid: str, name: str) -> ToolCall:
        args = json.dumps({"name": name, "task": f"task {name} " + "and more " * 10})
        return ToolCall(id=cid, function=FunctionCall(name="subagent", arguments=args))

    a, b = sub("pa", "alpha"), sub("pb", "beta")
    yield LLMEnd(run_id="r", message=Message(role="assistant", tool_calls=[a, b]))
    yield ToolStart(run_id="r", call=a)
    yield ToolStart(run_id="r", call=b)
    assert agent.trace is not None
    agent.trace(RunStart(run_id="sa", depth=1, model="m1", parent_call_id="pa"))
    agent.trace(RunStart(run_id="sb", depth=1, model="m1", parent_call_id="pb"))
    for run, n in (("sa", 1), ("sb", 2), ("sa", 3)):
        inner = _call(n)
        agent.trace(ToolStart(run_id=run, depth=1, call=inner))
        result = Message(role="tool", name="read", content=f"body {n}")
        agent.trace(ToolEnd(run_id=run, depth=1, call=inner, result=result))
    long = json.dumps({"command": "x" * 300})
    slow = ToolCall(id="slow", function=FunctionCall(name="bash", arguments=long))
    agent.trace(ToolStart(run_id="sa", depth=1, call=slow))
    while not getattr(agent, "released", False):
        await asyncio.sleep(0.02)
    done = Message(role="tool", name="bash", content="ok")
    agent.trace(ToolEnd(run_id="sa", depth=1, call=slow, result=done))
    for run in ("sa", "sb"):
        agent.trace(RunEnd(run_id=run, depth=1, reason="done", usage=Usage()))
    while not getattr(agent, "collected", False):  # results come when all calls are done
        await asyncio.sleep(0.02)
    for call in (a, b):
        yield ToolEnd(run_id="r", call=call, result=Message(role="tool", content="ok"))
    yield LLMEnd(run_id="r", message=Message(role="assistant", content="all done"))
    yield end()


def owner_before(s: Any, line: str) -> str:
    """The name of the last subagent heading above *line*."""
    screen = s.screen()
    heads = re.findall(r"\u25b8 (\w+)", screen[: screen.index(line)])
    return heads[-1] if heads else ""


def calls_view(mp: pytest.MonkeyPatch, root: Path) -> None:
    """[config.ui.core] subagents = "calls": every subagent call in the transcript."""
    from coreloop import profiles

    config = Path(os.environ["CORELOOP_CONFIG"])
    text, n = re.subn(
        r'subagents\s*=\s*"summary"', 'subagents = "calls"', config.read_text("utf-8")
    )
    assert n == 1
    config.write_text(text, encoding="utf-8")
    profiles._load_config.cache_clear()


def release(s: Any) -> bool:
    s.agent.released = True
    return True


def collect(s: Any) -> bool:
    s.agent.collected = True
    return True


def live_fits(s: Any) -> bool:
    width = s.tui._width()
    return all(len(line) <= width for line in live(s).splitlines())


async def explores(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """Reads f1 and f2, greps, lists a directory, then runs bash and answers."""
    grep = ToolCall(id="g", function=FunctionCall(name="grep", arguments='{"pattern": "def x"}'))
    ls = ToolCall(id="l", function=FunctionCall(name="ls", arguments='{"path": "sub"}'))
    bash = ToolCall(id="b", function=FunctionCall(name="bash", arguments='{"command": "make"}'))
    for calls in ([_call(1), _call(2)], [grep, ls], [bash]):
        yield LLMEnd(run_id="r", message=Message(role="assistant", tool_calls=calls))
        for call in calls:
            yield ToolStart(run_id="r", call=call)
            out = Message(role="tool", name=call.function.name, content=f"out {call.id}")
            yield ToolEnd(run_id="r", call=call, result=out)
    yield LLMEnd(run_id="r", message=Message(role="assistant", content="all done"))
    yield end()


def card(s: Any) -> str:
    """The question on the card shown now, or ""."""
    q = s.tui._question
    return q.text if q is not None else ""


def asks_permission(mp: pytest.MonkeyPatch, root: Path) -> None:
    """The agent gets a Permissions hook that asks before read."""
    from coreloop.permissions import Permissions

    real = FakeAgent.__init__

    def init(self: FakeAgent, *a: Any, **k: Any) -> None:
        real(self, *a, **k)
        self.hooks = Permissions(ask=["read"])

    mp.setattr(FakeAgent, "__init__", init)


def clipboard(mp: pytest.MonkeyPatch, root: Path) -> list[str]:
    copied: list[str] = []
    mp.setattr(_tui, "copy_os", copied.append)
    return copied


def summariser(mp: pytest.MonkeyPatch, root: Path) -> None:
    import importlib

    async def complete(*_a: Any, **_k: Any) -> Message:
        return Message(role="assistant", content="the summary")

    mp.setattr(importlib.import_module("coreloop.complete"), "complete", complete)


def recapper(mp: pytest.MonkeyPatch, root: Path) -> None:
    import importlib

    async def complete(*_a: Any, **_k: Any) -> Message:
        text = "Goal: greet people\nDone: said hello\nDecided: none\nQuestion: Shall we?\nNext: go"
        return Message(role="assistant", content=text)

    mp.setattr(importlib.import_module("coreloop.complete"), "complete", complete)


def auto_recap(
    next_message: str = "run the tests",
    delay: float = 0.05,
    seconds: float = 0.0,
    goal: str = "fix the parser",
) -> Setup:
    """The recap panel comes after *delay*; its model call takes *seconds*. The
    session's data is the list of calls made."""

    def setup(mp: pytest.MonkeyPatch, root: Path) -> list[str]:
        import importlib

        calls: list[str] = []

        async def complete(*_a: Any, **_k: Any) -> Message:
            calls.append("started")
            await asyncio.sleep(seconds)
            calls.append("finished")
            text = f"Goal: {goal}\nDone: read a\nQuestion: none\nNext: {next_message}"
            return Message(role="assistant", content=text)

        mp.setattr(importlib.import_module("coreloop.complete"), "complete", complete)
        mp.setattr(_recap_panel, "RECAP_DELAY", delay)
        return calls

    return setup


def live(s: Any) -> str:
    """The text between the conversation and the editor."""
    return "".join(text for _, text, *_ in live_area(s.tui))


def no_models(mp: pytest.MonkeyPatch, root: Path) -> None:
    async def none(self: FakeAgent) -> list[str]:
        return []

    mp.setattr(FakeAgent, "list_models", none)


def failing(exc: BaseException) -> Script:
    """A model whose first request raises *exc*; later ones reply normally."""

    async def script(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
        if len(agent.received) == 1:
            raise exc
        async for ev in reply(agent, messages):
            yield ev

    return script


def http_error(status: int) -> BaseException:
    request = httpx.Request("POST", "http://localhost:8080/v1/chat/completions")
    response = httpx.Response(status, text="slow down", request=request)
    return httpx.HTTPStatusError(f"HTTP {status}", request=request, response=response)


async def hits_max_turns(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    yield LLMEnd(run_id="r", message=Message(role="assistant", tool_calls=[_call(1)]))
    yield end(reason="max_turns")


async def empty_reply(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    yield LLMEnd(run_id="r", message=Message(role="assistant", content=""))
    yield end()


async def tool_runs_until_esc(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    call = _call(1, "bash")
    yield LLMEnd(run_id="r", message=Message(role="assistant", tool_calls=[call]))
    yield ToolStart(run_id="r", call=call)
    await agent.aborted.wait()
    yield end(reason="aborted")


async def slow_then_reply(agent: FakeAgent, messages: list[Message]) -> AsyncIterator[Any]:
    """The first run takes 0.5 s; the others reply at once."""
    if len(agent.received) == 1:
        await asyncio.sleep(0.5)
    async for ev in reply(agent, messages):
        yield ev


def slow_summariser(mp: pytest.MonkeyPatch, root: Path) -> None:
    import importlib

    async def complete(*_a: Any, **_k: Any) -> Message:
        await asyncio.sleep(10)
        return Message(role="assistant", content="never")

    mp.setattr(importlib.import_module("coreloop.complete"), "complete", complete)


def in_root_with_sub(mp: pytest.MonkeyPatch, root: Path) -> None:
    (root / "sub").mkdir()
    mp.chdir(root)


def project_skill(mp: pytest.MonkeyPatch, root: Path) -> None:
    skills = root / ".coreloop" / "skills"
    skills.mkdir(parents=True)
    text = "---\nname: demo\ndescription: d\ntools: read\n---\nDo the demo.\n"
    (skills / "demo.md").write_text(text, encoding="utf-8")


def template_skill(mp: pytest.MonkeyPatch, root: Path) -> None:
    """A user skill written as a template: a request, a prepared bash call, a user turn."""
    import os

    skills = Path(os.environ["CORELOOP_HOME"]) / "skills"
    skills.mkdir(parents=True)
    text = (
        "---\ndescription: Check the tree\ntools: bash\n---\n"
        "Look at the tree for {{args}}.\n\n## assistant\n\n- bash: git status --short {{args}}\n\n"
        "## user\n\nSummarise what changed.\n"
    )
    (skills / "tree.md").write_text(text, encoding="utf-8")


def project_template_skill(mp: pytest.MonkeyPatch, root: Path) -> None:
    skills = root / ".coreloop" / "skills"
    skills.mkdir(parents=True)
    text = "---\ntools: bash\n---\nCheck.\n\n## assistant\n\n- bash: git status\n"
    (skills / "peek.md").write_text(text, encoding="utf-8")


def _template_turn(s: Any) -> bool:
    """The last request: the skill and request, the prepared call, the skill's user turn."""
    if not s.agent.received or len(s.agent.received[-1]) < 3:
        return False
    first, call, last = s.agent.received[-1][-3:]
    (tc,) = call.tool_calls or []
    return (
        '<skill name="tree">' in (first.content or "")
        and "Look at the tree for my dir." in (first.content or "")
        and call.meta.get("prepared")
        and json.loads(tc.function.arguments) == {"command": "git status --short 'my dir'"}
        and last.content == "Summarise what changed."
    )


def tools_agents_skills(mp: pytest.MonkeyPatch, root: Path) -> dict[str, Any]:
    """A built-in tool, a plugin tool, the subagent tool and a user skill."""
    import os

    from coreloop import tool
    from coreloop.toolset import build_tools

    @tool
    def shout(text: str) -> str:
        """Shout."""
        return text.upper()

    from coreloop import profiles
    from coreloop.subagents import make_subagent_tool

    skills = Path(os.environ["CORELOOP_HOME"]) / "skills"
    skills.mkdir(parents=True)
    (skills / "greet.md").write_text("---\ndescription: Say hi\n---\nHi.\n", encoding="utf-8")
    project = root / ".coreloop" / "skills"
    project.mkdir(parents=True)
    text = "---\ndescription: Say hi\ntools: grep\n---\nHi from here.\n"
    (project / "greet.md").write_text(text, encoding="utf-8")
    (project / "model.md").write_text("Pretend.\n", encoding="utf-8")
    config = Path(os.environ["CORELOOP_CONFIG"])
    agents = (
        '\n[config.agents.explore]\ndescription = "Search read-only"\nprofile = "qq"\n'
        'tools = ["read", "grep"]\nmax_turns = 5\n'
        '\n[config.agents.review]\ndescription = "Review"\n'
    )
    config.write_text(config.read_text(encoding="utf-8") + agents, encoding="utf-8")
    profiles._load_config.cache_clear()
    explore = {"description": "Search read-only", "profile": "qq", "tools": ["read", "grep"]}
    tools = build_tools(["read", "subagent", "shout", "skill"], root)
    return {"tools": [*tools, make_subagent_tool("explore", {**explore, "max_turns": 5})]}


def sessions(s: Any) -> list[Path]:
    from coreloop.cli._run import _saved_sessions

    return _saved_sessions()


ROWS = "\n".join(f"row {i}" for i in range(30))


def effort(s: Any) -> str | None:
    return (s.agent.llm_extra_body or {}).get("reasoning_effort")


# -- the scenarios ----------------------------------------------------------------------

SCENARIOS = [
    # keys
    Scenario(
        "enter sends and the reply renders as markdown",
        ("Enter",),
        ["hi there" + ENTER, See("hi there"), See("Hello there"), Sent("hi there")],
    ),
    Scenario(
        "alt+enter, ctrl+j and backslash-enter make newlines; a paste is one message",
        ("Alt+Enter, Ctrl+J, `\\` then Enter",),
        [
            "a" + ALT_ENTER + "b" + ENTER,
            Check("alt+enter", lambda s: s.sent()[-1:] == ["a\nb"]),
            "c" + CTRL_J + "d" + ENTER,
            Check("ctrl+j", lambda s: s.sent()[-1:] == ["c\nd"]),
            "e\\" + ENTER + "f" + ENTER,
            Check("backslash-enter", lambda s: s.sent()[-1:] == ["e\nf"]),
            paste("one\r\ntwo") + ENTER,
            Check("paste", lambda s: s.sent()[-1:] == ["one\ntwo"]),
        ],
    ),
    Scenario(
        "tab completes a command",
        ("Tab",),
        # Typed, then Tab once the menu is there; Enter on a complete /name runs it.
        ["/hotk", TAB, Check("completed", lambda s: s.tui.buffer.text == "/hotkeys"), ENTER]
        + [See("Shift+Tab")],
    ),
    Scenario(
        "after work with tools a recap appears, and tab takes its suggestion",
        ("Tab",),
        [
            "go" + ENTER,
            See("done"),
            Check("panel", lambda s: "fix the parser" in live(s)),
            Check("suggestion", lambda s: "run the tests" in s.tui._placeholder()),
            Check("history unchanged", lambda s: "parser" not in str(s.agent.messages)),
            TAB,
            Check("in the editor", lambda s: s.tui.buffer.text == "run the tests"),
            Check("not sent", lambda s: s.sent() == ["go"]),
            Check("panel still there", lambda s: "fix the parser" in live(s)),
            ENTER,
            Sent("run the tests"),
        ],
        script=read_tool,
        setup=auto_recap(),
    ),
    Scenario(
        "the next message or command clears the recap and its suggestion",
        (),
        [
            "go" + ENTER,
            Check("panel", lambda s: "fix the parser" in live(s)),
            "/usage" + ENTER,
            See("Context:"),
            Check("cleared", lambda s: live(s) == "" and "tests" not in s.tui._placeholder()),
        ],
        script=read_tool,
        setup=auto_recap(),
    ),
    Scenario(
        "typing cancels a recap being written",
        (),
        [
            "go" + ENTER,
            Check("started", lambda s: s.data == ["started"]),
            "x",
            0.6,
            Check("stopped", lambda s: s.data == ["started"] and live(s) == ""),
            CTRL_C,
        ],
        script=read_tool,
        setup=auto_recap(seconds=0.4),
    ),
    Scenario(
        "typing before the recap starts means there is none",
        (),
        ["go" + ENTER, See("done"), "x", 0.6, Check("no call", lambda s: s.data == []), CTRL_C],
        script=read_tool,
        setup=auto_recap(delay=0.4),
    ),
    Scenario(
        "esc hides the recap",
        ("Esc",),
        [
            "go" + ENTER,
            Check("panel", lambda s: "fix the parser" in live(s)),
            ESC,
            Check("hidden", lambda s: live(s) == "" and "tests" not in s.tui._placeholder()),
        ],
        script=read_tool,
        setup=auto_recap(),
    ),
    Scenario(
        "a recap without a goal shows no panel and no suggestion",
        (),
        [
            "go" + ENTER,
            See("done"),
            Check("asked", lambda s: s.data == ["started", "finished"]),
            Check("no panel", lambda s: live(s) == "" and "tests" not in s.tui._placeholder()),
        ],
        script=read_tool,
        setup=auto_recap(goal="none, no task given yet"),
    ),
    Scenario(
        "a reply without tool calls gets no recap",
        (),
        ["hi" + ENTER, See("Hello there"), 0.3, Check("no call", lambda s: s.data == [])],
        setup=auto_recap(),
    ),
    Scenario(
        "a remote endpoint gets no automatic recap",
        (),
        [
            Check("remote", lambda s: setattr(s.agent, "base_url", "https://api.x.com/v1") is None),
            "go" + ENTER,
            See("done"),
            0.3,
            Check("no call", lambda s: s.data == []),
        ],
        script=read_tool,
        setup=auto_recap(),
    ),
    Scenario(
        "up and down walk the input history",
        ("Up / Down",),
        [
            "first" + ENTER,
            0.2,
            "second" + ENTER,
            0.2,
            UP + UP + DOWN + ENTER,
            Check("resent second", lambda s: s.sent() == ["first", "second", "second"]),
        ],
    ),
    Scenario(
        "esc interrupts the agent",
        ("Esc",),
        ["go" + ENTER, 0.1, ESC, See("interrupted")],
        script=wait_for_abort,
    ),
    Scenario(
        "ctrl+c interrupts, clears the editor, then quits on a quick second press",
        ("Ctrl+C",),
        [
            "go" + ENTER,
            CTRL_C,
            See("interrupted"),
            Check("still running", lambda s: not s.quit),
            "draft",
            CTRL_C,
            Check("editor cleared", lambda s: s.tui.buffer.text == "" and not s.quit),
            CTRL_C,
            CTRL_C,
            Check("quit", lambda s: s.quit),
        ],
        script=wait_for_abort,
    ),
    Scenario("ctrl+d quits", ("Ctrl+D",), [CTRL_D, Check("quit", lambda s: s.quit)], modes=ALL),
    Scenario(
        "shift+tab cycles the thinking effort",
        ("Shift+Tab",),
        [
            SHIFT_TAB,
            Check("low", lambda s: effort(s) == "low"),
            SHIFT_TAB,
            Check("medium", lambda s: effort(s) == "medium"),
        ],
    ),
    Scenario(
        "ctrl+o expands the tool output already shown",
        ("Ctrl+O / Ctrl+T",),
        [
            "go" + ENTER,
            See("read(path=a)"),
            See("line 2"),
            Hidden("line 9"),
            See("(ctrl+o to expand)"),
            CTRL_O,
            See("line 9"),
        ],
        script=read_tool,
    ),
    Scenario(
        "ctrl+o expands the !! output already shown",
        ("Ctrl+O / Ctrl+T",),
        ["!!x" + ENTER, See("row 19"), Hidden("row 29"), CTRL_O, See("row 29")],
        setup=shell(ROWS),
    ),
    Scenario(
        "ctrl+t shows the thinking already shown as a note",
        ("Ctrl+O / Ctrl+T",),
        ["go" + ENTER, See("thought for"), Hidden("deep thoughts"), CTRL_T, See("deep thoughts")],
        script=thinks,
    ),
    Scenario(
        "ctrl+l redraws and keeps the conversation",
        ("Ctrl+L",),
        ["hi" + ENTER, See("Hello there"), CTRL_L, See("Hello there")],
    ),
    # ! and @
    Scenario(
        "!cmd output goes to the model with the next message; !!cmd stays out",
        ("!cmd",),
        [
            "!!secret" + ENTER,
            See("ran secret"),
            "!echo hi" + ENTER,
            See("ran echo hi"),
            See("goes to the model"),
            "now" + ENTER,
            Sent("ran echo hi"),
            Check("!! kept out", lambda s: "ran secret" not in s.sent()[-1]),
        ],
        setup=shell("ran {cmd}\n"),
    ),
    Scenario(
        "@path attaches a file under the root",
        ("@path",),
        ["see @a.txt" + ENTER, Sent('<file path="a.txt">\nalpha\n</file>')],
        setup=file_in_root,
    ),
    Scenario(
        "@path says what it attached and which file mentions it could not attach",
        ("@path",),
        [
            'see @a.txt @"my notes.txt" @gone.py @sub @alice' + ENTER,
            See("attached a.txt (~1 token)"),
            See("attached my notes.txt (~1 token)"),
            See("not attached: gone.py (no such file under the root)"),
            See("not attached: sub (a directory)"),
            Hidden("not attached: alice"),
            Check("both sent", lambda s: s.sent() and 'path="my notes.txt"' in s.sent()[-1]),
        ],
        setup=files_to_mention,
    ),
    Scenario(
        "the end line says how much the run added to the context",
        (),
        ["hi" + ENTER, See("Hello there"), See("+0.1k ctx")],
    ),
    Scenario(
        "a tool result that fills much of the context is flagged",
        (),
        ["go" + ENTER, See("done"), See("large result: 2,400 chars")],
        script=reads_big_file,
    ),
    Scenario(
        "resuming a session shows a recap of it",
        (),
        [
            "hi" + ENTER,
            See("Hello there"),
            0.2,
            Check("no recap after a reply without tools", lambda s: s.data == []),
            "/new" + ENTER,
            "/resume 1" + ENTER,
            See("Resumed 2 messages"),
            Check("panel", lambda s: "fix the parser" in live(s)),
        ],
        setup=auto_recap(),
    ),
    # commands
    Scenario(
        "/help lists commands",
        ("/help",),
        ["/help" + ENTER, See("/model"), See("/quit")],
        modes=ALL,
    ),
    Scenario(
        "/model lists the endpoint's models and switches",
        ("/model",),
        [
            "/model" + ENTER,
            See("Available:"),
            See("other"),
            "/model other" + ENTER,
            See("Model changed to other"),
            Check("switched", lambda s: s.agent.model == "other"),
        ],
        modes=ALL,
    ),
    Scenario(
        "/model says when the endpoint lists no models",
        (),
        ["/model" + ENTER, See("Model: m1"), See("listed no models")],
        setup=no_models,
        modes=ALL,
    ),
    Scenario(
        "/profile lists the profiles and switches to one",
        ("/profile",),
        [
            "/profile" + ENTER,
            See("Profiles:"),
            See("default"),
            "/profile default" + ENTER,
            See("Profile changed to default"),
            Check("model from the profile", lambda s: s.agent.model != "m1"),
            "/profile nope" + ENTER,
            See("Error in /profile"),
        ],
        modes=ALL,
    ),
    Scenario(
        "/think sets the effort",
        ("/think",),
        [
            "/think high" + ENTER,
            See("Thinking: high"),
            Check("high", lambda s: effort(s) == "high"),
        ],
        modes=ALL,
    ),
    Scenario(
        "/tools lists enabled and available tools",
        ("/tools",),
        ["/tools" + ENTER, See("No tools enabled."), See("Available (enable with /tools add)")],
        modes=ALL,
    ),
    Scenario(
        "/tools lists the tools with where each comes from, not agents or skills",
        (),
        [
            "/tools" + ENTER,
            See("Tools:\n  read: "),
            See("(built-in)"),
            See("  shout: Shout.  (plugin)"),
            See("  skill: Load a skill"),
            See("Agents: /agents  Skills: /skills"),
            Hidden("  subagent: "),
            Hidden("  greet: "),
        ],
        setup=tools_agents_skills,
        modes=ALL,
    ),
    Scenario(
        "/tools add and remove change the tools for the rest of the session",
        (),
        [
            "/tools add read, grep" + ENTER,
            See("Tools added: read, grep"),
            Check("added", lambda s: {"read", "grep"} <= s.agent.tools.keys()),
            "/tools remove grep" + ENTER,
            See("Tools removed: grep"),
            Check("removed", lambda s: "grep" not in s.agent.tools),
            "/tools add nope" + ENTER,
            See("Not added: "),
            "/tools remove grep" + ENTER,
            See("Not removed: not enabled: grep"),
            Check("unchanged", lambda s: set(s.agent.tools) == {"read"}),
            "/new" + ENTER,
            See("Started new conversation."),
            Check("kept by /new", lambda s: set(s.agent.tools) == {"read"}),
        ],
        modes=ALL,
    ),
    Scenario(
        "/agents shows enabled and defined agents, their settings and where they are defined",
        ("/agents",),
        [
            "/agents" + ENTER,
            See("Enabled:\n  subagent: "),
            Hidden("Available (enable with /tools add): subagent"),
            See("  explore: Search read-only  ([config.agents.explore])"),
            See("    profile=qq  tools=read,grep  max_turns=5"),
            See("Defined, not enabled (add the name to a profile's tools):\n  review: Review"),
            See("Defined in "),
            See("Change them with /self or by editing that file."),
        ],
        setup=tools_agents_skills,
        modes=ALL,
    ),
    Scenario(
        "/skills shows each skill's file, the tools it adds, and the skills not loaded",
        ("/skills",),
        [
            "/skills" + ENTER,
            See("Skills (you run one with /name; the model loads one with its skill tool):"),
            See("  greet: Say hi  (project)"),
            See("adds: grep"),
            See("Hidden by one of the same name:\n  greet: "),
            See("Not loaded:\n  model.md: named like the REPL command /model"),
            See("Folders, later ones win:"),
        ],
        setup=tools_agents_skills,
        modes=ALL,
    ),
    Scenario(
        "/root shows the root, changes it, and refuses a missing directory",
        ("/root",),
        [
            "/root" + ENTER,
            See("Root:"),
            "/root sub" + ENTER,
            See("Root changed to"),
            Check("root is sub", lambda s: Path(s.agent.root).name == "sub"),
            "/root no-such-dir" + ENTER,
            See("Not a directory"),
            Check("still sub", lambda s: Path(s.agent.root).name == "sub"),
        ],
        setup=in_root_with_sub,
        modes=ALL,
    ),
    Scenario(
        "/new clears the conversation",
        ("/new",),
        [
            "hi" + ENTER,
            See("Hello"),
            "/new" + ENTER,
            See("Started new conversation."),
            Check("history empty", lambda s: s.agent.messages == []),
        ],
        modes=ALL,
    ),
    Scenario(
        "/resume after /new restores the conversation",
        ("/resume",),
        [
            "hi" + ENTER,
            See("Hello"),
            "/new" + ENTER,
            "/resume" + ENTER,
            See("1: "),
            "/resume 1" + ENTER,
            See("Resumed 2 messages"),
            Check(
                "restored", lambda s: [m.role for m in s.agent.messages] == ["user", "assistant"]
            ),
        ],
        modes=ALL,
    ),
    Scenario(
        "/retry sends the last message again",
        ("/retry",),
        [
            "hi" + ENTER,
            See("Hello there"),
            "/retry" + ENTER,
            Check("resent", lambda s: s.sent() == ["hi", "hi"]),
        ],
    ),
    Scenario(
        "/compact replaces the history with the model's summary",
        ("/compact",),
        [
            "hi" + ENTER,
            See("Hello there"),
            "/compact" + ENTER,
            See("Compacted"),
            See("the summary"),
            Check(
                "history is the summary",
                lambda s: "the summary" in (s.agent.messages[0].content or ""),
            ),
        ],
        setup=summariser,
    ),
    Scenario(
        "auto-compaction shows one Compacted line",
        (),
        ["hi" + ENTER, See("Compacted 812k -> 6.0k tokens"), See("answer")],
        script=compacts_then_answers,
        modes=ALL,
    ),
    Scenario(
        "/recap says where the conversation stands and leaves it unchanged",
        ("/recap",),
        [
            "/recap" + ENTER,
            See("Nothing to recap."),
            "hi" + ENTER,
            See("Hello there"),
            "/recap" + ENTER,
            See("greet people"),
            See("said hello"),
            Hidden("Shall we?"),  # not in the last reply
            Check("history unchanged", lambda s: len(s.agent.messages) == 2),
        ],
        setup=recapper,
    ),
    Scenario(
        "esc stops /recap",
        (),
        ["hi" + ENTER, See("Hello there"), "/recap" + ENTER, 0.2, ESC, See("Recap interrupted")],
        setup=slow_summariser,
    ),
    Scenario(
        "/usage shows context use",
        ("/usage",),
        ["hi" + ENTER, See("Hello"), "/usage" + ENTER, See("Context: 100 tokens of 1,000")],
        modes=ALL,
    ),
    Scenario(
        "/context shows what fills the context, and the largest messages",
        ("/context",),
        [
            "go" + ENTER,
            See("done"),
            "/context" + ENTER,
            See("tool results"),
            See("your messages"),
            See("Largest:"),
            See("read(path=f1)"),
        ],
        script=reads_big_file,
        modes=ALL,
    ),
    Scenario(
        "/system shows the prompt",
        ("/system",),
        ["/system" + ENTER, See("No system prompt.")],
        modes=ALL,
    ),
    Scenario(
        "/copy copies the last reply",
        ("/copy",),
        [
            "/copy" + ENTER,
            See("Nothing to copy yet."),
            "hi" + ENTER,
            See("Hello there"),
            "/copy" + ENTER,
            See("Copied the last reply"),
            Check("on the clipboard", lambda s: s.data == ["Hello **there**"]),
        ],
        setup=clipboard,
    ),
    Scenario(
        "/config shows the config", ("/config",), ["/config" + ENTER, See("Config:")], modes=ALL
    ),
    Scenario("/hotkeys lists the keys", ("/hotkeys",), ["/hotkeys" + ENTER, See("Ctrl+O")]),
    Scenario(
        "/self sends the self skill and the request to the model",
        ("/self",),
        [
            "/self what can you do" + ENTER,
            Sent('<skill name="self"'),
            Sent("what can you do"),
            Check(
                "marked for compaction",
                lambda s: s.agent.received[-1][-1].meta.get("skill") == "self",
            ),
        ],
        modes=ALL,
    ),
    Scenario(
        "/quit ends the session",
        ("/quit",),
        ["/quit" + ENTER, Check("quit", lambda s: s.quit)],
        modes=ALL,
    ),
    # promises from the prose of docs/cli.md
    Scenario(
        "a mouse drag over the conversation copies the selected text",
        (),
        [
            "hi" + ENTER,
            See("Hello there"),
            "\x1b[<0;1;1M",  # press at the top-left
            0.2,
            "\x1b[<32;80;40M",  # drag to the bottom row, over the editor
            0.2,
            "\x1b[<0;80;40m",  # release there
            Check("copied notice", lambda s: s.tui._notice.startswith("Copied")),
            Check(
                "plain text on the clipboard",
                lambda s: (
                    len(s.data) == 1 and "Hello there" in s.data[0] and "\x1b" not in s.data[0]
                ),
            ),
        ],
        setup=clipboard,
        modes=("fullscreen",),  # inline, the terminal selects
    ),
    Scenario(
        "a click on the conversation copies nothing",
        (),
        [
            "hi" + ENTER,
            See("Hello there"),
            "\x1b[<0;5;30M",
            0.2,
            "\x1b[<0;5;30m",
            0.2,
            Check("nothing copied", lambda s: s.data == []),
        ],
        setup=clipboard,
        modes=("fullscreen",),
    ),
    Scenario(
        "ctrl+o pressed again collapses the tool output",
        (),
        ["go" + ENTER, See("line 2"), CTRL_O, See("line 9"), CTRL_O, Hidden("line 9")],
        script=read_tool,
        modes=("fullscreen",),  # inline, printed output cannot be taken back
    ),
    Scenario(
        "ctrl+o expands every cut tool output of a run",
        (),
        [
            "go" + ENTER,
            See("done"),
            Hidden("f1 line 9"),
            CTRL_O,
            See("f1 line 9"),
            See("f2 line 9"),
        ],
        script=thinks_then_reads_twice,
    ),
    Scenario(
        "ctrl+t shows the thinking of a run that then called tools",
        (),
        ["go" + ENTER, See("done"), Hidden("plan the reads"), CTRL_T, See("plan the reads")],
        script=thinks_then_reads_twice,
    ),
    Scenario(
        "esc keeps what had streamed",
        (),
        ["go" + ENTER, 0.1, ESC, See("interrupted"), See("partial words")],
        script=streams_then_waits,
    ),
    Scenario(
        "a run ends with a line of time, tokens and tokens per second",
        (),
        ["hi" + ENTER, See("Hello there"), See("tok/s")],
    ),
    Scenario(
        "a lone unknown /word lists the commands; with more words it goes to the model",
        (),
        [
            "/bogus" + ENTER,
            See("Unknown command: /bogus"),
            Check("not sent", lambda s: s.sent() == []),
            "/bogus please" + ENTER,
            Sent("/bogus please"),
        ],
    ),
    Scenario(
        "@words that are not files under the root are left alone",
        (),
        [
            "mail me@x.com about @missing and @../outside.txt" + ENTER,
            Sent("mail me@x.com about @missing and @../outside.txt"),
            Check("nothing attached", lambda s: "<file" not in s.sent()[-1]),
        ],
        setup=lambda mp, root: (root.parent / "outside.txt").write_text("no", encoding="utf-8"),
    ),
    Scenario(
        "piped stdin: each line is a message and the reply is printed as text",
        (),
        ["hi there" + ENTER, See("Hello **there**"), Sent("hi there")],
        modes=("plain",),
    ),
    Scenario(
        "a message typed while the agent works is queued and sent after",
        (),
        [
            "first" + ENTER,
            "second" + ENTER,
            Check("queued", lambda s: s.sent() == ["first"] and s.tui.queue == ["second"]),
            Check("sent after", lambda s: s.sent() == ["first", "second"]),
        ],
        script=slow_then_reply,
    ),
    # model errors and run limits
    Scenario(
        "an HTTP error is shown and the conversation carries on",
        (),
        [
            "first" + ENTER,
            See("HTTP 429"),
            "second" + ENTER,
            See("Hello"),
            Check(
                "the unanswered message is replaced, so roles still alternate",
                lambda s: (
                    [m.content for m in s.agent.received[-1] if m.role == "user"] == ["second"]
                ),
            ),
        ],
        script=failing(http_error(429)),
        modes=ALL,
    ),
    Scenario(
        "/retry after an error resends the message that failed",
        (),
        [
            "first" + ENTER,
            See("HTTP 429"),
            "/retry" + ENTER,
            See("Hello"),
            Check("resent", lambda s: s.sent() == ["first", "first"]),
        ],
        script=failing(http_error(429)),
    ),
    Scenario(
        "a server that cannot be reached is named, with what to do next",
        (),
        [
            "hi" + ENTER,
            See("cannot reach http://localhost:8080/v1"),
            See("connection refused"),
            See("/profile"),
            See("core config add"),
        ],
        script=failing(httpx.ConnectError("connection refused")),
        modes=ALL,
    ),
    Scenario(
        "a reply that takes too long is reported with the setting to raise",
        (),
        ["hi" + ENTER, See("did not finish its reply within"), See("--llm-timeout")],
        script=failing(TimeoutError()),
        modes=ALL,
    ),
    Scenario(
        "a run stopped by max_turns says so",
        (),
        ["hi" + ENTER, See("(max_turns) before a final answer")],
        script=hits_max_turns,
        modes=ALL,
    ),
    Scenario(
        "an empty reply says so",
        (),
        ["hi" + ENTER, See("The model returned an empty reply.")],
        script=empty_reply,
        modes=ALL,
    ),
    # interrupting
    Scenario(
        "esc stops a running tool",
        (),
        ["go" + ENTER, 0.2, ESC, See("interrupted"), Check("idle", lambda s: not s.tui.running)],
        script=tool_runs_until_esc,
    ),
    Scenario(
        "esc stops /compact and keeps the history",
        (),
        [
            "hi" + ENTER,
            See("Hello there"),
            "/compact" + ENTER,
            0.2,
            ESC,
            See("Compact interrupted"),
            Check("history kept", lambda s: s.agent.messages[0].content == "hi"),
        ],
        setup=slow_summariser,
    ),
    Scenario(
        "a template skill sends its request, its prepared calls and its next user turn",
        (),
        ["/tree my dir" + ENTER, Check("template turn", _template_turn)],
        modes=ALL,
        setup=template_skill,
    ),
    # confirmations
    Scenario(
        "a project template skill asks before its calls run",
        (),
        [
            "/peek" + ENTER,
            "y",  # adds bash
            Check("asking about the calls", lambda s: "bash: git status" in str(s.tui._question)),
            "n",
            See("/peek not run: its calls were not allowed"),
            Check("nothing sent", lambda s: not s.agent.received),
        ],
        setup=project_template_skill,
    ),
    Scenario(
        "a project skill asks before adding tools; only y runs it",
        (),
        [
            "/demo" + ENTER,
            Check("asking", lambda s: s.tui._question is not None),
            ENTER,
            "x",
            Check("still asking", lambda s: s.tui._question is not None),
            "n",
            See("/demo not run"),
            Check("no tool added", lambda s: "read" not in s.agent.tools),
            "/demo" + ENTER,
            Check("asking again", lambda s: s.tui._question is not None),
            "y",
            Sent('<skill name="demo"'),
            Check("tool added", lambda s: "read" in s.agent.tools),
        ],
        setup=project_skill,
    ),
    Scenario(
        "/tools completes add and remove, then tool names",
        (),
        [
            "/tools a",
            TAB,
            Check("add", lambda s: s.tui.buffer.text == "/tools add"),
            " bas",
            TAB,
            Check("bash", lambda s: s.tui.buffer.text == "/tools add bash"),
            ENTER,
            ENTER,
            See("Tools added: bash"),
            "/tools remove ba",
            TAB,
            Check("enabled name", lambda s: s.tui.buffer.text == "/tools remove bash"),
            ENTER,
            ENTER,
            See("Tools removed: bash"),
        ],
    ),
    Scenario(
        "/new removes the tools a skill added",
        (),
        [
            "/demo" + ENTER,
            "y",
            Sent('<skill name="demo"'),
            "/new" + ENTER,
            See("Removed the tools skills added: read"),
            Check("tool removed", lambda s: "read" not in s.agent.tools),
        ],
        setup=project_skill,
    ),
    Scenario(
        "the model asks in a card: a number picks an option",
        (),
        [
            "hi" + ENTER,
            See("ready"),
            "go" + ENTER,
            Check("asking", lambda s: "b.py" in str(s.tui._question)),
            "2",
            See("Which file should I change?"),
            See("You chose b.py"),
        ],
        script=asks_user("Which file should I change?", ["a.py", "b.py"]),
    ),
    Scenario(
        "piped stdin: the model's question lists its options; a number picks one",
        (),
        [
            "hi" + ENTER,
            See("ready"),
            "go" + ENTER,
            See("2 b.py"),
            "2" + ENTER,
            See("You chose b.py"),
        ],
        script=asks_user("Which file should I change?", ["a.py", "b.py"]),
        modes=("plain",),
    ),
    Scenario(
        "the model asks in a card: Tab types a reply; without options the reply is open",
        (),
        [
            "hi" + ENTER,
            See("ready"),
            "go" + ENTER,
            Check("asking", lambda s: s.tui._question is not None),
            TAB,
            "neither" + ENTER,
            See("You chose neither"),
            "go" + ENTER,
            Check("asking", lambda s: s.tui._question is not None),
            ESC,
            0.6,
            See("You chose The user dismissed the question"),
        ],
        script=asks_user("Which file should I change?", ["a.py", "b.py"]),
    ),
    Scenario(
        "a question without options takes a typed answer at once",
        (),
        [
            "hi" + ENTER,
            See("ready"),
            "go" + ENTER,
            Check("replying", lambda s: s.tui._question is not None and s.tui._question.replying),
            "Rome" + ENTER,
            See("You chose Rome"),
            "go" + ENTER,
            Check("replying", lambda s: s.tui._question is not None and s.tui._question.replying),
            ESC,
            0.6,
            See("You chose The user dismissed the question"),
        ],
        script=asks_user("Which city?", []),
    ),
    # sessions
    Scenario(
        "quitting saves the conversation and says how to resume it",
        (),
        [
            "hi" + ENTER,
            See("Hello"),
            CTRL_D,
            See("Session saved to"),
            See("Resume with: core --profile p --resume "),
            Check("one session file", lambda s: len(sessions(s)) == 1),
        ],
        modes=ALL,
    ),
    Scenario(
        "the conversation is saved after each run, not only on exit",
        (),
        [
            "hi" + ENTER,
            See("Hello"),
            Check("saved while running", lambda s: not s.quit and len(sessions(s)) == 1),
        ],
        modes=ALL,
    ),
    Scenario(
        "/rename names the session file",
        ("/rename",),
        [
            "hi" + ENTER,
            See("Hello"),
            "/rename bug1" + ENTER,
            See("Session renamed to bug1"),
            Check("renamed", lambda s: [p.stem for p in sessions(s)] == ["bug1"]),
            CTRL_D,
            See("--resume bug1"),
        ],
        modes=ALL,
    ),
    Scenario(
        "quitting before saying anything saves nothing",
        (),
        ["/model" + ENTER, CTRL_D, Check("quit", lambda s: s.quit), Hidden("Session saved")],
        modes=ALL,
    ),
    Scenario(
        "a resumed session is saved back to its own file",
        (),
        [
            "hi" + ENTER,
            See("Hello"),
            "/new" + ENTER,
            "/resume 1" + ENTER,
            See("Resumed 2 messages"),
            "more" + ENTER,
            0.2,
            CTRL_D,
            See("Session saved to"),
            Check("still one file", lambda s: len(sessions(s)) == 1),
        ],
        modes=ALL,
    ),
    Scenario(
        "a subagent's task and tool calls show under the call that started it",
        (),
        [
            "go" + ENTER,
            See("explore find the notes"),
            Hidden("TAIL"),  # one line, cut to the width
            See("  \u25cf read(path=f7)"),
            See("the notes body"),
            See("all done"),
        ],
        script=delegates,
        setup=calls_view,
    ),
    Scenario(
        "piped: a subagent's tool calls are printed indented",
        (),
        ["go" + ENTER, See("explore: find the notes"), See("  tool: read("), See("all done")],
        script=delegates,
        modes=("plain",),
    ),
    Scenario(
        "a subagent's permission card names the subagent",
        (),
        [
            "go" + ENTER,
            Check("the card names the subagent", lambda s: "(for explore)" in card(s)),
            "y",
            See("notes are in f7"),
            See("Allow read (for explore)? yes"),
            See("all done"),
        ],
        script=delegates,
        setup=asks_permission,
    ),
    Scenario(
        "parallel subagents: each tool call shows under its own subagent's name",
        (),
        [
            "go" + ENTER,
            See("body 3"),
            Check("a running call fits the width", live_fits),
            Check("release", release),
            Check("collect", collect),
            See("all done"),
            Check("f1 under alpha", lambda s: owner_before(s, "read(path=f1)") == "alpha"),
            Check("f2 under beta", lambda s: owner_before(s, "read(path=f2)") == "beta"),
            Check("f3 under alpha", lambda s: owner_before(s, "read(path=f3)") == "alpha"),
        ],
        script=delegates_in_parallel,
        setup=calls_view,
    ),
    Scenario(
        "by default a running subagent is one live row: its name, calls so far and last call",
        (),
        [
            "go" + ENTER,
            Check(
                "alpha's row",
                lambda s: re.search(r"alpha \u00b7 +3 calls \u00b7 +\d+s \u00b7 bash\(", live(s)),
            ),
            Check(
                "beta's row",
                lambda s: re.search(r"beta \u00b7 +1 call +\u00b7 +\d+s \u00b7 read\(", live(s)),
            ),
            Check("one line per subagent", lambda s: "subagent(" not in live(s)),
            Check("rows fit the width", live_fits),
            Hidden("body 1"),
            Check("release", release),
            Check(
                "a finished row stays",
                lambda s: re.search(r"alpha \u00b7 done \u00b7 +3 calls", live(s)),
            ),
            Check(
                "so does beta's", lambda s: re.search(r"beta \u00b7 done \u00b7 +1 call", live(s))
            ),
            Check("collect", collect),
            See("all done"),
            Hidden("read(path=f1)"),
            See("3 calls"),
            See("1 call"),
        ],
        script=delegates_in_parallel,
    ),
    Scenario(
        "a run of read, grep and ls calls shows as one line",
        (),
        [
            "go" + ENTER,
            See("all done"),
            See("explored  read \u00d72 \u00b7 grep \u00d71 \u00b7 ls \u00d71"),
            See('f1, f2, "def x", sub'),
            Hidden("read(path=f1)"),
            Hidden("out c1"),
            See("bash(command=make)"),
            Check(
                "folded before bash",
                lambda s: s.screen().index("explored") < s.screen().index("bash("),
            ),
        ],
        script=explores,
    ),
    Scenario(
        "ctrl+o shows the calls a folded line stands for",
        ("Ctrl+O / Ctrl+T",),
        [
            "go" + ENTER,
            See("all done"),
            CTRL_O,
            See("read(path=f1)"),
            See("out c1"),
            See("ls(path=sub)"),
        ],
        script=explores,
        modes=("fullscreen",),
    ),
    Scenario(
        "ctrl+o shows the calls of a finished subagent under its result",
        ("Ctrl+O / Ctrl+T",),
        [
            "go" + ENTER,
            Check("release", release),
            Check("collect", collect),
            See("all done"),
            Hidden("read(path=f1)"),
            CTRL_O,
            See("read(path=f1)"),
            See("body 3"),
        ],
        script=delegates_in_parallel,
        modes=("fullscreen",),
    ),
]


def _cases() -> list[Any]:
    return [
        pytest.param(sc, mode, id=f"{sc.name} [{mode}]") for sc in SCENARIOS for mode in sc.modes
    ]


@pytest.mark.scenario
@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "mode"), _cases())
async def test_scenario(
    scenario: Scenario,
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    data = scenario.setup(monkeypatch, tmp_path) if scenario.setup else None
    agent = FakeAgent(tmp_path, scenario.script)
    if isinstance(data, dict) and "tools" in data:
        agent.tools.update({t.name: t for t in data["tools"]})
    await play(agent, scenario.steps, mode=mode, capsys=capsys, monkeypatch=monkeypatch, data=data)


# -- docs coverage ---------------------------------------------------------------------


def documented() -> set[str]:
    """The rows of the key and command tables and the ``!cmd``/``@path`` bullets of the
    REPL section in docs/cli.md: a key row by its first cell, a command by its name."""
    text = DOCS.read_text(encoding="utf-8")
    repl = text[text.index("## The REPL") :]
    repl = repl[: repl.index("\n## ", 1)]
    ids: set[str] = set()
    table = None
    for line in repl.splitlines():
        if line.startswith("| Key |"):
            table = "key"
        elif line.startswith("| Command |"):
            table = "command"
        elif not line.startswith("|"):
            table = None
            if m := re.match(r"- `([!@]\S+)`", line):
                ids.add(m.group(1))
        elif table and not line.startswith("|--"):
            cell = line.split("|")[1].strip()
            if table == "key":
                ids.add(cell)
            elif m := re.match(r"`(/\w+)", cell):
                ids.add(m.group(1))
    return ids


def test_every_documented_key_and_command_has_a_scenario():
    docs = documented()
    covered = {c for sc in SCENARIOS for c in sc.covers}
    assert {"Enter", "Ctrl+O / Ctrl+T", "/model", "!cmd"} <= docs  # the parser still works
    assert not docs - covered, f"documented but no scenario: {sorted(docs - covered)}"
    assert not covered - docs, (
        f"scenario covers what docs/cli.md does not list: {sorted(covered - docs)}"
    )
