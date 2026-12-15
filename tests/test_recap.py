"""/recap: what is kept of the model's reply, and the requests side calls send."""

import importlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
from _tui_harness import FakeAgent, make_ui, reply
from prompt_toolkit.application import create_app_session
from prompt_toolkit.output import DummyOutput

from coreloop.cli._recap import edited_files, is_local, recap_rows
from coreloop.types import FunctionCall, Message, ToolCall

RECAP = """Goal: fix the parser
Done: read a.py and
found the bug
Decided: none
Question: Keep the old format?
Next: yes, keep it"""


def _assistant(text: str | None, *calls: ToolCall) -> Message:
    return Message(role="assistant", content=text, tool_calls=list(calls) or None)


def _call(i: int, name: str, path: str) -> ToolCall:
    return ToolCall(
        id=f"c{i}", function=FunctionCall(name=name, arguments=json.dumps({"path": path}))
    )


def test_rows_join_wrapped_lines_and_leave_out_none():
    rows = recap_rows(RECAP, [_assistant("Found it. Keep the *old* format?")])
    assert rows == [
        ("Goal", "fix the parser"),
        ("Done", "read a.py and found the bug"),
        ("Question", "Keep the old format?"),
        ("Next", "yes, keep it"),
    ]


@pytest.mark.parametrize(
    "last",
    [
        _assistant("All done."),  # asked in an earlier reply, or invented
        _assistant(None, _call(1, "read", "a")),  # interrupted while working
        Message(role="user", content="Keep the old format?"),
    ],
)
def test_a_question_not_in_the_last_reply_is_dropped_with_its_answer(last: Message):
    history = [_assistant("Keep the old format?"), Message(role="user", content="later"), last]
    assert [label for label, _ in recap_rows(RECAP, history)] == ["Goal", "Done"]


def test_a_reworded_question_from_the_last_reply_is_kept_with_its_answer():
    reply = "subagents.py also has uncommitted changes. Let me know if you want it committed."
    text = (
        "Goal: x\nQuestion: subagents.py has uncommitted changes; let me know if you want "
        "it committed\nNext: commit it"
    )
    rows = dict(recap_rows(text, [_assistant(reply)]))
    assert rows["Next"] == "commit it"


def test_a_suggestion_without_a_question_is_kept():
    text = "**Goal:** x\nDecided: None, still exploring.\nQuestion: none\nNext: run the tests"
    assert recap_rows(text, [_assistant("ok")]) == [("Goal", "x"), ("Next", "run the tests")]


@pytest.mark.parametrize(
    "value", ["none", "None.", "None yet - only a plan", "None explicitly: x", "unclear", "not yet"]
)
def test_none_in_its_many_forms_is_left_out(value: str):
    assert recap_rows(f"Goal: x\nDecided: {value}", [_assistant("ok")]) == [("Goal", "x")]


def test_a_value_that_starts_with_none_of_is_kept():
    rows = recap_rows("Goal: x\nDone: none of the tests pass", [_assistant("ok")])
    assert rows == [("Goal", "x"), ("Done", "none of the tests pass")]


def test_a_question_in_quote_marks_is_still_a_quote():
    rows = recap_rows('Question: "Keep it?"', [_assistant("Done. Keep it?")])
    assert rows == [("Question", '"Keep it?"')]


@pytest.mark.parametrize(
    "value",
    [
        "I want to work on [describe the task]",
        "Fix <your task>",
        "(the user decides)",
        "Describe the task you want done",
    ],
)
def test_a_placeholder_is_not_a_suggestion(value: str):
    assert recap_rows(f"Goal: x\nNext: {value}", [_assistant("ok")]) == [("Goal", "x")]


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://localhost:8080/v1", True),
        ("http://192.168.0.101:8080", True),
        ("http://[::1]:8080/v1", True),
        ("http://ai.lan:11434/v1", True),
        ("http://chris-desktop:8080/v1", True),
        ("https://api.openai.com/v1", False),
        ("http://8.8.8.8/v1", False),
        ("", False),
    ],
)
def test_is_local(url: str, local: bool):
    assert is_local(url) is local


def test_a_reply_in_another_format_gives_no_rows():
    assert recap_rows("I would rather chat.", [_assistant("ok")]) == []


def test_next_comes_after_edited():
    history = [
        _assistant(None, _call(1, "edit", "a.py")),
        Message(role="tool", content="", tool_call_id="c1"),
        _assistant("Done."),
    ]
    rows = recap_rows("Goal: x\nNext: run the tests", history)
    assert [label for label, _ in rows] == ["Goal", "Edited", "Next"]


def test_edited_files_come_from_successful_edit_and_write_calls():
    calls = [
        _call(1, "edit", "a.py"),
        _call(2, "write", "b.py"),
        _call(3, "edit", "a.py"),
        _call(4, "edit", "failed.py"),
        _call(5, "read", "c.py"),
        _call(6, "write", "never_ran.py"),
    ]
    results = [
        Message(role="tool", content="", tool_call_id=f"c{i}", is_error=i == 4) for i in range(1, 6)
    ]
    assert edited_files([_assistant(None, *calls), *results]) == ["a.py", "b.py"]


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/recap", "/compact"])
async def test_side_calls_repeat_the_agents_request(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Same messages, tools and extra body as the agent sends, plus one message: the
    server can then reuse its prompt cache."""
    seen: dict[str, Any] = {}

    async def complete(messages: list[Message], **kwargs: Any) -> Message:
        seen.update(kwargs, messages=messages)
        return _assistant(RECAP)

    monkeypatch.setattr(importlib.import_module("coreloop.complete"), "complete", complete)
    agent = FakeAgent(tmp_path, reply)
    history = [Message(role="user", content="q"), _assistant("a")]
    agent.start(history)
    agent.tools = {"read": cast("Any", "the read tool")}
    agent.llm_extra_body = {"reasoning_effort": "low"}
    with create_app_session(output=DummyOutput()):
        ui = make_ui(agent)
        await cast("Any", ui.repl.ui_commands[command](cast("Any", agent), ""))
    assert seen["messages"][:-1] == history
    assert seen["messages"][-1].role == "user"
    assert seen["tools"] == ["the read tool"]
    assert seen["llm_extra_body"] == {"reasoning_effort": "low"}
    if command == "/recap":
        assert agent.messages == history
