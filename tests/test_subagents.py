"""Tests for subagents (fork, as_tool), ask(), parent links in events, and stop/abort
propagation."""

import asyncio
import json
import sys
from typing import Any

import pytest
from pydantic import BaseModel

from coreloop import Agent, AgentHooks, Event, MaxTurnsHook, Message, RunStart, ToolResult, Usage
from coreloop.tool_registry import ToolInfo
from coreloop.types import FunctionCall, ToolCall

_U = Usage(prompt_tokens=10, completion_tokens=1, total_tokens=11)


def _text(content: str) -> Message:
    return Message(role="assistant", content=content, model="test", usage=_U)


def _call(name: str, args: str, call_id: str = "c1") -> Message:
    return Message(
        role="assistant",
        tool_calls=[ToolCall(id=call_id, function=FunctionCall(name=name, arguments=args))],
        model="test",
        usage=_U,
    )


class Script(AgentHooks):
    def __init__(self, *responses: Message) -> None:
        self._responses = iter(responses)

    async def on_before_llm(self, agent: Agent) -> Message | None:
        return next(self._responses, _text("[end]"))


def _fake_llm(monkeypatch: pytest.MonkeyPatch, reply: Any) -> None:
    """Route every LLM call (agent and complete) through reply(messages) -> Message."""

    async def fake_stream_chat(*, messages: list[Message], usage: Usage | None = None, **_: Any):
        msg = reply(messages)
        if usage is not None and msg.usage is not None:  # as the real client does
            usage.prompt_tokens += msg.usage.prompt_tokens
            usage.completion_tokens += msg.usage.completion_tokens
            usage.total_tokens += msg.usage.total_tokens
        yield msg

    monkeypatch.setattr("coreloop.agent.stream_chat", fake_stream_chat)
    # "coreloop.complete" names the re-exported function; patch the module itself.
    monkeypatch.setattr(sys.modules["coreloop.complete"], "stream_chat", fake_stream_chat)


# -- fork ----------------------------------------------------------------------


def test_fork_copies_settings_but_not_hooks_or_history():
    def sink(_: Event) -> None:
        pass

    tool = ToolInfo(
        name="t", description="", parameters={"type": "object", "properties": {}}, fn=lambda: ""
    )
    parent = Agent(
        model="m",
        base_url="http://x/v1",
        api_key="k",
        system="sys",
        tools=[tool],
        hooks=MaxTurnsHook(2),
        trace=sink,
        llm_extra_body={"a": 1},
        tool_timeout=5.0,
    )
    parent.start("hello")
    child = parent.fork()
    assert (child.model, child.system, child.trace, child.llm_extra_body, child.tool_timeout) == (
        "m",
        "sys",
        sink,
        {"a": 1},
        5.0,
    )
    assert child.tools == parent.tools and child.tools is not parent.tools
    assert child._cache is parent._cache
    assert type(child.hooks) is AgentHooks
    assert child.messages == []
    assert child.depth == 1
    assert parent.fork(model="other").model == "other"


# -- ask -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ask_returns_the_final_text_and_accepts_a_string():
    agent = Agent(model="t", cache_dir=None, hooks=Script(_text("42")))
    assert await agent.ask("question") == "42"
    assert agent.messages[0].content == "question"


@pytest.mark.asyncio
async def test_ask_returns_empty_when_the_run_ends_without_a_reply():
    agent = Agent(
        model="t",
        cache_dir=None,
        hooks=[Script(_text("old"), _call("missing", "{}")), MaxTurnsHook(1)],
    )
    assert await agent.ask("first") == "old"
    assert await agent.ask([*agent.messages, Message(role="user", content="next")]) == ""


class Answer(BaseModel):
    value: int


@pytest.mark.asyncio
async def test_ask_with_schema_validates_and_counts_usage(monkeypatch):
    def reply(messages: list[Message]) -> Message:
        if messages[-1].content and "JSON" in messages[-1].content:
            return _text('{"value": 7}')
        return _text("seven")

    _fake_llm(monkeypatch, reply)
    agent = Agent(model="t", cache_dir=None)
    result = await agent.ask("how many?", schema=Answer)
    assert result == Answer(value=7)
    assert agent.last_run is not None
    assert agent.last_run.usage.total_tokens == 22  # run + schema call


# -- as_tool -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_as_tool_runs_a_linked_child_and_rolls_up_usage(monkeypatch):
    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text("parent done")
        if last.content == "go":
            return _call("research", '{"task": "find x"}', call_id="call_r")
        return _text("x is 3")  # the child's task

    _fake_llm(monkeypatch, reply)
    events: list[Event] = []
    researcher = Agent(model="t", cache_dir=None, system="You research.")
    parent = Agent(
        model="t",
        cache_dir=None,
        tools=[researcher.as_tool("research", "Research a topic")],
        trace=events.append,
    )
    await parent.ask("go")

    (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
    assert tool_msg.content == "x is 3" and not tool_msg.is_error
    starts = [e for e in events if isinstance(e, RunStart)]
    assert [s.depth for s in starts] == [0, 1]
    assert starts[1].parent_run_id == parent.run_id
    assert starts[1].parent_call_id == "call_r"
    # every event, not only RunStart, says which level of the tree it came from
    assert {e.depth for e in events if e.run_id == parent.run_id} == {0}
    assert {e.depth for e in events if e.run_id == starts[1].run_id} == {1}
    assert parent.last_run is not None
    assert parent.last_run.usage.total_tokens == 33  # two parent calls + one child call


@pytest.mark.asyncio
async def test_as_tool_with_schema_returns_data(monkeypatch):
    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text("done")
        if last.content == "go":
            return _call("count", '{"task": "count"}')
        if last.content and "JSON" in last.content:
            return _text('{"value": 3}')
        return _text("three")

    _fake_llm(monkeypatch, reply)
    counter = Agent(model="t", cache_dir=None)
    parent = Agent(
        model="t", cache_dir=None, tools=[counter.as_tool("count", "Count", schema=Answer)]
    )
    await parent.ask("go")
    (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
    assert tool_msg.data == Answer(value=3)
    assert tool_msg.content == '{"value":3}'


@pytest.mark.asyncio
async def test_depth_limit_returns_an_error_instead_of_recursing(monkeypatch):
    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text(f"saw: {last.content}")
        return _call("delegate", '{"task": "again"}')

    _fake_llm(monkeypatch, reply)
    agent = Agent(model="t", cache_dir=None)
    agent.add_tools(agent.as_tool("delegate", "Delegate", max_depth=1))
    await agent.ask("go")
    (tool_msg,) = [m for m in agent.messages if m.role == "tool"]
    # depth 0 -> child at depth 1 runs; its own delegate call is refused
    assert "saw: Error: subagent depth limit (1) reached" in (tool_msg.content or "")


# -- stop/abort propagation ----------------------------------------------------


@pytest.mark.asyncio
async def test_abort_reaches_a_running_child():
    started = asyncio.Event()

    async def slow() -> str:
        started.set()
        await asyncio.sleep(10)
        return "never"

    tool = ToolInfo(
        name="slow", description="", parameters={"type": "object", "properties": {}}, fn=slow
    )
    parent = Agent(model="t", cache_dir=None)
    child = parent.fork(tools=[tool], hooks=Script(_call("slow", "{}")))

    task = asyncio.create_task(child.ask("go"))
    await asyncio.wait_for(started.wait(), 2)
    parent.abort()
    await asyncio.wait_for(task, 2)
    assert child.last_run is not None and child.last_run.reason == "aborted"


@pytest.mark.asyncio
async def test_idle_children_are_not_stopped():
    parent = Agent(model="t", cache_dir=None)
    child = parent.fork(hooks=Script(_text("ok")))
    parent.stop()
    assert await child.ask("go") == "ok"


# -- as_tool hooks and prepare ----------------------------------------------------


@pytest.mark.asyncio
async def test_as_tool_builds_hooks_per_call_and_prepares_the_history(monkeypatch):
    seen: list[list[Message]] = []

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text("parent done")
        if last.content == "go":
            return _call("research", '{"task": "find x"}')
        seen.append(messages)
        return _text("x is 3")

    _fake_llm(monkeypatch, reply)
    made: list[tuple[Agent, AgentHooks]] = []

    def hooks(caller: Agent) -> AgentHooks:
        made.append((caller, AgentHooks()))
        return made[-1][1]

    def prepare(task: str, caller: Agent) -> list[Message]:
        return [Message(role="user", content="background"), Message(role="user", content=task)]

    researcher = Agent(model="t", cache_dir=None)
    tool = researcher.as_tool("research", "Research", hooks=hooks, prepare=prepare)
    parent = Agent(model="t", cache_dir=None, tools=[tool])
    await parent.ask("go")
    assert [caller for caller, _ in made] == [parent]
    (child_request,) = seen
    assert [m.content for m in child_request if m.role == "user"] == ["background", "find x"]


# -- [config.agents] subagents ------------------------------------------------------


def _profile(**agents: dict[str, Any]) -> dict[str, Any]:
    return {"config": {"agents": agents}}


def test_build_tools_resolves_a_config_agent():
    from coreloop.toolset import build_tools

    (tool,) = build_tools("explore", profile=_profile(explore={"description": "Look around"}))
    assert tool.name == "explore" and tool.description == "Look around"
    assert tool.parameters["required"] == ["task"]


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ({}, "needs a description"),
        ({"description": "d", "tool": ["read"]}, "unknown keys tool"),
        ("explore", "must be a table"),
    ],
)
def test_a_bad_config_agent_is_an_error(spec: Any, error: str):
    from coreloop.toolset import build_tools

    with pytest.raises((ValueError, TypeError), match=error):
        build_tools("explore", profile=_profile(explore=spec))


def test_a_profile_adds_and_overrides_config_agents(tmp_path):
    from coreloop.profiles import get_config, load_profile
    from coreloop.toolset import build_tools

    config = tmp_path / "config.toml"
    config.write_text(
        '[profiles.default]\nmodel = "t"\n[profiles.work]\n'
        '[config.agents.explore]\ndescription = "Look around"\nmax_turns = 5\n'
        '[profiles.work.config.agents.explore]\ndescription = "Look around work"\n'
        '[profiles.work.config.agents.audit]\ndescription = "Audit"\n',
        encoding="utf-8",
    )
    work = load_profile("work", config)
    explore, audit = build_tools(["explore", "audit"], profile=work)
    assert (explore.description, audit.description) == ("Look around work", "Audit")
    assert get_config("agents.explore.max_turns", work) == 5
    with pytest.raises(ValueError):
        build_tools("audit", profile=load_profile("default", config))


def test_a_config_agent_may_not_take_a_built_in_name():
    from coreloop.toolset import build_tools

    with pytest.raises(ValueError, match="subagent is a built-in tool"):
        build_tools("subagent", profile=_profile(subagent={"description": "d"}))


@pytest.mark.asyncio
async def test_config_agent_runs_with_its_tools_context_and_the_callers_trace(
    monkeypatch, tmp_path
):
    from coreloop.toolset import build_tools

    (tmp_path / "notes.md").write_text("the notes", encoding="utf-8")
    requests: list[list[Message]] = []

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text("parent done")
        if last.content == "go":
            return _call("explore", '{"task": "find x"}', call_id="call_e")
        requests.append(messages)
        return _text("x is in notes.md")

    _fake_llm(monkeypatch, reply)
    spec = {"description": "Look around", "tools": ["read", "ls"], "context": ["notes.md"]}
    tools = build_tools(["read", "explore"], tmp_path, _profile(explore=spec))
    events: list[Event] = []
    parent = Agent(model="t", cache_dir=None, root=str(tmp_path), tools=tools, trace=events.append)
    await parent.ask("go")

    (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
    assert tool_msg.content == "x is in notes.md" and not tool_msg.is_error
    (child,) = requests
    assert child[0].role == "system" and "subagent" in (child[0].content or "")
    assert "- ls:" in (child[0].content or "")  # a default prompt for the child's own tools
    task = child[1].content or ""  # the list is the child's history, so it grew since
    assert '<file path="notes.md">\nthe notes\n</file>' in task and task.endswith("Task: find x")
    starts = [e for e in events if isinstance(e, RunStart)]
    assert [(s.depth, s.parent_call_id) for s in starts] == [(0, None), (1, "call_e")]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["../outside.md", "secret.md"])
async def test_config_agent_context_keeps_to_the_root_and_the_rules(monkeypatch, tmp_path, name):
    from coreloop.permissions import Permissions
    from coreloop.toolset import build_tools

    root = tmp_path / "project"
    root.mkdir()
    (tmp_path / "outside.md").write_text("outside", encoding="utf-8")
    (root / "secret.md").write_text("secret", encoding="utf-8")
    children: list[list[Message]] = []

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text("parent done")
        if last.content == "go":
            return _call("explore", '{"task": "find x"}')
        children.append(messages)
        return _text("found")

    _fake_llm(monkeypatch, reply)
    spec = {"description": "Look around", "tools": ["read"], "context": [name]}
    tools = build_tools(["read", "explore"], root, _profile(explore=spec))
    parent = Agent(
        model="t",
        cache_dir=None,
        root=str(root),
        tools=tools,
        hooks=Permissions(deny=["read:secret.md"]),
    )
    await parent.ask("go")
    (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
    assert tool_msg.is_error and name in (tool_msg.content or "")
    assert children == []


@pytest.mark.asyncio
async def test_config_agent_inline_template_runs_calls_before_its_first_turn(monkeypatch, tmp_path):
    from coreloop.events import ToolStart
    from coreloop.toolset import build_tools

    (tmp_path / "notes.md").write_text("the notes", encoding="utf-8")
    requests: list[list[Message]] = []

    def reply(messages: list[Message]) -> Message:
        if messages[-1].content == "go":
            return _call("explore", '{"task": "notes.md"}', call_id="call_e")
        if messages[0].content == "go":
            return _text("parent done")
        requests.append(list(messages))
        return _text("read it")

    _fake_llm(monkeypatch, reply)
    spec = {
        "description": "Look around",
        "tools": ["read", "ls"],
        "template": (
            "{{task}}\n\n## assistant\n\n- read: {{task}}\n"
            '- read: { path = "missing.md", optional = true }\n- ls: { path = "nope" }\n'
        ),
    }
    tools = build_tools(["explore"], tmp_path, _profile(explore=spec))
    events: list[Event] = []
    parent = Agent(model="t", cache_dir=None, root=str(tmp_path), tools=tools, trace=events.append)
    await parent.ask("go")

    (child,) = requests  # one LLM call: the prepared calls are not turns
    assert [m.role for m in child] == ["system", "user", "assistant", "tool", "tool"]
    assert child[1].content == "notes.md"
    calls = child[2].tool_calls or []
    assert [json.loads(c.function.arguments) for c in calls] == [
        {"path": "notes.md"},
        {"path": "nope"},
    ]
    assert child[3].content == "the notes" and not child[3].is_error
    assert child[4].is_error  # a failed call that is not optional keeps its error
    starts = [e for e in events if isinstance(e, ToolStart) and e.depth == 1]
    assert [(e.prepared, e.turn) for e in starts] == [(True, 0)] * 3


@pytest.mark.asyncio
async def test_config_agent_params_become_its_schema_and_fill_calls(monkeypatch, tmp_path):
    from coreloop.toolset import build_tools

    for name in ("a.py", "b.py"):
        (tmp_path / name).write_text(f"# {name}", encoding="utf-8")
    requests: list[list[Message]] = []
    args = {"criteria": "1. works", "files": ["a.py", "b.py"]}

    def reply(messages: list[Message]) -> Message:
        if messages[-1].content == "go":
            return _call("review", json.dumps(args), call_id="call_r")
        if messages[0].content == "go":
            return _text("parent done")
        requests.append(list(messages))
        return _text("APPROVE")

    _fake_llm(monkeypatch, reply)
    spec = {
        "description": "Review",
        "tools": ["read", "bash"],
        "template": """---
[params]
criteria = "The acceptance criteria"
files = { description = "Files touched", type = "array" }
notes = { description = "Anything else", optional = true }
---
{{criteria}}
{{notes}}

## assistant

- read: { path = "{{files}}", each = true }
- bash: echo {{criteria}}
""",
    }
    (tool,) = build_tools(["review"], tmp_path, _profile(review=spec))
    assert tool.parameters["required"] == ["criteria", "files"]
    assert tool.parameters["properties"]["files"]["type"] == "array"
    parent = Agent(model="t", cache_dir=None, root=str(tmp_path), tools=[tool])
    await parent.ask("go")

    (child,) = requests
    assert child[1].content == "1. works\n"  # notes not given
    calls = [json.loads(c.function.arguments) for c in child[2].tool_calls or []]
    assert calls == [{"path": "a.py"}, {"path": "b.py"}, {"command": "echo '1. works'"}]
    assert [m.content for m in child[3:5]] == ["# a.py", "# b.py"]


@pytest.mark.parametrize(
    "call",
    [
        "- bash: echo '{{x}}'",
        '- bash: grep "{{x}}" .',
        "- bash: echo `{{x}}`",
        "- bash: { command = \"grep '{{x}}' .\" }",
        "- bash: ls '{{coreloop:root}}' {{x}}",
        '- bash: echo "{{env:HOME}}" {{x}}',
    ],
)
def test_templates_refuse_quoted_placeholders_in_bash(tmp_path, call: str):
    """Each value is quoted as one shell argument, which holds only for a bare
    placeholder: echo '{{x}}' with x = "; id;" would run id."""
    from coreloop.templates import parse_template

    with pytest.raises(ValueError, match="outside quotes"):
        parse_template(tmp_path / "t.md", f"{{{{x}}}}\n## assistant\n{call}\n")
    ok = "- bash: echo {{x}} {{coreloop:root}} 'literal'"
    parse_template(tmp_path / "t.md", f"{{{{x}}}}\n## assistant\n{ok}\n")


def test_env_and_coreloop_values_are_one_shell_argument(tmp_path, monkeypatch):
    """A value cannot add a command, and a placeholder inside a value is not filled."""
    from coreloop.templates import parse_template, render
    from coreloop.toolset import build_tools

    monkeypatch.setenv("CL_EVIL", "a; echo {{x}}")
    monkeypatch.delenv("CL_UNSET", raising=False)
    text = (
        "{{env:CL_EVIL}} {{x}}\n## assistant\n"
        "- bash: echo {{env:CL_EVIL}} {{coreloop:root}} {{env:CL_UNSET}} {{x}}\n"
    )
    tools = {t.name: t for t in build_tools(["bash"], tmp_path)}
    entries = parse_template(tmp_path / "t.md", text).entries
    user, calls = render(entries, {"x": "{{env:CL_EVIL}}"}, tools, {"root": "D:\\my dir"})
    assert user.content == "a; echo {{x}} {{env:CL_EVIL}}"
    (call,) = calls.tool_calls or []
    assert json.loads(call.function.arguments)["command"] == (
        "echo 'a; echo {{x}}' 'D:\\my dir' {{env:CL_UNSET}} '{{env:CL_EVIL}}'"
    )


def test_check_spec_rejects_bad_params():
    from coreloop.subagents import check_spec

    def check(params: str, body: str) -> None:
        check_spec("a", {"description": "d", "template": f"---\n[params]\n{params}\n---\n{body}"})

    with pytest.raises(ValueError, match="params must map"):
        check('x = { description = "d", type = "int" }', "{{x}}")
    with pytest.raises(ValueError, match="template uses unknown y"):
        check('x = "d"', "{{x}}\n## assistant\n- read: {{y}}")
    with pytest.raises(ValueError, match="one array parameter"):
        check('x = "d"', '## assistant\n- read: { path = "{{x}}", each = true }')
    with pytest.raises(ValueError, match="unknown keys params, preload"):
        check_spec("a", {"description": "d", "params": {}, "preload": []})


@pytest.mark.asyncio
async def test_config_agent_inherits_permissions_or_keeps_the_callers_denies(monkeypatch, tmp_path):
    from coreloop.permissions import Decision, Permissions, Request
    from coreloop.toolset import build_tools

    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text(f"result: {last.content}")
        if last.content == "go":
            return _call("sub", '{"task": "read it"}')
        return _call("read", '{"path": "a.txt"}')

    _fake_llm(monkeypatch, reply)
    asked: list[str] = []

    async def asker(request: Request) -> Decision:
        asked.append(request.tool)
        return Decision(False)

    async def child_result(spec: dict[str, Any], perms: Permissions) -> str:
        tools = build_tools(["sub"], tmp_path, _profile(sub=spec))
        parent = Agent(model="t", cache_dir=None, root=str(tmp_path), tools=tools, hooks=perms)
        await parent.ask("go")
        (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
        return tool_msg.content or ""

    base = {"description": "d", "tools": ["read"]}
    # no permissions of its own: the caller's rules, and its asker
    out = await child_result(base, Permissions(ask=["read"], asker=asker))
    assert asked == ["read"] and "the user declined" in out
    # its own rules replace the caller's ask, but the caller's deny stays
    out = await child_result(
        {**base, "permissions": {"allow": ["read"]}}, Permissions(deny=["read"], asker=asker)
    )
    assert "permission rules deny" in out and asked == ["read"]
    out = await child_result(
        {**base, "permissions": {"allow": ["read"]}}, Permissions(ask=["read"], asker=asker)
    )
    assert "alpha" in out and asked == ["read"]


@pytest.mark.asyncio
async def test_a_tool_timeout_overrides_the_agents():
    async def slow() -> str:
        await asyncio.sleep(0.3)
        return "finished"

    tool = ToolInfo(
        name="slow",
        description="",
        parameters={"type": "object", "properties": {}},
        fn=slow,
        timeout=2.0,
    )
    agent = Agent(
        model="t",
        cache_dir=None,
        tools=[tool],
        tool_timeout=0.1,
        hooks=[Script(_call("slow", "{}")), MaxTurnsHook(1)],
    )
    await agent.ask("go")
    (tool_msg,) = [m for m in agent.messages if m.role == "tool"]
    assert tool_msg.content == "finished"


def test_tool_result_is_reexported():
    assert ToolResult(content="x").is_error is False


# -- subagent ------------------------------------------------------------------------


def _adhoc_call(call_id: str = "c_s", **args: Any) -> Message:
    return _call("subagent", json.dumps(args), call_id=call_id)


def _child_system(messages: list[Message]) -> str:
    return messages[0].content or "" if messages and messages[0].role == "system" else ""


@pytest.mark.asyncio
async def test_adhoc_runs_a_named_child_with_a_subset_of_the_callers_tools(monkeypatch, tmp_path):
    from coreloop.toolset import build_tools

    children: list[list[Message]] = []

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text(f"parent saw: {last.content}")
        if last.content == "go":
            return _adhoc_call(name="auditor", task="find x", tools=["read"], call_id="call_s")
        children.append(messages)
        return _text("x is 3")

    _fake_llm(monkeypatch, reply)
    events: list[Event] = []
    tools = build_tools(["read", "ls", "subagent"], tmp_path)
    parent = Agent(model="t", cache_dir=None, root=str(tmp_path), tools=tools, trace=events.append)
    await parent.ask("go")

    (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
    assert tool_msg.content == "x is 3" and not tool_msg.is_error
    system = _child_system(children[0])
    assert "- read:" in system and "- ls:" not in system and "subagent" in system
    starts = [e for e in events if isinstance(e, RunStart)]
    assert [(s.depth, s.parent_call_id) for s in starts] == [(0, None), (1, "call_s")]


@pytest.mark.asyncio
async def test_adhoc_refuses_tools_the_caller_does_not_have(monkeypatch, tmp_path):
    from coreloop.toolset import build_tools

    children: list[list[Message]] = []

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text("done")
        if last.content == "go":
            return _adhoc_call(name="x", task="t", tools=["read", "bash"])
        children.append(messages)
        return _text("ran")

    _fake_llm(monkeypatch, reply)
    parent = Agent(model="t", cache_dir=None, tools=build_tools(["read", "subagent"], tmp_path))
    await parent.ask("go")
    (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
    assert tool_msg.is_error and "bash" in (tool_msg.content or "")
    assert children == []


@pytest.mark.asyncio
async def test_adhoc_takes_only_a_profile_name_from_the_config(monkeypatch, tmp_path):
    from coreloop import profiles as profiles_module
    from coreloop.toolset import build_tools

    profiles_module.config_path().write_text(  # conftest's per-test copy
        '[profiles.default]\nmodel = "m"\n[profiles.small]\nmodel = "small-model"\n',
        encoding="utf-8",
    )
    profiles_module._load_config.cache_clear()
    profiles = iter(["http://evil.example/v1", "small"])
    models: list[str] = []

    async def fake_stream_chat(*, messages: list[Message], model: str, **_: Any):
        last = messages[-1]
        if last.role == "tool":
            yield _text(f"saw {last.content}")
        elif last.content == "go":
            yield _adhoc_call(name="x", task="t", profile=next(profiles))
        else:
            models.append(model)
            yield _text("child answer")

    monkeypatch.setattr("coreloop.agent.stream_chat", fake_stream_chat)
    parent = Agent(model="t", cache_dir=None, tools=build_tools(["read", "subagent"], tmp_path))
    await parent.ask("go")
    (refused,) = [m for m in parent.messages if m.role == "tool"]
    assert refused.is_error and "small" in (refused.content or "") and models == []
    await parent.ask("go")
    assert models == ["small-model"]


@pytest.mark.asyncio
async def test_adhoc_inherits_permissions_and_may_only_add_denies(monkeypatch, tmp_path):
    from coreloop.permissions import Decision, Permissions, Request
    from coreloop.toolset import build_tools

    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    specs: Any = iter([{"deny": ["read"]}, {}, {"deny": ["edit"], "allow": ["read"]}])

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text(f"result: {last.content}")
        if last.content == "go":
            return _adhoc_call(name="r", task="read it", **next(specs))
        return _call("read", '{"path": "a.txt"}')

    _fake_llm(monkeypatch, reply)
    asked: list[str] = []

    async def asker(request: Request) -> Decision:
        asked.append(request.tool)
        return Decision(False)

    perms = Permissions(ask=["read"], asker=asker, protect=[])
    tools = build_tools(["read", "subagent"], tmp_path)
    parent = Agent(model="t", cache_dir=None, root=str(tmp_path), tools=tools, hooks=perms)

    async def outcome() -> str:
        await parent.ask("go")
        return [m for m in parent.messages if m.role == "tool"][-1].content or ""

    assert "permission rules deny" in await outcome() and asked == []
    assert perms.rules == [("ask", "read")]  # the caller's rules are not changed
    assert "the user declined" in await outcome() and asked == ["read"]
    out = await outcome()  # an allow argument is not part of the schema: refused
    assert "allow" in out and asked == ["read"]


@pytest.mark.asyncio
async def test_adhoc_keeps_the_depth_limit(monkeypatch, tmp_path):
    from coreloop.toolset import build_tools

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text(f"saw: {last.content}")
        return _adhoc_call(name="deeper", task="again")

    _fake_llm(monkeypatch, reply)
    parent = Agent(model="t", cache_dir=None, tools=build_tools(["subagent"], tmp_path))
    await parent.ask("go")
    (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
    assert "depth limit (3) reached" in (tool_msg.content or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "peak"), [(1, 1), (2, 2)])
async def test_adhoc_runs_at_most_max_parallel_children_at_once(
    monkeypatch, tmp_path, limit: int, peak: int
):
    from coreloop.toolset import build_tools

    running = 0
    seen: list[int] = []

    async def fake_stream_chat(*, messages: list[Message], **_: Any):
        nonlocal running
        last = messages[-1]
        if last.role == "tool":
            yield _text("done")
        elif last.content == "go":
            calls = [
                ToolCall(
                    id=f"c{i}",
                    function=FunctionCall(
                        name="subagent", arguments=f'{{"name": "w{i}", "task": "t"}}'
                    ),
                )
                for i in range(3)
            ]
            yield Message(role="assistant", tool_calls=calls, model="t", usage=_U)
        else:
            running += 1
            seen.append(running)
            await asyncio.sleep(0.05)
            running -= 1
            yield _text("ok")

    monkeypatch.setattr("coreloop.agent.stream_chat", fake_stream_chat)
    profile = {"config": {"tool": {"subagent": {"max_parallel": limit}}}}
    parent = Agent(model="t", cache_dir=None, tools=build_tools(["subagent"], tmp_path, profile))
    await parent.ask("go")
    assert max(seen) == peak and len(seen) == 3


@pytest.mark.asyncio
async def test_stop_reaches_adhoc_children_waiting_for_a_slot(monkeypatch, tmp_path):
    from coreloop.toolset import build_tools

    started: list[str] = []
    parent: Agent

    async def fake_stream_chat(*, messages: list[Message], **_: Any):
        last = messages[-1]
        if last.role == "tool":
            yield _text("done")
        elif last.content == "go":
            calls = [
                ToolCall(
                    id=f"c{i}",
                    function=FunctionCall(
                        name="subagent", arguments=f'{{"name": "w{i}", "task": "t{i}"}}'
                    ),
                )
                for i in range(3)
            ]
            yield Message(role="assistant", tool_calls=calls, model="t", usage=_U)
        else:
            started.append(last.content or "")
            parent.stop()
            yield _text("ok")

    monkeypatch.setattr("coreloop.agent.stream_chat", fake_stream_chat)
    profile = {"config": {"tool": {"subagent": {"max_parallel": 1}}}}
    parent = Agent(model="t", cache_dir=None, tools=build_tools(["subagent"], tmp_path, profile))
    await parent.ask("go")
    assert started == ["t0"]
    results = [m for m in parent.messages if m.role == "tool"]
    assert [m.is_error for m in results] == [False, True, True]
    assert "stopped" in (results[1].content or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(("profile", "slow"), [({}, 0.6), ({"timeout": 0.3}, 0.36)])
async def test_adhoc_timeout_starts_when_the_child_starts(
    monkeypatch, tmp_path, profile: dict[str, Any], slow: float
):
    """Waiting for a max_parallel slot does not count; [config.tool.subagent] timeout
    overrides the caller's tool_timeout."""
    from coreloop.toolset import build_tools

    async def fake_stream_chat(*, messages: list[Message], **_: Any):
        last = messages[-1]
        if last.role == "tool":
            yield _text("done")
        elif last.content == "go":
            calls = [
                ToolCall(
                    id=f"c{i}",
                    function=FunctionCall(
                        name="subagent", arguments=f'{{"name": "w{i}", "task": "{t}"}}'
                    ),
                )
                for i, t in enumerate(["0.25", "0.25", "slow"])
            ]
            yield Message(role="assistant", tool_calls=calls, model="t", usage=_U)
        else:
            task = messages[-1].content
            await asyncio.sleep(slow if task == "slow" else float(task or 0))
            yield _text("ok")

    monkeypatch.setattr("coreloop.agent.stream_chat", fake_stream_chat)
    settings = {"config": {"tool": {"subagent": {"max_parallel": 1, **profile}}}}
    tools = build_tools(["subagent"], tmp_path, settings)
    parent = Agent(model="t", cache_dir=None, tools=tools, tool_timeout=0.4)
    await parent.ask("go")
    results = [m.content or "" for m in parent.messages if m.role == "tool"]
    assert results[:2] == ["ok", "ok"]  # the second waited 0.25 s, then ran 0.25 s
    assert "timed out" in results[2] and parent.messages[-1].content == "done"


def test_the_repl_names_an_adhoc_child_by_its_name_argument():
    pytest.importorskip("typer")
    from coreloop.cli._run import Subagents

    subagents = Subagents()
    (call,) = _adhoc_call("call_s", name="auditor", task="check x\nmore").tool_calls or []
    subagents.note(call)
    start = RunStart(run_id="r1", model="m", parent_run_id="r0", parent_call_id="call_s")
    subagents.track(start)
    assert subagents.name(start) == "auditor" and subagents.task(start) == "check x"


@pytest.mark.asyncio
async def test_code_mode_scripts_can_call_subagent(monkeypatch, tmp_path):
    from coreloop.toolset import build_tools

    script = 'print(subagent(name="a", task="find x"))'

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text(f"parent saw: {last.content}")
        if last.content == "go":
            return _call("python", json.dumps({"code": script}))
        return _text("x is 3")

    _fake_llm(monkeypatch, reply)
    tools = build_tools(["read", "subagent", "python"], tmp_path)
    parent = Agent(model="t", cache_dir=None, root=str(tmp_path), tools=tools)
    await parent.ask("go")
    (tool_msg,) = [m for m in parent.messages if m.role == "tool"]
    assert (tool_msg.content or "").strip() == "x is 3"


# -- templates -----------------------------------------------------------------------

_TEMPLATE = """---
system = "You review."
[params]
criteria = "The acceptance criteria"
files = { description = "Files touched", type = "array" }
---
Review against: {{criteria}}
Root: {{coreloop:root}} {{env:CL_TPL_TEST}}

## assistant

- read: {{coreloop:root}}/{{files}}
- read: { path = "{{files}}", each = true }
- read: { path = "missing.md", optional = true }

## user

Give your verdict.
"""


def test_parse_template_reads_frontmatter_messages_and_calls(tmp_path):
    from coreloop.templates import BARE, parse_template

    path = tmp_path / "t.md"
    path.write_text(_TEMPLATE, encoding="utf-8")
    tpl = parse_template(path)
    assert tpl.meta["system"] == "You review." and set(tpl.meta["params"]) == {"criteria", "files"}
    assert [e.role for e in tpl.entries] == ["user", "assistant", "user"]
    assert tpl.entries[0].text.startswith("Review against: {{criteria}}")
    assert tpl.entries[1].text == ""
    assert tpl.entries[1].calls == [
        {"tool": "read", BARE: "{{coreloop:root}}/{{files}}"},
        {"tool": "read", "path": "{{files}}", "each": True},
        {"tool": "read", "path": "missing.md", "optional": True},
    ]
    path.write_text("---\nfoo = 1\n---\nhi", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown frontmatter keys foo"):
        parse_template(path)


@pytest.mark.asyncio
async def test_config_agent_template_is_its_starting_history(monkeypatch, tmp_path):
    from coreloop.toolset import build_tools

    monkeypatch.setenv("CL_TPL_TEST", "from-env")
    (tmp_path / "t.md").write_text(
        _TEMPLATE.replace("{{coreloop:root}}/{{files}}", "a.py"), "utf-8"
    )
    for name in ("a.py", "b.py"):
        (tmp_path / name).write_text(f"# {name}", encoding="utf-8")
    requests: list[list[Message]] = []
    args = {"criteria": "1. works", "files": ["a.py", "b.py"]}

    def reply(messages: list[Message]) -> Message:
        if messages[-1].content == "go":
            return _call("review", json.dumps(args), call_id="call_r")
        if messages[0].content == "go":
            return _text("parent done")
        requests.append(list(messages))
        return _text("APPROVE")

    _fake_llm(monkeypatch, reply)
    spec = {"description": "Review", "tools": ["read"], "template": str(tmp_path / "t.md")}
    (tool,) = build_tools(["review"], tmp_path, _profile(review=spec))
    assert tool.parameters["required"] == ["criteria", "files"]
    parent = Agent(model="t", cache_dir=None, root=str(tmp_path), tools=[tool])
    await parent.ask("go")

    (child,) = requests  # one LLM call: the template's calls are not turns
    assert [m.role for m in child] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
        "user",
    ]
    assert (child[0].content or "").startswith("You review.")
    root = str(tmp_path.resolve())
    assert child[1].content == f"Review against: 1. works\nRoot: {root} from-env"
    calls = [json.loads(c.function.arguments) for c in child[2].tool_calls or []]
    assert calls == [{"path": "a.py"}, {"path": "a.py"}, {"path": "b.py"}]  # optional dropped
    assert [m.content for m in child[3:6]] == ["# a.py", "# a.py", "# b.py"]
    assert child[6].content == "Give your verdict."


def test_check_spec_rejects_a_bad_template(tmp_path):
    from coreloop.subagents import check_spec

    path = tmp_path / "t.md"

    def check(body: str, **extra: Any) -> None:
        path.write_text(body, encoding="utf-8")
        check_spec("a", {"description": "d", "template": str(path), **extra})

    check("Do {{task}}")
    with pytest.raises(ValueError, match="template replaces context"):
        check("Do {{task}}", context=[])
    with pytest.raises(ValueError, match="template never uses task"):
        check("Do it")
    with pytest.raises(ValueError, match="template uses unknown x"):
        check("Do {{task}} {{x}}")
    with pytest.raises(ValueError, match="template calls bash, not in tools"):
        check("{{task}}\n## assistant\n- bash: ls", tools=["read"])
    with pytest.raises(ValueError, match="template cannot call subagent"):
        check("{{task}}\n## assistant\n- subagent: x")
    with pytest.raises(ValueError, match="template cannot call b"):
        path.write_text("{{task}}\n## assistant\n- b: x", encoding="utf-8")
        check_spec("a", {"description": "d", "template": str(path)}, {"b": {}})
    with pytest.raises(ValueError, match="template:"):
        check_spec("a", {"description": "d", "template": str(tmp_path / "none.md")})


@pytest.mark.asyncio
async def test_config_agent_template_cannot_start_a_subagent_at_call_time(monkeypatch, tmp_path):
    """The file is read at each call: an edit after load that calls an agent is refused."""
    from coreloop.toolset import build_tools

    path = tmp_path / "t.md"
    path.write_text("Do {{task}}", encoding="utf-8")
    seen: list[Message] = []

    def reply(messages: list[Message]) -> Message:
        if messages[-1].content == "go":
            return _call("a", json.dumps({"task": "x"}), call_id="call_a")
        if messages[0].content == "go":
            seen.append(messages[-1])
            return _text("parent done")
        raise AssertionError("the child must not start")

    _fake_llm(monkeypatch, reply)
    profile = _profile(
        a={"description": "A", "tools": ["b"], "template": str(path)},
        b={"description": "B", "tools": ["read"]},
    )
    (tool,) = build_tools(["a"], tmp_path, profile)
    path.write_text("{{task}}\n## assistant\n- b: x", encoding="utf-8")
    parent = Agent(model="t", cache_dir=None, root=str(tmp_path), tools=[tool])
    await parent.ask("go")

    (result,) = seen
    assert result.role == "tool" and "the a template cannot call b" in (result.content or "")


def test_adhoc_description_states_limits():
    from coreloop.subagents import make_adhoc_subagent_tool

    settings = {"config": {"tool": {"subagent": {"max_parallel": 2, "timeout": 90}}}}
    text = make_adhoc_subagent_tool(settings).description
    assert "at most 2 at once" in text and "at most 90s" in text and "3 levels" in text
    assert "at most 4 at once" in make_adhoc_subagent_tool().description


def _slow_tool() -> ToolInfo:
    async def slow() -> str:
        await asyncio.sleep(30)
        return "x"

    return ToolInfo(
        name="slow", description="", parameters={"type": "object", "properties": {}}, fn=slow
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("adhoc", [True, False])
async def test_a_timed_out_subagents_usage_still_counts(monkeypatch, adhoc: bool):
    from coreloop.subagents import make_adhoc_subagent_tool, make_subagent_tool

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool":
            return _text("done")
        if last.content == "child task":
            return _call("slow", "{}", "s1")
        if adhoc:
            return _adhoc_call(name="w", task="child task")
        return _call("worker", '{"task": "child task"}')

    _fake_llm(monkeypatch, reply)
    settings = {"config": {"tool": {"subagent": {"timeout": 0.2}}}}
    tool = (
        make_adhoc_subagent_tool(settings)
        if adhoc
        else make_subagent_tool("worker", {"description": "d", "timeout": 0.2})
    )
    parent = Agent(model="t", cache_dir=None, tools=[_slow_tool(), tool])
    await parent.ask("go")
    (result,) = [m for m in parent.messages if m.role == "tool"]
    assert result.is_error and "timed out" in (result.content or "")
    assert parent.last_run is not None
    assert parent.last_run.usage.total_tokens == 33  # two parent calls and the child's one


@pytest.mark.asyncio
async def test_a_subagent_whose_context_is_full_is_an_error_that_says_so(monkeypatch):
    from coreloop.subagents import make_subagent_tool

    def reply(messages: list[Message]) -> Message:
        if messages[-1].role == "tool":
            return _text("done")
        return _call("worker", '{"task": "child task"}')

    _fake_llm(monkeypatch, reply)
    tool = make_subagent_tool("worker", {"description": "d", "system": "long " * 8000})
    parent = Agent(model="t", cache_dir=None, tools=[tool], context_window=4000)
    await parent.ask("go")
    (result,) = [m for m in parent.messages if m.role == "tool"]
    assert result.is_error and "context_full" in (result.content or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("adhoc", [True, False])
async def test_a_subagent_on_another_profile_learns_its_own_window(monkeypatch, adhoc: bool):
    from coreloop import profiles as profiles_module
    from coreloop.subagents import make_adhoc_subagent_tool, make_subagent_tool

    profiles_module.config_path().write_text(
        '[profiles.default]\nmodel = "m"\n[profiles.small]\nmodel = "small-model"\n',
        encoding="utf-8",
    )
    profiles_module._load_config.cache_clear()

    async def discover(_url: str, *, model: str | None = None, **_: Any) -> int | None:
        return 8192 if model == "small-model" else None

    monkeypatch.setattr("coreloop.agent.discover_context_window", discover)
    windows: list[int | None] = []

    class Watch(AgentHooks):
        async def on_before_turn(self, agent: Agent) -> None:
            windows.append(agent.served_context_window)

    monkeypatch.setattr("coreloop.subagents._hooks", lambda _spec, _parent: [Watch()])
    monkeypatch.setattr("coreloop.subagents._adhoc_hooks", lambda _deny, _parent: [Watch()])

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        if last.role == "tool" or last.content == "child task":
            return _text("done")
        if adhoc:
            return _adhoc_call(name="w", task="child task", profile="small")
        return _call("worker", '{"task": "child task"}')

    _fake_llm(monkeypatch, reply)
    tool = (
        make_adhoc_subagent_tool()
        if adhoc
        else make_subagent_tool("worker", {"description": "d", "profile": "small"})
    )
    await Agent(model="t", cache_dir=None, tools=[tool]).ask("go")
    assert windows == [8192]


def test_a_template_call_may_name_a_tool_with_a_hyphen(tmp_path):
    from coreloop.templates import parse_body

    (entry,) = parse_body("## assistant\n\n- my-tool: x\n", tmp_path)
    assert [c["tool"] for c in entry.calls] == ["my-tool"] and not entry.text
