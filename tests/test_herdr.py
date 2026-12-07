"""Tests for herdr agent-state reporting in the CLI."""

import subprocess
from collections.abc import AsyncIterator
from typing import Any, cast

import pytest

from coreloop.cli import _herdr, _run
from coreloop.types import Message

_HERDR_VARS = {
    "HERDR_ENV": "1",
    "HERDR_BIN_PATH": "/opt/herdr/bin/herdr",
    "HERDR_PANE_ID": "pane-7",
    "HERDR_SOCKET_PATH": "/tmp/herdr.sock",
}


class _FakePopen:
    def __init__(self, argv: list[str], **kwargs: object) -> None:
        self.argv = argv
        self.waited = False

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        return 0


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[_FakePopen]:
    procs: list[_FakePopen] = []

    def fake_popen(argv: list[str], **kwargs: object) -> _FakePopen:
        proc = _FakePopen(argv, **kwargs)
        procs.append(proc)
        return proc

    monkeypatch.setattr(_herdr.subprocess, "Popen", fake_popen)
    return procs


@pytest.fixture
def in_herdr(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in _HERDR_VARS.items():
        monkeypatch.setenv(key, value)


def _flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_noop_outside_herdr(monkeypatch: pytest.MonkeyPatch, spawned: list[_FakePopen]):
    for key in _HERDR_VARS:
        monkeypatch.delenv(key, raising=False)
    _herdr.report("working")
    _herdr.release()
    assert spawned == []


@pytest.mark.parametrize("missing", ["HERDR_BIN_PATH", "HERDR_PANE_ID", "HERDR_SOCKET_PATH"])
def test_noop_when_var_missing(
    in_herdr: None,  # noqa: V107
    monkeypatch: pytest.MonkeyPatch,
    spawned: list[_FakePopen],
    missing: str,
):
    monkeypatch.delenv(missing)
    _herdr.report("idle")
    assert spawned == []


def test_report_argv(in_herdr: None, spawned: list[_FakePopen]):  # noqa: V107
    _herdr.report("working")
    (proc,) = spawned
    assert proc.argv[:4] == ["/opt/herdr/bin/herdr", "pane", "report-agent", "pane-7"]
    assert _flag(proc.argv, "--source") == "coreloop"
    assert _flag(proc.argv, "--agent") == "coreloop"
    assert _flag(proc.argv, "--state") == "working"
    assert not proc.waited


def test_release_argv_and_waits(in_herdr: None, spawned: list[_FakePopen]):  # noqa: V107
    _herdr.release()
    (proc,) = spawned
    assert proc.argv[:4] == ["/opt/herdr/bin/herdr", "pane", "release-agent", "pane-7"]
    assert "--state" not in proc.argv
    assert proc.waited


def test_seq_strictly_increases(in_herdr: None, spawned: list[_FakePopen]):  # noqa: V107
    for _ in range(5):
        _herdr.report("idle")
    seqs = [int(_flag(p.argv, "--seq")) for p in spawned]
    assert seqs == sorted(set(seqs))


def test_seq_increases_when_the_clock_does_not(
    in_herdr: None,  # noqa: V107
    spawned: list[_FakePopen],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(_herdr.time, "time_ns", lambda: 1_000)
    monkeypatch.setattr(_herdr, "_last_seq", 0)
    for _ in range(3):
        _herdr.report("idle")
    assert [int(_flag(p.argv, "--seq")) for p in spawned] == [1_000, 1_001, 1_002]


@pytest.mark.parametrize("exc", [OSError("no such file"), subprocess.TimeoutExpired("herdr", 1.0)])
def test_failures_are_swallowed(in_herdr: None, monkeypatch: pytest.MonkeyPatch, exc: Exception):  # noqa: V107
    def boom(argv: list[str], **kwargs: object) -> None:
        raise exc

    monkeypatch.setattr(_herdr.subprocess, "Popen", boom)
    _herdr.report("working")
    _herdr.release()


class _FakeAgent:
    def __init__(self, fail: bool = False) -> None:
        self.messages: list[Message] = []
        self.last_run = None
        self.model = "m"
        self.root = None
        self.tools: dict[str, Any] = {}
        self._fail = fail

    async def run(self, messages: list[Message]) -> AsyncIterator[Message]:
        if self._fail:
            raise KeyboardInterrupt
        yield Message(role="assistant", content="hi")

    def reset(self) -> None:
        self.messages = []


def _states(spawned: list[_FakePopen]) -> list[str]:
    return [_flag(p.argv, "--state") if p.argv[2] == "report-agent" else "release" for p in spawned]


@pytest.mark.asyncio
async def test_repl_report_sequence(
    in_herdr: None,  # noqa: V107
    monkeypatch: pytest.MonkeyPatch,
    spawned: list[_FakePopen],
):
    inputs = iter(["hello", "/quit"])
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: next(inputs))
    await _run.repl(cast("Any", _FakeAgent()))
    assert _states(spawned) == ["idle", "working", "idle", "release"]


@pytest.mark.asyncio
async def test_repl_releases_on_interrupt_mid_turn(
    in_herdr: None,  # noqa: V107
    monkeypatch: pytest.MonkeyPatch,
    spawned: list[_FakePopen],
):
    monkeypatch.setattr(_run.typer, "prompt", lambda _label: "hello")
    with pytest.raises(KeyboardInterrupt):
        await _run.repl(cast("Any", _FakeAgent(fail=True)))
    assert _states(spawned) == ["idle", "working", "release"]


@pytest.mark.asyncio
async def test_repl_ctrl_c_at_prompt_quits(
    in_herdr: None,  # noqa: V107
    monkeypatch: pytest.MonkeyPatch,
    spawned: list[_FakePopen],
):
    def interrupted(_label: str) -> str:
        raise _run.typer.Abort()

    monkeypatch.setattr(_run.typer, "prompt", interrupted)
    await _run.repl(cast("Any", _FakeAgent()))
    assert _states(spawned) == ["idle", "release"]
