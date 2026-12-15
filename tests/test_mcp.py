"""MCP servers as tools, against a real server (tests/mcp_test_server.py)."""

import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")
pytestmark = pytest.mark.mcp

from mcp import MCPError
from typer.testing import CliRunner

from coreloop import Agent, profiles
from coreloop.cli import app
from coreloop.mcp import connect
from coreloop.types import Message

SCRIPT = str(Path(__file__).with_name("mcp_test_server.py"))
SERVER = {"command": sys.executable, "args": [SCRIPT]}


@pytest.fixture
def http_url() -> Iterator[str]:
    """The test server over Streamable HTTP on a free local port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, SCRIPT, "http", str(port)], stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                if time.monotonic() > deadline or proc.poll() is not None:
                    pytest.fail("the HTTP test server did not start")
                time.sleep(0.1)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.mark.asyncio
async def test_tools_are_listed_and_called(tmp_path: Path):
    async with connect({"t": SERVER}, log_dir=tmp_path) as tools:
        by_name = {t.name: t for t in tools}
        assert set(by_name) == {"t__echo", "t__add", "t__fail", "t__crash"}
        assert by_name["t__echo"].description == "Return the text unchanged."
        assert by_name["t__add"].parameters["required"] == ["a", "b"]

        echoed = await by_name["t__echo"].fn(text="hi")
        assert echoed.content == "hi" and not echoed.is_error
        added = await by_name["t__add"].fn(a=2, b=3)
        assert added.data == {"sum": 5} and not added.is_error
        failed = await by_name["t__fail"].fn()
        assert failed.is_error and "fail" in failed.content


@pytest.mark.asyncio
async def test_streamable_http(http_url: str, tmp_path: Path):
    server = {"url": http_url, "headers": {"Authorization": "Bearer test"}}
    async with connect({"h": server}, log_dir=tmp_path) as tools:
        echo = next(t for t in tools if t.name == "h__echo")
        assert (await echo.fn(text="over http")).content == "over http"


@pytest.mark.asyncio
async def test_allow_list(tmp_path: Path):
    async with connect({"t": {**SERVER, "tools": ["echo"]}}, log_dir=tmp_path) as tools:
        assert [t.name for t in tools] == ["t__echo"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"command": sys.executable, "args": ["-c", "import sys; sys.exit(3)"]}, r"bad\.log"),
        ({**SERVER, "tools": ["echo", "nope"]}, "no tool named nope"),
        ({**SERVER, "header": {}}, "unknown setting header"),
        ({"args": []}, "set 'command'"),
        ("python", "settings must be a table"),
        ({**SERVER, "tools": "echo"}, "'tools' must be a list"),
        ({**SERVER, "url": "http://127.0.0.1:9/mcp"}, "not both"),
    ],
)
async def test_bad_server_raises_connection_error(tmp_path: Path, spec: Any, message: str):
    with pytest.raises(ConnectionError, match=rf"MCP server 'bad' failed: .*{message}"):
        async with connect({"t": SERVER, "bad": spec}, log_dir=tmp_path):
            pass


@pytest.mark.asyncio
async def test_servers_must_be_a_table(tmp_path: Path):
    with pytest.raises(ValueError, match="must be a table"):
        async with connect(["t"], log_dir=tmp_path):  # ty: ignore[invalid-argument-type]
            pass


@pytest.mark.asyncio
async def test_names_are_python_identifiers(tmp_path: Path):
    async with connect({"my-srv": {**SERVER, "tools": ["echo"]}}, log_dir=tmp_path) as tools:
        assert [t.name for t in tools] == ["my_srv__echo"]


@pytest.mark.asyncio
async def test_lifespan_resolves_env_vars_in_nested_settings(monkeypatch: pytest.MonkeyPatch):
    from contextlib import asynccontextmanager

    from coreloop import mcp

    seen: dict = {}

    @asynccontextmanager
    async def fake_connect(servers, **kwargs):
        seen.update(servers)
        yield []

    monkeypatch.setenv("MCP_TEST_TOKEN", "secret")
    monkeypatch.setattr(mcp, "connect", fake_connect)
    spec = {
        "url": "u",
        "headers": {"Authorization": "Bearer {{MCP_TEST_TOKEN}}"},
        "args": ["{{MCP_TEST_TOKEN}}"],
    }
    profile = {"config": {"mcp": {"servers": {"d": spec}}}}
    async with mcp.lifespan(Agent(model="m"), profile):
        pass
    assert seen["d"]["headers"]["Authorization"] == "Bearer secret"
    assert seen["d"]["args"] == ["secret"]


@pytest.mark.asyncio
async def test_a_server_that_never_answers_times_out(tmp_path: Path):
    silent = {"command": sys.executable, "args": ["-c", "import time; time.sleep(30)"]}
    with pytest.raises(ConnectionError, match="no answer within 0.5 s"):
        async with connect({"silent": silent}, log_dir=tmp_path, timeout=0.5):
            pass


@pytest.mark.asyncio
async def test_a_server_that_dies_fails_its_calls_not_the_session(tmp_path: Path):
    async with connect({"t": SERVER}, log_dir=tmp_path) as tools:
        by_name = {t.name: t for t in tools}
        with pytest.raises(MCPError):  # exec_tool turns it into an error result
            await by_name["t__crash"].fn()
        with pytest.raises(MCPError):
            await by_name["t__echo"].fn(text="hi")
    # Leaving the block after the crash does not raise.


@pytest.mark.asyncio
async def test_an_error_in_the_block_is_raised_as_is(tmp_path: Path):
    with pytest.raises(KeyError, match="mine"):
        async with connect({"t": SERVER}, log_dir=tmp_path):
            raise KeyError("mine")


@pytest.mark.asyncio
async def test_forks_share_the_session(tmp_path: Path):
    async with connect({"t": SERVER}, log_dir=tmp_path) as tools:
        child = Agent(model="m", tools=tools).fork()
        result = await child.tools["t__echo"].fn(text="from child")
        assert result.content == "from child"


def test_core_connects_configured_servers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    config = tmp_path / "coreloop.toml"
    config.write_text(
        "[profiles.default]\nmodel = 'm'\n"
        f"[config.mcp]\nlog_dir = '{tmp_path.as_posix()}'\n"
        f"[config.mcp.servers.t]\ncommand = '{Path(sys.executable).as_posix()}'\n"
        f"args = ['{Path(SCRIPT).as_posix()}']\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(profiles, "_CONFIG_PATH", config)
    calls: list[str] = []

    async def run(self: Agent, messages: list[Message]) -> AsyncIterator[Message]:
        result = await self.tools["t__echo"].fn(text="through core")
        calls.append(result.content)
        yield Message(role="assistant", content="done")

    monkeypatch.setattr(Agent, "run", run)
    profiles._load_config.cache_clear()  # cached by path, and None means _CONFIG_PATH
    try:
        result = CliRunner().invoke(app, ["--no-cache", "-p", "hi"])
    finally:
        profiles._load_config.cache_clear()
    assert result.exit_code == 0, result.output
    assert calls == ["through core"]


def test_core_reports_a_server_that_fails_to_start(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    config = tmp_path / "coreloop.toml"
    config.write_text(
        "[profiles.default]\nmodel = 'm'\n"
        f"[config.mcp]\nlog_dir = '{tmp_path.as_posix()}'\n"
        "[config.mcp.servers.t]\nurl = 'http://127.0.0.1:9/mcp'\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(profiles, "_CONFIG_PATH", config)
    profiles._load_config.cache_clear()
    try:
        result = CliRunner().invoke(app, ["--no-cache", "-p", "hi"])
    finally:
        profiles._load_config.cache_clear()
    assert result.exit_code == 1
    assert "Error: MCP server 't' failed" in result.output
    assert "Traceback" not in result.output
