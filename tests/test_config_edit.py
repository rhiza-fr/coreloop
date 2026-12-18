"""Editing the config file: _config helpers, `core config` and default_profile."""

import tomllib
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from coreloop import Agent
from coreloop._api_client import list_models
from coreloop.cli import _config, app
from coreloop.types import Message

CONFIG = """\
# my comment
[profiles.default]
model = "m"  # inline comment
base_url = "http://localhost:11434/v1"

[profiles.work]
model = "w"
api_key = "sk-literal"
"""


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "coreloop.toml"
    path.write_text(CONFIG, encoding="utf-8")
    monkeypatch.setenv("CORELOOP_CONFIG", str(path))
    return path


def test_set_keeps_comments_and_nests_dotted_keys(config: Path):
    doc = _config.load()
    _config.set_value(doc, "work", "config.tool.read.max_lines", 50)
    _config.set_value(doc, "default", "tools", ["read", "ls"])
    _config.save(doc)
    text = config.read_text(encoding="utf-8")
    assert "# my comment" in text and "# inline comment" in text
    data = tomllib.loads(text)
    assert data["profiles"]["work"]["config"]["tool"]["read"]["max_lines"] == 50
    assert data["profiles"]["default"]["tools"] == ["read", "ls"]


def test_parse_value():
    assert _config.parse_value("120") == 120
    assert _config.parse_value("true") is True
    assert _config.parse_value('["a", "b"]') == ["a", "b"]
    assert _config.parse_value("qwen3:8b") == "qwen3:8b"


def test_add_use_remove_profile(config: Path):
    doc = _config.load()
    _config.add_profile(doc, "copy", {"model": "c"}, copy_from="work")
    _config.use_profile(doc, "copy")
    _config.save(doc)
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    assert data["default_profile"] == "copy"
    assert data["profiles"]["copy"] == {"model": "c", "api_key": "sk-literal"}
    doc = _config.load()
    _config.remove_profile(doc, "copy")
    _config.save(doc)
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    assert "copy" not in data["profiles"] and "default_profile" not in data
    with pytest.raises(ValueError, match="base of all profiles"):
        _config.remove_profile(_config.load(), "default")
    with pytest.raises(ValueError, match="Invalid profile name"):
        _config.add_profile(_config.load(), "a b", {})


def test_redact_hides_literal_secrets_only():
    data = {"api_key": "sk-1", "token": "{{TOKEN}}", "model": "m", "x": {"secret": "s"}}
    assert _config.redact(data) == {
        "api_key": "***",
        "token": "{{TOKEN}}",
        "model": "m",
        "x": {"secret": "***"},
    }


def test_core_config_commands(config: Path):
    runner = CliRunner()
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0, result.output
    assert "Default profile: default" in result.output
    assert "work" in result.output

    assert runner.invoke(app, ["config", "set", "work", "llm_timeout", "30"]).exit_code == 0
    assert (
        tomllib.loads(config.read_text(encoding="utf-8"))["profiles"]["work"]["llm_timeout"] == 30
    )

    shown = runner.invoke(app, ["config", "show", "work"])
    assert "sk-literal" not in shown.output and "***" in shown.output

    assert runner.invoke(app, ["config", "unset", "work", "llm_timeout"]).exit_code == 0
    assert runner.invoke(app, ["config", "unset", "work", "llm_timeout"]).exit_code == 1

    added = runner.invoke(app, ["config", "add", "new", "--model", "n", "--api-key-env", "NEW_KEY"])
    assert added.exit_code == 0, added.output
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    assert data["profiles"]["new"] == {"model": "n", "api_key": "{{NEW_KEY}}"}

    assert runner.invoke(app, ["config", "use", "new"]).exit_code == 0
    assert runner.invoke(app, ["config", "use", "nope"]).exit_code == 1
    assert runner.invoke(app, ["config", "remove", "new", "--yes"]).exit_code == 0


def test_core_uses_default_profile(config: Path, monkeypatch: pytest.MonkeyPatch):
    doc = _config.load()
    _config.use_profile(doc, "work")
    _config.save(doc)
    seen: list[str] = []

    async def run(self: Agent, messages: list[Message]) -> AsyncIterator[Message]:
        seen.append(self.model)
        yield Message(role="assistant", content="ok")

    monkeypatch.setattr(Agent, "run", run)
    result = CliRunner().invoke(app, ["--no-cache", "-p", "hi"])
    assert result.exit_code == 0, result.output
    assert seen == ["w"]


def test_a_one_shot_run_asks_for_the_context_window(config: Path, monkeypatch: pytest.MonkeyPatch):
    """Without it the result cap and auto-compaction do not know a local server's window."""
    seen: list[int | None] = []

    async def discover(*_: object, **__: object) -> int:
        return 8192

    async def run(self: Agent, messages: list[Message]) -> AsyncIterator[Message]:
        seen.append(self.served_context_window)
        yield Message(role="assistant", content="ok")

    monkeypatch.setattr("coreloop.agent.discover_context_window", discover)
    monkeypatch.setattr(Agent, "run", run)
    result = CliRunner().invoke(app, ["--no-cache", "-p", "hi"])
    assert result.exit_code == 0, result.output
    assert seen == [8192]


@pytest.mark.asyncio
async def test_list_models():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}, {"x": 1}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await list_models("http://srv/v1", client=client) == ["a", "b"]

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    async with httpx.AsyncClient(transport=httpx.MockTransport(down)) as client:
        assert await list_models("http://srv/v1", client=client) == []
    assert await list_models("http://srv:port/v1") == []  # not a valid URL


def test_agent_endpoint_is_settable():
    agent = Agent("m", base_url="http://a/v1/", api_key="k")
    assert agent.base_url == "http://a/v1"
    agent.base_url = "http://b/v1/"
    agent.api_key = None
    assert agent.base_url == "http://b/v1"
    assert agent.api_key is None


def test_first_edit_starts_from_the_bundled_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """With no ~/.coreloop/config.toml yet, `core config set` copies the config core reads
    (the bundled one) and edits that, instead of writing a one-profile stub."""
    from coreloop import profiles

    bundled = tmp_path / "bundled.toml"
    bundled.write_text(CONFIG, encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.delenv("CORELOOP_CONFIG", raising=False)
    monkeypatch.delenv("CORELOOP_HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(profiles, "_CONFIG_PATH", bundled)
    profiles._load_config.cache_clear()

    result = CliRunner().invoke(app, ["config", "set", "qq", "model", "foo"])
    assert result.exit_code == 0, result.output
    created = home / ".coreloop" / "config.toml"
    text = created.read_text(encoding="utf-8")
    data = tomllib.loads(text)
    assert data["profiles"]["default"]["model"] == "m"
    assert data["profiles"]["qq"] == {"model": "foo"}
    assert "# my comment" in text
    # Core now reads the edited file, not the bundled one.
    assert profiles.config_path() == created
    assert not (home / ".coreloop.toml").exists()
    assert profiles.resolve_profile("qq").model == "foo"
    assert tomllib.loads(bundled.read_text(encoding="utf-8")) == tomllib.loads(CONFIG)


def test_config_show_defaults_to_the_default_profile(config: Path):
    doc = _config.load()
    _config.use_profile(doc, "work")
    _config.save(doc)
    shown = CliRunner().invoke(app, ["config", "show"])
    assert "[profiles.work]" in shown.output


def test_an_older_home_config_is_still_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """~/.coreloop.toml (coreloop 0.5) is read and edited while ~/.coreloop/config.toml
    does not exist; once that one exists, it wins."""
    from coreloop import profiles

    monkeypatch.delenv("CORELOOP_CONFIG", raising=False)
    monkeypatch.delenv("CORELOOP_HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    legacy = tmp_path / ".coreloop.toml"
    legacy.write_text(CONFIG, encoding="utf-8")
    assert profiles.user_config_file() == legacy
    assert _config.config_file() == legacy
    new = tmp_path / ".coreloop" / "config.toml"
    new.parent.mkdir()
    new.write_text(CONFIG, encoding="utf-8")
    assert profiles.user_config_file() == new


def test_first_run_says_where_the_config_was_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from coreloop import profiles

    bundled = tmp_path / "bundled.toml"
    bundled.write_text(CONFIG, encoding="utf-8")
    monkeypatch.delenv("CORELOOP_CONFIG", raising=False)
    monkeypatch.delenv("CORELOOP_HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(profiles, "_CONFIG_PATH", bundled)
    profiles._load_config.cache_clear()

    first = CliRunner().invoke(app, ["config"])
    assert first.exit_code == 0, first.output
    created = tmp_path / ".coreloop" / "config.toml"
    assert f"Created {created}" in first.output
    again = CliRunner().invoke(app, ["config"])
    assert "Created" not in again.output


def test_config_edit_creates_the_config_before_opening_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from coreloop import profiles
    from coreloop.cli import _run

    bundled = tmp_path / "bundled.toml"
    bundled.write_text(CONFIG, encoding="utf-8")
    monkeypatch.setenv("CORELOOP_CONFIG", str(tmp_path / "new.toml"))
    monkeypatch.setattr(profiles, "_CONFIG_PATH", bundled)
    opened: list[str] = []
    monkeypatch.setattr(_run, "run_editor", lambda path: opened.append(path.read_text("utf-8")))

    result = CliRunner().invoke(app, ["config", "edit"])
    assert result.exit_code == 0, result.output
    assert opened and CONFIG in opened[0]


def test_an_older_home_config_gets_a_note_to_move_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from coreloop import profiles

    monkeypatch.delenv("CORELOOP_CONFIG", raising=False)
    monkeypatch.delenv("CORELOOP_HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    legacy = tmp_path / ".coreloop.toml"
    legacy.write_text(CONFIG, encoding="utf-8")
    monkeypatch.setattr(profiles, "_CONFIG_PATH", legacy)
    profiles._load_config.cache_clear()

    result = CliRunner().invoke(app, ["config"])
    assert result.exit_code == 0, result.output
    assert f"move it to {tmp_path / '.coreloop' / 'config.toml'}" in result.output
    assert not (tmp_path / ".coreloop" / "config.toml").exists()


def test_an_unset_key_variable_says_how_to_fix_it(config: Path, monkeypatch: pytest.MonkeyPatch):
    from coreloop import profiles

    monkeypatch.delenv("CORELOOP_TEST_UNSET_KEY", raising=False)
    config.write_text(
        CONFIG + '\n[profiles.hosted]\napi_key = "{{CORELOOP_TEST_UNSET_KEY}}"\n', encoding="utf-8"
    )
    profiles._load_config.cache_clear()
    with pytest.raises(ValueError, match="set it in the environment, or pick another profile"):
        profiles.resolve_profile("hosted", config_path=config)
