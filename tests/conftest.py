"""Shared pytest configuration and fixtures."""

import shutil
from pathlib import Path

import pytest

from coreloop import clear_registry, profiles

# Default base_url and model for tests that construct Agent.
# These require a running Ollama instance with qwen3.5:9b.
TEST_BASE_URL = "http://localhost:11434/v1"
TEST_MODEL = "qwen3.5:9b"


@pytest.fixture(autouse=True)
def _isolate_tool_registry():
    """Keep the global ``@tool`` registry from leaking between tests."""
    clear_registry()
    yield
    clear_registry()


@pytest.fixture(autouse=True)
def _isolate_config(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    """Point the config and ``CORELOOP_HOME`` at a per-test copy of the bundled config.

    Tests never read or edit the user's ``~/.coreloop.toml`` or ``~/.coreloop``, and
    an edit that repoints ``profiles`` is undone when the test ends.
    """
    root = tmp_path_factory.mktemp("coreloop-home")
    config = root / ".coreloop.toml"
    shutil.copyfile(Path(profiles.__file__).parent / ".coreloop.toml", config)
    monkeypatch.setenv("CORELOOP_CONFIG", str(config))
    monkeypatch.setenv("CORELOOP_HOME", str(root / ".coreloop"))
    monkeypatch.setattr(profiles, "_CONFIG_PATH", config)
    profiles._load_config.cache_clear()
    yield
    profiles._load_config.cache_clear()
