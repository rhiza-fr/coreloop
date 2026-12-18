"""build_tools, load_plugins and Agent.from_profile build the tools core builds."""

import sys
from pathlib import Path

import pytest

from coreloop import Agent, build_tools, load_plugins, load_profile
from coreloop.tool_registry import clear_registry, get_tool
from coreloop.types import ToolError


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    clear_registry()


def _profile(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "c.toml"
    path.write_text(body, encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_build_tools_applies_profile_settings(tmp_path: Path):
    (tmp_path / "f.txt").write_text("\n".join(str(i) for i in range(50)), encoding="utf-8")
    path = _profile(
        tmp_path, '[profiles.default]\nmodel = "m"\n[config.tool.read]\nmax_lines = 3\n'
    )
    (read,) = build_tools("read", tmp_path, load_profile("default", config_path=path))
    out = str(await read.fn(path="f.txt"))
    assert "2" in out
    assert "10" not in out


@pytest.mark.asyncio
async def test_dangerous_patterns_in_the_config_replace_the_built_in_ones(tmp_path: Path):
    path = _profile(
        tmp_path,
        '[profiles.default]\nmodel = "m"\n'
        "[config.tool.bash]\ndangerous_patterns = ['\\bzzz\\b']\n",
    )
    (bash,) = build_tools("bash", tmp_path, load_profile("default", config_path=path))
    out = await bash.fn(command="echo zzz")
    assert isinstance(out, ToolError) and "zzz" in out


def test_build_tools_unknown_name_raises():
    with pytest.raises(ValueError, match="Unknown tool 'nope'"):
        build_tools("read,nope")


def test_load_plugins_registers_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "myplugin_tools.py").write_text(
        "from coreloop import tool\n\n@tool\ndef shout(text: str) -> str:\n"
        '    """Upper-case text."""\n    return text.upper()\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "myplugin_tools", raising=False)
    load_plugins("myplugin_tools")
    assert get_tool("shout") is not None
    assert [t.name for t in build_tools("read,shout", tmp_path)] == ["read", "shout"]


def test_from_profile_loads_plugins_and_default_system(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "myplugin_two.py").write_text(
        "from coreloop import tool\n\n@tool\ndef whisper(text: str) -> str:\n"
        '    """Lower-case text."""\n    return text.lower()\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "myplugin_two", raising=False)
    path = _profile(
        tmp_path,
        '[profiles.default]\nmodel = "m"\ntools = ["read", "whisper"]\n'
        'plugins = ["myplugin_two"]\n',
    )
    agent = Agent.from_profile(config_path=path)
    assert set(agent.tools) == {"read", "whisper"}
    assert agent.system is not None
    assert "- whisper: Lower-case text." in agent.system


@pytest.mark.asyncio
async def test_from_profile_overrides_apply_before_tools_are_built(tmp_path: Path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "f.txt").write_text("in other", encoding="utf-8")
    path = _profile(tmp_path, '[profiles.default]\nmodel = "m"\ntools = ["read"]\n')
    agent = Agent.from_profile(config_path=path, root=str(other), model="x")
    assert agent.model == "x"
    assert "in other" in str(await agent.tools["read"].fn(path="f.txt"))
    assert str(other.resolve()) in (agent.system or "")


def test_none_hooks_in_a_list_are_dropped():
    from coreloop import MaxTurnsHook
    from coreloop.hooks import HookChain

    agent = Agent(model="m", hooks=[None, MaxTurnsHook(3)], cache_dir=None)
    assert isinstance(agent.hooks, HookChain)
    assert len(agent.hooks.hooks) == 1


def test_setting_system_replaces_history_head_and_keeps_nonce():
    agent = Agent(model="m", system="old", system_nonce=True, cache_dir=None)
    agent.start("hi")
    nonce = (agent.messages[0].content or "").split("\n", 1)[0]
    assert nonce.startswith("[run:")
    agent.system = "new"
    assert agent.messages[0].content == f"{nonce}\nnew"
    assert agent.system == "new"


def test_load_plugins_from_cwd_and_from_a_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    body = (
        "from coreloop import tool\n\n@tool\ndef {name}(text: str) -> str:\n"
        '    """Echo."""\n    return text\n'
    )
    (tmp_path / "cwd_plugin.py").write_text(body.format(name="from_cwd"), encoding="utf-8")
    (tmp_path / "file_plugin.py").write_text(body.format(name="from_file"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for mod in ("cwd_plugin", "file_plugin"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    load_plugins(["cwd_plugin", str(tmp_path / "file_plugin.py")])
    assert get_tool("from_cwd") is not None
    assert get_tool("from_file") is not None
    assert str(tmp_path) not in sys.path
    with pytest.raises(ImportError, match="cannot load plugin 'missing.py': no such file"):
        load_plugins("missing.py")


def test_plugin_file_cannot_shadow_a_loaded_module(tmp_path: Path):
    (tmp_path / "json.py").write_text("raise AssertionError('loaded')\n", encoding="utf-8")
    with pytest.raises(ImportError, match="module name 'json' is already in use"):
        load_plugins(str(tmp_path / "json.py"))
    assert sys.modules["json"].__file__ != str(tmp_path / "json.py")
