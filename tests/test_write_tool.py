"""Unit tests for the built-in ``write`` tool and the CLI default system prompt."""

from pathlib import Path

import pytest

from coreloop.tools import make_tools
from coreloop.toolset import build_tools, default_system


def _write(root):
    return {t.name: t for t in make_tools(root)}["write"]


@pytest.mark.asyncio
async def test_write_creates_and_replaces(tmp_path):
    write = _write(tmp_path)
    assert "Wrote 6 bytes" in await write.fn("sub/a.py", content="x = 1\n")
    assert (tmp_path / "sub" / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    await write.fn("sub/a.py", content="y = 2\n")
    assert (tmp_path / "sub" / "a.py").read_text(encoding="utf-8") == "y = 2\n"
    assert list((tmp_path / "sub").iterdir()) == [tmp_path / "sub" / "a.py"]  # no temp files left


@pytest.mark.asyncio
async def test_write_refuses_outside_root_and_directories(tmp_path):
    write = _write(tmp_path)
    assert "path traversal denied" in await write.fn("../escape.txt", content="x")
    (tmp_path / "d").mkdir()
    assert "is a directory" in await write.fn("d", content="x")


@pytest.mark.asyncio
async def test_write_size_limit(tmp_path):
    write = {t.name: t for t in make_tools(tmp_path, edit_max_bytes=4)}["write"]
    assert "too large" in await write.fn("a.txt", content="12345")
    assert not (tmp_path / "a.txt").exists()


def test_write_schema():
    tool = _write(Path.cwd())
    assert tool.parameters["required"] == ["path", "content"]


def test_default_system_lists_only_enabled_tools(tmp_path):
    tools = build_tools("read,write", str(tmp_path))
    assert tools is not None
    system = default_system(tools, str(tmp_path))
    assert "- write: Use this to create a file" in system
    assert "write the whole new file with write" in system
    assert "old_text" not in system  # edit is not enabled
    assert str(tmp_path.resolve()) in system


def test_default_system_accepts_tool_without_description(tmp_path):
    tools = build_tools("read", str(tmp_path))
    assert tools is not None
    tools[0].description = ""
    assert "- read: \n" in default_system(tools, str(tmp_path))


def test_default_system_without_tools_says_so(tmp_path):
    system = default_system([], str(tmp_path))
    assert "You have no tools" in system
    assert "Rules:" not in system


def test_default_system_read_only_tools_omit_change_rules(tmp_path):
    (tmp_path / "AGENTS.md").write_text("x", encoding="utf-8")
    system = default_system(build_tools("read,ls,grep", str(tmp_path)), str(tmp_path))
    assert "Make changes only with tool calls" not in system
    assert "read AGENTS.md:" in system and "CLAUDE.md" not in system
    assert "\n\n-" not in system  # no empty rules block


def test_default_system_names_no_guide_when_none_exists(tmp_path):
    system = default_system(build_tools("read", str(tmp_path)), str(tmp_path))
    assert "CLAUDE.md" not in system and "AGENTS.md" not in system


def test_default_system_gives_date_and_os(tmp_path):
    import platform
    from datetime import date

    system = default_system([], str(tmp_path))
    assert date.today().isoformat() in system and platform.system() in system


def test_default_system_web_tools_omit_file_rules(tmp_path):
    from coreloop.tool_registry import ToolInfo

    async def fn() -> str:
        return ""

    probe = ToolInfo(name="probe", description="Probe.", parameters={}, fn=fn)
    system = default_system([probe], str(tmp_path))
    assert "CLAUDE.md" not in system and "Make changes" not in system
    assert system.endswith("- When the task is done, reply with a short summary.")
