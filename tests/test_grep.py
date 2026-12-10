"""Tests for make_grep_tool: path scoping, pattern matching, and output truncation."""

import shutil
import tempfile
from pathlib import Path

import pytest

from coreloop.tools.grep import make_grep_tool

_HAS_RG = shutil.which("rg") is not None
requires_rg = pytest.mark.skipif(not _HAS_RG, reason="rg (ripgrep) not on PATH")


@pytest.fixture
def sandbox():
    """Create a temp directory with Python and text files for grep testing."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        (tmp_p / "alpha.py").write_text("def hello():\n    return 42\n")
        (tmp_p / "beta.txt").write_text("hello world\ngoodbye world\n")
        sub = tmp_p / "sub"
        sub.mkdir()
        (sub / "gamma.py").write_text("def world():\n    pass\n")
        yield tmp


# -- path-traversal guard -------------------------------------------------------


@pytest.mark.asyncio
async def test_path_traversal_is_rejected(sandbox):
    """A path that escapes the root returns an error."""
    grep = make_grep_tool(sandbox)
    result = await grep.fn(pattern="hello", path="..")
    assert result.startswith("Error:")


# -- no-rg fallback -------------------------------------------------------------


@pytest.mark.asyncio
async def test_returns_error_when_rg_not_found(sandbox, monkeypatch):
    """A missing rg binary returns a user-friendly error message."""
    monkeypatch.setenv("PATH", "")
    grep = make_grep_tool(sandbox)
    result = await grep.fn(pattern="hello")
    assert "rg" in result.lower() or result.startswith("Error:")


# -- basic matching -------------------------------------------------------------


@requires_rg
@pytest.mark.asyncio
async def test_finds_pattern_in_files(sandbox):
    """A pattern that exists in the tree is found and returned."""
    grep = make_grep_tool(sandbox)
    result = await grep.fn(pattern="hello")
    assert "hello" in result
    assert "alpha.py:1:def hello():" in result


@requires_rg
@pytest.mark.asyncio
async def test_single_file_matches_include_path(sandbox):
    """Searching one file still prints path:line:text, as the description says."""
    grep = make_grep_tool(sandbox)
    result = await grep.fn(pattern="hello", path="alpha.py")
    assert "alpha.py:1:def hello():" in result


@requires_rg
@pytest.mark.asyncio
async def test_paths_are_relative_to_root(sandbox):
    """Match paths are root-relative with forward slashes, from the root or a subdirectory."""
    grep = make_grep_tool(sandbox)
    for path in (".", "sub", str(Path(sandbox) / "sub")):
        result = await grep.fn(pattern="world", path=path, file_type="py")
        assert result.splitlines() == ["sub/gamma.py:1:def world():"]


@requires_rg
@pytest.mark.asyncio
async def test_no_matches_returns_sentinel(sandbox):
    """A pattern with no matches returns the '(no matches)' sentinel."""
    grep = make_grep_tool(sandbox)
    result = await grep.fn(pattern="zzz_no_such_pattern_xyz")
    assert result == "(no matches)"


@requires_rg
@pytest.mark.asyncio
async def test_file_type_filter(sandbox):
    """file_type restricts matches to files of that type only."""
    grep = make_grep_tool(sandbox)
    result = await grep.fn(pattern="hello", file_type="py")
    assert "alpha.py" in result
    assert "beta.txt" not in result


@requires_rg
@pytest.mark.asyncio
async def test_files_with_matches_flag(sandbox):
    """files_with_matches=True returns only file paths, not match lines."""
    grep = make_grep_tool(sandbox)
    result = await grep.fn(pattern="hello", files_with_matches=True)
    assert "alpha.py" in result or "beta.txt" in result
    assert "def hello" not in result


@requires_rg
@pytest.mark.asyncio
async def test_negative_after_context_is_rejected(sandbox):
    """after_context < 0 returns an error without running rg."""
    grep = make_grep_tool(sandbox)
    result = await grep.fn(pattern="hello", after_context=-1)
    assert result.startswith("Error:")


# -- truncation -----------------------------------------------------------------


@requires_rg
@pytest.mark.asyncio
async def test_large_output_is_truncated(sandbox):
    """Output exceeding max_chars is truncated with a '...truncated' suffix."""
    tmp_p = Path(sandbox)
    (tmp_p / "big.txt").write_text("match\n" * 5000)
    grep = make_grep_tool(sandbox, max_chars=200)
    result = await grep.fn(pattern="match")
    assert "truncated" in result
    assert len(result) < 5000


# -- error paths ---------------------------------------------------------------


@requires_rg
@pytest.mark.asyncio
async def test_after_context_is_passed_to_rg(sandbox):
    """after_context > 0 adds --after-context flag and returns surrounding lines."""
    grep = make_grep_tool(sandbox)
    result = await grep.fn(pattern="hello", after_context=1)
    assert "hello" in result


@pytest.mark.asyncio
async def test_rg_os_error_returns_error(sandbox):
    """An OSError spawning rg is caught and returned as an error."""
    from unittest.mock import patch

    async def _raise(*args, **kwargs):
        raise OSError("spawn failed")

    with patch("asyncio.create_subprocess_exec", side_effect=_raise):
        grep = make_grep_tool(sandbox)
        result = await grep.fn(pattern="hello")
    assert result.startswith("Error:")


@requires_rg
@pytest.mark.asyncio
async def test_rg_nonzero_exit_returns_error(sandbox):
    """A non-zero, non-1 exit code from rg is reported as an error."""
    grep = make_grep_tool(sandbox)
    # Pass an invalid flag so rg exits with code 2 (usage error)
    result = await grep.fn(pattern="hello", file_type="not_a_real_type_xyz_123")
    assert result.startswith("Error:")


@pytest.mark.asyncio
async def test_rg_timeout_returns_error(sandbox):
    """A search that exceeds search_timeout returns a timeout error."""
    import asyncio as _asyncio
    from unittest.mock import MagicMock
    from unittest.mock import patch as _patch

    call_count = 0

    async def _slow_communicate():
        # First call is cancelled by wait_for at search_timeout; the post-kill
        # drain call must return immediately (a real killed process drains fast).
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            await _asyncio.sleep(10)
        return b"", b""

    mock_proc = MagicMock()
    mock_proc.communicate = _slow_communicate
    mock_proc.kill = MagicMock()

    async def _spawn(*args, **kwargs):
        return mock_proc

    with _patch("asyncio.create_subprocess_exec", side_effect=_spawn):
        grep = make_grep_tool(sandbox, search_timeout=0.01)
        result = await grep.fn(pattern="hello")
    assert "timed out" in result


@requires_rg
def test_root_search_ignores_piped_stdin(sandbox):
    """With stdin a pipe (core -p in a script or CI), grep still searches the root."""
    import subprocess
    import sys

    script = (
        "import asyncio, sys\n"
        "from coreloop.tools.grep import make_grep_tool\n"
        "print(asyncio.run(make_grep_tool(sys.argv[1]).fn(pattern='goodbye')))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, sandbox],
        input="goodbye from stdin\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "beta.txt:2:goodbye world" in proc.stdout
    assert "stdin" not in proc.stdout


@requires_rg
@pytest.mark.asyncio
async def test_path_starting_with_dash(sandbox):
    """A directory whose name starts with '-' is searched, not parsed as an rg flag."""
    (Path(sandbox) / "-odd").mkdir()
    (Path(sandbox) / "-odd" / "x.py").write_text("needle\n")
    grep = make_grep_tool(sandbox)
    result = await grep.fn(pattern="needle", path="-odd")
    assert result.strip() == "-odd/x.py:1:needle"
