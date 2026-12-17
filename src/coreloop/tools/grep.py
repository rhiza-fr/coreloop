"""grep.py -- ripgrep-backed pattern search tool."""

import asyncio
import os
from collections.abc import Sequence
from pathlib import Path

from ..tool_registry import ToolInfo
from ._shared import _fail, _make_tool_info, _resolve_safe_strict


def make_grep_tool(
    root: str,
    *,
    max_chars: int | None = None,
    search_timeout: float = 30.0,
    extra_roots: Sequence[Path] = (),
) -> ToolInfo:
    """Build a grep tool scoped to *root* (and *extra_roots*) using ripgrep."""
    root_path = Path(root).resolve()

    async def grep(
        pattern: str,
        path: str = ".",
        file_type: str | None = None,
        after_context: int | None = None,
        files_with_matches: bool = False,
    ) -> str:
        """Use this to find where a pattern, symbol, or string appears across files. Faster than reading files one by one.

        Uses ripgrep: skips hidden files and files ignored by .gitignore. Matches are
        printed as ``path:line:text``, with the path relative to the root; pass the
        line number to ``read``'s ``offset``.

        Parameters
        ----------
        pattern :
            Regular expression to search for (ripgrep syntax, case-sensitive; start it with
            ``(?i)`` to ignore case).
        path :
            Directory or file to search in, relative to the root or absolute inside it.
        file_type :
            Only search files of this ripgrep type (e.g. ``py``, ``js``, ``ts``).
        after_context :
            Number of lines to show after each match.
        files_with_matches :
            If true, only print paths of files that contain a match.
        """
        try:
            safe = _resolve_safe_strict(path, root_path, extra_roots)
        except ValueError as exc:
            return _fail(f"Error: {exc}")

        if after_context is not None and after_context < 0:
            return _fail("Error: after_context must be >= 0")

        # Run from the root with a relative path so matches print root-relative paths.
        cmd = ["rg", "-n", "--with-filename", "--path-separator", "/", "-e", pattern]
        if file_type:
            cmd += ["--type", file_type]
        if after_context is not None:
            cmd += [f"--after-context={after_context}"]
        if files_with_matches:
            cmd.append("--files-with-matches")
        # In an extra root: an absolute path, so matches print absolute paths.
        rel = os.path.relpath(safe, root_path) if Path(safe).is_relative_to(root_path) else safe
        if rel != ".":  # with no path rg searches the cwd and prints paths without a "./" prefix
            cmd += ["--", rel]

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=root_path,
                stdin=asyncio.subprocess.DEVNULL,  # rg searches a piped stdin instead of the cwd
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=search_timeout)
            except TimeoutError:
                proc.kill()
                await proc.communicate()
                return _fail(f"Error: grep timed out after {search_timeout} seconds")
        except FileNotFoundError:
            return _fail(
                "Error: 'rg' (ripgrep) not found on PATH. Install it from https://github.com/BurntSushi/ripgrep or via your package manager (e.g. 'apt install ripgrep', 'brew install ripgrep')."
            )
        except OSError as exc:
            return _fail(f"Error: {exc}")

        if proc.returncode == 1:
            return "(no matches)"
        if proc.returncode not in (0, 1):
            err = stderr.decode("utf-8", errors="replace").strip()
            return _fail(f"Error: rg exited {proc.returncode}: {err}")

        output = stdout.decode("utf-8", errors="replace")
        if max_chars is not None and len(output) > max_chars:
            total_chars = len(output)
            output = output[:max_chars]
            last_newline = output.rfind("\n")
            if last_newline > 0:
                output = output[: last_newline + 1]
            output += f"\n... (truncated: showing {max_chars} of {total_chars} chars)"
        return output

    return _make_tool_info(grep, truncate="end")
