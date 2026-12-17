"""read.py -- line-based file reader with offset/limit pagination."""

import asyncio
import itertools
from collections.abc import Sequence
from pathlib import Path

from ..tool_registry import ToolInfo
from ._shared import _fail, _fmt_size, _make_tool_info, _resolve_safe_strict


def make_read_tool(
    root: str,
    *,
    max_lines: int = 200,
    max_bytes: int = 10 * 1024 * 1024,
    extra_roots: Sequence[Path] = (),
) -> ToolInfo:
    """Build a read tool scoped to *root* (and *extra_roots*) with line and byte limits."""
    root_path = Path(root).resolve()

    async def read(path: str, offset: int = 1, limit: int = max_lines) -> str:
        """Use this to read a text file. Returns the lines as they are, without line numbers.

        For large files, page through sections with offset and limit. Returns nothing
        when offset is past the end of the file.

        Parameters
        ----------
        path :
            Path to the file, relative to the root or absolute inside it.
        offset :
            Line number to start reading from (1-based).
        limit :
            Maximum number of lines to return.
        """
        try:
            safe = _resolve_safe_strict(path, root_path, extra_roots)
        except ValueError as exc:
            return _fail(f"Error: {exc}")

        _offset = max(0, int(offset) - 1)
        _limit = min(int(limit), max_lines)

        if _limit <= 0:
            return _fail("Error: limit must be a positive integer")

        try:
            file_size = Path(safe).stat().st_size
        except OSError as exc:
            return _fail(f"Error: cannot stat {path!r}: {exc}")

        if file_size > max_bytes:
            return _fail(
                f"Error: {path!r} is too large to read "
                f"({_fmt_size(file_size)} > {_fmt_size(max_bytes)})"
            )

        _stop = _offset + _limit

        def _read_slice() -> list[str]:
            with open(safe, encoding="utf-8", errors="replace") as f:
                return list(itertools.islice(f, _offset, _stop + 1))

        try:
            lines = await asyncio.to_thread(_read_slice)
        except OSError as exc:
            return _fail(f"Error: cannot read {path!r}: {exc}")

        if not lines:
            return ""

        truncated = len(lines) > _limit
        if truncated:
            lines = lines[:_limit]

        result = "".join(lines)
        if truncated:
            result += f"\n[Truncated: showing lines {_offset + 1}-{_offset + _limit}. Call again with offset={_offset + _limit + 1} to continue.]"
        return result

    info = _make_tool_info(read, truncate="end")
    info.parameters["properties"]["limit"]["description"] = (
        f"Maximum number of lines to return (default and at most {max_lines})."
    )
    return info
