import os
from collections.abc import Sequence
from pathlib import Path

from ..tool_registry import ToolInfo
from .edit import make_edit_tool
from .grep import make_grep_tool
from .ls import make_ls_tool
from .read import make_read_tool
from .write import make_write_tool


def make_tools(
    allowed_root: str | Path | None = None,
    *,
    read_max_lines: int = 200,
    read_max_bytes: int = 10 * 1024 * 1024,
    ls_max_entries: int = 500,
    edit_max_bytes: int = 10 * 1024 * 1024,
    search_max_chars: int | None = None,
    search_timeout: float = 30.0,
    read_roots: Sequence[str | Path] = (),
    write_roots: Sequence[str | Path] = (),
) -> list[ToolInfo]:
    """Build the built-in file tools scoped to *allowed_root*.

    If *allowed_root* is ``None`` the current working directory is used. Relative paths
    resolve against it. *read_roots* are more directories (or files) that ``read``,
    ``ls`` and ``grep`` accept by absolute path; *write_roots* are accepted by all five
    tools, ``edit`` and ``write`` included.
    """
    root = str(Path(allowed_root or os.getcwd()).resolve(strict=True))
    writable = [Path(p).expanduser().resolve() for p in write_roots]
    readable = [Path(p).expanduser().resolve() for p in read_roots] + writable
    return [
        make_read_tool(
            root, max_lines=read_max_lines, max_bytes=read_max_bytes, extra_roots=readable
        ),
        make_ls_tool(root, max_entries=ls_max_entries, extra_roots=readable),
        make_edit_tool(root, max_bytes=edit_max_bytes, extra_roots=writable),
        make_write_tool(root, max_bytes=edit_max_bytes, extra_roots=writable),
        make_grep_tool(
            root,
            max_chars=search_max_chars,
            search_timeout=search_timeout,
            extra_roots=readable,
        ),
    ]
