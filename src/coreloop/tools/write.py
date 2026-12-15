"""write.py -- atomic whole-file write tool for text files."""

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from ..tool_registry import ToolInfo
from ._shared import _fail, _fmt_size, _make_tool_info, _resolve_safe


def make_write_tool(
    root: str, *, max_bytes: int = 10 * 1024 * 1024, extra_roots: Sequence[Path] = ()
) -> ToolInfo:
    """Build a write tool scoped to *root* (and *extra_roots*) with an atomic write via a
    temp file."""
    root_path = Path(root).resolve()

    async def write(path: str, content: str) -> str:
        """Use this to create a file or to replace a short file's whole content.

        Replaces the file if it exists and creates parent directories. For a small
        change to a long file, use edit if it is available.

        Parameters
        ----------
        path :
            Path to the file, relative to the root or absolute inside it.
        content :
            The complete new content of the file.
        """
        try:
            safe = Path(_resolve_safe(path, root_path, extra_roots))
        except ValueError as exc:
            return _fail(f"Error: {exc}")
        data = content.encode("utf-8")
        if len(data) > max_bytes:
            return _fail(
                f"Error: content is too large ({_fmt_size(len(data))} > {_fmt_size(max_bytes)})"
            )
        if safe.is_dir():
            return _fail(f"Error: {path!r} is a directory")
        tmp_path = None
        try:
            safe.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "wb", dir=safe.parent, delete=False, suffix=".tmp"
            ) as tmp:
                tmp.write(data)
                tmp_path = tmp.name
            os.replace(tmp_path, safe)
        except OSError as exc:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return _fail(f"Error: cannot write {path!r}: {exc}")
        return f"Wrote {len(data)} bytes to {path!r}"

    return _make_tool_info(write, parallel_safe=False)
