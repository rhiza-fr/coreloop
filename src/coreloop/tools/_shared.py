"""Shared helpers for built-in file tools: path resolution and ToolInfo construction."""

import os
from collections.abc import Sequence
from pathlib import Path

from ..permissions import BOUNDARY
from ..tool_registry import ToolInfo, _context_param, _infer_parameters, parse_docstring
from ..types import ToolError

_MAX_READ_BYTES = 10 * 1024 * 1024  # 10 MB


def _resolve_safe(requested: str, root: "Path | str", extra_roots: "Sequence[Path]" = ()) -> str:
    """Resolve *requested* relative to *root* and raise ValueError on path traversal.

    The path may also be inside one of *extra_roots* (resolved directories, or single
    files), given absolute; relative paths always resolve against *root*.
    """
    if not isinstance(requested, str):
        # ValueError, not TypeError: callers catch ValueError for every path failure.
        raise ValueError(  # noqa: TRY004
            f"path must be a string, got {type(requested).__name__}"
        )

    # Normalize Windows-style separators so traversal is caught on all platforms.
    raw = Path(requested.replace("\\", "/"))
    root_path = Path(root)
    if not raw.is_absolute():
        raw = root_path / raw

    try:
        resolved = raw.resolve(strict=False)
    except OSError as exc:
        raise ValueError(f"cannot resolve path {requested!r}: {exc}") from exc

    if any(resolved.is_relative_to(r) for r in (root_path, *extra_roots)):
        return str(resolved)
    if extra_roots:
        where = ", ".join(str(r) for r in (root_path, *extra_roots))
        raise ValueError(
            f"path traversal denied: {requested!r} is outside the allowed roots {where}. {BOUNDARY}"
        )
    raise ValueError(
        f"path traversal denied: {requested!r} resolves outside allowed root {root_path}."
        f" {BOUNDARY}"
    )


def _resolve_safe_strict(
    requested: str, root: "Path | str", extra_roots: "Sequence[Path]" = ()
) -> str:
    """Like _resolve_safe, but also raises ValueError if the resolved path does not exist."""
    resolved = _resolve_safe(requested, root, extra_roots)
    if not os.path.exists(resolved):
        raise ValueError(f"path does not exist: {requested!r}")
    return resolved


def _fail(text: str) -> ToolError:
    """A tool's own failure: still a str, but reported with is_error set."""
    return ToolError(text)


def _fmt_size(size: float) -> str:
    """Format *size* in bytes as a human-readable string (B, KB, MB, GB, TB)."""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _make_tool_info(fn, **overrides) -> ToolInfo:
    """Build a ToolInfo from a function, inferring name, description, and schema."""
    name = overrides.pop("name", fn.__name__)
    desc = overrides.pop("description", parse_docstring(fn.__doc__)[0])
    params = _infer_parameters(fn)
    params.update(overrides.pop("parameters", {}))
    return ToolInfo(
        name=name,
        description=desc,
        parameters=params,
        fn=fn,
        context_param=_context_param(fn),
        parallel_safe=overrides.pop("parallel_safe", True),
        truncate=overrides.pop("truncate", "middle"),
    )
