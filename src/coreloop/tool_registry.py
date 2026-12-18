"""Tool registration via the ``@tool`` decorator."""

import inspect
import re
import types
import typing
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, overload

from .types import ToolCall, Usage

if TYPE_CHECKING:
    from .agent import Agent


@dataclass(frozen=True)
class RunContext:
    """Passed to a tool that declares a parameter annotated ``RunContext``.

    The parameter is left out of the tool's JSON Schema; the agent fills it in::

        @tool
        async def delegate(task: str, ctx: RunContext) -> str:
            ctx.agent.stop("handed off")   # or read ctx.call.id, ctx.run_id, ...
    """

    agent: "Agent"
    call: ToolCall
    run_id: str
    """Id of the run this call belongs to."""
    turn: int
    """Index of the turn this call belongs to (1-based)."""

    @property
    def usage(self) -> Usage:
        """The run's live token usage; add a subagent's usage here to roll it up."""
        return self.agent.run_usage


@dataclass
class ToolInfo:
    """Metadata describing a registered tool."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    fn: Callable[..., Any]
    """The callable that executes this tool: async, or sync (run in a thread).
    Returns a str (or anything str() accepts) or a ToolResult."""
    context_param: str | None = None
    """Name of the parameter that receives the RunContext, if any."""
    parallel_safe: bool = True
    """False: never run at the same time as another unsafe call of the same agent."""
    timeout: float | None = None
    """Seconds one call may take; None: the agent's ``tool_timeout``."""
    truncate: Literal["middle", "end"] = "middle"
    """Where a result over the agent's cap is cut: "middle" keeps head and tail (errors come
    last), "end" keeps the head (for tools that page with an offset)."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Invoke the wrapped tool function.

        ``@tool`` returns the ``ToolInfo``, so making it callable keeps the
        decorated name usable directly -- ``await my_tool(...)`` delegates to
        the underlying function.
        """
        return self.fn(*args, **kwargs)


# Global registry: tool name -> ToolInfo
_TOOL_REGISTRY: dict[str, ToolInfo] = {}


def _is_context_hint(hint: Any) -> bool:
    if hint is RunContext:
        return True
    return isinstance(hint, str) and hint.rsplit(".", 1)[-1] == "RunContext"


def _context_param(fn: Callable) -> str | None:
    """Name of *fn*'s parameter annotated RunContext, or None."""
    hints = getattr(fn, "__annotations__", {}) or {}
    return next((k for k, v in hints.items() if k != "return" and _is_context_hint(v)), None)


_SECTION = re.compile(r"^(\w[\w ]*)\n-{3,}\n", re.MULTILINE)


def parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Split a numpy-style docstring into the tool description and per-parameter text.

    The description is the dedented text before the first section (``Parameters``,
    ``Returns``, ...), with hard-wrapped lines joined. Parameter text comes from the
    ``Parameters`` section, joined into one line each. RST double backticks become
    single backticks.
    """
    text = inspect.cleandoc(doc or "").replace("``", "`")
    sections = list(_SECTION.finditer(text))
    if not sections:
        return _unwrap(text), {}
    params: dict[str, list[str]] = {}
    for i, m in enumerate(sections):
        if m.group(1) != "Parameters":
            continue
        end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
        name = None
        for line in text[m.end() : end].splitlines():
            if line and not line[0].isspace():
                name = line.split(":", 1)[0].strip()
                params[name] = []
            elif name and line.strip():
                params[name].append(line.strip())
    return _unwrap(text[: sections[0].start()]), {k: " ".join(v) for k, v in params.items() if v}


def _unwrap(text: str) -> str:
    """Join hard-wrapped lines within paragraphs; list items keep their own lines."""
    out: list[str] = []
    for line in text.strip().splitlines():
        s = line.strip()
        if out and out[-1] and s and not s.startswith(("- ", "* ")):
            out[-1] += " " + s
        else:
            out.append(s)
    return "\n".join(out)


def _infer_parameters(fn: Callable) -> dict[str, Any]:
    """Build a JSON Schema for *fn* from its type annotations and docstring.

    A parameter annotated ``RunContext`` is injected by the agent and left out.
    Parameter text from a numpy-style ``Parameters`` section becomes each
    property's ``description``.
    """
    sig = inspect.signature(fn)
    docs = parse_docstring(fn.__doc__)[1]
    hints = {k: v for k, v in (getattr(fn, "__annotations__", {}) or {}).items() if k != "return"}
    ctx_name = _context_param(fn)

    properties: dict[str, dict[str, Any]] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if name == "return":
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue  # *args, **kwargs not supported yet
        if name == ctx_name:
            continue
        if param.default is inspect.Parameter.empty:
            required.append(name)
        type_hint = hints.get(name)
        js_type = _pytype_to_jsonschema(type_hint) if type_hint else {}
        prop: dict[str, Any] = js_type.copy()
        if name in docs:
            prop["description"] = docs[name]
        if param.default is not inspect.Parameter.empty:
            prop["default"] = param.default
        properties[name] = prop

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def _pytype_to_jsonschema(tp: type) -> dict[str, Any]:
    """Best-effort Python type -> JSON Schema type mapping."""
    origin = typing.get_origin(tp)
    args = typing.get_args(tp) if origin else ()

    # Union types like int | None (types.UnionType) or Optional[int] (typing.Union)
    if origin is types.UnionType or origin is typing.Union:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            # Optional[X] -> use the schema for X, allow null via default
            return _pytype_to_jsonschema(non_none[0])
        # Mixed union -- fall through to generic string
        return {"type": "string"}

    if origin is typing.Literal:
        # All Literal values must be the same JSON type for a clean enum
        values = list(args)
        if all(isinstance(v, str) for v in values):
            return {"type": "string", "enum": values}
        if all(isinstance(v, int) for v in values):
            return {"type": "integer", "enum": values}
        return {"enum": values}
    if origin is list:
        item_tp = args[0] if args else str
        return {"type": "array", "items": _pytype_to_jsonschema(item_tp)}
    if origin is dict:
        return {"type": "object"}
    if origin is str or tp is str:
        return {"type": "string"}
    if origin is int or tp is int:
        return {"type": "integer"}
    if origin is float or tp is float:
        return {"type": "number"}
    if origin is bool or tp is bool:
        return {"type": "boolean"}
    warnings.warn(
        f"_pytype_to_jsonschema: unrecognised type {tp!r}, falling back to string. "
        "Consider using str, int, float, bool, list[...], dict, or Optional[...] instead.",
        stacklevel=3,
    )
    return {"type": "string"}


@overload
def tool(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    allow_override: bool = False,
    parallel_safe: bool = True,
) -> ToolInfo:
    """Use as @tool directly on a function."""


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    allow_override: bool = False,
    parallel_safe: bool = True,
) -> Callable[[Callable[..., Any]], ToolInfo]:
    """Use as @tool(...) with keyword arguments."""


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    allow_override: bool = False,
    parallel_safe: bool = True,
) -> ToolInfo | Callable[[Callable[..., Any]], ToolInfo]:
    """Decorator to register a function (async, or sync to run in a thread) as a tool.

    Usage::

        @tool
        async def read(path: str) -> str:
            ...

        @tool(name="my_read", description="Read a file")
        async def my_read(path: str) -> str:
            ...

    Pass ``parallel_safe=False`` for tools that must not run concurrently with
    other unsafe calls (they then run one at a time, in call order). Annotate a
    parameter as ``RunContext`` to receive the run context.

    Raises ``ValueError`` if a tool with the same name is already registered,
    unless ``allow_override=True`` is passed.
    """

    def register(f: Callable[..., Any]) -> ToolInfo:
        """Build and register a ToolInfo for the decorated function."""
        tool_name = name or getattr(f, "__name__", "")
        if tool_name in _TOOL_REGISTRY and not allow_override:
            raise ValueError(
                f"Tool {tool_name!r} is already registered. "
                "Use a different name or pass allow_override=True."
            )
        tool_desc = description or parse_docstring(f.__doc__)[0]
        info = ToolInfo(
            name=tool_name,
            description=tool_desc,
            parameters=_infer_parameters(f),
            fn=f,
            context_param=_context_param(f),
            parallel_safe=parallel_safe,
        )
        _TOOL_REGISTRY[tool_name] = info
        return info

    if fn is not None:
        return register(fn)
    return register


def clear_registry() -> None:
    """Remove all registered tools. Primarily for use in tests."""
    _TOOL_REGISTRY.clear()


def unregister(name: str) -> ToolInfo | None:
    """Remove *name* from the global registry (to reload a plugin); returns what it was."""
    return _TOOL_REGISTRY.pop(name, None)


def get_tool(name: str) -> ToolInfo | None:
    """Lookup a tool by name."""
    return _TOOL_REGISTRY.get(name)


def list_tools() -> list[ToolInfo]:
    """Return all registered tools."""
    return list(_TOOL_REGISTRY.values())
