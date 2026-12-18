"""coreloop: a minimal LLM agent with tool-calling support."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version

from .agent import Agent, Turn
from .complete import complete
from .config import AgentConfig
from .events import (
    Compacted,
    Event,
    JsonlTrace,
    LLMDelta,
    LLMEnd,
    RunEnd,
    RunStart,
    ToolEnd,
    ToolStart,
    TurnEnd,
    TurnStart,
    read_trace,
)
from .hooks import AgentHooks, Deny, HookChain, HookError, MaxTurnsHook, Rewrite, ToolDecision
from .permissions import Permissions
from .profiles import get_config, load_profile, resolve_profile
from .structured import to_strict_schema
from .tool_registry import RunContext, ToolInfo, clear_registry, get_tool, list_tools, tool
from .tools import make_tools
from .tools.ask import make_ask_tool
from .tools.bash import DEFAULT_DANGEROUS_PATTERNS, make_bash_tool
from .tools.code import make_code_tool
from .tools.grep import make_grep_tool
from .toolset import BUILTIN_TOOL_NAMES, build_tools, default_system, load_plugins
from .types import (
    FunctionCall,
    ImagePart,
    ImageUrl,
    Message,
    Role,
    ToolCall,
    ToolResult,
    Usage,
    load_messages,
    save_messages,
)
from .web_tools import make_web_tools

__all__ = [
    "BUILTIN_TOOL_NAMES",
    "DEFAULT_DANGEROUS_PATTERNS",
    "Agent",
    "AgentConfig",
    "AgentHooks",
    "Compacted",
    "Deny",
    "Event",
    "FunctionCall",
    "HookChain",
    "HookError",
    "ImagePart",
    "ImageUrl",
    "JsonlTrace",
    "LLMDelta",
    "LLMEnd",
    "MaxTurnsHook",
    "Message",
    "Permissions",
    "Rewrite",
    "Role",
    "RunContext",
    "RunEnd",
    "RunStart",
    "ToolCall",
    "ToolDecision",
    "ToolEnd",
    "ToolInfo",
    "ToolResult",
    "ToolStart",
    "Turn",
    "TurnEnd",
    "TurnStart",
    "Usage",
    "build_tools",
    "clear_registry",
    "complete",
    "default_system",
    "get_config",
    "get_tool",
    "list_tools",
    "load_messages",
    "load_plugins",
    "load_profile",
    "make_ask_tool",
    "make_bash_tool",
    "make_code_tool",
    "make_grep_tool",
    "make_tools",
    "make_web_tools",
    "read_trace",
    "resolve_profile",
    "save_messages",
    "to_strict_schema",
    "tool",
]

try:
    __version__ = _distribution_version("coreloop")
except PackageNotFoundError:
    # Running from an uninstalled source tree (no dist-info); pyproject.toml holds the version.
    __version__ = "0+unknown"
