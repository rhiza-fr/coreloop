"""AgentConfig -- a portable, serialisable bundle of Agent constructor parameters.

Use with Agent.from_config(), or use dataclasses.replace() to derive variants:

    from dataclasses import replace
    from coreloop import AgentConfig

    base = AgentConfig(model="qwen3:8b")
    fast = replace(base, model="qwen3:0.6b", llm_timeout=10.0)
    agent = Agent.from_config(fast)

Hooks are intentionally excluded -- they are stateful runtime objects, not config.
"""

from dataclasses import KW_ONLY, dataclass, field
from typing import Any


@dataclass
class AgentConfig:
    """Portable, serialisable bundle of Agent constructor parameters."""

    model: str
    _: KW_ONLY
    # Endpoint
    base_url: str = "http://localhost:11434/v1"
    api_key: str | None = None
    llm_extra_body: dict[str, Any] | None = None
    context_window: int | None = None
    max_result_tokens: int | None = None
    auto_compact: bool = True
    compact_reserve: int | None = None
    compact_at: int | None = None
    # Prompt and tools
    system: str | None = None
    system_nonce: bool = False
    tools: list[str] = field(default_factory=list)
    root: str | None = None
    # Timeouts and retries
    llm_timeout: float = 300.0
    http_request_timeout: float = 300.0
    tool_timeout: float = 360.0
    max_retries: int = 2
    # Cache and trace
    cache_dir: str | None = None
    trace: str | None = None
