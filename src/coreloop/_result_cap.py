"""One cap on how much of a tool result enters the history, sized to the context window.

Applied once, where results join the history (``Agent._run_tools``), so MCP, plugin and
subagent results are bounded like the built-ins. The full text stays on the message in
``meta["full_output"]`` (never sent), for the trace and the session file.
"""

from typing import Literal

CHARS_PER_TOKEN = 3  # conservative: code and logs run at 3-4 chars per token
DEFAULT_MAX_RESULT_TOKENS = 8192


def result_limit(max_result_tokens: int | None, window: int | None) -> int:
    """Chars one tool result may keep: *max_result_tokens*, else ``min(window // 8, 8192)``
    tokens, else 8192 tokens when the window is unknown."""
    tokens = max_result_tokens
    if tokens is None:
        tokens = (
            min(window // 8, DEFAULT_MAX_RESULT_TOKENS) if window else DEFAULT_MAX_RESULT_TOKENS
        )
    return max(tokens, 1) * CHARS_PER_TOKEN


def cap_text(text: str, limit: int, truncate: Literal["middle", "end"] = "middle") -> str:
    """*text* cut to about *limit* chars with a marker saying what was cut and how to see it.

    ``"middle"`` keeps the head and the tail (errors come last); ``"end"`` keeps the head,
    for tools that page with an offset.
    """
    total = len(text)
    if total <= limit:
        return text
    size = f"{total:,} chars (~{-(-total // CHARS_PER_TOKEN):,} tokens)"
    if truncate == "end":
        head = text[:limit]
        cut = head.rfind("\n")
        if cut > limit // 2:
            head = head[: cut + 1]
        return (
            f"{head}\n[showing the first {len(head):,} of {size}; narrow the call "
            "(offset/limit, a more specific pattern or path) to see the rest]"
        )
    head_len = limit * 6 // 10
    tail_len = limit - head_len
    return (
        f"{text[:head_len]}\n[showing the first {head_len:,} and last {tail_len:,} of {size}; "
        f"narrow the call (| tail, rg, fewer files) to see the rest]\n{text[-tail_len:]}"
    )
