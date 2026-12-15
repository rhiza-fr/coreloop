"""One palette for both REPL front ends: pick a colour by the role of the text.

Tuned for dark backgrounds; contrast against #1e1e1e is given for text colours.
"""

from rich.theme import Theme

# Text tiers
DIM = "#8b949e"  # secondary: tool args and output, hints, footer text, timings (5.4:1)
FAINT = "#6e7681"  # tertiary: run stats, completion meta (3.6:1)
RULE = "#3a4048"  # decoration only: the rules around the editor
SEP = "#4b5263"  # decoration only: footer separators

# Roles, one meaning each
ACCENT = "#61afef"  # identity and activity: prompt, spinner, running rule, banner, model
KEY = "#d19a66"  # what you type or press: keys, /commands, config keys
HEADING = "#d08ef0"  # markdown headings: bright violet, as strong as ACCENT (7.0:1)
THINK = "#b4a7e5"  # model reasoning (shown italic, so brighter than the others)
OK = "#7ec699"  # success marker
WARN = "#e0a93b"  # needs attention: confirm, large result, log warnings
ERROR = "#ef7b85"  # failure marker, exit code, error message

STYLE = {
    "rule": RULE,
    "rule.running": ACCENT,
    "rule.confirm": WARN,
    "prompt": f"{ACCENT} bold",
    "editor": "",  # the typed text: the terminal's own foreground
    "placeholder": f"{DIM} italic",  # also carries the recap's suggested message
    "footer": DIM,
    "footer.key": KEY,
    "footer.model": ACCENT,
    "footer.think": THINK,
    "footer.warn": WARN,
    "footer.sep": SEP,
    "live.spinner": f"{ACCENT} bold",
    "live.dim": DIM,
    "live.tool": "bold",
    "live.queued": "#9aa5ab italic",
    "live.confirm": f"{WARN} bold",
    "live.key": f"{KEY} bold",
    "live.notice": WARN,
    "completion-menu": "bg:#1e2228 #c0c6cc",
    "completion-menu.completion": "bg:#1e2228 #c0c6cc",
    "completion-menu.completion.current": "bg:#3a4250 #ffffff bold",
    "completion-menu.meta.completion": f"bg:#1e2228 {FAINT}",
    "completion-menu.meta.completion.current": "bg:#3a4250 #c0c6cc",
    "scrollbar.background": "bg:#2c313a",
    "scrollbar.button": "bg:#5c6370",
}

# Rich's defaults use the terminal's magenta (dim on many themes) for headings and
# quotes and cyan on black for code; these keep the same structure in palette colours.
MARKDOWN = Theme(
    {
        "markdown.h1": f"bold underline {HEADING}",
        "markdown.h2": f"bold {HEADING}",
        "markdown.h3": HEADING,
        "markdown.h4": f"italic {HEADING}",
        "markdown.h5": "italic",
        "markdown.h6": DIM,
        "markdown.h7": f"italic {DIM}",
        "markdown.block_quote": f"italic {DIM}",
        "markdown.code": KEY,
        "markdown.list": DIM,
        "markdown.item.number": DIM,
        "markdown.hr": RULE,
        "markdown.link": ACCENT,
        "markdown.link_url": f"underline {DIM}",
        "markdown.table.border": SEP,
        "markdown.table.header": "bold",
    }
)
