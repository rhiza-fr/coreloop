"""``/recap``: where the conversation stands, for a user who has lost track.

The model supplies judgement (goal, what is done, what to do next); what the history
already proves (the files edited, whether a question is still open) is read from it.
"""

from __future__ import annotations

import ipaddress
import json
import re

import httpx

from ..types import Message

RECAP_PROMPT = """\
Pause the work and write a recap for the user, who has been away and no longer remembers \
the details. Do not call tools. Reply with exactly these lines and nothing else:
Goal: what the user is trying to achieve, in one line, or none if they have not given a task
Done: what has been done or found so far, in at most 30 words
Decided: decisions the user made or agreed to, or none
Question: the question in your very last reply that the user still has to answer, copied \
word for word, or none
Next: the message the user could send you now, in the user's own words: a request, or an \
answer to your question. Never a question to the user. When the work is finished, the \
natural follow-up: check it, test it, or start the next part of the goal. none only if \
every such message would need facts, choices or values that the user has not given
Name files, commands and options in full: the user cannot see the conversation."""

_LINE = re.compile(r"[*\s]*(Goal|Done|Decided|Question|Next)[*\s]*:[*\s]*(.*)")
_PLACEHOLDER = re.compile(
    r"\(|a message\b|describe the task\b|.*[\[<]\s*(describe|your)\b", re.IGNORECASE
)
# "none", "None yet - ...", "unclear", "not yet established: ..."
_NONE = re.compile(r"(none|unclear|not yet)\b(\s+\w+)?\s*([^\w\s].*)?", re.IGNORECASE)


def _plain(text: str) -> str:
    """*text* without Markdown and quote marks, case and line breaks, to compare quotes."""
    return " ".join(re.sub(r'[*_`"]', "", text).casefold().split())


def _quoted(question: str, reply: str) -> bool:
    """Whether *question* is copied from *reply*: word for word, or nearly (models trim
    and reword a little when they copy)."""
    if _plain(question) in _plain(reply):
        return True
    words = re.findall(r"\w+", question.casefold())
    seen = set(re.findall(r"\w+", reply.casefold()))
    return len(words) >= 4 and sum(w in seen for w in words) >= 0.8 * len(words)


def recap_rows(text: str, history: list[Message]) -> list[tuple[str, str]]:
    """The (label, value) lines of the model's recap *text*, without the "none" ones, and
    the files edited in *history*. Empty when *text* is not a recap.

    Models also return questions that were answered long ago, so a question that is not in
    the last message of *history* is dropped, and with it the suggested answer to it.
    """
    rows: dict[str, str] = {}
    label = None
    for line in text.splitlines():
        if m := _LINE.match(line):
            label = m.group(1)
            rows[label] = m.group(2).strip()
        elif label and line.strip():
            rows[label] = f"{rows[label]} {line.strip()}".strip()
    rows = {k: v for k, v in rows.items() if v and not _NONE.fullmatch(v)}
    if question := rows.get("Question"):
        last = history[-1] if history else None
        reply = (last.content or "") if last is not None and last.role == "assistant" else ""
        if not _quoted(question, reply):
            del rows["Question"]
            rows.pop("Next", None)
    if _PLACEHOLDER.match(rows.get("Next", "")):  # "[describe the task]": nothing to send
        del rows["Next"]
    if rows and (files := edited_files(history)):
        rows["Edited"] = ", ".join(files)
        if "Next" in rows:  # the suggested message comes last, after what was edited
            rows["Next"] = rows.pop("Next")
    return list(rows.items())


def is_local(base_url: str) -> bool:
    """Whether the endpoint is on this machine or network, so a call nobody asked for
    costs no money and sends nothing outside."""
    host = httpx.URL(base_url).host
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return bool(host) and ("." not in host or host.endswith((".lan", ".local")))


def edited_files(history: list[Message]) -> list[str]:
    """Paths the edit and write tools changed, in order of first change. Changes made
    through bash or python are not known."""
    succeeded = {m.tool_call_id for m in history if m.role == "tool" and not m.is_error}
    paths: dict[str, None] = {}
    for m in history:
        for call in m.tool_calls or []:
            if call.function.name not in ("edit", "write") or call.id not in succeeded:
                continue
            try:
                path = json.loads(call.function.arguments).get("path")
            except (ValueError, AttributeError):
                continue
            if isinstance(path, str):
                paths[path] = None
    return list(paths)
