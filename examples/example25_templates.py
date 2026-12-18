"""Example showing a subagent that starts from a template.

A [config.agents.<name>] table declares a subagent. Its template is the message
history the subagent starts with: ``## user`` and ``## assistant`` sections, where
each ``- TOOL: ARGS`` line is a tool call coreloop runs before the first LLM call.
The subagent begins with the results instead of spending turns fetching them,
and they never enter the caller's context.

For core, put the same table in ~/.coreloop/config.toml and name it in a profile's tools:

    [config.agents.historian]
    description = "..."
    tools = ["bash", "read"]
    template = "templates/historian.md"   # a file next to the config, or the text itself

Run it in a git repository:

uv run examples/example25_templates.py
"""

import asyncio

from coreloop import Agent, Event, ToolStart, build_tools

MODEL = "qwen3.5:9b"

# The frontmatter's params are the tool's arguments. A value in a bash command is quoted
# as one shell argument, so {{paths}} stays outside quotes.
TEMPLATE = """\
---
system = "You summarise git history. The log and files are already loaded: do not fetch them."
[params]
question = "What to find out"
paths = { description = "Files to read", type = "array", optional = true }
---
{{question}}

## assistant

- bash: git log --oneline -n 20
- read: { path = "{{paths}}", each = true, optional = true }

## user

The log and the files are above. Answer in three sentences.
"""

# What load_profile() returns for a config file with this table.
PROFILE = {
    "config": {
        "agents": {
            "historian": {
                "description": "Answer a question about this repository's recent history",
                "tools": ["bash", "read"],
                "template": TEMPLATE,
                "max_turns": 3,
            }
        }
    }
}


def show(event: Event) -> None:
    """Print the subagent's tool calls; prepared ones come from the template."""
    if isinstance(event, ToolStart) and event.depth == 1:
        who = "template" if event.prepared else "model"
        print(f"  [{who}] {event.call.function.name}({event.call.function.arguments})")


async def main() -> None:
    agent = Agent(
        model=MODEL,
        tools=build_tools(["historian"], ".", PROFILE),
        root=".",
        system="Use the historian tool for questions about the repository.",
        trace=show,
    )
    print(await agent.ask("What changed lately? The README.md may help."))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
