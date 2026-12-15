"""Example plugin: add a custom tool and a slash command to the `core` CLI.

A plugin is an ordinary module. Importing it registers its @tool functions and
fills coreloop.cli.commands; `core` imports it with --plugin, so no CLI code is
needed. Here a small to-do list is shared by two tools the model calls and a
/todos command you type in the REPL.

Load it into core (tools are opt-in: name them in --tools):

    uv run core --plugin examples/example23_cli_plugin.py --tools todo_add,todo_done --model qwen3.5:9b

then try "remind me to buy milk and call Sam", "I called Sam", and /todos.
/help lists /todos with the first line of its docstring.

Or put it in a profile in ~/.coreloop/config.toml:

    [profiles.todo]
    plugins = ["examples/example23_cli_plugin.py"]
    tools = ["todo_add", "todo_done"]

Running this file directly starts core with the plugin already loaded, the
"own entry point" pattern (all of core's options still apply):

    uv run examples/example23_cli_plugin.py --tools todo_add,todo_done --model qwen3.5:9b
"""

from coreloop import Agent, tool
from coreloop.cli import app, commands

todos: dict[str, bool] = {}  # item -> done; shared by the tools and the command


@tool
def todo_add(item: str) -> str:
    """Add an item to the user's to-do list."""
    todos[item] = False
    return f"added {item!r} ({len(todos)} items)"


@tool
def todo_done(item: str) -> str:
    """Mark an item on the user's to-do list as done. Use the exact item text."""
    if item not in todos:
        return f"no such item {item!r}; items: {', '.join(todos) or 'none'}"
    todos[item] = True
    return f"done: {item!r}"


def show_todos(agent: Agent, arg: str) -> str:
    """Show the to-do list; /todos clear empties it."""
    if arg == "clear":
        todos.clear()
        return "cleared"
    return (
        "\n".join(f"[{'x' if done else ' '}] {item}" for item, done in todos.items()) or "(empty)"
    )


commands["/todos"] = show_todos

if __name__ == "__main__":
    app()
