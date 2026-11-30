"""Example showing the step API -- driving the agent loop from your own code.

run() is start() plus step() until a turn is done. Writing that loop yourself
lets code decide between turns: approve or veto tool calls, switch models,
stop on your own condition.

  agent.start(messages)          load history (adds the system prompt)
  turn = await agent.step()      one LLM call plus its tools -> Turn
  msg = await agent.call_llm()   just the LLM call
  await agent.exec_tools(calls)  just the tools (with hooks)
  agent.append(message)          add messages between steps

Every tool call needs a result in the history before the next LLM call.

run this with

uv run examples/example15_step_loop.py
"""

import asyncio

from coreloop import Agent, Message

MODEL = "qwen3.5:9b"


async def main() -> None:
    # --- Pattern 1: step() until done, with a budget decided in code ---
    print("=== step() loop ===")
    agent = Agent(model=MODEL, tools=["ls", "read"], root=".")
    agent.start("Which Python version does pyproject.toml require? Look it up.")
    for n in range(1, 6):
        turn = await agent.step()
        calls = (
            [tc.function.name for tc in turn.assistant.tool_calls or []] if turn.assistant else []
        )
        print(f"  turn {n}: tools={calls} done={turn.done}")
        if turn.done:
            break
    print(agent.messages[-1].content)

    # --- Pattern 2: approve tool calls one by one ---
    print("\n=== call_llm() + exec_tools() with an approval gate ===")
    agent = Agent(model=MODEL, tools=["ls", "read"], root=".")
    agent.start("Read README.md and CLAUDE.md, then say which is longer.")
    while (msg := await agent.call_llm()) is not None and msg.tool_calls:
        approved = [tc for tc in msg.tool_calls if "CLAUDE" not in tc.function.arguments]
        await agent.exec_tools(approved)
        for tc in msg.tool_calls:
            if tc not in approved:  # every call still needs a result
                print(f"  vetoed: {tc.function.name}({tc.function.arguments})")
                agent.append(
                    Message(
                        role="tool",
                        tool_call_id=tc.id,
                        name=tc.function.name,
                        content="Error: not approved by the operator.",
                        is_error=True,
                    )
                )
    print(agent.messages[-1].content)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
