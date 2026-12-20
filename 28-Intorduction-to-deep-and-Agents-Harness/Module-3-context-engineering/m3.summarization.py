"""
python/m3/m3.1_summarization.py

Demonstrates how the built-in SummarizationMiddleware compresses conversation
history when the context window fills up.

By default the trigger is 85% of the model's real context window (200k tokens
for Claude Haiku 4.5), which is impractical to hit in a demo. This example
passes its own SummarizationMiddleware with a message-count trigger, so
summarization fires after a few turns.

Run:
    cd python && uv run ./m3/m3.1_summarization.py
"""

import asyncio

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.middleware import SummarizationMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from model import model

# Summarize once the model would see 5 or more messages, keeping the 2 most
# recent. Passing a SummarizationMiddleware replaces the built-in one.
summarization = SummarizationMiddleware(
    model,
    backend=StateBackend(),
    trigger=("messages", 5),
    keep=("messages", 2),
)

agent = create_deep_agent(
    model=model,
    checkpointer=InMemorySaver(),
    system_prompt="You are a helpful assistant. Keep every response to one sentence.",
    middleware=[summarization],
)

THREAD: RunnableConfig = {"configurable": {"thread_id": "demo"}}


async def turn(message: str) -> str:
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=message)]},
        config=THREAD,
    )
    return result["messages"][-1].text


async def show_state() -> None:
    state = await agent.aget_state(THREAD)
    messages = state.values.get("messages", [])
    event = state.values.get("_summarization_event")
    print(f"  stored : {len(messages)} message(s) (raw history, never trimmed)")
    if event:
        cutoff = event.get("cutoff_index", "?")
        print(f"  model saw : summary + messages[{cutoff}:]  [SUMMARIZED]")


async def main() -> None:
    turns = [
        "My name is Alex. I work at Acme Corp.",
        "What is 2 + 2?",
        "I have been building a distributed cache for three months.",
        "What is the capital of France?",
        "What do you remember about me?",
    ]

    for i, message in enumerate(turns, 1):
        print(f"\n{'─' * 50}")
        print(f"Turn {i}  User:  {message}")
        response = await turn(message)
        print(f"Turn {i}  Agent: {response}")
        await show_state()


if __name__ == "__main__":
    asyncio.run(main())