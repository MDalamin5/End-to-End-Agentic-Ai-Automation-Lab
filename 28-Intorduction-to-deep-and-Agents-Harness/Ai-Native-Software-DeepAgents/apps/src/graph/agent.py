"""Deep agent graph for the AI-native storefront."""
from deepagents import create_deep_agent
from langgraph.checkpoint.memory import MemorySaver

from ..model import model
from ..prompts.systemPrompt import ANALYST_PROMPT, SYSTEM_PROMPT
from ..tools.store import READ_TOOLS, WRITE_TOOLS

analyst = {
    "name": "analyst",
    "description": "Read-only analyst for sales reports, inventory audits and order statistics.",
    "system_prompt": ANALYST_PROMPT,
    "tools": READ_TOOLS,
}

agent = create_deep_agent(
    model=model,
    name="Storefront_Agent",
    tools=READ_TOOLS + WRITE_TOOLS,
    system_prompt=SYSTEM_PROMPT,
    subagents=[analyst],
    checkpointer=MemorySaver(),
)
