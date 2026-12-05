"""Deep agent graph for the AI-native storefront."""
from deepagents import create_deep_agent
import os
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from ..model import model
from ..prompts.systemPrompt import ANALYST_PROMPT, SYSTEM_PROMPT
from ..tools.store import READ_TOOLS, WRITE_TOOLS

# The "notebook": conversation memory saved in a small file, so it survives restarts.
# (MemorySaver kept it in RAM only, so closing the program wiped it.)
DB_PATH = os.getenv("CHAT_DB_PATH", str(Path(__file__).resolve().parents[2] / "chat_memory.db"))
checkpointer = SqliteSaver(sqlite3.connect(DB_PATH, check_same_thread=False))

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
    checkpointer=checkpointer,
)
