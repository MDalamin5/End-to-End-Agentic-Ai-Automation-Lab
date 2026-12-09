"""Hiring the manager: this file builds the deep agent. Read it first, it is short.

Analogy: you are the shop owner. The agent is the manager you hire. You give the
manager a brain, a job description, staff, an intern and a notebook.
"""
import os
import sqlite3
from pathlib import Path

from deepagents import create_deep_agent
from langgraph.checkpoint.sqlite import SqliteSaver

from ..model import model                                    # the brain
from ..prompts.systemPrompt import ANALYST_PROMPT, SYSTEM_PROMPT  # the job descriptions
from ..tools.display import DISPLAY_TOOLS                    # tools that show cards in the chat
from ..tools.store import READ_TOOLS, WRITE_TOOLS            # the staff's hands

# The notebook: the conversation is saved into a small file, keyed by thread_id.
# Same thread_id = the manager remembers; it even survives closing the program.
# (check_same_thread=False: LangGraph may use the connection from another thread.)
DB_PATH = os.getenv("CHAT_DB_PATH", str(Path(__file__).resolve().parents[2] / "chat_memory.db"))
checkpointer = SqliteSaver(sqlite3.connect(DB_PATH, check_same_thread=False))

# The intern: gets only the READ tools, so it can look at numbers but never change anything.
# The manager hands it a big report job; the intern does the digging in its own fresh
# scratchpad and returns a short answer, which keeps the manager's head clear.
analyst = {
    "name": "analyst",
    "description": "Read-only analyst for sales reports, inventory audits and order statistics.",
    "system_prompt": ANALYST_PROMPT,
    "tools": READ_TOOLS,
}

# create_deep_agent = a normal tool-using agent PLUS a planning to-do list (write_todos),
# subagent delegation, and a scratch file area. We only supply our own pieces.
agent = create_deep_agent(
    model=model,
    name="Storefront_Agent",
    tools=READ_TOOLS + WRITE_TOOLS + DISPLAY_TOOLS,   # everything the manager may do itself
    system_prompt=SYSTEM_PROMPT,
    subagents=[analyst],
    checkpointer=checkpointer,
)
