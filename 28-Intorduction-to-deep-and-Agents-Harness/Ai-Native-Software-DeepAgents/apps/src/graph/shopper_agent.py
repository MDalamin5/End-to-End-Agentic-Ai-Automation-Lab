"""The shop assistant for customers: a second, much more limited agent.

Same brain and notebook as the owner's manager, but a short tool list (src/tools/shop.py)
and a friendly sales prompt. The server uses THIS agent for the Shopper view, so a customer
can never reach the owner's tools.
"""
from deepagents import create_deep_agent

from ..model import model
from ..prompts.systemPrompt import SHOPPER_PROMPT
from ..tools.shop import SHOPPER_TOOLS
from .agent import checkpointer

shopper_agent = create_deep_agent(
    model=model,
    name="Shopper_Assistant",
    tools=SHOPPER_TOOLS,
    system_prompt=SHOPPER_PROMPT,
    checkpointer=checkpointer,
)
