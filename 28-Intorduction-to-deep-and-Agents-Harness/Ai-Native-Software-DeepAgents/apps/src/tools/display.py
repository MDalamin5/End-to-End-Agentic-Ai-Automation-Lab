"""Display tools: they SHOW things to the user, they never change the shop.

The agent says WHAT to show (a list of ids). The page then draws real cards from live database
rows, so the agent never types prices or stock itself and a card cannot be wrong.
Analogy: the manager points at shelf items and the shop window builds the display.

`artifact` is the hidden part of a tool result: the model sees only the short text,
the server reads the artifact and sends a `cards` event to the page.
"""
from langchain_core.tools import tool


def _shown(kind: str, ids: list[str]):
    return f"Showed {len(ids)} {kind} card(s) to the user.", {"kind": kind, "ids": list(ids)}


@tool(response_format="content_and_artifact")
def show_products(product_ids: list[str]):
    """Show product cards in the chat for these product ids (e.g. ["P2", "P10"]).
    Use this instead of writing a table. Then add ONE short sentence of text."""
    return _shown("products", product_ids)


@tool(response_format="content_and_artifact")
def show_orders(order_ids: list[str]):
    """Show order cards in the chat for these order ids. Use this instead of writing a table."""
    return _shown("orders", order_ids)


@tool(response_format="content_and_artifact")
def show_customers(customer_ids: list[str]):
    """Show customer cards in the chat for these customer ids. Use this instead of writing a table."""
    return _shown("customers", customer_ids)


DISPLAY_TOOLS = [show_products, show_orders, show_customers]
