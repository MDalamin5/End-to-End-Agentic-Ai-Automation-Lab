"""The shopper agent's tools. A deliberately SHORT list: look, show, fill the cart, place an order.

There is no price, stock-change, cancel, customer or sales tool here. The shopper agent is built
with only this list, so even a clever request cannot make it change the store (the rule lives in
code, not in the prompt). Analogy: a shop assistant with a till for orders but no key to the stockroom.
"""
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from . import cart as cart_store
from . import db
from .audit import log_action
from .display import show_products
from .store import search_products

WEB_CUSTOMER = ("WEB", "Web shopper", "")  # everyone who orders from the Shopper view


def _thread(config: RunnableConfig) -> str:
    return config["configurable"]["thread_id"]


def _cart_text(c: dict) -> str:
    if not c["lines"]:
        return "The cart is empty."
    lines = "; ".join(f"{l['qty']} x {l['name']} ({l['product_id']}) = {l['line_total']}" for l in c["lines"])
    return f"Cart: {lines}. Total {c['total']}."


@tool
def add_to_cart(product_id: str, qty: int, config: RunnableConfig) -> str:
    """Put qty units of a product in the shopper's cart (use a negative qty to take some out)."""
    try:
        return _cart_text(cart_store.change(_thread(config), product_id, qty))
    except cart_store.CartError as err:
        return f"Could not change the cart: {err}"


@tool
def remove_from_cart(product_id: str, config: RunnableConfig) -> str:
    """Take a product out of the shopper's cart completely."""
    return _cart_text(cart_store.remove(_thread(config), product_id))


@tool
def view_cart(config: RunnableConfig) -> str:
    """Read what is in the shopper's cart."""
    return _cart_text(cart_store.get(_thread(config)))


@tool(response_format="content_and_artifact")
def place_order(config: RunnableConfig):
    """Turn the shopper's cart into a pending order. Only call this when the shopper asks to place or buy.
    The store owner ships it later; no payment is taken here."""
    thread = _thread(config)
    c = cart_store.get(thread)
    if not c["lines"]:
        return "The cart is empty, so there is nothing to order.", None
    short = [f"{l['name']} ({l['product_id']}) has {l['stock']}" for l in c["lines"] if l["qty"] > l["stock"]]
    if short:
        msg = "Not ordered, stock changed: " + "; ".join(short) + ". The cart was kept."
        log_action("place_order", {"thread_id": thread}, msg, "rejected")
        return msg, None
    last = max((int(r["id"][1:]) for r in db.query("SELECT id FROM orders")), default=1000)
    order_id = f"O{last + 1}"
    writes = [("INSERT OR IGNORE INTO customers VALUES (?, ?, ?)", WEB_CUSTOMER),
              ("INSERT INTO orders VALUES (?, ?, ?)", (order_id, WEB_CUSTOMER[0], "pending"))]
    writes += [("INSERT INTO order_items VALUES (?, ?, ?)", (order_id, l["product_id"], l["qty"])) for l in c["lines"]]
    writes.append(("DELETE FROM carts WHERE thread_id = ?", (thread,)))
    db.execute_all(writes)  # the order and the empty cart happen together, or not at all
    msg = f"Order {order_id} placed for {c['total']}. It is pending until the store ships it."
    log_action("place_order", {"thread_id": thread}, msg, "applied", None, order_id)
    return msg, {"kind": "orders", "ids": [order_id]}


SHOPPER_TOOLS = [search_products, show_products, add_to_cart, remove_from_cart, view_cart, place_order]
