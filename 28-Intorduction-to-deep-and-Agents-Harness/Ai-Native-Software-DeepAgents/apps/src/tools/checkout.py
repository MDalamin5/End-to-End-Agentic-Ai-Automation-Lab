"""Turning a cart into a pending order. One function, two doors:
the checkout form on the page, and the shopper agent's place_order tool.

Analogy: the till. Whether the customer walks up with a filled-in form or just says
"I'll take these", the same till checks the shelf and writes the same receipt (and the audit log).
"""
import re
import sqlite3

from . import cart as cart_store
from . import db
from .audit import log_action

GUEST = ("WEB", "Web shopper", "")  # when the person gave no details (the chat's place_order)


class CheckoutError(Exception):
    """Something the shopper can fix. `status` is the HTTP code (409 cart problem, 422 bad form)."""

    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.status = status


EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")   # something@something.tld, one @, no spaces


def _customer(name: str, email: str) -> tuple:
    """The customer row for this person. No email means the guest.
    A returning customer is matched on name AND email together: an email alone is not proof of who
    is typing, so nobody can file an order under someone else just by knowing their address."""
    if not email:
        return GUEST
    found = db.query("SELECT * FROM customers WHERE lower(email) = ? AND lower(name) = ?", (email.lower(), name.lower()))
    if found:
        return found[0]["id"], found[0]["name"], found[0]["email"]
    numbers = [int(r["id"][1:]) for r in db.query("SELECT id FROM customers") if r["id"][1:].isdigit()]
    return f"C{max(numbers, default=0) + 1}", name, email


def place_order(thread_id: str, name: str = "", email: str = "", address: str = "") -> dict:
    name, email, address = name.strip(), email.strip(), address.strip()
    if email and not EMAIL.match(email):
        raise CheckoutError("Please enter a valid email address.", 422)
    c = cart_store.get(thread_id)
    if not c["lines"]:
        raise CheckoutError("Your cart is empty, so there is nothing to order.")
    short = [f"{l['name']} ({l['product_id']}) has {l['stock']}" for l in c["lines"] if l["qty"] > l["stock"]]
    if short:
        msg = "Not ordered, stock changed: " + "; ".join(short) + ". Your cart was kept."
        log_action("place_order", {"thread_id": thread_id}, msg, "rejected")
        raise CheckoutError(msg)

    # Two shoppers at the same moment can pick the same next id. The database refuses the second
    # (ids are unique), so we simply pick again. All the writes are one transaction: all happen or none do.
    for attempt in range(5):
        customer = _customer(name, email)
        last = max((int(r["id"][1:]) for r in db.query("SELECT id FROM orders")), default=1000)
        order_id = f"O{last + 1}"
        is_new = not db.query("SELECT 1 FROM customers WHERE id = ?", (customer[0],))
        writes = [("INSERT INTO customers VALUES (?, ?, ?)" if is_new else "SELECT 1", customer if is_new else ()),
                  ("INSERT INTO orders VALUES (?, ?, ?)", (order_id, customer[0], "pending")),
                  ("INSERT INTO shipments VALUES (?, ?, ?, ?)", (order_id, name or customer[1], email, address))]
        writes += [("INSERT INTO order_items VALUES (?, ?, ?)", (order_id, l["product_id"], l["qty"])) for l in c["lines"]]
        writes.append(("DELETE FROM carts WHERE thread_id = ?", (thread_id,)))
        try:
            db.execute_all(writes)
            break
        except sqlite3.IntegrityError:
            if attempt == 4:
                raise CheckoutError("The shop is busy. Please try again.")
    log_action("place_order", {"thread_id": thread_id}, f"Order {order_id} placed for {c['total']}", "applied", None, order_id)
    return {"order_id": order_id, "status": "pending", "total": c["total"], "name": name or customer[1],
            "email": email, "address": address, "lines": c["lines"]}
