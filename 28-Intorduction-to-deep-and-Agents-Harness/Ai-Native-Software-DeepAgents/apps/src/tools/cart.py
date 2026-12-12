"""The shopper's cart. Plain functions (the web page calls them) plus tools (the shopper agent calls them).

Analogy: a shopping basket. Putting things in it does not take them off the shelf; only an
order does that later, when the owner ships it. The basket belongs to one conversation (thread_id).
"""
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from . import db


class CartError(Exception):
    """Something the shopper can fix (unknown product, not enough stock). `status` is the HTTP code."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def get(thread_id: str) -> dict:
    lines = db.query(
        "SELECT p.id AS product_id, p.name, p.price, p.stock, c.qty, ROUND(p.price * c.qty, 2) AS line_total "
        "FROM carts c JOIN products p ON p.id = c.product_id WHERE c.thread_id = ? "
        "ORDER BY CAST(SUBSTR(p.id, 2) AS INTEGER)", (thread_id,))
    for l in lines:
        l["image"] = db.image_url(l["product_id"])
    return {"lines": lines, "count": sum(l["qty"] for l in lines), "total": round(sum(l["line_total"] for l in lines), 2)}


def change(thread_id: str, product_id: str, delta: int) -> dict:
    """Add (positive) or take away (negative) units. The line disappears at zero."""
    rows = db.query("SELECT * FROM products WHERE id = ?", (product_id,))
    if not rows:
        raise CartError(f"Unknown product {product_id}", 404)
    product = rows[0]
    now = (db.query("SELECT qty FROM carts WHERE thread_id = ? AND product_id = ?", (thread_id, product_id)) or [{"qty": 0}])[0]["qty"]
    new = now + delta
    if new > product["stock"]:
        have = "is out of stock" if product["stock"] == 0 else f"has only {product['stock']} in stock"
        raise CartError(f"{product['name']} {have}", 409)
    if new <= 0:
        db.execute("DELETE FROM carts WHERE thread_id = ? AND product_id = ?", (thread_id, product_id))
    else:
        db.execute("INSERT INTO carts VALUES (?, ?, ?) ON CONFLICT(thread_id, product_id) DO UPDATE SET qty = excluded.qty",
                   (thread_id, product_id, new))
    return get(thread_id)


def remove(thread_id: str, product_id: str) -> dict:
    db.execute("DELETE FROM carts WHERE thread_id = ? AND product_id = ?", (thread_id, product_id))
    return get(thread_id)
