"""The staff's hands: LangChain tools that read and change the shop database (db.py).

Every tool returns plain text or simple data, and returns an error message instead of
crashing, so the model can read the problem and explain it to the owner.
"""
from langchain_core.tools import tool
from langgraph.types import interrupt

from . import db
from .audit import log_action

ORDER_STATUSES = {"pending", "shipped", "delivered", "cancelled"}
PRICE_CHANGE_LIMIT = 0.20


def _confirm(request: dict) -> bool:
    """Hard confirmation gate: pause the whole agent until the owner answers.

    Resume with Command(resume={"approve": True|False}). Tests replace this function.
    """
    decision = interrupt(request)
    return bool(decision.get("approve")) if isinstance(decision, dict) else bool(decision)


# --- small lookups used by several tools -------------------------------------------

def _product(product_id: str) -> dict | None:
    rows = db.query("SELECT * FROM products WHERE id = ?", (product_id,))
    return rows[0] if rows else None


def _order(order_id: str) -> dict | None:
    rows = db.query("SELECT * FROM orders WHERE id = ?", (order_id,))
    return rows[0] if rows else None


def _items(order_id: str) -> dict[str, int]:
    rows = db.query("SELECT product_id, qty FROM order_items WHERE order_id = ?", (order_id,))
    return {r["product_id"]: r["qty"] for r in rows}


def _order_total(order_id: str) -> float:
    sql = """SELECT SUM(p.price * i.qty) AS total FROM order_items i
             JOIN products p ON p.id = i.product_id WHERE i.order_id = ?"""
    return round(db.query(sql, (order_id,))[0]["total"] or 0, 2)


# --- read tools ---------------------------------------------------------------------

@tool
def search_products(query: str = "") -> list[dict]:
    """Search products by name substring (empty query lists all). Returns id, name, price, stock."""
    return db.query("SELECT * FROM products WHERE lower(name) LIKE ? ORDER BY CAST(SUBSTR(id, 2) AS INTEGER)", (f"%{query.lower()}%",))


@tool
def low_stock_report() -> list[dict]:
    """List products whose stock is at or below their reorder threshold."""
    return db.query("SELECT * FROM products WHERE stock <= reorder_at ORDER BY CAST(SUBSTR(id, 2) AS INTEGER)")


@tool
def list_orders(status: str = "") -> list[dict]:
    """List orders, optionally filtered by status (pending/shipped/delivered/cancelled)."""
    rows = db.query("SELECT * FROM orders WHERE ? = '' OR status = ? ORDER BY id", (status, status))
    return [{"id": o["id"], "customer": o["customer_id"], "items": _items(o["id"]),
             "status": o["status"], "total": _order_total(o["id"])} for o in rows]


@tool
def get_customer(customer_id: str) -> dict | str:
    """Fetch a customer and their order ids."""
    rows = db.query("SELECT * FROM customers WHERE id = ?", (customer_id,))
    if not rows:
        return f"Unknown customer {customer_id}"
    orders = db.query("SELECT id FROM orders WHERE customer_id = ? ORDER BY id", (customer_id,))
    return {**rows[0], "orders": [o["id"] for o in orders]}


@tool
def sales_summary() -> dict:
    """Revenue (excluding cancelled orders) and order counts per status."""
    counts = {r["status"]: r["n"] for r in db.query("SELECT status, COUNT(*) AS n FROM orders GROUP BY status")}
    ids = db.query("SELECT id FROM orders WHERE status != 'cancelled'")
    return {"revenue": round(sum(_order_total(o["id"]) for o in ids), 2), "orders_by_status": counts}


# --- write tools --------------------------------------------------------------------

@tool
def adjust_stock(product_id: str, delta: int) -> str:
    """Add (positive) or remove (negative) units of stock for a product."""
    args = {"product_id": product_id, "delta": delta}
    p = _product(product_id)
    if not p:
        msg = f"Unknown product {product_id}"
        log_action("adjust_stock", args, msg, "rejected")
        return msg
    if p["stock"] + delta < 0:
        msg = f"Rejected: stock would go negative (current {p['stock']})"
        log_action("adjust_stock", args, msg, "rejected", before=p["stock"])
        return msg
    new_stock = p["stock"] + delta
    db.execute("UPDATE products SET stock = ? WHERE id = ?", (new_stock, product_id))
    msg = f"{p['name']} stock is now {new_stock}"
    log_action("adjust_stock", args, msg, "applied", p["stock"], new_stock)
    return msg


@tool
def set_price(product_id: str, new_price: float) -> str:
    """Set a product price. Changes above 20% pause for owner approval automatically."""
    args = {"product_id": product_id, "new_price": new_price}
    p = _product(product_id)
    if not p or new_price <= 0:
        msg = "Unknown product or invalid price"
        log_action("set_price", args, msg, "rejected")
        return msg
    old = p["price"]
    approved_by = None
    if abs(new_price - old) / old > PRICE_CHANGE_LIMIT:
        if not _confirm({"action": "set_price", "product": p["name"], "old": old, "new": new_price,
                         "reason": f"price change exceeds {PRICE_CHANGE_LIMIT:.0%}"}):
            msg = "Declined by owner"
            log_action("set_price", args, msg, "declined", before=old)
            return msg
        approved_by = "owner"
    db.execute("UPDATE products SET price = ? WHERE id = ?", (new_price, product_id))
    msg = f"{p['name']} price changed {old} -> {new_price}"
    log_action("set_price", args, msg, "applied", old, new_price, approved_by)
    return msg


@tool
def update_order_status(order_id: str, status: str) -> str:
    """Change an order's status. Shipping takes the items out of stock (refused if there is
    not enough). Cancelling pauses for owner approval automatically."""
    args = {"order_id": order_id, "status": status}
    o = _order(order_id)
    if not o:
        msg = f"Unknown order {order_id}"
        log_action("update_order_status", args, msg, "rejected")
        return msg
    if status not in ORDER_STATUSES:
        msg = f"Invalid status; use one of {sorted(ORDER_STATUSES)}"
        log_action("update_order_status", args, msg, "rejected", before=o["status"])
        return msg
    before = o["status"]
    approved_by = None
    if status == "cancelled" and before != "cancelled":
        if not _confirm({"action": "cancel_order", "order": order_id, "total": _order_total(order_id)}):
            msg = "Declined by owner"
            log_action("update_order_status", args, msg, "declined", before=before)
            return msg
        approved_by = "owner"

    writes = [("UPDATE orders SET status = ? WHERE id = ?", (status, order_id))]
    # Business rule: the first time an order leaves "pending" for shipped/delivered,
    # the goods leave the shelf, so stock goes down.
    if before == "pending" and status in {"shipped", "delivered"}:
        items = _items(order_id)
        short = [pid for pid, qty in items.items() if _product(pid)["stock"] < qty]
        if short:
            msg = f"Rejected: not enough stock to ship {order_id} (short on {', '.join(short)})"
            log_action("update_order_status", args, msg, "rejected", before=before)
            return msg
        writes += [("UPDATE products SET stock = stock - ? WHERE id = ?", (qty, pid)) for pid, qty in items.items()]
    db.execute_all(writes)  # status change + stock change happen together or not at all
    msg = f"Order {order_id} is now {status}"
    log_action("update_order_status", args, msg, "applied", before, status, approved_by)
    return msg


READ_TOOLS = [search_products, low_stock_report, list_orders, get_customer, sales_summary]
WRITE_TOOLS = [adjust_stock, set_price, update_order_status]
