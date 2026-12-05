"""In-memory store backend + LangChain tools. Swap `_DB` for a real DB/API later."""
from langchain_core.tools import tool
from langgraph.types import interrupt

from .audit import log_action

_DB = {
    "products": {
        "P1": {"name": "Wireless Mouse", "price": 19.99, "stock": 42, "reorder_at": 10},
        "P2": {"name": "Mechanical Keyboard", "price": 79.0, "stock": 6, "reorder_at": 10},
        "P3": {"name": "USB-C Hub", "price": 34.5, "stock": 0, "reorder_at": 5},
        "P4": {"name": "27in Monitor", "price": 249.0, "stock": 12, "reorder_at": 4},
    },
    "customers": {
        "C1": {"name": "Rafi Ahmed", "email": "rafi@example.com"},
        "C2": {"name": "Nusrat Jahan", "email": "nusrat@example.com"},
    },
    "orders": {
        "O1001": {"customer": "C1", "items": {"P1": 2, "P4": 1}, "status": "pending"},
        "O1002": {"customer": "C2", "items": {"P2": 1}, "status": "shipped"},
        "O1003": {"customer": "C1", "items": {"P3": 3}, "status": "pending"},
    },
}
ORDER_STATUSES = {"pending", "shipped", "delivered", "cancelled"}
PRICE_CHANGE_LIMIT = 0.20


def _confirm(request: dict) -> bool:
    """Hard confirmation gate: pause the graph until the owner approves.

    Resume with Command(resume={"approve": True|False}). Tests patch this function.
    """
    decision = interrupt(request)
    return bool(decision.get("approve")) if isinstance(decision, dict) else bool(decision)


def _order_total(order: dict) -> float:
    return round(sum(_DB["products"][p]["price"] * q for p, q in order["items"].items()), 2)


@tool
def search_products(query: str = "") -> list[dict]:
    """Search products by name substring (empty query lists all). Returns id, name, price, stock."""
    q = query.lower()
    return [
        {"id": pid, **p} for pid, p in _DB["products"].items() if q in p["name"].lower()
    ]


@tool
def low_stock_report() -> list[dict]:
    """List products whose stock is at or below their reorder threshold."""
    return [
        {"id": pid, **p}
        for pid, p in _DB["products"].items()
        if p["stock"] <= p["reorder_at"]
    ]


@tool
def adjust_stock(product_id: str, delta: int) -> str:
    """Add (positive) or remove (negative) units of stock for a product."""
    args = {"product_id": product_id, "delta": delta}
    p = _DB["products"].get(product_id)
    if not p:
        msg = f"Unknown product {product_id}"
        log_action("adjust_stock", args, msg, "rejected")
        return msg
    if p["stock"] + delta < 0:
        msg = f"Rejected: stock would go negative (current {p['stock']})"
        log_action("adjust_stock", args, msg, "rejected", before=p["stock"])
        return msg
    before = p["stock"]
    p["stock"] += delta
    msg = f"{p['name']} stock is now {p['stock']}"
    log_action("adjust_stock", args, msg, "applied", before, p["stock"])
    return msg


@tool
def set_price(product_id: str, new_price: float) -> str:
    """Set a product price. Changes above 20% pause for owner approval automatically."""
    args = {"product_id": product_id, "new_price": new_price}
    p = _DB["products"].get(product_id)
    if not p or new_price <= 0:
        msg = "Unknown product or invalid price"
        log_action("set_price", args, msg, "rejected")
        return msg
    old = p["price"]
    approved_by = None
    if abs(new_price - old) / old > PRICE_CHANGE_LIMIT:
        if not _confirm({"action": "set_price", "product": p["name"], "old": old, "new": new_price,
                         "reason": f"price change exceeds {PRICE_CHANGE_LIMIT:.0%}"}):
            msg = "Cancelled by owner"
            log_action("set_price", args, msg, "declined", before=old)
            return msg
        approved_by = "owner"
    p["price"] = new_price
    msg = f"{p['name']} price changed {old} -> {new_price}"
    log_action("set_price", args, msg, "applied", old, new_price, approved_by)
    return msg


@tool
def list_orders(status: str = "") -> list[dict]:
    """List orders, optionally filtered by status (pending/shipped/delivered/cancelled)."""
    return [
        {"id": oid, **o, "total": _order_total(o)}
        for oid, o in _DB["orders"].items()
        if not status or o["status"] == status
    ]


@tool
def update_order_status(order_id: str, status: str) -> str:
    """Change an order's status. Shipping takes the items out of stock (refused if there is
    not enough). Cancelling pauses for owner approval automatically."""
    args = {"order_id": order_id, "status": status}
    o = _DB["orders"].get(order_id)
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
        if not _confirm({"action": "cancel_order", "order": order_id, "total": _order_total(o)}):
            msg = "Cancelled by owner"
            log_action("update_order_status", args, msg, "declined", before=before)
            return msg
        approved_by = "owner"
    # Business rule: the first time an order leaves "pending" for shipped/delivered,
    # the goods physically leave the shelf, so stock goes down.
    if before == "pending" and status in {"shipped", "delivered"}:
        short = [pid for pid, qty in o["items"].items() if _DB["products"][pid]["stock"] < qty]
        if short:
            msg = f"Rejected: not enough stock to ship {order_id} (short on {', '.join(short)})"
            log_action("update_order_status", args, msg, "rejected", before=before)
            return msg
        for pid, qty in o["items"].items():
            _DB["products"][pid]["stock"] -= qty
    o["status"] = status
    msg = f"Order {order_id} is now {status}"
    log_action("update_order_status", args, msg, "applied", before, status, approved_by)
    return msg


@tool
def get_customer(customer_id: str) -> dict | str:
    """Fetch a customer and their order ids."""
    c = _DB["customers"].get(customer_id)
    if not c:
        return f"Unknown customer {customer_id}"
    orders = [oid for oid, o in _DB["orders"].items() if o["customer"] == customer_id]
    return {"id": customer_id, **c, "orders": orders}


@tool
def sales_summary() -> dict:
    """Revenue (excluding cancelled orders) and order counts per status."""
    counts: dict[str, int] = {}
    revenue = 0.0
    for o in _DB["orders"].values():
        counts[o["status"]] = counts.get(o["status"], 0) + 1
        if o["status"] != "cancelled":
            revenue += _order_total(o)
    return {"revenue": round(revenue, 2), "orders_by_status": counts}


READ_TOOLS = [search_products, low_stock_report, list_orders, get_customer, sales_summary]
WRITE_TOOLS = [adjust_stock, set_price, update_order_status]
