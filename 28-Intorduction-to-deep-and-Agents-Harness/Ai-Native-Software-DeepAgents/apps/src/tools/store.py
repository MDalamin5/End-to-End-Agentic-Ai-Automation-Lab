"""In-memory store backend + LangChain tools. Swap `_DB` for a real DB/API later."""
from langchain_core.tools import tool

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
    p = _DB["products"].get(product_id)
    if not p:
        return f"Unknown product {product_id}"
    if p["stock"] + delta < 0:
        return f"Rejected: stock would go negative (current {p['stock']})"
    p["stock"] += delta
    return f"{p['name']} stock is now {p['stock']}"


@tool
def set_price(product_id: str, new_price: float) -> str:
    """Set a product price. Confirm with the owner first if the change exceeds 20%."""
    p = _DB["products"].get(product_id)
    if not p or new_price <= 0:
        return "Unknown product or invalid price"
    old, p["price"] = p["price"], new_price
    return f"{p['name']} price changed {old} -> {new_price}"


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
    """Change an order's status. Cancelling is destructive: confirm with the owner first."""
    o = _DB["orders"].get(order_id)
    if not o:
        return f"Unknown order {order_id}"
    if status not in ORDER_STATUSES:
        return f"Invalid status; use one of {sorted(ORDER_STATUSES)}"
    o["status"] = status
    return f"Order {order_id} is now {status}"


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
