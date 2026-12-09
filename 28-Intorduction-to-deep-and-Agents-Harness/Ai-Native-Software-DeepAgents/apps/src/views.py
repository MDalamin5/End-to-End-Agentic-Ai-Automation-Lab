"""What the web pages show: the shop's rows shaped for cards, always read fresh from the database.

Analogy: a shop window. The window is rebuilt from the shelves every time you look, so a card
can never show an old price or a stale stock count.
"""
from .tools import db
from .tools.store import list_orders

_BY_NUMBER = "CAST(SUBSTR(id, 2) AS INTEGER)"  # P2 before P10 (plain text sorting would put P10 first)


def _pick(rows: list[dict], ids: list[str] | None) -> list[dict]:
    """All rows, or just the wanted ones in the order they were asked for."""
    if ids is None:
        return rows
    by_id = {r["id"]: r for r in rows}
    return [by_id[i] for i in ids if i in by_id]


def products(ids: list[str] | None = None) -> list[dict]:
    return _pick(db.query(f"SELECT * FROM products ORDER BY {_BY_NUMBER}"), ids)


def product(product_id: str) -> dict | None:
    rows = products([product_id])
    return rows[0] if rows else None


def customers(ids: list[str] | None = None) -> list[dict]:
    rows = db.query(
        "SELECT c.id, c.name, c.email, COUNT(o.id) AS orders FROM customers c "
        "LEFT JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY CAST(SUBSTR(c.id, 2) AS INTEGER)")
    return _pick(rows, ids)


def orders(ids: list[str] | None = None) -> list[dict]:
    names = {p["id"]: p["name"] for p in products()}
    customer_names = {c["id"]: c["name"] for c in customers()}
    rows = []
    for o in list_orders.invoke({}):  # same numbers the agent sees; we add what a card shows
        lines = [{"product_id": pid, "name": names.get(pid, pid), "qty": qty} for pid, qty in o["items"].items()]
        rows.append({**o, "customer_name": customer_names.get(o["customer"], o["customer"]), "lines": lines})
    return _pick(rows, ids)


CARD_KINDS = {"products": products, "orders": orders, "customers": customers}


def cards(kind: str, ids: list[str]) -> list[dict]:
    return CARD_KINDS[kind](ids)
