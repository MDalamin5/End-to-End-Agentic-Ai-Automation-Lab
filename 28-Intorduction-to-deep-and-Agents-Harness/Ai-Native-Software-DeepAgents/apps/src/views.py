"""What the web pages show: the shop's rows shaped for cards, always read fresh from the database.

Analogy: a shop window. The window is rebuilt from the shelves every time you look, so a card
can never show an old price or a stale stock count.
"""
from datetime import date, timedelta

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
    """Products with their star rating (the average of the reviews, or None if there are none)."""
    rows = db.query(
        "SELECT p.*, ROUND(AVG(r.stars), 1) AS rating, COUNT(r.stars) AS rating_count "
        "FROM products p LEFT JOIN reviews r ON r.product_id = p.id GROUP BY p.id "
        f"ORDER BY {_BY_NUMBER.replace('id', 'p.id')}")
    for r in rows:
        r["image"] = db.image_url(r["id"])
    return _pick(rows, ids)


def product(product_id: str) -> dict | None:
    rows = products([product_id])
    return rows[0] if rows else None


def arrives_by(today: date) -> str:
    """When an order placed today arrives: 3 working days later, weekends skipped. "Wed 16 Dec".
    Like a courier: it packs on the next working day and drives for two more, but never on a weekend."""
    day, left = today, 3
    while left:
        day += timedelta(days=1)
        if day.weekday() < 5:   # Monday=0 ... Friday=4
            left -= 1
    return f"{day:%a} {day.day} {day:%b}"   # day.day, not %-d: that flag does not exist on Windows


def product_page(product_id: str) -> dict | None:
    """Everything the product page shows: the product, its reviews and a few related products."""
    found = product(product_id)
    if not found:
        return None
    reviews = db.query("SELECT author, stars, title, body FROM reviews WHERE product_id = ? ORDER BY rowid DESC", (product_id,))
    # "You might also like": like a shop assistant pointing along the shelf. Same category first,
    # then the rest of the shop, so a category with one product still gets a full row.
    # Within each group: things you can buy first, then the best rated.
    others = [p for p in products() if p["id"] != product_id]
    others.sort(key=lambda p: (p["category"] != found["category"], p["stock"] == 0, -(p["rating"] or 0)))
    # The "5 stars: 2, 4 stars: 1 ..." bars above the reviews. Every star level is listed, even at 0,
    # so the page always draws five bars.
    stars = {str(n): sum(r["stars"] == n for r in reviews) for n in (5, 4, 3, 2, 1)}
    return {**found, "reviews": reviews, "stars": stars, "related": others[:4],
            "specs": [list(row) for row in db.SPECS.get(product_id, [])],
            "arrives_by": arrives_by(date.today()) if found["stock"] > 0 else None}


SORTS = {
    "price_asc": lambda p: p["price"],
    "price_desc": lambda p: -p["price"],
    "name": lambda p: p["name"].lower(),
    "rating": lambda p: -(p["rating"] or 0),
}


def catalogue(category: str = "", q: str = "", sort: str = "") -> dict:
    """The browse page: products filtered by category and search words, sorted, plus the category list.
    The category list always counts ALL products, so the filter chips do not shrink while you filter."""
    every = products()
    counts: dict[str, int] = {}
    for p in every:
        p["category"] = p["category"] or "Other"   # an old row without a category still gets browsed
        p["description"] = p["description"] or ""
        counts[p["category"]] = counts.get(p["category"], 0) + 1
    words = q.lower().split()
    found = [p for p in every
             if (not category or p["category"] == category)
             and all(w in f"{p['name']} {p['category']} {p['description']}".lower() for w in words)]
    if sort in SORTS:
        found.sort(key=SORTS[sort])  # stable: ties keep the id order
    return {"products": found, "categories": [{"name": n, "count": counts[n]} for n in sorted(counts)]}


def customers(ids: list[str] | None = None) -> list[dict]:
    rows = db.query(
        "SELECT c.id, c.name, c.email, COUNT(o.id) AS orders FROM customers c "
        "LEFT JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY CAST(SUBSTR(c.id, 2) AS INTEGER)")
    return _pick(rows, ids)


def orders(ids: list[str] | None = None) -> list[dict]:
    names = {p["id"]: p["name"] for p in products()}
    customer_names = {c["id"]: c["name"] for c in customers()}
    ship_to = {r["order_id"]: r["address"] for r in db.query("SELECT order_id, address FROM shipments")}
    rows = []
    for o in list_orders.invoke({}):  # same numbers the agent sees; we add what a card shows
        lines = [{"product_id": pid, "name": names.get(pid, pid), "qty": qty} for pid, qty in o["items"].items()]
        rows.append({**o, "customer_name": customer_names.get(o["customer"], o["customer"]),
                     "lines": lines, "ship_to": ship_to.get(o["id"])})
    return _pick(rows, ids)


CARD_KINDS = {"products": products, "orders": orders, "customers": customers}


def cards(kind: str, ids: list[str]) -> list[dict]:
    return CARD_KINDS[kind](ids)
