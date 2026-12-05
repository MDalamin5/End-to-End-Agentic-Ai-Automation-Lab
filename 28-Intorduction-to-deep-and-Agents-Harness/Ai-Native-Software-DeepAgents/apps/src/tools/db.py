"""The shop's database: one SQLite file.

Analogy: this is the filing cabinet. The tools in store.py are the staff who open
drawers (queries) and change papers (writes). Nobody else touches the cabinet.

The file is created and filled with sample data the first time it is used.
"""
import os
import sqlite3
from contextlib import closing
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "store.db"


def _path() -> Path:
    return Path(os.getenv("STORE_DB_PATH", DEFAULT_PATH))


SCHEMA = """
CREATE TABLE products    (id TEXT PRIMARY KEY, name TEXT, price REAL, stock INTEGER, reorder_at INTEGER);
CREATE TABLE customers   (id TEXT PRIMARY KEY, name TEXT, email TEXT);
CREATE TABLE orders      (id TEXT PRIMARY KEY, customer_id TEXT, status TEXT);
CREATE TABLE order_items (order_id TEXT, product_id TEXT, qty INTEGER);
"""

SAMPLE = {
    "products": [
        ("P1", "Wireless Mouse", 19.99, 42, 10),
        ("P2", "Mechanical Keyboard", 79.0, 6, 10),
        ("P3", "USB-C Hub", 34.5, 0, 5),
        ("P4", "27in Monitor", 249.0, 12, 4),
    ],
    "customers": [
        ("C1", "Rafi Ahmed", "rafi@example.com"),
        ("C2", "Nusrat Jahan", "nusrat@example.com"),
    ],
    "orders": [("O1001", "C1", "pending"), ("O1002", "C2", "shipped"), ("O1003", "C1", "pending")],
    "order_items": [("O1001", "P1", 2), ("O1001", "P4", 1), ("O1002", "P2", 1), ("O1003", "P3", 3)],
}


def connect() -> sqlite3.Connection:
    """Open the database file; build and fill the tables if they are not there yet."""
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row  # rows behave like dicts
    has_tables = conn.execute("SELECT 1 FROM sqlite_master WHERE name='products'").fetchone()
    if not has_tables:
        with conn:
            conn.executescript(SCHEMA)
            for table, rows in SAMPLE.items():
                marks = ",".join("?" * len(rows[0]))
                conn.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
    return conn


def query(sql: str, params: tuple = ()) -> list[dict]:
    """Read: run a SELECT and return the rows as dicts."""
    with closing(connect()) as conn:
        return [dict(row) for row in conn.execute(sql, params)]


def execute_all(statements: list[tuple[str, tuple]]) -> None:
    """Write: run several statements as ONE transaction (all happen, or none do)."""
    with closing(connect()) as conn, conn:  # `with conn` = commit on success, undo on error
        for sql, params in statements:
            conn.execute(sql, params)


def execute(sql: str, params: tuple = ()) -> None:
    execute_all([(sql, params)])


def reset() -> None:
    """Throw the file away; the next use rebuilds it from SAMPLE. Used by tests and evals."""
    _path().unlink(missing_ok=True)


def snapshot() -> dict:
    """Whole database as plain dicts (for tests and evals to compare before/after)."""
    items: dict[str, dict] = {}
    for r in query("SELECT * FROM order_items"):
        items.setdefault(r["order_id"], {})[r["product_id"]] = r["qty"]
    return {
        "products": {r["id"]: {k: v for k, v in r.items() if k != "id"} for r in query("SELECT * FROM products")},
        "customers": {r["id"]: {k: v for k, v in r.items() if k != "id"} for r in query("SELECT * FROM customers")},
        "orders": {r["id"]: {"customer": r["customer_id"], "items": items.get(r["id"], {}), "status": r["status"]}
                   for r in query("SELECT * FROM orders")},
    }
