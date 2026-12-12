"""The shop's database: one SQLite file.

Analogy: this is the filing cabinet. The tools in store.py are the staff who open
drawers (queries) and change papers (writes). Nobody else touches the cabinet.

The file is created and filled with sample data the first time it is used.
"""
import os
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "store.db"


def _path() -> Path:
    return Path(os.getenv("STORE_DB_PATH", DEFAULT_PATH))


SCHEMA = """
CREATE TABLE products    (id TEXT PRIMARY KEY, name TEXT, price REAL, stock INTEGER, reorder_at INTEGER, category TEXT, description TEXT, compare_at REAL);
CREATE TABLE customers   (id TEXT PRIMARY KEY, name TEXT, email TEXT);
CREATE TABLE orders      (id TEXT PRIMARY KEY, customer_id TEXT, status TEXT);
CREATE TABLE order_items (order_id TEXT, product_id TEXT, qty INTEGER);
"""

# A shopper's basket. One row per (conversation, product). Kept apart from orders until checkout.
CARTS_TABLE = "CREATE TABLE IF NOT EXISTS carts (thread_id TEXT, product_id TEXT, qty INTEGER, PRIMARY KEY (thread_id, product_id))"
# What shoppers wrote about a product, and where an online order is going. Both are created in place
# for older store.db files (see _upgrade), so no one has to delete their database.
REVIEWS_TABLE = "CREATE TABLE IF NOT EXISTS reviews (product_id TEXT, author TEXT, stars INTEGER, title TEXT, body TEXT)"
SHIPMENTS_TABLE = "CREATE TABLE IF NOT EXISTS shipments (order_id TEXT PRIMARY KEY, name TEXT, email TEXT, address TEXT)"
# Shopper notes: what the Shop Assistant has learned about ONE shopper in ONE conversation.
# kind is need, budget, like, skip or note. One row per fact, like lines in a small notebook.
NOTES_TABLE = "CREATE TABLE IF NOT EXISTS shopper_notes (thread_id TEXT, kind TEXT, value TEXT)"

# Product tags: a few plain words per product, so the assistant can find "something quiet" or
# "a gift" with plain SQL. Kept apart from the rows above so the seed tuples stay the same shape;
# _upgrade writes them into the `tags` column for new and old databases alike.
TAGS = {
    "P1": "wireless, quiet, budget, desk",
    "P2": "typing, desk, premium, loud",
    "P3": "laptop, ports, travel",
    "P4": "screen, work, sharp",
    "P5": "wireless, quiet, music, travel, gift, premium",
    "P6": "music, wireless, portable, gift, budget",
    "P7": "calls, work, video",
    "P8": "laptop, desk, ergonomic, budget",
    "P9": "ergonomic, comfort, work, premium",
    "P10": "desk, light, budget, gift",
    "P11": "storage, travel, fast, gift",
    "P12": "screen, gaming, premium, wide",
}

# The specs table on a product page: (label, value) rows, read straight from here like a printed
# spec sheet in the box. Plain data, not a table in the database: nothing in the shop changes it.
SPECS = {
    "P1": [("Connection", "2.4 GHz USB receiver"), ("Battery", "About 12 months (1 x AA)"), ("Buttons", "3, quiet click"), ("Weight", "85 g")],
    "P2": [("Layout", "Full-size, 104 keys"), ("Switches", "Tactile mechanical"), ("Backlight", "White"), ("Frame", "Metal plate")],
    "P3": [("Ports", "7: HDMI, 3 x USB-A, SD, microSD, USB-C"), ("Charging", "100 W pass-through"), ("Video", "4K at 30 Hz"), ("Weight", "60 g")],
    "P4": [("Size", "27 inch"), ("Resolution", "2560 x 1440"), ("Panel", "IPS"), ("Stand", "Tilt, height, swivel")],
    "P5": [("Type", "Over-ear, Bluetooth 5.3"), ("Battery", "30 hours"), ("Noise cancelling", "Active"), ("Weight", "250 g")],
    "P6": [("Battery", "12 hours"), ("Water resistance", "IPX7"), ("Size", "Fits in a pocket"), ("Weight", "300 g")],
    "P7": [("Resolution", "1080p at 30 fps"), ("Focus", "Auto"), ("Microphone", "Built-in, stereo"), ("Mount", "Clip or tripod")],
    "P8": [("Material", "Aluminium"), ("Fits", "Laptops 10 to 17 inch"), ("Heights", "6 levels"), ("Folded", "Flat, 2 cm")],
    "P9": [("Back", "Breathable mesh"), ("Support", "Adjustable lumbar"), ("Arms", "3D adjustable"), ("Max load", "120 kg")],
    "P10": [("Light", "LED, 3 colour temperatures"), ("Dimmer", "Touch, stepless"), ("Power", "USB-C, 8 W"), ("Height", "40 cm")],
    "P11": [("Capacity", "1 TB"), ("Read speed", "Up to 1000 MB/s"), ("Connection", "USB-C 3.2"), ("Weight", "45 g")],
    "P12": [("Size", "34 inch, curved"), ("Resolution", "3440 x 1440"), ("Refresh rate", "144 Hz"), ("Panel", "VA")],
}

# Product pictures are drawings in storefront/img/<id>.svg, served at /static/img/<id>.svg.
# A product without one (say, a new one the owner just added) gets None, and the page draws
# its coloured initials instead.
IMG_DIR = Path(__file__).resolve().parents[3] / "storefront" / "img"


def image_url(product_id: str) -> str | None:
    return f"/static/img/{product_id}.svg" if (IMG_DIR / f"{product_id}.svg").exists() else None


SAMPLE = {
    "products": [
        ("P1", "Wireless Mouse", 19.99, 42, 10, "Accessories", "A comfortable 2.4 GHz wireless mouse with a quiet click and a battery that lasts about a year.", None),
        ("P2", "Mechanical Keyboard", 79.0, 6, 10, "Accessories", "Full-size keyboard with tactile mechanical switches, a sturdy metal plate and white backlight.", None),
        ("P3", "USB-C Hub", 34.5, 0, 5, "Accessories", "Seven ports in one slim hub: HDMI, USB-A, SD card reader and 100 W pass-through charging.", None),
        ("P4", "27in Monitor", 249.0, 12, 4, "Displays", "27 inch 1440p IPS monitor with thin bezels and an adjustable stand. Sharp and easy on the eyes.", None),
    ],
    "customers": [
        ("C1", "Rafi Ahmed", "rafi@example.com"),
        ("C2", "Nusrat Jahan", "nusrat@example.com"),
    ],
    "orders": [("O1001", "C1", "pending"), ("O1002", "C2", "shipped"), ("O1003", "C1", "pending")],
    "order_items": [("O1001", "P1", 2), ("O1001", "P4", 1), ("O1002", "P2", 1), ("O1003", "P3", 3)],
}


# Extra rows for the Owner Console, so the cards look like a real shop. They are ADDED to
# SAMPLE (the first rows never change). Tests and evals use the small SAMPLE only, because
# their expected numbers (low-stock list, revenue...) depend on it.
DEMO = {
    "products": [
        ("P5", "Noise-Cancelling Headphones", 129.0, 18, 5, "Audio", "Over-ear Bluetooth headphones with active noise cancelling and 30 hours of playback.", 159.0),
        ("P6", "Bluetooth Speaker", 45.0, 3, 8, "Audio", "Pocket-size water-resistant speaker with surprisingly deep sound and 12 hours of music.", 59.0),
        ("P7", "1080p Webcam", 59.0, 0, 6, "Video", "Full HD webcam with autofocus and a built-in microphone, ready for calls in seconds.", None),
        ("P8", "Laptop Stand", 29.5, 25, 8, "Accessories", "Foldable aluminium stand that lifts your laptop to eye level and keeps it cool.", 39.0),
        ("P9", "Ergonomic Chair", 189.0, 7, 3, "Furniture", "Breathable mesh chair with lumbar support and adjustable arms for long working days.", None),
        ("P10", "Desk Lamp", 24.0, 2, 6, "Furniture", "Slim LED desk lamp with three colour temperatures and a touch dimmer.", None),
        ("P11", "Portable SSD 1TB", 99.0, 30, 10, "Storage", "Pocket-size 1 TB solid state drive with read speeds up to 1000 MB/s.", 129.0),
        ("P12", "34in Ultrawide Monitor", 449.0, 4, 4, "Displays", "34 inch curved ultrawide display that replaces two screens and makes games feel wider.", None),
    ],
    "customers": [
        ("C3", "Tania Akter", "tania@example.com"),
        ("C4", "Imran Hossain", "imran@example.com"),
        ("C5", "Sadia Rahman", "sadia@example.com"),
        ("C6", "Karim Uddin", "karim@example.com"),
    ],
    "orders": [
        ("O1004", "C3", "pending"), ("O1005", "C4", "shipped"), ("O1006", "C5", "delivered"),
        ("O1007", "C6", "delivered"), ("O1008", "C3", "cancelled"), ("O1009", "C4", "pending"),
        ("O1010", "C5", "shipped"),
    ],
    # (product_id, author, stars, title, body): only the demo has reviews, so the plain seed shows "no reviews yet"
    "reviews": [
        ("P5", "Maya R.", 5, "Worth every penny", "The noise cancelling is superb on my commute and the battery really lasts a week."),
        ("P5", "Jon T.", 4, "Great sound, a bit snug", "Sound is warm and clear. The ear cups are a little tight after two hours."),
        ("P5", "Priya S.", 5, "Better than my old pair", "Comfortable, light and the call quality is excellent."),
        ("P6", "Omar K.", 4, "Loud for its size", "Surprisingly deep bass for something that fits in a bag."),
        ("P6", "Lena W.", 3, "Good, not great", "Sound is fine. Pairing took a couple of tries."),
        ("P8", "Sam D.", 5, "Fixed my neck pain", "Sturdy, folds flat, and my laptop runs cooler."),
        ("P8", "Aisha B.", 4, "Simple and solid", "Does exactly what it says. Rubber feet could be grippier."),
        ("P9", "Chris H.", 5, "Back pain gone", "Eight hours a day and I finally feel fine. Assembly took 20 minutes."),
        ("P9", "Nora V.", 4, "Very comfortable", "Mesh stays cool. Armrests wobble slightly."),
        ("P10", "Ben L.", 5, "Lovely warm light", "The dimmer is smooth and the three colour modes are actually useful."),
        ("P10", "Zoe M.", 4, "Nice little lamp", "Compact and bright enough for reading."),
        ("P11", "Ravi P.", 5, "Fast and tiny", "Copied a 40 GB project in under a minute."),
        ("P11", "Elena G.", 5, "Great backup drive", "Works on my laptop and phone without fuss."),
        ("P12", "Tom A.", 5, "Game changer", "Replaced two monitors. The curve takes a day to get used to, then it is perfect."),
        ("P12", "Hana Y.", 4, "Beautiful screen", "Colours are great. The stand is wobbly on a thin desk."),
        ("P4", "Dev N.", 4, "Sharp and reliable", "Crisp text and good colours for the price."),
        ("P4", "Mia C.", 5, "Perfect for work", "Thin bezels and the stand adjusts every way I need."),
        ("P2", "Leo F.", 5, "Typing joy", "Tactile and satisfying. The metal plate feels premium."),
        ("P2", "Ida J.", 4, "Loud but lovely", "Great switches. Clicky, so maybe not for a shared office."),
        ("P1", "Ken O.", 4, "Does the job", "Comfortable and quiet. Battery has lasted months."),
        ("P7", "Rita Q.", 4, "Clear picture", "Good in low light. Wish it had a privacy shutter."),
    ],
    "order_items": [
        ("O1004", "P5", 1), ("O1004", "P8", 2), ("O1005", "P11", 1), ("O1006", "P9", 1),
        ("O1007", "P1", 3), ("O1007", "P10", 1), ("O1008", "P12", 1), ("O1009", "P6", 2),
        ("O1009", "P7", 1), ("O1010", "P4", 2),
    ],
}


def _use_demo() -> bool:
    """Demo rows are on for the real console, off when STORE_DB_PATH points at a test/eval file.
    STORE_DEMO_DATA=1 or 0 overrides either way."""
    default = "0" if os.getenv("STORE_DB_PATH") else "1"
    return os.getenv("STORE_DEMO_DATA", default) == "1"


_upgraded: set[str] = set()   # databases already brought up to date in this run, so we do it once, not on every query
# The model may call two tools at once, and they run in two threads. The lock makes the second one
# wait until the first has finished building, like one key to the stockroom: one person at a time.
_build_lock = threading.Lock()


def _upgrade(conn: sqlite3.Connection, path: str) -> None:
    """Bring an older store.db up to date without deleting it: add new columns and tables."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(products)")}
    with conn:
        for column in ("category", "description"):
            if column not in columns:
                conn.execute(f"ALTER TABLE products ADD COLUMN {column} TEXT")
        if "tags" not in columns:
            conn.execute("ALTER TABLE products ADD COLUMN tags TEXT")
            for pid, tags in TAGS.items():
                conn.execute("UPDATE products SET tags = ? WHERE id = ?", (tags, pid))
        if "compare_at" not in columns:
            conn.execute("ALTER TABLE products ADD COLUMN compare_at REAL")
            for r in SAMPLE["products"] + DEMO["products"]:   # first upgrade only: sale prices
                conn.execute("UPDATE products SET compare_at = ? WHERE id = ?", (r[7], r[0]))
        for r in SAMPLE["products"] + DEMO["products"]:
            conn.execute("UPDATE products SET category = COALESCE(category, ?), description = COALESCE(description, ?) WHERE id = ?",
                         (r[5], r[6], r[0]))
        for table in (CARTS_TABLE, REVIEWS_TABLE, SHIPMENTS_TABLE, NOTES_TABLE):
            conn.execute(table)
        if _use_demo() and not conn.execute("SELECT 1 FROM reviews").fetchone():
            conn.executemany("INSERT INTO reviews VALUES (?, ?, ?, ?, ?)", DEMO["reviews"])
    _upgraded.add(path)   # only now: a database is "done" once every table really exists


def connect() -> sqlite3.Connection:
    """Open the database file; build and fill the tables if they are not there yet."""
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row  # rows behave like dicts
    if str(path) in _upgraded:   # the usual case: already built and upgraded, no lock needed
        return conn
    with _build_lock:
        _build(conn, str(path))
    return conn


def _build(conn: sqlite3.Connection, path: str) -> None:
    """First use of a database file in this run: create and fill it if empty, then upgrade it."""
    if path in _upgraded:   # another thread finished it while we waited for the lock
        return
    has_tables = conn.execute("SELECT 1 FROM sqlite_master WHERE name='products'").fetchone()
    if not has_tables:
        with conn:
            conn.executescript(SCHEMA)
            for table, rows in SAMPLE.items():
                rows = rows + (DEMO[table] if _use_demo() else [])
                marks = ",".join("?" * len(rows[0]))
                conn.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
    _upgrade(conn, path)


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
    _upgraded.discard(str(_path()))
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
