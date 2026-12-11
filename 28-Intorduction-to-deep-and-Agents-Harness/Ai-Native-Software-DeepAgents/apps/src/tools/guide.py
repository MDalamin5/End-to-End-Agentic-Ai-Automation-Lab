"""Guided shopping: the tools that let the Shop Assistant (Mira) act like a good sales person.

A "human-like" assistant is mostly three small things:
  1. a persona prompt  (how to talk)        -> SHOPPER_PROMPT in prompts/systemPrompt.py
  2. a memory          (shopper notes)      -> note_preference + the shopper_notes table
  3. UI events         (quick replies, pick cards) -> ask_quick and show_picks

The hard rules sit HERE, in plain Python, not in the prompt: at most 3 picks, never a product the
shopper said no to, never out of stock, never above their budget. The model only decides what to
ask and how to say it. Analogy: the sales person may chat freely, but the shelf they pick from has
already been filtered by the shop manager.
"""
import re

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from . import cart as cart_store
from . import db

MAX_PICKS = 3                                        # choice overload: never show more than 3
KINDS = {"need", "budget", "like", "skip", "note"}   # what may go in the notebook
EXITS = ("just browsing", "just looking", "show me everything")   # every quick reply set has a way out
EXIT_CHIP = "Just browsing"


def _thread(config: RunnableConfig) -> str:
    return config["configurable"]["thread_id"]


def _tags(product: dict) -> set[str]:
    return {t.strip().lower() for t in (product.get("tags") or "").split(",") if t.strip()}


# ---------- the notebook (plain functions, used by the tools AND by the web page) ----------

def notes(thread_id: str) -> dict:
    """Everything noted about this shopper, grouped by kind. The newest budget wins."""
    rows = db.query("SELECT kind, value FROM shopper_notes WHERE thread_id = ? ORDER BY rowid", (thread_id,))
    grouped = {kind: [r["value"] for r in rows if r["kind"] == kind] for kind in KINDS}
    budgets = grouped.pop("budget")
    return {**grouped, "budget": float(budgets[-1]) if budgets else None}


def _products() -> list[dict]:
    """Every product with its star rating (same numbers as the product cards)."""
    from ..views import products   # imported here: views imports tools, so a top-level import would loop
    return products()


# ---------- the tools ----------

@tool
def note_preference(kind: str, value: str, config: RunnableConfig) -> str:
    """Write one fact about the shopper in your notebook. Call it on EVERY signal:
    kind="like" or "skip" with a product id (e.g. "P5"); kind="budget" with a number (e.g. "50");
    kind="need" with what they want in their own words (e.g. "gift for my dad"); kind="note" for anything else
    (e.g. "P6 too expensive")."""
    kind, value = kind.strip().lower(), value.strip()
    if kind not in KINDS:
        return f"Unknown kind {kind!r}; use one of {sorted(KINDS)}."
    if kind in {"like", "skip"}:
        value = value.upper()
        if not db.query("SELECT 1 FROM products WHERE id = ?", (value,)):
            return f"Unknown product {value}."
    if kind == "budget":
        number = re.search(r"\d+(?:\.\d+)?", value.replace(",", ""))
        if not number:
            return "A budget must be a number, e.g. 50."
        value = number.group()
    db.execute("INSERT INTO shopper_notes VALUES (?, ?, ?)", (_thread(config), kind, value))
    return f"Noted: {kind} = {value}."


@tool
def suggest_products(config: RunnableConfig, category: str = "", tags: list[str] | None = None,
                     max_price: float | None = None, near_product: str = "",
                     different_category: bool = False) -> list[dict]:
    """Find at most 3 products to suggest. The rules are built in: only in stock, never one the shopper
    skipped, liked already or has in the cart, never above their noted budget.
    - category: stay in one category (e.g. "Audio").
    - tags: words that matter to the shopper (e.g. ["quiet", "gift"]); best matches come first.
    - near_product: an id they liked; returns close variations in the same category (price and tags).
    - different_category=True: only categories they have not liked or skipped yet (use after 2 skips).
    With no category or near_product, the picks come from different categories (good for explorers)."""
    thread = _thread(config)
    mine = notes(thread)
    every = {p["id"]: p for p in _products()}
    near = every.get(near_product.strip().upper()) if near_product else None

    limit = mine["budget"]   # the stored budget always holds; max_price can only narrow it
    if max_price is not None:
        limit = max_price if limit is None else min(limit, max_price)
    hide = set(mine["skip"]) | set(mine["like"]) | {l["product_id"] for l in cart_store.get(thread)["lines"]}
    seen_categories = {every[i]["category"] for i in mine["skip"] + mine["like"] if i in every}
    if near:
        category = near["category"]
        hide.add(near["id"])
    wanted = {t.strip().lower() for t in (tags or [])} | (_tags(near) if near else set())

    found = [p for p in every.values()
             if p["stock"] > 0 and p["id"] not in hide
             and (limit is None or p["price"] <= limit)
             and (not category or p["category"].lower() == category.strip().lower())
             and not (different_category and p["category"] in seen_categories)]

    def rank(p):   # best tag match first, then closest price to the liked product, then best rated
        closeness = abs(p["price"] - near["price"]) if near else 0
        return (-len(_tags(p) & wanted), closeness, -(p["rating"] or 0), int(p["id"][1:]))
    found.sort(key=rank)

    if not category:   # no direction yet: one per category, so the shopper sees range, not 3 of a kind
        spread, used = [], set()
        for p in found:
            if p["category"] not in used:
                spread.append(p); used.add(p["category"])
        found = spread
    return [{k: p[k] for k in ("id", "name", "price", "category", "tags", "stock", "rating")} for p in found[:MAX_PICKS]]


@tool(response_format="content_and_artifact")
def show_picks(product_ids: list[str], config: RunnableConfig):
    """Show a Pick set: at most 3 Pick cards, each with Like / Not for me / Tell me more buttons.
    Use this (not show_products) when suggesting things. Then add ONE short sentence."""
    if len(product_ids) > MAX_PICKS:
        return f"Refused: show at most {MAX_PICKS} picks at a time (you sent {len(product_ids)}).", None
    skipped = set(notes(_thread(config))["skip"])
    ids = [i.strip().upper() for i in product_ids]
    shown = [i for i in ids if i not in skipped]          # a "no" is respected: never shown again
    dropped = [i for i in ids if i in skipped]
    text = f"Showed {len(shown)} pick card(s)."
    if dropped:
        text += f" Left out {', '.join(dropped)}: the shopper said Not for me."
    return text, ({"kind": "products", "ids": shown, "style": "pick"} if shown else None)


@tool(response_format="content_and_artifact")
def ask_quick(question: str, options: list[str]):
    """Ask ONE short question with 2 to 5 Quick reply buttons (short answers the shopper can tap).
    A way out ("Just browsing") is added for you if it is missing."""
    options = [o.strip() for o in options if o.strip()]
    if not 2 <= len(options) <= 5:
        return "Refused: give between 2 and 5 options.", None
    if not any(o.lower() in EXITS for o in options):
        options.append(EXIT_CHIP)
    return f"Asked: {question}", {"kind": "quick", "question": question, "options": options}


@tool
def compare_products(product_ids: list[str]) -> list[dict] | str:
    """Facts for comparing 2 or 3 products side by side: name, price, stock, tags, average stars and the
    lowest-rated review line (an honest downside). Name the ONE difference that matters to this shopper."""
    ids = [i.strip().upper() for i in product_ids]
    if not 2 <= len(ids) <= 3:
        return "Please compare 2 or 3 products."
    every = {p["id"]: p for p in _products()}
    rows = []
    for pid in ids:
        if pid not in every:
            return f"Unknown product {pid}."
        p = every[pid]
        low = db.query("SELECT title, body FROM reviews WHERE product_id = ? ORDER BY stars, rowid LIMIT 1", (pid,))
        rows.append({"id": pid, "name": p["name"], "price": p["price"], "stock": p["stock"], "tags": p["tags"],
                     "rating": p["rating"], "low_review": f"{low[0]['title']}: {low[0]['body']}" if low else None})
    return rows


GUIDE_TOOLS = [note_preference, suggest_products, show_picks, ask_quick, compare_products]
