"""Guided shopping (specs/11-guided-shopping.md): Mira's memory, her picking rules and her UI events.

The hard rules (at most 3, never a skipped product, never out of stock, never above the budget)
live in code, so they are tested here with no model at all.
"""
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage

from src.server import create_app
from src.tools import cart as cart_store
from src.tools import db
from src.tools.guide import ask_quick, compare_products, note_preference, show_picks, suggest_products

from test_shop import FakeAgent, events   # the same scripted fake agent as the shop tests


@pytest.fixture(autouse=True)
def demo(monkeypatch):
    """All 12 products and their reviews: guided shopping needs a real-sized shop."""
    monkeypatch.setenv("STORE_DEMO_DATA", "1")


def run(tool, args, thread="s-1"):
    return tool.invoke(args, config={"configurable": {"thread_id": thread}})


def suggest(thread="s-1", **args):
    return [p["id"] for p in run(suggest_products, args, thread)]


def price(pid):
    return db.query("SELECT price FROM products WHERE id = ?", (pid,))[0]["price"]


def category(pid):
    return db.query("SELECT category FROM products WHERE id = ?", (pid,))[0]["category"]


# ---- products have tags ----

def test_every_product_has_tags():
    rows = db.query("SELECT id, tags FROM products")
    assert len(rows) == 12 and all(r["tags"] for r in rows)


def test_an_older_database_gains_the_tags_column_in_place(tmp_path, monkeypatch):
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript("CREATE TABLE products (id TEXT PRIMARY KEY, name TEXT, price REAL, stock INTEGER, reorder_at INTEGER);"
                      "INSERT INTO products VALUES ('P1', 'Wireless Mouse', 19.99, 42, 10);")
    old.commit(); old.close()
    monkeypatch.setenv("STORE_DB_PATH", str(path))

    assert "wireless" in db.query("SELECT tags FROM products WHERE id = 'P1'")[0]["tags"]


# ---- shopper notes: the sales person's notebook ----

def test_notes_are_kept_per_thread():
    run(note_preference, {"kind": "like", "value": "P5"}, thread="alice")
    run(note_preference, {"kind": "budget", "value": "50"}, thread="alice")

    shop = TestClient(create_app(FakeAgent()))
    alice = shop.get("/api/shop/notes", params={"thread_id": "alice"}).json()
    bob = shop.get("/api/shop/notes", params={"thread_id": "bob"}).json()

    assert [p["id"] for p in alice["likes"]] == ["P5"] and alice["budget"] == 50
    assert bob["likes"] == [] and bob["budget"] is None


def test_a_note_of_an_unknown_kind_or_product_is_refused():
    assert "kind" in run(note_preference, {"kind": "mood", "value": "happy"}).lower()
    assert "unknown product" in run(note_preference, {"kind": "like", "value": "P99"}).lower()
    assert db.query("SELECT * FROM shopper_notes") == []


def test_the_newest_budget_wins():
    run(note_preference, {"kind": "budget", "value": "$50"})
    run(note_preference, {"kind": "budget", "value": "120"})
    assert max(price(p) for p in suggest()) <= 120 and any(price(p) > 50 for p in suggest())


# ---- suggest_products: the rules live in code ----

def test_never_more_than_three_and_never_out_of_stock():
    picks = suggest()
    assert 1 <= len(picks) <= 3
    assert not {"P3", "P7"} & set(suggest(category="Video")) and not {"P3", "P7"} & set(picks)


def test_with_no_hints_the_picks_come_from_different_categories():
    picks = suggest()
    assert len({category(p) for p in picks}) == len(picks) == 3


def test_a_skipped_product_is_never_suggested_again():
    run(note_preference, {"kind": "skip", "value": "P5"})
    assert "P5" not in suggest(category="Audio") and suggest(category="Audio") == ["P6"]


def test_products_in_the_cart_are_not_suggested():
    cart_store.change("s-1", "P6", 1)
    assert "P6" not in suggest(category="Audio")


def test_the_stored_budget_holds_even_when_no_max_price_is_passed():
    run(note_preference, {"kind": "budget", "value": "50"})
    assert all(price(p) <= 50 for p in suggest())
    assert all(price(p) <= 50 for p in suggest(category="Displays", max_price=500))   # cannot be widened by accident


def test_near_product_gives_close_variations_in_the_same_category():
    picks = suggest(near_product="P4")
    assert picks == ["P12"]          # the only other in-stock display


def test_tags_put_the_best_matches_first():
    assert suggest(tags=["quiet", "wireless"])[0] in {"P1", "P5"}


def test_different_category_avoids_categories_already_liked_or_skipped():
    run(note_preference, {"kind": "skip", "value": "P5"})      # Audio
    run(note_preference, {"kind": "like", "value": "P4"})      # Displays
    picks = suggest(different_category=True)
    assert picks and not {"Audio", "Displays"} & {category(p) for p in picks}


# ---- display tools ----

def call(tool, args, thread="s-1"):
    """Invoke as the agent does, so the hidden artifact comes back too."""
    return tool.invoke({"name": tool.name, "args": args, "id": "x", "type": "tool_call"},
                       config={"configurable": {"thread_id": thread}})


def test_show_picks_refuses_more_than_three():
    result = call(show_picks, {"product_ids": ["P1", "P2", "P4", "P5"]})
    assert "at most 3" in result.content and result.artifact is None


def test_show_picks_sends_pick_cards_and_drops_skipped_products():
    run(note_preference, {"kind": "skip", "value": "P6"})
    result = call(show_picks, {"product_ids": ["P5", "P6"]})
    assert result.artifact == {"kind": "products", "ids": ["P5"], "style": "pick"}
    assert "P6" in result.content


def test_ask_quick_always_has_a_way_out():
    result = call(ask_quick, {"question": "Who is it for?", "options": ["Me", "A friend"]})
    assert result.artifact["kind"] == "quick" and result.artifact["question"] == "Who is it for?"
    assert result.artifact["options"][:2] == ["Me", "A friend"] and result.artifact["options"][-1] == "Just browsing"

    already = call(ask_quick, {"question": "Q?", "options": ["Yes", "Show me everything"]})
    assert already.artifact["options"] == ["Yes", "Show me everything"]
    looking = call(ask_quick, {"question": "Q?", "options": ["A gift", "Just looking"]})
    assert looking.artifact["options"] == ["A gift", "Just looking"]        # "Just looking" is already a way out


@pytest.mark.parametrize("options", [["only one"], ["1", "2", "3", "4", "5", "6"]])
def test_ask_quick_needs_two_to_five_options(options):
    result = call(ask_quick, {"question": "Q?", "options": options})
    assert result.artifact is None and "2" in result.content


def test_compare_gives_facts_and_an_honest_low_review():
    rows = run(compare_products, {"product_ids": ["P5", "P6"]})
    p5 = next(r for r in rows if r["id"] == "P5")

    assert {"name", "price", "stock", "tags", "rating", "low_review"} <= set(p5)
    assert "tight" in p5["low_review"]          # the 4-star "a bit snug" review is P5's lowest
    assert "compare 2 or 3" in str(run(compare_products, {"product_ids": ["P5"]})).lower()


# ---- the server ----

def test_the_quick_event_and_pick_cards_stream_to_the_page():
    quick = ToolMessage(content="Asked", name="ask_quick", tool_call_id="q",
                        artifact={"kind": "quick", "question": "Budget?", "options": ["Under $50", "Just browsing"]})
    picks = ToolMessage(content="Showed", name="show_picks", tool_call_id="p",
                        artifact={"kind": "products", "ids": ["P5"], "style": "pick"})
    shopper = FakeAgent([{"tools": {"messages": [quick, picks]}}])
    out = events(TestClient(create_app(FakeAgent(), shopper)).post("/api/shop/chat", json={"message": "hi", "thread_id": "s"}))

    assert {"type": "quick", "question": "Budget?", "options": ["Under $50", "Just browsing"]} in out
    cards = next(e for e in out if e["type"] == "cards")
    assert cards["style"] == "pick" and cards["items"][0]["id"] == "P5"


def test_an_empty_first_message_asks_mira_to_greet():
    shopper = FakeAgent([{"model": {"messages": []}}])
    TestClient(create_app(FakeAgent(), shopper)).post("/api/shop/chat", json={"message": "", "thread_id": "s"})
    assert "greet" in shopper.calls[0][0]["messages"][0]["content"].lower()


def test_the_browse_page_is_served():
    assert TestClient(create_app(FakeAgent())).get("/browse").status_code == 200


def test_the_shopper_agent_has_the_guide_tools_but_still_no_owner_tool():
    from src.tools.shop import SHOPPER_TOOLS
    names = {t.name for t in SHOPPER_TOOLS}

    assert {"note_preference", "suggest_products", "show_picks", "ask_quick", "compare_products"} <= names
    assert not names & {"adjust_stock", "set_price", "update_order_status", "get_customer", "list_orders"}


def test_tools_running_at_the_same_time_all_see_the_new_tables():
    """The model can call two tools at once (two threads). Both must find shopper_notes on a fresh database."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: db.query("SELECT COUNT(*) AS n FROM shopper_notes")[0]["n"], range(8)))
    assert results == [0] * 8
