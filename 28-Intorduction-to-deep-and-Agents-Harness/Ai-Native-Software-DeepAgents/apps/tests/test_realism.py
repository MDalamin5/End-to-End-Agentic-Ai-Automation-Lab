"""Realism checklist items (storefront/REALISM.md), tested at the product-page API: what the page receives."""
from datetime import date

import pytest
from fastapi.testclient import TestClient

from src import views
from src.server import create_app


@pytest.fixture
def page(monkeypatch):
    """Fetch a product page from the demo shop (the one with reviews and 12 products)."""
    monkeypatch.setenv("STORE_DEMO_DATA", "1")
    client = TestClient(create_app(agent=object(), shopper_agent=object()))  # no chat in these tests
    return lambda pid: client.get(f"/api/shop/products/{pid}").json()


def test_the_rating_breakdown_counts_reviews_per_star(page):
    # P5 has three demo reviews: 5, 4 and 5 stars.
    assert page("P5")["stars"] == {"5": 2, "4": 1, "3": 0, "2": 0, "1": 0}


def test_you_might_also_like_is_filled_from_other_categories(page):
    # The webcam is the only product in "Video", so the list is filled from other categories.
    assert len(page("P7")["related"]) == 4
    # Headphones: the other Audio product (the speaker) comes first, then 3 from elsewhere.
    related = [r["id"] for r in page("P5")["related"]]
    assert related[0] == "P6" and len(related) == 4 and "P5" not in related


@pytest.mark.parametrize("today, arrives", [
    (date(2026, 12, 8), "Fri 11 Dec"),    # Tuesday: 3 working days later
    (date(2026, 12, 11), "Wed 16 Dec"),   # Friday: the weekend does not count
    (date(2026, 12, 12), "Wed 16 Dec"),   # Saturday: counting starts on Monday
])
def test_delivery_date_counts_working_days_only(today, arrives):
    assert views.arrives_by(today) == arrives


def test_the_product_page_says_when_it_arrives_only_if_in_stock(page):
    assert page("P5")["arrives_by"] == views.arrives_by(date.today())
    assert page("P7")["arrives_by"] is None   # the webcam is out of stock


def test_a_product_page_has_a_specs_table(page):
    specs = page("P5")["specs"]
    assert ["Battery", "30 hours"] in specs   # the description promises 30 hours of playback
    assert all(page(f"P{n}")["specs"] for n in range(1, 13))   # no demo product has an empty table


def test_every_demo_product_has_a_picture_the_server_can_serve(page, monkeypatch):
    client = TestClient(create_app(agent=object(), shopper_agent=object()))
    for n in range(1, 13):
        image = page(f"P{n}")["image"]
        assert image == f"/static/img/P{n}.svg"
        got = client.get(image)
        assert got.status_code == 200 and got.headers["content-type"].startswith("image/svg+xml")


def test_a_new_product_without_a_drawing_has_no_picture(page):
    from src.tools import db
    db.execute("INSERT INTO products (id, name, price, stock, reorder_at, category) VALUES ('P99', 'Mystery Box', 9.0, 5, 1, 'Other')")
    assert page("P99")["image"] is None   # the page falls back to the coloured initials


def test_cart_lines_carry_the_product_picture(page):
    client = TestClient(create_app(agent=object(), shopper_agent=object()))
    cart = client.post("/api/shop/cart", json={"thread_id": "t", "product_id": "P5", "qty": 1}).json()
    assert cart["lines"][0]["image"] == "/static/img/P5.svg"
