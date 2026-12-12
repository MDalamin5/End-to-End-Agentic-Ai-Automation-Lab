"""Realism checklist items (storefront/REALISM.md), tested at the product-page API: what the page receives."""
import pytest
from fastapi.testclient import TestClient

from src.server import create_app


@pytest.fixture
def page(monkeypatch):
    """Fetch a product page from the demo shop (the one with reviews and 12 products)."""
    monkeypatch.setenv("STORE_DEMO_DATA", "1")
    client = TestClient(create_app(agent=object(), shopper_agent=object())  # no chat in these tests)
    return lambda pid: client.get(f"/api/shop/products/{pid}").json()


def test_the_rating_breakdown_counts_reviews_per_star(page):
    # P5 has three demo reviews: 5, 4 and 5 stars.
    assert page("P5")["stars"] == {"5": 2, "4": 1, "3": 0, "2": 0, "1": 0}
