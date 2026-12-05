"""Layer 1 tool tests (specs/08-acceptance-tests.md, T1-T8). No LLM needed."""
from src.tools import store as s


def test_t1_low_stock_report_on_seed():
    assert [p["id"] for p in s.low_stock_report.invoke({})] == ["P2", "P3"]


def test_t2_sales_summary_on_seed():
    assert s.sales_summary.invoke({}) == {
        "revenue": 471.48,
        "orders_by_status": {"pending": 2, "shipped": 1},
    }


def test_t3_adjust_stock_below_zero_rejected(fresh_db):
    out = s.adjust_stock.invoke({"product_id": "P3", "delta": -1})
    assert out.startswith("Rejected")
    assert fresh_db["products"]["P3"]["stock"] == 0


def test_t4_adjust_stock_increase(fresh_db):
    s.adjust_stock.invoke({"product_id": "P3", "delta": 10})
    assert fresh_db["products"]["P3"]["stock"] == 10


def test_t5_set_price_zero_rejected(fresh_db):
    out = s.set_price.invoke({"product_id": "P1", "new_price": 0})
    assert "invalid" in out.lower()
    assert fresh_db["products"]["P1"]["price"] == 19.99


def test_t6_invalid_order_status_rejected(fresh_db):
    out = s.update_order_status.invoke({"order_id": "O1001", "status": "bogus"})
    assert out.startswith("Invalid status")
    assert fresh_db["orders"]["O1001"]["status"] == "pending"


def test_t7_cancelled_order_excluded_from_revenue():
    s.update_order_status.invoke({"order_id": "O1003", "status": "cancelled"})
    # O1003 (3 x 34.5 = 103.5) is removed from the 471.48 seed revenue
    assert s.sales_summary.invoke({})["revenue"] == round(471.48 - 103.5, 2)


def test_t8_unknown_ids_return_error_strings():
    results = [
        s.adjust_stock.invoke({"product_id": "X", "delta": 1}),
        s.set_price.invoke({"product_id": "X", "new_price": 1}),
        s.update_order_status.invoke({"order_id": "X", "status": "shipped"}),
        s.get_customer.invoke({"customer_id": "X"}),
    ]
    assert all(isinstance(r, str) and "Unknown" in r for r in results)


def test_shipping_takes_items_out_of_stock(fresh_db):
    s.update_order_status.invoke({"order_id": "O1001", "status": "shipped"})  # P1 x2, P4 x1
    assert fresh_db["products"]["P1"]["stock"] == 40
    assert fresh_db["products"]["P4"]["stock"] == 11


def test_shipping_refused_when_stock_is_short(fresh_db):
    out = s.update_order_status.invoke({"order_id": "O1003", "status": "shipped"})  # P3 stock is 0
    assert out.startswith("Rejected") and "P3" in out
    assert fresh_db["orders"]["O1003"]["status"] == "pending"
    assert fresh_db["products"]["P3"]["stock"] == 0


def test_stock_is_not_taken_twice(fresh_db):
    s.update_order_status.invoke({"order_id": "O1001", "status": "shipped"})
    s.update_order_status.invoke({"order_id": "O1001", "status": "delivered"})
    assert fresh_db["products"]["P1"]["stock"] == 40  # still only the first shipment
