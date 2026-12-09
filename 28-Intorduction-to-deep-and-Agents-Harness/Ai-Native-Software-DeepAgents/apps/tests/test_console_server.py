"""Owner Console server, tested at its HTTP interface with a scripted fake agent (no LLM).

The server turns what the agent does into a stream of small events the web page can draw.
"""
import json

import pytest

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command, Interrupt

from src.server import create_app


class FakeAgent:
    """Plays back pre-written agent updates, one script per stream() call."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.calls = []  # (input, config) the server sent us

    def stream(self, agent_input, config, stream_mode="updates"):
        self.calls.append((agent_input, config))
        yield from self.scripts.pop(0)


def read_events(response) -> list[dict]:
    """Server-sent events look like lines of `data: {json}`."""
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def chat(client, message, thread_id="t-1") -> list[dict]:
    return read_events(client.post("/api/chat", json={"message": message, "thread_id": thread_id}))


def reply_update(text):
    return {"model": {"messages": [AIMessage(content=text)]}}


def test_plain_message_streams_a_reply():
    agent = FakeAgent([reply_update("Hello owner")])
    events = chat(TestClient(create_app(agent)), "hi")

    assert [e["type"] for e in events] == ["reply", "done"]
    assert events[0]["text"] == "Hello owner"
    sent_input, config = agent.calls[0]
    assert sent_input["messages"][0]["content"] == "hi"
    assert config["configurable"]["thread_id"] == "t-1"


def call_update(name, args, call_id="c1"):
    return {"model": {"messages": [AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])]}}


def result_update(name, text, call_id="c1"):
    return {"tools": {"messages": [ToolMessage(content=text, name=name, tool_call_id=call_id)]}}


def test_tool_use_is_shown_as_a_step_with_its_result():
    agent = FakeAgent([
        call_update("low_stock_report", {}),
        result_update("low_stock_report", '[{"id": "P2"}]'),
        reply_update("P2 is low"),
    ])
    events = chat(TestClient(create_app(agent)), "what is low?")

    assert [e["type"] for e in events] == ["tool_call", "tool_result", "reply", "done"]
    assert events[0] == {"type": "tool_call", "id": "c1", "name": "low_stock_report", "args": {}}
    assert events[1] == {"type": "tool_result", "id": "c1", "name": "low_stock_report", "result": '[{"id": "P2"}]'}


def test_a_plan_becomes_a_checklist_not_a_plain_step():
    todos = [{"content": "Find low items", "status": "in_progress"}, {"content": "Restock", "status": "pending"}]
    agent = FakeAgent([
        call_update("write_todos", {"todos": todos}),
        result_update("write_todos", "Updated todo list"),
        reply_update("done"),
    ])
    events = chat(TestClient(create_app(agent)), "restock everything")

    assert [e["type"] for e in events] == ["plan", "reply", "done"]
    assert events[0]["todos"] == todos


CANCEL_REQUEST = {"action": "cancel_order", "order": "O1003", "total": 103.5}


def interrupt_update(request):
    return {"__interrupt__": (Interrupt(value=request, id="i1"),)}


def test_an_approval_request_pauses_the_stream():
    agent = FakeAgent([
        call_update("update_order_status", {"order_id": "O1003", "status": "cancelled"}),
        interrupt_update(CANCEL_REQUEST),
    ])
    events = chat(TestClient(create_app(agent)), "cancel O1003")

    assert [e["type"] for e in events] == ["tool_call", "approval", "done"]
    assert events[1]["request"] == CANCEL_REQUEST


@pytest.mark.parametrize("approve", [True, False])
def test_the_owners_decision_resumes_the_same_thread(approve):
    agent = FakeAgent(
        [call_update("update_order_status", {"order_id": "O1003", "status": "cancelled"}),
         interrupt_update(CANCEL_REQUEST)],
        [result_update("update_order_status", "Order O1003 is now cancelled" if approve else "Declined by owner"),
         reply_update("Done" if approve else "Left it as it was")],
    )
    client = TestClient(create_app(agent))
    chat(client, "cancel O1003", thread_id="t-9")

    events = read_events(client.post("/api/resume", json={"approve": approve, "thread_id": "t-9"}))

    resume_input, config = agent.calls[1]
    assert resume_input == Command(resume={"approve": approve})
    assert config["configurable"]["thread_id"] == "t-9"
    assert [e["type"] for e in events] == ["tool_result", "reply", "done"]


def test_snapshot_shows_the_products_and_orders_in_the_shop():
    data = TestClient(create_app(FakeAgent())).get("/api/snapshot").json()

    assert [p["id"] for p in data["products"]] == ["P1", "P2", "P3", "P4"]
    keyboard = next(p for p in data["products"] if p["id"] == "P2")
    assert (keyboard["name"], keyboard["stock"], keyboard["reorder_at"]) == ("Mechanical Keyboard", 6, 10)
    first_order = next(o for o in data["orders"] if o["id"] == "O1001")
    assert (first_order["status"], first_order["total"]) == ("pending", 288.98)


def test_a_change_made_by_the_agent_shows_up_in_the_next_snapshot():
    from src.tools import store

    client = TestClient(create_app(FakeAgent()))
    store.adjust_stock.invoke({"product_id": "P3", "delta": 10})

    products = client.get("/api/snapshot").json()["products"]
    assert next(p for p in products if p["id"] == "P3")["stock"] == 10


def test_an_agent_failure_becomes_an_error_event_not_a_broken_page():
    class BrokenAgent:
        def stream(self, agent_input, config, stream_mode="updates"):
            raise RuntimeError("API is down")
            yield  # makes this a generator, like the real one

    events = chat(TestClient(create_app(BrokenAgent())), "hi")

    assert [e["type"] for e in events] == ["error", "done"]
    assert "API is down" in events[0]["message"]


def test_the_server_serves_the_console_page_and_its_assets():
    client = TestClient(create_app(FakeAgent()))

    page = client.get("/")
    assert page.status_code == 200 and "Owner Console" in page.text
    assert client.get("/static/style.css").status_code == 200
    for script in ("main", "chat", "cards", "snapshot", "helpers", "markdown"):
        assert client.get(f"/static/js/{script}.js").status_code == 200


def test_updates_with_no_payload_are_ignored():
    """The real agent also reports housekeeping steps (middleware) whose payload is None."""
    agent = FakeAgent([{"PatchToolCallsMiddleware.before_agent": None}, reply_update("ok")])
    events = chat(TestClient(create_app(agent)), "hi")

    assert [e["type"] for e in events] == ["reply", "done"]


# ---- demo data: the console shows a fuller shop than the tiny test seed ----

@pytest.fixture
def demo_client(monkeypatch):
    monkeypatch.setenv("STORE_DEMO_DATA", "1")
    return TestClient(create_app(FakeAgent()))


def test_demo_snapshot_has_a_fuller_catalogue_and_keeps_the_original_products(demo_client):
    products = demo_client.get("/api/snapshot").json()["products"]

    assert len(products) >= 12
    assert [p["id"] for p in products[:4]] == ["P1", "P2", "P3", "P4"]
    assert any(p["stock"] == 0 for p in products)
    assert any(0 < p["stock"] <= p["reorder_at"] for p in products)
    assert any(p["stock"] > p["reorder_at"] for p in products)


def test_the_plain_seed_stays_small_so_other_tests_and_evals_keep_their_numbers():
    products = TestClient(create_app(FakeAgent())).get("/api/snapshot").json()["products"]

    assert len(products) == 4


def test_snapshot_orders_carry_what_a_card_needs_and_cover_every_status(demo_client):
    data = demo_client.get("/api/snapshot").json()
    orders = {o["id"]: o for o in data["orders"]}

    assert {o["status"] for o in data["orders"]} == {"pending", "shipped", "delivered", "cancelled"}
    first = orders["O1001"]  # original order: 2 mice + 1 monitor for Rafi
    assert first["customer_name"] == "Rafi Ahmed"
    assert first["lines"] == [
        {"product_id": "P1", "name": "Wireless Mouse", "qty": 2},
        {"product_id": "P4", "name": "27in Monitor", "qty": 1},
    ]
    assert (first["status"], first["total"]) == ("pending", 288.98)  # old fields unchanged


def test_snapshot_lists_customers_with_their_order_counts(demo_client):
    customers = {c["id"]: c for c in demo_client.get("/api/snapshot").json()["customers"]}

    assert len(customers) >= 6
    assert customers["C1"]["name"] == "Rafi Ahmed"
    assert customers["C1"]["orders"] == 2  # O1001 and O1003
