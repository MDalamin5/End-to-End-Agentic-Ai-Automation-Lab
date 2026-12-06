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
    assert client.get("/static/app.js").status_code == 200


def test_updates_with_no_payload_are_ignored():
    """The real agent also reports housekeeping steps (middleware) whose payload is None."""
    agent = FakeAgent([{"PatchToolCallsMiddleware.before_agent": None}, reply_update("ok")])
    events = chat(TestClient(create_app(agent)), "hi")

    assert [e["type"] for e in events] == ["reply", "done"]
