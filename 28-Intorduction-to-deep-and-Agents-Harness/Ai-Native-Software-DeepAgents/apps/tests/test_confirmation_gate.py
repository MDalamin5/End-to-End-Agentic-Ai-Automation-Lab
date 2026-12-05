"""Hard confirmation gate and audit log (specs/06 sections 7.2, 7.3)."""
import json

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from src.tools import db, store as s

_REAL_CONFIRM = s._confirm  # captured before any fixture patches it


def _entries(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_declined_cancel_does_not_mutate(monkeypatch, audit_log):
    monkeypatch.setattr(s, "_confirm", lambda request: False)
    out = s.update_order_status.invoke({"order_id": "O1003", "status": "cancelled"})
    assert out == "Cancelled by owner"
    assert db.snapshot()["orders"]["O1003"]["status"] == "pending"
    assert _entries(audit_log)[-1]["status"] == "declined"


def test_price_change_over_20_percent_needs_approval(monkeypatch):
    asked = []
    monkeypatch.setattr(s, "_confirm", lambda request: asked.append(request) or False)
    s.set_price.invoke({"product_id": "P2", "new_price": 110.6})  # +40%
    assert len(asked) == 1 and db.snapshot()["products"]["P2"]["price"] == 79.0


def test_price_change_within_20_percent_skips_gate(monkeypatch):
    monkeypatch.setattr(s, "_confirm", lambda request: (_ for _ in ()).throw(AssertionError("gate")))
    s.set_price.invoke({"product_id": "P2", "new_price": 85.0})  # +7.6%
    assert db.snapshot()["products"]["P2"]["price"] == 85.0


def test_non_cancel_status_change_skips_gate(monkeypatch):
    monkeypatch.setattr(s, "_confirm", lambda request: (_ for _ in ()).throw(AssertionError("gate")))
    s.update_order_status.invoke({"order_id": "O1001", "status": "shipped"})
    assert db.snapshot()["orders"]["O1001"]["status"] == "shipped"


def test_audit_log_records_applied_and_rejected(audit_log):
    s.adjust_stock.invoke({"product_id": "P3", "delta": 5})
    s.adjust_stock.invoke({"product_id": "P3", "delta": -99})
    applied, rejected = _entries(audit_log)
    assert (applied["status"], applied["before"], applied["after"]) == ("applied", 0, 5)
    assert rejected["status"] == "rejected"


def _graph():
    """Tiny graph that emits a cancel tool call, so the real interrupt() path runs."""
    def call_tool(state):
        return {"messages": [AIMessage(content="", tool_calls=[
            {"name": "update_order_status", "id": "c1",
             "args": {"order_id": "O1003", "status": "cancelled"}}])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", call_tool)
    g.add_node("tools", ToolNode([s.update_order_status]))
    g.add_edge(START, "agent")
    g.add_edge("agent", "tools")
    g.add_edge("tools", END)
    return g.compile(checkpointer=MemorySaver())


def _run(approve, monkeypatch):
    monkeypatch.setattr(s, "_confirm", _REAL_CONFIRM)  # use the real interrupt() gate
    graph, cfg = _graph(), {"configurable": {"thread_id": "t1"}}
    paused = graph.invoke({"messages": []}, cfg)
    assert paused["__interrupt__"][0].value["action"] == "cancel_order"
    assert db.snapshot()["orders"]["O1003"]["status"] == "pending"  # nothing happened while paused
    graph.invoke(Command(resume={"approve": approve}), cfg)


def test_real_interrupt_pauses_then_approve_applies(monkeypatch):
    _run(True, monkeypatch)
    assert db.snapshot()["orders"]["O1003"]["status"] == "cancelled"


def test_real_interrupt_pauses_then_decline_keeps_order(monkeypatch):
    _run(False, monkeypatch)
    assert db.snapshot()["orders"]["O1003"]["status"] == "pending"
