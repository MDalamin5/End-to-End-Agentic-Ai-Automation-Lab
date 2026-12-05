"""The checkpointer is a notebook on disk: a new connection still sees the old pages."""
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph


def _graph(db_path):
    g = StateGraph(MessagesState)
    g.add_node("echo", lambda state: {"messages": [("ai", "noted")]})
    g.add_edge(START, "echo")
    g.add_edge("echo", END)
    return g.compile(checkpointer=SqliteSaver(sqlite3.connect(db_path, check_same_thread=False)))


def test_memory_survives_a_restart(tmp_path):
    db, cfg = str(tmp_path / "mem.db"), {"configurable": {"thread_id": "owner-1"}}
    _graph(db).invoke({"messages": [("user", "my favourite product is P4")]}, cfg)

    reopened = _graph(db)  # "restart": a brand-new graph and connection to the same file
    texts = [m.content for m in reopened.get_state(cfg).values["messages"]]
    assert "my favourite product is P4" in texts


def test_other_thread_starts_blank(tmp_path):
    db = str(tmp_path / "mem.db")
    _graph(db).invoke({"messages": [("user", "hello")]}, {"configurable": {"thread_id": "a"}})
    assert not _graph(db).get_state({"configurable": {"thread_id": "b"}}).values
