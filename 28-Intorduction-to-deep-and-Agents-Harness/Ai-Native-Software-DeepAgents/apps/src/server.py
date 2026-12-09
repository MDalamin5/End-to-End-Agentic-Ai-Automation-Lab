"""The Owner Console server: connects the web page to the agent.

Analogy: a receptionist. The page hands over what the owner typed; the receptionist
passes it to the manager (the agent) and reads back, step by step, what the manager
is doing, as small JSON events the page can draw.
"""
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel

from .tools import db
from .tools.store import list_orders


# The web page files (HTML, CSS, JS) live in the storefront/ folder next to apps/.
PAGE_DIR = Path(__file__).resolve().parents[2] / "storefront"


class ChatRequest(BaseModel):
    message: str
    thread_id: str = "owner-1"


class ResumeRequest(BaseModel):
    approve: bool
    thread_id: str = "owner-1"


def _sse(event: dict) -> str:
    """One server-sent event: a line `data: {json}` followed by a blank line."""
    return f"data: {json.dumps(event)}\n\n"


def events_from_update(update: dict):
    """Translate one agent update into the small events the page understands."""
    for node, payload in update.items():
        if payload is None:  # housekeeping steps of the agent report nothing
            continue
        if node == "__interrupt__":  # the agent froze and is asking the owner a yes/no question
            yield {"type": "approval", "request": payload[0].value}
            continue
        for message in payload.get("messages", []):
            if node == "model":
                for call in message.tool_calls:
                    if call["name"] == "write_todos":  # the agent's to-do list: draw it as a checklist
                        yield {"type": "plan", "todos": call["args"].get("todos", [])}
                        continue
                    yield {"type": "tool_call", "id": call["id"], "name": call["name"], "args": call["args"]}
                if message.content and not message.tool_calls:
                    yield {"type": "reply", "text": message.text}
            elif node == "tools" and message.name != "write_todos":
                yield {"type": "tool_result", "id": message.tool_call_id, "name": message.name,
                       "result": str(message.content)[:1500]}


def create_app(agent=None) -> FastAPI:
    if agent is None:  # tests pass a fake agent; the real run uses the real one
        from .graph.agent import agent as real_agent
        agent = real_agent
    app = FastAPI(title="Owner Console")

    def stream_events(agent_input, thread_id):
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}
        try:
            for update in agent.stream(agent_input, config, stream_mode="updates"):
                for event in events_from_update(update):
                    yield _sse(event)
        except Exception as exc:  # a model/API error should show in the page, not break it
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        yield _sse({"type": "done"})

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        agent_input = {"messages": [{"role": "user", "content": req.message}]}
        return StreamingResponse(stream_events(agent_input, req.thread_id), media_type="text/event-stream")

    @app.get("/api/snapshot")
    def snapshot():
        """What the shop looks like right now (the cards on the right). Read-only."""
        products = db.query("SELECT * FROM products ORDER BY CAST(SUBSTR(id, 2) AS INTEGER)")
        names = {p["id"]: p["name"] for p in products}
        customers = db.query(
            "SELECT c.id, c.name, c.email, COUNT(o.id) AS orders FROM customers c "
            "LEFT JOIN orders o ON o.customer_id = c.id GROUP BY c.id "
            "ORDER BY CAST(SUBSTR(c.id, 2) AS INTEGER)")
        customer_names = {c["id"]: c["name"] for c in customers}
        orders = []
        for o in list_orders.invoke({}):  # same numbers the agent sees; we add what a card shows
            lines = [{"product_id": pid, "name": names.get(pid, pid), "qty": qty} for pid, qty in o["items"].items()]
            orders.append({**o, "customer_name": customer_names.get(o["customer"], o["customer"]), "lines": lines})
        return {"products": products, "orders": orders, "customers": customers}

    @app.post("/api/resume")
    def resume(req: ResumeRequest):
        # Same thread_id = same frozen run. The agent continues exactly where it stopped.
        decision = Command(resume={"approve": req.approve})
        return StreamingResponse(stream_events(decision, req.thread_id), media_type="text/event-stream")

    app.mount("/static", StaticFiles(directory=PAGE_DIR), name="static")

    @app.get("/")
    def page():
        return FileResponse(PAGE_DIR / "index.html")

    return app


def main() -> None:
    """Run the console:  python -m src.server   then open http://127.0.0.1:8000"""
    import uvicorn

    # 127.0.0.1 = this computer only. The agent can change store data, so never expose it.
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
