"""The Owner Console server: connects the web page to the agent.

Analogy: a receptionist. The page hands over what the owner typed; the receptionist
passes it to the manager (the agent) and reads back, step by step, what the manager
is doing, as small JSON events the page can draw.
"""
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel

from . import views
from .tools import cart as cart_store
from .tools import checkout as checkout_store
from .tools import guide


# The web page files (HTML, CSS, JS) live in the storefront/ folder next to apps/.
PAGE_DIR = Path(__file__).resolve().parents[2] / "storefront"


class ChatRequest(BaseModel):
    message: str
    thread_id: str = "owner-1"
    context: str = ""   # Shopper view only: what page the shopper is looking at, so "this" has a meaning


class CartChange(BaseModel):
    thread_id: str
    product_id: str
    qty: int = 1  # how many to add; negative takes some away


class CheckoutForm(BaseModel):
    thread_id: str
    name: str
    email: str
    address: str


class ResumeRequest(BaseModel):
    approve: bool
    thread_id: str = "owner-1"


GREET = "[The shopper just arrived and has not said anything yet. Greet them and ask what brings them in.]"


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
                artifact = getattr(message, "artifact", None)
                if isinstance(artifact, dict) and artifact.get("kind") in views.CARD_KINDS:
                    # a display tool: draw live cards in the chat (rows come fresh from the database)
                    cards = {"type": "cards", "kind": artifact["kind"], "items": views.cards(artifact["kind"], artifact["ids"])}
                    if artifact.get("style"):   # "pick": Pick cards with Like / Not for me / Tell me more
                        cards["style"] = artifact["style"]
                    yield cards
                elif isinstance(artifact, dict) and artifact.get("kind") == "quick":
                    # ask_quick: a question with Quick reply chips, drawn under the reply
                    yield {"type": "quick", "question": artifact["question"], "options": artifact["options"]}
                yield {"type": "tool_result", "id": message.tool_call_id, "name": message.name,
                       "result": str(message.content)[:1500]}


def create_app(agent=None, shopper_agent=None) -> FastAPI:
    if agent is None:  # tests pass fake agents; the real run uses the real ones
        from .graph.agent import agent as real_agent
        agent = real_agent
    app = FastAPI(title="Owner Console")

    def stream_events(agent_input, thread_id, who=None):
        who = who or agent
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}
        try:
            for update in who.stream(agent_input, config, stream_mode="updates"):
                for event in events_from_update(update):
                    yield _sse(event)
        except Exception as exc:  # a model/API error should show in the page, not break it
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        yield _sse({"type": "done"})

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        agent_input = {"messages": [{"role": "user", "content": req.message}]}
        return StreamingResponse(stream_events(agent_input, req.thread_id), media_type="text/event-stream")

    @app.post("/api/shop/chat")
    def shop_chat(req: ChatRequest):
        """The Shopper view's chat. It talks to the shopper agent only."""
        who = shopper_agent
        if who is None:  # built only when first needed, so the owner console and tests do not load it
            from .graph.shopper_agent import shopper_agent as who
        page = " ".join(req.context.split())[:200]   # one short plain line, whatever the browser sent
        # An empty message is the page saying "a shopper just walked in": Mira speaks first, like a
        # sales person at the door. The shopper never sees this line.
        message = req.message.strip() or GREET
        content = f"[Page context: {page}]\n{message}" if page else message
        agent_input = {"messages": [{"role": "user", "content": content}]}
        return StreamingResponse(stream_events(agent_input, req.thread_id, who), media_type="text/event-stream")

    @app.get("/api/snapshot")
    def snapshot():
        """What the shop looks like right now (the cards on the right). Read-only."""
        return {"products": views.products(), "orders": views.orders(), "customers": views.customers()}

    @app.get("/api/shop/products")
    def shop_catalogue(category: str = "", q: str = "", sort: str = ""):
        return views.catalogue(category, q, sort)

    @app.get("/api/shop/products/{product_id}")
    def product_detail(product_id: str):
        found = views.product_page(product_id)
        if not found:
            raise HTTPException(status_code=404, detail="Unknown product")
        return found

    @app.get("/api/shop/notes")
    def shopper_notes(thread_id: str):
        """What the assistant noted about this shopper: the Shortlist (liked products), budget and needs."""
        mine = guide.notes(thread_id)
        liked = list(dict.fromkeys(mine["like"]))   # liked twice = shown once, oldest first
        return {"likes": views.products(liked), "budget": mine["budget"], "needs": mine["need"]}

    @app.get("/api/shop/cart")
    def get_cart(thread_id: str):
        return cart_store.get(thread_id)

    @app.post("/api/shop/cart")
    def change_cart(req: CartChange):
        # The cart is harmless (it moves no stock), so the button talks to it directly: no model call.
        try:
            return cart_store.change(req.thread_id, req.product_id, req.qty)
        except cart_store.CartError as err:
            raise HTTPException(status_code=err.status, detail=str(err))

    @app.post("/api/shop/checkout")
    def checkout(form: CheckoutForm):
        """The checkout form. Same till as the chat's place_order tool; no model call, no payment."""
        if not form.name.strip() or not form.address.strip() or not form.email.strip():
            raise HTTPException(status_code=422, detail="Please fill in your name, email and address.")
        try:
            return checkout_store.place_order(form.thread_id, form.name, form.email, form.address)
        except checkout_store.CheckoutError as err:
            raise HTTPException(status_code=err.status, detail=str(err))

    @app.delete("/api/shop/cart/{product_id}")
    def remove_from_cart(product_id: str, thread_id: str):
        return cart_store.remove(thread_id, product_id)

    @app.post("/api/resume")
    def resume(req: ResumeRequest):
        # Same thread_id = same frozen run. The agent continues exactly where it stopped.
        decision = Command(resume={"approve": req.approve})
        return StreamingResponse(stream_events(decision, req.thread_id), media_type="text/event-stream")

    app.mount("/static", StaticFiles(directory=PAGE_DIR), name="static")

    @app.get("/")
    def page():
        return FileResponse(PAGE_DIR / "index.html")

    @app.get("/shop")
    @app.get("/browse")
    @app.get("/cart")
    @app.get("/checkout")
    @app.get("/product/{product_id}")
    def shop_page(product_id: str = ""):
        """The Shopper view. One page; the browser draws the product page from the URL."""
        return FileResponse(PAGE_DIR / "shop.html")

    return app


def main() -> None:
    """Run the console:  python -m src.server   then open http://127.0.0.1:8000"""
    import uvicorn

    # 127.0.0.1 = this computer only. The agent can change store data, so never expose it.
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
