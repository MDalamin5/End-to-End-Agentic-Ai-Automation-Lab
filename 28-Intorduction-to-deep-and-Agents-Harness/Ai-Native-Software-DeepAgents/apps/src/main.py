"""You talk to the manager here. Run from apps/:  python -m src.main

Everything "deep" (planning, tools, the intern) happens inside one call: agent.invoke(...).
This file only does three things: read your text, call the agent, show the reply.
"""
from langgraph.types import Command

from .graph.agent import agent


def _ask_approval(request: dict) -> bool:
    """The manager has paused and is asking the owner a yes/no question."""
    print(f"\n[approval needed] {request}")
    return input("approve? [y/N] ").strip().lower() in {"y", "yes"}


def run_turn(text: str, cfg: dict) -> str:
    """Send one message and return the manager's reply."""
    out = agent.invoke({"messages": [{"role": "user", "content": text}]}, cfg)
    # If a tool called interrupt() (cancel order, big price change), the run is frozen and
    # the result carries "__interrupt__". We ask the owner, then resume the SAME run
    # (same thread_id) with their answer. The manager continues exactly where it stopped.
    while out.get("__interrupt__"):
        approve = _ask_approval(out["__interrupt__"][0].value)
        out = agent.invoke(Command(resume={"approve": approve}), cfg)
    return out["messages"][-1].text


def main() -> None:
    # thread_id = which notebook page. Keep it fixed and the manager remembers you.
    cfg = {"configurable": {"thread_id": "owner-1"}}
    print("Storefront agent ready. Type 'exit' to quit.")
    while (text := input("\nyou> ").strip()) not in {"exit", "quit"}:
        if not text:
            continue
        try:
            print("\nagent>", run_turn(text, cfg))
        except Exception as exc:  # a model/API error should not end the whole session
            print(f"\n[error] {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
