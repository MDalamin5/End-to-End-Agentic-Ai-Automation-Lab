"""Chat REPL: run the whole store from one window.  Usage (from apps/): python -m src.main"""
from langgraph.types import Command

from .graph.agent import agent


def _ask_approval(request: dict) -> bool:
    print(f"\n[approval needed] {request}")
    return input("approve? [y/N] ").strip().lower() in {"y", "yes"}


def run_turn(text: str, cfg: dict) -> str:
    """Send one user message; loop on approval interrupts until the agent replies."""
    out = agent.invoke({"messages": [{"role": "user", "content": text}]}, cfg)
    while out.get("__interrupt__"):
        approve = _ask_approval(out["__interrupt__"][0].value)
        out = agent.invoke(Command(resume={"approve": approve}), cfg)
    return out["messages"][-1].text


def main() -> None:
    cfg = {"configurable": {"thread_id": "owner-1"}}
    print("Storefront agent ready. Type 'exit' to quit.")
    while (text := input("\nyou> ").strip()) not in {"exit", "quit"}:
        if not text:
            continue
        try:
            print("\nagent>", run_turn(text, cfg))
        except Exception as exc:  # keep the session alive on model/API errors
            print(f"\n[error] {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
