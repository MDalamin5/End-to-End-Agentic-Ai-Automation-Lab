"""Chat REPL: run the whole store from one window.  Usage (from apps/): python -m src.main"""
from .graph.agent import agent


def main() -> None:
    cfg = {"configurable": {"thread_id": "owner-1"}}
    print("Storefront agent ready. Type 'exit' to quit.")
    while (text := input("\nyou> ").strip()) not in {"exit", "quit"}:
        if not text:
            continue
        out = agent.invoke({"messages": [{"role": "user", "content": text}]}, cfg)
        print("\nagent>", out["messages"][-1].text)


if __name__ == "__main__":
    main()
