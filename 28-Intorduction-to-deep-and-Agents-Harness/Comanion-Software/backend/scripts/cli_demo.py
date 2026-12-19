#!/usr/bin/env python3
"""Interactive CLI smoke runner for the Companion CRM DeepAgents harness.

Usage (from repo root):
    .venv/bin/python 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/scripts/cli_demo.py
    .venv/bin/python 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/scripts/cli_demo.py --prompt "Brief me on what to do now"
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

# Ensure backend/ is importable when invoked from any working directory.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langgraph.types import Command

from app.agent.harness import build_companion_agent
from app.db.seed import seed_database


def _extract_last_ai_text(result: dict[str, Any]) -> str:
    messages = result.get("messages", [])
    for msg in reversed(messages):
        msg_type = getattr(msg, "type", None)
        if msg_type == "ai":
            content = getattr(msg, "content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                return "\n".join(p for p in parts if p)
            return str(content)
    return ""


def _handle_interrupts(agent: Any, result: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Interactively resolve any LangGraph HITL interrupts in the terminal."""
    while result.get("__interrupt__"):
        interrupts = result["__interrupt__"]
        decisions: list[dict[str, Any]] = []
        print("\n" + "=" * 60)
        print("HITL APPROVAL REQUIRED")
        print("=" * 60)
        for intr in interrupts:
            value = getattr(intr, "value", intr)
            action_requests = value.get("action_requests", []) if isinstance(value, dict) else []
            if not action_requests:
                print(json.dumps(value, indent=2, default=str))
                choice = input("Decision ([a]pprove / [r]eject): ").strip().lower()
                decisions.append({"type": "approve" if choice.startswith("a") else "reject"})
                continue

            for req in action_requests:
                print(f"Tool: {req.get('name')}")
                print(f"Args: {json.dumps(req.get('args', {}), indent=2, default=str)}")
                choice = input("Decision ([a]pprove / [r]eject): ").strip().lower()
                if choice.startswith("a"):
                    decisions.append({"type": "approve"})
                else:
                    reason = input("Optional rejection feedback: ").strip()
                    decision: dict[str, Any] = {"type": "reject"}
                    if reason:
                        decision["message"] = reason
                    decisions.append(decision)

        result = agent.invoke(Command(resume={"decisions": decisions}), config=config)
    return result


def run_turn(agent: Any, user_text: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_text}]},
        config=config,
    )
    result = _handle_interrupts(agent, result, config)
    return _extract_last_ai_text(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Companion CRM Multi-Agent Harness CLI Demo")
    parser.add_argument("--thread-id", default=f"cli-{uuid.uuid4().hex[:8]}", help="Conversation thread ID")
    parser.add_argument("--model", default=None, help="Override default model (e.g., openai:gpt-4.1-mini)")
    parser.add_argument("--reasoning-model", default=None, help="Override reasoning model (e.g., openai:gpt-4.1)")
    parser.add_argument("--sqlite-checkpoints", action="store_true", help="Persist LangGraph checkpoints to SQLite")
    parser.add_argument("--prompt", default=None, help="Run a single prompt and exit")
    args = parser.parse_args()

    counts = seed_database()
    print(f"Companion CRM DB ready: {counts}")
    print(f"Thread ID: {args.thread_id}")

    agent = build_companion_agent(
        model=args.model,
        reasoning_model=args.reasoning_model,
        use_sqlite_checkpointer=args.sqlite_checkpoints,
    )

    if args.prompt:
        reply = run_turn(agent, args.prompt, args.thread_id)
        print(f"\nCompanion:\n{reply}\n")
        return

    print("Type your request (or 'exit' / 'quit' to stop).\n")
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        reply = run_turn(agent, user_input, args.thread_id)
        print(f"\nCompanion:\n{reply}\n")


if __name__ == "__main__":
    main()
