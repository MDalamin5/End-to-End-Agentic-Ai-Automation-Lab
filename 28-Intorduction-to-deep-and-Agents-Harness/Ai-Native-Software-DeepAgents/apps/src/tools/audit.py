"""The shop diary: every change (and every refused change) is written down as one line.

Analogy: a CCTV log for the shop's records. It is not needed to understand the agent;
it only answers "who changed what, and when?" afterwards. One JSON object per line.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "audit.jsonl"


def _path() -> Path:
    return Path(os.getenv("AUDIT_LOG_PATH", DEFAULT_PATH))


def _thread_id() -> str | None:
    try:
        from langgraph.config import get_config

        return get_config().get("configurable", {}).get("thread_id")
    except Exception:  # outside a graph run (unit tests, scripts)
        return None


def log_action(tool: str, args: dict, result: str, status: str,
               before=None, after=None, approved_by: str | None = None) -> None:
    """status: applied | rejected | declined."""
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "thread_id": _thread_id(),
        "tool": tool,
        "args": args,
        "status": status,
        "before": before,
        "after": after,
        "approved_by": approved_by,
        "result": result,
    }
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
