"""Shared agent runtime manager, thread registry, and SSE event formatting."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Iterator

from langgraph.types import Command

from app.agent.harness import build_companion_agent
from app.config import settings
from app.schemas.api import PendingApprovalItem, ThreadStateResponse, ThreadSummary
from app.schemas.artifacts import extract_ui_artifacts

TIER_3_TOOLS = {"send_email", "merge_contacts", "delete_record", "bulk_update_deals"}


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return str(content) if content is not None else ""


def _serialize_message(msg: Any) -> dict[str, Any]:
    return {
        "id": getattr(msg, "id", None),
        "type": getattr(msg, "type", "unknown"),
        "name": getattr(msg, "name", None),
        "content": _extract_text(getattr(msg, "content", "")),
        "tool_calls": getattr(msg, "tool_calls", []) or [],
    }


def _extract_pending_interrupts(snapshot: Any, thread_id: str) -> list[PendingApprovalItem]:
    """Extract pending HITL interrupts from a LangGraph StateSnapshot."""
    items: list[PendingApprovalItem] = []
    tasks = getattr(snapshot, "tasks", None) or ()
    for task in tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        for idx, intr in enumerate(interrupts):
            intr_id = str(getattr(intr, "id", None) or f"{thread_id}-{idx}")
            value = getattr(intr, "value", intr)
            action_requests = value.get("action_requests", []) if isinstance(value, dict) else []
            review_configs = value.get("review_configs", []) if isinstance(value, dict) else []
            if action_requests:
                for req_idx, req in enumerate(action_requests):
                    tool_name = str(req.get("name", "unknown_tool"))
                    args = req.get("args", {}) if isinstance(req.get("args"), dict) else {}
                    cfg = review_configs[req_idx] if req_idx < len(review_configs) else {}
                    allowed = cfg.get("allowed_decisions", ["approve", "edit", "reject"]) if isinstance(cfg, dict) else ["approve", "edit", "reject"]
                    items.append(
                        PendingApprovalItem(
                            interrupt_id=f"{intr_id}:{req_idx}" if len(action_requests) > 1 else intr_id,
                            thread_id=thread_id,
                            agent_name=str(getattr(task, "name", None) or "companion_crm_orchestrator"),
                            tool_name=tool_name,
                            risk_tier="tier_3" if tool_name in TIER_3_TOOLS else "tier_2",
                            args=args,
                            allowed_decisions=list(allowed),
                        )
                    )
            else:
                items.append(
                    PendingApprovalItem(
                        interrupt_id=intr_id,
                        thread_id=thread_id,
                        tool_name="unknown_tool",
                        risk_tier="tier_2",
                        args=value if isinstance(value, dict) else {"value": str(value)},
                    )
                )
    return items


class AgentRuntime:
    """Holds the compiled DeepAgents harness and tracks active conversation threads."""

    def __init__(self, agent: Any | None = None) -> None:
        self._agent: Any | None = agent
        self._threads: dict[str, dict[str, Any]] = {}

    def get_agent(self) -> Any:
        if self._agent is None:
            self._agent = build_companion_agent(
                use_sqlite_checkpointer=settings.use_sqlite_checkpointer,
                sqlite_checkpoint_path=settings.checkpoint_db_path,
            )
            self._hydrate_persisted_threads()
        return self._agent

    def _hydrate_persisted_threads(self) -> None:
        """Discover existing thread_ids stored in SqliteSaver after a restart."""
        checkpointer = getattr(self._agent, "checkpointer", None)
        conn = getattr(checkpointer, "conn", None)
        if conn is None:
            return
        try:
            rows = conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints ORDER BY checkpoint_id DESC LIMIT 50"
            ).fetchall()
            for (tid,) in rows:
                if tid and tid not in self._threads:
                    preview = ""
                    try:
                        state = self.get_thread_state(tid)
                        for m in state.messages:
                            if m.get("type") == "human" and m.get("content"):
                                preview = str(m["content"])[:160]
                                break
                    except Exception:
                        pass
                    self._threads[tid] = {
                        "thread_id": tid,
                        "last_message_preview": preview,
                        "updated_at": _utcnow_iso(),
                    }
        except Exception:
            return

    def set_agent(self, agent: Any) -> None:
        """Replace the compiled agent (useful for offline tests or custom models)."""
        self._agent = agent

    def register_thread(self, thread_id: str, preview: str = "") -> None:
        now = _utcnow_iso()
        entry = self._threads.get(thread_id, {"thread_id": thread_id, "created_at": now})
        if preview:
            entry["last_message_preview"] = preview[:160]
        entry["updated_at"] = now
        self._threads[thread_id] = entry

    def get_thread_state(self, thread_id: str) -> ThreadStateResponse:
        agent = self.get_agent()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = agent.get_state(config)
        values = getattr(snapshot, "values", None) or {}
        raw_messages = values.get("messages", []) or []
        todos = values.get("todos", []) or []
        pending = _extract_pending_interrupts(snapshot, thread_id)
        return ThreadStateResponse(
            thread_id=thread_id,
            messages=[_serialize_message(m) for m in raw_messages],
            todos=todos if isinstance(todos, list) else [],
            pending_interrupts=pending,
        )

    def list_threads(self) -> list[ThreadSummary]:
        summaries: list[ThreadSummary] = []
        for thread_id, meta in sorted(
            self._threads.items(),
            key=lambda item: item[1].get("updated_at", ""),
            reverse=True,
        ):
            try:
                state = self.get_thread_state(thread_id)
                msg_count = len(state.messages)
                has_interrupt = bool(state.pending_interrupts)
            except Exception:
                msg_count = 0
                has_interrupt = False
            summaries.append(
                ThreadSummary(
                    thread_id=thread_id,
                    last_message_preview=meta.get("last_message_preview", ""),
                    message_count=msg_count,
                    has_pending_interrupt=has_interrupt,
                    updated_at=meta.get("updated_at", _utcnow_iso()),
                )
            )
        return summaries

    def list_pending_approvals(self) -> list[PendingApprovalItem]:
        approvals: list[PendingApprovalItem] = []
        for thread_id in list(self._threads.keys()):
            try:
                state = self.get_thread_state(thread_id)
                approvals.extend(state.pending_interrupts)
            except Exception:
                continue
        return approvals

    def stream_turn(
        self,
        *,
        thread_id: str,
        user_role: str = "manager",
        message: str | None = None,
        resume_command: Command[Any] | None = None,
    ) -> Iterator[str]:
        """Run or resume a thread and yield typed SSE event strings."""
        agent = self.get_agent()
        run_id = uuid.uuid4().hex
        turn_kind = "hitl-resume" if resume_command is not None else "chat-turn"
        config = {
            "run_name": f"companion_crm.{turn_kind}",
            "tags": ["companion-crm", f"role:{user_role}", turn_kind],
            "metadata": {
                "app": "companion-crm",
                "thread_id": thread_id,
                "user_role": user_role,
                "run_id": run_id,
                "turn_kind": turn_kind,
            },
            "configurable": {
                "thread_id": thread_id,
                "user_role": user_role,
            },
        }
        if message is not None:
            self.register_thread(thread_id, preview=message)
            graph_input: Any = {"messages": [{"role": "user", "content": message}]}
        elif resume_command is not None:
            self.register_thread(thread_id)
            graph_input = resume_command
        else:
            raise ValueError("Either message or resume_command must be provided.")

        last_ai_text = ""

        for update in agent.stream(graph_input, config=config, stream_mode="updates"):
            if not isinstance(update, dict):
                continue

            for node_name, node_payload in update.items():
                if node_name == "__interrupt__":
                    continue
                if not isinstance(node_payload, dict):
                    continue

                if "todos" in node_payload and isinstance(node_payload["todos"], list):
                    yield format_sse("plan_update", {"todos": node_payload["todos"]})

                messages = node_payload.get("messages") or []
                if not isinstance(messages, list):
                    messages = [messages]

                for msg in messages:
                    msg_type = getattr(msg, "type", None)
                    if msg_type == "ai":
                        tool_calls = getattr(msg, "tool_calls", None) or []
                        for tc in tool_calls:
                            tc_name = tc.get("name", "")
                            tc_args = tc.get("args", {})
                            if tc_name == "task":
                                subagent_name = tc_args.get("subagent_type", "subagent")
                                yield format_sse(
                                    "subagent_event",
                                    {
                                        "agent": subagent_name,
                                        "status": "started",
                                        "summary": str(tc_args.get("description", ""))[:200],
                                    },
                                )
                            else:
                                yield format_sse(
                                    "tool_event",
                                    {"tool": tc_name, "status": "running", "args": tc_args},
                                )

                        text = _extract_text(getattr(msg, "content", ""))
                        if text:
                            last_ai_text = text
                            yield format_sse("token", {"content": text})

                    elif msg_type == "tool":
                        tool_name = getattr(msg, "name", "") or "tool"
                        if tool_name == "task":
                            yield format_sse(
                                "subagent_event",
                                {
                                    "agent": "subagent",
                                    "status": "completed",
                                    "summary": _extract_text(getattr(msg, "content", ""))[:200],
                                },
                            )
                        else:
                            yield format_sse(
                                "tool_event",
                                {"tool": tool_name, "status": "done"},
                            )

        # Emit any structured ui_artifact blocks parsed from the final AI message
        for artifact in extract_ui_artifacts(last_ai_text):
            yield format_sse("workspace_artifact", artifact.model_dump())

        # Check checkpoint state for any active HITL interrupts
        state = self.get_thread_state(thread_id)
        for pending in state.pending_interrupts:
            yield format_sse(
                "hitl_interrupt",
                {
                    "interrupt_id": pending.interrupt_id,
                    "thread_id": pending.thread_id,
                    "agent_name": pending.agent_name,
                    "tool": pending.tool_name,
                    "risk_tier": pending.risk_tier,
                    "args": pending.args,
                    "allowed_decisions": pending.allowed_decisions,
                },
            )

        yield format_sse(
            "done",
            {
                "thread_id": thread_id,
                "run_id": run_id,
                "has_pending_interrupt": bool(state.pending_interrupts),
            },
        )


runtime = AgentRuntime()

__all__ = ["AgentRuntime", "format_sse", "runtime"]
