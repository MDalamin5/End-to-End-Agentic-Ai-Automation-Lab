"""Custom DeepAgents middleware: AuditLogMiddleware and lightweight RBACMiddleware."""

from __future__ import annotations

import json
import logging
from typing import Any, Awaitable, Callable

from langchain.agents.middleware.types import AgentMiddleware, ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from app.db.database import get_session
from app.db.repositories import record_audit_log

logger = logging.getLogger(__name__)

# Tools whose executions are recorded in audit_logs: tool_name -> (entity_type, entity_id_arg)
MUTATING_TOOL_ENTITY_MAP: dict[str, tuple[str, str | None]] = {
    "create_contact": ("contact", None),
    "update_lead_score": ("contact", "contact_id"),
    "merge_contacts": ("contact", "primary_contact_id"),
    "update_deal_stage": ("deal", "deal_id"),
    "update_deal_value": ("deal", "deal_id"),
    "log_activity": ("activity", "entity_id"),
    "create_email_draft": ("email_draft", None),
    "send_email": ("email_draft", "draft_id"),
    "create_ticket": ("ticket", None),
    "update_ticket_status": ("ticket", "ticket_id"),
    "save_action_recommendation": ("action_recommendation", "entity_id"),
    "create_planned_activity": ("activity", "entity_id"),
}

HITL_GATED_TOOLS: set[str] = {
    "send_email",
    "merge_contacts",
    "update_deal_stage",
    "update_deal_value",
    "update_ticket_status",
}

# Manager-only tools blocked when configurable.user_role == "sales_rep"
MANAGER_ONLY_TOOLS: set[str] = {
    "merge_contacts",
    "delete_record",
    "bulk_update_deals",
}


def _extract_runtime_meta(request: ToolCallRequest) -> tuple[str, str, str]:
    """Return (thread_id, user_role, agent_name) from ToolCallRequest runtime config."""
    runtime = getattr(request, "runtime", None)
    config = getattr(runtime, "config", None) or {}
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    thread_id = str(configurable.get("thread_id", "system"))
    user_role = str(configurable.get("user_role", "manager"))
    metadata = config.get("metadata", {}) if isinstance(config, dict) else {}
    agent_name = str(metadata.get("lc_agent_name") or configurable.get("agent_name") or "companion_crm")
    return thread_id, user_role, agent_name


def _parse_tool_output(result: ToolMessage | Command[Any]) -> dict[str, Any]:
    if isinstance(result, ToolMessage):
        content = result.content
        if isinstance(content, str):
            try:
                parsed = json.loads(content)
                return parsed if isinstance(parsed, dict) else {"result": parsed}
            except json.JSONDecodeError:
                return {"content": content[:500]}
        return {"content": str(content)[:500]}
    return {"command": type(result).__name__}


def _extract_entity_id(args: dict[str, Any], after: dict[str, Any], id_arg: str | None) -> int | None:
    if id_arg and isinstance(args.get(id_arg), int):
        return int(args[id_arg])
    if isinstance(after.get("id"), int):
        return int(after["id"])
    return None


class RBACMiddleware(AgentMiddleware):
    """Lightweight v1 role guard blocking sales_rep from manager-only tools."""

    def __init__(
        self,
        *,
        manager_only_tools: set[str] | None = None,
        default_role: str = "manager",
    ) -> None:
        super().__init__()
        self.manager_only_tools = set(manager_only_tools or MANAGER_ONLY_TOOLS)
        self.default_role = default_role

    def _check_denied(self, request: ToolCallRequest) -> ToolMessage | None:
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name", ""))
        if tool_name not in self.manager_only_tools:
            return None

        _, user_role, _ = _extract_runtime_meta(request)
        effective_role = user_role or self.default_role
        if effective_role.lower() == "manager":
            return None

        payload = {
            "error": "forbidden",
            "tool": tool_name,
            "user_role": effective_role,
            "message": f"Role '{effective_role}' is not authorized to invoke '{tool_name}'. Manager role required.",
        }
        return ToolMessage(
            content=json.dumps(payload),
            tool_call_id=str(tool_call.get("id", "")),
            name=tool_name,
            status="error",
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        denied = self._check_denied(request)
        if denied is not None:
            return denied
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        denied = self._check_denied(request)
        if denied is not None:
            return denied
        return await handler(request)


class AuditLogMiddleware(AgentMiddleware):
    """Records mutating tool calls into the CRM audit_logs table."""

    def __init__(
        self,
        *,
        tracked_tools: dict[str, tuple[str, str | None]] | None = None,
        hitl_tools: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.tracked_tools = dict(tracked_tools or MUTATING_TOOL_ENTITY_MAP)
        self.hitl_tools = set(hitl_tools or HITL_GATED_TOOLS)

    def _log_if_tracked(
        self,
        request: ToolCallRequest,
        result: ToolMessage | Command[Any],
    ) -> None:
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name", ""))
        if tool_name not in self.tracked_tools:
            return

        entity_type, id_arg = self.tracked_tools[tool_name]
        args = tool_call.get("args") or {}
        if not isinstance(args, dict):
            args = {"raw_args": str(args)}

        after = _parse_tool_output(result)
        entity_id = _extract_entity_id(args, after, id_arg)
        thread_id, user_role, agent_name = _extract_runtime_meta(request)
        hitl_decision = "approved" if tool_name in self.hitl_tools else "auto"

        try:
            with get_session() as db:
                record_audit_log(
                    db,
                    tool_name=tool_name,
                    entity_type=entity_type,
                    entity_id=entity_id,
                    before={"args": args},
                    after=after,
                    thread_id=thread_id,
                    actor=user_role,
                    agent_name=agent_name,
                    hitl_decision=hitl_decision,
                )
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.warning("AuditLogMiddleware skipped DB log for %s: %s", tool_name, exc)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        result = handler(request)
        self._log_if_tracked(request, result)
        return result

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        result = await handler(request)
        self._log_if_tracked(request, result)
        return result


__all__ = [
    "AuditLogMiddleware",
    "HITL_GATED_TOOLS",
    "MANAGER_ONLY_TOOLS",
    "MUTATING_TOOL_ENTITY_MAP",
    "RBACMiddleware",
]
