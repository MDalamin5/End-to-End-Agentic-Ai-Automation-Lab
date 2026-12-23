"""Streaming chat, HITL resume, and thread inspection endpoints."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langgraph.types import Command

from app.api.runtime import runtime
from app.schemas.api import (
    ChatStreamRequest,
    ResumeThreadRequest,
    ThreadStateResponse,
    ThreadSummary,
)

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post("/chat/stream")
def chat_stream(payload: ChatStreamRequest) -> StreamingResponse:
    """Stream agent planning, tool/subagent events, tokens, artifacts, and HITL interrupts via SSE."""
    thread_id = payload.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
    event_generator = runtime.stream_turn(
        thread_id=thread_id,
        user_role=payload.user_role,
        message=payload.message,
    )
    return StreamingResponse(
        event_generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Thread-Id": thread_id,
        },
    )


@router.post("/threads/{thread_id}/resume")
def resume_thread(thread_id: str, payload: ResumeThreadRequest) -> StreamingResponse:
    """Resume a paused HITL interrupt with approve, edit, or reject decision."""
    state = runtime.get_thread_state(thread_id)
    if not state.pending_interrupts:
        raise HTTPException(status_code=409, detail=f"Thread '{thread_id}' has no pending HITL interrupt.")

    decisions: list[dict[str, Any]] = []
    for pending in state.pending_interrupts:
        if payload.decision == "approve":
            decisions.append({"type": "approve"})
        elif payload.decision == "edit":
            if payload.edited_args is None:
                raise HTTPException(
                    status_code=422,
                    detail="edited_args is required when decision is 'edit'.",
                )
            decisions.append(
                {
                    "type": "edit",
                    "edited_action": {
                        "name": pending.tool_name,
                        "args": payload.edited_args,
                    },
                }
            )
        else:
            reject_decision: dict[str, Any] = {"type": "reject"}
            if payload.feedback:
                reject_decision["message"] = payload.feedback
            decisions.append(reject_decision)

    resume_cmd = Command(resume={"decisions": decisions})
    event_generator = runtime.stream_turn(
        thread_id=thread_id,
        user_role=payload.user_role,
        resume_command=resume_cmd,
    )
    return StreamingResponse(
        event_generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Thread-Id": thread_id,
        },
    )


@router.get("/threads", response_model=list[ThreadSummary])
def list_threads() -> list[ThreadSummary]:
    """List recent conversation threads."""
    return runtime.list_threads()


@router.get("/threads/{thread_id}/state", response_model=ThreadStateResponse)
def get_thread_state(thread_id: str) -> ThreadStateResponse:
    """Return message history, todos, and any active pending HITL interrupts for a thread."""
    return runtime.get_thread_state(thread_id)
