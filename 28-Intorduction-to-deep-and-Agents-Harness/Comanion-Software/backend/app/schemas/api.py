"""Pydantic v2 request and response schemas for Companion CRM FastAPI endpoints."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Streaming Chat & HITL Resume
# ---------------------------------------------------------------------------

class ChatStreamRequest(BaseModel):
    thread_id: str | None = Field(default=None, description="Existing or new conversation thread ID")
    message: str = Field(..., min_length=1, description="User prompt for the Companion Orchestrator")
    user_role: Literal["sales_rep", "manager"] = "manager"


class ResumeThreadRequest(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    edited_args: dict[str, Any] | None = None
    feedback: str | None = None
    user_role: Literal["sales_rep", "manager"] = "manager"


class PendingApprovalItem(BaseModel):
    interrupt_id: str
    thread_id: str
    agent_name: str = "companion_crm_orchestrator"
    tool_name: str
    risk_tier: Literal["tier_2", "tier_3"] = "tier_2"
    args: dict[str, Any] = Field(default_factory=dict)
    allowed_decisions: list[str] = Field(default_factory=lambda: ["approve", "edit", "reject"])


class ThreadSummary(BaseModel):
    thread_id: str
    last_message_preview: str = ""
    message_count: int = 0
    has_pending_interrupt: bool = False
    updated_at: str


class ThreadStateResponse(BaseModel):
    thread_id: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    todos: list[dict[str, Any]] = Field(default_factory=list)
    pending_interrupts: list[PendingApprovalItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Companion Proactive Briefing
# ---------------------------------------------------------------------------

class CompanionSnoozeRequest(BaseModel):
    horizon: Literal["today", "tomorrow"] = "tomorrow"


# ---------------------------------------------------------------------------
# Full CRM Software CRUD Schemas
# ---------------------------------------------------------------------------

class CompanyCreate(BaseModel):
    name: str = Field(..., min_length=1)
    domain: str = ""
    industry: str = ""
    employee_count: int = 10
    arr: float = 0.0
    tier: Literal["smb", "mid", "enterprise"] = "smb"
    health_score: int = Field(default=75, ge=0, le=100)


class CompanyUpdate(BaseModel):
    name: str | None = None
    domain: str | None = None
    industry: str | None = None
    employee_count: int | None = None
    arr: float | None = None
    tier: Literal["smb", "mid", "enterprise"] | None = None
    health_score: int | None = Field(default=None, ge=0, le=100)


class ContactCreate(BaseModel):
    company_id: int
    full_name: str = Field(..., min_length=1)
    email: str = Field(..., min_length=3)
    phone: str | None = None
    job_title: str = ""
    lead_score: int = Field(default=50, ge=0, le=100)
    lead_status: Literal["new", "qualified", "nurturing", "disqualified"] = "new"


class ContactUpdate(BaseModel):
    full_name: str | None = None
    phone: str | None = None
    job_title: str | None = None
    lead_score: int | None = Field(default=None, ge=0, le=100)
    lead_status: Literal["new", "qualified", "nurturing", "disqualified"] | None = None


class DealCreate(BaseModel):
    company_id: int
    contact_id: int
    title: str = Field(..., min_length=1)
    deal_type: Literal["project", "retainer", "discovery_sprint"] = "project"
    amount: float = Field(..., ge=0)
    stage: Literal["inbound", "discovery", "proposal_sent", "negotiation", "closed_won", "closed_lost"] = "inbound"
    probability: int = Field(default=20, ge=0, le=100)
    owner: str = "founder"
    expected_close_date: date | None = None
    renewal_date: date | None = None


class DealUpdate(BaseModel):
    title: str | None = None
    deal_type: Literal["project", "retainer", "discovery_sprint"] | None = None
    amount: float | None = Field(default=None, ge=0)
    stage: Literal["inbound", "discovery", "proposal_sent", "negotiation", "closed_won", "closed_lost"] | None = None
    probability: int | None = Field(default=None, ge=0, le=100)
    owner: str | None = None
    expected_close_date: date | None = None
    renewal_date: date | None = None


class ActivityCreate(BaseModel):
    entity_type: Literal["contact", "deal", "company"]
    entity_id: int
    activity_type: Literal["call", "email", "meeting", "note", "task", "site_visit"] = "call"
    summary: str = Field(..., min_length=1)
    outcome: str | None = None
    status: Literal["planned", "pending_review", "completed", "missed"] = "planned"
    due_at: datetime | None = None
    created_by: str = "founder"


class ActivityUpdate(BaseModel):
    activity_type: Literal["call", "email", "meeting", "note", "task", "site_visit"] | None = None
    summary: str | None = None
    outcome: str | None = None
    status: Literal["planned", "pending_review", "completed", "missed"] | None = None
    due_at: datetime | None = None


class ActivityCompleteRequest(BaseModel):
    outcome: str | None = None


class WorkspaceUploadRequest(BaseModel):
    folder: str = Field(default="documents", min_length=1)
    filename: str = Field(..., min_length=1)
    content_base64: str = Field(..., min_length=1)


class TicketCreate(BaseModel):
    company_id: int
    contact_id: int
    subject: str = Field(..., min_length=1)
    description: str = ""
    priority: Literal["low", "medium", "high", "urgent"] = "medium"


class TicketUpdate(BaseModel):
    priority: Literal["low", "medium", "high", "urgent"] | None = None
    status: Literal["open", "in_progress", "escalated", "resolved"] | None = None


class EmailDraftCreate(BaseModel):
    contact_id: int
    deal_id: int | None = None
    subject: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)


class EmailDraftUpdate(BaseModel):
    subject: str | None = None
    body: str | None = None
    status: Literal["draft", "pending_approval", "sent", "rejected"] | None = None
