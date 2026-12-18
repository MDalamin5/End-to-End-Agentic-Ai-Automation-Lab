"""Outreach & email drafting tools for outreach_agent."""

from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.db import repositories as repo
from app.db.database import get_session


class CreateEmailDraftInput(BaseModel):
    contact_id: int
    subject: str = Field(..., min_length=2)
    body: str = Field(..., min_length=5)
    deal_id: Optional[int] = None


class ListEmailDraftsInput(BaseModel):
    status: Optional[Literal["draft", "pending_approval", "sent", "rejected"]] = None


class SendEmailInput(BaseModel):
    draft_id: int = Field(..., description="ID of an existing email draft to send.")


@tool("create_email_draft", args_schema=CreateEmailDraftInput)
def create_email_draft_tool(
    contact_id: int,
    subject: str,
    body: str,
    deal_id: Optional[int] = None,
) -> dict:
    """Create and save a personalized email draft for human review on the UI canvas (Tier 1 auto-execute)."""
    with get_session() as db:
        return repo.create_email_draft(db, contact_id=contact_id, subject=subject, body=body, deal_id=deal_id)


@tool("list_email_drafts", args_schema=ListEmailDraftsInput)
def list_email_drafts_tool(status: Optional[str] = None) -> list[dict]:
    """List saved email drafts, optionally filtered by status."""
    with get_session() as db:
        return repo.list_email_drafts(db, status=status)


@tool("send_email", args_schema=SendEmailInput)
def send_email_tool(draft_id: int) -> dict:
    """Send an approved email draft to the recipient (Tier 3 strict HITL action)."""
    with get_session() as db:
        return repo.send_email_draft(db, draft_id=draft_id)


OUTREACH_TOOLS = [
    create_email_draft_tool,
    list_email_drafts_tool,
    send_email_tool,
]
