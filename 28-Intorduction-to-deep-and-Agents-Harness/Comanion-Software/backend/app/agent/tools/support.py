"""Support, delivery ticket & churn-triage tools for support_agent."""

from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.db import repositories as repo
from app.db.database import get_session


class QueryTicketsInput(BaseModel):
    status: Optional[Literal["open", "in_progress", "escalated", "resolved"]] = None
    priority: Optional[Literal["low", "medium", "high", "urgent"]] = None
    company_id: Optional[int] = None


class CompanyIdInput(BaseModel):
    company_id: int


class CreateTicketInput(BaseModel):
    company_id: int
    contact_id: int
    subject: str = Field(..., min_length=3)
    description: str = Field(..., min_length=5)
    priority: Literal["low", "medium", "high", "urgent"] = "medium"


class UpdateTicketStatusInput(BaseModel):
    ticket_id: int
    new_status: Literal["open", "in_progress", "escalated", "resolved"]


@tool("query_tickets", args_schema=QueryTicketsInput)
def query_tickets_tool(
    status: Optional[str] = None,
    priority: Optional[str] = None,
    company_id: Optional[int] = None,
) -> list[dict]:
    """Query client delivery and support tickets by status, priority, or company."""
    with get_session() as db:
        return repo.query_tickets(db, status=status, priority=priority, company_id=company_id)


@tool("get_company_health", args_schema=CompanyIdInput)
def get_company_health_tool(company_id: int) -> dict:
    """Assess a client company's health score, open/urgent tickets, active retainers, and churn risk."""
    with get_session() as db:
        return repo.get_company_health(db, company_id=company_id)


@tool("create_ticket", args_schema=CreateTicketInput)
def create_ticket_tool(
    company_id: int,
    contact_id: int,
    subject: str,
    description: str,
    priority: str = "medium",
) -> dict:
    """Create a new delivery or support ticket for a client company."""
    with get_session() as db:
        return repo.create_ticket(
            db,
            company_id=company_id,
            contact_id=contact_id,
            subject=subject,
            description=description,
            priority=priority,
        )


@tool("update_ticket_status", args_schema=UpdateTicketStatusInput)
def update_ticket_status_tool(ticket_id: int, new_status: str) -> dict:
    """Update a ticket's status (e.g., escalate or resolve; Tier 2 HITL when escalating/resolving)."""
    with get_session() as db:
        return repo.update_ticket_status(db, ticket_id=ticket_id, new_status=new_status)


SUPPORT_TOOLS = [
    query_tickets_tool,
    get_company_health_tool,
    create_ticket_tool,
    update_ticket_status_tool,
]
