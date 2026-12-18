"""Lead & contact management tools for lead_agent."""

from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.db import repositories as repo
from app.db.database import get_session


class SearchContactsInput(BaseModel):
    query: Optional[str] = Field(default=None, description="Search by name, email, job title, or company name.")
    lead_status: Optional[Literal["new", "qualified", "nurturing", "disqualified"]] = None
    min_score: Optional[int] = Field(default=None, ge=0, le=100)
    limit: int = Field(default=25, ge=1, le=100)


class CreateContactInput(BaseModel):
    company_id: int = Field(..., description="Existing company ID.")
    full_name: str = Field(..., min_length=1)
    email: str = Field(..., min_length=3)
    phone: Optional[str] = None
    job_title: str = ""
    lead_score: int = Field(default=50, ge=0, le=100)
    lead_status: Literal["new", "qualified", "nurturing", "disqualified"] = "new"


class UpdateLeadScoreInput(BaseModel):
    contact_id: int
    lead_score: int = Field(..., ge=0, le=100)
    lead_status: Optional[Literal["new", "qualified", "nurturing", "disqualified"]] = None


class MergeContactsInput(BaseModel):
    primary_contact_id: int = Field(..., description="Contact ID to keep.")
    duplicate_contact_id: int = Field(..., description="Duplicate contact ID to merge and remove.")


class ContactIdInput(BaseModel):
    contact_id: int


@tool("search_contacts", args_schema=SearchContactsInput)
def search_contacts_tool(
    query: Optional[str] = None,
    lead_status: Optional[str] = None,
    min_score: Optional[int] = None,
    limit: int = 25,
) -> list[dict]:
    """Search CRM contacts and leads by text, status, or minimum lead score."""
    with get_session() as db:
        return repo.search_contacts(db, query=query, lead_status=lead_status, min_score=min_score, limit=limit)


@tool("create_contact", args_schema=CreateContactInput)
def create_contact_tool(
    company_id: int,
    full_name: str,
    email: str,
    phone: Optional[str] = None,
    job_title: str = "",
    lead_score: int = 50,
    lead_status: str = "new",
) -> dict:
    """Create a new CRM contact under an existing company."""
    with get_session() as db:
        return repo.create_contact(
            db,
            company_id=company_id,
            full_name=full_name,
            email=email,
            phone=phone,
            job_title=job_title,
            lead_score=lead_score,
            lead_status=lead_status,
        )


@tool("update_lead_score", args_schema=UpdateLeadScoreInput)
def update_lead_score_tool(
    contact_id: int,
    lead_score: int,
    lead_status: Optional[str] = None,
) -> dict:
    """Update a contact's ICP lead score (0-100) and optionally their lead status."""
    with get_session() as db:
        return repo.update_lead_score(db, contact_id=contact_id, lead_score=lead_score, lead_status=lead_status)


@tool("find_duplicate_contacts")
def find_duplicate_contacts_tool() -> list[dict]:
    """Find near-duplicate contacts within the same company so they can be reviewed and merged."""
    with get_session() as db:
        return repo.find_duplicate_contacts(db)


@tool("merge_contacts", args_schema=MergeContactsInput)
def merge_contacts_tool(primary_contact_id: int, duplicate_contact_id: int) -> dict:
    """Merge a duplicate contact into a primary contact (Tier 3 HITL action)."""
    with get_session() as db:
        return repo.merge_contacts(db, primary_contact_id=primary_contact_id, duplicate_contact_id=duplicate_contact_id)


@tool("get_contact_context", args_schema=ContactIdInput)
def get_contact_context_tool(contact_id: int) -> dict:
    """Get full 360-degree context for a contact including company, deals, tickets, and recent activities."""
    with get_session() as db:
        return repo.get_contact_context(db, contact_id=contact_id)


LEAD_TOOLS = [
    search_contacts_tool,
    create_contact_tool,
    update_lead_score_tool,
    find_duplicate_contacts_tool,
    merge_contacts_tool,
    get_contact_context_tool,
]
