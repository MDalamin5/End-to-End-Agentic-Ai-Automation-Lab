"""Pipeline & deal management tools for pipeline_agent."""

from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.db import repositories as repo
from app.db.database import get_session


class QueryDealsInput(BaseModel):
    stage: Optional[Literal["inbound", "discovery", "proposal_sent", "negotiation", "closed_won", "closed_lost"]] = None
    deal_type: Optional[Literal["project", "retainer", "discovery_sprint"]] = None
    min_amount: Optional[float] = Field(default=None, ge=0)
    owner: Optional[str] = None
    include_closed: bool = True
    limit: int = Field(default=30, ge=1, le=100)


class DealIdInput(BaseModel):
    deal_id: int


class StaleDealsInput(BaseModel):
    proposal_stale_days: int = Field(default=5, ge=1)
    negotiation_stale_days: int = Field(default=2, ge=1)
    discovery_stale_days: int = Field(default=3, ge=1)


class UpdateDealStageInput(BaseModel):
    deal_id: int
    new_stage: Literal["inbound", "discovery", "proposal_sent", "negotiation", "closed_won", "closed_lost"]
    probability: Optional[int] = Field(default=None, ge=0, le=100)


class UpdateDealValueInput(BaseModel):
    deal_id: int
    new_amount: float = Field(..., ge=0)


class LogActivityInput(BaseModel):
    entity_type: Literal["contact", "deal", "company"]
    entity_id: int
    activity_type: Literal["call", "email", "meeting", "note"]
    summary: str = Field(..., min_length=3)
    outcome: Optional[str] = None


@tool("query_deals", args_schema=QueryDealsInput)
def query_deals_tool(
    stage: Optional[str] = None,
    deal_type: Optional[str] = None,
    min_amount: Optional[float] = None,
    owner: Optional[str] = None,
    include_closed: bool = True,
    limit: int = 30,
) -> list[dict]:
    """Query agency deals by stage, type (project/retainer/discovery_sprint), amount, or owner."""
    with get_session() as db:
        return repo.query_deals(
            db,
            stage=stage,
            deal_type=deal_type,
            min_amount=min_amount,
            owner=owner,
            include_closed=include_closed,
            limit=limit,
        )


@tool("get_deal_360", args_schema=DealIdInput)
def get_deal_360_tool(deal_id: int) -> dict:
    """Retrieve complete context for a deal: company, contact, activities, open tickets, and email drafts."""
    with get_session() as db:
        return repo.get_deal_360(db, deal_id=deal_id)


@tool("get_stale_deals", args_schema=StaleDealsInput)
def get_stale_deals_tool(
    proposal_stale_days: int = 5,
    negotiation_stale_days: int = 2,
    discovery_stale_days: int = 3,
) -> list[dict]:
    """Find active deals violating agency follow-up SLAs (stalled proposals, silent negotiations, etc.)."""
    with get_session() as db:
        return repo.get_stale_deals(
            db,
            proposal_stale_days=proposal_stale_days,
            negotiation_stale_days=negotiation_stale_days,
            discovery_stale_days=discovery_stale_days,
        )


@tool("update_deal_stage", args_schema=UpdateDealStageInput)
def update_deal_stage_tool(deal_id: int, new_stage: str, probability: Optional[int] = None) -> dict:
    """Update a deal's stage and optional probability (Tier 2 HITL action)."""
    with get_session() as db:
        return repo.update_deal_stage(db, deal_id=deal_id, new_stage=new_stage, probability=probability)


@tool("update_deal_value", args_schema=UpdateDealValueInput)
def update_deal_value_tool(deal_id: int, new_amount: float) -> dict:
    """Update a deal's monetary amount, e.g., when applying an approved discount (Tier 2 HITL action)."""
    with get_session() as db:
        return repo.update_deal_value(db, deal_id=deal_id, new_amount=new_amount)


@tool("log_activity", args_schema=LogActivityInput)
def log_activity_tool(
    entity_type: str,
    entity_id: int,
    activity_type: str,
    summary: str,
    outcome: Optional[str] = None,
) -> dict:
    """Log a completed call, email, meeting, or note against a contact, deal, or company."""
    with get_session() as db:
        return repo.log_activity(
            db,
            entity_type=entity_type,
            entity_id=entity_id,
            activity_type=activity_type,
            summary=summary,
            outcome=outcome,
            status="completed",
        )


PIPELINE_TOOLS = [
    query_deals_tool,
    get_deal_360_tool,
    get_stale_deals_tool,
    update_deal_stage_tool,
    update_deal_value_tool,
    log_activity_tool,
]
