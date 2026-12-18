"""Proactive Companion ('Do This Next') tools for companion_coach_agent."""

from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.db import repositories as repo
from app.db.database import get_session


class SaveRecommendationInput(BaseModel):
    entity_type: Literal["contact", "deal", "company", "ticket"]
    entity_id: int
    horizon: Literal["now", "today", "tomorrow"]
    priority: Literal["critical", "high", "medium"]
    action_type: Literal["call", "email", "create_activity", "update_deal", "escalate"]
    title: str = Field(..., min_length=3)
    rationale: str = Field(..., min_length=5)
    coaching_notes: str = ""
    recommended_offer: str = "None needed"
    proposed_payload: dict[str, Any] = Field(default_factory=dict)


class CreatePlannedActivityInput(BaseModel):
    entity_type: Literal["contact", "deal", "company"]
    entity_id: int
    activity_type: Literal["call", "email", "meeting", "note"]
    summary: str = Field(..., min_length=3)
    due_in_hours: int = Field(default=2, ge=0, le=720, description="Hours from now when this activity is due.")


class ListRecommendationsInput(BaseModel):
    horizon: Optional[Literal["now", "today", "tomorrow"]] = None


@tool("get_daily_activity_status")
def get_daily_activity_status_tool() -> dict:
    """Get activities completed today plus planned activities for today and tomorrow."""
    with get_session() as db:
        return repo.get_daily_activity_status(db)


@tool("get_missed_activities")
def get_missed_activities_tool() -> list[dict]:
    """Return all missed or overdue activities that need immediate follow-up."""
    with get_session() as db:
        return repo.get_missed_activities(db)


@tool("save_action_recommendation", args_schema=SaveRecommendationInput)
def save_action_recommendation_tool(
    entity_type: str,
    entity_id: int,
    horizon: str,
    priority: str,
    action_type: str,
    title: str,
    rationale: str,
    coaching_notes: str = "",
    recommended_offer: str = "None needed",
    proposed_payload: Optional[dict[str, Any]] = None,
) -> dict:
    """Save a proactive 'Do This Next' recommendation card with call coaching and offer guidance."""
    with get_session() as db:
        return repo.save_action_recommendation(
            db,
            entity_type=entity_type,
            entity_id=entity_id,
            horizon=horizon,
            priority=priority,
            action_type=action_type,
            title=title,
            rationale=rationale,
            coaching_notes=coaching_notes,
            recommended_offer=recommended_offer,
            proposed_payload=proposed_payload or {},
        )


@tool("list_pending_recommendations", args_schema=ListRecommendationsInput)
def list_pending_recommendations_tool(horizon: Optional[str] = None) -> list[dict]:
    """List pending proactive action recommendations, optionally filtered by horizon (now/today/tomorrow)."""
    with get_session() as db:
        return repo.list_pending_recommendations(db, horizon=horizon)


@tool("create_planned_activity", args_schema=CreatePlannedActivityInput)
def create_planned_activity_tool(
    entity_type: str,
    entity_id: int,
    activity_type: str,
    summary: str,
    due_in_hours: int = 2,
) -> dict:
    """Create a new planned CRM activity (call, email, meeting, note) due in N hours."""
    due_at = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=due_in_hours)
    with get_session() as db:
        return repo.log_activity(
            db,
            entity_type=entity_type,
            entity_id=entity_id,
            activity_type=activity_type,
            summary=summary,
            status="planned",
            due_at=due_at,
        )


COMPANION_TOOLS = [
    get_daily_activity_status_tool,
    get_missed_activities_tool,
    save_action_recommendation_tool,
    list_pending_recommendations_tool,
    create_planned_activity_tool,
]
