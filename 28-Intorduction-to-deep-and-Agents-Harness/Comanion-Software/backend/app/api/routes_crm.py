"""Companion briefing, approvals, audit logs, and full CRM software CRUD endpoints."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import desc, func, select
from sqlalchemy.orm import joinedload

from app.api.runtime import runtime
from app.db import repositories as repo
from app.db.database import get_session
from app.db.models import (
    ActionRecommendation,
    Activity,
    AuditLog,
    Company,
    Contact,
    Deal,
    EmailDraft,
    Ticket,
)
from app.schemas.api import (
    ActivityCompleteRequest,
    ActivityCreate,
    ActivityUpdate,
    CompanyCreate,
    CompanyUpdate,
    CompanionSnoozeRequest,
    ContactCreate,
    ContactUpdate,
    DealCreate,
    DealUpdate,
    EmailDraftCreate,
    EmailDraftUpdate,
    PendingApprovalItem,
    TicketCreate,
    TicketUpdate,
)

router = APIRouter(prefix="/api/v1", tags=["crm"])


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _serialize_audit_log(log: AuditLog) -> dict[str, Any]:
    return {
        "id": log.id,
        "thread_id": log.thread_id,
        "actor": log.actor,
        "agent_name": log.agent_name,
        "tool_name": log.tool_name,
        "entity_type": log.entity_type,
        "entity_id": log.entity_id,
        "before": json.loads(log.before_json or "{}"),
        "after": json.loads(log.after_json or "{}"),
        "hitl_decision": log.hitl_decision,
        "created_at": log.created_at.isoformat() if log.created_at else None,
    }


def _build_briefing_payload(db: Any) -> dict[str, Any]:
    daily = repo.get_daily_activity_status(db)
    missed = repo.get_missed_activities(db)
    stale_deals = repo.get_stale_deals(db)
    urgent_tickets = repo.query_tickets(db, priority="urgent")
    open_urgent = [t for t in urgent_tickets if t["status"] != "resolved"]

    pending_recs = repo.list_pending_recommendations(db)
    now_recs = [r for r in pending_recs if r["horizon"] == "now"]
    today_recs = [r for r in pending_recs if r["horizon"] == "today"]
    tomorrow_recs = [r for r in pending_recs if r["horizon"] == "tomorrow"]

    return {
        "completed_today": daily["completed_today"],
        "completed_today_count": daily["completed_today_count"],
        "missed_overdue": missed,
        "missed_overdue_count": len(missed),
        "do_now": now_recs[0] if now_recs else (today_recs[0] if today_recs else None),
        "today_queue": now_recs[1:] + today_recs if now_recs else today_recs[1:],
        "tomorrow_plan": tomorrow_recs,
        "stale_deals_count": len(stale_deals),
        "urgent_tickets_count": len(open_urgent),
    }


# ---------------------------------------------------------------------------
# Companion Proactive Briefing & Hydration
# ---------------------------------------------------------------------------

@router.get("/companion/briefing")
def get_companion_briefing() -> dict[str, Any]:
    """Return the single-page Companion state: completed today, missed, Do Now / Today / Tomorrow."""
    with get_session() as db:
        return _build_briefing_payload(db)


@router.post("/companion/refresh")
def refresh_companion_briefing() -> dict[str, Any]:
    """Re-evaluate live CRM signals (urgent tickets, missed tasks, stale deals) and refresh recommendations."""
    with get_session() as db:
        existing = repo.list_pending_recommendations(db)
        existing_keys = {(r["entity_type"], r["entity_id"], r["action_type"]) for r in existing}
        created: list[dict[str, Any]] = []

        # 1. Urgent open retainer tickets -> Do Now (critical)
        for ticket in repo.query_tickets(db, priority="urgent"):
            if ticket["status"] == "resolved":
                continue
            key = ("company", ticket["company_id"], "escalate")
            if key not in existing_keys:
                created.append(
                    repo.save_action_recommendation(
                        db,
                        entity_type="company",
                        entity_id=ticket["company_id"],
                        horizon="now",
                        priority="critical",
                        action_type="escalate",
                        title=f"Resolve urgent ticket for {ticket['company_name']}: {ticket['subject']}",
                        rationale=f"Open urgent ticket #{ticket['id']} creates immediate retainer churn risk.",
                        coaching_notes="Pause any upsell pitch. Lead with founder accountability and a concrete fix ETA.",
                        recommended_offer="Complimentary priority engineering sprint / SLA credit if needed",
                        proposed_payload={"ticket_id": ticket["id"]},
                    )
                )
                existing_keys.add(key)

        # 2. Stale proposals -> Today (high)
        for deal in repo.get_stale_deals(db):
            key = ("deal", deal["id"], "call")
            if key not in existing_keys:
                horizon = "now" if not created and not existing else "today"
                created.append(
                    repo.save_action_recommendation(
                        db,
                        entity_type="deal",
                        entity_id=deal["id"],
                        horizon=horizon,
                        priority="high",
                        action_type="call",
                        title=f"Follow up on stalled {deal['stage']} deal: {deal['title']}",
                        rationale=f"Silent for {deal['days_since_activity']} days (${deal['amount']:,.0f} {deal['deal_type']}).",
                        coaching_notes="Confirm decision blocker, verify timeline, and offer a low-friction next step.",
                        recommended_offer="Offer a $2,500-$4,000 2-week Paid Discovery Sprint (0% discount) before any fast-sign discount.",
                        proposed_payload={"deal_id": deal["id"]},
                    )
                )
                existing_keys.add(key)

        # 3. Missed activities -> Tomorrow recovery if not already queued
        for act in repo.get_missed_activities(db)[:2]:
            key = (act["entity_type"], act["entity_id"], "create_activity")
            if key not in existing_keys:
                created.append(
                    repo.save_action_recommendation(
                        db,
                        entity_type=act["entity_type"],
                        entity_id=act["entity_id"],
                        horizon="tomorrow",
                        priority="medium",
                        action_type="create_activity",
                        title=f"Recover missed {act['activity_type']}: {act['summary']}",
                        rationale=f"Activity #{act['id']} was missed (due {act['due_at']}).",
                        coaching_notes="Send a short, human founder note acknowledging the delay and proposing two concrete times.",
                        recommended_offer="None needed",
                        proposed_payload={"missed_activity_id": act["id"]},
                    )
                )
                existing_keys.add(key)

        briefing = _build_briefing_payload(db)
        briefing["newly_created_count"] = len(created)
        return briefing


@router.post("/companion/actions/{action_id}/accept")
def accept_companion_action(action_id: int) -> dict[str, Any]:
    """Accept a recommendation and create the corresponding planned follow-up activity."""
    with get_session() as db:
        rec = db.get(ActionRecommendation, action_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Recommendation {action_id} not found")
        rec.status = "accepted"
        db.flush()

        activity_type = "call" if rec.action_type in {"call", "escalate"} else "email"
        due_offset_hours = 2 if rec.horizon == "now" else (6 if rec.horizon == "today" else 24)
        created_activity = repo.log_activity(
            db,
            entity_type=rec.entity_type,
            entity_id=rec.entity_id,
            activity_type=activity_type,
            summary=f"[Accepted Companion Action] {rec.title}",
            status="planned",
            due_at=_utcnow() + timedelta(hours=due_offset_hours),
        )
        return {
            "recommendation": repo.serialize_recommendation(rec),
            "created_activity": created_activity,
        }


@router.post("/companion/actions/{action_id}/snooze")
def snooze_companion_action(action_id: int, payload: CompanionSnoozeRequest | None = None) -> dict[str, Any]:
    """Snooze a recommendation to a later horizon (default: tomorrow)."""
    with get_session() as db:
        rec = db.get(ActionRecommendation, action_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Recommendation {action_id} not found")
        rec.status = "snoozed"
        rec.horizon = payload.horizon if payload else "tomorrow"
        db.flush()
        return repo.serialize_recommendation(rec)


@router.post("/companion/actions/{action_id}/dismiss")
def dismiss_companion_action(action_id: int) -> dict[str, Any]:
    """Dismiss a recommendation."""
    with get_session() as db:
        rec = db.get(ActionRecommendation, action_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Recommendation {action_id} not found")
        rec.status = "dismissed"
        db.flush()
        return repo.serialize_recommendation(rec)


@router.get("/approvals/pending", response_model=list[PendingApprovalItem])
def list_pending_approvals() -> list[PendingApprovalItem]:
    """List all currently paused HITL tool calls across active threads."""
    return runtime.list_pending_approvals()


@router.get("/crm/snapshot")
def get_crm_snapshot() -> dict[str, Any]:
    """Fast CRM summary counts and top pipeline metrics for initial UI load."""
    with get_session() as db:
        summary = repo.get_pipeline_summary(db)
        stale_deals = repo.get_stale_deals(db)
        urgent_tickets = [t for t in repo.query_tickets(db, priority="urgent") if t["status"] != "resolved"]
        pending_drafts = repo.list_email_drafts(db, status="draft")
        return {
            "companies_count": db.scalar(select(func.count(Company.id))) or 0,
            "contacts_count": db.scalar(select(func.count(Contact.id))) or 0,
            "open_deals_count": summary["open_deal_count"],
            "open_pipeline_value": summary["unweighted_open_pipeline"],
            "weighted_pipeline_value": summary["weighted_open_pipeline"],
            "retainer_mrr": summary["retainer_mrr"],
            "stale_deals_count": len(stale_deals),
            "urgent_tickets_count": len(urgent_tickets),
            "pending_drafts_count": len(pending_drafts),
            "pending_approvals_count": len(runtime.list_pending_approvals()),
        }


@router.get("/audit-logs")
def list_audit_logs(
    thread_id: str | None = None,
    entity_type: str | None = None,
    tool_name: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Paginated audit log history filterable by thread_id, entity_type, or tool_name."""
    with get_session() as db:
        stmt = select(AuditLog)
        if thread_id:
            stmt = stmt.where(AuditLog.thread_id == thread_id)
        if entity_type:
            stmt = stmt.where(AuditLog.entity_type == entity_type)
        if tool_name:
            stmt = stmt.where(AuditLog.tool_name == tool_name)

        total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
        rows = db.scalars(stmt.order_by(desc(AuditLog.created_at), desc(AuditLog.id)).offset(offset).limit(limit)).all()
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [_serialize_audit_log(r) for r in rows],
        }


# ---------------------------------------------------------------------------
# Full CRM Software CRUD Endpoints
# ---------------------------------------------------------------------------

@router.get("/companies")
def list_companies(tier: str | None = None, max_health: int | None = None) -> list[dict[str, Any]]:
    with get_session() as db:
        stmt = select(Company)
        if tier:
            stmt = stmt.where(Company.tier == tier)
        if max_health is not None:
            stmt = stmt.where(Company.health_score <= max_health)
        rows = db.scalars(stmt.order_by(Company.name)).all()
        return [repo.serialize_company(c) for c in rows]


@router.get("/companies/{company_id}")
def get_company(company_id: int) -> dict[str, Any]:
    with get_session() as db:
        data = repo.get_company_health(db, company_id)
        if "error" in data:
            raise HTTPException(status_code=404, detail=data["error"])
        return data


@router.post("/companies", status_code=201)
def create_company(payload: CompanyCreate) -> dict[str, Any]:
    with get_session() as db:
        company = Company(**payload.model_dump())
        db.add(company)
        db.flush()
        return repo.serialize_company(company)


@router.patch("/companies/{company_id}")
def update_company(company_id: int, payload: CompanyUpdate) -> dict[str, Any]:
    with get_session() as db:
        company = db.get(Company, company_id)
        if not company:
            raise HTTPException(status_code=404, detail=f"Company {company_id} not found")
        for key, value in payload.model_dump(exclude_unset=True).items():
            setattr(company, key, value)
        db.flush()
        return repo.serialize_company(company)


@router.get("/contacts")
def list_contacts(
    query: str | None = None,
    lead_status: str | None = None,
    min_score: int | None = None,
    limit: int = Query(default=25, ge=1, le=200),
) -> list[dict[str, Any]]:
    with get_session() as db:
        return repo.search_contacts(db, query=query, lead_status=lead_status, min_score=min_score, limit=limit)


@router.get("/contacts/{contact_id}")
def get_contact(contact_id: int) -> dict[str, Any]:
    with get_session() as db:
        data = repo.get_contact_context(db, contact_id)
        if "error" in data:
            raise HTTPException(status_code=404, detail=data["error"])
        return data


@router.post("/contacts", status_code=201)
def create_contact(payload: ContactCreate) -> dict[str, Any]:
    with get_session() as db:
        return repo.create_contact(db, **payload.model_dump())


@router.patch("/contacts/{contact_id}")
def update_contact(contact_id: int, payload: ContactUpdate) -> dict[str, Any]:
    with get_session() as db:
        contact = db.scalar(select(Contact).options(joinedload(Contact.company)).where(Contact.id == contact_id))
        if not contact:
            raise HTTPException(status_code=404, detail=f"Contact {contact_id} not found")
        for key, value in payload.model_dump(exclude_unset=True).items():
            setattr(contact, key, value)
        db.flush()
        return repo.serialize_contact(contact)


@router.get("/deals")
def list_deals(
    stage: str | None = None,
    deal_type: str | None = None,
    owner: str | None = None,
    stale_only: bool = False,
    include_closed: bool = True,
) -> list[dict[str, Any]]:
    with get_session() as db:
        if stale_only:
            return repo.get_stale_deals(db)
        return repo.query_deals(db, stage=stage, deal_type=deal_type, owner=owner, include_closed=include_closed)


@router.get("/deals/{deal_id}")
def get_deal(deal_id: int) -> dict[str, Any]:
    with get_session() as db:
        data = repo.get_deal_360(db, deal_id)
        if "error" in data:
            raise HTTPException(status_code=404, detail=data["error"])
        return data


@router.post("/deals", status_code=201)
def create_deal(payload: DealCreate) -> dict[str, Any]:
    with get_session() as db:
        deal = Deal(**payload.model_dump(), last_activity_at=_utcnow())
        db.add(deal)
        db.flush()
        loaded = db.scalar(
            select(Deal).options(joinedload(Deal.company), joinedload(Deal.contact)).where(Deal.id == deal.id)
        )
        return repo.serialize_deal(loaded or deal)


@router.patch("/deals/{deal_id}")
def update_deal(deal_id: int, payload: DealUpdate) -> dict[str, Any]:
    with get_session() as db:
        deal = db.scalar(select(Deal).options(joinedload(Deal.company), joinedload(Deal.contact)).where(Deal.id == deal_id))
        if not deal:
            raise HTTPException(status_code=404, detail=f"Deal {deal_id} not found")
        for key, value in payload.model_dump(exclude_unset=True).items():
            setattr(deal, key, value)
        deal.last_activity_at = _utcnow()
        db.flush()
        return repo.serialize_deal(deal)


@router.get("/activities")
def list_activities(
    status: str | None = None,
    entity_type: str | None = None,
    entity_id: int | None = None,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, Any]]:
    with get_session() as db:
        stmt = select(Activity)
        if status:
            stmt = stmt.where(Activity.status == status)
        if entity_type:
            stmt = stmt.where(Activity.entity_type == entity_type)
        if entity_id is not None:
            stmt = stmt.where(Activity.entity_id == entity_id)
        rows = db.scalars(stmt.order_by(desc(Activity.created_at), desc(Activity.id)).limit(limit)).all()
        return [repo.serialize_activity(a) for a in rows]


@router.post("/activities", status_code=201)
def create_activity(payload: ActivityCreate) -> dict[str, Any]:
    with get_session() as db:
        return repo.log_activity(db, **payload.model_dump())


@router.patch("/activities/{activity_id}")
def update_activity(activity_id: int, payload: ActivityUpdate) -> dict[str, Any]:
    with get_session() as db:
        act = db.get(Activity, activity_id)
        if not act:
            raise HTTPException(status_code=404, detail=f"Activity {activity_id} not found")
        updates = payload.model_dump(exclude_unset=True)
        for key, value in updates.items():
            setattr(act, key, value)
        if updates.get("status") == "completed" and act.completed_at is None:
            act.completed_at = _utcnow()
        db.flush()
        return repo.serialize_activity(act)


@router.delete("/activities/{activity_id}")
def delete_activity(activity_id: int) -> dict[str, Any]:
    with get_session() as db:
        act = db.get(Activity, activity_id)
        if not act:
            raise HTTPException(status_code=404, detail=f"Activity {activity_id} not found")
        db.delete(act)
        db.flush()
        return {"deleted": True, "id": activity_id}


@router.patch("/activities/{activity_id}/complete")
def complete_activity(activity_id: int, payload: ActivityCompleteRequest | None = None) -> dict[str, Any]:
    with get_session() as db:
        act = db.get(Activity, activity_id)
        if not act:
            raise HTTPException(status_code=404, detail=f"Activity {activity_id} not found")
        act.status = "completed"
        act.completed_at = _utcnow()
        if payload and payload.outcome is not None:
            act.outcome = payload.outcome
        db.flush()
        return repo.serialize_activity(act)


@router.get("/tickets")
def list_tickets(
    status: str | None = None,
    priority: str | None = None,
    company_id: int | None = None,
) -> list[dict[str, Any]]:
    with get_session() as db:
        return repo.query_tickets(db, status=status, priority=priority, company_id=company_id)


@router.post("/tickets", status_code=201)
def create_ticket(payload: TicketCreate) -> dict[str, Any]:
    with get_session() as db:
        return repo.create_ticket(db, **payload.model_dump())


@router.patch("/tickets/{ticket_id}")
def update_ticket(ticket_id: int, payload: TicketUpdate) -> dict[str, Any]:
    with get_session() as db:
        ticket = db.scalar(
            select(Ticket).options(joinedload(Ticket.company), joinedload(Ticket.contact)).where(Ticket.id == ticket_id)
        )
        if not ticket:
            raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
        updates = payload.model_dump(exclude_unset=True)
        if "priority" in updates:
            ticket.priority = updates["priority"]
        if "status" in updates:
            ticket.status = updates["status"]
            if updates["status"] == "resolved":
                ticket.resolved_at = _utcnow()
        db.flush()
        return repo.serialize_ticket(ticket)


@router.get("/email-drafts")
def list_email_drafts(status: str | None = None) -> list[dict[str, Any]]:
    with get_session() as db:
        return repo.list_email_drafts(db, status=status)


@router.post("/email-drafts", status_code=201)
def create_email_draft(payload: EmailDraftCreate) -> dict[str, Any]:
    with get_session() as db:
        result = repo.create_email_draft(db, **payload.model_dump())
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        return result


@router.patch("/email-drafts/{draft_id}")
def update_email_draft(draft_id: int, payload: EmailDraftUpdate) -> dict[str, Any]:
    with get_session() as db:
        draft = db.get(EmailDraft, draft_id)
        if not draft:
            raise HTTPException(status_code=404, detail=f"EmailDraft {draft_id} not found")
        for key, value in payload.model_dump(exclude_unset=True).items():
            setattr(draft, key, value)
        if draft.status == "sent" and draft.sent_at is None:
            draft.sent_at = _utcnow()
        db.flush()
        return repo.serialize_email_draft(draft)
