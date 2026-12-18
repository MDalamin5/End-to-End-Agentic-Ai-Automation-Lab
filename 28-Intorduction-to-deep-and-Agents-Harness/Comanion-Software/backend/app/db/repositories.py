"""Shared CRM repository / service layer used by both REST APIs and DeepAgents tools."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, or_, select, text
from sqlalchemy.orm import Session, joinedload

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


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _iso(dt: datetime | date | None) -> str | None:
    return dt.isoformat() if dt is not None else None


# ---------------------------------------------------------------------------
# Serializers
# ---------------------------------------------------------------------------

def serialize_company(c: Company) -> dict[str, Any]:
    return {
        "id": c.id,
        "name": c.name,
        "domain": c.domain,
        "industry": c.industry,
        "employee_count": c.employee_count,
        "arr": c.arr,
        "tier": c.tier,
        "health_score": c.health_score,
        "created_at": _iso(c.created_at),
    }


def serialize_contact(c: Contact) -> dict[str, Any]:
    return {
        "id": c.id,
        "company_id": c.company_id,
        "company_name": c.company.name if c.company else None,
        "full_name": c.full_name,
        "email": c.email,
        "phone": c.phone,
        "job_title": c.job_title,
        "lead_score": c.lead_score,
        "lead_status": c.lead_status,
        "created_at": _iso(c.created_at),
    }


def serialize_deal(d: Deal) -> dict[str, Any]:
    now = _utcnow()
    days_since_activity = (now - d.last_activity_at).days if d.last_activity_at else 0
    return {
        "id": d.id,
        "company_id": d.company_id,
        "company_name": d.company.name if d.company else None,
        "contact_id": d.contact_id,
        "contact_name": d.contact.full_name if d.contact else None,
        "title": d.title,
        "deal_type": d.deal_type,
        "amount": d.amount,
        "stage": d.stage,
        "probability": d.probability,
        "owner": d.owner,
        "proposal_sent_at": _iso(d.proposal_sent_at),
        "expected_close_date": _iso(d.expected_close_date),
        "renewal_date": _iso(d.renewal_date),
        "last_activity_at": _iso(d.last_activity_at),
        "days_since_activity": days_since_activity,
        "created_at": _iso(d.created_at),
    }


def serialize_activity(a: Activity) -> dict[str, Any]:
    return {
        "id": a.id,
        "entity_type": a.entity_type,
        "entity_id": a.entity_id,
        "activity_type": a.activity_type,
        "summary": a.summary,
        "outcome": a.outcome,
        "status": a.status,
        "due_at": _iso(a.due_at),
        "completed_at": _iso(a.completed_at),
        "created_by": a.created_by,
        "created_at": _iso(a.created_at),
    }


def serialize_ticket(t: Ticket) -> dict[str, Any]:
    return {
        "id": t.id,
        "company_id": t.company_id,
        "company_name": t.company.name if t.company else None,
        "contact_id": t.contact_id,
        "contact_name": t.contact.full_name if t.contact else None,
        "subject": t.subject,
        "description": t.description,
        "priority": t.priority,
        "status": t.status,
        "created_at": _iso(t.created_at),
        "resolved_at": _iso(t.resolved_at),
    }


def serialize_email_draft(e: EmailDraft) -> dict[str, Any]:
    return {
        "id": e.id,
        "contact_id": e.contact_id,
        "deal_id": e.deal_id,
        "to_email": e.to_email,
        "subject": e.subject,
        "body": e.body,
        "status": e.status,
        "created_at": _iso(e.created_at),
        "sent_at": _iso(e.sent_at),
    }


def serialize_recommendation(r: ActionRecommendation) -> dict[str, Any]:
    return {
        "id": r.id,
        "entity_type": r.entity_type,
        "entity_id": r.entity_id,
        "horizon": r.horizon,
        "priority": r.priority,
        "action_type": r.action_type,
        "title": r.title,
        "rationale": r.rationale,
        "coaching_notes": r.coaching_notes,
        "recommended_offer": r.recommended_offer,
        "proposed_payload": json.loads(r.proposed_payload_json or "{}"),
        "status": r.status,
        "created_at": _iso(r.created_at),
    }


# ---------------------------------------------------------------------------
# Audit Logging
# ---------------------------------------------------------------------------

def record_audit_log(
    db: Session,
    *,
    tool_name: str,
    entity_type: str,
    entity_id: int | None,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
    thread_id: str = "system",
    actor: str = "founder",
    agent_name: str = "system",
    hitl_decision: str = "auto",
) -> AuditLog:
    entry = AuditLog(
        thread_id=thread_id,
        actor=actor,
        agent_name=agent_name,
        tool_name=tool_name,
        entity_type=entity_type,
        entity_id=entity_id,
        before_json=json.dumps(before or {}, default=str),
        after_json=json.dumps(after or {}, default=str),
        hitl_decision=hitl_decision,
    )
    db.add(entry)
    db.flush()
    return entry


# ---------------------------------------------------------------------------
# Leads & Contacts
# ---------------------------------------------------------------------------

def search_contacts(
    db: Session,
    query: str | None = None,
    lead_status: str | None = None,
    min_score: int | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    stmt = select(Contact).options(joinedload(Contact.company))
    if query:
        pattern = f"%{query.strip()}%"
        stmt = stmt.join(Company).where(
            or_(
                Contact.full_name.ilike(pattern),
                Contact.email.ilike(pattern),
                Contact.job_title.ilike(pattern),
                Company.name.ilike(pattern),
            )
        )
    if lead_status:
        stmt = stmt.where(Contact.lead_status == lead_status)
    if min_score is not None:
        stmt = stmt.where(Contact.lead_score >= min_score)
    stmt = stmt.order_by(Contact.lead_score.desc(), Contact.id.asc()).limit(limit)
    return [serialize_contact(c) for c in db.scalars(stmt).all()]


def create_contact(
    db: Session,
    *,
    company_id: int,
    full_name: str,
    email: str,
    phone: str | None = None,
    job_title: str = "",
    lead_score: int = 50,
    lead_status: str = "new",
) -> dict[str, Any]:
    contact = Contact(
        company_id=company_id,
        full_name=full_name.strip(),
        email=email.strip().lower(),
        phone=phone,
        job_title=job_title.strip(),
        lead_score=max(0, min(100, lead_score)),
        lead_status=lead_status,
    )
    db.add(contact)
    db.flush()
    db.refresh(contact)
    _ = contact.company
    data = serialize_contact(contact)
    record_audit_log(db, tool_name="create_contact", entity_type="contact", entity_id=contact.id, after=data)
    return data


def update_lead_score(
    db: Session,
    contact_id: int,
    lead_score: int,
    lead_status: str | None = None,
) -> dict[str, Any]:
    contact = db.get(Contact, contact_id)
    if not contact:
        raise ValueError(f"Contact {contact_id} not found")
    _ = contact.company
    before = serialize_contact(contact)
    contact.lead_score = max(0, min(100, lead_score))
    if lead_status is not None:
        contact.lead_status = lead_status
    db.flush()
    after = serialize_contact(contact)
    record_audit_log(
        db, tool_name="update_lead_score", entity_type="contact", entity_id=contact.id, before=before, after=after
    )
    return after


def find_duplicate_contacts(db: Session) -> list[dict[str, Any]]:
    """Detect near-duplicate contacts sharing normalized name (or phone) within the same company."""
    contacts = db.scalars(select(Contact).options(joinedload(Contact.company)).order_by(Contact.id.asc())).all()
    groups: dict[tuple[int, str], list[Contact]] = {}

    for c in contacts:
        norm_name = re.sub(r"^(dr|mr|ms|mrs)\.?\s+", "", c.full_name.strip().lower())
        norm_name = re.sub(r"\s+", " ", norm_name)
        key = (c.company_id, norm_name)
        groups.setdefault(key, []).append(c)

    duplicates: list[dict[str, Any]] = []
    for (company_id, norm_name), members in groups.items():
        if len(members) > 1:
            duplicates.append(
                {
                    "company_id": company_id,
                    "company_name": members[0].company.name if members[0].company else None,
                    "normalized_name": norm_name,
                    "contacts": [serialize_contact(m) for m in members],
                }
            )
    return duplicates


def merge_contacts(db: Session, primary_contact_id: int, duplicate_contact_id: int) -> dict[str, Any]:
    """Merge duplicate_contact_id into primary_contact_id, reassigning deals, tickets, drafts, and activities."""
    if primary_contact_id == duplicate_contact_id:
        raise ValueError("Cannot merge a contact with itself")

    primary = db.get(Contact, primary_contact_id)
    duplicate = db.get(Contact, duplicate_contact_id)
    if not primary or not duplicate:
        raise ValueError("Both primary_contact_id and duplicate_contact_id must exist")

    _ = primary.company
    _ = duplicate.company
    before = {"primary": serialize_contact(primary), "duplicate": serialize_contact(duplicate)}

    # Keep the higher lead_score and fill missing phone/title
    primary.lead_score = max(primary.lead_score, duplicate.lead_score)
    if not primary.phone and duplicate.phone:
        primary.phone = duplicate.phone
    if not primary.job_title and duplicate.job_title:
        primary.job_title = duplicate.job_title

    # Reassign foreign keys
    db.query(Deal).filter(Deal.contact_id == duplicate.id).update({"contact_id": primary.id})
    db.query(Ticket).filter(Ticket.contact_id == duplicate.id).update({"contact_id": primary.id})
    db.query(EmailDraft).filter(EmailDraft.contact_id == duplicate.id).update({"contact_id": primary.id})
    db.query(Activity).filter(
        Activity.entity_type == "contact", Activity.entity_id == duplicate.id
    ).update({"entity_id": primary.id})

    db.delete(duplicate)
    db.flush()

    after = serialize_contact(primary)
    record_audit_log(
        db, tool_name="merge_contacts", entity_type="contact", entity_id=primary.id, before=before, after=after
    )
    return {"merged_into": after, "removed_contact_id": duplicate_contact_id}


def get_contact_context(db: Session, contact_id: int) -> dict[str, Any]:
    contact = db.scalar(
        select(Contact).options(joinedload(Contact.company)).where(Contact.id == contact_id)
    )
    if not contact:
        raise ValueError(f"Contact {contact_id} not found")

    deals = db.scalars(
        select(Deal).options(joinedload(Deal.company), joinedload(Deal.contact)).where(Deal.contact_id == contact_id)
    ).all()
    tickets = db.scalars(
        select(Ticket).options(joinedload(Ticket.company), joinedload(Ticket.contact)).where(Ticket.contact_id == contact_id)
    ).all()
    activities = db.scalars(
        select(Activity)
        .where(Activity.entity_type == "contact", Activity.entity_id == contact_id)
        .order_by(Activity.created_at.desc())
        .limit(10)
    ).all()

    return {
        "contact": serialize_contact(contact),
        "company": serialize_company(contact.company) if contact.company else None,
        "deals": [serialize_deal(d) for d in deals],
        "tickets": [serialize_ticket(t) for t in tickets],
        "recent_activities": [serialize_activity(a) for a in activities],
    }


# ---------------------------------------------------------------------------
# Pipeline & Deals
# ---------------------------------------------------------------------------

def query_deals(
    db: Session,
    stage: str | None = None,
    deal_type: str | None = None,
    min_amount: float | None = None,
    owner: str | None = None,
    include_closed: bool = True,
    limit: int = 30,
) -> list[dict[str, Any]]:
    stmt = select(Deal).options(joinedload(Deal.company), joinedload(Deal.contact))
    if stage:
        stmt = stmt.where(Deal.stage == stage)
    elif not include_closed:
        stmt = stmt.where(Deal.stage.notin_(["closed_won", "closed_lost"]))
    if deal_type:
        stmt = stmt.where(Deal.deal_type == deal_type)
    if min_amount is not None:
        stmt = stmt.where(Deal.amount >= min_amount)
    if owner:
        stmt = stmt.where(Deal.owner == owner)
    stmt = stmt.order_by(Deal.amount.desc(), Deal.id.asc()).limit(limit)
    return [serialize_deal(d) for d in db.scalars(stmt).all()]


def get_deal_360(db: Session, deal_id: int) -> dict[str, Any]:
    deal = db.scalar(
        select(Deal).options(joinedload(Deal.company), joinedload(Deal.contact)).where(Deal.id == deal_id)
    )
    if not deal:
        raise ValueError(f"Deal {deal_id} not found")

    activities = db.scalars(
        select(Activity)
        .where(Activity.entity_type == "deal", Activity.entity_id == deal_id)
        .order_by(Activity.created_at.desc())
        .limit(15)
    ).all()
    open_tickets = db.scalars(
        select(Ticket)
        .options(joinedload(Ticket.company), joinedload(Ticket.contact))
        .where(Ticket.company_id == deal.company_id, Ticket.status != "resolved")
    ).all()
    drafts = db.scalars(
        select(EmailDraft).where(EmailDraft.deal_id == deal_id).order_by(EmailDraft.created_at.desc())
    ).all()

    return {
        "deal": serialize_deal(deal),
        "company": serialize_company(deal.company) if deal.company else None,
        "contact": serialize_contact(deal.contact) if deal.contact else None,
        "activities": [serialize_activity(a) for a in activities],
        "open_company_tickets": [serialize_ticket(t) for t in open_tickets],
        "email_drafts": [serialize_email_draft(e) for e in drafts],
    }


def get_stale_deals(
    db: Session,
    proposal_stale_days: int = 5,
    negotiation_stale_days: int = 2,
    discovery_stale_days: int = 3,
) -> list[dict[str, Any]]:
    """Return active deals violating agency follow-up SLAs from AGENTS.md."""
    now = _utcnow()
    active_deals = db.scalars(
        select(Deal)
        .options(joinedload(Deal.company), joinedload(Deal.contact))
        .where(Deal.stage.notin_(["closed_won", "closed_lost"]))
    ).all()

    stale: list[dict[str, Any]] = []
    thresholds = {
        "proposal_sent": proposal_stale_days,
        "negotiation": negotiation_stale_days,
        "discovery": discovery_stale_days,
        "inbound": 1,
    }
    for d in active_deals:
        days_silent = (now - d.last_activity_at).days if d.last_activity_at else 0
        limit_days = thresholds.get(d.stage, 5)
        if days_silent >= limit_days:
            item = serialize_deal(d)
            item["sla_threshold_days"] = limit_days
            item["days_overdue_sla"] = days_silent - limit_days
            stale.append(item)

    stale.sort(key=lambda x: (x["days_overdue_sla"], x["amount"]), reverse=True)
    return stale


def update_deal_stage(
    db: Session,
    deal_id: int,
    new_stage: str,
    probability: int | None = None,
) -> dict[str, Any]:
    valid_stages = {"inbound", "discovery", "proposal_sent", "negotiation", "closed_won", "closed_lost"}
    if new_stage not in valid_stages:
        raise ValueError(f"Invalid stage '{new_stage}'. Must be one of {sorted(valid_stages)}")

    deal = db.scalar(select(Deal).options(joinedload(Deal.company), joinedload(Deal.contact)).where(Deal.id == deal_id))
    if not deal:
        raise ValueError(f"Deal {deal_id} not found")

    before = serialize_deal(deal)
    deal.stage = new_stage
    if probability is not None:
        deal.probability = max(0, min(100, probability))
    if new_stage == "proposal_sent" and deal.proposal_sent_at is None:
        deal.proposal_sent_at = _utcnow()
    deal.last_activity_at = _utcnow()
    db.flush()

    after = serialize_deal(deal)
    record_audit_log(
        db, tool_name="update_deal_stage", entity_type="deal", entity_id=deal.id, before=before, after=after
    )
    return after


def update_deal_value(db: Session, deal_id: int, new_amount: float) -> dict[str, Any]:
    if new_amount < 0:
        raise ValueError("Deal amount cannot be negative")
    deal = db.scalar(select(Deal).options(joinedload(Deal.company), joinedload(Deal.contact)).where(Deal.id == deal_id))
    if not deal:
        raise ValueError(f"Deal {deal_id} not found")

    before = serialize_deal(deal)
    deal.amount = float(new_amount)
    deal.last_activity_at = _utcnow()
    db.flush()

    after = serialize_deal(deal)
    record_audit_log(
        db, tool_name="update_deal_value", entity_type="deal", entity_id=deal.id, before=before, after=after
    )
    return after


# ---------------------------------------------------------------------------
# Activities & Proactive Companion
# ---------------------------------------------------------------------------

def log_activity(
    db: Session,
    *,
    entity_type: str,
    entity_id: int,
    activity_type: str,
    summary: str,
    outcome: str | None = None,
    status: str = "completed",
    due_at: datetime | None = None,
    created_by: str = "founder",
) -> dict[str, Any]:
    now = _utcnow()
    activity = Activity(
        entity_type=entity_type,
        entity_id=entity_id,
        activity_type=activity_type,
        summary=summary.strip(),
        outcome=outcome,
        status=status,
        due_at=due_at or now,
        completed_at=now if status == "completed" else None,
        created_by=created_by,
    )
    db.add(activity)
    if entity_type == "deal" and status == "completed":
        deal = db.get(Deal, entity_id)
        if deal:
            deal.last_activity_at = now
    db.flush()
    data = serialize_activity(activity)
    record_audit_log(db, tool_name="log_activity", entity_type="activity", entity_id=activity.id, after=data)
    return data


def get_daily_activity_status(db: Session) -> dict[str, Any]:
    """Return completed today, planned today, and planned tomorrow activities."""
    now = _utcnow()
    start_of_today = datetime(now.year, now.month, now.day)
    start_of_tomorrow = start_of_today + timedelta(days=1)
    end_of_tomorrow = start_of_tomorrow + timedelta(days=1)

    completed_today = db.scalars(
        select(Activity)
        .where(Activity.status == "completed", Activity.completed_at >= start_of_today)
        .order_by(Activity.completed_at.desc())
    ).all()

    planned_today = db.scalars(
        select(Activity)
        .where(
            Activity.status == "planned",
            Activity.due_at >= start_of_today,
            Activity.due_at < start_of_tomorrow,
        )
        .order_by(Activity.due_at.asc())
    ).all()

    planned_tomorrow = db.scalars(
        select(Activity)
        .where(
            Activity.status == "planned",
            Activity.due_at >= start_of_tomorrow,
            Activity.due_at < end_of_tomorrow,
        )
        .order_by(Activity.due_at.asc())
    ).all()

    return {
        "completed_today_count": len(completed_today),
        "completed_today": [serialize_activity(a) for a in completed_today],
        "planned_today": [serialize_activity(a) for a in planned_today],
        "planned_tomorrow": [serialize_activity(a) for a in planned_tomorrow],
    }


def get_missed_activities(db: Session) -> list[dict[str, Any]]:
    """Return all missed activities or overdue planned activities."""
    now = _utcnow()
    stmt = (
        select(Activity)
        .where(
            or_(
                Activity.status == "missed",
                (Activity.status == "planned") & (Activity.due_at < now),
            )
        )
        .order_by(Activity.due_at.asc())
    )
    return [serialize_activity(a) for a in db.scalars(stmt).all()]


def save_action_recommendation(
    db: Session,
    *,
    entity_type: str,
    entity_id: int,
    horizon: str,
    priority: str,
    action_type: str,
    title: str,
    rationale: str,
    coaching_notes: str = "",
    recommended_offer: str = "None needed",
    proposed_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec = ActionRecommendation(
        entity_type=entity_type,
        entity_id=entity_id,
        horizon=horizon,
        priority=priority,
        action_type=action_type,
        title=title.strip(),
        rationale=rationale.strip(),
        coaching_notes=coaching_notes.strip(),
        recommended_offer=recommended_offer.strip(),
        proposed_payload_json=json.dumps(proposed_payload or {}, default=str),
        status="pending",
    )
    db.add(rec)
    db.flush()
    return serialize_recommendation(rec)


def list_pending_recommendations(db: Session, horizon: str | None = None) -> list[dict[str, Any]]:
    stmt = select(ActionRecommendation).where(ActionRecommendation.status == "pending")
    if horizon:
        stmt = stmt.where(ActionRecommendation.horizon == horizon)
    stmt = stmt.order_by(ActionRecommendation.id.desc())
    return [serialize_recommendation(r) for r in db.scalars(stmt).all()]


# ---------------------------------------------------------------------------
# Outreach & Email Drafts
# ---------------------------------------------------------------------------

def create_email_draft(
    db: Session,
    *,
    contact_id: int,
    subject: str,
    body: str,
    deal_id: int | None = None,
) -> dict[str, Any]:
    contact = db.get(Contact, contact_id)
    if not contact:
        raise ValueError(f"Contact {contact_id} not found")
    draft = EmailDraft(
        contact_id=contact_id,
        deal_id=deal_id,
        to_email=contact.email,
        subject=subject.strip(),
        body=body.strip(),
        status="draft",
    )
    db.add(draft)
    db.flush()
    data = serialize_email_draft(draft)
    record_audit_log(db, tool_name="create_email_draft", entity_type="email_draft", entity_id=draft.id, after=data)
    return data


def list_email_drafts(db: Session, status: str | None = None) -> list[dict[str, Any]]:
    stmt = select(EmailDraft).order_by(EmailDraft.created_at.desc())
    if status:
        stmt = stmt.where(EmailDraft.status == status)
    return [serialize_email_draft(e) for e in db.scalars(stmt).all()]


def send_email_draft(db: Session, draft_id: int) -> dict[str, Any]:
    """Simulate sending an approved email draft (Tier 3 HITL tool)."""
    draft = db.get(EmailDraft, draft_id)
    if not draft:
        raise ValueError(f"EmailDraft {draft_id} not found")
    before = serialize_email_draft(draft)
    draft.status = "sent"
    draft.sent_at = _utcnow()
    db.flush()
    after = serialize_email_draft(draft)
    record_audit_log(db, tool_name="send_email", entity_type="email_draft", entity_id=draft.id, before=before, after=after)
    return after


# ---------------------------------------------------------------------------
# Support & Tickets
# ---------------------------------------------------------------------------

def query_tickets(
    db: Session,
    status: str | None = None,
    priority: str | None = None,
    company_id: int | None = None,
) -> list[dict[str, Any]]:
    stmt = select(Ticket).options(joinedload(Ticket.company), joinedload(Ticket.contact))
    if status:
        stmt = stmt.where(Ticket.status == status)
    if priority:
        stmt = stmt.where(Ticket.priority == priority)
    if company_id is not None:
        stmt = stmt.where(Ticket.company_id == company_id)
    stmt = stmt.order_by(Ticket.created_at.desc())
    return [serialize_ticket(t) for t in db.scalars(stmt).all()]


def get_company_health(db: Session, company_id: int) -> dict[str, Any]:
    company = db.get(Company, company_id)
    if not company:
        raise ValueError(f"Company {company_id} not found")

    open_tickets = query_tickets(db, company_id=company_id)
    open_tickets = [t for t in open_tickets if t["status"] != "resolved"]
    urgent_count = sum(1 for t in open_tickets if t["priority"] == "urgent")

    retainers = db.scalars(
        select(Deal)
        .options(joinedload(Deal.company), joinedload(Deal.contact))
        .where(Deal.company_id == company_id, Deal.deal_type == "retainer", Deal.stage == "closed_won")
    ).all()

    churn_risk = "low"
    if company.health_score < 60 or (company.arr >= 36000 and urgent_count > 0):
        churn_risk = "critical"
    elif company.health_score < 75 or len(open_tickets) >= 2:
        churn_risk = "moderate"

    return {
        "company": serialize_company(company),
        "churn_risk": churn_risk,
        "urgent_ticket_count": urgent_count,
        "open_tickets": open_tickets,
        "active_retainers": [serialize_deal(r) for r in retainers],
    }


def create_ticket(
    db: Session,
    *,
    company_id: int,
    contact_id: int,
    subject: str,
    description: str,
    priority: str = "medium",
) -> dict[str, Any]:
    ticket = Ticket(
        company_id=company_id,
        contact_id=contact_id,
        subject=subject.strip(),
        description=description.strip(),
        priority=priority,
        status="open",
    )
    db.add(ticket)
    db.flush()
    _ = ticket.company
    _ = ticket.contact
    data = serialize_ticket(ticket)
    record_audit_log(db, tool_name="create_ticket", entity_type="ticket", entity_id=ticket.id, after=data)
    return data


def update_ticket_status(db: Session, ticket_id: int, new_status: str) -> dict[str, Any]:
    valid = {"open", "in_progress", "escalated", "resolved"}
    if new_status not in valid:
        raise ValueError(f"Invalid ticket status '{new_status}'. Must be one of {sorted(valid)}")
    ticket = db.scalar(
        select(Ticket).options(joinedload(Ticket.company), joinedload(Ticket.contact)).where(Ticket.id == ticket_id)
    )
    if not ticket:
        raise ValueError(f"Ticket {ticket_id} not found")
    before = serialize_ticket(ticket)
    ticket.status = new_status
    if new_status == "resolved":
        ticket.resolved_at = _utcnow()
    db.flush()
    after = serialize_ticket(ticket)
    record_audit_log(
        db, tool_name="update_ticket_status", entity_type="ticket", entity_id=ticket.id, before=before, after=after
    )
    return after


# ---------------------------------------------------------------------------
# Analytics & Safe Read-Only SQL
# ---------------------------------------------------------------------------

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)


def run_readonly_sql(db: Session, sql: str, max_rows: int = 100) -> dict[str, Any]:
    """Execute a strictly validated read-only SELECT query with row limit enforcement."""
    cleaned = sql.strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty")
    if ";" in cleaned.rstrip(";"):
        raise ValueError("Multiple SQL statements are not allowed")
    cleaned = cleaned.rstrip(";").strip()

    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only read-only SELECT (or WITH ... SELECT) queries are permitted")
    if _FORBIDDEN_SQL_PATTERN.search(cleaned):
        raise ValueError("Forbidden SQL keyword detected; only read-only SELECT queries are permitted")

    limited_sql = cleaned
    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, re.IGNORECASE):
        limited_sql = f"{cleaned} LIMIT {max_rows}"

    result = db.execute(text(limited_sql))
    columns = list(result.keys())
    rows = [dict(zip(columns, row)) for row in result.fetchmany(max_rows)]
    return {"columns": columns, "row_count": len(rows), "rows": rows}


def get_pipeline_summary(db: Session) -> dict[str, Any]:
    """Compute weighted open pipeline, retainer MRR/ARR, stalled proposal value, and win rate."""
    deals = db.scalars(select(Deal).options(joinedload(Deal.company))).all()
    now = _utcnow()
    today = date.today()

    open_deals = [d for d in deals if d.stage not in {"closed_won", "closed_lost"}]
    won_deals = [d for d in deals if d.stage == "closed_won"]
    lost_deals = [d for d in deals if d.stage == "closed_lost"]

    weighted_open = sum(d.amount * (d.probability / 100.0) for d in open_deals)
    unweighted_open = sum(d.amount for d in open_deals)
    stalled_proposals = [
        d for d in open_deals if d.stage == "proposal_sent" and d.last_activity_at and (now - d.last_activity_at).days >= 5
    ]

    active_retainers = [d for d in won_deals if d.deal_type == "retainer"]
    retainer_mrr = sum(d.amount for d in active_retainers)
    retainers_renewing_30d = [
        d for d in active_retainers if d.renewal_date and 0 <= (d.renewal_date - today).days <= 30
    ]
    at_risk_mrr = sum(d.amount for d in active_retainers if d.company and d.company.health_score < 60)

    closed_total = len(won_deals) + len(lost_deals)
    win_rate = round((len(won_deals) / closed_total) * 100.0, 1) if closed_total > 0 else 0.0

    by_stage: dict[str, dict[str, Any]] = {}
    for d in open_deals:
        bucket = by_stage.setdefault(d.stage, {"count": 0, "unweighted": 0.0, "weighted": 0.0})
        bucket["count"] += 1
        bucket["unweighted"] += d.amount
        bucket["weighted"] += d.amount * (d.probability / 100.0)

    return {
        "open_deal_count": len(open_deals),
        "unweighted_open_pipeline": round(unweighted_open, 2),
        "weighted_open_pipeline": round(weighted_open, 2),
        "stalled_proposal_count": len(stalled_proposals),
        "stalled_proposal_value": round(sum(d.amount for d in stalled_proposals), 2),
        "retainer_mrr": round(retainer_mrr, 2),
        "retainer_arr": round(retainer_mrr * 12, 2),
        "at_risk_retainer_mrr": round(at_risk_mrr, 2),
        "retainers_renewing_30d": len(retainers_renewing_30d),
        "win_rate_pct": win_rate,
        "by_stage": by_stage,
    }
