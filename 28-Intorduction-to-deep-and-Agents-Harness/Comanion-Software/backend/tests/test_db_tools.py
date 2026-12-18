"""Unit & integration tests for Sprint 1: DB schema, agency seed data, repositories, and CRM tools."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select

from app.agent.tools import (
    ALL_CRM_TOOLS,
    ANALYTICS_TOOLS,
    COMPANION_TOOLS,
    LEAD_TOOLS,
    OUTREACH_TOOLS,
    PIPELINE_TOOLS,
    SUPPORT_TOOLS,
)
from app.agent.tools.analytics import get_pipeline_summary_tool, run_readonly_sql_tool
from app.agent.tools.companion import (
    create_planned_activity_tool,
    get_daily_activity_status_tool,
    get_missed_activities_tool,
    list_pending_recommendations_tool,
    save_action_recommendation_tool,
)
from app.agent.tools.leads import (
    create_contact_tool,
    find_duplicate_contacts_tool,
    get_contact_context_tool,
    merge_contacts_tool,
    search_contacts_tool,
    update_lead_score_tool,
)
from app.agent.tools.outreach import (
    create_email_draft_tool,
    list_email_drafts_tool,
    send_email_tool,
)
from app.agent.tools.pipeline import (
    get_deal_360_tool,
    get_stale_deals_tool,
    log_activity_tool,
    query_deals_tool,
    update_deal_stage_tool,
    update_deal_value_tool,
)
from app.agent.tools.support import (
    create_ticket_tool,
    get_company_health_tool,
    query_tickets_tool,
    update_ticket_status_tool,
)
from app.db.database import configure_database, get_session, init_db
from app.db.models import AuditLog
from app.db.seed import seed_database


@pytest.fixture(autouse=True)
def isolated_db():
    """Fresh in-memory SQLite DB seeded with B2B Agency data for every test."""
    configure_database("sqlite:///:memory:")
    init_db()
    seed_database(force=True)
    yield


def test_seed_counts_and_idempotency():
    counts_second = seed_database(force=False)
    assert counts_second == {
        "companies": 8,
        "contacts": 15,
        "deals": 12,
        "tickets": 10,
        "activities": 20,
    }


def test_tool_registry_completeness():
    assert len(ALL_CRM_TOOLS) == (
        len(COMPANION_TOOLS)
        + len(LEAD_TOOLS)
        + len(PIPELINE_TOOLS)
        + len(OUTREACH_TOOLS)
        + len(SUPPORT_TOOLS)
        + len(ANALYTICS_TOOLS)
    )
    assert len(ALL_CRM_TOOLS) == 26


def test_companion_daily_status_and_missed_activities():
    daily = get_daily_activity_status_tool.invoke({})
    assert daily["completed_today_count"] == 3
    assert len(daily["completed_today"]) == 3
    assert len(daily["planned_today"]) >= 1
    assert len(daily["planned_tomorrow"]) >= 1

    missed = get_missed_activities_tool.invoke({})
    assert len(missed) == 3
    assert all(m["status"] == "missed" for m in missed)


def test_companion_recommendations_and_planned_activity():
    rec = save_action_recommendation_tool.invoke(
        {
            "entity_type": "deal",
            "entity_id": 1,
            "horizon": "now",
            "priority": "critical",
            "action_type": "call",
            "title": "Call Sarah Chen on $18k NovaTech Redesign",
            "rationale": "Proposal sent 6 days ago; yesterday's follow-up was missed.",
            "coaching_notes": "Ask about scope blockers; pivot to 2-week Paid Discovery Sprint if needed.",
            "recommended_offer": "$3,000 2-week Paid Discovery Sprint (0% discount)",
            "proposed_payload": {"deal_id": 1, "activity_type": "call"},
        }
    )
    assert rec["horizon"] == "now"
    assert rec["status"] == "pending"

    pending_now = list_pending_recommendations_tool.invoke({"horizon": "now"})
    assert len(pending_now) == 1
    assert pending_now[0]["title"] == "Call Sarah Chen on $18k NovaTech Redesign"

    planned = create_planned_activity_tool.invoke(
        {
            "entity_type": "deal",
            "entity_id": 1,
            "activity_type": "call",
            "summary": "Follow-up call with Sarah Chen",
            "due_in_hours": 1,
        }
    )
    assert planned["status"] == "planned"


def test_lead_search_duplicates_and_merge():
    results = search_contacts_tool.invoke({"query": "NovaTech"})
    assert len(results) == 3

    dups = find_duplicate_contacts_tool.invoke({})
    assert len(dups) == 2
    dup_names = {d["normalized_name"] for d in dups}
    assert dup_names == {"sarah chen", "hannah kim"}

    # Merge Sarah Chen duplicate (id=2) into primary (id=1)
    sarah_group = next(d for d in dups if d["normalized_name"] == "sarah chen")
    primary_id = sarah_group["contacts"][0]["id"]
    dup_id = sarah_group["contacts"][1]["id"]
    merged = merge_contacts_tool.invoke({"primary_contact_id": primary_id, "duplicate_contact_id": dup_id})
    assert merged["removed_contact_id"] == dup_id

    # Only 1 duplicate group should remain
    dups_after = find_duplicate_contacts_tool.invoke({})
    assert len(dups_after) == 1

    # Create + score + context lookup
    created = create_contact_tool.invoke(
        {
            "company_id": 1,
            "full_name": "Jordan Lee",
            "email": "jordan@novatech.io",
            "job_title": "Head of Growth",
            "lead_score": 72,
            "lead_status": "nurturing",
        }
    )
    updated = update_lead_score_tool.invoke(
        {"contact_id": created["id"], "lead_score": 85, "lead_status": "qualified"}
    )
    assert updated["lead_score"] == 85
    assert updated["lead_status"] == "qualified"

    ctx = get_contact_context_tool.invoke({"contact_id": primary_id})
    assert ctx["company"]["name"] == "NovaTech SaaS"
    assert len(ctx["deals"]) >= 1


def test_pipeline_stale_deals_and_mutations_with_audit():
    stale = get_stale_deals_tool.invoke({})
    # 3 stalled proposals + 1 stale negotiation + 1 stale discovery + 1 stale inbound = 6
    stalled_proposals = [d for d in stale if d["stage"] == "proposal_sent"]
    assert len(stalled_proposals) == 3

    open_projects = query_deals_tool.invoke({"deal_type": "project", "include_closed": False})
    assert len(open_projects) == 5

    deal_id = stalled_proposals[0]["id"]
    deal_360 = get_deal_360_tool.invoke({"deal_id": deal_id})
    assert deal_360["deal"]["id"] == deal_id
    assert deal_360["company"] is not None

    staged = update_deal_stage_tool.invoke({"deal_id": deal_id, "new_stage": "negotiation", "probability": 75})
    assert staged["stage"] == "negotiation"
    assert staged["probability"] == 75

    discounted = update_deal_value_tool.invoke({"deal_id": deal_id, "new_amount": 16200.0})
    assert discounted["amount"] == 16200.0

    logged = log_activity_tool.invoke(
        {
            "entity_type": "deal",
            "entity_id": deal_id,
            "activity_type": "call",
            "summary": "Discussed 10% fast-sign incentive",
            "outcome": "Client agreed to review contract today",
        }
    )
    assert logged["status"] == "completed"

    with get_session() as db:
        audit_count = db.scalar(select(func.count(AuditLog.id)))
        assert audit_count >= 3


def test_outreach_draft_and_send():
    draft = create_email_draft_tool.invoke(
        {
            "contact_id": 1,
            "deal_id": 1,
            "subject": "Quick check-in on NovaTech redesign",
            "body": "Hi Sarah, any questions on the $18k proposal? Happy to do a 10-min call or start with a 2-week discovery sprint.",
        }
    )
    assert draft["status"] == "draft"
    assert draft["to_email"] == "sarah@novatech.io"

    drafts = list_email_drafts_tool.invoke({"status": "draft"})
    assert len(drafts) == 1

    sent = send_email_tool.invoke({"draft_id": draft["id"]})
    assert sent["status"] == "sent"
    assert sent["sent_at"] is not None


def test_support_tickets_and_churn_health():
    urgent = query_tickets_tool.invoke({"status": "open", "priority": "urgent"})
    assert len(urgent) == 2

    # Velvet & Vine (company_id=2) has health_score=52 and an urgent open ticket -> critical churn risk
    health = get_company_health_tool.invoke({"company_id": 2})
    assert health["churn_risk"] == "critical"
    assert health["urgent_ticket_count"] == 1
    assert len(health["active_retainers"]) == 1

    new_ticket = create_ticket_tool.invoke(
        {
            "company_id": 4,
            "contact_id": 8,
            "subject": "Sitemap XML missing new blog posts",
            "description": "New Q4 blog URLs are not appearing in sitemap.xml.",
            "priority": "medium",
        }
    )
    escalated = update_ticket_status_tool.invoke({"ticket_id": new_ticket["id"], "new_status": "escalated"})
    assert escalated["status"] == "escalated"


def test_analytics_summary_and_readonly_sql_guard():
    summary = get_pipeline_summary_tool.invoke({})
    assert summary["open_deal_count"] == 7
    assert summary["stalled_proposal_count"] == 3
    assert summary["stalled_proposal_value"] == 61000.0
    assert summary["retainer_mrr"] == 27500.0
    assert summary["retainers_renewing_30d"] == 2
    assert summary["at_risk_retainer_mrr"] == 15000.0

    # Valid SELECT query works
    res = run_readonly_sql_tool.invoke(
        {"sql": "SELECT stage, COUNT(*) AS cnt FROM deals GROUP BY stage ORDER BY cnt DESC"}
    )
    assert res["row_count"] >= 4
    assert "stage" in res["columns"]

    # Mutating / multi-statement SQL must be blocked
    for bad_sql in [
        "DELETE FROM deals",
        "DROP TABLE companies",
        "UPDATE deals SET amount = 0",
        "INSERT INTO companies (name, domain, industry) VALUES ('X', 'x.com', 'SaaS')",
        "SELECT * FROM deals; DROP TABLE deals",
        "PRAGMA table_info(deals)",
    ]:
        with pytest.raises(ValueError):
            run_readonly_sql_tool.invoke({"sql": bad_sql})
