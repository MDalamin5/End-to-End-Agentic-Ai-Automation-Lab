"""Deterministic, idempotent B2B Agency seed dataset for Companion CRM."""

from datetime import date, datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.database import get_session, init_db
from app.db.models import Activity, Company, Contact, Deal, EmailDraft, Ticket


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def seed_database(session: Session | None = None, force: bool = False) -> dict[str, int]:
    """Seed the database with realistic Small B2B Agency data.

    Returns counts of seeded records. Idempotent unless force=True.
    """
    init_db()

    if session is not None:
        return _seed_in_session(session, force=force)

    with get_session() as db:
        return _seed_in_session(db, force=force)


def _seed_in_session(db: Session, force: bool = False) -> dict[str, int]:
    existing_companies = db.scalar(select(func.count(Company.id))) or 0
    if existing_companies > 0 and not force:
        return {
            "companies": existing_companies,
            "contacts": db.scalar(select(func.count(Contact.id))) or 0,
            "deals": db.scalar(select(func.count(Deal.id))) or 0,
            "tickets": db.scalar(select(func.count(Ticket.id))) or 0,
            "activities": db.scalar(select(func.count(Activity.id))) or 0,
        }

    if force:
        for model in (EmailDraft, Activity, Ticket, Deal, Contact, Company):
            db.query(model).delete()
        db.flush()

    now = _now()
    today = date.today()

    # 1. 8 Client & Prospect Companies (2 active retainers with low health / churn risk)
    companies = [
        Company(name="NovaTech SaaS", domain="novatech.io", industry="B2B SaaS", employee_count=45, arr=0.0, tier="mid", health_score=82),
        Company(name="Velvet & Vine DTC", domain="velvetvine.shop", industry="E-Commerce", employee_count=28, arr=72000.0, tier="smb", health_score=52),  # Low health retainer!
        Company(name="FinPulse Analytics", domain="finpulse.ai", industry="FinTech", employee_count=65, arr=108000.0, tier="mid", health_score=48),  # Low health retainer!
        Company(name="CloudBridge Ops", domain="cloudbridge.dev", industry="B2B SaaS", employee_count=35, arr=54000.0, tier="smb", health_score=88),
        Company(name="MedFlow Health", domain="medflow.health", industry="HealthTech", employee_count=90, arr=0.0, tier="mid", health_score=76),
        Company(name="Kinetix Robotics", domain="kinetix.tech", industry="Hardware/AI", employee_count=50, arr=0.0, tier="mid", health_score=80),
        Company(name="BrightCart Commerce", domain="brightcart.co", industry="E-Commerce", employee_count=18, arr=0.0, tier="smb", health_score=74),
        Company(name="PeakScale Logistics", domain="peakscale.com", industry="Logistics SaaS", employee_count=120, arr=96000.0, tier="enterprise", health_score=91),
    ]
    db.add_all(companies)
    db.flush()

    # 2. 15 Contacts (including 2 intentional near-duplicates for deduplication testing)
    contacts = [
        Contact(company_id=companies[0].id, full_name="Sarah Chen", email="sarah@novatech.io", phone="+1-415-555-0101", job_title="VP of Marketing", lead_score=88, lead_status="qualified"),
        Contact(company_id=companies[0].id, full_name="Sarah Chen", email="s.chen@novatech.io", phone="+1-415-555-0101", job_title="VP Marketing", lead_score=70, lead_status="new"),  # Duplicate #1
        Contact(company_id=companies[0].id, full_name="David Park", email="david@novatech.io", phone="+1-415-555-0102", job_title="CTO", lead_score=85, lead_status="qualified"),
        Contact(company_id=companies[1].id, full_name="Maya Lin", email="maya@velvetvine.shop", phone="+1-212-555-0103", job_title="Founder & CEO", lead_score=92, lead_status="qualified"),
        Contact(company_id=companies[1].id, full_name="Liam Brooks", email="liam@velvetvine.shop", phone="+1-212-555-0104", job_title="Head of Growth", lead_score=78, lead_status="qualified"),
        Contact(company_id=companies[2].id, full_name="Raj Patel", email="raj@finpulse.ai", phone="+1-646-555-0105", job_title="CTO", lead_score=95, lead_status="qualified"),
        Contact(company_id=companies[2].id, full_name="Elena Rostova", email="elena@finpulse.ai", phone="+1-646-555-0106", job_title="Head of Product", lead_score=82, lead_status="qualified"),
        Contact(company_id=companies[3].id, full_name="Marcus Vance", email="marcus@cloudbridge.dev", phone="+1-512-555-0107", job_title="CEO", lead_score=86, lead_status="qualified"),
        Contact(company_id=companies[4].id, full_name="Dr. Hannah Kim", email="hannah@medflow.health", phone="+1-617-555-0108", job_title="Co-Founder", lead_score=84, lead_status="qualified"),
        Contact(company_id=companies[4].id, full_name="Hannah Kim", email="h.kim@medflow.health", phone="+1-617-555-0108", job_title="Founder", lead_score=65, lead_status="new"),  # Duplicate #2
        Contact(company_id=companies[5].id, full_name="Omar Farooq", email="omar@kinetix.tech", phone="+1-408-555-0109", job_title="VP of Engineering", lead_score=79, lead_status="qualified"),
        Contact(company_id=companies[5].id, full_name="Chloe Bennett", email="chloe@kinetix.tech", phone="+1-408-555-0110", job_title="Marketing Manager", lead_score=58, lead_status="nurturing"),
        Contact(company_id=companies[6].id, full_name="Noah Alvarez", email="noah@brightcart.co", phone="+1-305-555-0111", job_title="Founder", lead_score=76, lead_status="new"),
        Contact(company_id=companies[7].id, full_name="Sophia Wright", email="sophia@peakscale.com", phone="+1-312-555-0112", job_title="CMO", lead_score=94, lead_status="qualified"),
        Contact(company_id=companies[7].id, full_name="Ethan Cole", email="ethan@peakscale.com", phone="+1-312-555-0113", job_title="Growth Coordinator", lead_score=38, lead_status="nurturing"),
    ]
    db.add_all(contacts)
    db.flush()

    # 3. 12 Agency Deals (3 stalled proposals >5 days, 2 retainers renewing within 30 days)
    deals = [
        # Stalled Proposal #1 (6 days silent)
        Deal(
            company_id=companies[0].id, contact_id=contacts[0].id,
            title="NovaTech Web Redesign & Conversion Overhaul", deal_type="project",
            amount=18000.0, stage="proposal_sent", probability=60, owner="founder",
            proposal_sent_at=now - timedelta(days=6),
            expected_close_date=today + timedelta(days=5),
            last_activity_at=now - timedelta(days=6),
        ),
        # Stalled Proposal #2 (9 days silent)
        Deal(
            company_id=companies[4].id, contact_id=contacts[8].id,
            title="MedFlow AI Patient Onboarding Workflow", deal_type="project",
            amount=28000.0, stage="proposal_sent", probability=50, owner="founder",
            proposal_sent_at=now - timedelta(days=9),
            expected_close_date=today + timedelta(days=10),
            last_activity_at=now - timedelta(days=9),
        ),
        # Stalled Proposal #3 (12 days silent)
        Deal(
            company_id=companies[5].id, contact_id=contacts[10].id,
            title="Kinetix Developer Docs & Product Launch Site", deal_type="project",
            amount=15000.0, stage="proposal_sent", probability=45, owner="founder",
            proposal_sent_at=now - timedelta(days=12),
            expected_close_date=today + timedelta(days=4),
            last_activity_at=now - timedelta(days=12),
        ),
        # Active Negotiation (closing soon, 3 days silent -> stale negotiation!)
        Deal(
            company_id=companies[0].id, contact_id=contacts[2].id,
            title="NovaTech AI Support Agent Integration", deal_type="project",
            amount=24000.0, stage="negotiation", probability=80, owner="founder",
            proposal_sent_at=now - timedelta(days=8),
            expected_close_date=today + timedelta(days=3),
            last_activity_at=now - timedelta(days=3),
        ),
        # Retainer #1 renewing in 18 days (Low health + urgent ticket!)
        Deal(
            company_id=companies[1].id, contact_id=contacts[3].id,
            title="Velvet & Vine Monthly Growth & CRO Retainer", deal_type="retainer",
            amount=6000.0, stage="closed_won", probability=100, owner="founder",
            expected_close_date=today - timedelta(days=160),
            renewal_date=today + timedelta(days=18),
            last_activity_at=now - timedelta(days=4),
        ),
        # Retainer #2 renewing in 24 days (Low health + urgent ticket!)
        Deal(
            company_id=companies[2].id, contact_id=contacts[5].id,
            title="FinPulse AI Engineering Retainer", deal_type="retainer",
            amount=9000.0, stage="closed_won", probability=100, owner="founder",
            expected_close_date=today - timedelta(days=150),
            renewal_date=today + timedelta(days=24),
            last_activity_at=now - timedelta(days=2),
        ),
        # Healthy Retainer #3
        Deal(
            company_id=companies[3].id, contact_id=contacts[7].id,
            title="CloudBridge Content & SEO Retainer", deal_type="retainer",
            amount=4500.0, stage="closed_won", probability=100, owner="founder",
            expected_close_date=today - timedelta(days=90),
            renewal_date=today + timedelta(days=85),
            last_activity_at=now - timedelta(days=1),
        ),
        # Healthy Enterprise Retainer #4
        Deal(
            company_id=companies[7].id, contact_id=contacts[13].id,
            title="PeakScale Full-Stack Brand & Demand Retainer", deal_type="retainer",
            amount=8000.0, stage="closed_won", probability=100, owner="founder",
            expected_close_date=today - timedelta(days=120),
            renewal_date=today + timedelta(days=60),
            last_activity_at=now - timedelta(hours=5),
        ),
        # Discovery Sprint
        Deal(
            company_id=companies[6].id, contact_id=contacts[12].id,
            title="BrightCart 2-Week Checkout Audit Sprint", deal_type="discovery_sprint",
            amount=3500.0, stage="discovery", probability=40, owner="founder",
            expected_close_date=today + timedelta(days=12),
            last_activity_at=now - timedelta(days=4),
        ),
        # Inbound Lead Deal
        Deal(
            company_id=companies[5].id, contact_id=contacts[11].id,
            title="Kinetix Paid Ads & Funnel Audit", deal_type="discovery_sprint",
            amount=3000.0, stage="inbound", probability=20, owner="founder",
            expected_close_date=today + timedelta(days=20),
            last_activity_at=now - timedelta(days=2),
        ),
        # Upsell Discovery on Healthy Account
        Deal(
            company_id=companies[7].id, contact_id=contacts[13].id,
            title="PeakScale Q1 AI Lead Routing Automation", deal_type="project",
            amount=22000.0, stage="discovery", probability=35, owner="founder",
            expected_close_date=today + timedelta(days=25),
            last_activity_at=now - timedelta(days=1),
        ),
        # Closed Lost (for win-rate calculation)
        Deal(
            company_id=companies[6].id, contact_id=contacts[12].id,
            title="BrightCart Full Replatforming", deal_type="project",
            amount=32000.0, stage="closed_lost", probability=0, owner="founder",
            expected_close_date=today - timedelta(days=20),
            last_activity_at=now - timedelta(days=20),
        ),
    ]
    db.add_all(deals)
    db.flush()

    # 4. 10 Delivery & Support Tickets (2 urgent tickets on high-value retainer clients)
    tickets = [
        Ticket(company_id=companies[1].id, contact_id=contacts[3].id, subject="Checkout tracking pixel broken after landing page deploy", description="Meta & GA4 conversion events stopped firing since yesterday evening.", priority="urgent", status="open", created_at=now - timedelta(hours=6)),
        Ticket(company_id=companies[2].id, contact_id=contacts[5].id, subject="Production RAG latency spiked above 8s", description="Enterprise demo tomorrow morning — search endpoint timing out for analysts.", priority="urgent", status="open", created_at=now - timedelta(hours=4)),
        Ticket(company_id=companies[1].id, contact_id=contacts[4].id, subject="Need updated Q4 campaign attribution sheet", description="Board deck needs last month's ROAS breakdown by Friday.", priority="high", status="in_progress", created_at=now - timedelta(days=2)),
        Ticket(company_id=companies[2].id, contact_id=contacts[6].id, subject="Role permissions bug on staging dashboard", description="Viewer role can see admin settings tab.", priority="high", status="open", created_at=now - timedelta(days=1)),
        Ticket(company_id=companies[3].id, contact_id=contacts[7].id, subject="Swap hero copy on pricing page", description="Minor headline tweak requested by sales team.", priority="low", status="open", created_at=now - timedelta(days=1)),
        Ticket(company_id=companies[7].id, contact_id=contacts[13].id, subject="Add HubSpot webhook sync for webinar leads", description="New webinar form needs routing to SDR slack channel.", priority="medium", status="in_progress", created_at=now - timedelta(days=2)),
        Ticket(company_id=companies[3].id, contact_id=contacts[7].id, subject="Monthly SEO keyword report export", description="Exported and shared via Notion.", priority="low", status="resolved", created_at=now - timedelta(days=7), resolved_at=now - timedelta(days=5)),
        Ticket(company_id=companies[7].id, contact_id=contacts[14].id, subject="Update UTM builder template", description="Added LinkedIn campaign parameters.", priority="low", status="resolved", created_at=now - timedelta(days=10), resolved_at=now - timedelta(days=8)),
        Ticket(company_id=companies[1].id, contact_id=contacts[4].id, subject="Mobile nav menu overlap on iOS Safari", description="Fixed sticky header z-index.", priority="medium", status="resolved", created_at=now - timedelta(days=12), resolved_at=now - timedelta(days=11)),
        Ticket(company_id=companies[2].id, contact_id=contacts[5].id, subject="Add rate limiting to webhook endpoint", description="Deployed Redis sliding window limiter.", priority="high", status="resolved", created_at=now - timedelta(days=15), resolved_at=now - timedelta(days=13)),
    ]
    db.add_all(tickets)
    db.flush()

    # 5. 20 Activities (3 completed today, 3 missed/overdue from yesterday, 3 planned for today/tomorrow, 11 historical)
    activities = [
        # --- 3 COMPLETED TODAY ---
        Activity(entity_type="deal", entity_id=deals[7].id, activity_type="meeting", summary="Weekly retainer sync with Sophia Wright (PeakScale)", outcome="Approved Q1 roadmap and asked for AI lead routing scope.", status="completed", due_at=now - timedelta(hours=5), completed_at=now - timedelta(hours=5)),
        Activity(entity_type="deal", entity_id=deals[6].id, activity_type="email", summary="Sent monthly SEO performance report to Marcus Vance", outcome="Client happy with 22% organic traffic lift.", status="completed", due_at=now - timedelta(hours=3), completed_at=now - timedelta(hours=3)),
        Activity(entity_type="contact", entity_id=contacts[12].id, activity_type="call", summary="Intro qualification call with Noah Alvarez (BrightCart)", outcome="Interested in $3.5k 2-week checkout audit sprint; asked for case study.", status="completed", due_at=now - timedelta(hours=1), completed_at=now - timedelta(hours=1)),

        # --- 3 MISSED / OVERDUE (Yesterday & 2 days ago) ---
        Activity(entity_type="deal", entity_id=deals[0].id, activity_type="call", summary="Follow-up call on NovaTech $18k Web Redesign proposal", outcome=None, status="missed", due_at=now - timedelta(days=1, hours=2)),
        Activity(entity_type="deal", entity_id=deals[1].id, activity_type="email", summary="Send Paid Discovery Sprint option to Dr. Hannah Kim (MedFlow)", outcome=None, status="missed", due_at=now - timedelta(days=1, hours=5)),
        Activity(entity_type="deal", entity_id=deals[3].id, activity_type="call", summary="Review contract redlines with David Park (NovaTech $24k AI Agent)", outcome=None, status="missed", due_at=now - timedelta(days=2)),

        # --- 3 PLANNED (Today & Tomorrow) ---
        Activity(entity_type="deal", entity_id=deals[2].id, activity_type="email", summary="Check in with Omar Farooq on Kinetix $15k Docs proposal", outcome=None, status="planned", due_at=now + timedelta(hours=3)),
        Activity(entity_type="deal", entity_id=deals[4].id, activity_type="call", summary="Retainer QBR & renewal prep with Maya Lin (Velvet & Vine)", outcome=None, status="planned", due_at=now + timedelta(days=1, hours=2)),
        Activity(entity_type="deal", entity_id=deals[10].id, activity_type="meeting", summary="Scope workshop for PeakScale $22k AI Lead Routing", outcome=None, status="planned", due_at=now + timedelta(days=1, hours=5)),

        # --- 11 HISTORICAL COMPLETED ACTIVITIES ---
        Activity(entity_type="deal", entity_id=deals[0].id, activity_type="email", summary="Sent $18k Web Redesign proposal & timeline to Sarah Chen", outcome="Sarah confirmed receipt.", status="completed", due_at=now - timedelta(days=6), completed_at=now - timedelta(days=6)),
        Activity(entity_type="deal", entity_id=deals[1].id, activity_type="email", summary="Delivered $28k AI Onboarding SOW to Dr. Hannah Kim", outcome="Reviewing with co-founder.", status="completed", due_at=now - timedelta(days=9), completed_at=now - timedelta(days=9)),
        Activity(entity_type="deal", entity_id=deals[2].id, activity_type="email", summary="Sent $15k Developer Docs proposal to Omar Farooq", outcome="No reply yet.", status="completed", due_at=now - timedelta(days=12), completed_at=now - timedelta(days=12)),
        Activity(entity_type="deal", entity_id=deals[3].id, activity_type="meeting", summary="Technical architecture review with David Park", outcome="Agreed on scope; negotiating payment terms.", status="completed", due_at=now - timedelta(days=3), completed_at=now - timedelta(days=3)),
        Activity(entity_type="deal", entity_id=deals[4].id, activity_type="call", summary="Bi-weekly CRO check-in with Maya Lin", outcome="Flagged concern about ad tracking setup.", status="completed", due_at=now - timedelta(days=4), completed_at=now - timedelta(days=4)),
        Activity(entity_type="deal", entity_id=deals[5].id, activity_type="call", summary="Sprint demo with Raj Patel (FinPulse)", outcome="Loved new UI; concerned about query speed.", status="completed", due_at=now - timedelta(days=2), completed_at=now - timedelta(days=2)),
        Activity(entity_type="company", entity_id=companies[0].id, activity_type="note", summary="NovaTech raised $4M Seed round — high urgency for Q1 launch", outcome=None, status="completed", due_at=now - timedelta(days=10), completed_at=now - timedelta(days=10)),
        Activity(entity_type="company", entity_id=companies[1].id, activity_type="note", summary="Velvet & Vine renewal coming up in 18 days — fix pixel issue ASAP", outcome=None, status="completed", due_at=now - timedelta(days=4), completed_at=now - timedelta(days=4)),
        Activity(entity_type="company", entity_id=companies[2].id, activity_type="note", summary="FinPulse CTO Raj is technical; appreciates direct latency benchmarks", outcome=None, status="completed", due_at=now - timedelta(days=7), completed_at=now - timedelta(days=7)),
        Activity(entity_type="deal", entity_id=deals[11].id, activity_type="call", summary="Loss debrief with Noah Alvarez on $32k replatforming", outcome="Too big upfront; open to smaller $3.5k discovery sprint.", status="completed", due_at=now - timedelta(days=20), completed_at=now - timedelta(days=20)),
        Activity(entity_type="contact", entity_id=contacts[11].id, activity_type="email", summary="Inbound inquiry from Chloe Bennett via agency website", outcome="Asked for paid ads audit pricing.", status="completed", due_at=now - timedelta(days=2), completed_at=now - timedelta(days=2)),
    ]
    db.add_all(activities)
    db.flush()

    return {
        "companies": len(companies),
        "contacts": len(contacts),
        "deals": len(deals),
        "tickets": len(tickets),
        "activities": len(activities),
    }


if __name__ == "__main__":
    counts = seed_database()
    print("Seeded Companion CRM database:", counts)
