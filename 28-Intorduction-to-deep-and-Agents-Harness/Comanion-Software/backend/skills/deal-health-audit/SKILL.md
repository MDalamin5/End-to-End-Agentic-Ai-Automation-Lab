---
name: deal-health-audit
description: Audit active B2B agency deals to detect stalled proposals, overdue close dates, missing next activities, and pipeline hygiene risks.
---

# Deal Health & Pipeline Audit (B2B Agency)

Use this skill in `pipeline_agent` when checking pipeline health, finding at-risk deals, or preparing weekly founder pipeline reviews.

## Step 1: Query Active Deals & Activities
Call `query_deals` (excluding `closed_won` and `closed_lost`) and `get_stale_deals`.

## Step 2: Classify Deal Risk Flags
Flag every active deal against `AGENTS.md` SLAs:
- **Stalled Proposal (High Risk):** `stage == "proposal_sent"` and `last_activity_at > 5 days ago`.
- **Stuck Negotiation (Critical Risk):** `stage == "negotiation"` and `last_activity_at > 2 days ago`.
- **Slipping Close Date:** `expected_close_date` is in the past or within 5 days while still in `discovery` or `proposal_sent`.
- **No Next Activity Planned:** Active deal has zero `planned` future activities.
- **Retainer Renewal Risk:** Active `closed_won` retainer with `renewal_date` within 30 days and no planned renewal/QBR call.

## Step 3: Recommend Concrete Recovery Actions
For every flagged deal, do not just list the problem — pair it with a specific action:
- Stalled proposal -> *"Call decision maker today; if budget is stuck, offer a Paid Discovery Sprint."*
- Slipping close date -> *"Confirm realistic close date and update `expected_close_date` (Tier 2 HITL)."*
- Missing next step -> *"Create a planned follow-up activity for today/tomorrow."*
