---
name: churn-triage
description: Correlate open client delivery/support tickets with agency retainer value, health scores, and renewal dates to flag churn risks and trigger founder escalations.
---

# Client Delivery & Retainer Churn Triage (B2B Agency)

Use this skill in `support_agent` when checking client health, triaging open tickets, or evaluating renewal risk.

## Step 1: Cross-Reference Tickets with Revenue
Call `query_tickets(status="open")` and `get_company_health(company_id)`.

## Step 2: Classify Churn Risk Level
- **CRITICAL CHURN RISK:** Active retainer client (`arr >= $36,000` or monthly retainer `>= $3,000/mo`) with:
  - 1+ `urgent` open ticket, **OR**
  - `health_score < 60`, **OR**
  - `renewal_date` within 30 days AND any unresolved `high`/`urgent` ticket.
- **MODERATE RISK:** Open `high` ticket unresolved for >3 days, or `health_score` between 60–75.
- **LOW RISK:** `low`/`medium` tickets on healthy accounts (`health_score >= 75`).

## Step 3: Required Actions
1. For **CRITICAL CHURN RISK**:
   - Explicitly warn the Orchestrator / Companion Coach to **pause any upsell pitch** on this account.
   - Recommend an immediate **Founder Check-In Call** (`horizon: "now"`) with a summary of the open ticket(s).
   - Propose escalating the ticket via `update_ticket_status(..., status="escalated")` (**Tier 2 HITL**).
2. Log triage summary via `log_activity` so the full team has visibility.
