---
name: next-best-action
description: Prioritize completed vs. missed agency activities, stalled proposals, urgent retainer tickets, and upcoming renewals into a clear Do Now, Today, and Tomorrow action queue.
---

# Next-Best-Action Prioritization (B2B Agency Companion)

Use this skill when generating or refreshing the user's daily Companion Briefing (`companion_coach_agent`), or whenever the user finishes an activity and asks *"what should I do next?"*.

## Step 1: Gather Live State (Never Guess)
Call tools to fetch:
1. `get_daily_activity_status` — Activities completed today + planned for today/tomorrow.
2. `get_missed_activities` — Overdue/missed activities from prior days.
3. `get_stale_deals` — Proposals silent >5 days, negotiation silent >2 days, discovery silent >3 days.
4. `query_tickets(status="open")` — Urgent/high-priority client delivery or support tickets.

## Step 2: Rank Actions by Agency Revenue & Retention Impact
Assign each candidate action a priority and horizon:

1. **CRITICAL (`horizon: "now"`) — Protect Existing Retainers & Hot Closings:**
   - Active retainer client with an `urgent` open ticket or `health_score < 60`.
   - `negotiation` deal closing within 7 days that has had no activity in >2 days.
   - Overdue/missed proposal follow-up for a deal `>= $10,000`.
2. **HIGH (`horizon: "today"`) — Recover Missed Activities & Stalled Proposals:**
   - Any `missed` activity from yesterday or earlier.
   - `proposal_sent` deals silent for 5+ days (load `call-coaching-and-offers` to attach a concrete offer lever).
   - `inbound` leads with `lead_score >= 70` waiting >24 hours.
3. **MEDIUM (`horizon: "tomorrow"`) — Proactive Pipeline & Renewal Prep:**
   - Retainers renewing within 30 days (schedule QBR/renewal call).
   - `discovery` deals needing a follow-up check-in or proposal draft.
   - High-potential leads needing enrichment or qualification.

## Step 3: Output Structure for Every Recommendation
Save each recommendation via `save_action_recommendation` with:
- **Title:** Imperative, specific (*"Call Sarah Chen at NovaTech — $18k Redesign Proposal"*).
- **Rationale:** Exact CRM facts (*"Proposal sent 6 days ago; yesterday's follow-up was missed; no open blockers."*).
- **Coaching Notes:** 2–3 bullet talking points + exact CTA.
- **Recommended Offer:** Specific lever from `AGENTS.md` (e.g., *"$3k 2-week Paid Discovery Sprint"* or *"10% fast-sign discount if signed by Friday"*), or `"None needed"` if not a price/stall situation.
- **Proposed Next Activity:** Concrete activity type (`call`, `email`, `meeting`) so the user can accept & create it in one click.

## Step 4: Chain-Reaction Rule
When the user completes activity #N:
- Acknowledge progress (*"3 activities completed today — great momentum"*).
- Immediately promote the next highest-priority item to `horizon: "now"`.
- If the completed activity had an outcome (e.g., *"client asked for revised pricing"*), immediately generate a follow-up recommendation (e.g., draft revised proposal or schedule decision call).
