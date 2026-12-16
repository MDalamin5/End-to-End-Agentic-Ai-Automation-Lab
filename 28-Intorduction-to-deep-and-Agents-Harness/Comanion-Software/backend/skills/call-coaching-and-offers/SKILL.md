---
name: call-coaching-and-offers
description: Generate a concise pre-call brief, objection-handling script, and margin-safe discount or paid-discovery-sprint offer for B2B agency sales and renewal calls.
---

# Call Coaching & Offer Strategy (B2B Agency)

Use this skill whenever preparing a user for a sales call, stalled-proposal call, or retainer renewal call.

## Step 1: Pull Full Context
Before writing any coaching brief, call:
- `get_deal_360(deal_id)` (deal type, amount, stage, days since proposal/last activity, contact role).
- `query_tickets(company_id)` (check for any open delivery/support issues — NEVER blindside the founder on a call!).

## Step 2: Select the Right Offer Lever (Follow `AGENTS.md` Guardrails)
Choose the lowest-margin-loss lever that matches the deal situation:

| Situation | Recommended Offer Lever | Guardrail |
|---|---|---|
| Prospect loves the work, scared of $15k+ upfront commitment | **Paid Discovery Sprint ($2.5k–$4k, 2 weeks)** credited toward full build | Auto-suggest (0% discount) |
| Prospect has cashflow/timing friction | **Milestone Split (40/30/30)** instead of 50/50 upfront | Auto-suggest (0% discount) |
| Deal in `negotiation` or `proposal_sent` >5 days, close date this week | **Up to 10% Fast-Sign Discount** (give-get: must sign + deposit by Friday) | Founder/Rep level; **HITL required** before editing deal value |
| Retainer renewal or upsell | **10% off for 6-month lock-in** or 1 bonus strategy workshop | **HITL required** before changing retainer amount |
| Prospect demands >10% discount | Do NOT agree on the spot; trade scope instead or escalate | **Strict Manager HITL** required |

## Step 3: Format the Pre-Call Brief (Scannable in 20 Seconds)
1. **Call Goal:** One sentence (*"Get a yes/no on the $18k proposal or pivot to a $3k Paid Discovery Sprint"*).
2. **Watch-Outs:** Any open support/delivery tickets or missed promises from activities.
3. **3 Talking Points:**
   - Opener referencing last conversation/proposal.
   - Core value/ROI reminder.
   - Objection pivot + recommended offer.
4. **Post-Call Next Step:** Suggest the exact follow-up activity to log right after hanging up.
