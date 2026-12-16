---
name: outreach-playbook
description: Draft concise, founder-to-founder agency follow-up emails, stalled-proposal nudges, and Paid Discovery Sprint offers with mandatory HITL approval before sending.
---

# Outreach & Proposal Follow-Up Playbook (B2B Agency)

Use this skill in `outreach_agent` whenever drafting or queueing emails to prospects or clients.

## Step 1: Load Real Context
Always call `get_contact_context` and `get_deal_360` before drafting. Never use generic placeholders like `[Company Name]` or invent past conversations.

## Step 2: Match the Email Pattern
- **Day 2–5 Proposal Check-In:** Short, warm nudge asking if any scope or timeline questions came up; suggest a quick 10-minute walkthrough.
- **Day 5–10 Stalled Proposal Pivot:** Acknowledge they are busy; offer a low-friction alternative (e.g., *2-week Paid Discovery Sprint* or *fast-sign 10% incentive if kicking off this month*).
- **Missed Activity Apology / Recovery:** Own the delay directly in one line, deliver immediate value, and propose 2 concrete call slots.
- **Retainer Renewal / QBR Invite:** Highlight recent wins from activities and propose a 20-minute QBR before `renewal_date`.

## Step 3: Writing Rules
- **Under 120 words.**
- **1 clear CTA** (a specific question or 15-min call ask).
- **Founder-to-founder tone** — zero buzzwords (*"synergy"*, *"touching base"*, *"hope this email finds you well"*).

## Step 4: Safe Execution (Strict HITL)
1. Save the draft via `create_email_draft` (Tier 1 — auto-execute) so the user can review and edit it on the single-page UI canvas.
2. Only call `send_email` (Tier 3 — **Strict HITL Interrupt**) when the user asks to send, pausing for explicit **Approve / Edit / Reject**.
