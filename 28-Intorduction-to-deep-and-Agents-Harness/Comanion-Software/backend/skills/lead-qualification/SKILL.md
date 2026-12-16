---
name: lead-qualification
description: Score inbound and outbound B2B agency leads against the agency ICP, detect duplicate contacts, and assign lead status and next qualification steps.
---

# Lead Qualification & Deduplication (B2B Agency)

Use this skill in `lead_agent` whenever a new lead is added, enriched, or audited.

## Step 1: Check for Duplicates First
Always run `find_duplicate_contacts` (matching email, normalized name + company domain) before creating a new contact.
- If a duplicate exists: do NOT silently create a second record. Propose `merge_contacts` (Tier 3 HITL) with a clear before/after diff.

## Step 2: Score the Lead (0–100 Agency ICP Rubric)
Calculate `lead_score` from real CRM fields (never fabricate missing info):
- **Role / Decision Authority (0–30 pts):**
  - Founder / CEO / CTO / CMO / VP = +30
  - Head of Growth / Product / Engineering Manager = +20
  - Coordinator / Individual Contributor = +5
- **Company Fit (0–25 pts):**
  - Target industry (SaaS, E-Commerce, FinTech, HealthTech, funded startup) = +25
  - General SMB with clear digital need = +15
  - Non-fit / micro solo hobbyist = +0
- **Budget / Deal Size Signal (0–25 pts):**
  - Known budget >= $15k project or >= $5k/mo retainer = +25
  - Known budget $5k–$15k or Paid Discovery fit = +15
  - Unknown = +10 (flag to ask on discovery call)
- **Urgency / Engagement (0–20 pts):**
  - Inbound inquiry or referral = +20
  - Replied to outbound = +15
  - Cold / no engagement yet = +5

## Step 3: Assign Lead Status & Next Step
- **75–100 (`qualified`):** High priority — recommend booking a 15-minute discovery call within 24 hours.
- **45–74 (`nurturing`):** Medium priority — recommend a lightweight personalized intro email or case study share.
- **0–44 (`disqualified`):** Low fit — propose marking disqualified (**Tier 2 HITL** before disqualifying).
