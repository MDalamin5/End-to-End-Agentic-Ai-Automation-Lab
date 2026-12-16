---
name: revenue-forecast
description: Run read-only SQL queries to compute B2B agency weighted pipeline forecasts, retainer MRR/ARR vs. project revenue breakdown, and save executive reports to /workspace/reports/.
---

# Agency Revenue & Pipeline Forecasting (B2B Agency)

Use this skill in `analytics_agent` whenever the founder asks for revenue forecasts, pipeline conversion, retainer vs. project mix, or monthly/quarterly executive summaries.

## Step 1: Query Real Data (Read-Only SQL Only)
Use `run_readonly_sql` (strict `SELECT` only, `LIMIT 100`) or `get_pipeline_summary`. Never estimate or invent figures.

## Step 2: Standard Agency Metrics to Calculate
1. **Weighted Open Pipeline:** `SUM(amount * probability / 100.0)` grouped by `stage` and `deal_type` (`project`, `retainer`, `discovery_sprint`).
2. **Committed Retainer MRR / ARR:** Active `closed_won` retainers + retainers renewing within 30 days (flagging any with `health_score < 60` as *At-Risk MRR*).
3. **Stalled Proposal Value:** Total dollar amount sitting in `proposal_sent` with `last_activity_at > 5 days ago`.
4. **Win Rate:** `closed_won / (closed_won + closed_lost)`.

## Step 3: Save Report Artifact & Summarize
1. Write a clean Markdown report to `/workspace/reports/forecast-YYYY-MM-DD.md` using `write_file` (keeps the main chat context clean and lets the UI render the full report on the canvas).
2. Return a concise 5-line executive summary to the Orchestrator highlighting:
   - Weighted pipeline total
   - At-risk stalled proposal value
   - Retainer renewal risk
   - Top 2 deals that move the needle most this month
