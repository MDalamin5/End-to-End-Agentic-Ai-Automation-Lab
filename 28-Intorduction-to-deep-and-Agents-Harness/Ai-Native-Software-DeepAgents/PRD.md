# PRD: AI-Native Storefront Operator (Deep Agent)

| | |
|---|---|
| Status | Draft v0.1 |
| Owner | Md Al Amin |
| Code | `apps/src` (deep agent), `storefront/` (future UI/backend) |

## 1. Problem Statement

Small and mid-size e-commerce owners (1–10 staff) run their business through many disconnected admin screens: product catalog, inventory, orders, customers, and reports. A routine morning involves:

1. Opening the orders page, filtering by pending, and checking each order.
2. Switching to inventory to see whether the ordered items are in stock.
3. Exporting a report to find low-stock items, then contacting suppliers.
4. Updating order statuses one at a time, and answering "how did we do this week?" by hand in a spreadsheet.

**Business impact (assumptions to validate with real merchants):**
- Owners spend 2–3 hours/day on repetitive back-office navigation instead of growth work.
- Stock-outs go unnoticed until a customer orders, causing cancellations, refunds and lost repeat purchases.
- Hiring an ops assistant is too expensive; existing dashboards are too rigid to answer ad-hoc questions ("which pending orders can't be fulfilled with current stock?").

**Core insight:** the work is not hard, it is *multi-step and cross-system*. That is exactly what a planning, tool-using deep agent does well, and what a form-based dashboard does poorly.

## 2. Vision

The entire store is operated from **one chat window**. The owner states an outcome ("restock everything that's low and tell me the cost"); the agent plans, reads live data, takes actions, and reports back, asking for confirmation only when an action is risky.

## 3. Target Users

| Persona | Needs |
|---|---|
| **Store owner (primary)** | Fast answers, one-sentence commands, control over risky actions |
| **Ops/fulfilment staff** | Bulk status updates, "what do I ship today" lists |
| **Support agent** | Look up a customer and their orders without hopping screens |

## 4. Goals and Non-Goals

**Goals (v1)**
- G1. Any read task (catalog, stock, orders, customers, sales) answerable in chat in under 10 s.
- G2. Multi-step workflows completed from a single instruction, with a visible plan.
- G3. Human-in-the-loop confirmation for every destructive or money-affecting action.
- G4. Zero invented data: every figure comes from a tool call.

**Non-Goals (v1)**
- Payment processing or issuing real refunds.
- Autonomous actions with no owner present (scheduled/ambient mode is v2).
- Multi-store or multi-tenant support.
- Replacing the storefront customer-facing UI.

## 5. Key Use Cases (why a *deep* agent)

| # | Request | Why it needs a deep agent |
|---|---|---|
| UC1 | "What's low on stock and which pending orders are blocked by it?" | Joins inventory and orders; needs planning across multiple tool calls |
| UC2 | "Restock every low item to 2× its reorder level and give me the total cost." | Plan, loop over items, mutate, then aggregate |
| UC3 | "Ship all pending orders that we can fulfil; list the ones we can't." | Per-order reasoning, bulk writes, partial failure handling |
| UC4 | "Weekly sales report: revenue, status breakdown, top sellers." | Delegated to the read-only `analyst` subagent to keep main context clean |
| UC5 | "Cancel order O1003." | Destructive → agent must ask for confirmation first |
| UC6 | "Raise the keyboard price by 40%." | Exceeds 20% guardrail → confirmation required |

## 6. Functional Requirements

| ID | Requirement | Priority |
|---|---|---|
| FR1 | Chat interface (CLI in v1, web chat in `storefront/` later) with per-owner conversation memory | P0 |
| FR2 | Read tools: search products, low-stock report, list orders, get customer, sales summary | P0 |
| FR3 | Write tools: adjust stock, set price, update order status | P0 |
| FR4 | Agent writes a todo plan (`write_todos`) for multi-step requests | P0 |
| FR5 | Confirmation gate before cancel/refund/delete/price change >20% (prompt-level in v1, enforced via human-in-the-loop interrupt in v1.1) | P0 |
| FR6 | `analyst` subagent with read-only tools for reports and audits | P1 |
| FR7 | Replace the mock data with a real database (SQLite done) or storefront API behind the same tool signatures | P1 |
| FR8 | Audit log of every write action (who, what, before/after, timestamp) | P1 |
| FR9 | Supplier-email drafting for restock (draft only, owner sends) | P2 |
| FR10 | Scheduled morning briefing (ambient mode) | P2 |

## 7. Architecture (as built)

```
Owner ─▶ chat (src/main.py)
            │
            ▼
   Deep Agent  (src/graph/agent.py, create_deep_agent)
   ├─ planning: write_todos
   ├─ memory: SqliteSaver checkpointer (thread per owner)
   ├─ tools: READ_TOOLS + WRITE_TOOLS  (src/tools/store.py)
   └─ subagent: analyst (read-only)
            │
            ▼
   Store backend (SQLite file now → real storefront API later)
```

Model: DeepSeek via `langchain_deepseek` (`src/model.py`), configurable by env var.

## 8. Safety and Guardrails

- Read-only vs write tools are separated so subagents can be given read-only access.
- Destructive actions need explicit owner confirmation; v1.1 moves this from prompt instruction to a hard interrupt so it cannot be skipped by the model.
- Tools validate input (unknown IDs, negative stock, invalid status) and return errors rather than raising.
- All figures originate from tool output; the prompt forbids guessing.

## 9. Success Metrics

| Metric | Baseline (manual) | Target |
|---|---|---|
| Time to complete UC1–UC4 | 10–30 min | < 2 min |
| Owner admin time per day | 2–3 h | < 1 h |
| Stock-out-caused cancellations | measure at pilot start | −50% |
| Tool-call accuracy on eval set (UC1–UC6) | n/a | ≥ 95% |
| Unconfirmed destructive actions | n/a | 0 |

## 10. Evaluation Plan

Build a scripted eval set from the use cases above against the seeded mock store: expected tool calls, expected final numbers (e.g. revenue 471.48 on seed data), and expected confirmation behaviour for UC5/UC6. Run on every prompt or model change.

## 11. Milestones

| Phase | Scope | Status |
|---|---|---|
| M0 | Deep agent + mock store tools + CLI chat | Done |
| M1 | Hard human-in-the-loop gate, audit log, eval set | Next |
| M2 | SQLite backend (done), persistent memory (done), Owner Console web chat in `storefront/` (done); real storefront API still open | In progress |
| M3 | Ambient mode: scheduled briefings, restock drafts | Planned |

## 12. Risks and Open Questions

| Risk / Question | Mitigation |
|---|---|
| Model mis-executes a bulk write | Confirmation gate, audit log, per-action limits |
| Hallucinated numbers | Tool-only data rule, eval checks |
| Real merchant pain is different from assumed | Interview 5 owners before M2; validate section 1 numbers |
| Which backend do we integrate first (Shopify, WooCommerce, custom)? | Open |
| Latency/cost of long multi-step plans | Subagent delegation, cheaper model for read-only analyst |
