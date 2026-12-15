# Backend PRD: Companion CRM (Multi-Agent DeepAgents Harness)

| | |
|---|---|
| **Status** | Draft v1.0 |
| **Owner** | Md Al Amin |
| **Scope** | Backend API, Database, Multi-Agent Harness (`deepagents`), Tools, Skills, Memory & HITL |
| **Tech Stack** | Python 3.11+, FastAPI, LangChain `deepagents`, LangGraph, SQLAlchemy / SQLite (v1) -> PostgreSQL (v2), Pydantic v2 |
| **Parent Doc** | [prd.md](./prd.md) |

---

## 1. Problem Statement & Backend Purpose

Traditional CRMs split sales, outreach, support, and analytics across dozens of rigid screens and REST forms. In **Companion CRM**, the entire software is operated from **one simple unified UI**.

To make that single UI work reliably, the **backend** cannot be a simple CRUD API or a naive LLM chatbot. It must act as an **Agentic Operating System** that:
1. Translates high-level natural-language goals into planned, multi-step CRM operations.
2. Routes different CRM problems (lead qualification, pipeline hygiene, outreach drafting, support triage, revenue forecasting) to **isolated, specialized subagents**.
3. Keeps every number grounded in real database tool calls (**zero hallucinated CRM data**).
4. Enforces **Human-in-the-Loop (HITL)** approval gates before executing risky mutations or external communications.
5. Streams structured real-time events (tokens, plans, subagent status, canvas artifacts, and approval requests) so the single frontend UI stays live and interactive.

---

## 2. Goals & Non-Goals (Backend v1)

### Goals
- **G1 — Single Conversational Control Plane:** Expose one streaming chat endpoint + resume endpoint capable of driving all CRM reads, writes, reports, and drafts.
- **G2 — True Multi-Agent Harness:** Implement an Orchestrator DeepAgent with 5 domain-specific subagents (`lead`, `pipeline`, `outreach`, `support`, `analytics`) using `SubAgentMiddleware`.
- **G3 — Context Engineering & Skills:** Use `FilesystemMiddleware` for offloading large query outputs/reports, `SkillsMiddleware` (`SKILL.md`) for on-demand SOPs, and `MemoryMiddleware` (`AGENTS.md` + `BaseStore`) for persistent company/account memory.
- **G4 — Strict HITL & Auditability:** Pause execution via LangGraph `interrupt_on` before Tier 2/3 actions (sending emails, updating deal stages/values, deleting/merging records) and record every write action in `audit_logs`.
- **G5 — UI-Ready Streaming Contract:** Emit typed SSE events so the future single-page UI can render live tables, deal cards, email drafts, plans (`write_todos`), and approval popups without hardcoding CRM screens.

### Non-Goals (v1)
- Frontend UI implementation (covered in a separate Frontend PRD).
- Real email/SMTP delivery or billing/payment execution (v1 simulates `send_email` into `email_drafts` with `status="sent"`; real Gmail/Slack MCP connectors are v2).
- Multi-tenant auth/SSO (v1 supports single workspace with role simulation: `sales_rep` vs `manager`).
- Autonomous scheduled/ambient cron triggers (v2).

---

## 3. Backend System Architecture

```mermaid
flowchart TD
    UI["Future Single Unified UI\n(Chat + Live Canvas + Plan + Approval Queue)"]

    subgraph FastAPI ["FastAPI Backend Layer"]
        SSE["POST /api/v1/chat/stream (SSE)"]
        RES["POST /api/v1/threads/{id}/resume"]
        REST["GET /approvals, /workspace, /crm/snapshot, /audit-logs"]
    end

    subgraph Harness ["DeepAgents Harness (LangGraph Runtime)"]
        ORCH["Orchestrator DeepAgent\n(create_deep_agent)"]
        MW["Middleware Stack\nFilesystem | SubAgent | Skills | Memory | HITL | AuditLog"]
        CHK["Checkpointer (SqliteSaver / PostgresSaver)\n+ Cross-Thread BaseStore"]
    end

    subgraph Subagents ["Specialized CRM Subagents (Isolated Contexts)"]
        S1["lead_agent\nIntake, Enrichment, Scoring, Dedup"]
        S2["pipeline_agent\nDeals, Stale Audits, Stage Updates"]
        S3["outreach_agent\nEmail & Proposal Drafting, Send Queue"]
        S4["support_agent\nTicket Triage, Churn Risk, Escalations"]
        S5["analytics_agent\nRead-Only SQL, Forecasts, Reports"]
    end

    subgraph Storage ["Data, Workspace & External Layer"]
        DB["CRM Database\n(SQLite v1 -> PostgreSQL v2)"]
        COMP["CompositeBackend\n/workspace | /memories | /skills"]
        EXT["External Tools / MCP (v2)\nWeb Search, Email, Calendar, Slack"]
    end

    UI <--> FastAPI
    SSE & RES <--> ORCH
    REST --> DB & COMP & CHK
    ORCH <--> MW
    ORCH <--> CHK
    ORCH --> S1 & S2 & S3 & S4 & S5
    S1 & S2 & S3 & S4 & S5 --> DB & COMP & EXT
```

---

## 4. Database Schema (Relational CRM Model)

Designed with **SQLAlchemy 2.0** (SQLite for local v1, seamless swap to PostgreSQL in v2).

| Table | Key Columns | Purpose |
|---|---|---|
| `companies` | `id`, `name`, `domain`, `industry`, `employee_count`, `arr`, `tier` (`smb`/`mid`/`enterprise`), `health_score`, `created_at` | Core B2B account records |
| `contacts` | `id`, `company_id` (FK), `full_name`, `email` (unique), `phone`, `job_title`, `lead_score` (0–100), `lead_status` (`new`/`qualified`/`nurturing`/`disqualified`), `created_at` | People & leads linked to companies |
| `deals` | `id`, `company_id` (FK), `contact_id` (FK), `title`, `amount`, `stage` (`discovery`/`proposal`/`negotiation`/`closed_won`/`closed_lost`), `probability`, `owner`, `expected_close_date`, `last_activity_at`, `created_at` | Active & closed sales pipeline |
| `activities` | `id`, `entity_type` (`contact`/`deal`/`company`), `entity_id`, `activity_type` (`call`/`email`/`meeting`/`note`), `summary`, `created_by`, `created_at` | Unified interaction timeline |
| `tickets` | `id`, `company_id` (FK), `contact_id` (FK), `subject`, `description`, `priority` (`low`/`medium`/`high`/`urgent`), `status` (`open`/`in_progress`/`escalated`/`resolved`), `created_at`, `resolved_at` | Customer support & churn signals |
| `email_drafts` | `id`, `contact_id` (FK), `deal_id` (FK, nullable), `to_email`, `subject`, `body`, `status` (`draft`/`pending_approval`/`sent`/`rejected`), `created_at`, `sent_at` | Outbound drafts & sent email log |
| `audit_logs` | `id`, `thread_id`, `actor`, `agent_name`, `tool_name`, `entity_type`, `entity_id`, `before_json`, `after_json`, `hitl_decision`, `created_at` | Immutable compliance & mutation log |

### Seed Data Requirement (v1)
Include a deterministic seed script (`app/db/seed.py`) with:
- 8 companies (mix of SMB, Mid-Market, Enterprise; 2 with low health scores / churn risk)
- 15 contacts (including 2 intentional near-duplicates to test deduplication)
- 12 deals across all stages (including 3 stale deals with `last_activity_at > 14 days ago`)
- 10 support tickets (including 2 urgent tickets tied to high-ARR accounts)
- 20 historical activities

---

## 5. Multi-Agent Harness Design (`deepagents`)

### 5.1 Orchestrator Agent
- **Role:** Front-door operator that understands user intent, writes a step-by-step plan (`write_todos`) for multi-step requests, delegates domain work to subagents via the `task` tool, and synthesizes a clear final response + structured canvas payload.
- **Rules:**
  - Never invent CRM metrics, emails, or IDs.
  - Delegate heavy queries, research, or multi-record analysis to the appropriate subagent to keep the main context clean.
  - Emit a structured `ui_artifact` block (table, card, draft, or report path) whenever the user asks to view or work on CRM entities.

### 5.2 Specialized Subagents

| Subagent Name | Responsibility | Allowed Tools | Model Tier |
|---|---|---|---|
| `lead_agent` | Create/update leads, score leads against ICP, find & propose duplicate merges, enrich company info | `search_contacts`, `create_contact`, `update_lead_score`, `find_duplicate_contacts`, `merge_contacts`, `web_search` (optional) | Fast / Standard |
| `pipeline_agent` | Query deals, detect stale/at-risk deals, update stages/values, log sales activities | `query_deals`, `get_deal_360`, `get_stale_deals`, `update_deal_stage`, `update_deal_value`, `log_activity` | Standard |
| `outreach_agent` | Draft personalized follow-up emails and proposals using company context & workspace templates; queue sends | `get_contact_context`, `get_deal_360`, `create_email_draft`, `list_email_drafts`, `send_email`, filesystem read/write | Reasoning / Writing |
| `support_agent` | Triage open tickets, correlate support issues with open deals/ARR to flag churn risk, escalate tickets | `query_tickets`, `get_company_health`, `create_ticket`, `update_ticket_status`, `log_activity` | Fast / Standard |
| `analytics_agent` | Run read-only SQL queries, calculate pipeline conversion & weighted revenue forecasts, write Markdown/CSV reports to `/workspace/reports/` | `run_readonly_sql`, `get_pipeline_summary`, filesystem write (`/workspace/reports/`) | Reasoning |

---

## 6. Tool Catalog & Tiered HITL Policy

Every write/side-effect tool is classified into a strict safety tier enforced by LangGraph's `interrupt_on` (not just prompt instructions):

| Tier | Policy | Tools |
|---|---|---|
| **Tier 1 — Auto-Execute** | Runs immediately without pausing | All read/search tools (`search_contacts`, `query_deals`, `get_deal_360`, `get_stale_deals`, `query_tickets`, `get_company_health`, `run_readonly_sql`, `get_pipeline_summary`), `create_email_draft`, `log_activity`, `write_todos`, `/workspace` file operations |
| **Tier 2 — HITL Interrupt (Approve / Edit / Reject)** | Pauses graph; user inspects exact diff/payload in UI before execution | `update_deal_stage`, `update_deal_value`, `update_lead_score` (if disqualifying), `update_ticket_status` (escalate/resolve), `create_contact` (if potential duplicate detected) |
| **Tier 3 — Strict HITL Interrupt** | Mandatory human approval with explicit warning & payload preview | `send_email`, `merge_contacts`, `delete_record`, `bulk_update_deals` |

### HITL Resume Flow
When a Tier 2 or Tier 3 tool is called:
1. LangGraph pauses at the interrupt node and persists state to the checkpointer.
2. Backend streams an `hitl_interrupt` SSE event containing `{ interrupt_id, thread_id, agent_name, tool_name, args, risk_tier, preview }`.
3. User clicks **Approve**, **Edit & Approve** (modified `args`), or **Reject** (with optional reason) in the UI.
4. Frontend calls `POST /api/v1/threads/{thread_id}/resume`, resuming the graph from the exact checkpoint.

---

## 7. Backends, Skills, Memory & Custom Middleware

### 7.1 `CompositeBackend` Path Routing
- `/workspace/*` -> `FilesystemBackend` (per-thread or workspace directory for generated reports, CSV exports, proposal drafts, and offloaded large tool outputs).
- `/memories/*` -> `StoreBackend` (LangGraph `BaseStore` for persistent cross-thread memory: VIP account notes, user communication style, learned preferences).
- `/skills/*` -> Read-only `FilesystemBackend` storing modular domain playbooks.

### 7.2 Modular Skills (`SkillsMiddleware` — Progressive Disclosure)
Instead of stuffing all CRM SOPs into the system prompt, load them on demand:
- `/skills/lead-qualification/SKILL.md` — ICP scoring rubric (company size, industry, budget, authority) and qualification thresholds.
- `/skills/deal-health-audit/SKILL.md` — Criteria for flagging stale deals (>14 days no activity), missing next steps, or slipping close dates.
- `/skills/outreach-playbook/SKILL.md` — Email tone, personalization checklist, and follow-up templates.
- `/skills/churn-triage/SKILL.md` — How to combine open urgent tickets + ARR + renewal window to score churn risk.
- `/skills/revenue-forecast/SKILL.md` — Weighted pipeline math (`amount * probability`), stage breakdown, and Markdown report format.

### 7.3 Long-Term Memory (`MemoryMiddleware`)
- `AGENTS.md`: Company-wide CRM rules (sales stages, discount guardrails, escalation SLA, tone guidelines) injected at startup.
- Cross-thread `BaseStore`: Stores user preferences and key account facts learned during conversations.

### 7.4 Custom Backend Middleware
1. **`AuditLogMiddleware`:** Wraps every mutating tool call; captures `before_json`, `after_json`, `thread_id`, `agent_name`, and `hitl_decision` into `audit_logs`.
2. **`ReadOnlySQLGuardMiddleware`:** Validates that `run_readonly_sql` only executes `SELECT` statements (blocks `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `;` chaining) and enforces a row limit (`LIMIT 100`).
3. **`RBACMiddleware` (v1 lightweight):** Checks user role (`sales_rep` vs `manager`) before allowing high-privilege tools (e.g., `delete_record`, `bulk_update_deals`).

---

## 8. Backend API Contract (Powering the Single UI)

### 8.1 Streaming & Agent Control
- **`POST /api/v1/chat/stream`**
  - Request: `{ "thread_id": "uuid", "message": "string", "user_role": "manager" }`
  - Response: `text/event-stream` (SSE) emitting typed JSON events:
    - `plan_update`: `{ "todos": [{ "id", "title", "status" }] }`
    - `subagent_event`: `{ "agent": "pipeline_agent", "status": "started" | "completed", "summary": "..." }`
    - `tool_event`: `{ "tool": "get_stale_deals", "status": "running" | "done" }`
    - `token`: `{ "content": "..." }`
    - `workspace_artifact`: `{ "type": "table" | "deal_card" | "email_draft" | "markdown_report", "title": "...", "data": {...} }`
    - `hitl_interrupt`: `{ "interrupt_id": "...", "tool": "send_email", "risk_tier": "tier_3", "args": {...} }`
    - `done`: `{ "thread_id": "...", "run_id": "..." }`
- **`POST /api/v1/threads/{thread_id}/resume`**
  - Request: `{ "decision": "approve" | "edit" | "reject", "edited_args": {...}, "feedback": "..." }`
  - Response: `text/event-stream` (resumes streaming until completion or next interrupt).
- **`GET /api/v1/threads`** — List recent conversation threads.
- **`GET /api/v1/threads/{thread_id}/state`** — Return message history, current `todos`, and any active pending interrupt.

### 8.2 Workspace & Canvas Hydration Endpoints
- **`GET /api/v1/approvals/pending`** — List all currently paused HITL tool calls across threads.
- **`GET /api/v1/crm/snapshot`** — Fast summary counts & top records (open pipeline value, stale deals count, urgent tickets, pending drafts) for initial UI load.
- **`GET /api/v1/workspace/files`** & **`GET /api/v1/workspace/files/{file_path:path}`** — List and read reports/artifacts created by agents.
- **`GET /api/v1/audit-logs`** — Paginated audit history filterable by `thread_id`, `entity_type`, or `tool_name`.
- **`GET /health`** — Service, DB, and LLM provider health check.

---

## 9. Proposed Backend Directory Structure

```text
28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/
├── prd.md                         # Master learning plan + product overview
├── backend-prd.md                 # This Backend PRD
└── backend/
    ├── pyproject.toml
    ├── .env.example
    ├── AGENTS.md                  # Company CRM playbook & rules (MemoryMiddleware)
    ├── skills/                    # Progressive disclosure SOPs (SkillsMiddleware)
    │   ├── lead-qualification/SKILL.md
    │   ├── deal-health-audit/SKILL.md
    │   ├── outreach-playbook/SKILL.md
    │   ├── churn-triage/SKILL.md
    │   └── revenue-forecast/SKILL.md
    ├── app/
    │   ├── main.py                # FastAPI entrypoint + CORS + lifespan
    │   ├── config.py              # Pydantic Settings (LLM keys, DB URL, paths)
    │   ├── api/
    │   │   ├── routes_chat.py     # /chat/stream, /threads/{id}/resume, /threads
    │   │   ├── routes_crm.py      # /crm/snapshot, /approvals/pending, /audit-logs
    │   │   └── routes_workspace.py# /workspace/files
    │   ├── db/
    │   │   ├── database.py        # Engine & SessionLocal
    │   │   ├── models.py          # SQLAlchemy ORM models (7 tables)
    │   │   ├── seed.py            # Deterministic realistic CRM seed data
    │   │   └── repositories.py    # Clean data-access functions
    │   ├── agent/
    │   │   ├── harness.py         # Orchestrator create_deep_agent() + CompositeBackend
    │   │   ├── subagents.py       # 5 specialized subagent definitions
    │   │   ├── middleware.py      # AuditLogMiddleware, ReadOnlySQLGuard, RBAC
    │   │   ├── prompts.py         # Orchestrator & subagent system prompts
    │   │   └── tools/
    │   │       ├── leads.py
    │   │       ├── pipeline.py
    │   │       ├── outreach.py
    │   │       ├── support.py
    │   │       └── analytics.py
    │   └── schemas/
    │       ├── api.py             # Request/response & SSE event schemas
    │       └── artifacts.py       # UI canvas artifact schemas (table, card, draft, report)
    └── tests/
        ├── test_db_tools.py       # Unit tests for CRM tools & SQL guardrails
        ├── test_hitl_flow.py      # Integration tests for interrupt -> approve/edit/reject
        └── test_api_stream.py     # FastAPI SSE streaming & resume endpoint tests
```

---

## 10. Functional Requirements & Priority

| ID | Requirement | Priority |
|---|---|---|
| **B-FR1** | SQLAlchemy CRM schema (7 tables) + deterministic seed script | P0 |
| **B-FR2** | Read & write CRM tools with Pydantic input validation and zero mock hardcoding | P0 |
| **B-FR3** | Orchestrator DeepAgent (`create_deep_agent`) with `write_todos` planning + `FilesystemMiddleware` | P0 |
| **B-FR4** | 5 specialized subagents (`lead`, `pipeline`, `outreach`, `support`, `analytics`) via `SubAgentMiddleware` | P0 |
| **B-FR5** | Native LangGraph HITL (`interrupt_on`) for Tier 2 & Tier 3 tools + `/resume` endpoint (approve/edit/reject) | P0 |
| **B-FR6** | FastAPI SSE streaming (`/chat/stream`) emitting typed events (`token`, `plan_update`, `subagent_event`, `workspace_artifact`, `hitl_interrupt`) | P0 |
| **B-FR7** | `SkillsMiddleware` with 5 `SKILL.md` playbooks + `MemoryMiddleware` (`AGENTS.md` + `BaseStore`) | P1 |
| **B-FR8** | `AuditLogMiddleware` writing before/after JSON snapshots to `audit_logs` | P1 |
| **B-FR9** | `ReadOnlySQLGuardMiddleware` protecting `analytics_agent` SQL execution | P1 |
| **B-FR10** | Role-based tool guard (`sales_rep` vs `manager`) + LangSmith tracing | P2 |
| **B-FR11** | Real MCP tool adapters (Gmail/SMTP, Calendar, Slack) replacing simulated `send_email` | P2 |

---

## 11. Backend Build Milestones (4 Sprints)

1. **Sprint 1 — Data Layer & Core Tools:**
   - Implement `models.py`, `database.py`, `seed.py`, and all CRM tool functions with unit tests (`test_db_tools.py`).
2. **Sprint 2 — Multi-Agent DeepAgents Harness:**
   - Build `harness.py`, `subagents.py`, `AGENTS.md`, and the 5 `SKILL.md` playbooks; verify multi-step end-to-end flows in CLI/notebook.
3. **Sprint 3 — HITL, Audit Middleware & FastAPI Streaming:**
   - Wire `interrupt_on`, `AuditLogMiddleware`, `ReadOnlySQLGuardMiddleware`, and all FastAPI SSE/REST endpoints (`routes_chat.py`, `routes_crm.py`, `routes_workspace.py`).
4. **Sprint 4 — Verification & Frontend Readiness:**
   - Run automated tests (`test_hitl_flow.py`, `test_api_stream.py`), verify SSE event contract with curl/HTTP client, and freeze OpenAPI spec for the Single UI frontend.
