# Companion CRM Backend

Multi-agent **DeepAgents** harness + **FastAPI** backend powering both a full B2B Agency CRM (SQLAlchemy/SQLite) and a Single-Page Proactive AI Companion UI.

- **PRD:** [`../backend-prd.md`](../backend-prd.md)
- **Frozen OpenAPI Contract:** [`./openapi.json`](./openapi.json) (27 endpoints, OpenAPI 3.1.0)
- **Operating Playbook:** [`./AGENTS.md`](./AGENTS.md)
- **Modular Skills:** [`./skills/`](./skills/) (7 `SKILL.md` playbooks)

---

## Architecture

- **Data Layer (`app/db/`):** SQLAlchemy 2.0 ORM (8 tables), deterministic B2B Agency seed (`seed.py`), and shared service repository (`repositories.py`).
- **Tools (`app/agent/tools/`):** 26 typed LangChain tools across `companion`, `leads`, `pipeline`, `outreach`, `support`, and `analytics` (with strict read-only SQL validation).
- **DeepAgents Harness (`app/agent/`):**
  - Orchestrator + **6 tool-isolated subagents** (`companion_coach_agent`, `lead_agent`, `pipeline_agent`, `outreach_agent`, `support_agent`, `analytics_agent`).
  - `CompositeBackend`: `/workspace/` (`FilesystemBackend`), `/memories/` (`StoreBackend` pre-seeded with `AGENTS.md`), `/skills/` (`ReadOnlyFilesystemBackend`).
  - Custom middleware: `RBACMiddleware` (`sales_rep` vs. `manager`) and `AuditLogMiddleware` (`audit_logs` snapshots).
  - Native LangGraph HITL `interrupt_on` for Tier 2 & Tier 3 tools (`send_email`, `merge_contacts`, `update_deal_stage`, `update_deal_value`, `update_ticket_status`).
- **FastAPI Layer (`app/main.py`, `app/api/`, `app/schemas/`):**
  - SSE streaming (`/api/v1/chat/stream`) + HITL resume (`/api/v1/threads/{thread_id}/resume`).
  - Proactive Companion briefing & action lifecycle (`/api/v1/companion/*`).
  - Full CRM REST CRUD (`/companies`, `/contacts`, `/deals`, `/activities`, `/tickets`, `/email-drafts`, `/audit-logs`, `/workspace/files`).

---

## Quickstart

From the repository root (using the shared `.venv`):

### 1. Environment Variables
Copy `.env.example` to `.env` inside `backend/` and set your LLM provider key (e.g., `OPENAI_API_KEY`):

```bash
cp 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/.env.example \
   28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/.env
```

### 2. Run the FastAPI Server

```bash
.venv/bin/uvicorn app.main:app \
  --app-dir 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend \
  --reload --port 8000
```

Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 3. Live HTTP Smoke Verification

```bash
.venv/bin/python 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/scripts/smoke_api.py \
  --base-url http://127.0.0.1:8000
```

### 4. Interactive CLI Demo (Terminal Chat + HITL)

```bash
.venv/bin/python 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/scripts/cli_demo.py
```

### 5. Run Full Offline Test Suite

```bash
.venv/bin/pytest -v 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/tests/
```

### 6. Re-export Frozen OpenAPI Spec

```bash
.venv/bin/python 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/scripts/export_openapi.py
```

### 7. LangSmith Tracing & Automated Agent Evals

Add your LangSmith key in `backend/.env`:
```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_...
LANGSMITH_PROJECT=companion-crm-harness
```
Verify tracing is active at `GET /health` (`"langsmith_tracing": true`). Every chat turn and HITL resume automatically attaches `run_name`, `tags` (`companion-crm`, `role:<role>`, `chat-turn` / `hitl-resume`), and `metadata` (`thread_id`, `user_role`).

Run the automated evaluation harness (offline or live against OpenAI + LangSmith):
```bash
# Deterministic offline eval (zero API cost)
.venv/bin/python 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/scripts/eval_harness.py --mode offline

# Live OpenAI eval + save Markdown report to /workspace/reports/eval_report.md
.venv/bin/python 28-Intorduction-to-deep-and-Agents-Harness/Comanion-Software/backend/scripts/eval_harness.py --mode live --write-report
```

---

## SSE & HITL `curl` Examples

### Stream a Companion Chat Turn
```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "demo-1", "message": "Brief me on what to do now", "user_role": "manager"}'
```

### Approve a Paused HITL Interrupt
```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/threads/demo-1/resume \
  -H "Content-Type: application/json" \
  -d '{"decision": "approve", "user_role": "manager"}'
```

### Refresh Proactive Companion Briefing
```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/companion/refresh | python3 -m json.tool
```
