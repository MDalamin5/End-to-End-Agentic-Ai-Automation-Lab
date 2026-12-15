# Companion Software PRD & DeepAgents Mastery Plan

> **Goal:** Master LangChain's `deepagents` (Agent Harness) from fundamentals to production, explore real-world project ideas, and design a flagship **Multi-Agent AI-Operated CRM Companion** where the entire software is operated through **one simple unified UI**.

---

## Part 1: DeepAgents Learning Plan (Topics & Curriculum)

To build production-grade agentic software with `deepagents`, follow this 8-phase roadmap in order:

### Phase 1: Agent Harness Fundamentals
- **What an Agent Harness is:** Why a raw ReAct tool-calling loop breaks on long-horizon tasks, and how `deepagents` packages planning, context management, filesystem, subagents, and middleware on top of LangChain + LangGraph.
- **Core Entry Point:** `create_deep_agent()` — model configuration, custom tools, system prompts, and compiling to a LangGraph runnable.
- **Prompt Engineering & Prompt Caching:** Structuring stable system prompts + dynamic context to minimize latency and token cost.

### Phase 2: Context Engineering & Virtual Filesystem
- **`FilesystemMiddleware`:** Built-in tools (`ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep`).
- **Context Offloading:** Automatically writing large tool outputs (e.g., SQL query results, API payloads, web scrapes) to the virtual filesystem and passing only file paths + previews to the LLM.
- **Context Compaction / Summarization:** Keeping long conversations fast and accurate without hitting context limits.

### Phase 3: Planning & Long-Horizon Execution
- **Task Decomposition (`write_todos`):** Teaching the agent to create, update, and track multi-step execution plans dynamically.
- **Durable Execution (LangGraph Runtime):** Thread IDs, checkpointers (`MemorySaver`, `PostgresSaver`), resuming interrupted runs, and state inspection.

### Phase 4: Multi-Agent Orchestration & Subagents
- **`SubAgentMiddleware` & the `task` tool:** Spawning isolated subagents with clean context windows so noisy intermediate work does not pollute the main orchestrator.
- **Specialized Subagents:** Defining role-specific subagents (custom system prompt, restricted toolset, optional different model per subagent — e.g., fast model for triage, reasoning model for analysis).
- **Parallel & Async Delegation:** Running independent subtasks concurrently and synthesizing their results.

### Phase 5: Backends & Execution Environments
- **Pluggable Storage Backends:**
  - `StateBackend` (ephemeral in-memory state per thread)
  - `FilesystemBackend` (local/root directory access)
  - `StoreBackend` (persistent cross-thread storage via LangGraph `BaseStore`)
  - `CompositeBackend` (routing different paths like `/workspace`, `/memories`, `/reports` to different backends)
- **Sandboxed Execution:** Running code/shell commands safely inside isolated containers (Docker, E2B, Modal, or Daytona) for data analysis and automation.

### Phase 6: Skills (Progressive Disclosure) & Long-Term Memory
- **`SkillsMiddleware` (`SKILL.md`):** Packaging domain workflows (e.g., "How to qualify an enterprise lead", "How to generate a Q4 forecast") as modular skills loaded **on demand** instead of bloating the base system prompt.
- **`MemoryMiddleware` (`AGENTS.md` & Cross-Thread Memory):** Persisting user preferences, company playbooks, and learned rules across sessions.

### Phase 7: Custom Middleware, Guardrails & Human-in-the-Loop (HITL)
- **Middleware Lifecycle Hooks:** Intercepting model calls and tool calls for logging, rate limiting, PII redaction, and RBAC permission checks.
- **Native HITL (`interrupt_on`):** Pausing graph execution before high-stakes tool calls (e.g., sending an email, deleting a record, applying a discount) so a human can **Approve**, **Edit**, or **Reject** directly from the UI.

### Phase 8: Unified UI, Streaming & Production Ops
- **Streaming Protocol:** Streaming tokens, tool calls, subagent activity, to-do plan updates, and HITL interrupts to the frontend (SSE / WebSockets / LangGraph streaming).
- **MCP Integration:** Connecting external SaaS tools (Gmail, Slack, Calendar, Postgres, Stripe) via Model Context Protocol.
- **Observability & Evals:** Tracing multi-agent runs, measuring latency/cost, and running regression evaluations in LangSmith.

---

## Part 2: Real-Life Project Ideas Using DeepAgents

| # | Project Idea | Problem Solved | Key DeepAgents Features Used |
|---|---|---|---|
| **1** | **Companion CRM (Flagship — see Part 3)** | Replaces clunky 50-screen CRM dashboards with one AI-operated workspace that manages leads, deals, emails, tickets, and reports. | Orchestrator + Specialized Subagents, `Skills`, `CompositeBackend`, HITL approvals, MCP tools |
| **2** | **Autonomous Incident & DevOps Companion** | Investigates production alerts, correlates logs/metrics, identifies root cause, drafts hotfix PRs, and writes postmortems. | Sandboxed shell execution, Subagents (Logs, Metrics, Code), `write_todos`, HITL before deploy/rollback |
| **3** | **Deep Due-Diligence & Market Research Analyst** | Researches competitors, financials, SEC filings, and news; saves evidence to workspace files and compiles executive memos. | Parallel research subagents, Filesystem offloading, Citation tracking, Long-horizon planning |
| **4** | **AI Support & Operations Triage Desk** | Reads incoming tickets, checks order/billing DBs, drafts refunds/resolutions, escalates edge cases, and updates knowledge base. | Skills (`SKILL.md` SOPs), Memory (customer history), HITL for refunds/account changes |
| **5** | **Contract & Compliance Review Workspace** | Ingests PDFs/contracts, compares clauses against company playbook, flags legal risks, and produces redlined summaries. | Virtual filesystem (`grep`/`read_file`), Playbook `AGENTS.md` memory, Specialist clause-review subagents |
| **6** | **Personal / Team Chief-of-Staff OS** | Unifies email, calendar, tasks, meeting notes, and weekly reviews into a single conversational command center. | Cross-thread `StoreBackend`, MCP (Calendar/Email/Slack), Scheduled/ambient workflows, HITL |

---

## Part 3: Flagship PRD — "Companion CRM" (Multi-Agent CRM via One Simple UI)

### 1. Vision & Core Thesis
Traditional CRMs (Salesforce, HubSpot) force humans to click through dozens of tabs, forms, filters, and report builders. **Companion CRM** flips the model:
- The **CRM database and business logic** sit behind a **DeepAgents Harness**.
- **Specialized Subagents** handle distinct CRM domains (Leads, Pipeline, Outreach, Support, Analytics).
- The user operates the **entire software through one simple, unified UI** — typing or speaking natural goals (e.g., *"Find all stalled enterprise deals over $20k, research their latest news, draft personalized follow-up emails, and queue them for my approval"*).

### 2. High-Level Architecture

```mermaid
flowchart TD
    UI["Unified Single UI\n(Chat Command + Live Canvas + Plan + Approval Queue)"]
    API["FastAPI / LangGraph Streaming Server\n(SSE / WebSockets + Thread Checkpointer)"]
    ORCH["Orchestrator DeepAgent (Harness)\nPlanning | Filesystem | Memory | Skills | HITL"]

    subgraph Subagents ["Specialized CRM Subagents (Isolated Contexts)"]
        S1["Lead & Enrichment Agent\n(Research, Scoring, Deduplication)"]
        S2["Pipeline & Deal Agent\n(Stages, Hygiene, Next Steps)"]
        S3["Outreach & Comms Agent\n(Emails, Proposals, Follow-ups)"]
        S4["Support & CS Agent\n(Tickets, Churn Risk, Renewals)"]
        S5["Analytics & Forecast Agent\n(SQL, Charts, Executive Reports)"]
    end

    subgraph Backends ["Storage, Memory & External Tools"]
        DB["CRM Database\n(PostgreSQL / SQLite)"]
        FS["Virtual Workspace & Memory\n(CompositeBackend: /workspace, /memories, /skills)"]
        MCP["External Integrations (MCP)\n(Email, Calendar, Slack, Web Search)"]
    end

    UI <--> API
    API <--> ORCH
    ORCH --> S1 & S2 & S3 & S4 & S5
    S1 & S2 & S3 & S4 & S5 --> DB
    S1 & S2 & S3 & S4 & S5 --> FS
    S1 & S2 & S3 & S4 & S5 --> MCP
```

### 3. How Different CRM Problems Map to the Agent Harness

| Real-World CRM Problem | Responsible Subagent | Loaded Skill (`SKILL.md`) | Tools & Data | HITL Policy |
|---|---|---|---|---|
| **Lead Intake & Qualification** ("Add this lead and score them") | Lead & Enrichment Agent | `lead-qualification/SKILL.md` | Web search, company enrichment, `create_lead` | Auto-run (or confirm on duplicate) |
| **Pipeline Hygiene & Stale Deals** ("What deals are at risk this week?") | Pipeline & Deal Agent | `deal-health-audit/SKILL.md` | `query_deals`, `get_activities`, `update_deal_stage` | Auto-run reads; **Approve** stage/value edits |
| **Personalized Outreach & Proposals** ("Draft follow-ups for top 5 leads") | Outreach & Comms Agent | `cold-outreach/SKILL.md` | `read_file` (case studies), `draft_email`, `send_email` | **Mandatory HITL** (Approve / Edit / Reject before sending) |
| **Customer Support & Churn Prevention** ("Summarize Acme Corp's open issues") | Support & CS Agent | `churn-escalation/SKILL.md` | `query_tickets`, `get_usage_metrics`, `create_task` | Auto-run triage; **Approve** credits/refunds |
| **Revenue Analytics & Forecasting** ("Build Q4 revenue forecast & chart") | Analytics & Forecast Agent | `revenue-forecasting/SKILL.md` | Read-only SQL tool, Python sandbox, `write_file` | Auto-run |
| **Bulk CRM Cleanup / Migration** ("Merge duplicate contacts from CSV") | Lead & Enrichment Agent | `data-deduplication/SKILL.md` | Virtual FS (`read_file`), `merge_contacts` | **Mandatory HITL** with diff preview |

### 4. The "One Simple UI" Design

Instead of complex navigation menus, the entire CRM lives on **one clean screen** with 3 synchronized panes:

1. **Command & Conversation Pane (Left / Primary):**
   - Single natural-language input bar with quick slash commands (`/pipeline`, `/leads`, `/forecast`, `/drafts`).
   - Streams live agent reasoning, subagent delegation badges (e.g., *"Delegating to Analytics Agent..."*), and concise answers.
2. **Live Dynamic Workspace Canvas (Center / Right):**
   - Automatically renders whatever the user is working on based on the agent's structured output or virtual workspace files:
     - Interactive Lead/Deal Tables
     - Account 360° Summary Cards
     - Editable Email/Proposal Drafts
     - Generated Charts & Forecast Reports
   - Users can also click directly on items to trigger follow-up agent actions (e.g., click a deal row -> *"Draft follow-up"*).
3. **Live Plan & HITL Approval Drawer (Top Bar / Collapsible Panel):**
   - **Plan Tracker:** Live checklist synced from the agent's `write_todos` state.
   - **Approval Queue:** Paused sensitive tool calls showing exact payloads (e.g., email recipient, subject, body, or DB mutation) with **Approve**, **Edit & Approve**, and **Reject** buttons.

### 5. Safety, Permissions & Guardrails
- **Tiered Tool Permissions:**
  - *Tier 1 (Auto-Execute):* Read-only queries, web research, drafting files in `/workspace`, creating to-dos.
  - *Tier 2 (Confirm / Soft HITL):* Updating internal CRM fields (deal stage, owner, notes).
  - *Tier 3 (Strict HITL):* External side effects (`send_email`, `book_meeting`, `issue_refund`, `delete_record`, bulk merges).
- **Context & Data Isolation:** Subagents only receive the tools they need (e.g., Analytics Agent gets read-only SQL, never `send_email` or `delete_record`).
- **Audit Log:** Every tool call, subagent invocation, and human approval decision is persisted via LangGraph checkpoints + database audit table.

### 6. Phased Implementation Plan

#### Phase A — MVP (Core Harness + Single Agent + Basic CRM DB)
- [ ] Set up SQLite/Postgres CRM schema (`contacts`, `companies`, `deals`, `activities`, `tickets`) with seed data.
- [ ] Build the Orchestrator with `create_deep_agent()`, `FilesystemMiddleware`, and `write_todos`.
- [ ] Add basic CRUD + read-only SQL tools and `AGENTS.md` company sales playbook.
- [ ] Build minimal single-page UI (Next.js or React + FastAPI SSE) with Chat + Live Table/Artifact panel.

#### Phase B — Multi-Agent Harness + Skills + HITL
- [ ] Split responsibilities into 4–5 specialized subagents via `SubAgentMiddleware`.
- [ ] Add `SkillsMiddleware` with modular `SKILL.md` playbooks for qualification, deal audits, outreach, and forecasting.
- [ ] Implement `CompositeBackend` (`/workspace` for drafts/reports, `/memories` for persistent account notes).
- [ ] Wire up native HITL (`interrupt_on`) for `send_email`, `update_deal`, and `merge_contacts` with Approve/Edit/Reject controls in the UI.

#### Phase C — Production Polish & Real Integrations
- [ ] Connect real external tools via MCP (Email/SMTP or Gmail, Calendar, Slack, Web Search).
- [ ] Add Python sandboxed execution for Analytics Agent chart/CSV generation.
- [ ] Add authentication, role-based tool middleware (Sales Rep vs. Manager permissions), and LangSmith tracing/evals.

### 7. Success Metrics
- **Zero-Menu Operations:** 90%+ of daily CRM workflows completable from the single UI input + approval clicks.
- **Safety:** 0 unapproved external emails or destructive mutations (100% HITL enforcement on Tier 3 tools).
- **Context Efficiency:** Multi-step tasks (10+ tool calls) complete cleanly using subagent isolation and filesystem offloading without context degradation.
