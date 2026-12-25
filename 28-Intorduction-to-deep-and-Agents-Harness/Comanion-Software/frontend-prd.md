# Frontend PRD: Companion CRM (Single-Page Proactive AI Command Center)

| | |
|---|---|
| **Status** | v1.0 |
| **Owner** | Md Al Amin |
| **Target Niche** | Small B2B Agencies (1–25 people) |
| **Tech Stack** | React 19, TypeScript, Vite, Tailwind CSS v4, Lucide Icons |
| **Backend Contract** | [openapi.json](./backend/openapi.json) & [backend-prd.md](./backend-prd.md) |

---

## 1. Product Vision & UX Goal

**Companion CRM** replaces multi-tab CRM admin work with a **Single-Page Proactive AI Command Center** while keeping every full CRM module (Companies, Contacts, Deals, Activities, Tickets, Email Drafts, Workspace Reports, Audit Logs) one click away.

When a founder opens the app, they immediately see:
1. **Live KPI Strip:** Open Pipeline, Weighted Pipeline, Retainer MRR, Stale Proposals, Urgent Tickets, Pending HITL Approvals.
2. **Proactive Daily Companion ("Do Now / Today / Tomorrow"):**
   - What they already **completed today** vs. **missed / overdue**.
   - The **#1 Do Now** action card with *why now*, *coaching notes*, and *margin-safe offer lever* + one-click **Accept**, **Snooze**, **Dismiss**, or **Ask Companion**.
3. **Streaming AI Companion + Live Canvas:**
   - Conversational command bar wired to `POST /api/v1/chat/stream` (SSE).
   - Live streaming indicators for **Plan (`plan_update`)**, **Subagents (`subagent_event`)**, **Tools (`tool_event`)**, and **Tokens (`token`)**.
   - Rich structured **UI Artifact Canvas** rendering `action_queue`, `call_brief`, `deal_card`, `email_draft`, `table`, and `markdown_report`.
4. **Human-in-the-Loop (HITL) Approval Queue & Modal:**
   - Displays paused Tier 2 & Tier 3 tool calls (`send_email`, `merge_contacts`, `update_deal_stage`, `update_deal_value`, `update_ticket_status`) with exact JSON arguments.
   - Supports **Approve**, **Edit & Approve** (editable JSON args), and **Reject** (with feedback) via `POST /api/v1/threads/{thread_id}/resume`.
5. **Full CRM Explorer Views:**
   - Instant view switcher for **Command Center**, **Pipeline & Deals**, **Companies & Contacts**, **Tickets & Support**, **Activities**, **Email Drafts**, **Workspace Reports**, and **Audit Logs** — all backed by the shared REST API.

---

## 2. Layout Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Top Bar: Brand | Role Switcher (Manager / Sales Rep) | Refresh | Health │
├──────────────┬──────────────────────────────────────────────────────────┤
│ Left Rail    │ Live KPI Strip (Pipeline | Weighted | MRR | Stale | HITL)│
│              ├──────────────────────────────┬───────────────────────────┤
│ • Command    │ Center Stage (Active View):  │ Right Panel:              │
│   Center     │  - Command Center:           │  Proactive AI Companion   │
│ • Deals      │    Do Now Hero Card          │  Chat + SSE Stream        │
│ • Companies  │    Completed vs Missed       │  - Quick Action Prompts   │
│ • Contacts   │    Today Queue & Tomorrow    │  - Plan / Subagent Pills  │
│ • Activities │  - Or Full CRM Table View    │  - Rendered UI Artifacts  │
│ • Tickets    │    with Quick Create/Action  │  - Inline HITL Approval   │
│ • Drafts     │                              │    Banner / Modal         │
│ • Workspace  │                              │                           │
│ • Audit Logs │                              │                           │
└──────────────┴──────────────────────────────┴───────────────────────────┘
```

---

## 3. SSE Event Contract Handled by Frontend

| SSE Event | UI Behavior |
|---|---|
| `plan_update` | Updates live collapsible checklist in the Companion panel |
| `subagent_event` | Shows active/completed subagent badge (e.g., `companion_coach_agent`, `pipeline_agent`) |
| `tool_event` | Shows running/done tool pill inside the current turn |
| `token` | Streams assistant reply text into the chat bubble |
| `workspace_artifact` | Renders structured card (`deal_card`, `email_draft`, `call_brief`, `table`, `markdown_report`, `action_queue`) |
| `hitl_interrupt` | Opens inline approval card & increments top-bar HITL badge (`Approve` / `Edit` / `Reject`) |
| `done` | Finalizes turn and refreshes live CRM snapshot + active view |

---

## 4. Directory Structure (`frontend/`)

```text
frontend/
├── index.html
├── package.json
├── tsconfig.json
├── vite.config.ts
└── src/
    ├── main.tsx
    ├── index.css
    ├── App.tsx
    ├── api/
    │   ├── types.ts        # TypeScript contracts matching openapi.json & SSE events
    │   └── client.ts       # REST helpers + fetch-based SSE parser for chat & resume
    └── components/
        ├── KpiBar.tsx
        ├── CommandCenter.tsx
        ├── CompanionChat.tsx
        ├── ArtifactCard.tsx
        ├── HitlApprovalModal.tsx
        └── CrmViews.tsx
```
