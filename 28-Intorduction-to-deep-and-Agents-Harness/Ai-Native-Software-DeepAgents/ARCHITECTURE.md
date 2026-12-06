# Architecture: AI-Native Storefront Operator

Describes the system as built (v1) and where it grows. Requirements: [PRD](./PRD.md). Detail: [specs](./specs/README.md). Rationale for choices: [DECISIONS](./DECISIONS.md).

## 1. Context

```
            ┌────────────┐   chat    ┌──────────────────────────┐
 Owner ───▶ │ CLI (v1)   │ ────────▶ │   Deep Agent (LangGraph)  │
            │ Web (v2)   │ ◀──────── │                          │
            └────────────┘   reply   └───────┬─────────┬────────┘
                                             │         │
                                   chat model│         │tool calls
                                             ▼         ▼
                                      DeepSeek API   Store tools ──▶ Store backend
                                                                     (SQLite → real API)
```

## 2. Components

| Component | File (under `apps/src`) | Role |
|---|---|---|
| Chat interface | `main.py` | REPL; sends user text, prints last message; fixed `thread_id` |
| Agent graph | `graph/agent.py` | `create_deep_agent(...)` with tools, subagent, checkpointer |
| Prompts | `prompts/systemPrompt.py` | Main operator prompt and analyst prompt |
| Model | `model.py` | `ChatDeepSeek`, env-configurable |
| Tools | `tools/store.py` | 5 read + 3 write tools over the SQLite database (`tools/db.py`) |
| Custom nodes | `nodes/` | Empty; reserved for confirmation gate (v1.1) |
| Owner Console server | `server.py` | FastAPI: `/api/chat` and `/api/resume` stream events, `/api/snapshot`, serves the page |
| Owner Console page | `../storefront/` | Plain HTML, CSS and JS; see `storefront/DESIGN.md` |

## 3. Agent internals

`create_deep_agent` supplies the harness around our tools:

- **Planning:** `write_todos` tool; the prompt requires it for multi-step requests.
- **Subagents:** `task` tool delegates to `analyst`, which has `READ_TOOLS` only and its own prompt, keeping reports out of the main context.
- **Filesystem:** built-in virtual files, unused in v1.
- **Memory:** `SqliteSaver` checkpointer (file `apps/chat_memory.db`) keyed by `thread_id`.

## 4. Request flow (UC2: "restock low items")

1. CLI sends the message with `thread_id="owner-1"`.
2. Agent calls `write_todos` with the plan.
3. `low_stock_report` returns P2, P3.
4. `adjust_stock` runs once per item; results are strings.
5. Agent computes the cost from tool results and replies with a table.

For destructive requests (UC5/UC6) step 4 is preceded by a confirmation turn. v1 enforces this by prompt only; v1.1 enforces it with an interrupt (see [specs/06](./specs/06-safety-reliability.md)).

## 5. Boundaries and seams

- **Tool signatures are the backend seam.** Moving from a dict to SQLite changed only `tools/store.py` and `tools/db.py`; agent, prompts and CLI stayed untouched. A real storefront API would be the same story.
- **Read/write split** is the permission seam: any agent or subagent gets the access level by which list it receives.
- **Interface seam:** anything that can call `agent.invoke`/stream with a `thread_id` is a valid front end.

## 6. Target architecture (v2)

```
Web chat (storefront/) ─ streaming ─▶ API server ─▶ Deep Agent
                                                     ├─ persistent checkpointer (SQLite/Postgres)
                                                     ├─ interrupt gate + audit log
                                                     └─ tools ─▶ real store API/DB
Scheduler (ambient mode) ───────────────────────────▶ Deep Agent (briefings, restock drafts)
```

## 7. Constraints

Python 3.14 venv at repo root; DeepSeek credentials via `.env`; in-process, single-user, non-persistent state in v1.
