# Overview and Architecture

_Part of the [spec index](./README.md). Requirement IDs refer to the [PRD](../PRD.md)._

## 1. Scope

Implements a chat-driven operator console for an e-commerce store, built on `deepagents.create_deep_agent` (LangChain / LangGraph). This spec defines the data model, tool contracts, agent behaviour, safety rules, interfaces and acceptance tests.

## 2. System Overview

```
Owner ─▶ Chat interface ─▶ Deep Agent graph ─▶ Tools ─▶ Store backend
                              │  ├─ planner (write_todos)
                              │  ├─ checkpointer (conversation memory)
                              │  └─ subagent: analyst (read-only)
                              └─ Model (DeepSeek via langchain_deepseek)
```

### 2.1 Code layout

| Path (under `apps/`) | Responsibility |
|---|---|
| `src/model.py` | Constructs the chat model; reads `DEEPSEEK_API_KEY`, optional `DEEPSEEK_MODEL` |
| `src/prompts/systemPrompt.py` | `SYSTEM_PROMPT` (main agent), `ANALYST_PROMPT` (subagent) |
| `src/tools/db.py` | SQLite file (`apps/store.db`, override with `STORE_DB_PATH`): schema, sample data, `query`/`execute` helpers |
| `src/tools/store.py` | Tool functions over the database, `READ_TOOLS`, `WRITE_TOOLS` |
| `src/graph/agent.py` | Builds the compiled agent graph (`agent`) |
| `src/main.py` | CLI chat loop (`python -m src.main` from `apps/`) |
| `src/nodes/` | Reserved for custom graph nodes (e.g. confirmation gate, v1.1) |
| `../storefront/` | Reserved for web UI/backend (v2) |

