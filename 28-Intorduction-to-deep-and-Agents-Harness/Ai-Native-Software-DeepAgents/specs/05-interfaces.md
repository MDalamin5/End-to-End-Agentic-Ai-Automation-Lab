# Interfaces

_Part of the [spec index](./README.md). Requirement IDs refer to the [PRD](../PRD.md)._

## 6. Interfaces

### 6.1 CLI **[v1 built]** (FR1)

- `python -m src.main` from `apps/`; prompt `you>`, reply `agent>`; `exit`/`quit` ends the session; empty input is ignored.
- Invocation: `agent.invoke({"messages": [{"role": "user", "content": text}]}, cfg)`; reply is `result["messages"][-1].text`.

### 6.2 Web chat **[v2, built: Owner Console]**

Design and event contract: [../storefront/DESIGN.md](../storefront/DESIGN.md). Run from `apps/` with `python -m src.server`, then open http://127.0.0.1:8000 (local only, no login).

- `POST /api/chat` and `POST /api/resume` stream server-sent events: `plan`, `tool_call`, `tool_result`, `approval`, `reply`, `error`, `done`.
- An `approval` event is the web form of the interrupt in §7.2; the page answers it through `/api/resume`.
- `GET /api/snapshot` feeds the read-only Store Snapshot panel.
