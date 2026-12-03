# Interfaces

_Part of the [spec index](./README.md). Requirement IDs refer to the [PRD](../PRD.md)._

## 6. Interfaces

### 6.1 CLI **[v1 built]** (FR1)

- `python -m src.main` from `apps/`; prompt `you>`, reply `agent>`; `exit`/`quit` ends the session; empty input is ignored.
- Invocation: `agent.invoke({"messages": [{"role": "user", "content": text}]}, cfg)`; reply is `result["messages"][-1].text`.

### 6.2 Web chat **[v2]**

Out of scope for v1. Requirements for later: streaming tokens and tool-call events, rendering of the todo plan, and an approval card for confirmation interrupts (§7.2). Lives in `storefront/`.

