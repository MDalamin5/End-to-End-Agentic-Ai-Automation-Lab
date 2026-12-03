# Safety and Reliability

_Part of the [spec index](./README.md). Requirement IDs refer to the [PRD](../PRD.md)._

## 7. Safety and Reliability

### 7.1 Input validation **[v1 built]**

Each write tool validates existence and bounds (§4.2). State is mutated only after all checks pass, so a rejected call has no side effects.

### 7.2 Hard confirmation gate **[v1.1]** (FR5)

Prompt-level confirmation (B4) is advisory. v1.1 enforces it in code:

- Wrap `update_order_status(status="cancelled")` and `set_price` where `|new − old| / old > 0.20` with LangGraph `interrupt()` (or deepagents `interrupt_on` config for those tool names).
- Resume payload: `{"approve": bool}`. On `false`, the tool returns `"Cancelled by owner"` and does not mutate.
- Acceptance: zero destructive mutations in the eval set without a recorded approval (PRD §9 metric).

### 7.3 Audit log **[v1.1]** (FR8)

Every write tool appends `{ts, thread_id, tool, args, before, after, approved_by}` to an append-only log (JSONL in v1.1, table in v2). Rejected calls are logged with `result: "rejected"`.

### 7.4 Failure handling

| Failure | Behaviour |
|---|---|
| Unknown ID / bad value | Tool returns error string; agent reports it (B7) |
| Model/API error | `max_retries=2` on the model client; the CLI surfaces the exception and the session stays alive (v1.1: catch and print) |
| Partial bulk failure (UC3) | Agent continues remaining items, then reports succeeded and failed lists separately |
| Secrets | `DEEPSEEK_API_KEY` from `.env` via `python-dotenv`; never logged or committed |

