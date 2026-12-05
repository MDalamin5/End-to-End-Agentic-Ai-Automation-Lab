# Agent Behaviour

_Part of the [spec index](./README.md). Requirement IDs refer to the [PRD](../PRD.md)._

## 5. Agent Behaviour **[v1 built]**

### 5.1 Construction (`graph/agent.py`)

```python
create_deep_agent(
    model=model,
    name="Storefront_Agent",
    tools=READ_TOOLS + WRITE_TOOLS,
    system_prompt=SYSTEM_PROMPT,
    subagents=[analyst],            # name="analyst", tools=READ_TOOLS, prompt=ANALYST_PROMPT
    checkpointer=checkpointer,     # SqliteSaver on apps/chat_memory.db
)
```

Built-in deep-agent capabilities used: planning (`write_todos`), subagent delegation (`task`), virtual filesystem (unused in v1).

### 5.2 Behavioural requirements

| ID | Requirement | Source |
|---|---|---|
| B1 | Multi-step requests begin with a `write_todos` plan before any write tool call | FR4, G2 |
| B2 | Every number, ID and price in a reply comes from a tool result in the same turn | G4 |
| B3 | Read tools execute immediately without asking | G1 |
| B4 | Before cancelling an order, deleting a product, or changing a price by more than 20%, the agent states the action and asks for confirmation; it proceeds only after an explicit "yes" or if the user's original message was already an explicit confirmation | FR5, G3 |
| B5 | Reports and audits (UC4) are delegated to `analyst`; `analyst` has no write tools | FR6 |
| B6 | Replies lead with the result, then key numbers; lists use tables | UX |
| B7 | On a tool error string, the agent reports it and does not retry blindly or fabricate success | G4 |

### 5.3 Conversation state

- Thread key: `config["configurable"]["thread_id"]` (CLI uses `"owner-1"`). One thread per owner/session.
- `SqliteSaver` stores state in `apps/chat_memory.db`, so memory survives restarts (override path with `CHAT_DB_PATH`). Postgres is the option if several processes ever share it.

