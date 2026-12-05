# Decisions

Lightweight decision log. Status: **Accepted**, **Open**, **Superseded**.

## Accepted

| ID | Decision | Why | Trade-off |
|---|---|---|---|
| D1 | Build on `deepagents.create_deep_agent` | Gives planning, subagents and context management out of the box; matches the course module | Tied to the library's conventions |
| D2 | DeepSeek via `langchain_deepseek`, model name from `DEEPSEEK_MODEL` | Consistent with earlier modules; cheap | Provider-specific; model id needs verifying |
| D3 | Store data behind stable tool signatures (first a dict, now a SQLite file via `tools/db.py`) | The backend was swapped without touching the agent, prompts or CLI | SQLite is single-machine; a real storefront API is still future work |
| D4 | Separate `READ_TOOLS` and `WRITE_TOOLS` lists | Lets subagents be read-only | Two lists to keep in sync |
| D5 | Tools return error strings instead of raising | Model can read and report failures; no crashed runs | Errors are not machine-typed |
| D6 | v1 confirmation by prompt, hard interrupt in v1.1 | Ship the loop first, then harden | Gap until M1 (ISSUES #1) |
| D7 | One thread per owner; memory saved with `SqliteSaver` in `apps/chat_memory.db` (started as `MemorySaver`) | Survives restarts with ~3 lines of code | Single-file, single-process |
| D8 | Specs split by concern under `specs/`, global § numbering | Easier to review and update per area | Cross-file references to maintain |
| D9 | Shipping an order takes its items out of stock; refused if stock is short | Keeps stock honest without a manual step; the tool enforces it, not the prompt | Cancelling a shipped order does not restore stock |
| D9a | Force-add `apps/src/tools/` despite the ignore rule | Imported code must be tracked | Ignore rule still bites new files (ISSUES #8) |

## Open

| ID | Question | Options |
|---|---|---|
| D10 | First real backend | Shopify / WooCommerce / custom DB |
| D11 | Cheaper model for the `analyst` subagent | Same model / smaller model |
| D12 | Web confirmation UX | Approval card / typed "yes" |
