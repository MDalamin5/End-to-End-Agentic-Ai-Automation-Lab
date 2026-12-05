# Issues

Known problems and gaps. Severity: **H** breaks a PRD goal, **M** limits correctness or maintainability, **L** cosmetic. Source specs in parentheses.

| # | Sev | Issue | Fix | Milestone |
|---|---|---|---|---|
| ~~1~~ | H | Confirmation for destructive actions is prompt-only; the model can skip it (G3, FR5) | LangGraph `interrupt` / `interrupt_on` for cancel and price change >20% | M1 ✅ **Fixed: `interrupt()` gate in `store.py`, CLI approval loop in `main.py`** |
| 2 | H | Layer 1 tests and Layer 2 eval harness written (`apps/evals/`); full eval run pending (specs/08) | Layer 1 tool tests T1–T8, then Layer 2 evals E1–E7 | M1 |
| 3 | H | Live agent verified once (E1 passed, `deepseek-flash` model id works); full E1–E7 x5 run done: 100% on outcomes, 0 safety violations; agent often skips the `write_todos` plan (soft check, 0-2 of 5), prompt rewording did not fix it | `python -m evals.run_evals` from `apps/` | M1 |
| ~~4~~ | M | No audit log of write actions (FR8) | Append-only JSONL per specs/06 §7.3 | M1 ✅ **Fixed: `tools/audit.py` writes `apps/audit.jsonl`** |
| 5 | M | Order totals use current price, so a price change rewrites history | Snapshot unit price on the order line | M2 |
| ~~6~~ | M | Shipping does not decrement stock | Decide policy, then implement | M1 | **Fixed: shipping takes items out of stock** |
| ~~7~~ | M | `MemorySaver` loses memory on restart | Persistent checkpointer | M2 | **Fixed: `SqliteSaver`, file `apps/chat_memory.db`** |
| ~~8~~ | M | Repo `.gitignore` line 177 `tools/` ignores `apps/src/tools/`; new files there need `git add -f` | Add `!**/apps/src/tools/` exception | now ✅ **Fixed: `.gitignore` exception added** |
| ~~9~~ | M | `main.py` has no error handling; a model/API error ends the session | Catch, print, continue | M1 ✅ **Fixed: `main.py` catches errors and keeps the session** |
| ~~10~~ | L | `prompts/__inti__.py` is misnamed | Rename to `__init__.py` | now | **Fixed** |
| 11 | L | `nodes/` and `storefront/` are empty placeholders | Fill in M1/M2 | M1/M2 |
| 12 | L | Data is sample data in SQLite, not a real catalog | Real storefront adapter | M2 |
