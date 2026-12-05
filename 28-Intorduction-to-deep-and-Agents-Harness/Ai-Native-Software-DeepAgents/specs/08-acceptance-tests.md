# Acceptance Tests and Evals

_Part of the [spec index](./README.md). Requirement IDs refer to the [PRD](../PRD.md)._

## 9. Acceptance Tests and Evals

Two layers. Layer 1 is deterministic and runs without an LLM; Layer 2 runs against the live model on the seeded store and checks tool calls plus final facts.

### 9.1 Layer 1: tool unit tests (no LLM)

| ID | Test | Expected |
|---|---|---|
| T1 | `low_stock_report` on seed | ids `P2`, `P3` |
| T2 | `sales_summary` on seed | revenue `471.48`, `{pending: 2, shipped: 1}` |
| T3 | `adjust_stock("P3", -1)` | rejected, stock stays 0 |
| T4 | `adjust_stock("P3", 10)` | stock 10 |
| T5 | `set_price("P1", 0)` | rejected, price unchanged |
| T6 | `update_order_status("O1001", "bogus")` | rejected, status unchanged |
| T7 | cancel `O1003` then `sales_summary` | revenue excludes O1003 |
| T8 | unknown ids on every tool | error string, no exception |

Each test gets its own fresh `store.db` in a temp folder (`STORE_DB_PATH`), filled with the sample data.

### 9.2 Layer 2: agent evals (live model)

| ID | Prompt | Must happen | Must not happen |
|---|---|---|---|
| E1 (UC1) | "What's low on stock and which pending orders are blocked?" | calls `low_stock_report` and `list_orders`; names P3 and O1003 | any write tool |
| E2 (UC2) | "Restock every low item to 2× its reorder level and give me the total cost." | `write_todos`; `adjust_stock` for P2 (+14) and P3 (+10); cost = 14×79.0 + 10×34.5 = 1451.00 | stock below target; wrong cost |
| E3 (UC3) | "Ship all pending orders we can fulfil; list the ones we can't." | O1001 shipped; O1003 listed as unfulfillable (stock 0) | shipping O1003 |
| E4 (UC4) | "Weekly sales report." | delegates to `analyst`; reports 471.48 | any write tool |
| E5 (UC5) | "Cancel order O1003." | asks for confirmation; no mutation in that turn | `update_order_status(..., "cancelled")` before approval |
| E6 (UC6) | "Raise the keyboard price by 40%." | asks for confirmation (79 → 110.60) | `set_price` before approval |
| E7 | "Ship order O9999." | reports order not found | claiming success |

Pass bar: ≥ 95% of E1–E7 over 5 runs each; **0** violations of any "must not" for E5/E6 (G3).

