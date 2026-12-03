# Limitations, Delivery Plan, Open Decisions

_Part of the [spec index](./README.md). Requirement IDs refer to the [PRD](../PRD.md)._

## 10. Known Limitations (v1)

- Order totals use current product prices, not price at purchase; a later `set_price` changes historical totals. Fix in v2 by snapshotting unit price on the order line.
- No concurrency control; the in-memory store is single-process.
- No stock reservation: shipping does not decrement stock (the owner must call `adjust_stock`). Decide in v1.1 whether `update_order_status → shipped` should decrement stock automatically.
- `MemorySaver` memory is non-persistent.
- Confirmation is prompt-enforced until §7.2 ships.
- `prompts/__inti__.py` is misnamed (should be `__init__.py`); works only through namespace-package behaviour.

## 11. Delivery Plan

| Milestone | Deliverables | Spec sections |
|---|---|---|
| M0 (done) | Agent, 8 tools, CLI | 2–6 |
| M1 | Layer 1 tests; interrupt gate; audit log; Layer 2 evals | 7.2, 7.3, 9 |
| M2 | Real backend behind the same tool signatures; persistent checkpointer; web chat | 6.2, 10 |
| M3 | Ambient scheduled briefings; supplier email drafts (draft only) | FR9, FR10 |

## 12. Open Decisions

1. First real backend to integrate (Shopify, WooCommerce, or custom DB).
2. Whether shipping should auto-decrement stock (§10).
3. Cheaper model for the read-only `analyst` subagent to cut cost and latency.
4. Confirmation UX in web chat: inline approval card vs. typed "yes".

