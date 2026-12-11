# Tool Contracts

_Part of the [spec index](./README.md). Requirement IDs refer to the [PRD](../PRD.md)._

## 4. Tool Contracts (FR2, FR3) **[v1 built]**

All tools are LangChain `@tool` functions. They **never raise on bad input**; they return an error string (G4, §7).

### 4.1 Read tools (`READ_TOOLS`)

| Tool | Args | Returns |
|---|---|---|
| `search_products` | `query: str = ""` | `list[{id, name, price, stock, reorder_at}]`, case-insensitive name substring; empty query returns all |
| `low_stock_report` | none | Products where `stock <= reorder_at` (same shape) |
| `list_orders` | `status: str = ""` | `list[{id, customer, items, status, total}]`; empty status returns all |
| `get_customer` | `customer_id: str` | `{id, name, email, orders: [order ids]}` or `"Unknown customer <id>"` |
| `sales_summary` | none | `{revenue: float, orders_by_status: {status: count}}`; revenue excludes `cancelled` |

### 4.2 Write tools (`WRITE_TOOLS`)

| Tool | Args | Success | Rejections (returned as string, no mutation) |
|---|---|---|---|
| `adjust_stock` | `product_id: str, delta: int` | `"<name> stock is now <n>"` | unknown product; result would be `< 0` |
| `set_price` | `product_id: str, new_price: float` | `"<name> price changed <old> -> <new>"` | unknown product; `new_price <= 0` |
| `update_order_status` | `order_id: str, status: str` | `"Order <id> is now <status>"`. The first move from `pending` to `shipped`/`delivered` also subtracts each item's quantity from stock | unknown order; status not in the allowed set; shipping/delivering a pending order when stock is short |

### 4.2b Guide tools (`GUIDE_TOOLS`, shopper agent only, spec 11)

| Tool | Args | Returns |
|---|---|---|
| `note_preference` | `kind, value` | `"Noted: <kind> = <value>."`; refuses unknown kinds, unknown product ids, non-number budgets |
| `suggest_products` | `category="", tags=[], max_price=None, near_product="", different_category=False` | At most 3 `{id, name, price, category, tags, stock, rating}`. Only in stock; never skipped, liked or in the cart; never above the stored budget (`max_price` can only narrow it); one per category when no category/near product is given |
| `show_picks` | `product_ids` | Display tool: Pick cards (`cards` event, `style: "pick"`). Refuses more than 3; drops skipped ids |
| `ask_quick` | `question, options` (2 to 5) | Display tool: `quick` event. Adds "Just browsing" if no way out is present |
| `compare_products` | `product_ids` (2 to 3) | `[{id, name, price, stock, tags, rating, low_review}]`, read-only |

### 4.3 Tool design rules

1. Read and write tools stay in separate lists so a subagent can be granted read-only access.
2. Tool docstrings are the model's API documentation; any rule the model must follow at call time (e.g. "confirm first if change exceeds 20%") belongs in the docstring and the system prompt.
3. Adding a tool: implement in `store.py`, add to `READ_TOOLS` or `WRITE_TOOLS`, add an eval case (§9).

