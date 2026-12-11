# Data Model

_Part of the [spec index](./README.md). Requirement IDs refer to the [PRD](../PRD.md)._

## 3. Data Model **[v1 built]**

All state lives in a SQLite file (`apps/store.db`) with tables `products`, `customers`, `orders`, `order_items`. IDs are opaque strings.

```
Product  { id: "P#",  name: str, price: float > 0, stock: int >= 0, reorder_at: int >= 0 }
Customer { id: "C#",  name: str, email: str }
Order    { id: "O####", customer: Customer.id, items: { Product.id: qty:int > 0 },
           status: "pending" | "shipped" | "delivered" | "cancelled" }
```

Derived value: `order_total = round(Σ product.price × qty, 2)` using the **current** product price (v1 limitation; see §10).

Seed data (used by tests): P1 Wireless Mouse 19.99/42/10, P2 Mechanical Keyboard 79.0/6/10, P3 USB-C Hub 34.5/0/5, P4 27in Monitor 249.0/12/4; C1 Rafi Ahmed, C2 Nusrat Jahan; O1001 (C1: P1×2, P4×1, pending), O1002 (C2: P2×1, shipped), O1003 (C1: P3×3, pending).

### 3.1 Guided shopping additions (spec 11) **[built]**

```
Product.tags   text, comma-separated words, e.g. "wireless, quiet, music, gift"
ShopperNote    { thread_id: str, kind: "need" | "budget" | "like" | "skip" | "note", value: str }
```

- `tags` lives in `db.TAGS` and is written into the column by `_upgrade`, so new and older `store.db` files get it the same way.
- `shopper_notes` has one row per fact, per thread (like the cart). `like`/`skip` values are product ids; `budget` is a plain number and the newest one wins.
