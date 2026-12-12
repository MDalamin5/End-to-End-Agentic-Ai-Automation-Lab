# Owner Console: Design Plan

The owner's web window onto the deep agent. One screen, local only, no build tools.
Terms are defined in [../GLOSSARY.md](../GLOSSARY.md).

## 1. What it is

The Owner Console is a chat window plus a read-only **Store Snapshot**. The owner types what
they want; the agent plans, uses tools and answers. The snapshot lets the owner see the effect.
All changes happen through the chat, never from the panel.

## 2. Layout

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ ◧ Owner Console   Run your store from one chat            ● Connected  [New] │
├───────────────────────────────────────────────┬─────────────────────────────┤
│  CHAT                                         │  STORE SNAPSHOT             │
│                                               │  Products                   │
│            ┌─────────────────────────┐        │  ┌───────────────────────┐  │
│            │ restock what is low     │  you   │  │ Mouse       42   ok    │  │
│            └─────────────────────────┘        │  │ Keyboard     6   LOW   │  │
│  ▸ Plan  ☑ find low  ☐ restock  ☐ total       │  │ USB-C Hub    0   LOW   │  │
│  ▸ Used 3 tools (click to expand)             │  └───────────────────────┘  │
│  ┌───────────────────────────────────┐        │  Orders                     │
│  │ Restocked both items. Total ...   │ agent  │  ┌───────────────────────┐  │
│  └───────────────────────────────────┘        │  │ O1001 pending  $288.98│  │
│  ┌─ Approval Request ────────────────┐        │  │ O1002 shipped   $79.00│  │
│  │ Cancel order O1003 ($103.50)      │        │  └───────────────────────┘  │
│  │ [ Approve ]   [ Decline ]         │        │  Updated just now           │
│  └───────────────────────────────────┘        │                             │
│  ┌───────────────────────────────┐ [Send]     │                             │
│  │ Ask the store anything...     │            │                             │
│  └───────────────────────────────┘            │                             │
└───────────────────────────────────────────────┴─────────────────────────────┘
```
Below 900px wide the snapshot stacks under the chat.

## 3. How the page and the server talk

One server (`apps/src/server.py`), three endpoints, plain JSON.

| Endpoint | Does |
|---|---|
| `POST /api/chat` `{message, thread_id}` | Runs the agent and **streams events** back |
| `POST /api/resume` `{approve, thread_id}` | Answers an Approval Request; the same run continues and streams on |
| `GET /api/snapshot` | Products and orders for the right-hand panel |

Events on the stream (server-sent events, one JSON object per `data:` line):

| Event | The page draws |
|---|---|
| `plan` | A checklist card (the agent's to-do list) |
| `tool_call` / `tool_result` | A step row inside the collapsed "Used N tools" group |
| `approval` | An Approval Request card with Approve / Decline |
| `reply` | The agent's answer as a chat bubble (tables and bold supported) |
| `error` | A red notice; the session stays usable |
| `done` | Re-enables the input and refreshes the snapshot |

A **New chat** button creates a new `thread_id`, which is a blank notebook page.

## 4. Visual style

Calm and professional: slate and white, one blue accent, lots of space.

| Token | Light | Dark (follows the system) |
|---|---|---|
| Page background | `#f6f7f9` | `#0f1217` |
| Cards | `#ffffff` | `#171b22` |
| Text | `#1b2430` | `#e6e9ee` |
| Muted text | `#667085` | `#98a2b3` |
| Accent | `#2563eb` | `#5b8def` |
| Warning (approval, low stock) | `#b45309` on `#fffbeb` | `#fbbf24` on `#2a2111` |
| Success / danger | `#15803d` / `#b91c1c` | `#4ade80` / `#f87171` |

System font stack (Inter if installed), 15px base, 12px rounded cards, 1px borders, a very soft
shadow. Status is never colour alone: low stock and order status have text labels too.

## 5. Decisions made (and why)

- **Plain HTML, CSS and JS served by FastAPI.** No build step, so the whole front end can be read in one sitting.
- **Streaming, not a spinner.** Seeing the plan and tool calls arrive is the best way to learn how the agent works.
- **Steps collapsed by default.** Owners care about the answer; learners can expand the steps.
- **Snapshot is read-only.** Keeps "all control from the chat" true.
- **Local only (`127.0.0.1`), no login.** The agent can change real records, so it must not be exposed. A login is out of scope.

## 5a. Cards and demo data (added later)

- The snapshot is three tabs (Products, Orders, Customers) of cards, a summary row, filters and search.
- Product pictures are generated colour tiles with initials (no image files).
- Card buttons call `ask()` in `js/chat.js` with a sentence from `requestFor()` in `js/cards.js`. They never write directly.
- The page is split into ES modules in `storefront/js/`: helpers, markdown, cards, snapshot, chat, main.
- Demo data (`DEMO` in `apps/src/tools/db.py`) is added only for the real console. Tests and evals use the small seed because their expected numbers depend on it. Set `STORE_DEMO_DATA=1/0` to force. Delete `apps/store.db` once to reseed.

## 5b. Chat cards and the Shopper view (added later)

- **Chat cards.** The agent calls a Display tool (`show_products`, `show_orders`, `show_customers`). The server sends a `cards` event built from live database rows and the page draws cards in the chat. The agent writes only one short sentence.
- **Shopper view** at `/shop`: its own chat with a separate, restricted agent (`/api/shop/chat`), a cart panel, and a full product page at `/product/<id>` (one page, small client-side router, the chat is kept when you open a product).
- **Cart** is stored per thread. The Add to cart button calls `/api/shop/cart` directly (a cart moves no stock, so no model call or approval). This is the one deliberate exception to "card buttons go through the chat". **Place order** still goes through the agent and makes a pending order.
- **Safety.** The Shopper agent is built with only look, show, cart and place-order tools. It has no price, stock, cancel, customer or sales tool.
- Old `store.db` files are upgraded in place (new `category`, `description` columns and a `carts` table).

## 5c. A shop that feels real (added later)

- `/shop` is a browsable catalogue (hero, category chips, search, sort), not only a chat. The assistant is docked on the right (a drawer on small screens) and stays alive while you move between `/shop`, `/product/<id>`, `/cart` and `/checkout`.
- Product pages show rating and reviews, sale price, a quantity box and related products. Ratings are the average of the `reviews` table (demo data only).
- **Checkout is a form that calls `/api/shop/checkout` directly**, not the model: a form with a name and address should not pass through an LLM. The chat's `place_order` tool and the form share one function (`tools/checkout.py`), so the stock check and audit log apply to both. This replaces the earlier "Place order always goes through the agent" decision.
- Orders keep their delivery address in a `shipments` table; the owner sees it on order cards. Orders from one email share one customer.
- Older `store.db` files gain `compare_at`, `reviews` and `shipments` in place.

## 5d. Layout and page context (added later)

- Chat on the **left**, the shop on the right (`order: -1` in CSS; the page content still comes first in the HTML). Cards inside the chat are compact rows so several fit in the narrow panel.
- **Page context.** Each shopper message carries a short line about the current page (`Viewing product P6 "Bluetooth Speaker"...`). The server turns it into a first line `[Page context: ...]` (flattened to one line, 200 characters at most) and the shopper prompt tells the agent it is from the website, not typed by the customer. This is what makes "add this to my cart" work.

## 5e. Guided shopping with Mira (spec 11, added later)

- **`/shop` is now a conversation, not a catalogue** ("talk and choose"). The chat is the main stage in the
  centre (`body.guided` in CSS), with the **Shortlist** and a small **Cart** on the right. The catalogue moved
  to **`/browse`**, behind **Browse everything** in the header; there the chat docks on the left as before.
- **Mira speaks first.** On a first visit (no saved thread) the page sends an empty message; the server turns
  it into `[The shopper just arrived ...]` and Mira greets with Quick replies. On a reload the page shows the
  same greeting as static chips (no model call). **New chat** greets again.
- **New SSE event `quick`** `{question, options[]}`: chips drawn under the last reply. Tapping one sends its
  words as a normal chat message. Older chip sets fade once answered.
- **Pick cards** are the `cards` event with `style: "pick"`: Like / Not for me / Tell me more. Like every other
  card button they send a sentence through the chat (`Like P5`, `Not for me P5`), so the model notes the
  reaction. Add to cart stays the only direct endpoint.
- **Shortlist** comes from `GET /api/shop/notes?thread_id=` (likes, budget, needs), refreshed after each
  answer. Read-only; with 2+ likes it offers a Compare button.
- **Rules in code.** `suggest_products` filters and ranks (max 3, in stock, no skipped/liked/carted product,
  under the stored budget, one per category when there is no direction), and `show_picks` drops skipped ids.
  The prompt only decides what to ask and how to say it.
- **Found while testing live:** the model can call two tools at once (two threads). `db.connect` now builds
  and upgrades a database under a lock, and marks it done only after every table exists.

## 5f. Realism checklist items (added later)

The list of what is built and what is next lives in [REALISM.md](REALISM.md). Decisions:

- **Pictures are drawn SVGs**, one per demo product in `img/<id>.svg`, not stock photos: no downloads
  and no licences. The server sends `image` (or null) on products and cart lines (`db.image_url`), so
  the page never guesses a file name. Each drawing's background reaches past its frame, so the whole
  object shows in wide and square boxes alike.
- **The server works out the delivery date** (`views.arrives_by`: 3 working days), so it can be tested
  with fixed dates. Out of stock = no date.
- **Specs are plain data** (`SPECS` in `db.py`, next to `TAGS`): nothing in the shop changes them.

## 6. Out of scope

Login or multiple users, a chat history sidebar (the agent remembers the thread, the page does not
redraw old messages after a refresh), file upload, mobile app, editing data from the snapshot panel.

## 7. Known limits (found in review)

- **A pending Approval Request is lost on page reload.** The agent stays frozen in its saved
  notebook, but the page cannot redraw the card. Nothing runs without approval, so this is safe,
  just awkward: use **New chat**. A fix would be an endpoint that reports pending approvals.
- **A stale approval is not guarded.** Answering twice (for example from a second tab) sends a
  second resume to a thread that may not be frozen any more. The page disables the card after one
  click, but the server does not check. Not tested.
- **Local-only is by address, not by login.** The server listens on `127.0.0.1`, and browsers block
  other websites from posting JSON to it, but a hostile page using DNS rebinding could still reach
  it. Fine for a learning project; add a Host/Origin check before any wider use.
- **The page itself is not covered by automated tests.** The server's event stream is (see
  `apps/tests/test_console_server.py`); the look and feel was not verified in a real browser in
  the session that built it, so check it once by eye.
