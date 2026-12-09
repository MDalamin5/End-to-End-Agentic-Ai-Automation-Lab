# Spec: Professional Owner Console with Actionable Cards and Richer Sample Data

Status: ready-for-agent. Terms follow [../GLOSSARY.md](../GLOSSARY.md).

## Problem Statement

The Owner Console works, but it looks like a prototype. The Store Snapshot is two plain tables with
four products and three orders. There are no images, no visual hierarchy, and nothing to click. As the
owner, I cannot scan my store at a glance, and I have to type every request from scratch even when
the next step is obvious (for example, a product is Low stock, so I want to restock it). The sample
data is too small to show how the console behaves with a real catalogue.

## Solution

Redesign the Store Snapshot as a professional dashboard of cards, and enlarge the sample data.

- Products appear as a card grid. Each card has a generated colour image, name, price, stock level
  and a Low stock or Out of stock label.
- Orders appear as cards showing status, customer, items and total.
- Cards carry **action buttons**. A button never changes data itself. It puts a ready-made request
  into the chat and sends it, so the Agent does the work through its Tools and the Approval Request
  rules still apply. The Snapshot stays read-only in the sense that all changes go through the chat.
- A small summary row shows headline numbers (for example, Low stock count, Pending orders).
- The page stays plain HTML, CSS and JavaScript with no build step, but the JavaScript is split into
  small modules so it stays readable.

## User Stories

1. As the Owner, I want products shown as image cards, so that I can recognise items at a glance.
2. As the Owner, I want each product card to show name, price and stock, so that I do not need to open a table.
3. As the Owner, I want Low stock and Out of stock products clearly marked with text and colour, so that problems stand out.
4. As the Owner, I want a Restock button on a product card, so that I can ask the Agent to restock without typing.
5. As the Owner, I want a Change price button on a product card, so that I can start a price change quickly.
6. As the Owner, I want order cards showing status, customer, items and total, so that I understand an order without asking.
7. As the Owner, I want a Ship button on pending order cards, so that I can ask the Agent to ship it.
8. As the Owner, I want a Cancel button on pending order cards, so that I can start a cancellation and still get an Approval Request.
9. As the Owner, I want order status shown with a text label as well as colour, so that it is readable without relying on colour.
10. As the Owner, I want clicking a card button to send the request to the chat visibly, so that I see exactly what the Agent was asked.
11. As the Owner, I want card buttons disabled while the Agent is working or waiting for my approval, so that I cannot start two things at once.
12. As the Owner, I want risky actions started from a card to still show the Approval Request card, so that safety is unchanged.
13. As the Owner, I want a summary row of headline numbers, so that I can see store health immediately.
14. As the Owner, I want to switch between Products, Orders and Customers views, so that a large store stays easy to browse.
15. As the Owner, I want a search box over the products view, so that I can find an item in a bigger catalogue.
16. As the Owner, I want to filter products by All, Low stock or Out of stock, so that I can focus on what needs action.
17. As the Owner, I want to filter orders by status, so that I can find pending work.
18. As the Owner, I want each product to have a consistent generated colour image, so that the same item always looks the same.
19. As the Owner, I want the image to show the product's initials, so that two items with similar colours are still distinguishable.
20. As the Owner, I want the snapshot to refresh after every Agent run, so that cards show the result of changes.
21. As the Owner, I want a card to briefly highlight when its data changed, so that I notice what the Agent did.
22. As the Owner, I want the Approval Request card to be clearer and more prominent, so that I do not approve by accident.
23. As the Owner, I want the Approval Request to show what will change and the amount involved, so that I can decide quickly.
24. As the Owner, I want a clear empty state and a loading state, so that the page never looks broken.
25. As the Owner, I want the layout to work on narrow screens, so that I can use it on a small window.
26. As the Owner, I want dark mode to keep working, so that the console stays comfortable at night.
27. As the Owner, I want keyboard access to all card buttons with visible focus, so that the console is usable without a mouse.
28. As the Owner, I want the sample store to include many products, customers and orders in every status, so that I can see the console under realistic load.
29. As a learner reading the code, I want the page split into small, well-named modules with short comments, so that I can understand it in one sitting.
30. As a learner, I want no build tools, so that I can open and edit the files directly.
31. As a developer, I want the existing tests and evals to keep passing, so that the redesign does not break the Agent.

## Implementation Decisions

- **Actionable means "sends a chat message".** A card button builds a plain-language request and submits it through the existing chat path. No new write endpoints are added. The audit log and Approval Request gate are therefore unchanged.
- **Read-only rule preserved.** The glossary definition of Store Snapshot stands. The wording is clarified to say the snapshot offers shortcuts that send a request to the Agent.
- **Images are generated placeholders in the browser.** A colour is derived deterministically from the product name, drawn as a gradient tile with the product's initials. No image files, no downloads, and no new database column.
- **Sample data grows by appending.** Keep the existing products P1–P4, customers C1–C2 and orders O1001–O1003 unchanged. Add roughly 8 more products with a spread of healthy, Low stock and zero stock levels, about 4 more customers, and about 7 more orders covering pending, shipped, delivered and cancelled.
- **Demo data is separate from the test seed (changed during implementation).** Tests and evals hard-code numbers from the small seed (low-stock list, revenue 471.48), so the extra rows are added only for the real console, or when `STORE_DEMO_DATA=1`.
- **Reseeding.** The database only seeds itself when its tables are missing, so the Owner deletes the existing store file once to pick up the new data. This is noted in the docs.
- **Snapshot API shape.** The snapshot endpoint continues to return products and orders. Orders must carry enough for a card (customer name and item lines as well as status and total). Customers are added so the Customers view has data. Existing fields are not removed or renamed, to keep the event stream and tests stable.
- **Summary figures are computed in the page** from the snapshot data, not stored.
- **Front end structure.** Plain HTML, CSS and JavaScript, no framework and no build step (as in DESIGN.md §5). The single script is split into ES modules by job: chat and streaming, card rendering, snapshot loading and filters, and small helpers (escaping, money, colour). Model text is still never inserted as raw HTML.
- **Visual style.** Keep the calm slate-and-white design with one blue accent and dark mode. Add card elevation, clearer type hierarchy and status colours that always come with a text label.
- **Busy state.** Card buttons share the same busy lock as the composer, and are disabled while the Agent runs or an Approval Request is pending.
- **Docs.** Update the Owner Console design document, the glossary entry for Store Snapshot, and the sample-data section of the data model spec.

## Testing Decisions

- **What a good test is.** It checks behaviour seen from outside (what the HTTP API returns), not how the code is arranged inside.
- **One seam: the existing HTTP seam.** Create the app with a fake agent and call it through a test client.
  - The snapshot endpoint returns the larger sample data: more products, customers and orders, every order status present, and at least one Low stock and one zero-stock product.
  - Orders in the snapshot include customer name and item lines.
  - Original sample rows (P1–P4, C1–C2, O1001–O1003) are still present and unchanged.
  - The chat and approval event stream behaves exactly as before.
- **Prior art.** The existing console server tests, the store tool tests, and the eval checks. All of them must still pass without edits to their expectations.
- **Browser behaviour.** Cards, images, filters and buttons are checked by eye in a real browser, since the page has no automated tests (noted in DESIGN.md §7). Card-to-message wording is kept in one small pure function so a test can be added later.

## Out of Scope

- Editing data directly from the snapshot, or any new write endpoint.
- Real product photos, uploads or an image database column.
- Login, multiple users, or a customer-facing shop.
- A chat history sidebar, and redrawing old messages after a reload.
- Fixing the known limits in DESIGN.md §7 (pending approval lost on reload, stale approval guard, Host/Origin check).
- React, Vite or any build tooling.
- Pagination and real-time push updates (the snapshot still refreshes after each run).

## Further Notes

- The grilling round was not formally answered. This spec uses the recommended answers for Q1–Q4, and they should be reviewed.
- Open question for the next grilling round: tabs versus a single scrolling page for Products, Orders and Customers, and which headline numbers go in the summary row.
- Any change to cancellation or price-change cards must keep the 20% price-change rule and the cancel Approval Request unchanged.
