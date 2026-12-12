# Realism checklist: what makes the Shopper view feel like a real shop

The one list for "make the shop more realistic". Each item is a habit real online shops have.
`[x]` = built, `[ ]` = not yet. To make the shop more real: pick a few `[ ]` items with the user,
build them, tick them here. Add new habits as you spot them.

Ethics rules from [spec 11](../specs/11-guided-shopping.md) (section "Ethics rules")
apply to every item: real stock and real prices only, no fake urgency or fake reviews.
Last checked against the running app on 2026-12-12 (`apps/screenshot.py`).

## Looking at products
- [x] Catalogue with category chips, search and sort (`/browse`)
- [x] Product page: rating, reviews, sale price, quantity, related products
- [x] Real low-stock badge ("Only 3 left") and Out of stock state
- [x] Product pictures: a drawn SVG per demo product in `storefront/img/<id>.svg`; a product
      without one falls back to coloured initials
- [ ] Several pictures per product (a small gallery)
- [x] Specs table on the product page (`SPECS` in `apps/src/tools/db.py`)
- [x] Rating breakdown (how many 5★, 4★ ...)
- [ ] Sorting and filtering reviews
- [x] "You might also like" always shows 4: same category first, then the best rated elsewhere
- [ ] Recently viewed products
- [ ] Mira knows the specs and the delivery date (today only the page shows them)
- [ ] Colour or size variants (out of scope in spec 11: needs a `variants` table)

## Trust and delivery
- [x] "Ships in 1–2 days", free delivery, 30-day returns lines
- [x] "Verified buyer" on reviews
- [x] An expected delivery date ("Arrives by Wed 16 Dec": 3 working days, weekends skipped)
- [ ] A delivery cost rule (free over $50, otherwise a fee) so the cart total can change
- [ ] Returns and shipping pages behind those links

## Cart and checkout
- [x] Cart page, mini cart, checkout form, "order placed" page
- [x] Change quantity or remove a line on the cart page
- [ ] Promo code box (the shop's own codes only; Mira never invents discounts)
- [ ] Order status the shopper can look up later (placed → shipped → delivered)
- [ ] Cart kept after a reload or new chat (today it is per chat thread)

## The assistant (Mira)
- [x] Greets first, asks one question at a time with Quick replies
- [x] Pick cards with Like / Not for me / Tell me more, and a Shortlist
- [x] Knows which page the shopper is on (page context)
- [ ] Remembers the shopper across visits (out of scope in spec 11: needs a login)
- [ ] Hands over to "a human" when stuck (a fake contact form is enough)

## Small screens
- [x] Catalogue becomes one column; Mira opens from the header button
- [ ] Sticky "Add to cart" bar on the phone product page
