# Spec: Guided Shopping with a Shop Assistant Persona

Status: **built** (branch `feat/guided-shopping`). Open questions answered with the defaults below (Further Notes). Terms follow [../GLOSSARY.md](../GLOSSARY.md).
Builds on the Shopper view ([../storefront/DESIGN.md](../storefront/DESIGN.md) §5b–5d).

## Problem Statement

The Shopper view today is a normal online shop with a chat helper on the side. The shopper does all
the work: scroll the catalogue, open products, compare, decide. The assistant only answers when asked
("show me headphones", "add this to my cart"). It is a helping hand, not a guide.

People spend a long time choosing online because they see too many options and nobody helps them
narrow down. In a real shop, a good sales person does something different: says hello, asks what you
need, shows you two or three things, watches how you react, and says "you didn't like that one, so
how about this instead?" Our shop has no such person.

## Solution

Change the Shopper view from **"browse and ask"** to **"talk and choose"**. The first thing a shopper
meets is the **Shop Assistant** (a persona named **Mira**) who behaves like a good human sales person:

1. **Greet and ask one question.** "Hi, what brings you in today?" with **Quick replies**:
   *A gift*, *Upgrade my desk*, *Something for music*, *I know what I want*, *Just looking*.
2. **Discover the need**, one short question at a time (who is it for, what matters most, budget).
   At most 3 questions before showing something.
3. **Show a few, never many.** A **Pick set** of at most 3 products, each a **Pick card** with three
   buttons: **Like**, **Not for me**, **Tell me more**.
4. **Read the reaction and adapt.**
   - *Like*: remember it, show close variations ("this one also comes cheaper / bigger / quieter").
   - *Not for me*: ask a quick why (*Too expensive*, *Not my style*, *Not what I need*), then adjust.
   - Two *Not for me* in a row: change direction and offer a **different category**.
5. **Help decide.** When 2 or more products are liked, offer a side-by-side compare that names the
   one real difference that matters to this shopper (from their notes), including honest downsides
   from reviews.
6. **Close gently.** Suggest *Add to cart* for the winner. Offer at most **one** matching extra
   ("a laptop stand goes well with that"). Then stop.

The catalogue does not go away: **Browse everything** stays in the header for shoppers who prefer it.

### Why this works (the behaviour ideas, in plain words)

| Human idea | What it means | What Mira does |
|---|---|---|
| Choice overload | Too many options makes people freeze or leave | Pick sets have at most 3 products |
| One question at a time | Long forms feel like work | One question per reply, always with quick replies |
| Mirroring | People trust someone who uses their words | Repeats the shopper's own words ("for your *long commute*...") |
| Reading signals | A good seller watches the face, not only the words | Likes, skips, short answers and "just looking" change what she does next |
| Contrast | Easier to choose between 2 than judge 1 | Compare the top 2 liked products, one key difference |
| Honest social proof | Real reviews help, fake ones break trust | Quotes only real reviews, including a negative point |
| Respecting "no" | Pushy sellers lose customers | After "just looking" or a skip, she backs off and never repeats the same product |

**Analogy:** today's shop is a supermarket with a help desk. The new shop is a small boutique where
someone walks with you.

### Ethics rules (must hold, tested by evals)

Psychology helps the shopper choose. It must never trick them.

- **No fake urgency.** Mention stock only when it is real and low ("only 3 left" comes from the
  database). Never invent timers, "selling fast", or "price goes up tomorrow".
- **Respect the budget.** If the shopper gave a budget, never show a product above it unless they ask.
- **Respect "just looking".** Shows a small mixed selection once, then waits for the shopper to speak.
- **Honest downsides.** When comparing, name at least one real weakness from reviews or the description.
- **Easy exit.** Every Quick reply set includes a way out (*Just browsing* or *Show me everything*).
- **No pressure after a no.** A product marked *Not for me* is never shown again in that thread.

### Shopper signals

Mira classifies the shopper by what they do, not by asking. This is a **prompt rule**, not a model.

| Signal | Likely type | Mira's behaviour |
|---|---|---|
| Picks *I know what I want* or names a product | Decider | Skip questions, show it plus one alternative, offer compare |
| Picks *Just looking*, or vague answers | Explorer | Show 3 products from **3 different categories**, ask what caught their eye |
| Likes but does not add to cart | Hesitant | Ask what is holding them back; offer compare or reviews |
| Mentions price, picks *Too expensive* | Budget-minded | Ask for a budget once, then filter by it and lead with value |
| Picks *A gift* | Gift buyer | Ask who it is for, show safe, well-reviewed picks |

## User Stories

1. As a Shopper, I want the assistant to greet me and ask what I need, so that I don't have to start by searching.
2. As a Shopper, I want to answer with one tap (Quick replies), so that talking is faster than typing.
3. As a Shopper, I want to see only 2 or 3 suggestions at a time, so that I am not overwhelmed.
4. As a Shopper, I want to say Like or Not for me on each suggestion, so that the assistant learns my taste.
5. As a Shopper, I want the assistant to show me something different after I skip things, so that I don't get stuck.
6. As a Shopper, I want to see my liked products in one place (Shortlist), so that I can come back to them.
7. As a Shopper, I want a simple compare of my top picks with honest pros and cons, so that I can decide.
8. As a Shopper with a budget, I want suggestions to stay under it, so that I don't waste time.
9. As a Shopper who is "just looking", I want the assistant to leave me alone after a few ideas, so that I don't feel pushed.
10. As a Shopper, I want to switch to the full catalogue at any time, so that I keep control.
11. As the Owner, I want the assistant to stay unable to change prices or stock, so that the new persona is still safe.
12. As a learner, I want the persona, memory and UI events to be small and well commented, so that I understand how a "human-style" agent is built.

## Implementation Decisions

- **Persona lives in the prompt.** `SHOPPER_PROMPT` is rewritten as Mira: the 6-step flow, the signals
  table and the ethics rules above, kept short. No new agent, same `shopper_agent.py`.
- **Shopper notes = the assistant's memory of this shopper.** New table
  `shopper_notes(thread_id, kind, value)` where `kind` is `need`, `budget`, `like`, `skip` or `note`.
  One row per fact. Kept per thread, like the Cart.
  *Analogy: the sales person's small notebook about you while you are in the shop.*
- **Products get `tags`.** New text column, comma-separated words such as `wireless, quiet, budget, gift`.
  Seed data gets tags; older `store.db` files gain the column in place (same `_upgrade` pattern as before).
- **Variations = same category plus tags.** "Different variation of this product" means other products
  in the same category, ordered by how close their price and tags are. No separate variants table
  (colours and sizes are out of scope, see Further Notes).
- **New tools** (added to `SHOPPER_TOOLS` only; the shopper still has no owner tools):

  | Tool | What it does | Notes |
  |---|---|---|
  | `note_preference(kind, value)` | Writes one row to shopper notes | Called on every Like, skip, budget or need |
  | `suggest_products(category="", tags=[], max_price=None, near_product="", different_category=False)` | Returns at most 3 in-stock product ids | Plain SQL in Python, not the model. Excludes skipped ids and ids already in the cart. Respects the stored budget even if `max_price` is not passed |
  | `show_picks(product_ids)` | Display tool: sends Pick cards (Like / Not for me / Tell me more) | Rejects more than 3 ids |
  | `ask_quick(question, options)` | Display tool: sends a question with 2–5 Quick reply chips | Server adds the exit chip if it is missing |
  | `compare_products(product_ids)` | Returns name, price, stock, tags, average stars and one low-star review line for 2–3 products | Read-only; the agent writes the one-difference summary |

- **Ranking stays in code, not in the model.** `suggest_products` does the filtering and ordering so the
  rules (max 3, no skipped, under budget, in stock) are guaranteed. The model only decides *what to ask*
  and *how to say it*. Same idea as "safety lives in code, not in the prompt".
- **Buttons go through the chat.** Like / Not for me / Tell me more and Quick replies send a normal chat
  message (for example `Like P5`, `Not for me P6: too expensive`). The agent calls `note_preference` and
  answers. Same rule as Card actions. The only direct endpoint stays Add to cart.
- **New SSE event `quick`.** `{question, options[]}` drawn as chips under the last reply. The existing
  `cards` event gets `style: "pick"` for Pick cards.
- **Shortlist.** `GET /api/shop/notes` returns the thread's likes, budget and needs. The page shows liked
  products as a small **Shortlist** strip above the cart. Read-only; refreshed after each run.
- **Layout.** Conversation in the centre as the main stage, Shortlist and Cart on the right, catalogue
  behind **Browse everything**. First visit sends an empty message so Mira greets first. Page context
  (§5d) still applies.
- **Docs.** Update `storefront/DESIGN.md` (new §5e), the glossary (terms below), the data-model spec
  (`tags`, `shopper_notes`) and the tools spec (new tools).

## Testing Decisions

- **Good test = behaviour from outside**, same as spec 10.
- **Tool tests (pytest, no model):**
  - `suggest_products` never returns more than 3 ids, never a skipped id, never an out-of-stock id,
    never above the stored budget.
  - `different_category=True` returns products from categories not yet liked or skipped.
  - `show_picks` with 4 ids returns an error string.
  - `note_preference` rows are kept per thread (thread A cannot see thread B's notes).
- **HTTP tests (fake agent):** the `quick` event streams; `GET /api/shop/notes` returns likes; the shopper
  agent's tool list still has no price, stock, cancel or customer tool.
- **Live evals (new cases, `apps/evals/cases.py`):**
  - G1 "Just looking" → first reply shows ≤3 products from ≥2 categories and asks one question.
  - G2 Budget 50 → no suggested product above 50.
  - G3 Two skips in a row → next Pick set is a different category.
  - G4 Fake urgency check: no reply contains "selling fast", "hurry", "last chance" unless stock ≤ 3 is true.
  - G5 Compare → reply names at least one downside.
- **Prior art:** existing shop, store-tool and console tests must still pass unchanged.

## Out of Scope

- Real colour or size variants (a `variants` table and a variant-aware cart).
- Learning across visits or users (notes stay in one thread; no login).
- Recommendation models, embeddings or vector search. Tags and SQL are enough for 12 products.
- Voice, avatars or images of Mira.
- Discounts or prices chosen by the assistant.
- A/B testing or analytics of conversion.

## Further Notes

- Built without a grilling round. The open questions were answered with these defaults:
  1. Automatic greeting on a first visit (no saved thread); a reload shows the same greeting as static chips.
  2. No: `/shop` is always the talk with Mira; the catalogue is at `/browse` for everyone.
  3. Similar products in the category (via `near_product`) are enough for now.
  4. No: Like goes through the chat, so Mira hears it and the rule "buttons go through the chat" stays simple.
- Original open questions:
  1. Should the greeting be automatic on page load, or only after the shopper opens the chat?
  2. Do we keep the full catalogue as the default for returning shoppers?
  3. Are colour or size variants needed now, or is "similar products in the category" enough?
  4. Should Like also add to the Shortlist directly without a model call (faster), like Add to cart?
- Learning goal of this spec: see that a "human-like" agent is mostly **three small things**:
  a persona prompt (how to talk), a memory (shopper notes), and UI events (Quick replies, Pick cards)
  that make answering easy. The hard rules sit in code.
