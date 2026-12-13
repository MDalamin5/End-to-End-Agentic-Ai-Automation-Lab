# The AI Shop, Explained in Plain Words

A guide for people who don't write code: shop owners, managers, students and anyone curious about "AI agents".
No technical knowledge needed.

---

## In one sentence

This is a small online shop where **you run everything by chatting**, the way you would talk to a trusted shop manager, and where **shoppers are helped by a friendly AI sales assistant named Mira**.

---

## The problem it solves

Running an online shop usually means clicking through many separate screens:

- one screen for **products and prices**,
- one for **stock** (how many you have left),
- one for **orders**,
- one for **customers**,
- and a spreadsheet for **"how did we do this week?"**

None of this is hard. It is just slow, repetitive, and spread across many places. Owners of small shops can spend **two to three hours a day** on it.

**The idea:** what if you could just *say* what you want?

> "Restock everything that is running low and tell me what it costs."

…and it gets done, while you watch.

---

## The two sides of the shop

### 1. The Owner Console (for you, the owner)

![Owner Console: a chat on the left and a live overview of products, stock and orders on the right](images/owner-console.png)

- **Left side: a chat box.** You type what you want in normal words.
- **Right side: your shop at a glance.** Products, stock levels, orders and customers, with warning labels like *Low stock* and *Out of stock*.
- **Shortcut buttons** like *Restock* or *Change price* on each product. Pressing one simply writes the request into the chat for you.

Things you can ask:

| You type | What happens |
|---|---|
| "What's low on stock?" | It checks and lists the items running out |
| "Restock everything that is low and tell me the cost" | It makes a short to-do list, restocks each item, then shows you the total |
| "Ship all pending orders we can fulfil" | It checks each order against stock and ships the ones it can |
| "Give me a sales report" | It hands the job to a helper that reads the numbers and writes a summary |
| "Cancel order O1003" | **It stops and asks you first.** Nothing happens until you press *Approve* |

### 2. The Shop (for your customers)

![The shop catalogue with product pictures, prices, ratings and Mira the shop assistant on the left](images/shop-catalogue.png)

Shoppers see a normal online shop: product pictures, prices, star ratings, discounts, a cart and a checkout.

The difference is **Mira**, the shop assistant on the left. Instead of making shoppers scroll through everything, Mira behaves like a good sales person in a small boutique:

1. **Says hello and asks one simple question**: "What brings you in today?" with one-tap answers like *A gift* or *Just looking*.
2. **Shows only two or three products**, never a wall of choices.
3. **Listens to reactions.** Each suggestion has *Like*, *Not for me* and *Tell me more* buttons. If you skip two things in a row, she tries something different.
4. **Helps you decide** by comparing your favourites side by side, including honest downsides from real reviews.
5. **Suggests at most one extra item**, then stops. No pushing.

![A product page with specifications, delivery date, star rating breakdown and customer reviews](images/product-page.png)

---

## How it works (the shop manager analogy)

Imagine you hire a **very fast shop manager**. You never touch the records yourself; you just talk to the manager.

| In a real shop | In this software |
|---|---|
| **You**, the owner | The person typing in the chat |
| **The manager** | The **AI agent**: the part that understands your request and decides what to do |
| **The manager's brain** | The **AI model** (a large language model, like the one behind ChatGPT) |
| **The manager's job description** | Written instructions the AI reads before every conversation: who it is, what it may do, the rules |
| **The staff's hands** | **Tools**: small, precise programs that read or change the shop's records. The AI can't touch the records directly; it can only ask a tool to |
| **The filing cabinet** | A small database holding products, customers and orders |
| **The manager's to-do list** | For bigger jobs, the AI writes a checklist first, then ticks items off |
| **An assistant who can only look, never touch** | A **helper agent** used for reports. It can read numbers but can't change anything |
| **The manager's notebook** | **Memory**: it remembers what you said earlier, even after you close the window |
| **"Boss, are you sure?"** | **Approval step**: risky actions pause and wait for your *Approve* |

So when you type *"Restock everything that is low"*, the manager:

1. **Thinks**: "This has several steps, let me write a to-do list."
2. **Acts**: asks a tool "what is low on stock?"
3. **Looks** at the answer: two items.
4. **Acts again**: restocks each one.
5. **Reports back**: a short table with the total cost.

This **think → act → look → repeat** loop is what people mean by an **"AI agent"**. A plain chatbot only talks; an agent can *do things*.

---

## Why you can trust it

AI can make mistakes, so the important rules are **built into the software itself**, not just "asked nicely" of the AI.

- **Risky actions need your approval.** Cancelling an order, or changing a price by more than 20%, freezes everything until you press *Approve* or *Decline*. Think of it as a **locked door**, not a polite request: the AI cannot get past it on its own.
- **No made-up numbers.** Every figure the AI reports comes from the shop's real records, not from its imagination.
- **Shoppers can't touch the owner's controls.** Mira, the shopping assistant, has no ability to change prices, stock or orders. She can only look at products and manage the shopper's own cart.
- **Honest selling.** Mira follows written ethics rules:
  - no fake urgency ("only 3 left!" appears only when it is actually true),
  - no fake reviews,
  - she stays within the shopper's budget,
  - and after "Not for me", that product is never shown again.
- **Every change is written down** in a log, like a diary: what changed, when, and the before and after.

---

## What it is *not* (yet)

This is a **learning and demonstration project**, not a finished business product.

- It is a **demo shop** with 12 sample products. **No real payments** are taken.
- It runs on one computer, for one owner at a time.
- It is not yet connected to real shop platforms such as Shopify or WooCommerce.

---

## Why "AI-native"?

Most software today is built as **screens, menus and buttons**, and AI is added later as a small chat bubble in the corner.

**AI-native** flips that around: the conversation *is* the main way in. Screens still exist, but mostly to **show** you what is happening, while the work itself is asked for in plain language.

It is the difference between **learning where every switch is in a control room** and **telling a capable colleague what you need**.

---

## Common questions

**Do I need to know any programming to use it?**
No. If you can send a text message, you can run the shop. (Someone technical does need to install it once; see the [project README](../README.md).)

**Can the AI do something I didn't ask for, like cancel orders?**
Anything risky stops and asks you first. That check is part of the software, so the AI cannot skip it.

**Will it remember what we talked about yesterday?**
Yes. Conversations are saved, so you can pick up where you left off.

**Which AI does it use?**
It uses an AI model from DeepSeek. The design allows swapping in another model.

**Is Mira pushy?**
No, on purpose. She shows at most three products at a time, respects "just looking", and stops after suggesting one extra item.

---

## Words you may hear

| Word | What it means |
|---|---|
| **AI agent** | An AI that can take actions (use tools), not just chat |
| **Deep agent** | An agent that can also plan with a to-do list, hand work to helpers and keep notes |
| **Tool** | A small, precise program the AI is allowed to use, such as "check stock" or "ship order" |
| **Large language model (LLM)** | The AI "brain" that understands and writes text |
| **Human-in-the-loop** | A person must approve certain actions before they happen |
| **Prompt** | The written instructions the AI reads |
| **AI-native** | Software designed around conversation from day one |

---

*Want the technical walkthrough? Read [LEARN.md](../LEARN.md). Want to install and run it? See the [README](../README.md).*
