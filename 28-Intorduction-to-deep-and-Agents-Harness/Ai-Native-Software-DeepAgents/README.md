<div align="center">

# AI-Native E-Commerce Store: Run an Online Shop From One Chat Window

**An open-source AI agent that operates an online store from natural-language chat, plus an AI shopping assistant that guides customers like a real sales person. Built with LangChain Deep Agents, LangGraph, FastAPI and plain JavaScript.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Deep Agents](https://img.shields.io/badge/LangChain-Deep_Agents-1C3C3C)](https://github.com/langchain-ai/deepagents)
[![LangGraph](https://img.shields.io/badge/LangGraph-Human--in--the--loop-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/tests-122_passing-brightgreen)](apps/tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](../../LICENSE)

[Not technical? Start here](docs/GUIDE.md) •
[Features](#features) •
[How it works](#how-it-works) •
[Quick start](#quick-start) •
[Learn the code](LEARN.md) •
[FAQ](#faq)

![Owner Console: an AI agent chat on the left and a live store dashboard on the right](docs/images/owner-console.png)

</div>

---

## What is this?

This project is an **AI-native e-commerce storefront**: software where the main way to work is a **conversation**, not menus and forms.

- **Store owners** type requests like *"Restock everything that is low and tell me the cost"*. An **AI agent** plans the work, reads and updates the store's data through safe tools, and reports back.
- **Shoppers** meet **Mira**, an **AI shopping assistant** who asks one question at a time, shows two or three picks instead of a wall of products, and adapts to *Like* and *Not for me*.
- **Risky actions** (cancelling orders, big price changes) **pause for human approval**. The pause is enforced in code, not only requested in the prompt.

It is a hands-on, well-commented **learning project** for building **agentic AI applications** with [LangChain Deep Agents](https://github.com/langchain-ai/deepagents) (`create_deep_agent`). Every file is small and explained in plain words.

> **New to AI agents or not a developer?** Read the plain-language guide: **[The AI Shop, Explained in Plain Words](docs/GUIDE.md)**.

---

## Features

### For the store owner: the Owner Console
- **Chat-driven store operations**: ask about stock, orders, customers and sales in plain English.
- **Multi-step planning**: for bigger jobs the agent writes a to-do list (`write_todos`) and works through it.
- **Human-in-the-loop approvals**: cancelling an order or changing a price by more than 20% shows an *Approve / Decline* card. Built with LangGraph `interrupt()`.
- **Read-only analyst subagent**: sales reports are delegated to a helper agent that can look but never change data.
- **Live store snapshot**: product and order cards with Low stock / Out of stock labels and one-click actions (*Restock*, *Change price*, *Ship*, *Cancel*) that send a request to the chat.
- **Persistent memory**: conversations survive restarts (SQLite checkpointer).
- **Audit log** of every write: what changed, before and after, and when.

### For the shopper: guided shopping with Mira
- **Conversational product discovery**: greets first, asks one question at a time with one-tap quick replies.
- **Choice-overload aware**: at most three products per suggestion.
- **Learns from reactions**: *Like*, *Not for me*, *Tell me more*; changes category after two skips.
- **Honest comparisons**: side-by-side compare that names real downsides from reviews.
- **Ethical by design**: no fake urgency, no fake reviews, respects budgets and "just looking".
- **A realistic shop around it**: catalogue with search and filters, product pages with specs, ratings and reviews, delivery date, cart and checkout (demo only, no payment).

![AI shopping assistant Mira next to a product catalogue with pictures, prices and ratings](docs/images/shop-catalogue.png)

---

## How it works

```
                  ┌───────────────────────── Owner Console (/) ──────────┐
 Store owner ───▶ │  chat  +  live store snapshot                        │
                  └──────────────┬───────────────────────────────────────┘
                                 │ streamed events (plan, tool call, approval, reply)
                                 ▼
                     FastAPI server (apps/src/server.py)
                       │                              │
                       ▼                              ▼
          Owner deep agent                  Shopper deep agent "Mira"
          ├─ planning (write_todos)         ├─ suggest / compare products
          ├─ read tools + write tools       ├─ cart tools, shopper notes
          ├─ analyst subagent (read-only)   └─ no price / stock / order tools
          └─ approval gate (interrupt)
                       │                              │
                       └──────────────┬───────────────┘
                                      ▼
                        SQLite store database (products, orders, customers)
```

The core of an agent is a loop: **think → call a tool → read the result → repeat** until done. The model never touches the database directly; it can only ask **tools** (small Python functions) to do so. `create_deep_agent` adds the extras a long task needs: a planner, subagents, a scratch file system and memory.

Rules that must never break live **in code, not in the prompt**:

| Rule | Where it is enforced |
|---|---|
| Cancel and >20% price change need approval | `interrupt()` inside the tool (`apps/src/tools/store.py`) |
| Mira can't change prices, stock or orders | She is simply not given those tools (`apps/src/graph/shopper_agent.py`) |
| Max 3 suggestions, under budget, in stock, never a skipped item | Plain SQL in `suggest_products` (`apps/src/tools/guide.py`) |
| Shipping updates order status and stock together | One database transaction |

A full walkthrough with analogies is in **[LEARN.md](LEARN.md)**.

---

## Quick start

**You need:** Python 3.10+ and a [DeepSeek API key](https://platform.deepseek.com/).

```bash
# 1. From the repository root, create a virtual environment and install packages
python -m venv .venv && source .venv/bin/activate
pip install deepagents langchain-deepseek langgraph-checkpoint-sqlite fastapi uvicorn python-dotenv

# 2. Add your API key
cd 28-Intorduction-to-deep-and-Agents-Harness/Ai-Native-Software-DeepAgents/apps
echo 'DEEPSEEK_API_KEY=your_key_here' > .env
# optional: DEEPSEEK_MODEL=... to pick another model

# 3. Start the web app (port 8000)
python -c "from dotenv import load_dotenv; load_dotenv(); from src.server import main; main()"
```

Then open:

| Page | URL |
|---|---|
| Owner Console | http://127.0.0.1:8000/ |
| Shop with Mira | http://127.0.0.1:8000/shop |
| Full catalogue | http://127.0.0.1:8000/browse |

Prefer the terminal? Run the owner chat as a command-line app with `python -m src.main`.

The store data lives in `apps/store.db` and is created with sample data on first run. Delete the file to reset the shop.

### Try these in the Owner Console
1. `What's low on stock?`
2. `Restock everything that is low and tell me the cost`
3. `Cancel order O1003` (watch the approval card; press *Decline* and check nothing changed)
4. `Give me a sales report` (handed to the analyst subagent)

### Run the tests
```bash
cd apps && python -m pytest -q     # 122 tests, no model calls
```
The tests use a fake agent, so they never call the model. Any placeholder `DEEPSEEK_API_KEY` value is enough.
Live model evaluations (these call the real model) are in `apps/evals/`.

---

## Project structure

```
Ai-Native-Software-DeepAgents/
├── apps/
│   ├── src/
│   │   ├── graph/        agent.py (owner agent), shopper_agent.py (Mira)
│   │   ├── tools/        store, shop, cart, checkout, guide, display, audit, db
│   │   ├── prompts/      system prompts for owner, analyst and Mira
│   │   ├── model.py      DeepSeek chat model
│   │   ├── server.py     FastAPI web server with streaming
│   │   └── main.py       terminal chat
│   ├── tests/            pytest suite (fake agent, no API calls)
│   └── evals/            live evaluation cases against the real model
├── storefront/           plain HTML, CSS and JS pages (no build step)
├── docs/                 plain-language guide and screenshots
├── specs/                technical specifications
├── PRD.md                product requirements
├── ARCHITECTURE.md       system design
├── LEARN.md              code walkthrough for learners
└── GLOSSARY.md           project vocabulary
```

---

## Documentation

| Read this | If you want to |
|---|---|
| [docs/GUIDE.md](docs/GUIDE.md) | Understand the project without any code |
| [LEARN.md](LEARN.md) | Learn how a deep agent works, file by file |
| [PRD.md](PRD.md) | See the problem, goals and use cases |
| [ARCHITECTURE.md](ARCHITECTURE.md) | See the components and how they connect |
| [specs/](specs/README.md) | Read the detailed technical specs |
| [storefront/DESIGN.md](storefront/DESIGN.md) | See the UI design decisions |
| [GLOSSARY.md](GLOSSARY.md) | Look up a term |

---

## FAQ

**What is an AI-native application?**
Software designed around conversation from the start. Instead of adding a chatbot to a dashboard, the chat is the main interface, and screens mainly show what the AI is doing.

**What is a deep agent?**
An AI agent with built-in planning (a to-do list), subagents for delegating work, a scratch file system and memory. This project uses LangChain's `deepagents` library, which runs on LangGraph.

**How does the human-in-the-loop approval work?**
Risky tools call LangGraph's `interrupt()`. The agent freezes mid-task, the page shows an approval card, and the same run continues only after the owner clicks *Approve* or *Decline*.

**Can I use OpenAI, Claude or another model instead of DeepSeek?**
Yes. The model is created in one file, `apps/src/model.py`. Replace `ChatDeepSeek` with any LangChain chat model.

**Is this production ready?**
No. It is a learning and demo project: one user, a local SQLite database, sample products and no real payments.

---

## Keywords

AI agent for e-commerce · AI-native software · LangChain Deep Agents · `create_deep_agent` · LangGraph human-in-the-loop · agentic AI tutorial · AI shopping assistant · conversational commerce · chat-based store management · FastAPI streaming agent · DeepSeek agent · tool-calling LLM · multi-agent subagents

---

<div align="center">

Part of the **[End-to-End Agentic AI Automation Lab](../../README.md)** by [Md Al Amin](https://github.com/MDalamin5).
If this helped you learn, please ⭐ the repository.

</div>
