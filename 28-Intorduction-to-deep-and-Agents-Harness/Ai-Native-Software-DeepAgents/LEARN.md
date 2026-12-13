# LEARN: How This Deep Agent Works

This is a learning walkthrough, not a spec. Read it with the code open next to it. All code is under `apps/src/`.

## The big idea (one analogy)

Imagine you own a small shop and hire a **manager**. You never open the stock sheets or order screens yourself. You just talk to the manager:

> "Restock whatever is low and tell me the cost."

The manager thinks, writes a to-do list, uses **staff** to read and change the shop's records, and then reports back. If you ask for something risky ("cancel that order"), the manager stops and asks you first.

That is exactly this project:

| Shop | In the code |
|---|---|
| You, the owner | the person typing in the terminal (`main.py`) |
| The manager | the **deep agent** (`graph/agent.py`) |
| The manager's brain | the **language model** (`model.py`) |
| The manager's instructions | the **system prompt** (`prompts/systemPrompt.py`) |
| The staff's hands | the **tools** (`tools/store.py`) |
| The shop's records | a small SQLite database file (`tools/db.py`) |
| The manager's to-do list | the built-in `write_todos` tool |
| An intern who only looks, never touches | the **subagent** `analyst` |
| The manager's notebook | the **checkpointer** (`SqliteSaver`) |
| Manager pauses to ask you | **`interrupt()`** |

## Reading order

Read the files in this order. Each one is small.

### 1. `tools/store.py`: the staff's hands

A language model can only produce text. It cannot change your shop. **Tools** are ordinary Python functions that the model is allowed to call, so it can *do* things.

```python
@tool
def adjust_stock(product_id: str, delta: int) -> str:
    """Add (positive) or remove (negative) units of stock for a product."""
```

Two things to notice:

- **`@tool`** turns the function into something the model can see and call.
- **The docstring is the instruction manual.** The model reads it to decide *when* and *how* to use the tool. A bad docstring means a confused manager.

The shop's records live in a small SQLite database file (`tools/db.py`), like a filing cabinet with four drawers: products, customers, orders and order items. The tools are the only staff who open it. We started with a plain Python dict and swapped it for SQLite **without touching the agent, prompt or CLI**, because the agent only knows the tool names. That is why tool signatures are the "seam". One more thing to notice: shipping an order changes the order status and the stock in a single database transaction, so either both happen or neither does.

Tools are split into two lists: `READ_TOOLS` (look only) and `WRITE_TOOLS` (change things). That split exists so we can hand the intern only the read tools.

Tools also **return error text instead of crashing** (`"Unknown product P9"`). The model reads that text and can explain it to you. A crash would just end the conversation.

### 2. `prompts/systemPrompt.py`: the manager's job description

This is plain text given to the model on every turn. It says who the model is, what it may do, and the rules. Notice it says things like "write a plan with `write_todos` first" and "never guess data, read it with a tool first". The model follows these like a new employee following a handbook.

> Rule of thumb: the prompt shapes **behaviour**; tools give **ability**. You need both.

### 3. `model.py`: the brain

```python
model = ChatDeepSeek(model="deepseek-flash", temperature=0, ...)
```

This is just the connection to the language model. `temperature=0` means "be consistent, don't get creative", which is what you want for a shop manager.

### 4. `graph/agent.py`: hiring the manager

This is the heart of the project, and it is short:

```python
agent = create_deep_agent(
    model=model,                     # the brain
    tools=READ_TOOLS + WRITE_TOOLS,  # the staff
    system_prompt=SYSTEM_PROMPT,     # the job description
    subagents=[analyst],             # the intern
    checkpointer=checkpointer,        # the notebook (a SQLite file)
)
```

`create_deep_agent` is a library function that builds the manager **with extras already included**. A plain agent only has "think, call a tool, repeat". A *deep* agent also gets:

- **A planning tool (`write_todos`).** For big requests it writes a checklist first, then works through it. Without a plan, long tasks wander.
- **Subagents.** The manager can hand a chunk of work to a helper that has its own fresh scratchpad, then get back only a short answer. This keeps the manager's head clear. Our helper is `analyst`: it gets only `READ_TOOLS`, so it can *look* at numbers but can never change anything.
- **A virtual file system.** A place to save notes during long work. We don't use it here.

### 5. The checkpointer: the manager's notebook

`SqliteSaver` saves the conversation so far into a small file (`apps/chat_memory.db`). In `main.py` we always use `thread_id="owner-1"`, which is like labelling the notebook page. Same label means the manager remembers what you said earlier, even after you quit and start the program again. A new label means a blank page. (We started with `MemorySaver`, which kept the notebook in RAM only, so closing the program tore out every page.)

### 6. `interrupt()`: the manager pauses to ask you

Look at `update_order_status` in `store.py`. When you cancel an order, the tool does this *before* changing anything:

```python
if status == "cancelled":
    if not _confirm({...}):        # <- pauses here
        return "Declined by owner"
```

`_confirm` calls LangGraph's `interrupt()`. That **freezes the whole agent** mid-task and hands a question up to you. The agent resumes only when you answer.

Why build it in code instead of just telling the model "please ask first" in the prompt? Because a prompt is a *request* and the model can ignore it. The interrupt is a *locked door*: the order cannot be cancelled until a human says yes. Use prompts for style, and code for anything that must never go wrong.

Look at how `main.py` handles it: if the result contains `__interrupt__`, it asks you `approve? [y/N]` and calls the agent again with your answer. Same notebook page, so the agent picks up exactly where it stopped.

### 7. `main.py`: you talk to the manager

A loop: read what you type, call `agent.invoke(...)`, print the last message. Everything above happens inside that one `invoke` call. That is the nice part: the "deep" complexity is hidden behind a single function.

### 8. The Owner Console (`server.py` and `storefront/`)

The web version of `main.py`. The server is a **receptionist**: the page hands over what you typed, the receptionist passes it to the manager and reads back, step by step, what the manager is doing. Each thing the agent does arrives as a small event (`plan`, `tool_call`, `tool_result`, `approval`, `reply`), and the page draws it. The page never talks to the model directly.

The approval pause is the best part to watch: the agent freezes, the server sends an `approval` event, the page shows a card with Approve and Decline, and your click goes to `/api/resume`, which continues the *same* frozen run. Run it from `apps/` with `python -m src.server`.

## What happens inside one request

You type: **"Restock every low item to 2x its reorder level and give me the total cost."**

1. `main.py` sends your message plus the `thread_id`.
2. The model reads the system prompt and decides this is multi-step, so it calls `write_todos`: *find low items, restock each, compute cost.*
3. It calls `low_stock_report` and gets back P2 and P3.
4. It calls `adjust_stock` once for each. Each tool result goes back to the model as text.
5. The model adds up the cost from those results and replies with a table.

This **think, act, observe, repeat** loop is the core of every agent. The model never touches the data; it only asks tools to, then reads what came back.

## Try it yourself

From `apps/`:

```
../../../.venv/bin/python -m src.main
```

Try these, in order, and watch what the agent does:

1. `what's low on stock?` (one read tool, simplest case)
2. `restock everything that is low and tell me the cost` (plan, then several writes)
3. `cancel order O1003` (approval pause; answer `n` and check that nothing changed)
4. `now do it again and approve` (answer `y`)
5. `give me a sales report` (delegated to the `analyst` intern)

Experiments that teach a lot:

- Delete a tool's docstring and see how the agent's behaviour changes.
- Remove the `interrupt` check and see the cancel go through instantly.
- Change the thread id between runs and see the memory disappear.

## Not core: what to skip on the first read

These exist, but you don't need them to understand the agent:

- `tools/audit.py` is a diary of every change, written to `audit.jsonl`.
- `tests/` checks that the tools behave. Safe to ignore while learning.
- `evals/` asks the real model the same questions repeatedly and checks the answers. It is the heaviest part and a later topic.
- `PRD.md`, `specs/`, `ARCHITECTURE.md`, `DECISIONS.md`, `ISSUES.md` are project planning documents, not needed to read the code.

## Words to remember

| Word | Plain meaning |
|---|---|
| Agent | A model in a loop that can use tools until the job is done |
| Tool | A Python function the model is allowed to call |
| System prompt | Standing instructions the model sees every turn |
| Deep agent | An agent with a planner, helpers (subagents) and a scratch space built in |
| Subagent | A helper with its own tools and fresh context |
| Checkpointer | Saved conversation state, keyed by `thread_id` |
| Interrupt | A hard pause that waits for a human decision |

