// The chat: send what the owner types, draw the agent's events as they stream in,
// show Approval Request cards, and keep the Store Snapshot fresh afterwards.
// Card buttons come in through ask(), exactly as if the owner had typed the sentence.
import { $, el, esc, money } from "./helpers.js";
import { markdown } from "./markdown.js";
import { cardsElement } from "./cards.js";

const messages = $("messages"), input = $("input"), form = $("composer"), sendBtn = $("send");
const emptyState = $("empty");
// Each page (Owner Console, Shopper view) starts the chat with its own settings (see startChat).
let cfg = null;
let threadId = "";   // which notebook page the agent uses
let busy = false;
export const getThreadId = () => threadId;

// ---------- friendly wording ----------
const STEP_LABELS = {
  search_products: "Searched products", low_stock_report: "Checked low stock", list_orders: "Listed orders",
  get_customer: "Looked up a customer", sales_summary: "Summarised sales", adjust_stock: "Adjusted stock",
  set_price: "Changed a price", update_order_status: "Updated an order",
};
const stepLabel = (name, args) => (name === "task" ? `Delegated to ${args.subagent_type || "a helper"}` : STEP_LABELS[name] || name);

function describeApproval(r) {
  if (r.action === "cancel_order") return { what: `Cancel order ${r.order}`, why: `Order total ${money(r.total)}. Cancelling cannot be undone from here.` };
  if (r.action === "set_price") {
    const pct = Math.round(((r.new - r.old) / r.old) * 100);
    return { what: `Change the price of ${r.product}: ${money(r.old)} → ${money(r.new)}`, why: `${pct > 0 ? "+" : ""}${pct}% change. ${r.reason || ""}` };
  }
  return { what: r.action || "Confirm this action", why: JSON.stringify(r) };
}

// ---------- building the chat ----------
const scrollDown = () => (messages.scrollTop = messages.scrollHeight);

function newTurn(userText) {
  if (emptyState.parentNode) emptyState.remove();
  // Old Quick replies belong to an old question: grey them out so only the newest set can be tapped.
  messages.querySelectorAll(".quick").forEach((q) => q.classList.add("answered"));
  const root = el("div", "turn");
  const thinking = el("div", "thinking", "<i></i><i></i><i></i> Working on it");
  if (userText) {   // a greeting turn has no user bubble: the shopper has not said anything yet
    const user = el("div", "user"); user.textContent = userText;
    root.append(user);
  }
  root.append(thinking);
  messages.append(root);
  scrollDown();
  return { root, thinking, steps: null, plan: null, pendingApproval: false };
}
function add(turn, node) { turn.root.insertBefore(node, turn.thinking); scrollDown(); }

function handle(event, turn) {
  if (event.type === "plan") {
    if (!turn.plan) { turn.plan = el("div", "plan", "<h3>Plan</h3><ul></ul>"); add(turn, turn.plan); }
    turn.plan.querySelector("ul").innerHTML = event.todos.map((t) => `<li class="${esc(t.status)}"><span>${esc(t.content)}</span></li>`).join("");
  } else if (event.type === "tool_call") {
    if (!turn.steps) { turn.steps = el("details", "steps", "<summary></summary><ol></ol>"); add(turn, turn.steps); }
    const args = Object.keys(event.args).length ? JSON.stringify(event.args) : "";
    const li = el("li", "step running", `<div class="step-name">${esc(stepLabel(event.name, event.args))}<small>${esc(event.name)}</small></div>` + (args ? `<pre>${esc(args)}</pre>` : ""));
    li.dataset.id = event.id;
    turn.steps.querySelector("ol").append(li);
    const n = turn.steps.querySelectorAll("li").length;
    turn.steps.querySelector("summary").textContent = `Used ${n} tool${n > 1 ? "s" : ""} (click to see the steps)`;
  } else if (event.type === "tool_result") {
    const li = turn.steps && turn.steps.querySelector(`li[data-id="${CSS.escape(event.id)}"]`);
    if (li) { li.classList.remove("running"); li.append(el("pre", "", esc(event.result.slice(0, 600)))); }
  } else if (event.type === "approval") {
    turn.pendingApproval = true;
    add(turn, approvalCard(event.request, turn));
  } else if (event.type === "cards") {
    // The agent used a display tool: draw real cards from live store data instead of text.
    add(turn, cardsElement(event.kind, event.items, cfg.cardMode, event.style));
  } else if (event.type === "quick") {
    // ask_quick: a question with Quick reply chips. A chip sends its words as a normal chat message.
    turn.quick = el("div", "quick", `<p>${esc(event.question)}</p><div class="chips">` +
      event.options.map((o) => `<button type="button" class="chip" data-ask="${esc(o)}">${esc(o)}</button>`).join("") + "</div>");
  } else if (event.type === "reply") {
    add(turn, el("div", "reply", markdown(event.text)));
  } else if (event.type === "error") {
    add(turn, el("div", "notice", "Something went wrong: " + esc(event.message)));
    setStatus("error", "Error");
  }
}

function approvalCard(request, turn) {
  const { what, why } = describeApproval(request);
  const card = el("div", "approval", `<h3><span aria-hidden="true">⚠</span> Approval needed</h3><div class="what">${esc(what)}</div><div class="why">${esc(why)}</div>` +
    `<div class="actions"><button class="btn primary" data-yes>Approve</button><button class="btn" data-no>Decline</button></div>`);
  const answer = (approve) => {
    card.classList.add("done");
    card.append(el("div", "outcome", approve ? "✓ You approved this" : "✕ You declined this"));
    turn.pendingApproval = false;
    turn.thinking.hidden = false;
    run(cfg.resumeUrl, { approve, thread_id: threadId }, turn);
  };
  card.querySelector("[data-yes]").onclick = () => answer(true);
  card.querySelector("[data-no]").onclick = () => answer(false);
  return card;
}

// ---------- talking to the server ----------
function setStatus(kind, text) {
  $("status").className = "status " + kind;
  $("status-text").textContent = text;
}
function setBusy(isBusy) {
  busy = isBusy;
  document.body.classList.toggle("busy", isBusy); // the CSS greys out card buttons while busy
  sendBtn.disabled = isBusy; input.disabled = isBusy; $("new-chat").disabled = isBusy;
  if (!isBusy) input.focus();
}

async function run(url, body, turn) {
  setBusy(true); setStatus("busy", "Working…");
  try {
    const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!res.ok) throw new Error("Server answered " + res.status);
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop();
      for (const part of parts) if (part.startsWith("data: ")) handle(JSON.parse(part.slice(6)), turn);
    }
  } catch (err) {
    handle({ type: "error", message: err.message }, turn);
  }
  if (turn.pendingApproval) {            // frozen: waiting for the owner's click
    turn.thinking.hidden = true;
    setStatus("busy", "Waiting for your approval");
    return;
  }
  turn.thinking.remove();
  if (turn.quick) { turn.root.append(turn.quick); scrollDown(); }   // chips go under the last reply
  if (!$("status").classList.contains("error")) setStatus("", "Ready");
  setBusy(false);
  cfg.onDone();
}

// Send a sentence to the agent. Used by the composer and by the card buttons.
// Returns true if it was sent, false if the agent is busy (callers can tell the user).
export function ask(text) {
  text = text.trim();
  if (!text || busy) return false;
  run(cfg.chatUrl, { message: text, thread_id: threadId, context: cfg.getContext ? cfg.getContext() : "" }, newTurn(text));
  return true;
}

// Let the assistant speak first (Shopper view): an empty message means "a shopper just walked in".
export function greet() {
  if (busy) return false;
  run(cfg.chatUrl, { message: "", thread_id: threadId, context: cfg.getContext ? cfg.getContext() : "" }, newTurn(""));
  return true;
}

// options: { chatUrl, resumeUrl, threadKey, defaultThread, onDone, cardMode, getContext, onNewChat }
// (getContext and onNewChat are optional)
export function startChat(options) {
  cfg = options;
  threadId = localStorage.getItem(cfg.threadKey) || cfg.defaultThread;
  // Buttons on chat cards: "ask the agent" buttons (owner) and "add to cart" buttons (shopper).
  messages.addEventListener("click", (e) => {
    const askBtn = e.target.closest("[data-ask]");
    if (askBtn) ask(askBtn.dataset.ask);
  });
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = input.value;
    input.value = ""; input.style.height = "auto";
    ask(text);
  });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
  input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 140) + "px"; });
  document.querySelectorAll(".chip[data-ask]").forEach((chip) => chip.addEventListener("click", () => ask(chip.textContent)));

  $("new-chat").addEventListener("click", () => {   // a new thread_id = a blank notebook page
    threadId = "chat-" + Date.now();
    localStorage.setItem(cfg.threadKey, threadId);
    cfg.onDone();
    messages.innerHTML = ""; messages.append(emptyState);
    setStatus("", "Ready");
    if (cfg.onNewChat) cfg.onNewChat();
  });
}
