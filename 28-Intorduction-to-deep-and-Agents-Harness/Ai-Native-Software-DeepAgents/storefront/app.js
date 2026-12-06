// Owner Console page logic. No libraries. Three jobs:
//   1. send what the owner types and draw the agent's events as they stream in
//   2. show an Approval Request card and send the owner's answer
//   3. keep the read-only Store Snapshot panel fresh
const $ = (id) => document.getElementById(id);
const messages = $("messages"), input = $("input"), form = $("composer"), sendBtn = $("send");
const emptyState = $("empty");
let threadId = localStorage.getItem("thread_id") || "owner-1"; // which notebook page the agent uses
let busy = false;

// ---------- safety: never put model text into the page as raw HTML ----------
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const money = (n) => "$" + Number(n).toFixed(2);

// ---------- a tiny markdown renderer (bold, code, lists, headings, tables) ----------
const inline = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

function markdown(text) {
  const lines = text.split("\n");
  const out = [];
  for (let i = 0; i < lines.length; ) {
    const line = lines[i];
    if (/^\s*\|.*\|\s*$/.test(line) && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1] || "")) {
      const head = cells(line); i += 2;
      const rows = [];
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) rows.push(cells(lines[i++]));
      out.push("<table><thead><tr>" + head.map((h) => `<th>${inline(h)}</th>`).join("") + "</tr></thead><tbody>" +
        rows.map((r) => "<tr>" + r.map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") + "</tbody></table>");
    } else if (/^\s*[-*] /.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*] /.test(lines[i])) items.push(lines[i++].replace(/^\s*[-*] /, ""));
      out.push("<ul>" + items.map((t) => `<li>${inline(t)}</li>`).join("") + "</ul>");
    } else if (/^#{1,4} /.test(line)) {
      out.push(`<h4>${inline(line.replace(/^#{1,4} /, ""))}</h4>`); i++;
    } else if (line.trim() === "") {
      i++;
    } else {
      const para = [];
      while (i < lines.length && lines[i].trim() !== "" && !/^\s*([-*] |#{1,4} |\|)/.test(lines[i])) para.push(inline(lines[i++]));
      out.push("<p>" + para.join("<br>") + "</p>");
    }
  }
  return out.join("");
}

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
function el(tag, className, html) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (html !== undefined) node.innerHTML = html;
  return node;
}
const scrollDown = () => (messages.scrollTop = messages.scrollHeight);

function newTurn(userText) {
  if (emptyState.parentNode) emptyState.remove();
  const root = el("div", "turn");
  const user = el("div", "user"); user.textContent = userText;
  const thinking = el("div", "thinking", "<i></i><i></i><i></i> Working on it");
  root.append(user, thinking);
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
  } else if (event.type === "reply") {
    add(turn, el("div", "reply", markdown(event.text)));
  } else if (event.type === "error") {
    add(turn, el("div", "notice", "Something went wrong: " + esc(event.message)));
    setStatus("error", "Error");
  }
}

function approvalCard(request, turn) {
  const { what, why } = describeApproval(request);
  const card = el("div", "approval", `<h3>Approval request</h3><div class="what">${esc(what)}</div><div class="why">${esc(why)}</div>` +
    `<div class="actions"><button class="btn primary" data-yes>Approve</button><button class="btn" data-no>Decline</button></div>`);
  const answer = (approve) => {
    card.classList.add("done");
    card.append(el("div", "outcome", approve ? "✓ You approved this" : "✕ You declined this"));
    turn.pendingApproval = false;
    turn.thinking.hidden = false;
    run("/api/resume", { approve, thread_id: threadId }, turn);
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
  if (!$("status").classList.contains("error")) setStatus("", "Ready");
  setBusy(false);
  loadSnapshot();
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text || busy) return;
  input.value = ""; input.style.height = "auto";
  run("/api/chat", { message: text, thread_id: threadId }, newTurn(text));
});
input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 140) + "px"; });
document.querySelectorAll(".chip").forEach((chip) => chip.addEventListener("click", () => { input.value = chip.textContent; form.requestSubmit(); }));

$("new-chat").addEventListener("click", () => {   // a new thread_id = a blank notebook page
  threadId = "chat-" + Date.now();
  localStorage.setItem("thread_id", threadId);
  messages.innerHTML = ""; messages.append(emptyState);
  setStatus("", "Ready");
});

// ---------- the read-only Store Snapshot ----------
let previous = {};
function row(key, html) {
  const tr = el("tr", previous[key] !== undefined && previous[key] !== html ? "flash" : "", html);
  previous[key] = html;
  return tr;
}
async function loadSnapshot() {
  try {
    const data = await (await fetch("/api/snapshot")).json();
    $("products").replaceChildren(...data.products.map((p) => row("p" + p.id,
      `<td>${esc(p.name)}</td><td class="num">${money(p.price)}</td><td class="num">${p.stock <= p.reorder_at ? '<span class="pill low">Low</span> ' : ""}${p.stock}</td>`)));
    $("orders").replaceChildren(...data.orders.map((o) => row("o" + o.id,
      `<td>${esc(o.id)}</td><td><span class="pill ${esc(o.status)}">${esc(o.status)}</span></td><td class="num">${money(o.total)}</td>`)));
    $("updated").textContent = "Updated " + new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch (err) { $("updated").textContent = "Snapshot unavailable"; }
}
loadSnapshot();
