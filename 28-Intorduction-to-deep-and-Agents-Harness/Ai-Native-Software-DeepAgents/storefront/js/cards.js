// Draws the cards in the Store Snapshot. A card never changes the shop itself:
// its buttons only carry a sentence (data-ask) that the page sends to the chat.
// Analogy: a button is a sticky note "please do X" handed to the manager (the agent).
import { esc, money, picture } from "./helpers.js";

// The ONE place that turns a card button into a chat sentence. Pure: same input, same output.
export function requestFor(action, thing) {
  switch (action) {
    case "restock":
      return `Restock ${thing.name} (${thing.id}) so it is back above its reorder level of ${thing.reorder_at}, and tell me the cost.`;
    case "price":
      return `I want to change the price of ${thing.name} (${thing.id}), currently ${money(thing.price)}. Ask me for the new price.`;
    case "ship":
      return `Ship order ${thing.id}.`;
    case "cancel":
      return `Cancel order ${thing.id}.`;
    case "customer":
      return `Show me the details and orders of ${thing.name} (${thing.id}).`;
    default:
      throw new Error("Unknown card action: " + action);
  }
}

// A button that carries its sentence. Text is escaped because it ends up inside an attribute.
const action = (label, name, thing, extra = "") =>
  `<button type="button" class="act ${extra}" data-ask="${esc(requestFor(name, thing))}">${label}</button>`;

export const stockState = (p) => (p.stock === 0 ? "out" : p.stock <= p.reorder_at ? "low" : "ok");
const STOCK_LABEL = { out: "Out of stock", low: "Low stock", ok: "In stock" };

export function productCard(p) {
  const state = stockState(p);
  const restock = state === "ok" ? action("Restock", "restock", p) : action("Restock", "restock", p, "primary");
  return `${picture(p.name)}
    <div class="card-body">
      <div class="card-title">${esc(p.name)}</div>
      <div class="card-sub">${esc(p.id)} · ${money(p.price)}</div>
      <div class="card-row"><span class="pill ${state}">${STOCK_LABEL[state]}</span><span class="muted">${p.stock} left · reorder at ${p.reorder_at}</span></div>
      <div class="card-actions">${restock}${action("Change price", "price", p)}</div>
    </div>`;
}

export function orderCard(o) {
  const lines = o.lines.map((l) => `<li>${l.qty} × ${esc(l.name)}</li>`).join("");
  const buttons = o.status === "pending" ? action("Ship", "ship", o, "primary") + action("Cancel", "cancel", o, "danger") : "";
  return `<div class="card-body">
      <div class="card-row"><span class="card-title">${esc(o.id)}</span><span class="pill ${esc(o.status)}">${esc(o.status)}</span></div>
      <div class="card-sub">${esc(o.customer_name)}</div>
      <ul class="lines">${lines}</ul>
      <div class="card-row"><strong>${money(o.total)}</strong></div>
      ${buttons ? `<div class="card-actions">${buttons}</div>` : ""}
    </div>`;
}

export function customerCard(c) {
  return `${picture(c.name)}
    <div class="card-body">
      <div class="card-title">${esc(c.name)}</div>
      <div class="card-sub">${esc(c.email)}</div>
      <div class="card-row"><span class="muted">${c.orders} order${c.orders === 1 ? "" : "s"}</span></div>
      <div class="card-actions">${action("View orders", "customer", c)}</div>
    </div>`;
}
