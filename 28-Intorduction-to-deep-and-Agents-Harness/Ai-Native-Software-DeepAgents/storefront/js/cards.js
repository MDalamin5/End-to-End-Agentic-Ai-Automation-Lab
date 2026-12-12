// Draws the cards in the Store Snapshot. A card never changes the shop itself:
// its buttons only carry a sentence (data-ask) that the page sends to the chat.
// Analogy: a button is a sticky note "please do X" handed to the manager (the agent).
import { esc, money, picture, stars, salePct } from "./helpers.js";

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

export function productCard(p, mode = "owner") {
  const state = stockState(p);
  if (mode === "shopper") return shopperProductCard(p, state);
  const restock = state === "ok" ? action("Restock", "restock", p) : action("Restock", "restock", p, "primary");
  return `${picture(p.name, p.image)}
    <div class="card-body">
      <div class="card-title">${esc(p.name)}</div>
      <div class="card-sub">${esc(p.id)} · ${money(p.price)}</div>
      <div class="card-row"><span class="pill ${state}">${STOCK_LABEL[state]}</span><span class="muted">${p.stock} left · reorder at ${p.reorder_at}</span></div>
      <div class="card-actions">${restock}${action("Change price", "price", p)}</div>
    </div>`;
}

export function orderCard(o, mode = "owner") {
  const lines = o.lines.map((l) => `<li>${l.qty} × ${esc(l.name)}</li>`).join("");
  const buttons = mode === "owner" && o.status === "pending" ? action("Ship", "ship", o, "primary") + action("Cancel", "cancel", o, "danger") : "";
  return `<div class="card-body">
      <div class="card-row"><span class="card-title">${esc(o.id)}</span><span class="pill ${esc(o.status)}">${esc(o.status)}</span></div>
      <div class="card-sub">${esc(o.customer_name)}</div>
      ${o.ship_to ? `<div class="card-sub">Ship to: ${esc(o.ship_to)}</div>` : ""}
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

// A card for a Shopper: picture and name open the product page, one button adds to the cart.
function shopperProductCard(p, state) {
  const pct = salePct(p);
  const badge = pct ? `<span class="tag sale">−${pct}%</span>` : state === "low" ? `<span class="tag low">Only ${p.stock} left</span>` : "";
  const price = pct ? `<strong class="now">${money(p.price)}</strong> <s class="was">${money(p.compare_at)}</s>` : `<strong class="now">${money(p.price)}</strong>`;
  const buy = state === "out"
    ? `<button type="button" class="act" disabled>Out of stock</button>`
    : `<button type="button" class="act primary" data-cart="${esc(p.id)}">Add to cart</button>`;
  return `<a class="product-link picture-wrap" href="/product/${esc(p.id)}">${picture(p.name, p.image)}${badge}</a>
    <div class="card-body">
      <a class="product-link card-title" href="/product/${esc(p.id)}">${esc(p.name)}</a>
      <div class="card-sub">${esc(p.category || "")}</div>
      ${stars(p.rating, p.rating_count)}
      <div class="card-row"><span>${price}</span>${state === "out" ? '<span class="pill out">Out of stock</span>' : ""}</div>
      <div class="card-actions">${buy}</div>
    </div>`;
}

// The three sentences a Pick card can send. Like the owner's buttons, they go THROUGH the chat,
// so Mira hears the reaction and writes it in her notes. Pure: same product, same sentences.
export const pickRequests = (p) => ({ like: `Like ${p.id}`, skip: `Not for me ${p.id}`, more: `Tell me more about ${p.id}` });

// A Pick card: a shopper card whose buttons are a reaction (Like / Not for me / Tell me more), not "buy".
// Analogy: the sales person holds the item up and watches your face.
function pickCard(p) {
  const ask = pickRequests(p);
  const btn = (label, sentence, extra = "") => `<button type="button" class="act ${extra}" data-ask="${esc(sentence)}">${label}</button>`;
  const pct = salePct(p);
  const price = pct ? `<strong class="now">${money(p.price)}</strong> <s class="was">${money(p.compare_at)}</s>` : `<strong class="now">${money(p.price)}</strong>`;
  const low = p.stock > 0 && p.stock <= 3 ? `<span class="tag low">Only ${p.stock} left</span>` : "";   // real stock only: no fake urgency
  return `<a class="product-link picture-wrap" href="/product/${esc(p.id)}">${picture(p.name, p.image)}${low}</a>
    <div class="card-body">
      <a class="product-link card-title" href="/product/${esc(p.id)}">${esc(p.name)}</a>
      <div class="card-sub">${esc(p.category || "")}</div>
      ${stars(p.rating, p.rating_count)}
      <div class="card-row"><span>${price}</span></div>
      <div class="card-actions pick-actions">${btn("♥ Like", ask.like, "primary")}${btn("Not for me", ask.skip)}${btn("Tell me more", ask.more, "ghost")}</div>
    </div>`;
}

// A row of live cards, used inside the chat. `mode` says which buttons products get;
// style "pick" draws Pick cards (only products can be picks).
export function cardsElement(kind, items, mode = "owner", style = "") {
  if (mode === "shopper" && kind === "customers") return document.createElement("div"); // customers are owner-only
  const draw = style === "pick" && kind === "products" ? pickCard
    : { products: (p) => productCard(p, mode), orders: (o) => orderCard(o, mode), customers: customerCard }[kind];
  const box = document.createElement("div");
  box.className = "chat-cards" + (style === "pick" ? " picks" : "");
  for (const item of items) {
    const card = document.createElement("article");
    card.className = "item " + kind.slice(0, -1);
    card.innerHTML = draw(item);
    box.append(card);
  }
  return box;
}
