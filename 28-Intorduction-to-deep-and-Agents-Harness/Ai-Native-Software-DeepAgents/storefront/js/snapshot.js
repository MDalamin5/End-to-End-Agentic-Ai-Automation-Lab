// The Store Snapshot: summary numbers, three tabs (Products / Orders / Customers),
// search and filters. It only READS the shop. Buttons on cards call ask(), which is the chat.
import { $, el, esc, money } from "./helpers.js";
import { productCard, orderCard, customerCard, stockState } from "./cards.js";

let data = { products: [], orders: [], customers: [] };
let tab = "products";
const filters = { products: "all", orders: "all", search: "" };
let previous = {};            // last HTML of each card, to flash the ones that changed
let askHandler = () => {};

export function onAsk(handler) { askHandler = handler; }

const FILTERS = {
  products: [["all", "All"], ["low", "Low stock"], ["out", "Out of stock"]],
  orders: [["all", "All"], ["pending", "Pending"], ["shipped", "Shipped"], ["delivered", "Delivered"], ["cancelled", "Cancelled"]],
};

function summary() {
  const low = data.products.filter((p) => stockState(p) === "low").length;
  const out = data.products.filter((p) => stockState(p) === "out").length;
  const pending = data.orders.filter((o) => o.status === "pending").length;
  const revenue = data.orders.filter((o) => o.status !== "cancelled").reduce((sum, o) => sum + o.total, 0);
  const tile = (label, value, tone = "") => `<div class="stat ${tone}"><span>${label}</span><strong>${value}</strong></div>`;
  $("summary").innerHTML = tile("Low stock", low + out, low + out ? "warn" : "") + tile("Pending orders", pending) +
    tile("Products", data.products.length) + tile("Revenue", money(revenue));
}

function visible() {
  const q = filters.search.trim().toLowerCase();
  if (tab === "products") {
    return data.products
      .filter((p) => filters.products === "all" || stockState(p) === filters.products)
      .filter((p) => !q || p.name.toLowerCase().includes(q) || p.id.toLowerCase().includes(q))
      .map((p) => ["p" + p.id, productCard(p), "product"]);
  }
  if (tab === "orders") {
    return data.orders
      .filter((o) => filters.orders === "all" || o.status === filters.orders)
      .map((o) => ["o" + o.id, orderCard(o), "order"]);
  }
  return data.customers.map((c) => ["c" + c.id, customerCard(c), "customer"]);
}

function render() {
  summary();
  const counts = { products: data.products.length, orders: data.orders.length, customers: data.customers.length };
  document.querySelectorAll(".tab").forEach((t) => {
    t.classList.toggle("active", t.dataset.tab === tab);
    t.setAttribute("aria-selected", t.dataset.tab === tab);
    t.querySelector("span").textContent = counts[t.dataset.tab];
  });
  const options = FILTERS[tab] || [];
  $("filters").innerHTML = options.map(([v, label]) =>
    `<button type="button" class="chip small ${filters[tab] === v ? "active" : ""}" data-filter="${v}">${label}</button>`).join("");
  $("search").hidden = tab !== "products";

  const cards = visible();
  const grid = $("grid");
  grid.className = "grid " + tab;
  if (!cards.length) { grid.replaceChildren(el("p", "empty-note", "Nothing matches.")); return; }
  grid.replaceChildren(...cards.map(([key, html, kind]) => {
    const changed = previous[key] !== undefined && previous[key] !== html;
    previous[key] = html;
    return el("article", `item ${kind}${changed ? " flash" : ""}`, html);
  }));
}

export async function loadSnapshot() {
  try {
    const res = await fetch("/api/snapshot");
    if (!res.ok) throw new Error("Server answered " + res.status);
    data = await res.json();
    render();
    $("updated").textContent = "Updated " + new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch (err) {
    console.error("Snapshot failed:", err);   // leave a clue for debugging
    $("updated").textContent = "Snapshot unavailable";
  }
}

export function startSnapshot() {
  $("tabs").addEventListener("click", (e) => {
    const t = e.target.closest(".tab");
    if (t) { tab = t.dataset.tab; render(); }
  });
  $("filters").addEventListener("click", (e) => {
    const f = e.target.closest("[data-filter]");
    if (f) { filters[tab] = f.dataset.filter; render(); }
  });
  $("search").addEventListener("input", (e) => { filters.search = e.target.value; render(); });
  $("grid").addEventListener("click", (e) => {
    const b = e.target.closest("[data-ask]");
    if (b) askHandler(b.dataset.ask);
  });
  loadSnapshot();
}
