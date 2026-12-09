// The Shopper view: a chat that shows live product cards, a cart, and a full product page.
// Two screens in one page: "home" (chat + cart) and "product" (the detail page, at /product/ID).
// The chat is only hidden, not thrown away, when you open a product, so you can come back to it.
import { $, el, esc, money, picture } from "./helpers.js";
import { startChat, ask, getThreadId } from "./chat.js";
import { stockState } from "./cards.js";

let cart = { lines: [], count: 0, total: 0 };
let cartSeq = 0;   // numbers each cart request, so a slow old answer cannot overwrite a newer one
let screen = 0;    // numbers each screen change, so a slow product fetch cannot draw over a newer screen

// ---------- the cart ----------
function renderCart() {
  $("cart-count").textContent = cart.count;
  $("cart-total").textContent = money(cart.total);
  $("place-order").disabled = cart.count === 0;
  $("cart-lines").innerHTML = cart.lines.length ? cart.lines.map((l) => `
    <div class="cart-line">
      <div><a class="product-link card-title" href="/product/${esc(l.product_id)}">${esc(l.name)}</a>
        <div class="card-sub">${money(l.price)} each</div></div>
      <div class="qty">
        <button type="button" class="act" data-pid="${esc(l.product_id)}" data-delta="-1" aria-label="One less">−</button>
        <span>${l.qty}</span>
        <button type="button" class="act" data-pid="${esc(l.product_id)}" data-delta="1" aria-label="One more">+</button>
      </div>
      <strong>${money(l.line_total)}</strong>
    </div>`).join("") : `<p class="empty-note">Your cart is empty.</p>`;
}

export async function loadCart() {
  const mine = ++cartSeq;
  try {
    const res = await fetch("/api/shop/cart?thread_id=" + encodeURIComponent(getThreadId()));
    if (res.ok) {
      const data = await res.json();
      if (mine === cartSeq) { cart = data; renderCart(); }
    }
  } catch (err) { console.error("Cart failed:", err); }
}

let toastTimer;
function toast(text) {
  const t = $("toast");
  t.textContent = text; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 2500);
}

// Straight to the cart endpoint: a cart moves no stock, so no model call is needed.
async function changeCart(productId, qty) {
  const mine = ++cartSeq;
  try {
    const res = await fetch("/api/shop/cart", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thread_id: getThreadId(), product_id: productId, qty }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));   // the error body may not be JSON
      toast(typeof body.detail === "string" ? body.detail : "Could not change the cart");
      return;
    }
    const data = await res.json();
    if (mine === cartSeq) { cart = data; renderCart(); }
    if (qty > 0) toast("Added to cart");
  } catch (err) {
    console.error("Cart failed:", err);
    toast("Could not reach the shop. Try again.");
  }
}

document.addEventListener("click", (e) => {
  const add = e.target.closest("[data-cart]");
  if (add) changeCart(add.dataset.cart, 1);
  const step = e.target.closest("[data-pid]");
  if (step) changeCart(step.dataset.pid, Number(step.dataset.delta));
});
const WAIT = "The assistant is still answering. Try again in a moment.";
$("place-order").addEventListener("click", () => {
  if (!ask("Please place my order for everything in my cart.")) { toast(WAIT); return; }
  showHome();
});
$("cart-toggle").addEventListener("click", () => { showHome(); $("cartpanel").scrollIntoView({ behavior: "smooth" }); });

// ---------- the product page ----------
async function showProduct(id) {
  const mine = ++screen;
  $("home").hidden = true; $("product").hidden = false;
  $("product").innerHTML = `<p class="empty-note">Loading…</p>`;
  const res = await fetch("/api/shop/products/" + encodeURIComponent(id));
  if (mine !== screen) return;   // the shopper already went somewhere else
  if (!res.ok) {
    $("product").innerHTML = `<a class="back-link" href="/shop">← Back to the chat</a><p class="empty-note">We could not find that product.</p>`;
    return;
  }
  const p = await res.json();
  if (mine !== screen) return;
  const state = stockState(p);
  const label = { ok: "In stock", low: `Only ${p.stock} left`, out: "Out of stock" }[state];
  document.title = p.name + " · Shop";
  $("product").innerHTML = `
    <a class="back-link" href="/shop">← Back to the chat</a>
    <article class="detail">
      <div class="detail-picture">${picture(p.name)}</div>
      <div class="detail-info">
        <span class="muted">${esc(p.category || "")} · ${esc(p.id)}</span>
        <h2>${esc(p.name)}</h2>
        <div class="detail-price">${money(p.price)} <span class="pill ${state}">${label}</span></div>
        <p>${esc(p.description || "")}</p>
        <div class="detail-actions">
          ${state === "out" ? `<button class="btn" disabled>Out of stock</button>` : `<button class="btn primary" type="button" data-cart="${esc(p.id)}">Add to cart</button>`}
          <button class="btn" type="button" id="ask-about">Ask the assistant about this</button>
        </div>
      </div>
    </article>`;
  $("ask-about").onclick = () => {
    if (!ask(`Tell me more about ${p.name} (${p.id}) and show me similar products.`)) { toast(WAIT); return; }
    history.pushState({}, "", "/shop"); route();
  };
}

function showHome() {
  screen++;
  if (location.pathname !== "/shop") history.pushState({}, "", "/shop");
  $("product").hidden = true; $("home").hidden = false;
  document.title = "Shop";
}

// ---------- a tiny router: /shop is home, /product/ID is the product page ----------
function route() {
  const m = location.pathname.match(/^\/product\/([^/]+)/);
  if (m) showProduct(decodeURIComponent(m[1])); else { screen++; $("product").hidden = true; $("home").hidden = false; document.title = "Shop"; }
}
document.addEventListener("click", (e) => {
  const link = e.target.closest("a.product-link, a.back-link, #home-link");
  if (!link || e.metaKey || e.ctrlKey || e.shiftKey) return;
  e.preventDefault();
  history.pushState({}, "", link.getAttribute("href"));
  route();
});
addEventListener("popstate", route);

startChat({
  chatUrl: "/api/shop/chat", resumeUrl: null,   // the shopper agent never pauses for approval
  threadKey: "shop_thread_id", defaultThread: "shop-" + Date.now(),
  cardMode: "shopper",
  onDone: loadCart,     // the agent may have changed the cart
});
route();
loadCart();
