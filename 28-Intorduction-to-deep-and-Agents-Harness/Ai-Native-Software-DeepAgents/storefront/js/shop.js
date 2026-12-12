// The Shopper view: "talk and choose". The home page (/shop) is a conversation with Mira, the shop
// assistant, with your Shortlist and Cart on the right. The full catalogue is one click away (/browse).
// Screens (one page, a tiny router): /shop talk, /browse, /product/ID, /cart, /checkout, and "order placed".
// The chat is kept alive when you move between screens, so you can browse AND talk.
// Analogy: a small boutique. Someone walks with you; the shelves are still there if you want them.
import { $, el, esc, money, picture, stars, salePct } from "./helpers.js";
import { startChat, ask, greet, getThreadId } from "./chat.js";
import { stockState, productCard } from "./cards.js";

const SCREENS = ["home", "product", "cartpage", "checkout", "done"];
let cart = { lines: [], count: 0, total: 0 };
let cartSeq = 0;   // numbers each cart request, so a slow old answer cannot overwrite a newer one
let screen = 0;    // numbers each screen change, so a slow fetch cannot draw over a newer screen
let catSeq = 0;    // same idea for the catalogue
const view = { category: "", q: "", sort: "" };   // what the browse page is showing

const WAIT = "The assistant is still answering. Try again in a moment.";
let toastTimer;
function toast(text, link) {   // link: optional { href, label } shown after the text
  const t = $("toast");
  t.innerHTML = esc(text) + (link ? ` <a href="${esc(link.href)}" data-route>${esc(link.label)}</a>` : "");
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 2600);
}

// name = null shows no screen: the home page, where the chat itself is the main stage.
function show(name) {
  screen++;
  for (const s of SCREENS) $(s).hidden = s !== name;
  document.body.classList.toggle("guided", name === null);
  window.scrollTo({ top: 0 });
}
function go(path) { history.pushState({}, "", path); route(); }

// ================= the assistant panel =================
function setAssistant(open) {
  document.body.classList.toggle("ai-open", open);
  $("ai-toggle").setAttribute("aria-pressed", open);
}
function openAssistant() { setAssistant(true); }
// Ask the assistant something; open it first so the shopper sees the answer. Returns false if it is busy.
function askAssistant(text) {
  openAssistant();
  if (ask(text)) return true;
  toast(WAIT);
  return false;
}

// ================= the cart =================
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
    if (qty > 0) toast(qty === 1 ? "Added to cart" : `Added ${qty} to cart`, { href: "/cart", label: "View cart" });
  } catch (err) {
    console.error("Cart failed:", err);
    toast("Could not reach the shop. Try again.");
  }
}

function renderCart() {
  drawMiniCart();
  const badge = $("cart-count");
  const changed = badge.textContent !== String(cart.count);
  badge.textContent = cart.count;
  if (changed) { badge.classList.remove("bump"); void badge.offsetWidth; badge.classList.add("bump"); }
  if (!$("cartpage").hidden) drawCartPage();
  if (!$("checkout").hidden) drawCheckoutSummary();
}

function summaryLines() {
  return cart.lines.map((l) => `<div class="sum-line"><span>${l.qty} × ${esc(l.name)}</span><span>${money(l.line_total)}</span></div>`).join("");
}
function totals() {
  return `<div class="sum-line"><span>Subtotal</span><span>${money(cart.total)}</span></div>
    <div class="sum-line"><span>Delivery</span><span class="ok-text">Free</span></div>
    <div class="sum-line total"><span>Total</span><span>${money(cart.total)}</span></div>`;
}

function drawCartPage() {
  if (!cart.lines.length) {
    $("cartpage").innerHTML = `<h2 class="page-title">Your cart</h2>
      <div class="card emptycart"><p>Your cart is empty.</p><a class="btn primary" href="/shop" data-route>Start shopping</a></div>`;
    return;
  }
  const lines = cart.lines.map((l) => `
    <div class="cart-row">
      <a class="product-link" href="/product/${esc(l.product_id)}">${picture(l.name, l.image)}</a>
      <div><a class="product-link card-title" href="/product/${esc(l.product_id)}">${esc(l.name)}</a>
        <div class="card-sub">${money(l.price)} each${l.qty >= l.stock ? " · max in stock" : ""}</div>
        <button type="button" class="linkbtn" data-remove="${esc(l.product_id)}">Remove</button></div>
      <div class="qty">
        <button type="button" class="act" data-pid="${esc(l.product_id)}" data-delta="-1" aria-label="One less">−</button>
        <span>${l.qty}</span>
        <button type="button" class="act" data-pid="${esc(l.product_id)}" data-delta="1" aria-label="One more">+</button>
      </div>
      <strong class="line-total">${money(l.line_total)}</strong>
    </div>`).join("");
  $("cartpage").innerHTML = `<h2 class="page-title">Your cart <span class="muted">(${cart.count} item${cart.count === 1 ? "" : "s"})</span></h2>
    <div class="checkout-grid">
      <div class="card cartlines">${lines}</div>
      <aside class="card summarycard"><h3>Order summary</h3>${totals()}
        <a class="btn primary wide" href="/checkout" data-route>Checkout</a>
        <a class="back-link" href="/shop" data-route>Continue shopping</a></aside>
    </div>`;
}

// ================= the right rail: Shortlist and a small cart (home page only) =================
// The Shortlist is read from Mira's notes (her "like" rows). It is read-only: you build it by tapping Like.
async function loadShortlist() {
  try {
    const res = await fetch("/api/shop/notes?thread_id=" + encodeURIComponent(getThreadId()));
    if (res.ok) drawShortlist((await res.json()).likes);
  } catch (err) { console.error("Shortlist failed:", err); }
}

function railRow(p, extra) {
  return `<a class="product-link rail-row" href="/product/${esc(p.id)}">${picture(p.name, p.image)}<span><strong>${esc(p.name)}</strong><small>${extra}</small></span></a>`;
}

function drawShortlist(likes) {
  $("shortlist").innerHTML = likes.length
    ? likes.map((p) => railRow(p, money(p.price) + (p.stock === 0 ? " · out of stock" : ""))).join("") +
      (likes.length >= 2 ? `<button type="button" class="btn wide" data-ask="Compare my liked products">Compare them</button>` : "")
    : `<p class="muted">Tap Like on a pick and it waits here.</p>`;
}

function drawMiniCart() {
  $("minicart").innerHTML = cart.lines.length
    ? cart.lines.map((l) => railRow({ id: l.product_id, name: l.name }, `${l.qty} × ${money(l.price)}`)).join("") +
      `<div class="sum-line total"><span>Total</span><span>${money(cart.total)}</span></div><a class="btn primary wide" href="/checkout" data-route>Checkout</a>`
    : `<p class="muted">Your cart is empty.</p>`;
}

// After each answer: the agent may have changed the cart or the notes.
function refreshAfterChat() { loadCart(); loadShortlist(); }

// ================= browse (the catalogue) =================
async function loadCatalogue() {
  const mine = ++catSeq;
  $("grid").innerHTML = Array(8).fill('<article class="item skeleton" aria-hidden="true"><div class="picture"></div><div class="card-body"><i></i><i></i><i></i></div></article>').join("");
  try {
    const qs = new URLSearchParams(Object.entries(view).filter(([, v]) => v));
    const res = await fetch("/api/shop/products?" + qs);
    if (!res.ok) throw new Error("Server answered " + res.status);
    const data = await res.json();
    if (mine !== catSeq) return;
    drawCatalogue(data);
  } catch (err) {
    console.error("Catalogue failed:", err);
    if (mine === catSeq) $("grid").innerHTML = `<p class="empty-note">Could not load products. <button class="linkbtn" id="retry" type="button">Try again</button></p>`;
  }
}

function drawCatalogue(data) {
  const chip = (value, label) => `<button type="button" class="chip small ${view.category === value ? "active" : ""}" data-cat="${esc(value)}">${esc(label)}</button>`;
  $("cats").innerHTML = chip("", "All") + data.categories.map((c) => chip(c.name, `${c.name} (${c.count})`)).join("");
  $("sort").value = view.sort;
  const n = data.products.length;
  $("result-count").textContent = view.q ? `${n} result${n === 1 ? "" : "s"} for “${view.q}”` : `${n} product${n === 1 ? "" : "s"}`;
  if (!n) {
    $("grid").innerHTML = `<p class="empty-note">No products match. <button class="linkbtn" id="clear-filters" type="button">Clear filters</button></p>`;
    return;
  }
  $("grid").replaceChildren(...data.products.map((p) => el("article", "item product", productCard(p, "shopper"))));
}

// ================= the product page =================
async function showProduct(id) {
  show("product");
  const mine = screen;
  $("product").innerHTML = `<p class="empty-note">Loading…</p>`;
  try {
    const res = await fetch("/api/shop/products/" + encodeURIComponent(id));
    if (mine !== screen) return;   // the shopper already went somewhere else
    if (!res.ok) {
      $("product").innerHTML = `<a class="back-link" href="/shop" data-route>← Back to the shop</a><p class="empty-note">We could not find that product.</p>`;
      return;
    }
    const p = await res.json();
    if (mine !== screen) return;
    drawProduct(p);
  } catch (err) {
    console.error("Product failed:", err);
    if (mine === screen) $("product").innerHTML = `<a class="back-link" href="/shop" data-route>← Back to the shop</a><p class="empty-note">Could not load this product.</p>`;
  }
}

let viewing = null;   // the product on the product page, so the assistant can be told about it

// One short line telling the assistant what the shopper is looking at, so "add this" or "is it any good?" works.
function pageContext() {
  if (!$("product").hidden && viewing) return `Viewing product ${viewing.id} "${viewing.name}", ${money(viewing.price)}, ${viewing.stock} in stock`;
  if (!$("cartpage").hidden) return `Viewing the cart page: ${cart.count} item(s), total ${money(cart.total)}`;
  if (!$("checkout").hidden) return "On the checkout page";
  if (document.body.classList.contains("guided")) return "On the home page, talking with Mira";
  if (!$("home").hidden) return view.category || view.q ? `Browsing the shop${view.category ? ", category " + view.category : ""}${view.q ? ', searching "' + view.q + '"' : ""}` : "Browsing the shop home page";
  return "";
}

function drawProduct(p) {
  viewing = p;
  const state = stockState(p), pct = salePct(p);
  document.title = p.name + " · Shop";
  // The server works out the delivery date (3 working days, weekends skipped); it is null when out of stock.
  const arrives = p.arrives_by ? ` Arrives by <strong>${esc(p.arrives_by)}</strong>` : "";
  const stockText = { ok: `<span class="pill ok">In stock</span>${arrives}`, low: `<span class="pill low">Only ${p.stock} left</span>${arrives}`, out: `<span class="pill out">Out of stock</span>` }[state];
  // "5★ ▇▇▇▇ 2": one bar per star level, as wide as its share of the reviews.
  const breakdown = p.reviews.length ? `<div class="breakdown">${Object.entries(p.stars).reverse().map(([n, count]) => `
      <div class="bar-row"><span>${n}★</span><span class="bar"><span style="width:${(100 * count) / p.reviews.length}%"></span></span><span class="muted">${count}</span></div>`).join("")}</div>` : "";
  const specs = p.specs.length ? `<section class="specs"><h3>Specifications</h3><table>${p.specs.map(([label, value]) =>
      `<tr><th>${esc(label)}</th><td>${esc(value)}</td></tr>`).join("")}</table></section>` : "";
  const reviews = p.reviews.length ? p.reviews.map((r) => `
      <article class="review"><div class="review-head"><span class="stars"><span aria-hidden="true">${"★".repeat(r.stars)}${"☆".repeat(5 - r.stars)}</span></span> <strong>${esc(r.title)}</strong></div>
        <p>${esc(r.body)}</p><span class="muted">${esc(r.author)} · verified buyer</span></article>`).join("")
    : `<p class="muted">No reviews yet. Be the first to ask the assistant about it.</p>`;
  const related = p.related.length ? `<h3>You might also like</h3><div class="grid">${p.related.map((r) => `<article class="item product">${productCard(r, "shopper")}</article>`).join("")}</div>` : "";
  $("product").innerHTML = `
    <nav class="crumbs"><a href="/shop" data-route>Shop</a> / <a href="/browse" data-route data-category="${esc(p.category)}">${esc(p.category)}</a> / ${esc(p.name)}</nav>
    <article class="detail">
      <div class="detail-picture picture-wrap">${picture(p.name, p.image)}${pct ? `<span class="tag sale">−${pct}%</span>` : ""}</div>
      <div class="detail-info">
        <span class="muted">${esc(p.category)} · ${esc(p.id)}</span>
        <h2>${esc(p.name)}</h2>
        <div>${stars(p.rating, p.rating_count)}</div>
        <div class="detail-price"><span class="now">${money(p.price)}</span>${pct ? ` <s class="was">${money(p.compare_at)}</s> <span class="tag sale inline">Save ${money(p.compare_at - p.price)}</span>` : ""}</div>
        <p>${esc(p.description || "")}</p>
        <div class="stockline">${stockText}</div>
        <div class="detail-actions">
          ${state === "out" ? `<button class="btn" disabled>Out of stock</button>` : `
            <input class="qtyinput" id="qty" type="number" min="1" max="${p.stock}" value="1" aria-label="Quantity">
            <button class="btn primary" type="button" data-cart="${esc(p.id)}" data-with-qty>Add to cart</button>`}
          <button class="btn" type="button" id="ask-about">✦ Ask the assistant</button>
        </div>
        <ul class="perks"><li>Free delivery</li><li>30-day returns</li><li>Demo store: no payment taken</li></ul>
      </div>
    </article>
    ${specs}
    <section class="reviews"><h3>Customer reviews</h3>${breakdown}${reviews}</section>
    <section class="related">${related}</section>`;
  $("ask-about").onclick = () => askAssistant(`Tell me more about ${p.name} (${p.id}) and show me similar products.`);
}

// ================= checkout =================
function drawCheckoutSummary() {
  $("checkout-summary").innerHTML = `<h3>Order summary</h3>${summaryLines() || '<p class="muted">Your cart is empty.</p>'}${totals()}`;
  $("checkout-submit").disabled = cart.count === 0;
}

function showCheckout() {
  show("checkout");
  const form = $("checkout-form");
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("shop_profile")) || {}; } catch { /* a damaged note is just ignored */ }   // remembered on this browser only
  for (const k of ["name", "email", "address"]) if (!form[k].value) form[k].value = saved[k] || "";
  $("checkout-error").hidden = true;
  drawCheckoutSummary();
}

$("checkout-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target, err = $("checkout-error"), btn = $("checkout-submit");
  const body = { thread_id: getThreadId(), name: form.name.value, email: form.email.value, address: form.address.value };
  err.hidden = true; btn.disabled = true; btn.textContent = "Placing order…";
  try {
    const res = await fetch("/api/shop/checkout", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      err.textContent = typeof data.detail === "string" ? data.detail : "Something went wrong. Please try again.";
      err.hidden = false;
      return;
    }
    localStorage.setItem("shop_profile", JSON.stringify({ name: body.name, email: body.email, address: body.address }));
    showDone(data);
    await loadCart();   // wait, so the button below reflects the now-empty cart
  } catch (error) {
    console.error("Checkout failed:", error);
    err.textContent = "Could not reach the shop. Please try again.";
    err.hidden = false;
  } finally {
    btn.textContent = "Place order"; btn.disabled = cart.count === 0;
  }
});

function showDone(order) {
  history.replaceState({}, "", "/shop");
  show("done");
  const lines = order.lines.map((l) => `<div class="sum-line"><span>${l.qty} × ${esc(l.name)}</span><span>${money(l.line_total)}</span></div>`).join("");
  $("done").innerHTML = `<div class="card donecard">
      <div class="tick" aria-hidden="true">✓</div>
      <h2>Thank you, ${esc(order.name)}!</h2>
      <p>Your order <strong>${esc(order.order_id)}</strong> is placed and waiting for the store to ship it.</p>
      <div class="donebox">${lines}<div class="sum-line total"><span>Total</span><span>${money(order.total)}</span></div></div>
      <p class="muted">Delivering to ${esc(order.address)}<br>A confirmation would go to ${esc(order.email)}. This is a demo store: no payment was taken.</p>
      <a class="btn primary" href="/shop" data-route>Continue shopping</a></div>`;
}

// ================= the tiny router =================
function route() {
  const path = location.pathname;
  const product = path.match(/^\/product\/([^/]+)/);
  document.title = "Shop";
  if (product) showProduct(decodeURIComponent(product[1]));
  else if (path === "/cart") { show("cartpage"); drawCartPage(); }
  else if (path === "/checkout") showCheckout();
  else if (path === "/browse") { $("shop-search").value = view.q; show("home"); loadCatalogue(); }   // the box always shows what is filtering
  else show(null);   // /shop: the talk with Mira
}

// ================= clicks and typing =================
document.addEventListener("click", (e) => {
  const link = e.target.closest("a.product-link, a.back-link, a[data-route]");
  if (link && !e.metaKey && !e.ctrlKey && !e.shiftKey) {
    e.preventDefault();
    if (link.dataset.category !== undefined) view.category = link.dataset.category;   // a breadcrumb into a category
    go(link.getAttribute("href"));
    return;
  }
  const add = e.target.closest("[data-cart]");
  if (add) {
    const wanted = add.hasAttribute("data-with-qty") ? Number($("qty").value) : 1;
    changeCart(add.dataset.cart, Number.isInteger(wanted) && wanted > 0 ? wanted : 1);
    return;
  }
  const step = e.target.closest("[data-pid]");
  if (step) { changeCart(step.dataset.pid, Number(step.dataset.delta)); return; }
  const remove = e.target.closest("[data-remove]");
  if (remove) {
    fetch(`/api/shop/cart/${encodeURIComponent(remove.dataset.remove)}?thread_id=${encodeURIComponent(getThreadId())}`, { method: "DELETE" }).then(loadCart);
    return;
  }
  const compare = e.target.closest("#shortlist [data-ask]");   // the rail is outside the chat, so pass it on here
  if (compare) { askAssistant(compare.dataset.ask); return; }
  const cat = e.target.closest("[data-cat]");
  if (cat) { view.category = cat.dataset.cat; loadCatalogue(); return; }
  if (e.target.closest("#clear-filters")) { view.category = ""; view.q = ""; view.sort = ""; $("shop-search").value = ""; loadCatalogue(); return; }
  if (e.target.closest("#retry")) loadCatalogue();
});

$("sort").addEventListener("change", (e) => { view.sort = e.target.value; loadCatalogue(); });

let searchTimer;
$("shop-search").addEventListener("input", (e) => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    view.q = e.target.value.trim();
    if (location.pathname !== "/browse") go("/browse"); else loadCatalogue();
  }, 250);
});
$("search-form").addEventListener("submit", (e) => e.preventDefault());

$("browse-all").addEventListener("click", (e) => { e.preventDefault(); $("catalogue").scrollIntoView({ behavior: "smooth" }); });
$("ai-toggle").addEventListener("click", () => setAssistant(!document.body.classList.contains("ai-open")));
$("ai-close").addEventListener("click", () => setAssistant(false));
addEventListener("popstate", route);

// A first visit has no saved conversation yet: keep the new one, and let Mira greet first.
const firstVisit = !localStorage.getItem("shop_thread_id");
if (firstVisit) localStorage.setItem("shop_thread_id", "shop-" + Date.now());
startChat({
  chatUrl: "/api/shop/chat", resumeUrl: null,   // the shopper agent never pauses for approval
  threadKey: "shop_thread_id", defaultThread: "shop-" + Date.now(),
  cardMode: "shopper",
  onDone: refreshAfterChat,
  getContext: pageContext,
  onNewChat: () => { if (document.body.classList.contains("guided")) greet(); },   // a fresh start: Mira says hello again
});
setAssistant(innerWidth > 1000);   // docked open on wide screens, a drawer on small ones
route();
refreshAfterChat();
if (firstVisit && document.body.classList.contains("guided")) greet();
