// Tiny tools every other file borrows. Nothing here knows about the shop.

export const $ = (id) => document.getElementById(id);

// Never put model or database text into the page as raw HTML: turn < > & " ' into harmless text.
export const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

export const money = (n) => "$" + Number(n).toFixed(2);

// Build one HTML element in a single line.
export function el(tag, className, html) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (html !== undefined) node.innerHTML = html;
  return node;
}

// ---- generated product pictures ----
// Analogy: a coloured luggage tag. The same name always gives the same colour,
// so a product looks the same every time, with no image files to download.
function hue(name) {
  let h = 0;
  for (const ch of name) h = (h * 31 + ch.charCodeAt(0)) % 360;
  return h;
}

export function initials(name) {
  const words = name.replace(/[^A-Za-z0-9 ]/g, " ").split(/\s+/).filter(Boolean);
  return (words[0]?.[0] || "?") + (words[1]?.[0] || words[0]?.[1] || "");
}

// A product's picture: its drawing when the server has one (`image`), else coloured initials.
export function picture(name, image) {
  if (image) return `<div class="picture photo"><img src="${esc(image)}" alt="${esc(name)}" loading="lazy"></div>`;
  const h = hue(name);
  const style = `background: linear-gradient(135deg, hsl(${h} 70% 55%), hsl(${(h + 40) % 360} 75% 40%))`;
  return `<div class="picture" style="${style}" aria-hidden="true">${esc(initials(name).toUpperCase())}</div>`;
}

// ---- shop touches ----
// "★★★★☆ 4.2 (5)", or "No reviews yet". Rounded to whole stars for the symbols.
export function stars(rating, count) {
  if (rating == null) return `<span class="stars none">No reviews yet</span>`;
  const full = Math.round(rating);
  return `<span class="stars" title="${rating} out of 5"><span aria-hidden="true">${"★".repeat(full)}${"☆".repeat(5 - full)}</span> <span class="muted">${Number(rating).toFixed(1)} (${count})</span></span>`;
}

// Percent off when a product has a higher "was" price, else 0.
export const salePct = (p) => (p.compare_at && p.compare_at > p.price ? Math.round((1 - p.price / p.compare_at) * 100) : 0);
