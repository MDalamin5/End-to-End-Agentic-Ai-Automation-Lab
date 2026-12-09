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

export function picture(name) {
  const h = hue(name);
  const style = `background: linear-gradient(135deg, hsl(${h} 70% 55%), hsl(${(h + 40) % 360} 75% 40%))`;
  return `<div class="picture" style="${style}" aria-hidden="true">${esc(initials(name).toUpperCase())}</div>`;
}
