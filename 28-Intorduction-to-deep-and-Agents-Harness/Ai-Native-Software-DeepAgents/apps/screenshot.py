"""Take a picture of a page of the running app, so you (or an agent) can see it without a browser extension.

Like a shop owner stepping outside to look in the window: the code says what *should* be there,
the picture shows what a shopper really sees.

Usage (from apps/, with the server running):
    python screenshot.py                          # /shop, saved to screenshot.png
    python screenshot.py /product/P5 out.png      # any page of the app
    python screenshot.py /browse out.png --mobile # a phone-sized window

It also prints any errors from the browser console, because a broken script often shows
nothing on screen except a missing piece.
"""

import sys

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args else "/shop"
    out = args[1] if len(args) > 1 else "screenshot.png"
    size = {"width": 390, "height": 844} if "--mobile" in sys.argv else {"width": 1400, "height": 900}

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")  # the Google Chrome already on this machine
        page = browser.new_page(viewport=size)
        errors = []
        # Script errors, and any file the page asked for but did not get (with its address).
        # Chrome's own "Failed to load resource" line is skipped: it never says which file.
        page.on("console", lambda m: errors.append(m.text)
                if m.type == "error" and not m.text.startswith("Failed to load resource") else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)

        page.goto(BASE + path, wait_until="networkidle")
        page.wait_for_timeout(1500)  # give the chat greeting and cards a moment to draw
        page.screenshot(path=out, full_page=True)
        browser.close()

    print(f"saved {out}")
    for e in errors:
        print("console error:", e)


if __name__ == "__main__":
    main()
