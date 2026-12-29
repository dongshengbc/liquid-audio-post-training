# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.66.1"]
# ///
"""Run scripted browser controls on an offline fixture with uv run phase1f1.py."""

import argparse
import re
from dataclasses import dataclass

from playwright.sync_api import Error, Locator, Page, expect, sync_playwright

HTML = """
<title>Liquid Audio · Browser demo</title>
<style>
body {margin: 10vh auto; max-width: 540px; padding: 24px; background:#f2f6f5;
      color:#143430; font: 20px system-ui}
small {color:#08765f; font:bold 13px monospace; letter-spacing:2px}
button:not([hidden]) {display:block; width:100%; text-align:left; margin:14px 0;
    font:600 22px system-ui; padding:24px; background:white; color:inherit;
    border:2px solid #d4dfdc; border-radius:16px; cursor:pointer}
button::after {content:"ID " attr(data-id); float:right; font:16px monospace}
button.selected {border-color:#008565; background:#cbf8e8}
output,a {display:block; margin-top:28px; color:#00644e; font:18px monospace}
</style>
<h1>Products</h1>
<main>
  <button data-id="1">Laptop</button>
  <button data-id="2">Phone</button>
</main>
<script>
var list = document.querySelector('main');
list.onclick = ({target}) => {
  if (target.tagName !== 'BUTTON') return;
  document.querySelector('h1').textContent = target.textContent + ' details';
  list.replaceChildren();
};
</script>
"""


class Rejected(ValueError):
    """The action cannot be resolved safely against this snapshot."""


@dataclass
class Snapshot:
    description: str
    targets: dict[int, Locator]


class Browser:
    def __init__(self, page: Page):
        self.page = page
        self.current = None

    def read(self) -> Snapshot:
        lines = [self.page.get_by_role("heading").inner_text()]
        targets = {}
        for button in self.page.get_by_role("button").all():
            if not button.is_visible():
                continue
            key = int(button.get_attribute("data-id"))
            if key in targets:
                raise Rejected("ambiguous ID")
            lines.append(f"[{key}] button {button.inner_text()}")
            # Bind to the fixture's stable identity, never its current position.
            targets[key] = self.page.locator(f'button[data-id="{key}"]')
        return Snapshot("\n".join(lines), targets)

    def capture(self) -> Snapshot:
        self.current = self.read()
        return self.current

    def click(self, snapshot: Snapshot, action: str) -> Snapshot:
        if snapshot is not self.current:
            raise Rejected("stale snapshot")
        match = re.fullmatch(r"click\(([1-9][0-9]{0,8})\)", action)
        if not match:
            raise Rejected("invalid action")
        target = snapshot.targets.get(int(match[1]))
        if target is None:
            raise Rejected("unknown ID")
        if target.count() != 1:
            raise Rejected("missing or ambiguous target")
        if not target.is_visible() or not target.is_enabled():
            raise Rejected("hidden or disabled target")
        if self.read().description != snapshot.description:
            raise Rejected("page changed")
        self.current = None
        target.click()
        return self.capture()


def check_rejection(browser, snapshot, action, reason):
    before = browser.page.content()
    try:
        browser.click(snapshot, action)
    except Rejected as error:
        if str(error) != reason or browser.page.content() != before:
            raise AssertionError(f"Expected safe rejection for {reason}") from error
        print("Rejected:", reason)
    else:
        raise AssertionError(f"Accepted {action} despite {reason}")


def run(page: Page, demo=False):
    page.set_default_timeout(3000)
    browser = Browser(page)
    move_first = "list.append(list.firstElementChild)"
    for reverse, expected in [(False, "Phone"), (True, "Laptop")]:
        page.set_content(HTML)
        if reverse:
            page.evaluate(move_first)
        snapshot = browser.capture()
        print(snapshot.description)
        second = list(snapshot.targets)[1]
        action = f"click({second})"
        if snapshot.description.splitlines()[2] != f"[{second}] button {expected}":
            raise AssertionError("Unexpected second product")
        if demo:
            page.evaluate("""step => {
              document.body.insertAdjacentHTML('afterbegin',
                '<small>SCRIPTED DEMO · ' + step + ' / 2</small><p>“Click the second product”</p>');
              document.body.insertAdjacentHTML('beforeend', '<output>Reading visible buttons…</output>');
            }""", 1 + int(reverse))
            page.wait_for_timeout(2200)
            snapshot.targets[second].evaluate("el => el.classList.add('selected')")
            page.locator("output").evaluate("(el, text) => el.textContent = text", action + " → " + expected)
            page.wait_for_timeout(1800)
        updated = browser.click(snapshot, action)
        expect(page.get_by_role("heading")).to_have_text(f"{expected} details")
        if updated.description != f"{expected} details" or updated.targets:
            raise AssertionError("Detail snapshot should contain only the heading")
        print(action, "->", updated.description, flush=True)
        if demo:
            page.locator("output").evaluate("(el, text) => el.textContent = text", action + " ✓ " + updated.description)
            if not reverse:
                page.wait_for_timeout(2300)

    if demo:
        return

    page.set_content(HTML)
    snapshot = browser.capture()
    check_rejection(browser, snapshot, "click(99)", "unknown ID")
    check_rejection(browser, snapshot, "click(1);click(2)", "invalid action")
    fresh = browser.capture()
    check_rejection(browser, snapshot, "click(1)", "stale snapshot")
    page.evaluate(move_first)
    check_rejection(browser, fresh, "click(1)", "page changed")

    for mutation, reason in [
        ("button.remove()", "missing or ambiguous target"),
        ("button.after(button.cloneNode(true))", "missing or ambiguous target"),
        ("button.hidden = true", "hidden or disabled target"),
        ("button.disabled = true", "hidden or disabled target"),
    ]:
        page.set_content(HTML)
        snapshot = browser.capture()
        snapshot.targets[1].evaluate("button => " + mutation)
        check_rejection(browser, snapshot, "click(1)", reason)
    print("Passed 2 scripted clicks and 8 rejection checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Show scripted clicks in Chrome")
    demo = parser.parse_args().demo
    with sync_playwright() as playwright:
        chrome = playwright.chromium.launch(channel="chrome", headless=not demo)
        try:
            context = chrome.new_context(offline=True, no_viewport=demo)
            page = context.new_page()
            if not demo:
                run(page)
            else:
                while True:
                    run(page, demo=True)
                    page.evaluate("""() => {
                        window.replay = false;
                        const link = document.createElement('a');
                        link.href = '#';
                        link.textContent = 'Replay both steps ↻';
                        link.onclick = () => { window.replay = true; return false; };
                        document.body.append(link);
                    }""")
                    page.wait_for_function("window.replay", timeout=0)
        except Error:
            if not demo or (chrome.is_connected() and not page.is_closed()):
                raise
        finally:
            chrome.close()
