# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.66.1"]
# ///
"""Run scripted browser controls on an offline fixture with uv run phase1f1.py."""

import argparse
import html
import re
from dataclasses import dataclass

from playwright.sync_api import Error, Locator, Page, expect, sync_playwright

BASE = "http://fixture.local"
NAMES = {"1": "Laptop", "2": "Phone"}

BUTTONS = ['<button data-id="1">Laptop</button>', '<button data-id="2">Phone</button>']


@dataclass(frozen=True)
class Fixture:
    """A product-list page: heading and (temporary ID, label) in visual order."""

    heading: str = "Products"
    items: tuple[tuple[int, str], ...] = ((1, "Laptop"), (2, "Phone"))

    @property
    def names(self) -> dict[str, str]:
        return {str(key): name for key, name in self.items}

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
  {buttons}
</main>
<script>
var list = document.querySelector('main');
list.onclick = ({target}) => {
  if (target.tagName !== 'BUTTON') return;
  location.assign('/details/' + target.getAttribute('data-id'));
};
</script>
"""


def list_page(reverse=False, fixture: Fixture | None = None) -> str:
    fixture = fixture or Fixture()
    items = tuple(reversed(fixture.items)) if reverse else fixture.items
    buttons = "\n  ".join(
        f'<button data-id="{key}">{html.escape(name)}</button>' for key, name in items
    )
    return (
        HTML.replace("<h1>Products</h1>", f"<h1>{html.escape(fixture.heading)}</h1>")
        .replace("{buttons}", buttons)
    )


def install(page: Page, fixture: Fixture | None = None):
    """Serve the fixture and detail pages from an offline local origin."""
    fixture = fixture or Fixture()
    names = fixture.names

    def handle(route):
        url = route.request.url
        if url == BASE + "/":
            body = list_page(fixture=fixture)
        elif url == BASE + "/?reverse=1":
            body = list_page(reverse=True, fixture=fixture)
        else:
            match = re.fullmatch(re.escape(BASE) + r"/details/([1-9][0-9]*)", url)
            if not match or match[1] not in names:
                route.abort()
                return
            body = (
                "<title>Liquid Audio · Browser demo</title>"
                f"<h1>{html.escape(names[match[1]])} details</h1>"
            )
        route.fulfill(status=200, content_type="text/html; charset=utf-8", body=body)

    page.unroute(BASE + "/**")
    page.route(BASE + "/**", handle)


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
        self.can_go_back = False

    def reset(self, reverse=False) -> Snapshot:
        self.page.goto(BASE + ("/?reverse=1" if reverse else "/"))
        self.current = None
        self.can_go_back = False
        return self.capture()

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

    def execute(self, snapshot: Snapshot, action: str) -> Snapshot:
        if snapshot is not self.current:
            raise Rejected("stale snapshot")
        if action == "goback()":
            if not self.can_go_back:
                raise Rejected("nothing to go back to")
            if self.read().description != snapshot.description:
                raise Rejected("page changed")
            self.current = None
            self.page.go_back()
            self.can_go_back = False
            return self.capture()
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
        self.can_go_back = True
        return self.capture()


def check_rejection(browser, snapshot, action, reason):
    before = browser.page.content()
    try:
        browser.execute(snapshot, action)
    except Rejected as error:
        if str(error) != reason or browser.page.content() != before:
            raise AssertionError(f"Expected safe rejection for {reason}") from error
        print("Rejected:", reason)
    else:
        raise AssertionError(f"Accepted {action} despite {reason}")


def show_step(page: Page, step: int, total: int, speech: str, status: str):
    page.evaluate("""({step, total, speech, status}) => {
      if (!document.querySelector('small')) {
        document.body.insertAdjacentHTML('afterbegin', '<small></small>');
      }
      if (!document.querySelector('p')) {
        document.querySelector('small').insertAdjacentHTML('afterend', '<p></p>');
      }
      document.querySelector('small').textContent = `SCRIPTED DEMO · ${step} / ${total}`;
      document.querySelector('p').textContent = `“${speech}”`;
      if (!document.querySelector('output')) {
        document.body.insertAdjacentHTML('beforeend', '<output></output>');
      }
      document.querySelector('output').textContent = status;
    }""", {"step": step, "total": total, "speech": speech, "status": status})


def demo_step(page: Page, browser: Browser, step: int, speech: str, action: str, status: str):
    show_step(page, step, 6, speech, status)
    page.wait_for_timeout(2000)
    snapshot = browser.current
    if action.startswith("click("):
        key = int(action[6:-1])
        if key in snapshot.targets:
            snapshot.targets[key].evaluate("el => el.classList.add('selected')")
    show_step(page, step, 6, speech, action)
    page.wait_for_timeout(1600)
    updated = browser.execute(snapshot, action)
    show_step(page, step, 6, speech, action + " ✓ " + updated.description.replace("\n", " | "))
    page.wait_for_timeout(1800)
    return updated


def run(page: Page, demo=False):
    page.set_default_timeout(3000)
    install(page)
    browser = Browser(page)
    move_first = "list.append(list.firstElementChild)"
    step = 0
    for reverse in (False, True):
        start = browser.reset(reverse=reverse)
        print(start.description)
        first, second = list(start.targets)[:2]
        expected_second = NAMES[str(second)]
        expected_first = NAMES[str(first)]
        if start.description.splitlines()[2] != f"[{second}] button {expected_second}":
            raise AssertionError("Unexpected second product")

        step += 1
        click_second = f"click({second})"
        if demo:
            detail = demo_step(page, browser, step, "Click the second product", click_second,
                               "Reading visible buttons…")
        else:
            detail = browser.execute(start, click_second)
        expect(page.get_by_role("heading")).to_have_text(f"{expected_second} details")
        if detail.description != f"{expected_second} details" or detail.targets:
            raise AssertionError("Detail snapshot should contain only the heading")
        print(click_second, "->", detail.description, flush=True)

        step += 1
        if demo:
            restored = demo_step(page, browser, step, "Go back", "goback()", "Returning to product list…")
        else:
            restored = browser.execute(detail, "goback()")
        if restored.description != start.description or list(restored.targets) != [first, second]:
            raise AssertionError("Go back should restore the product list")
        print("goback() ->", restored.description, flush=True)

        step += 1
        click_first = f"click({first})"
        if demo:
            other = demo_step(page, browser, step, "Click the first product", click_first,
                              "Reading visible buttons…")
        else:
            other = browser.execute(restored, click_first)
        expect(page.get_by_role("heading")).to_have_text(f"{expected_first} details")
        if other.description != f"{expected_first} details" or other.targets:
            raise AssertionError("Detail snapshot should contain only the heading")
        print(click_first, "->", other.description, flush=True)

    if demo:
        return

    start = browser.reset()
    check_rejection(browser, start, "click(99)", "unknown ID")
    check_rejection(browser, start, "click(1);click(2)", "invalid action")
    check_rejection(browser, start, "goback(1)", "invalid action")
    check_rejection(browser, start, "goback()", "nothing to go back to")
    stale = start
    fresh = browser.capture()
    check_rejection(browser, stale, "click(1)", "stale snapshot")
    check_rejection(browser, stale, "goback()", "stale snapshot")
    page.evaluate(move_first)
    check_rejection(browser, fresh, "click(1)", "page changed")

    start = browser.reset()
    detail = browser.execute(start, "click(2)")
    check_rejection(browser, detail, "back()", "invalid action")
    stale = browser.capture()
    page.evaluate("document.querySelector('h1').textContent = 'Changed'")
    check_rejection(browser, stale, "goback()", "page changed")

    start = browser.reset(reverse=True)
    detail = browser.execute(start, "click(1)")
    restored = browser.execute(detail, "goback()")
    if restored.description != start.description:
        raise AssertionError("Go back should restore the reversed list")
    check_rejection(browser, restored, "goback()", "nothing to go back to")

    for mutation, reason in [
        ("button.remove()", "missing or ambiguous target"),
        ("button.after(button.cloneNode(true))", "missing or ambiguous target"),
        ("button.hidden = true", "hidden or disabled target"),
        ("button.disabled = true", "hidden or disabled target"),
    ]:
        browser.reset()
        snapshot = browser.current
        snapshot.targets[1].evaluate("button => " + mutation)
        check_rejection(browser, snapshot, "click(1)", reason)
    print("Passed 4 scripted clicks, 2 go-backs, and 15 rejection checks.")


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
                        link.textContent = 'Replay demo ↻';
                        link.onclick = () => { window.replay = true; return false; };
                        document.body.append(link);
                    }""")
                    page.wait_for_function("window.replay", timeout=0)
        except Error:
            if not demo or (chrome.is_connected() and not page.is_closed()):
                raise
        finally:
            chrome.close()
