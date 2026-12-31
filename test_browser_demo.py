"""Exercise the local demo without a real microphone or model."""
import unittest
from threading import Thread
from http.server import ThreadingHTTPServer

from browser_demo import handler, preview, snapshot


class DemoTest(unittest.TestCase):
    def test_guards(self):
        state = dict(catalog="Store", items=[[2, "Bottle"], [3, "Keyboard"], [1, "Monitor"]])
        text, targets = snapshot(state)
        self.assertEqual(text, "Store\n[2] button Bottle\n[3] button Keyboard\n[1] button Monitor")
        for raw in ("goback", "click(2)", "click|$id=4", "click|$id=1\n"):
            self.assertIsNone(preview(raw, targets))
        self.assertEqual(snapshot(dict(state, detail=3)), ("Keyboard details", {}))
        self.assertIsNone(preview("click|$id=3", {}))
        with self.assertRaises(ValueError):
            snapshot(dict(state, items=[[1, "Bottle"], [1, "Keyboard"], [3, "Monitor"]]))

    def test_chrome(self):
        from playwright.sync_api import sync_playwright, expect

        calls = []

        def infer(text, samples):
            calls.append((text, len(samples)))
            return "goback" if text.endswith("details") else "click|$id=3"

        config = dict(model="Test", device="CPU", startup=0)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler(infer, config)) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome", headless=True, timeout=12000)
                page = browser.new_page(viewport={"width": 1240, "height": 850})
                page.set_default_timeout(4000)
                page.add_init_script("""navigator.mediaDevices.getUserMedia = async () => {
                    const ctx = new AudioContext();
                    await ctx.resume();
                    const output = ctx.createMediaStreamDestination();
                    const tone = ctx.createOscillator();
                    tone.connect(output);
                    tone.start();
                    return output.stream;
                }""")
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(f"http://127.0.0.1:{server.server_port}")
                page.locator("#mic").click()
                expect(page.locator("#micText")).to_have_text("Hold to speak")
                page.keyboard.down("Space")
                expect(page.locator("#mic")).to_have_class("primary live")
                page.wait_for_timeout(900)
                page.keyboard.up("Space")
                expect(page.locator("#decision")).to_be_visible()
                expect(page.locator(".selected")).to_contain_text("Keyboard")
                expect(page.locator("#heading")).to_have_text("Store")
                page.locator("#confirm").click()
                expect(page.locator("#heading")).to_have_text("Keyboard details")
                page.locator("#mic").hover()
                page.mouse.down()
                expect(page.locator("#mic")).to_have_class("primary live")
                page.wait_for_timeout(900)
                page.mouse.up()
                expect(page.locator("#decision")).to_be_visible()
                page.locator("#back").evaluate("b=>b.hidden=true")
                self.assertTrue(page.evaluate("available(pending)===null"))
                page.locator("#back").evaluate("b=>b.hidden=false")
                page.locator("#reject").click()
                expect(page.locator("#heading")).to_have_text("Keyboard details")
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[1][0], "Keyboard details")
                self.assertTrue(all(5000 < n < 32000 for _, n in calls))
                page.locator("#back").click()
                page.locator("#shuffle").click()
                page.locator("#ids").click()
                page.select_option("#catalog", "Workspace")
                expect(page.locator("#snapshot")).to_contain_text("Lamp")
                page.set_viewport_size({"width": 390, "height": 840})
                self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
                self.assertFalse(errors, errors)
                browser.close()
