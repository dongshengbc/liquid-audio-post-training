"""Local, confirmation-only browser voice demo. Run from the cookbook environment."""
import argparse
import json
import subprocess
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from browser_actions import parse_action
from browser_dataset import MAX_NEW_TOKENS, TOKEN_BUDGET, detail_snapshot, encode_pilot, list_snapshot

PAGE = Path(__file__).with_suffix(".html")
STEP = PAGE.parent / "data/pilot/checkpoints/train-20261231T164951350965Z/step-50/model.safetensors"
CATALOGS = {"Store": ["Bottle", "Keyboard", "Monitor"],
            "Catalog": ["Tablet", "Camera", "Speaker"],
            "Workspace": ["Lamp", "Book", "Clock"]}
RATE = 16000
MAX_SECONDS = 8


def snapshot(state):
    if not isinstance(state, dict) or not isinstance(state.get("catalog"), str):
        raise ValueError("Missing catalog")
    names = CATALOGS.get(state["catalog"])
    items = state.get("items")
    if not names or not isinstance(items, list) or len(items) != len(names):
        raise ValueError("Invalid page")
    for item in items:
        if (not isinstance(item, list) or len(item) != 2 or type(item[0]) is not int
                or item[1] not in names):
            raise ValueError("Unknown control")
    targets = dict(items)
    if set(targets) != set(range(1, len(names) + 1)) or set(targets.values()) != set(names):
        raise ValueError("Duplicate or missing control")
    detail = state.get("detail")
    if detail is not None:
        if type(detail) is not int or detail not in targets:
            raise ValueError("Unknown detail page")
        return detail_snapshot(targets[detail]), {}
    return list_snapshot(state["catalog"], items), targets


def preview(raw, targets):
    try:
        key = parse_action(raw)
    except ValueError:
        return None
    if key is None and not targets:
        return {"id": None, "label": "Back to products"}
    if key in targets:
        return {"id": key, "label": targets[key]}
    return None


def load_predictor(args):
    from browser_baseline import load_components, torch
    from browser_runtime import check_device, predict

    check_device(args.device)
    proc, model, device = load_components(args.device, weights=None if args.base else STEP)

    @torch.inference_mode()
    def infer(text, samples):
        wave = torch.tensor([samples], dtype=torch.float32)
        chat = encode_pilot(proc, (wave, RATE), text)
        if chat.modality_flag.shape[1] + MAX_NEW_TOKENS > TOKEN_BUDGET:
            raise ValueError("Recording exceeds the model context")
        return predict(model, proc, {k: v.to(device) for k, v in chat.items()})

    return infer


def handler(infer, config):
    busy = Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, status=200):
            html = isinstance(body, bytes)
            data = body if html else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                             "script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.reply(PAGE.read_bytes())
            elif self.path == "/config":
                self.reply(dict(config, catalogs=CATALOGS, rate=RATE, limit=MAX_SECONDS))
            else:
                self.send_error(404)

        def do_POST(self):
            host = f"127.0.0.1:{self.server.server_port}"
            if (self.path != "/predict" or self.headers.get("Host") != host
                    or self.headers.get("Origin") != "http://" + host
                    or self.headers.get_content_type() != "application/json"):
                return self.send_error(403)
            if not busy.acquire(blocking=False):
                return self.reply({"error": "Model busy. Try again."}, 409)
            try:
                self.connection.settimeout(10)
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4_000_000:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(size))
                text, targets = snapshot(data["state"])
                samples = data["samples"]
                if (not isinstance(samples, list) or not RATE // 5 <= len(samples) <= RATE * MAX_SECONDS
                        or any(type(x) not in (int, float) or not -2 <= x <= 2 for x in samples)):
                    raise ValueError("Hold to speak for 0.2 to 8 seconds.")
                if max(map(abs, samples)) < 0.001:
                    raise ValueError("No sound detected. Check your microphone.")
                start = time.perf_counter()
                raw = infer(text, samples)
                elapsed = round(1000 * (time.perf_counter() - start))
                self.reply(dict(snapshot=text, raw=raw, target=preview(raw, targets), ms=elapsed))
            except (ValueError, KeyError, TypeError) as exc:
                self.reply({"error": str(exc)}, 400)
            except Exception as exc:
                print(f"Inference failed: {exc}", file=sys.stderr)
                self.reply({"error": "Inference failed. Check the terminal."}, 500)
            finally:
                busy.release()

    return Handler


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=["mps", "cpu"], default="mps")
    cli.add_argument("--base", action="store_true", help="Use the original model")
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--no-open", action="store_true")
    args = cli.parse_args()
    if not args.base and not STEP.is_file():
        cli.error(f"Missing {STEP}. Run scratch/download_step50.py first.")
    start = time.perf_counter()
    infer = load_predictor(args)
    config = dict(device=args.device.upper(), model="Original" if args.base else "Step 50",
                  startup=round(time.perf_counter() - start, 1))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(infer, config)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Ready in {config['startup']}s at {url}  (Ctrl+C to stop)", flush=True)
        if not args.no_open:
            if sys.platform != "darwin" or subprocess.call(["open", "-a", "Google Chrome", url]):
                webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
