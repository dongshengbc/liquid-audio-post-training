"""Save greedy base predictions for the verified development splits only."""
import argparse
import hashlib
import json
from pathlib import Path

from browser_dataset import MANIFEST_EXAMPLE_SET, MAX_NEW_TOKENS, TOKEN_BUDGET, encode_pilot
from browser_score import development
from browser_probe import LFM2AudioProcessor, MODEL, REV, load_model, sf, torch
from liquid_audio.processor import mel2emb_len


def log(message):
    print(message, flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps",
                        help="Model inference device (default: mps)")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Check Metal access or explicitly use --device cpu.")
    if args.output.exists():
        parser.error("Choose a new predictions file")
    return args


def load_data():
    log(f"Loading verified train and validation examples from {MANIFEST_EXAMPLE_SET}")
    rows = development()
    train = sum(row["split"] == "train" for row in rows.values())
    log(f"Loaded {train} train and {len(rows) - train} validation examples")
    return rows


def load_components(requested_device):
    torch.set_num_threads(4)
    log("Loading audio processor on CPU")
    proc = LFM2AudioProcessor.from_pretrained(MODEL, revision=REV, device="cpu").eval()
    log(f"Loading {MODEL} at revision {REV} on {requested_device}")
    model = load_model(requested_device)
    device = next(model.parameters()).device
    if device.type != requested_device:
        raise RuntimeError(f"Requested {requested_device}, loaded model on {device}")
    log(f"Model ready on {device}")
    return proc, model, device


def load_audio(row):
    wave, rate = sf.read(MANIFEST_EXAMPLE_SET.parent / row["audio_ref"], dtype="float32")
    if hashlib.sha256(wave.astype("<f4").tobytes()).hexdigest() != row["audio_hash"]:
        raise ValueError(f"Audio mismatch for {row['example_id']}")
    return torch.from_numpy(wave)[None], rate


def prepare_inputs(proc, row, device):
    chat = encode_pilot(proc, load_audio(row), row["snapshot"])
    positions = chat["text"].shape[1] + sum(
        int(mel2emb_len(int(n))) for n in chat["audio_in_lens"].tolist()
    )
    if positions != row["input_positions"] or positions + MAX_NEW_TOKENS > TOKEN_BUDGET:
        raise ValueError(f"Unexpected input length for {row['example_id']}")
    return {k: v.to(device) for k, v in chat.items()}


def predict(model, proc, inputs):
    ids = []
    for token in model.generate_sequential(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                           text_top_k=1):
        if token.numel() != 1:
            return "<audio output>"
        ids.append(token.item())
    return proc.text.decode(ids, skip_special_tokens=True)


def run_inference(rows, proc, model, device, output):
    log(f"Running greedy inference (max {MAX_NEW_TOKENS} tokens), saving to {output}")
    with output.open("x") as dest:
        for index, (key, row) in enumerate(rows.items(), 1):
            label = f"[{index}/{len(rows)}] {row['split']} {key}"
            log(f"{label} Checking audio and encoding snapshot and speech")
            inputs = prepare_inputs(proc, row, device)
            raw = predict(model, proc, inputs)
            record = dict(example_id=key, prediction=raw, revision=REV, device=device.type)
            print(json.dumps(record), file=dest, flush=True)
            log(f"{label} expected={row['action']!r} prediction={raw!r}")
    log(f"Saved {len(rows)} predictions to {output}")


@torch.inference_mode()
def main():
    args = parse_args()
    rows = load_data()
    proc, model, device = load_components(args.device)
    run_inference(rows, proc, model, device, args.output)


if __name__ == "__main__":
    main()
