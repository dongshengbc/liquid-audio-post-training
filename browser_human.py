"""Evaluate the frozen pilot checkpoint on local human recordings offline."""
import json
from datetime import datetime, timezone

from browser_baseline import load_components, sf, torch
from browser_dataset import encode_pilot, MAX_NEW_TOKENS, TOKEN_BUDGET
from browser_holdout import PILOT, STEP, freeze, test_rows
from browser_runtime import check_device, predict
from browser_score import metric, score

ROOT = PILOT.parent / "human"
CLIPS = {
    "Click the first product.": "first",
    "Click the second product.": "second",
    "Click the third product.": "third",
    "Click Bottle.": "bottle",
    "Click Keyboard.": "keyboard",
    "Click Monitor.": "monitor",
    "Go back.": "goback",
}


@torch.inference_mode()
def main():
    check_device("mps")
    freeze()
    rows = test_rows()
    if {r["transcript"] for r in rows.values()} != set(CLIPS):
        raise ValueError("Command set changed")
    audio = {}
    for command, name in CLIPS.items():
        wave, rate = sf.read(ROOT / "audio" / f"{name}.wav", dtype="float32")
        if rate != 16000 or wave.ndim != 1 or not wave.size or not wave.any():
            raise ValueError(f"Invalid recording: {name}")
        audio[command] = (torch.from_numpy(wave)[None], rate)
        print(name, round(len(wave) / rate, 2), "seconds", flush=True)
    proc, model, device = load_components("mps", weights=STEP / "model.safetensors")
    output = ROOT / datetime.now(timezone.utc).strftime("eval-%Y%m%dT%H%M%S%fZ")
    output.mkdir()
    print(output, flush=True)
    predictions = {}
    with (output / "predictions.jsonl").open("x") as dest:
        for key, row in rows.items():
            chat = encode_pilot(proc, audio[row["transcript"]], row["snapshot"])
            if chat.modality_flag.shape[1] + MAX_NEW_TOKENS > TOKEN_BUDGET:
                raise ValueError(f"Context exceeded: {key}")
            raw = predict(model, proc, {k: v.to(device) for k, v in chat.items()})
            predictions[key] = raw
            record = dict(example_id=key, clip=CLIPS[row["transcript"]],
                          expected=row["action"], prediction=raw)
            print(json.dumps(record), file=dest, flush=True)
            if len(predictions) % 12 == 0:
                print(f"{len(predictions)}/{len(rows)}", flush=True)
    report = score(rows, predictions)
    report["by_clip"] = {
        name: metric(predictions[k] == r["action"] for k, r in rows.items()
                     if r["transcript"] == command)
        for command, name in CLIPS.items()
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["joint"], report["by_clip"])


if __name__ == "__main__":
    main()
