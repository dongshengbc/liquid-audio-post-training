"""Final offline comparison on the pilot test split using the selected checkpoint."""
import hashlib
import json
import time

from browser_baseline import load_components, run_inference, torch
from browser_dataset import MANIFEST_EXAMPLE_SET, PROMPT_VERSION, MAX_NEW_TOKENS
from browser_runtime import FORMAT, check_device
from browser_score import first, metric, predictions, records, score

PILOT = MANIFEST_EXAMPLE_SET.parent
STEP = PILOT / "checkpoints/train-20261231T164951350965Z/step-50"
OUT = PILOT / "holdout"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze():
    run = json.loads((STEP.parent / "run.json").read_text())
    if any(run[k] != v for k, v in FORMAT.items()):
        raise ValueError("Incompatible checkpoint")
    val = list(records(STEP / "eval-val-20261231T170111497733Z.jsonl"))
    if len(val) != 26 or any(r["prediction"] != r["expected"] for r in val):
        raise ValueError("Validation result mismatch")
    selection = dict(FORMAT, checkpoint=str(STEP.relative_to(PILOT)), validation_correct=len(val),
                     weights_sha256=digest(STEP / "model.safetensors"),
                     manifest_sha256=digest(MANIFEST_EXAMPLE_SET), device="mps",
                     max_new_tokens=MAX_NEW_TOKENS, text_top_k=1)
    OUT.mkdir(exist_ok=True)
    selection_path = OUT / "selection.json"
    if selection_path.exists():
        if json.loads(selection_path.read_text()) != selection:
            raise ValueError("Frozen evaluation configuration changed")
    else:
        with selection_path.open("x") as f:
            json.dump(selection, f, indent=2)


def test_rows():
    rows = {}
    for row in records(MANIFEST_EXAMPLE_SET):
        if row["split"] != "test":
            continue
        key = row["example_id"]
        if (key in rows or not row["verified"] or row["grammar_version"] != FORMAT["grammar"]
                or row["prompt_version"] != PROMPT_VERSION):
            raise ValueError(key)
        rows[key] = row
    if len(rows) != 144:
        raise ValueError("Expected 144 held-out turns")
    return rows


@torch.inference_mode()
def compare_model(rows, name, weights):
    path = OUT / f"{name}.jsonl"
    if not path.exists():
        start = time.monotonic()
        proc, model, device = load_components("mps", weights=weights)
        dtype = next(model.parameters()).dtype
        if dtype != torch.bfloat16:
            raise ValueError(f"Unexpected precision {dtype}")
        run_inference(rows, proc, model, device, path)
        print(f"{name} elapsed {time.monotonic() - start:.1f}s", flush=True)
    return predictions(path, rows)


def main():
    check_device("mps")
    freeze()
    rows = test_rows()
    methods = {"always_first": {k: first(v) for k, v in rows.items()}}
    for name, weights in [("base", None), ("step-50", STEP / "model.safetensors")]:
        methods[name] = compare_model(rows, name, weights)
        torch.mps.empty_cache()
    report = {}
    for name, output in methods.items():
        result = score(rows, output)
        result["by_command"] = {
            command: metric(output[k] == r["action"] for k, r in rows.items()
                            if r["command_type"] == command)
            for command in ("ordinal_click", "named_click", "goback")
        }
        report[name] = result
        print(name, result["joint"])
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
