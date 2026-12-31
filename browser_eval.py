"""Evaluate a saved browser checkpoint offline against cached development examples."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from browser_runtime import DATA, FORMAT, check_device, evaluate_actions


def load_examples(checkpoint, split):
    from datasets import load_from_disk

    run = json.loads((checkpoint.parent / "run.json").read_text())
    if run["dataset"] not in ("pilot", "scale"):
        raise ValueError("Unknown checkpoint dataset")
    cache = DATA / run["dataset"] / "preprocessed"
    meta = json.loads((cache / "metadata.json").read_text())
    for key, value in dict(FORMAT, dataset=run["dataset"]).items():
        if run.get(key) != value or meta.get(key) != value:
            raise ValueError(f"Checkpoint or preprocessing mismatch for {key}")
    if split is None:
        split = "overfit" if run["split"] == "overfit" else "val"
    if split not in ("overfit", "train", "val") or split not in meta["counts"]:
        raise ValueError(f"Unavailable development split: {split}")
    examples = load_from_disk(str(cache / split))
    if not len(examples) or len(examples) != meta["counts"][split]:
        raise ValueError(f"Incomplete {split} cache")
    return split, examples


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True, help="Saved step directory")
    cli.add_argument("--split", choices=["overfit", "train", "val"],
                     help="Defaults to overfit for overfit runs, otherwise val")
    cli.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = cli.parse_args()
    checkpoint = args.checkpoint.resolve()
    weights = checkpoint / "model.safetensors"
    if not weights.is_file():
        cli.error(f"Missing {weights}")
    if not (checkpoint.parent / "run.json").is_file():
        cli.error("Expected the training run.json in the parent of the step directory")

    from browser_probe import load_model, torch

    check_device(args.device)
    torch.set_num_threads(4)
    split, examples = load_examples(checkpoint, args.split)
    print(f"Loaded {len(examples)} {split} examples. Loading {weights}", flush=True)
    model = load_model(args.device, weights=weights)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    evaluate_actions(model, examples, args.device, checkpoint / f"eval-{split}-{stamp}.jsonl")


if __name__ == "__main__":
    main()
