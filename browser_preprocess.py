"""Cache verified browser training and validation inputs as LiquidAI Arrow datasets."""
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from browser_actions import parse_action
from browser_dataset import (ASR_MODEL, ASR_REV, GRAMMAR_VERSION, MANIFEST_EXAMPLE_SET,
                             MAX_NEW_TOKENS, OVERFIT_EXAMPLE_SET, PROMPT_VERSION,
                             TOKEN_BUDGET, encode_pilot, read_jsonl, write_jsonl)
from browser_runtime import DATA, FORMAT, check_device, parser, run_modal


def select_rows(source, dataset):
    rows = {"train": [], "val": []}
    train = {}
    seen = set()
    manifest = source / MANIFEST_EXAMPLE_SET.name
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}. Build with audio and verify first.")
    for row in read_jsonl(manifest):
        split = row["split"]
        if split == "test":
            continue
        key = row["example_id"]
        if (split not in rows or key in seen or not row["verified"] or row["subset"] != dataset
                or row["grammar_version"] != GRAMMAR_VERSION or row["prompt_version"] != PROMPT_VERSION
                or not row["audio_hash"] or row["input_positions"] <= 0):
            raise ValueError(f"Invalid or unverified development example {key}")
        target = parse_action(row["action"])
        if (target != row["target_id"] or (target is None) != (row["state"] == "detail")
                or (target is not None and str(target) not in row["elements"])):
            raise ValueError(f"Invalid action for {key}")
        if row["audio_ref"] != f"audio/{row['audio_hash']}.wav" or not re.fullmatch(r"[a-f0-9]{64}", row["audio_hash"]):
            raise ValueError(f"Invalid recording reference for {key}")
        seen.add(key)
        rows[split].append(row)
        if split == "train":
            train[key] = row
    if {r["audio_hash"] for r in rows["train"]} & {r["audio_hash"] for r in rows["val"]}:
        raise ValueError("Training and validation recordings overlap")
    if dataset == "pilot":
        rows["overfit"] = []
        for item in read_jsonl(source / OVERFIT_EXAMPLE_SET.name):
            original = train.get(item["example_id"].removeprefix("overfit:"))
            if not original or item != dict(original, example_id=item["example_id"], subset="overfit"):
                raise ValueError("Overfit examples must be exact copies of training examples")
            rows["overfit"].append(item)
    for split, items in rows.items():
        if not items or len({r["example_id"] for r in items}) != len(items):
            raise ValueError(f"Missing or duplicate {split} data in {source}")
    return rows


def stage_inputs(source, dest, rows):
    write_jsonl(dest / MANIFEST_EXAMPLE_SET.name, rows["train"] + rows["val"])
    if "overfit" in rows:
        write_jsonl(dest / OVERFIT_EXAMPLE_SET.name, rows["overfit"])
    (dest / "audio").mkdir()
    for name in {r["audio_ref"] for split in rows.values() for r in split}:
        shutil.copyfile(source / name, dest / name)


def encode_row(proc, source, row):
    import soundfile as sf
    import torch

    wave, rate = sf.read(source / row["audio_ref"], dtype="float32")
    if wave.ndim != 1 or hashlib.sha256(wave.astype("<f4").tobytes()).hexdigest() != row["audio_hash"]:
        raise ValueError(f"Recording mismatch for {row['example_id']}")
    chat = encode_pilot(proc, (torch.from_numpy(wave)[None], rate), row["snapshot"])
    prefix = chat.modality_flag.shape[1]
    if prefix != row["input_positions"]:
        raise ValueError(f"Prompt length mismatch for {row['example_id']}")
    # Use the exact inference prefix. Supervise the action and its stop token only.
    chat.add_text(row["action"])
    chat.add_text("<|im_end|>")
    length = chat.modality_flag.shape[1]
    if length > TOKEN_BUDGET or length - prefix > MAX_NEW_TOKENS:
        raise ValueError(f"Example exceeds context or decoding budget: {row['example_id']}")
    sample = {k: v.tolist() for k, v in chat.items()}
    sample["supervision_mask"] = [[False] * prefix + [True] * (length - prefix)]
    sample["example_id"] = row["example_id"]
    return sample


def save_split(proc, source, rows, output):
    from datasets import Dataset, Features, Sequence, Value

    features = Features({
        "example_id": Value("string"),
        "audio_in_lens": Sequence(Value("int64")),
        **{k: Sequence(Sequence(Value(dtype))) for k, dtype in
           dict(text="int64", audio_in="float32", audio_out="int64",
                modality_flag="int64", supervision_mask="bool").items()},
    })

    def generate():
        for row in rows:
            yield encode_row(proc, source, row)

    with TemporaryDirectory() as cache:
        ds = Dataset.from_generator(generate, features=features, cache_dir=cache)
        ds.save_to_disk(str(output))
        return max(len(flags[0]) for flags in ds["modality_flag"])


def run(args, root, commit=None):
    check_device(args.device)
    from liquid_audio import LFM2AudioProcessor

    source = Path("/inputs") if args.modal else root
    rows = select_rows(source, args.dataset)
    dest = root / "preprocessed"
    if dest.exists():
        raise FileExistsError(f"Cache exists at {dest}. Reuse it or move it before rebuilding.")
    print(f"Loading processor {ASR_MODEL} at {ASR_REV}", flush=True)
    proc = LFM2AudioProcessor.from_pretrained(ASR_MODEL, revision=ASR_REV, device=args.device).eval()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / "preprocessed"
        staging.mkdir()
        lengths = {}
        for split, items in rows.items():
            print(f"Encoding {len(items)} {split} examples", flush=True)
            lengths[split] = save_split(proc, source, items, staging / split)
        metadata = dict(FORMAT, dataset=args.dataset, lengths=lengths,
                        counts={k: len(v) for k, v in rows.items()})
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2))
        staging.rename(dest)
    if commit:
        commit()
    print(f"Saved {dest} with maximum sequence lengths {lengths}")


def main():
    args = parser(__doc__).parse_args()
    root = DATA / args.dataset
    if args.modal:
        with TemporaryDirectory() as tmp:
            stage_inputs(root, Path(tmp), select_rows(root, args.dataset))
            run_modal(args, Path(tmp))
    else:
        run(args, root)


if __name__ == "__main__":
    main()
