"""Shared local and Modal settings for browser fine-tuning."""
import argparse
import json
import os
from pathlib import Path

from browser_dataset import ASR_MODEL, ASR_REV, GRAMMAR_VERSION, MAX_NEW_TOKENS, SYSTEM_PROMPT

DATA = Path(__file__).resolve().parent / "data"
VOLUME = "browser-voice-data"
FORMAT = dict(model=ASR_MODEL, revision=ASR_REV, prompt=SYSTEM_PROMPT,
              grammar=GRAMMAR_VERSION, format_version=1)


def predict(model, proc, inputs):
    ids = []
    for token in model.generate_sequential(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                           text_top_k=1):
        if token.numel() != 1:
            return "<audio output>"
        ids.append(token.item())
    return proc.text.decode(ids, skip_special_tokens=True)


def generation_example(row, device):
    """Remove all target tokens from an unpadded Arrow row before decoding."""
    import torch

    mask = row["supervision_mask"][0]
    start = mask.index(True)
    if not all(mask[start:]):
        raise ValueError("Expected one contiguous assistant answer")
    answer_length = len(mask) - start
    prefix = row["text"][0][:-answer_length]
    inputs = {
        "text": torch.tensor([prefix], device=device),
        "modality_flag": torch.tensor([row["modality_flag"][0][:start]], device=device),
        "audio_in": torch.tensor(row["audio_in"], device=device, dtype=torch.bfloat16),
        "audio_in_lens": torch.tensor(row["audio_in_lens"], device=device),
        "audio_out": torch.tensor(row["audio_out"], device=device, dtype=torch.long),
    }
    return inputs, row["text"][0][-answer_length:]


def evaluate_actions(model, dataset, device, path):
    import torch
    from liquid_audio import LFM2AudioProcessor

    proc = LFM2AudioProcessor.from_pretrained(FORMAT["model"], revision=FORMAT["revision"],
                                              device="cpu").eval()
    model.eval()
    correct = 0
    if not len(dataset):
        raise ValueError("No examples to evaluate")
    print(f"Saving predictions to {path}", flush=True)
    with torch.inference_mode(), path.open("x") as dest:
        for index, row in enumerate(dataset, 1):
            print(f"[{index}/{len(dataset)}] {row['example_id']} decoding", flush=True)
            inputs, answer = generation_example(row, device)
            expected = proc.text.decode(answer, skip_special_tokens=True)
            raw = predict(model, proc, inputs)
            correct += raw == expected
            record = dict(example_id=row["example_id"], expected=expected, prediction=raw)
            print(json.dumps(record), file=dest, flush=True)
            print(record, flush=True)
    print(f"Exact actions: {correct}/{len(dataset)} ({correct / len(dataset):.1%})", flush=True)
    return correct


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--dataset", choices=["pilot", "scale"], default="pilot")
    backend = cli.add_mutually_exclusive_group()
    backend.add_argument("--device", choices=["mps", "cpu"], default="mps",
                         help="Local device (default: mps)")
    backend.add_argument("--modal", action="store_true", help="Run on a Modal A100")
    return cli


def check_device(device):
    import torch

    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Choose --device cpu or --modal explicitly.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Modal GPU unavailable")
    print(f"Using {device}", flush=True)


def run_modal(args, inputs=None):
    """Mount selected development inputs only for preprocessing."""
    import modal

    stage = "browser_preprocess" if inputs is not None else "browser_train"
    app = modal.App(stage.replace("_", "-"))
    volume = modal.Volume.from_name(VOLUME, create_if_missing=inputs is not None)
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("ffmpeg", "libsndfile1")
             .pip_install("liquid-audio==1.2.0", "torch==2.11.0", "torchaudio==2.11.0",
                          "transformers==5.8.0", "datasets==4.8.5", "soundfile")
             .add_local_python_source("browser_actions", "browser_dataset", "browser_runtime", stage))
    if inputs is not None:
        image = image.add_local_dir(inputs, remote_path="/inputs")
    secrets = []
    if os.getenv("HF_TOKEN"):
        secrets.append(modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]}))

    @app.function(image=image, gpu="A100-80GB", volumes={"/data": volume},
                  secrets=secrets, timeout=7200, serialized=True)
    def worker(options):
        from importlib import import_module

        options.device = "cuda"
        root = Path("/data") / options.dataset
        import_module(stage).run(options, root, volume.commit)

    with app.run():
        worker.remote(args)
