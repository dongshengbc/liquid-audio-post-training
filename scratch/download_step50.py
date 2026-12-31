"""Download the selected pilot checkpoint from Modal without loading the model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
from safetensors import safe_open

RUN = "train-20261231T164951350965Z"
REMOTE = f"/pilot/checkpoints/{RUN}"
LOCAL = Path(__file__).resolve().parents[1] / "data" / REMOTE.lstrip("/")


def verify(directory):
    run = json.loads((directory / "run.json").read_text())
    step = directory / "step-50"
    metrics = json.loads((step / "metrics.json").read_text())
    if run["dataset"] != "pilot" or run["split"] != "train" or metrics["step"] != 50:
        raise ValueError("Unexpected training run or checkpoint")
    weights = step / "model.safetensors"
    if weights.stat().st_size != 2907152864:
        raise ValueError("Unexpected checkpoint size")
    with safe_open(weights, framework="pt", device="cpu") as source:
        aliases = source.metadata() or {}
        keys = set(source.keys())
        if len(keys) != 923 or len(aliases) != 8 or not set(aliases.values()) <= keys:
            raise ValueError("Unexpected tensor header")
        print(f"Verified {len(keys)} tensors and {len(aliases)} aliases, val_loss={metrics['val_loss']}")


def main():
    if LOCAL.exists():
        verify(LOCAL)
        return
    volume = modal.Volume.from_name("browser-voice-data")
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL.parent) as tmp:
        stage = Path(tmp) / RUN
        (stage / "step-50").mkdir(parents=True)
        for name in ("run.json", "step-50/metrics.json", "step-50/model.safetensors"):
            print(f"Downloading {name}", flush=True)
            with (stage / name).open("xb") as dest:
                volume.read_file_into_fileobj(f"{REMOTE}/{name}", dest)
        verify(stage)
        stage.rename(LOCAL)
    print(f"Saved {LOCAL}")


if __name__ == "__main__":
    main()
