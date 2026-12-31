"""Offline browser grounding probe. No browser or action executor."""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import soundfile as sf
import torch
from liquid_audio import LFM2AudioModel, LFM2AudioProcessor
from accelerate import init_empty_weights
from safetensors import safe_open
from liquid_audio.model.lfm2_audio import (
    ConformerEncoderConfig, DepthformerConfig, LFM2AudioConfig, Lfm2Config, get_model_dir,
)
from liquid_audio.processor import ChatState

MODEL = "LiquidAI/LFM2.5-Audio-1.5B"
REV = "95d7e5a0ca706151aa7b7989275a902007a04cbe"
PAGES = [("1 Laptop", "2 Phone"), ("2 Phone", "1 Laptop")]
COMMANDS = ["Click the first product", "Click the second product"]


def speech(command):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "command.aiff"
        subprocess.run(["say", "-v", "Samantha", "-o", str(path), command], check=True)
        wave, rate = sf.read(path, dtype="float32")
        if wave.ndim != 1 or not wave.size or not wave.any():
            raise ValueError("Expected nonempty mono speech")
        return torch.from_numpy(wave)[None], rate


def encode(proc, audio, page=None):
    chat = ChatState(proc)
    chat.new_turn("system")
    chat.add_text("Perform ASR." if page is None else
                  "Follow the spoken command. Reply only with click(ID) using the product ID.")
    chat.end_turn()
    chat.new_turn("user")
    if page:
        context = "Products in screen order (ID name)\n" + "\n".join(page) + "\n"
        chat.add_text(context)
        assert context in proc.text.decode(chat.text[0].tolist())
    chat.add_audio(*audio)
    chat.end_turn()
    chat.new_turn("assistant")
    return chat


def checkpoint_state(weights):
    """Restore tied output weights stored once by safetensors.save_model."""
    with safe_open(weights, framework="pt", device="cpu") as source:
        state = {key: source.get_tensor(key) for key in source.keys()}
        for alias, target in (source.metadata() or {}).items():
            if alias.startswith("depth_embeddings.") and alias.endswith(".to_logits.weight"):
                if target == alias.removesuffix("to_logits.weight") + "embedding.weight":
                    state.setdefault(alias, state[target])
    return state


def load_model(device, *, weights=None):
    # Match the recipe configuration, but avoid allocating a second weight copy.
    root = get_model_dir(MODEL, revision=REV)
    cfg = json.loads((root / "config.json").read_text())
    config = LFM2AudioConfig(
        lfm=Lfm2Config(**cfg.pop("lfm")),
        encoder=ConformerEncoderConfig(**cfg.pop("encoder")),
        depthformer=DepthformerConfig(**cfg.pop("depthformer")),
        **cfg,
    )
    with init_empty_weights(include_buffers=False):
        model = LFM2AudioModel(config).bfloat16()
    if weights is None:
        weights = root / "model.safetensors"
    model.load_state_dict(checkpoint_state(weights), strict=True, assign=True)
    # Empty initialization leaves this non-checkpointed positional cache on meta.
    encoder = model.conformer
    if encoder.pos_enc.pe.is_meta:
        del encoder.pos_enc.pe
        encoder.set_max_audio_length(encoder.max_audio_length)
    return model.to(device).eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    device = parser.parse_args().device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Check Metal access or use --device cpu.")
    torch.set_num_threads(4)
    print("Device", device)
    audio = [speech(cmd) for cmd in COMMANDS]
    proc = LFM2AudioProcessor.from_pretrained(MODEL, revision=REV, device="cpu").eval()
    pairs = [[encode(proc, clip, page) for page in PAGES] for clip in audio]
    for a, b in pairs:
        assert torch.equal(a.audio_in, b.audio_in) and a.audio_in.numel()
        assert not torch.equal(a.text, b.text)
    assert torch.equal(pairs[0][0].text, pairs[1][0].text)
    assert not torch.equal(pairs[0][0].audio_in, pairs[1][0].audio_in)
    print("Input checks passed", [tuple(pair[0].audio_in.shape) for pair in pairs])
    model = load_model(device)
    print("Loaded weights on", next(model.parameters()).device)

    def predict(chat):
        inputs = {k: v.to(device) for k, v in chat.items()}
        ids = []
        for token in model.generate_sequential(**inputs, max_new_tokens=16, text_top_k=1):
            if token.numel() != 1:
                return "<audio output>"
            ids.append(token.item())
        return proc.text.decode(ids, skip_special_tokens=True).strip()

    score = 0
    for i, clip in enumerate(audio):
        print(COMMANDS[i], "ASR", repr(predict(encode(proc, clip))))
        for page, chat in zip(PAGES, pairs[i]):
            expected = f"click({page[i].split()[0]})"
            actual = predict(chat)
            print(page, "expected", expected, "got", repr(actual))
            score += actual == expected
    print("Exact matches", score, "/ 4")


if __name__ == "__main__":
    main()
