"""Train LFM2.5-Audio on cached browser actions and save model weights."""
import json
import math
from datetime import datetime, timezone

from browser_runtime import DATA, FORMAT, check_device, evaluate_actions, parser, run_modal


def parse_args(argv=None):
    cli = parser(__doc__)
    cli.add_argument("--split", choices=["overfit", "train"], default="train")
    cli.add_argument("--steps", type=int, help="Default: 50 overfit, 200 pilot, 1000 scale")
    cli.add_argument("--batch-size", type=int, default=1)
    cli.add_argument("--lr", type=float, default=5e-5)
    cli.add_argument("--save-every", type=int, default=0, help="Steps between saves (0: final only)")
    cli.add_argument("--last-layers", type=int, default=0,
                     help="Only tune the final N language blocks to reduce memory (0: full model)")
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args(argv)
    if args.split == "overfit" and args.dataset != "pilot":
        cli.error("Only the pilot has an overfit split")
    if args.steps is None:
        args.steps = 50 if args.split == "overfit" else (200 if args.dataset == "pilot" else 1000)
    if args.steps < 1 or args.batch_size < 1 or args.lr <= 0 or not math.isfinite(args.lr):
        cli.error("Steps, batch size and learning rate must be positive and finite")
    if args.save_every < 0 or args.last_layers < 0:
        cli.error("Save interval and last layers must be nonnegative")
    return args


def load_data(args, root):
    from liquid_audio.data.dataloader import LFM2DataLoader, lfm2_collator
    from torch.utils.data import DataLoader

    cache = root / "preprocessed"
    path = cache / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Run browser_preprocess.py for {args.dataset} on this backend first")
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in dict(FORMAT, dataset=args.dataset).items()):
        raise ValueError("Cache and training configuration differ. Rebuild the cache.")

    def loader(split):
        dataset = LFM2DataLoader(str(cache / split), context_length=meta["lengths"][split])
        if not len(dataset) or len(dataset) != meta["counts"][split]:
            raise ValueError(f"Incomplete {split} cache")
        print(f"Loaded {len(dataset)} {split} examples", flush=True)
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=split != "val",
                          collate_fn=lfm2_collator)

    return loader(args.split), loader("val") if args.split == "train" else None


def load_model(args):
    import torch

    print(f"Loading {FORMAT['model']} at {FORMAT['revision']}", flush=True)
    if args.modal:
        from liquid_audio import LFM2AudioModel
        model = LFM2AudioModel.from_pretrained(FORMAT["model"], revision=FORMAT["revision"],
                                               device=args.device, dtype=torch.bfloat16)
    else:
        from browser_probe import load_model as load_cached
        model = load_cached(args.device)
    if next(model.parameters()).device.type != args.device:
        raise RuntimeError("Unexpected model device")
    if args.last_layers:
        if args.last_layers > len(model.lfm.layers):
            raise ValueError("Requested more layers than the model contains")
        model.requires_grad_(False)
        for layer in model.lfm.layers[-args.last_layers:]:
            layer.requires_grad_(True)
    return model


def action_loss(model, batch, device):
    """LiquidAI's text objective without empty audio-output operations on MPS."""
    batch = batch.to(device)
    if device != "mps":
        return model(batch).loss
    return text_action_loss(model, batch)


def text_action_loss(model, batch):
    import torch
    from liquid_audio.utils import LFMModality

    # The upstream _prefill also embeds and scatters an empty audio_out tensor.
    # Skip that operation as well as the audio decoder and audio loss.
    flags = batch.modality_flag
    text = flags == LFMModality.TEXT
    speech = flags == LFMModality.AUDIO_IN
    if batch.audio_out.numel() or not (text | speech).all() or not speech.any():
        raise ValueError("Browser training requires speech input and text-only output")
    supervised = batch.supervision_mask
    if supervised[:, 0].any() or (supervised & ~text).any() or not supervised.any():
        raise ValueError("Expected a nonempty assistant text target after the prompt")

    tokens = model.lfm.embed_tokens(batch.text[0])
    lengths = batch.audio_in_lens
    clips = batch.audio_in.mT.split(lengths.tolist())
    padded = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True)
    encoded, sizes = model.conformer(padded.mT.to(tokens.dtype), lengths)
    keep = torch.arange(encoded.shape[-1], device=encoded.device)[None, :] < sizes[:, None]
    audio = model.audio_adapter(encoded.mT[keep])
    inputs = tokens.new_empty((*flags.shape, tokens.shape[-1]))
    inputs[text] = tokens
    inputs[speech] = audio

    hidden = model.lfm(inputs_embeds=inputs, use_cache=False).last_hidden_state
    # Each supervised token is predicted by the preceding multimodal position.
    states = hidden[:, :-1][supervised[:, 1:]]
    labels = batch.text[0, supervised[text]]
    logits = torch.nn.functional.linear(states, model.lfm.embed_tokens.weight)
    return torch.nn.functional.cross_entropy(logits.float(), labels)


def validate(model, loader, device):
    import torch

    model.eval()
    total = count = 0
    with torch.no_grad():
        for batch in loader:
            n = int(batch.supervision_mask.sum())
            total += action_loss(model, batch, device).item() * n
            count += n
    return total / count


def save_checkpoint(model, output, stats, commit):
    from safetensors.torch import save_model

    folder = output / f"step-{stats['step']}"
    folder.mkdir()
    save_model(model, str(folder / "model.safetensors"))
    (folder / "metrics.json").write_text(json.dumps(stats, indent=2))
    if commit:
        commit()
    print(f"Saved {folder}", flush=True)


def train(args, model, train_loader, val_loader, output, commit=None):
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Training {sum(p.numel() for p in params):,} parameters for {args.steps} steps", flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1,
                                  fused=args.device == "cuda", foreach=False)
    warmup = min(100, args.steps // 10)

    def schedule(i):
        if i < warmup:
            return (i + 1) / warmup
        return 0.55 + 0.45 * math.cos(math.pi * (i - warmup) / (args.steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    batches = iter(train_loader)
    model.train()
    if args.last_layers:
        model.conformer.eval()
    for step in range(1, args.steps + 1):
        batch = next(batches, None)
        if batch is None:
            batches = iter(train_loader)
            batch = next(batches)
        optimizer.zero_grad(set_to_none=True)
        loss = action_loss(model, batch, args.device)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Nonfinite loss at step {step}")
        loss.backward()
        stats = dict(step=step, loss=loss.item(), lr=scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()
        save = step == args.steps or (args.save_every and step % args.save_every == 0)
        if save and val_loader is not None:
            stats["val_loss"] = validate(model, val_loader, args.device)
            model.train()
            if args.last_layers:
                model.conformer.eval()
        if save or step == 1 or step % 10 == 0:
            print(json.dumps(stats), flush=True)
        if save:
            save_checkpoint(model, output, stats, commit)


def run(args, root, commit=None):
    import torch

    check_device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    train_loader, val_loader = load_data(args, root)
    model = load_model(args)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / "checkpoints" / f"{args.split}-{run_id}"
    output.mkdir(parents=True)
    (output / "run.json").write_text(json.dumps(dict(FORMAT, **vars(args)), indent=2))
    train(args, model, train_loader, val_loader, output, commit)
    if args.split == "overfit":
        evaluate_actions(model, train_loader.dataset.dataset, args.device, output / "overfit.jsonl")
        if commit:
            commit()


def main():
    args = parse_args()
    if args.modal:
        run_modal(args)
    else:
        run(args, DATA / args.dataset)


if __name__ == "__main__":
    main()
