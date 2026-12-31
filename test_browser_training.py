"""Two-example integration check with the cached processor, no model inference."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from browser_dataset import ASR_MODEL, ASR_REV, MANIFEST_EXAMPLE_SET
from browser_preprocess import save_split, select_rows, stage_inputs
from browser_runtime import generation_example, parser
from browser_train import parse_args, train


class TrainingTest(unittest.TestCase):
    def test_devices(self):
        cli = parser("test")
        self.assertEqual(cli.parse_args([]).device, "mps")
        self.assertEqual(cli.parse_args(["--device", "cpu"]).device, "cpu")
        self.assertTrue(cli.parse_args(["--modal"]).modal)

    def test_split_selection(self):
        from browser_dataset import OVERFIT_EXAMPLE_SET, write_jsonl

        with MANIFEST_EXAMPLE_SET.open() as f, OVERFIT_EXAMPLE_SET.open() as g:
            example = json.loads(next(f))
            overfit = json.loads(next(g))
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            validation = dict(example, example_id="v", split="val", audio_hash="f" * 64,
                              audio_ref="audio/" + "f" * 64 + ".wav")
            write_jsonl(source / MANIFEST_EXAMPLE_SET.name, [example, validation, {"split": "test"}])
            write_jsonl(source / OVERFIT_EXAMPLE_SET.name, [overfit])
            rows = select_rows(source, "pilot")
            self.assertEqual(set(rows), {"train", "val", "overfit"})
            for row in (example, validation):
                recording = source / row["audio_ref"]
                recording.parent.mkdir(exist_ok=True)
                recording.touch()
            stage_inputs(source, source / "upload", rows)
            self.assertEqual(select_rows(source / "upload", "pilot"), rows)
            write_jsonl(source / OVERFIT_EXAMPLE_SET.name, [dict(overfit, action="goback")])
            with self.assertRaises(ValueError):
                select_rows(source, "pilot")

    def test_training_loop(self):
        from types import SimpleNamespace
        import torch
        from safetensors.torch import load_file

        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

            def forward(self, batch):
                return SimpleNamespace(loss=(self.weight * batch).square().mean())

        args = parse_args(["--device", "cpu", "--steps", "2", "--save-every", "1"])
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            train(args, Toy(), [torch.ones(1)], None, out)
            weights = load_file(out / "step-2/model.safetensors")
            self.assertLess(weights["weight"].item(), 1)
            self.assertTrue((out / "step-1/metrics.json").exists())

    def test_roundtrip(self):
        import torch
        from liquid_audio import LFM2AudioProcessor
        from liquid_audio.data.dataloader import LFM2DataLoader, lfm2_collator
        from liquid_audio.utils import LFMModality

        torch.set_num_threads(2)
        with MANIFEST_EXAMPLE_SET.open() as f:
            rows = [json.loads(next(f)) for _ in range(2)]
        proc = LFM2AudioProcessor.from_pretrained(ASR_MODEL, revision=ASR_REV, device="cpu").eval()
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "train"
            n = save_split(proc, MANIFEST_EXAMPLE_SET.parent, rows, dest)
            ds = LFM2DataLoader(str(dest), context_length=n)
            for original, stored in zip(rows, ds.dataset, strict=True):
                inputs, answer = generation_example(stored, "cpu")
                self.assertEqual(inputs["modality_flag"].shape[1], original["input_positions"])
                self.assertEqual(proc.text.decode(answer, skip_special_tokens=True), original["action"])
                self.assertEqual(inputs["text"][0].tolist() + answer, stored["text"][0])
            batch = lfm2_collator([ds[0], ds[1]])
            text = batch.modality_flag == LFMModality.TEXT
            self.assertFalse(batch.supervision_mask[~text].any())
            labels = batch.text[0, batch.supervision_mask[text]]
            expected = "".join(r["action"] + "<|im_end|>" for r in rows)
            self.assertEqual(proc.text.decode(labels.tolist()), expected)

    def test_eval(self):
        from unittest.mock import Mock, patch
        from browser_runtime import evaluate_actions

        proc = Mock()
        proc.text.decode.side_effect = ["goback", "click|$id=2"]
        rows = [{"example_id": "a"}, {"example_id": "b"}]
        with TemporaryDirectory() as tmp, patch("liquid_audio.LFM2AudioProcessor.from_pretrained") as load, \
                patch("browser_runtime.generation_example", return_value=({}, [1])), \
                patch("browser_runtime.predict", side_effect=["goback", "click|$id=2 "]):
            load.return_value.eval.return_value = proc
            dest = Path(tmp) / "eval.jsonl"
            self.assertEqual(evaluate_actions(Mock(), rows, "cpu", dest), 1)
            self.assertEqual(json.loads(dest.read_text().splitlines()[1])["prediction"], "click|$id=2 ")
            with self.assertRaises(FileExistsError):
                evaluate_actions(Mock(), rows, "cpu", dest)

    def test_text_action_backward(self):
        from types import SimpleNamespace
        import torch
        from torch import nn
        from liquid_audio.data.types import LFM2AudioModelInput
        from liquid_audio.utils import LFMModality
        from browser_train import text_action_loss

        class TinyEncoder(nn.Module):
            def forward(self, wave, lengths):
                return wave[:, :2, ::8], (lengths + 7) // 8

        class TinyBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(8, 4)

            def forward(self, inputs_embeds, use_cache):
                return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))

        t, a = int(LFMModality.TEXT), int(LFMModality.AUDIO_IN)
        batch = LFM2AudioModelInput(
            text=torch.tensor([[1, 2, 3, 4, 0, 1, 5, 6, 7]]),
            audio_in=torch.ones(128, 26), audio_in_lens=torch.tensor([9, 17]),
            audio_out=torch.empty(8, 0, dtype=torch.long),
            modality_flag=torch.tensor([[t, a, a, t, t, t, t], [t, a, a, a, t, t, t]]),
            supervision_mask=torch.tensor([[0, 0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 1, 1]],
                                          dtype=torch.bool))
        model = nn.Module()
        model.lfm = TinyBackbone()
        model.conformer = TinyEncoder()
        model.audio_adapter = nn.Linear(2, 4)
        for device in (["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]):
            with self.subTest(device=device):
                dtype = torch.bfloat16 if device == "mps" else torch.float32
                model.to(device=device, dtype=dtype)
                model.zero_grad()
                loss = text_action_loss(model, batch.to(device))
                loss.backward()
                for param in model.parameters():
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertTrue(param.grad.abs().sum() > 0)
                with torch.no_grad():
                    weights = model.lfm.embed_tokens.weight.float().cpu()
                    audio = model.audio_adapter(torch.ones(2, device=device, dtype=dtype)).float().cpu()
                    first = weights[1] + 2 * audio + weights[2]
                    second = weights[1] + 3 * audio + weights[5]
                    states = torch.stack([first, first + weights[3], second, second + weights[6]])
                    expected = nn.functional.cross_entropy(states @ weights.T, torch.tensor([3, 4, 6, 7]))
                    torch.testing.assert_close(loss.cpu(), expected, rtol=0.02, atol=0.02)
