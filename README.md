# Liquid Audio post-training

## Milestone two — On-device voice control for web browsers

Can post-training teach Liquid AI’s LFM2.5-Audio-1.5B to turn speech into browser actions using the page currently on screen? The model will run locally and interpret commands without a separate language model.

### How it would work

Playwright describes the visible controls in text, including their labels, order and target IDs. When someone says “Click the second product,” the model receives that audio and the page description. It returns a click action with the second product’s ID. In the interactive prototype, Playwright checks that the target still exists, clicks it and reads the updated page for the next instruction.

### How we’ll measure success

Compare the original model and a browser-trained version on the same recordings and unfamiliar pages. Hold out entire page templates from training.

- **Action and target accuracy** — How often does the model choose both the correct action and the correct element? Score saved predictions offline.
- **Task completion** — How often can users reach the intended final page state in a controlled browser test?
- **Response time** — How long does it take from the end of speech to the visible browser response?

See the [five-phase plan](PLAN.md) and [project progress](PROGRESS.md) for the first experiment.

### Live voice demo

From the repository root, use the voice-assistant environment with the cached
base processor and downloaded step-50 checkpoint.

```sh
source ../cookbook/examples/voice-assistant/.venv/bin/activate
python browser_demo.py
```

Chrome opens a disposable product page at `http://127.0.0.1:8765/` once
the model is ready. If the checkpoint is missing, run
`python scratch/download_step50.py` with your authenticated Modal client first.

1. Select **Enable microphone** and allow access in Chrome and macOS.
2. Hold **Space** or the microphone button. When it turns red, say
   “Click the second product.” Release to preview the action.
3. Check the highlighted product. **Confirm** opens the local detail view.
   **Reject** leaves the page unchanged. Try “Go back” from the detail view.
4. Shuffle products, reassign IDs, or switch catalogs and repeat. The snapshot
   shows what the model sees. The microphone stops automatically after eight
   seconds. Close the tab and press Ctrl+C in the terminal when finished.

The server binds only to loopback and keeps recordings in memory. Session
history lives in the tab. Model time includes input encoding and generation.
Release-to-preview time also includes finalizing and transferring audio, measured
before painting the highlight. Hover over the device status to see cold start time.

Use `--base` for the original model, `--device cpu` for CPU, `--port 8766`
to use another port or `--no-open` to open the printed address yourself.

### Browser file guide

| File | Purpose |
| --- | --- |
| [browser_demo.py](browser_demo.py) and [browser_demo.html](browser_demo.html) | Serve the local voice interface and preview validated actions for manual confirmation. |
| [test_browser_demo.py](test_browser_demo.py) | Checks the demo in Chrome with generated audio and scripted predictions. |
| [browser_probe.py](browser_probe.py) | Checks whether the base model receives both speech and page text. This standalone experiment uses the original `click(2)` prompt. It also provides the shared model loader. |
| [browser_controller.py](browser_controller.py) | Uses Playwright to capture a local page, validate scripted actions and replay them in Chrome. Run `uv run browser_controller.py --demo` to watch the demo. |
| [browser_actions.py](browser_actions.py) | Formats and parses pilot actions such as `click\|$id=2` and `goback`. |
| [browser_dataset.py](browser_dataset.py) | Builds examples, optionally synthesizes speech, and verifies reference actions with the controller. |
| [dataset_viewer.html](dataset_viewer.html) | Lets you inspect snapshots, listen to recordings and review expected actions. |
| [browser_baseline.py](browser_baseline.py) | Runs the base model on training and validation examples and saves predictions to JSONL. |
| [browser_score.py](browser_score.py) | Scores saved predictions offline and compares them with simple rules. |
| [browser_preprocess.py](browser_preprocess.py) | Converts verified snapshots, speech and reference actions to reusable Arrow datasets. |
| [browser_train.py](browser_train.py) | Fine-tunes the model, saves checkpoints and checks exact actions after an overfit run. |
| [browser_holdout.py](browser_holdout.py) | Compares the frozen pilot step-50 checkpoint with the base model on the final 144 test examples. Saves predictions and scores in `data/pilot/holdout/`. |
| [browser_eval.py](browser_eval.py) | Evaluates saved local weights on cached development examples without training. |
| [browser_runtime.py](browser_runtime.py) | Shares device selection, Modal setup and greedy decoding across scripts. |
| [test_browser_training.py](test_browser_training.py) | Checks split selection, supervised tokens, training and checkpoint writes with small fixtures. |
| [test_browser_score.py](test_browser_score.py) | Tests action syntax, target selection and paired-example scoring. Run `python3 -m unittest test_browser_score`. |

For a new pilot, build and verify the [dataset](DATASET.md), run the baseline, then score its predictions. Only scripted reference actions go to the controller. Model predictions stay offline.

### Browser fine-tuning

Run from the repository root with the cookbook voice-assistant environment activated.
The verified manifest and its WAVs must be present. Start with the six training
examples in the overfit set. The default local device is MPS. Use `--device cpu`
on both commands for CPU. Missing MPS support stops the run.

```sh
source ../cookbook/examples/voice-assistant/.venv/bin/activate
python browser_preprocess.py --dataset pilot
python browser_train.py --dataset pilot --split overfit
```

Preprocessing writes Arrow datasets under `data/pilot/preprocessed/{overfit,train,val}/`.
Each row uses the baseline prompt, snapshot and speech. Only the assistant action
and end token contribute to loss. The test split is excluded. Reuse the cache
for subsequent runs. If inputs change, move the old cache aside before rebuilding.

Training defaults to full fine-tuning with batch size 1 and learning rate 0.00005.
This can exceed Mac memory. Add `--last-layers 2` to tune just the last two
language blocks or use Modal for full training. The overfit run defaults to 50
steps and prints expected and generated actions offline. Check for **6/6**
before starting the pilot. This checks memorization only.

```sh
python browser_train.py --dataset pilot --split train --steps 200 --batch-size 1 --lr 5e-5 --save-every 50
```

The training split uses the existing validation set at every save. Runs write
settings, step metrics and model weights under `data/pilot/checkpoints/<run>/`.
Overfit runs also write `overfit.jsonl`. By default only the final weights are
saved. Checkpoints omit optimizer state and each run starts from the base model.

#### Evaluate a saved checkpoint

Pass a step directory with its original parent `run.json` and matching local
preprocessed cache. For example, after the 50-step overfit run, replace
`<run>` with the run folder name.

```sh
python browser_eval.py --checkpoint data/pilot/checkpoints/<run>/step-50
```

The default is MPS and the overfit split for overfit runs, validation otherwise.
Use `--device cpu` or select `--split train`, `--split val` or `--split overfit`.
Each run writes a fresh timestamped JSONL file inside the step directory.
Predictions are scored offline and flushed individually.

#### Modal GPU

With the Modal client installed and authenticated, run both stages remotely.
The preprocessing command uploads only development rows and referenced WAVs.
The scripts forward `HF_TOKEN` through a Modal secret if set in the environment.
GPU time and storage may incur charges.

```sh
python browser_preprocess.py --dataset pilot --modal
python browser_train.py --dataset pilot --split overfit --modal
```

The A100 worker mounts the persistent `browser-voice-data` volume at `/data`.
Its cache and checkpoints live under `/data/pilot/`, separate from local files.
Use `--modal` again for subsequent training runs.

For scale data, `browser_dataset.py build --audio` writes to `data/scale/`.
Use `uv run browser_dataset.py verify --scale` and then pass `--dataset scale`
to both preprocessing and training. Scale uses train and validation only and
defaults to 1,000 training steps. The overfit split is pilot-only.

## Milestone one — Home automation (complete)

Milestone one tested how LiquidAI LFM2.5-Audio-1.5B converts spoken home automation commands into function calls with the correct arguments.

This milestone followed [LiquidAI’s voice assistant recipe](https://github.com/Liquid4All/cookbook/tree/main/examples/voice-assistant). It uses OHF-Voice audio paired with Home Assistant function calls.

The recipe evaluates the base model, preprocesses data and fine-tunes the model, then quantizes and publishes the result. It finishes with evaluation and an interactive voice test.
