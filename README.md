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

### Browser file guide

| File | Purpose |
| --- | --- |
| [browser_probe.py](browser_probe.py) | Checks whether the base model receives both speech and page text. This standalone experiment uses the original `click(2)` prompt. It also provides the shared model loader. |
| [browser_controller.py](browser_controller.py) | Uses Playwright to capture a local page, validate scripted actions and replay them in Chrome. Run `uv run browser_controller.py --demo` to watch the demo. |
| [browser_actions.py](browser_actions.py) | Formats and parses pilot actions such as `click\|$id=2` and `goback`. |
| [browser_dataset.py](browser_dataset.py) | Builds examples, optionally synthesizes speech, and verifies reference actions with the controller. |
| [dataset_viewer.html](dataset_viewer.html) | Lets you inspect snapshots, listen to recordings and review expected actions. |
| [browser_baseline.py](browser_baseline.py) | Runs the base model on training and validation examples and saves predictions to JSONL. |
| [browser_score.py](browser_score.py) | Scores saved predictions offline and compares them with simple rules. |
| [test_browser_score.py](test_browser_score.py) | Tests action syntax, target selection and paired-example scoring. Run `python3 -m unittest test_browser_score`. |

For a new pilot, build and verify the [dataset](DATASET.md), run the baseline, then score its predictions. Only scripted reference actions go to the controller. Model predictions stay offline.

## Milestone one — Home automation (complete)

Milestone one tested how LiquidAI LFM2.5-Audio-1.5B converts spoken home automation commands into function calls with the correct arguments.

This milestone followed [LiquidAI’s voice assistant recipe](https://github.com/Liquid4All/cookbook/tree/main/examples/voice-assistant). It uses OHF-Voice audio paired with Home Assistant function calls.

The recipe evaluates the base model, preprocesses data and fine-tunes the model, then quantizes and publishes the result. It finishes with evaluation and an interactive voice test.
