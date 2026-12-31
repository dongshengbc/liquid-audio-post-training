# Milestone two — On-device browser voice control

Can post-training improve how often LFM2.5-Audio-1.5B selects the right action and target on unfamiliar pages? One local model consumes speech and visible page text. Playwright supplies the page state. No second model interprets commands.

## Phase 1 — Verify local inputs

Run the [offline probe](browser_probe.py) from this repository on macOS with the cookbook environment and cached base model.

```sh
../cookbook/examples/voice-assistant/.venv/bin/python -u browser_probe.py
```

The default `--device auto` uses Apple’s Metal GPU (MPS) when available and CPU otherwise. Use `--device mps` to require GPU inference or `--device cpu` for a CPU comparison. Speech preprocessing stays on CPU.

Use macOS Samantha to synthesize two commands once each. Check each with an audio-only transcription control. In the mixed turn, supply visible products in order, then the audio. Keep the spoken ordinal out of the text. Decode greedily for up to 16 tokens.

| Spoken command | Laptop 1, Phone 2 | Phone 2, Laptop 1 |
| --- | --- | --- |
| Click the first product | click(1) | click(2) |
| Click the second product | click(2) | click(1) |

Proceed to dataset design if the processor preserves both inputs and local generation completes. Score exact responses separately. A fixed target or a model using just one input can get two of four right. Four correct answers would demonstrate this example only. Keep these development cases out of the benchmark.

### Phase 1 follow-up — How do we control a browser programmatically?

Run `uv run browser_controller.py` with Google Chrome installed. The [Python Playwright test](browser_controller.py) runs headlessly on a disposable local product page. Use scripted reference actions to test browser control independently of model accuracy. Keep model predictions offline.

1. Open a fresh browser context. Render Laptop and Phone as buttons in a single column so page order matches visual order.
2. Read the visible buttons in order. Give each a temporary ID and keep a map from ID to Playwright locator. Expose the heading, ordered IDs, roles and labels as text for future model input. Keep locators private to the browser controller.
3. Parse a scripted action such as `click|$id=2`. Accept only a known action and an ID from the current snapshot. Reject malformed input, stale snapshots and targets that are missing, ambiguous, hidden or disabled.
4. Resolve the ID and call `locator.click()`. Verify the selected product by its detail heading, then capture a fresh snapshot for the next command.

**Pass criteria.** With Laptop (1) above Phone (2), clicking the second product opens Phone. Reverse the order while keeping product IDs fixed for this test. The second product should now open Laptop via `click|$id=1`. A stale or unknown ID must leave the page unchanged. Reuse the verified page representation in Phase 2.

## Phase 2 — Build a browser dataset

See [DATASET.md](DATASET.md) for the goal and design. Start with a **2,048-token context budget per example** across preprocessing, training and evaluation. Count the system prompt, chat formatting, page description, audio embedding positions and assistant action together. Measure the encoded length with the model processor and reserve room for the action during inference.

Start with local product lists of 2–3 visible, uniquely named items. Capture visible roles, labels, order and temporary IDs. Randomize IDs independently of position and vary order. Pair identical speech with reordered pages and identical pages with different speech. Include ordinal and named clicks plus `goback` to return from a detail view to the product list, so trajectories can chain `click` → `goback` → `click`. See [DATASET.md](DATASET.md) for the pilot assumptions, frozen formats, and pass gates; absent/ambiguous targets, `no_action`, and `focus` are deferred.

Split by page template before generating variants. Keep recordings and their variants within one split. Reserve unfamiliar templates and speakers for the final test. Check that every reference target is visible and unique, and keep audio outside Git.

## Phase 3 — Establish the browser baseline

Freeze the input format, output grammar, decoding settings and scorer on development data. Save base-model predictions offline. Report joint action and target accuracy, invalid outputs, no-action accuracy and the fraction of paired cases where both predictions are correct. Compare against a fixed-position rule. Keep the final test results sealed until model selection is complete.

## Phase 4 — Post-train and compare

Adapt the LiquidAI recipe to preserve page text and speech in training and compute loss on assistant actions. First overfit a tiny development batch to check the data path. Select checkpoints on validation data. Compare original and trained models on identical held-out inputs at matched precision. Report counts, percentage-point changes and failures by command type. Record revisions, configuration, runtime and cost.

## Phase 5 — Test the local interaction loop

Keep benchmark scoring offline. For a separate interactive trial, use disposable local pages and an allowlist of actions. Reject stale IDs, malformed outputs and unavailable targets. Refresh the page description after each action. Never run model-generated code.

Compare both models on the same tasks. Define success by the final page state within a fixed turn budget. Report completion rate, turns per task and median and p95 time from end of speech to visible response on the same device. Record cold starts separately.

### Live demo plan

1. Start `python browser_demo.py` in the voice-assistant environment. Load
   step 50 on MPS once, bind to loopback and open Chrome. Allow an explicit
   CPU or original-model run for comparison.
2. Show a disposable product page next to a voice panel. Keep product order,
   IDs and the selected catalog independently adjustable. Show the exact
   model snapshot, including the IDs, in the panel.
3. Hold the microphone or Space to record. On release, send mono 16 kHz
   samples and the current snapshot to the local Python server. Keep audio
   in memory. Use the pilot prompt and greedy decoder without transcription.
4. Validate the command against the captured page and highlight the proposed
   target. Reject invalid commands and changed or unavailable targets.
   Confirmation alone changes the simulated page. Rejection leaves it alone.
   Keep real device controls and external navigation outside the demo.
5. Record the action, target, decision, inference time and release-to-preview
   latency in session history. Test an ordinal click, back, then a named click.
   Repeat after rearranging IDs and products and on a new catalog. Use fake
   audio and scripted predictions to test the UI separately from model quality.
