# Project handoff

## Milestone two — On-device browser voice control

### Phase 1 complete — Local mixed-input inference

The [probe](browser_probe.py) ran locally against the original model. Both audio-only controls transcribed the intended command correctly with a trailing period. The processor preserved the exact page text. Reordering products changed the text tokens while holding audio features constant. Switching the spoken ordinal kept text tokens identical and changed the audio features (128 × 144 and 128 × 154).

| Spoken ordinal | Screen order | Expected | Raw decoded response |
| --- | --- | --- | --- |
| First | Laptop 1, Phone 2 | `click(1)` | `1 Laptop` |
| First | Phone 2, Laptop 1 | `click(2)` | `Click the first product.` |
| Second | Laptop 1, Phone 2 | `click(2)` | `Click the second product.` |
| Second | Phone 2, Laptop 1 | `click(1)` | `Click the second product.` |

**0/4 exact actions** under one prompt. The first response names the correct item but fails the action grammar. The model can receive both inputs locally. Reliable target selection remains unproven. These four synthetic development cases do not estimate performance on unseen pages. No browser actions were executed.

- Cookbook HEAD `347ed1444ca5f02cf3ed7f0997eeb71cdf7bce3c`. Base `LiquidAI/LFM2.5-Audio-1.5B` revision `95d7e5a0ca706151aa7b7989275a902007a04cbe`.
- Adapted the cookbook PyTorch smoke test to use the original weights, a custom system instruction, hand-written page descriptions and temporary macOS Samantha speech. Bypassed the [ASR server limitation](../cookbook/examples/voice-assistant/configs/baseline.yaml). Stopped the initial MPS load under memory pressure. CPU BF16 with memory-mapped weights completed successfully. See the [plan](PLAN.md) for reproduction and scoring.

### Phase 1 follow-up — Apple GPU inference

Verified PyTorch 2.11.0 BF16 inference on `mps:0` and CPU with the same cookbook and base revisions above. The probe now prefers MPS when available. It loads memory-mapped weights on CPU and rebuilds the Conformer positional cache left uninitialized by empty-weight construction before moving the model. Treat the earlier table as historical.

Both runs passed input checks, transcribed both controls correctly and scored 0/4 exact actions. In table order, MPS returned `1 Laptop`, `Click the first product.`, `click(ID)` and `Click the second product.`. CPU returned `Click the first product.` for the first case and matched MPS on the other three. Each run synthesized speech separately. The cause of the difference and comparative speed remain unverified.

### Phase 1 timing comparison

On Apple M2, median warm response time was 0.552 s on MPS and 31.951 s on CPU across four short requests. See the [CPU and MPS benchmark](PERFORMANCE.md) for cold starts, individual timings and limitations.

### Phase 1 follow-up complete — Programmatic browser control

Ran `uv run browser_controller.py` with Playwright 1.66.1 and headless Chrome in a fresh offline context. The [script](browser_controller.py) runs a three-step trajectory in both page orders: click the second product, `goback()` to the product list, then click the first product. `click(2)` opened Phone details and `goback()` restored the list; `click(1)` then opened Laptop details. Reversed order produced `click(1)` → Laptop → `goback()` → `click(2)` → Phone. Every refreshed detail snapshot contained only the expected heading, and `goback()` restored the exact prior list snapshot and order.

Verified the scripted demo in headless Chrome by calling `run(page, demo=True)`; `uv run browser_controller.py --demo` shows it in visible Chrome with **Replay demo ↻**.

All 15 rejection checks preserved the page. They cover an unknown ID, malformed `click`/`goback` actions, `goback()` with no history, stale snapshots, a changed page before both action types, a missing or duplicate target, and hidden/disabled targets. The fixture now serves list and detail pages from a local offline origin so real browser history powers `goback()`. Only scripted actions ran. The fixture uses explicit IDs and single-column DOM order. How to assign temporary IDs and determine visual order on unfamiliar layouts remains open.

### Phase 2 pilot dataset complete

Built the pilot specified in [DATASET.md](DATASET.md) with [pilot.py](pilot.py)
(`build` in the cookbook venv, `verify` via `uv run`) and a parameterized
`Fixture` in [browser_controller.py](browser_controller.py) that preserves the demo and all 15
rejection checks. Added [.gitignore](.gitignore) so recordings stay out of Git.

| Metric | Result |
| --- | --- |
| Turns / groups / episodes | 340 / 108 / 180 |
| Split turns (train / val / test) | 170 / 26 / 144 |
| Command types (ordinal / named / goback) | 138 / 122 / 80 |
| Contrast edges (trajectory / reorder / reid / swap speech) | 240 / 48 / 32 / 20 |
| Templates and order × ID coverage | `T1` 4, `T2` 36, `T3` 4, `T4` 36 (complete) |
| Reference-action verification | 340/340 (100%), DOM snapshots byte-equal |
| ASR sanity (`"Perform ASR."`, base `95d7e5a0…`) | 21/21 recordings (0% quarantine) |
| Token positions + 16 decode cap | max 94 ≤ 2048 (no truncation) |
| Trivial baselines (train / val / test) | always-first 65.3 / 65.4 / 65.3%; always-ID-1 25.9 / 38.5 / 23.6%; always-goback 23.5 / 15.4 / 25.0% |

Manifest, group declarations, report, and 12-record human ASR audit sample are
in `data/pilot/`; 21 canonical float32 WAVs are in the gitignored
`data/pilot/audio/`. Speaker sets are `Samantha`/`Tessa` (train), `Daniel`
(val), `Moira` (test); `template_id`, `speaker_id`, `audio_hash`, and canonical
snapshot text are disjoint across splits, with balanced phrasing coverage and
no contradictory labels. All Playwright actions were scripted reference
actions; no model predictions were run or executed.

Deviations from the [DATASET.md](DATASET.md) staging hint, documented there:
four templates instead of 2–3 so train ≥2 plus held-out val and test all hold;
`order_sensitive` for ordinal Reorder (fixed non-positional ID→name map);
`expected_relation`, `subset`, and `input_positions` added to records. Every
voice/transcript pair used was calibrated against base ASR beforehand; the
human listening audit of `data/pilot/asr_audit_sample.jsonl` remains open.

### Next step

Phase 3: freeze the offline scorer, run base-model predictions on the pilot
train/val/test records and the 12-turn smoke test, and report joint action and
target accuracy, invalid outputs, balanced contrast-edge scores, and the
trivial-baseline comparison. Keep the four Phase 1 probe cases out of the
benchmark. Then run the Phase 4 overfit check on `data/pilot/overfit_example_set.jsonl`.

## Milestone one — Home automation complete

### Step 1 complete

Verified the [baseline report](../cookbook/examples/voice-assistant/evals/baseline_20261227_223539/report.md) against the individual records in the adjacent `results.json`. On 397 examples from the `Paulescu/OHF-Voice-audio-20260504` test split, format compliance, function-name accuracy and argument accuracy were each **0/397 (0.0%)**.

The base model was asked to transcribe speech. For example, it returned “Broadcast that dinner is ready.” as plain text. This establishes the function-call floor for ASR mode. It does not measure transcription accuracy or test a custom function-calling prompt.

### Run details

- Cookbook HEAD at verification was `561420ded663b8a383f82a3e15c38e2315c212b8`. The output does not establish the exact run commit.
- From `examples/voice-assistant`, the recorded command was `uv run python scripts/eval.py --config configs/baseline.yaml`.
- Saved settings match the recipe configuration. No deviations identified. Model `LiquidAI/LFM2.5-Audio-1.5B-GGUF` (F16), prompt `Perform ASR.`, 10 samples requested per function, 64 new tokens maximum, temperature 0.

### Step 2 preprocessing complete

The Modal preprocessing run took about 7 minutes and cost approximately $0.33, as reported by the user.

Verified the manifest on Modal volume `ohf-voice-data` under `/train`. All 17 listed Arrow shards are present and nonempty, totaling 8,274,021,176 bytes. This checks file presence and size only. The cookbook handoff reports 52,536 training examples. The skipped count remains unknown.

Cookbook HEAD at verification was `561420ded663b8a383f82a3e15c38e2315c212b8`. Local preprocessing and training scripts omit the named Modal secret `huggingface-secret` and pass the local `HF_TOKEN` through Modal instead. The token is present locally. The lockfile also has local changes. Exact run revision and dependency versions remain unconfirmed.

### First fine-tuning and evaluation cycle complete

On 2026-12-28, the user reported completing the first end-to-end cycle. The [local Q8_0 evaluation](../cookbook/examples/voice-assistant/evals/local-q8_20261228_150405/report.md) used `LFM2.5-Audio-1.5B-OHF-Voice-Q8_0.gguf`. Recounting the saved predictions confirmed the report. Both evaluations used the same 397 test rows, including repeated IDs (395 distinct IDs), with matching reference calls and the same ASR prompt.

| Metric | Base F16 | Fine-tuned Q8_0 |
| --- | ---: | ---: |
| Parseable calls | 0/397 | 397/397 (100.0%) |
| Correct function name | 0/397 | 394/397 (99.2%) |
| Correct arguments | 0/397 | 358/397 (90.2%) |

Cookbook HEAD at verification was `05ea54404998efaabb1f8129b76a145511a06f52`. The local `configs/local-q8.yaml` and modified `scripts/_server.py` support evaluating a local GGUF file. The [cookbook handoff](../cookbook/examples/voice-assistant/PROGRESS.md) records 1,000 steps in 17m 27s. The exact training revision and cost remain unverified.

### Error analysis complete

Matched all 39 [manual reviews](../cookbook/examples/voice-assistant/evals/local-q8_20261228_150405/review.json) to the failed evaluation rows by row number and ID. All 39 IDs were distinct.

- **21 acceptable differences** included 10 capitalization differences, 8 changes to nonessential words and 3 spelling variants.
- **18 incorrect calls** included 5 transcription errors, 5 wrong argument keys, 3 incorrect values, 3 wrong functions and 2 missing arguments.

Exact match remains **358/397 (90.2%)**. Counting the 21 manually accepted differences gives **379/397 (95.5%)**. Only exact-match failures received manual review.

### Phase 2 follow-up — Dataset browsing and format

Inspected the cached Paulescu/OHF-Voice-audio-20260504 schema, one raw test
record and cookbook 347ed1444ca5f02cf3ed7f0997eeb71cdf7bce3c. Added a local
chat adapter and HTML viewer (see DATASET.md). Checked one prepared row and
one manifest row in headless Chrome, including search, file selection and
WAV metadata. The prepared sample had no recording and the manifest sample
had WAV bytes. No dataset files were rewritten or model runs performed.

Restored snapshot text before audio in encode_pilot. Next, recheck token
budgets with the corrected encoder before relying on prior counts. Confirm
the adapter with the cookbook mapper and resolve scale output paths before
building scale data.

### Pilot rebuild — 2026-12-31

User completed verification and browsed samples in HTML. The new report
confirms 340/340 verified turns (170 train, 26 validation, 144 test),
21 retained recordings, zero quarantined, and at most 95 positions including
decode allowance. All four split isolation checks passed. The separate
listening audit is unconfirmed.

Next, freeze the Phase 3 offline scorer and run the base model on train
and validation examples. Reserve test turns, including those in the smoke
subset, for final evaluation.

### Phase 3 — Development scorer ready

[Offline scorer](browser_score.py) uses exact pilot-1 outputs without trimming.
Invalid predictions fail action and joint accuracy. Each state permits one
action type, so action accuracy equals the valid fraction. Target accuracy
covers all list turns. No-action is N/A. Score all unordered pairs within
each non-trajectory group, weighting pairs equally. Compare reference ID
equality with prediction equality, requiring two valid predictions. Report
both-correct separately and require all three exact turns per trajectory.

Verified the two-example synthetic contrast test with
`python3 -m unittest test_browser_score`. The [runner](browser_baseline.py)
passed syntax compilation only. The user completed inference and scoring. No test predictions generated.

Original commands with updated paths. The runner requires a new output filename for reruns.

```sh
../cookbook/examples/voice-assistant/.venv/bin/python browser_baseline.py data/baseline/base.jsonl
python3 browser_score.py data/baseline/base.jsonl > data/baseline/base_report.json
```

The baseline runner already defaulted to MPS. It now checks availability
and model placement and prints the inference device at startup. Audio
preprocessing stays on CPU. Syntax compilation passed without inference.
The existing base.jsonl has 196 lines and its first entry reports MPS.
The report shows 196 invalid outputs across train and validation. Next, overfit a tiny training batch to check the training pipeline.

Refactored browser_baseline.py into loading, input preparation, prediction
and reporting functions. Syntax compilation and a two-row mock run passed.
The scorer read both raw predictions unchanged, including a trailing newline.
Actual inference after refactoring remains untested. For a rerun, use a fresh
output path to preserve the original baseline.

### Pilot grammar update

The generator, scorer and scripted fixture now share [browser_actions.py](browser_actions.py).
Prompt and grammar versions are `pilot-2`. Use `click|$id=2` and `goback`.
The schema and speaker assignment seed are unchanged. Earlier results and the
standalone Phase 1 probe use the original parenthesized format.

Three unit tests passed for strict parsing, detail actions and contrast scoring.
Syntax checks passed. The previous pilot data was removed before this change.
The new token counts, fixture replay and baseline accuracy remain unverified.
Next, rebuild and verify the pilot, then rerun the development baseline.

```sh
../cookbook/examples/voice-assistant/.venv/bin/python -u browser_dataset.py build --pilot --audio
uv run browser_dataset.py verify
mkdir -p data/baseline
../cookbook/examples/voice-assistant/.venv/bin/python browser_baseline.py data/baseline/base.jsonl
python3 browser_score.py data/baseline/base.jsonl > data/baseline/base_report.json
```

### Browser script names and documentation

Updated imports and commands for [browser_probe.py](browser_probe.py) and
[browser_controller.py](browser_controller.py). The [README file guide](README.md#browser-file-guide)
explains the scripts and the offline evaluation workflow. All browser modules
compiled, three unit tests passed, and baseline and controller help commands
loaded successfully. Full pilot verification remains pending after the rebuild.

### Pilot filenames

Renamed all seven pilot artifacts in place and updated build, verify, browse,
baseline and scoring paths. The scorer and baseline share the generator's
`manifest_example_set.jsonl` path. Confirmed all seven files exist and three
unit tests pass. Generation was not rerun. Next, run the development baseline
against the renamed manifest.

### Phase 3 complete — Pipe-delimited pilot baseline

The [report](data/pilot/baseline/baseline_report.json) covers 196 saved
[predictions](data/pilot/baseline/baseline_result.jsonl). All outputs were
invalid under the pilot-2 grammar. Joint accuracy was 0/170 on train and
0/26 on validation. Target selection remains unproven. Test data stayed
out of scoring.

Cookbook HEAD at review was `347ed1444ca5f02cf3ed7f0997eeb71cdf7bce3c`.
The local runner uses snapshot text and recorded speech with a browser
prompt and offline scoring. Next, overfit the six training examples in
`data/pilot/overfit_example_set.jsonl` to check the Phase 4 training pipeline.

### Phase 4 — Preprocessing and training implemented

Added local MPS (default), explicit CPU and Modal A100 paths for both stages.
[Run instructions](README.md#browser-fine-tuning) cover cache reuse, memory
options and checkpoints. Separated scale build and verification paths from
the pilot. No dataset regeneration was performed.

Compared with cookbook `347ed1444ca5f02cf3ed7f0997eeb71cdf7bce3c` and
liquid-audio 1.2.0, the browser pipeline uses the baseline ChatState prefix
instead of the OHF mapper and supervises the action and stop token. It uses
the LiquidAI Arrow layout, loader, collator and model loss with a single-device
AdamW loop, explicit validation split and weights-only saves. The optional
last-layer mode freezes the rest of the model. Modal uses browser-voice-data.

Two real CPU examples round-tripped through the cached processor, Arrow and
LiquidAI loader. Their masks and answer-free generation prefixes passed.
A toy parameter updated and two checkpoints were saved in temporary storage.
Split selection and local Modal job definitions were checked without launching
remote jobs. No actual LFM training or MPS/Modal execution was tested.
Next, preprocess the pilot and check whether overfit generation gets 6/6.

### MPS backward pass

The pilot cache metadata confirms 170 train, 26 validation and 6 overfit
examples. The first full-model MPS run failed at loss.backward() with an
empty placeholder tensor. LiquidAI 1.2.0 processes zero-length audio output
even for text targets. The MPS training and validation path now skips that
branch, preserving the speech encoder, adapter, shifted assistant labels and
tied text projection. Cross-entropy runs in float32. CPU and CUDA retain the
upstream loss. The cache format is unchanged.

A synthetic two-example backward test passed on CPU and MPS (BF16), including
unequal speech lengths, padding and gradients through the text embedding and
audio adapter. The toy optimizer and checkpoint test passed. The exact failing
kernel is unconfirmed. Next, retry the full overfit command on MPS.

### Standalone checkpoint evaluation

The user completed 50 MPS steps with the last two blocks trainable after
full AdamW exceeded available MPS memory. The saved step-50 metrics show
loss 0.000798. Evaluation was interrupted before writing any predictions.
Checked the checkpoint header against the pinned base weights (931 matching
tensor names and shapes) and confirmed the cache resolves to six overfit rows.
Nine tests passed including mocked exact scoring and output protection.
Actual checkpoint inference remains pending. Run from the cookbook environment:

```sh
python browser_eval.py --checkpoint data/pilot/checkpoints/overfit-20261231T163239489833Z/step-50
```

### Phase 4 overfit check passed

The user reloaded step 50 of overfit-20261231T163239489833Z on MPS.
All six printed predictions matched exactly (four clicks and two back
actions). The saved evaluation has six rows. Standalone evaluation took
45 seconds. The training command took 9m 12s including the interrupted
initial evaluation. Cookbook HEAD at review remained
`347ed1444ca5f02cf3ed7f0997eeb71cdf7bce3c`. Only the final two language
blocks were trained. Generalization remains unknown.

Next, train from the original base on 170 examples and select checkpoints
on the 26 validation examples. Compare with always-first (17/26) and keep
the 144 test examples sealed.

### Modal pilot preprocessing complete

Ran `browser_preprocess.py --dataset pilot --modal` on 2026-12-31
(app `ap-e0gihiEBspbCOd5Q8TXvc7`, A100-80GB, cookbook HEAD
`347ed1444ca5f02cf3ed7f0997eeb71cdf7bce3c`). Used the Phase 4 browser
prefix and masking changes above. Verified persistent volume
`browser-voice-data` at `/pilot/preprocessed`. Remote metadata matched
local counts and maximum lengths for train (170, 89), val (26, 82)
and overfit (6, 84). Each split has one nonempty Arrow shard referenced
by state.json. Tensor equality and cost were not checked. Test data stayed
local. Next, train the pilot on Modal using the existing cache.

### Modal pilot training verified

Run train-20261231T164951350965Z completed 200 steps on CUDA with batch 8,
peak LR 5e-5, seed 42 and no layer freezing. Modal app
ap-9luD1YYTlTT98YpfCpaEUd stopped normally after 6m 07s of app time.
Cookbook HEAD at review was 347ed1444ca5f02cf3ed7f0997eeb71cdf7bce3c.
The Phase 4 recipe deviations above apply. Cost unknown.

Validation losses for steps 50, 100, 150 and 200 were 0.00013420,
0.00144152, 0.00013911 and 0.00791233. Step 50 wins by validation loss.
All four weights files on browser-voice-data matched their header lengths
(2,907,152,864 bytes each). Modal saves tied depth embedding weights as
aliases. The local strict loader needs to restore those aliases before
evaluating step 50 on the 26 validation examples. Exact accuracy remains
unknown. Keep test inputs sealed.

Updated the local loader to restore Modal's tied depth embedding aliases
before strict loading. Synthetic aliased and ordinary tensor files passed.
Step-50 inference on validation remains pending.

Downloaded step 50 with [scratch/download_step50.py](scratch/download_step50.py).
Verified the local 2,907,152,864-byte file header (923 tensors and 8 aliases),
run metadata and step metrics. Weights are Git-ignored. Next, run validation
with `python browser_eval.py --checkpoint data/pilot/checkpoints/train-20261231T164951350965Z/step-50 --split val`.

### Phase 4 pilot held-out comparison complete

Confirmed 26/26 exact validation predictions and froze step 50 by SHA-256
before test inference. [Selection](data/pilot/holdout/selection.json) and
[report](data/pilot/holdout/report.json) record the comparison. Cookbook HEAD
347ed1444ca5f02cf3ed7f0997eeb71cdf7bce3c. Used the custom pilot-2 snapshot
and speech prompt, greedy 16-token cap, BF16 MPS, CPU feature extraction
and identical verified inputs for both models. No browser actions executed.

Step 50 scored 144/144 versus 0/144 base and 94/144 always-first, gains of
100 and 34.7 percentage points. Exact by command was 57/57 ordinal, 51/51
named and 36/36 back. All 36 three-turn sequences and 81 contrast pairs
were correct offline. The 144 turns reuse seven synthesized recordings from
Moira on one held-out template (T4). This test set has now been evaluated.
Next, measure performance on fresh human speech and unfamiliar layouts.

### Human voice replay

Ran browser_human.py locally with the frozen step-50 checkpoint and pilot
test snapshots. Cookbook HEAD 347ed1444ca5f02cf3ed7f0997eeb71cdf7bce3c.
Replaced synthesized clips with seven iPhone recordings mapped by filename,
converted to mono 16 kHz PCM WAV. [Report](data/human/eval-20261231T171913796511Z/report.json)
shows 143/144 exact actions, 0 invalid and 36/36 correct offline trajectories.
On ex0339, Keyboard (3) was requested and Monitor (1) predicted.
No actions executed. Recordings remain local and ignored by Git.
Next, try fresh takes across more speakers and layouts to assess robustness.

### Phase 5 local demo implemented

The [live demo plan](PLAN.md#live-demo-plan) and [launch guide](README.md#live-voice-demo)
describe the loopback server, step-50 MPS default, microphone controls,
preview, confirmation, history and timing. No real device actions are exposed.
Audio remains in memory. No new model training or inference was run.

Two demo tests passed. Headless Chrome stalled at its fake microphone
permission prompt on the first attempt. With two generated Web Audio tones
and scripted outputs, both Space and pointer recordings reached the local
server. The test confirmed Keyboard, rejected back, checked a hidden target,
and switched catalogs on a narrow viewport. Real microphone permissions,
model predictions and measured live latency remain unverified. Next, try
the three-command sequence with a real microphone.

The user confirmed the live demo worked successfully. No timing or task
counts were reported. Next, measure completion rate and response latency
on the same tasks with the base and fine-tuned models.
