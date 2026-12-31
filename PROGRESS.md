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
