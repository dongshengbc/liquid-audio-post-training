# Project handoff

## Milestone two — On-device browser voice control

### Phase 1 complete — Local mixed-input inference

The [probe](phase1.py) ran locally against the original model. Both audio-only controls transcribed the intended command correctly with a trailing period. The processor preserved the exact page text. Reordering products changed the text tokens while holding audio features constant. Switching the spoken ordinal kept text tokens identical and changed the audio features (128 × 144 and 128 × 154).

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

Ran `uv run phase1f1.py` with Playwright 1.66.1 and headless Chrome in a fresh offline context. The [script](phase1f1.py) selected the second visible button in both orders. `click(2)` opened Phone details and `click(1)` opened Laptop details. Both refreshed snapshots contained only the expected heading.

Verified both scripted clicks in visible Chrome with `uv run phase1f1.py --demo`. Select **Replay both steps** to repeat or close the window to exit.

All eight rejection checks preserved the HTML. They covered an unknown ID, malformed action, stale snapshot, reordered page, missing or duplicate target, hidden target and disabled target. Only scripted actions ran. The fixture uses explicit IDs and single-column DOM order. How to assign temporary IDs and determine visual order on unfamiliar layouts remains open.

### Next step

Start phase 2 with a small set of local product pages. Verify that visible order and temporary IDs yield unambiguous reference actions before expanding the dataset. Keep the four probe cases out of the benchmark.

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
