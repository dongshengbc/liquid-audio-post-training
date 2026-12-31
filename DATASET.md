# Browser control dataset design

Phase 2 of the [five-phase plan](PLAN.md): a small dataset that teaches — and
honestly tests — whether the model grounds speech in the page on screen.
Status: design only. No dataset has been generated yet.

## Goal

Force speech-to-screen grounding and expose shortcuts. A model that ignores
the page, ignores the speech, or memorizes fixed positions/IDs should fail
visibly, while a model that binds the spoken reference to the visible element
succeeds. Every example pairs:

- a spoken command (audio, kept outside Git),
- the exact snapshot the model sees (visible order and temporary IDs),
- a labeled outcome: `click|$id=ID` or `goback`.

The same dataset serves as training data (Phase 4) and, on its held-out
splits, as the benchmark for the base-vs-trained comparison (Phase 3). The
scripted controller in [browser_controller.py](browser_controller.py) already demonstrates the
full interaction loop when IDs follow display order: `click|$id=2` → `goback` → `click|$id=1`.

## Pilot assumptions (explicit scope limits)

These are deliberate simplifications for the first experiment, not hidden
shortcuts. Relaxing them is a later phase.

1. **Page:** one local, disposable product-list fixture, single column, no
   scrolling or navigation beyond detail view. DOM order = visual order =
   snapshot line order; CSS layout does not change meaning.
2. **Items:** 2–3 items per page, all visible, enabled, and uniquely named.
   No duplicates, near-duplicates, hidden, or disabled targets; no
   absent/ambiguous references or `no_action` in the pilot.
3. **Names:** small fixed ASCII vocabulary; no name is a prefix/substring of
   another and none contains ordinals or action words.
4. **Temporary IDs:** small integers assigned independently of position and
   counterbalanced across splits (e.g. all order × ID permutations for 2–3
   items), so position and ID are uncorrelated.
5. **Actions:** `click|$id=ID` and `goback` only. Defer `focus`, typing, and
   multi-action commands.
6. **Speech:** TTS only (macOS `say`, as in [browser_probe.py](browser_probe.py)) with a
   small fixed voice set and short templated phrasings; no noise or human
   recordings.
7. **Scope:** single-turn examples composed into short trajectories. `goback`
   restores the same product-list snapshot, so a refreshed snapshot after each
   action suffices — stale IDs, multi-turn memory, and history errors are
   deferred to Phase 5.

## Frozen input and output format

These pilot formats are frozen **as written here** and supersede the Phase 1
probe's formats. [browser_probe.py](browser_probe.py) remains the ASR-control
(`"Perform ASR."`) and input-preservation check only; its Phase 1 prompt
omits `goback` and uses a different page-text layout. The controller in
[browser_controller.py](browser_controller.py) already emits the frozen snapshot format below.

**System prompt** (turn layout: system, user = page text then audio,
assistant):

```
Follow the spoken command. Reply only with click|$id=ID or goback. Replace ID with the product ID.
```

**Snapshot text**:

- Product list: heading on line 1, then `[ID] button name` lines in visual
  order, e.g.

  ```
  Products
  [3] button Phone
  [1] button Laptop
  ```

- Detail view: a single heading line, e.g. `Phone details` (no buttons).

The snapshot is regenerated from the DOM and asserted byte-equal to the
stored string; preprocessing must preserve it intact. Playwright locators
stay private to the browser controller and never enter training data.

**Output grammar** (prompt and grammar version `pilot-2`). Use exactly one of `click|$id=ID` (ID in `1..N` for the N items
shown, from the current snapshot) or `goback` (on a detail view), lowercase,
with no whitespace or extra fields. For example, use `click|$id=2` for ID 2. Greedy decoding with `max_new_tokens=16` (as
in [browser_probe.py](browser_probe.py)); processor tokenization of every valid output is
checked before generation.

**Phrasings:** ordinals limited to "first", "second", "third"; fixed templates
"Click the {ordinal} product." and "Click {name}." and "Go back." Each
recording stores its phrasing-template ID. The name vocabulary is fixed across
pilot splits (pilot-only relaxation; out-of-scope names are deferred).

## Commands and trajectories

- **Ordinal click** — "Click the second product." → `click|$id=ID` of the second
  product button in the current snapshot.
- **Named click** — "Click Phone." → `click|$id=ID` of the button labeled Phone.
- **Go back** — "Go back." → `goback` on a detail snapshot.

Each trajectory has three turns, matching the demo:

```
Products snapshot → "Click the second product" → click|$id=2 → "<name> details"
→ "Go back" → goback → Products snapshot → "Click the first product"
→ click|$id=1 → "<other name> details"
```

This makes click and go-back replayable without stale-ID handling: after
`goback`, the model receives the refreshed product-list snapshot again.

## Counterfactual groups

The core unit is a group over the same underlying products, with **one-factor
contrasts** so shortcuts are detectable:

| Contrast edge | What changes | Expected outcome |
| --- | --- | --- |
| Reorder | same audio and IDs; swap item positions | ordinal target ID changes; named target ID is invariant |
| Re-ID | same audio and order; permute temporary IDs | target ID changes to the new ID |
| Swap speech | same snapshot; different ordinal or name | target ID changes to the newly referenced item |
| Trajectory | click to detail, then `goback` | `goback` valid only on the detail snapshot |

`group_id` is turn-level for Reorder, Re-ID, and Swap speech; the Trajectory
edge is evaluated at `trajectory_id` level across turns 1–3, with snapshot
order held fixed so `goback` restores the exact start list. Each group
declares its edge type and expected change/invariance; groups whose generated
labels violate the declared relation are rejected. Phase 3 scores designated
edges (both-correct and whether the prediction changes or stays invariant as
required), alongside per-example accuracy and trivial baselines
(always-first, always-ID-1, always-`goback`). Phase 3's no-action accuracy
is N/A in the pilot since `no_action` is deferred.

## Record format

One record per turn (manifest in Git; audio outside Git, referenced by hash):

| Field | Meaning |
| --- | --- |
| `schema_version`, `prompt_version`, `grammar_version`, `generator_seed` | Reproduction metadata |
| `example_id`, `group_id`, `trajectory_id`, `turn_index` | Example and trajectory structure |
| `template_id`, `phrasing_id`, `split` | Visible-structure template, phrasing template, train/val/test |
| `state`, `snapshot`, `elements`, `expected_next_state` | `list`/`detail`, exact page text, ID→label/position map, state after the action |
| `audio_ref`, `audio_hash`, `audio_duration`, `speaker_id`, `transcript`, `asr_check` | Recording location/canonical PCM hash, voice, intended command, ASR sanity result |
| `action`, `target_id`, `command_type`, `contrast_edge`, `verified` | Label, its contrast relation, and Playwright verification status |

## Token budget

`input_positions + 16 <= 2048`, where `input_positions` is the processor's
encoded text tokens (system prompt, chat formatting, snapshot text) plus
encoded audio token positions measured on actual tensors, and 16 is the
reserved `max_new_tokens` decode cap. Assert no silent truncation. With ≤3
items this budget is comfortably met, but distribution by split and command
type is still reported.

## Validation before scaling

- Snapshot regenerated from the DOM equals the stored string byte-for-byte.
- Deterministic label check: exact name match (unique by assumption) or
  ordinal index over product buttons; no contradictory labels for identical
  snapshot + transcript.
- Reference action executed by driving [browser_controller.py](browser_controller.py)'s
  `Browser.capture()` / `execute()` on a freshly reset fixture: the stored
  `snapshot` is the executed snapshot, `click|$id=ID` lands on `<name> details`,
  `goback` restores the previous list, and byte equality is re-asserted
  from the DOM. Any mismatch rejects the example.
- Audio-only ASR sanity check per recording with the frozen `"Perform ASR."`
  prompt and base model revision from [browser_probe.py](browser_probe.py)
  (`95d7e5a0ca706151aa7b7989275a902007a04cbe`): store the raw output and
  quarantine recordings unless the critical words (ordinal, name, "go back")
  match the stored transcript exactly after lowercasing and stripping
  punctuation, so TTS errors are not mislabeled as grounding failures.
  Report the quarantine rate and human-audit a sample.
- Uniqueness audits: no contradictory labels for identical
  `(snapshot, canonical transcript)` or `(snapshot, audio_hash)` keys.
- Split definition and disjointness: `template_id` is defined by *order- and
  ID-invariant visible* structure (heading, item count, label set), not
  HTML/CSS. Order and ID assignment are variant dimensions: all order × ID
  permutations and all speech variants of a template/recording stay in one
  split. Enforce cross-split disjointness on `template_id`, `speaker_id`
  (validation and test), `phrasing_id` or balanced phrasing coverage,
  `audio_hash`, and canonical snapshot text, and report the near-duplicate
  audit. `split` is constant across all turns of a `trajectory_id`.
- Split floor and balance: train ≥2 templates; val and test each hold out
  ≥1 template, populated by within-template variants; every split has
  complete order × ID coverage and all command types and contrast edges.

## Staging

1. **Pilot:** 2–3 templates, a few hundred turns covering every command type
   (ordinal click, named click, `goback`) and every contrast edge in
   train/val/test plus a separate engineering smoke test (not a final
   performance estimate). Within-template order × ID variants may populate a
   split as long as `template_id` and `audio_hash` stay cross-split disjoint.
   Pass gates: 100% reference-action verification, zero cross-split
   duplicates, 100% budget compliance with no truncation, ASR sanity pass on
   all retained recordings, balanced order × ID coverage, and a reported
   trivial-baseline check (always-first, always-ID-1, always-`goback`). The
   pilot also supplies the tiny batch for the Phase 4 overfit check.
2. **Scale:** fresh templates, speakers, and phrasings added per split
   without moving existing templates; final test built at scale from held-out
   templates and speakers and sealed until Phase 3 model selection is done.

## Deferred beyond the pilot

`focus`/typing; absent, ambiguous, or `no_action` commands; disabled, hidden,
or duplicate items; >3 items; real websites and CSS-dependent geometry;
human/noisy speech; multi-turn stale IDs and history errors; held-out product
names.

## Pilot implementation resolutions

Decisions taken while implementing the pilot in [browser_dataset.py](browser_dataset.py), without
changing the frozen input/output format:

- **Four templates** (`T1`–`T4`): two train (2- and 3-item), one val (2-item),
  one test (3-item). This satisfies `train ≥2` plus held-out val and test at
  the cost of one extra template relative to the "2–3 templates" staging hint.
- **Phrasings:** balanced phrasing coverage across splits, since the phrasing
  template set is fixed and every split must include all command types.
- **Group relations:** `expected_relation` is stored on every record and in
  `example_groups.jsonl` next to `contrast_edge`. Ordinal Reorder uses `order_sensitive`
  (target follows the item now at that ordinal position, with a fixed
  non-positional ID→name map); named Reorder uses `target_invariant`.
- **Speakers:** `Samantha` and `Tessa` (train), `Daniel` (val), `Moira` (test);
  label sets and canonical snapshot text are disjoint across splits.
- **Storage:** manifest and audits under `data/pilot/` in Git; canonical float32
  PCM WAVs under `data/pilot/audio/` (gitignored), named by sha256 of the
  decoded samples. `asr_check` stores the raw base-model ASR output.
- **Subsets:** `smoke_example_set.jsonl` (12 turns, one trajectory per template) is the
  engineering smoke test; `overfit_example_set.jsonl` (6 turns, two `T1` trajectories) is
  the tiny batch for the Phase 4 overfit check.

## Local browsing and cookbook format

Open [dataset_viewer.html](dataset_viewer.html) in a browser and choose
`data/pilot/all_examples.jsonl` for the latest build or `data/pilot/manifest_example_set.jsonl`
for verified turns. The file picker resolves WAV paths under `data/pilot/`.
To make a page that opens directly with records loaded, run

```sh
python3 browser_dataset.py browse --source data/pilot/manifest_example_set.jsonl
```

Open the adjacent `manifest_example_set.html`. Regenerate it after changes. WAVs stay
external, relative to the generated page.

For a parsed JSONL record, call `cookbook_row(record, path.parent)` from
`browser_dataset`, where `path` is the JSONL Path. This projects the local
manifest onto the raw OHF chat fields in memory. `text_chat` contains the
snapshot and command, then the reference action. `audio_chat` contains the
snapshot followed by WAV bytes and the assistant action, or is None for
unrecorded rows. Filter by split before training. Use the browser system
prompt. The cookbook eval script assumes audio at index zero and Home
Assistant syntax, so a browser evaluator must select by modality and use
the browser grammar.
