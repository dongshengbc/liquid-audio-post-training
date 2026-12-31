# Working on Liquid Audio

- Create files and folders only when the current task needs them. Avoid placeholders.
- Read README.md and PROGRESS.md and check Git status before starting. Preserve existing work.
- Follow the LiquidAI recipe linked in README.md. Record the upstream revision and any deviations in PROGRESS.md when running experiments.
- Keep credentials, recordings and model weights out of Git.
- Evaluate predicted calls offline without executing device actions.
- After substantive work, update PROGRESS.md with verified results, open questions and the next step.

## Dataset Generation

There are two separate artifacts:

1. **Generator script:** `browser_dataset.py` (do not name it `pilot.py`), with:
   - `--pilot` (default: false) — generate pilot data; when false, generate scale data.
   - `--audio` (default: false) — synthesize TTS audio; when false, skip audio.
2. **Generated dataset:** manifests and audio under `data/`, kept separate from the script and out of Git for audio.

## Response Policy

- Keep answers short and concise.
- Only include details when explicitly asked.

## Script Execution Policy

- Fast scripts (<30s, ≤2 samples): run directly
- Heavy: TTS/STT/LLM or >30s → ask permission, favor remote (AWS/Modal)
- When in doubt: ask permission first
