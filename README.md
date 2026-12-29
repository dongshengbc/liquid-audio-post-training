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

## Milestone one — Home automation (complete)

Milestone one tested how LiquidAI LFM2.5-Audio-1.5B converts spoken home automation commands into function calls with the correct arguments.

This milestone followed [LiquidAI’s voice assistant recipe](https://github.com/Liquid4All/cookbook/tree/main/examples/voice-assistant). It uses OHF-Voice audio paired with Home Assistant function calls.

The recipe evaluates the base model, preprocesses data and fine-tunes the model, then quantizes and publishes the result. It finishes with evaluation and an interactive voice test.
