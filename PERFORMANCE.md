# CPU and MPS inference on Apple M2

For four short browser commands, **median response time fell from 31.95 seconds on CPU to 0.55 seconds on the Apple GPU** after warm-up. For interactive use, keep the model loaded on MPS. Loading and generating the first response took about seven seconds longer on MPS.

## Latency

| Measurement | CPU (4 threads) | GPU (MPS) | CPU time ÷ MPS time |
| --- | ---: | ---: | ---: |
| Median time to first token | 7.397 s | 0.329 s | 22.5× |
| Median time to final token | 31.951 s | 0.552 s | 57.9× |
| Total for four warm requests | 128.665 s | 2.250 s | 57.2× |
| Model loading plus first request | 33.0 s | 40.0 s | 0.82× |

Ratios use unrounded timings. The first three rows exclude loading and the warm-up request.

## Individual warm requests

Each spoken command used the same recording on both devices. Page A listed Laptop (ID 1) before Phone (ID 2). Page B reversed the order while keeping the IDs fixed.

| Spoken command | Page | CPU | MPS | Tokens CPU / MPS |
| --- | --- | ---: | ---: | ---: |
| Click the first product | A | 32.745 s | 0.607 s | 6 / 5 |
| Click the first product | B | 35.550 s | 0.452 s | 6 / 6 |
| Click the second product | A | 29.213 s | 0.694 s | 5 / 5 |
| Click the second product | B | 31.158 s | 0.498 s | 6 / 6 |

Three responses matched across devices. On the first request, CPU returned “Click the first product.” and MPS returned “1 Laptop”. Both devices scored 0/4 on exact browser actions. The benchmark measures generation latency only.

## Method and limits

- Apple M2, 8 GB unified memory, PyTorch 2.11.0, BF16. The base model was LiquidAI/LFM2.5-Audio-1.5B at revision `95d7e5a0ca706151aa7b7989275a902007a04cbe`. Cookbook revision `347ed1444ca5f02cf3ed7f0997eeb71cdf7bce3c`.
- A one-off timing harness used the [Phase 1 probe](browser_probe.py) to encode two macOS Samantha recordings with both page orders. CPU ran first, then MPS, using the same encoded tensors. Each device warmed up on the first case once before one timed pass.
- Timing started before input transfer and ended after greedy generation, with MPS synchronized at the measurement boundaries. Generation was capped at 16 tokens. Speech synthesis, preprocessing, text decoding and browser execution were outside the timing window.
- Four short inputs give a preliminary comparison. Repeat with longer pages near the 2,048-token budget and multiple passes before estimating interactive latency.
