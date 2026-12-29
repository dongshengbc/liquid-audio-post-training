Following along receipt https://github.com/Liquid4All/cookbook/tree/main/examples/voice-assistant

# Baseline

```
uv run python scripts/eval.py --config configs/baseline.yaml
```

## Impression
It downloads model files from huggingface, and start a http server to serve the model. The model files are safed under huggingface cache directory. 

~/.cache/huggingface/hub/models--LiquidAI--LFM2.5-Audio-1.5B-GGUF/

There are multiple files are downloaded. One for the core language model, one for audio encoder, one for audio tockenizer and one for speech generation. 

There is a also a "runner" program to run the model serve process. 
Some of these is hugging face model distribution (github for Machine Learning), and some of of these is LiquidAI's own implementation.

The baseline is running, and it takes a long time, how to speed it up? 