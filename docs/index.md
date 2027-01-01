# Teaching LFM2.5-Audio to control a browser by voice

What does it take to control a device just by talking to an agent?

I was curious about that question, and I wanted to learn how multimodal models work by fine-tuning one myself. So I built a small browser demo and went through the whole process, from preparing training examples to testing the model with my own voice.

I chose a browser task because it gave me a simple way to test whether the model was using both speech and text. I could play the same recording of “Click the second product” twice and change which product was second. Would the model pick the right button both times?

I reused most of [LiquidAI’s voice assistant recipe](https://github.com/Liquid4All/cookbook/tree/main/examples/voice-assistant). Their example already turns speech into Home Assistant function calls and runs locally. I adapted it to a small browser demo. The main change was giving the model a description of the page along with the audio.

<iframe src="https://www.loom.com/embed/2600b57e4e454377b025f8874593022b" title="Demo of voice-controlled browsing with LFM2.5-Audio" style="display:block;width:100%;height:auto;aspect-ratio:4/3;border:0" allow="fullscreen; picture-in-picture" allowfullscreen></iframe>

[Watch the demo on Loom](https://www.loom.com/share/2600b57e4e454377b025f8874593022b)

## How it works

![Speech and page context merge into one model input. The browser controller checks the action and returns updated page context.](./browser_architecture.svg)

I hold Space and say “Click the second product.” The browser controller supplies a short text description of the visible controls.

```text
Store
[2] button Bottle
[3] button Keyboard
[1] button Monitor
```

The numbers in brackets are button IDs. Keyboard is second on the page, but its ID is 3.

[LiquidAI’s LFM2.5-Audio-1.5B](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B) receives the audio and that text together. It returns a single line.

```text
click|$id=3
```

The controller checks that the button still exists and highlights Keyboard. I confirm to open it or reject to stay on the page. The next command gets fresh page context. From the detail view, I can say “Go back.”

All of this runs on my Mac. There’s no separate speech recognition step or cloud inference.

## What I changed for training

I reused LiquidAI’s data loading, batching, and training loss. I wrote a generator for small product pages, varied the order and button IDs, and paired each page description with synthetic speech and the expected action. Varying the IDs mattered because otherwise the model could learn that “second” always means ID 2.

I fine-tuned the model on a GPU on Modal using 170 training examples. I ran 200 steps and picked the checkpoint at step 50 because it had the lowest loss on 26 validation examples.

## Did it work with my voice?

I held out one page template for testing. Then I recorded seven commands on my iPhone and replayed the same test with my voice in place of the synthetic speech.

| Model | Speech | Exact actions |
| --- | --- | ---: |
| Original | Synthetic | 0/144 |
| Fine-tuned | Synthetic | 144/144 |
| Fine-tuned | My voice | 143/144 |

I scored the predicted action and target offline. The original model’s score measures how often it returned the required command for this task. It says little about its general speech understanding.

The one miss was a request for Keyboard. The model chose Monitor. That’s a good example of why I kept the confirmation step.

These were 144 test cases built from **seven recordings per voice**. The result tells me the model could use different page descriptions with those clips.

## Getting the demo to feel responsive

On my 8 GB M2 Mac, the first version often took several seconds to highlight a button. I followed LiquidAI’s deployment approach and switched from PyTorch on MPS to an 8-bit language model running in llama.cpp on Metal.

In a short Chrome replay, median time from releasing the talk button to seeing a preview dropped from **3.64 seconds to 0.61 seconds**. That covers eight requests after the first one. The first preview still took 5.7 seconds with the new setup. I changed both the runtime and the precision, so I can’t attribute the speedup to quantization alone.

## Next steps

The demo handles clicks and going back on a controlled product page. Here’s what I want to try next.

1. **Train on more browser actions and more realistic pages.** I’ll train the model to type in search boxes, select filters, and scroll through results on shopping pages with similarly named products.
2. **Understand more natural phrasing.** I’ll test whether “Show me the second one” and “Can I take a look at the second item?” work as well as “Click the second product.”

[Project code and reproduction instructions](https://github.com/dongshengbc/liquid-audio-post-training)
