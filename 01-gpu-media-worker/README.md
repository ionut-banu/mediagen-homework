# Homework 1: personalized birthday voice greetings

Ten short birthday greetings, each one addressing a person by name, generated with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) text-to-speech in **one run**: one startup, one model load, ten generations. The timings are split into a fixed cost per run and a cost per asset, as in [lesson 05](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/blob/main/01-consistent-media-generation-on-serverless-gpus/05-measuring-costs.md).

> **Where it ran:** on my own laptop (Apple M2 Pro, 32 GB, CPU), not on Nebius. Kokoro is small enough (82M parameters) to run on a laptop CPU faster than real time.

## Run it

```bash
uv sync
uv run python 01-gpu-media-worker/generate.py --device cpu --price-per-hour 0.012
```

Inputs: [greetings.csv](greetings.csv) (id, name, occasion, text). Outputs go to `runs/<timestamp>/`: one `.wav` per greeting (24 kHz mono, voice `af_bella`) and `metrics.json` with every timing.

What the script times:

| Part | What it covers | Counts as |
| --- | --- | --- |
| Startup | Python start to `torch` and `kokoro` imported | fixed, once per run |
| Download | `snapshot_download` of the weights; cached after the first run, so ~0.25 s | reported, not costed |
| Model load | `KPipeline(...)` plus loading the voice | fixed, once per run |
| Generation | text to audio, plus writing the `.wav`, per greeting | per asset |

## Results

The submitted run is [runs/cpu](runs/cpu/) ([metrics.json](runs/cpu/metrics.json)). I also ran the same thing on the Mac's GPU (MPS): [runs/mps](runs/mps/). MPS was slower: a median of 1.23 s, and 7.5 s for the first greeting while it warmed up. Kokoro is too small to benefit from the GPU here.

| | CPU run |
| --- | --- |
| Startup | 5.26 s |
| Model load | 3.19 s |
| Median generation time | **0.945 s** per greeting |
| Audio produced | 6.6 s on average per greeting, so generation is ~7× faster than real time (real-time factor 0.146) |

### Cost

Lesson 05 formula: fixed cost `F = (startup + load) × price/s`, cost per asset `c = median generation time × price/s`, projected cost per asset `F/N + c`.

**Price used:** a laptop has no hourly bill. I used electricity as the price: about 40 W under load at about $0.30 per kWh gives **$0.012 per hour**. This is an assumption, not a measured value.

| | USD |
| --- | --- |
| F, fixed per run | 0.000028 |
| c, per greeting | 0.0000031 |
| Projected per greeting at N = 1000 | **0.0000032** |

For comparison only (not my run): the course's reference H100 spot run made Kokoro greetings in a median of 0.169 s ([example run](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/blob/main/01-consistent-media-generation-on-serverless-gpus/assets/example_runs/h100.json)). That's about 5.6× faster than my CPU, at $2.07/h spot instead of about $0.01/h. For a model this small, a laptop CPU is a sensible place to run it; a GPU pays off for image and video models.

## Homework answers

1. **Idea:** personalized birthday voice greetings: a short spoken message that addresses someone by name. A voice note feels more personal than a text message, and the same template can scale from 10 friends to 1000 customers.
2. **Model:** hexgrad/Kokoro-82M (kokoro 0.9.4, voice `af_bella`)
3. **Modality:** Speech
4. **How it ran:** locally on my laptop, one Python process (closest to a Job: one run, then it exits)
5. **GPU:** Other: Apple M2 Pro, run on CPU
6. **Median generation time:** 0.945 s
7. **Projected cost per asset at N = 1000:** $0.0000032 (electricity at an assumed $0.012/h)
