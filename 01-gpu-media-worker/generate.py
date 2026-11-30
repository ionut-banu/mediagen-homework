"""Homework 1: 10 personalized voice greetings with Kokoro-82M in one run, timed for cost.

One process = one run: startup (Python + imports), one model load, ten generations.
Timings follow lesson 05 of the course: fixed cost F = (startup + load) x price per second,
cost per asset c = median generation time x price per second, projected cost at N = F/N + c.

    uv run python 01-gpu-media-worker/generate.py --device cpu
    uv run python 01-gpu-media-worker/generate.py --device mps --price-per-hour 0.012

Weights are downloaded before the clock for the load starts, and the download is reported
separately, so a cold cache doesn't inflate the load time.
"""

import time

T_PROCESS = time.perf_counter()  # before the heavy imports: startup = imports

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import wave  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # Kokoro has ops MPS lacks

import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from kokoro import KPipeline  # noqa: E402

T_IMPORTED = time.perf_counter()

HERE = Path(__file__).resolve().parent
MODEL = "hexgrad/Kokoro-82M"
SAMPLE_RATE = 24_000
LANG_CODE = "a"  # American English


def chip() -> str:
    """Human-readable hardware name, e.g. 'Apple M2 Pro'."""
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()


def calculate_cost(startup_s: float, load_s: float, latency_s: list[float], price_per_hour: float,
                   counts=(1, 10, 100, 1000)) -> dict:
    """Lesson 05: marginal cost c from the median, fixed cost F from startup + load."""
    rate = price_per_hour / 3600.0
    marginal = rate * statistics.median(latency_s)
    fixed = rate * (startup_s + load_s)
    return {
        "price_per_hour_usd": price_per_hour,
        "fixed_run_usd": fixed,
        "marginal_compute_usd": marginal,
        "projected_compute_usd_per_asset": {str(n): fixed / n + marginal for n in counts},
    }


def write_wav(audio: np.ndarray, path: Path) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm.tobytes())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=HERE / "greetings.csv")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--voice", default="af_bella")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--price-per-hour", type=float, default=0.0,
                   help="USD per hour this run paid. 0 on your own laptop; see README for options.")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    started_at = datetime.now(timezone.utc)
    out = args.out or HERE / "runs" / started_at.strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.input.open()))[: args.n]
    startup_s = T_IMPORTED - T_PROCESS
    print(f"startup (imports): {startup_s:.2f} s")

    t = time.perf_counter()
    snapshot_download(MODEL)  # cached after the first run
    download_s = time.perf_counter() - t
    print(f"download/cache check: {download_s:.2f} s")

    t = time.perf_counter()
    pipe = KPipeline(lang_code=LANG_CODE, repo_id=MODEL, device=args.device)
    pipe.load_voice(args.voice)
    load_s = time.perf_counter() - t
    print(f"model load: {load_s:.2f} s on {args.device}")

    latency, audio_len = {}, {}
    for row in rows:
        t = time.perf_counter()
        chunks = [np.asarray(audio) for _, _, audio in pipe(row["text"], voice=args.voice)]
        audio = np.concatenate(chunks)
        write_wav(audio, out / f"{row['id']}_{row['name'].lower()}.wav")
        latency[row["id"]] = round(time.perf_counter() - t, 3)
        audio_len[row["id"]] = round(len(audio) / SAMPLE_RATE, 2)
        print(f"{row['id']} {row['name']:<6} {latency[row['id']]:6.2f} s -> {audio_len[row['id']]:5.2f} s audio")

    times = list(latency.values())
    cost = calculate_cost(startup_s, load_s, times, args.price_per_hour)
    metrics = {
        "n": len(rows),
        "model": MODEL,
        "voice": args.voice,
        "hardware": chip(),
        "device": args.device,
        "torch": torch.__version__,
        "billing": "local (own laptop)",
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "startup_s": round(startup_s, 3),
        "download_s": round(download_s, 3),
        "load_s": round(load_s, 3),
        "latency_s": latency,
        "median_s": round(statistics.median(times), 3),
        "total_gen_s": round(sum(times), 3),
        "audio_s": audio_len,
        "real_time_factor": round(sum(times) / sum(audio_len.values()), 4),
        "cost": cost,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"\nmedian generation time: {metrics['median_s']:.3f} s per greeting")
    print(f"fixed F = ${cost['fixed_run_usd']:.6f}, per asset c = ${cost['marginal_compute_usd']:.6f}"
          f" at ${args.price_per_hour}/h")
    print(f"projected cost per asset at N=1000: ${cost['projected_compute_usd_per_asset']['1000']:.8f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
