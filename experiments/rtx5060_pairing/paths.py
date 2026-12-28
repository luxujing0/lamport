"""Compare three ways to feed the same BF16 projections. Not a model or a score."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from pathlib import Path
from threading import Thread

from guard import cool, require, safe, snapshot

# Qwen3-0.6B-Base BF16. QKV, attention output, gate+up, down. No norms or embedding.
SHAPES = [(4096, 1024), (1024, 2048), (6144, 1024), (1024, 3072)]
ROWS = (8, 13, 14, 30, 1920)
WAYS = ("local", "staged", "mapped")
LAYERS = 28
NBYTES = sum(m * n * 2 for m, n in SHAPES) * LAYERS
TRIALS = 5
SEED = 506028


def order():
    rng = random.Random(SEED)
    result = []
    for _ in range(TRIALS):
        for n in rng.sample(ROWS, len(ROWS)):
            result.extend((n, k) for k in rng.sample(WAYS, len(WAYS)))
    return result


def capture():
    before = cool()
    import torch
    from vllm.model_executor.offloader.uva import UVAOffloader
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    def watch():
        try:
            while True:
                safe(snapshot())
                time.sleep(2)
        except Exception as exc:
            print("Safety stop", type(exc).__name__, flush=True)
            os._exit(90)

    Thread(target=watch, daemon=True).start()
    current_platform.import_kernels()
    require(torch.cuda.device_count() == 1, "one GPU")
    offloader = UVAOffloader(int(0.82 * 2**30))
    require(offloader.pin_memory and offloader.uva_offloading, "UVA not enabled")
    torch.manual_seed(SEED)
    bf = torch.bfloat16
    host = [torch.randn(d, dtype=bf, pin_memory=True) for d in SHAPES * LAYERS]
    local = [w.cuda() for w in host]
    mapped = [get_accelerator_view_from_cpu_tensor(w) for w in host]
    scratch = [torch.empty(s, device="cuda", dtype=bf) for s in SHAPES]
    inputs = [torch.randn(max(ROWS), n, device="cuda", dtype=bf) for _, n in SHAPES]
    require(sum(w.numel() * w.element_size() for w in host) == NBYTES, "weight size")
    require(all(w.is_pinned() for w in host), "pinned inputs")

    @torch.inference_mode()
    def run(n, path):
        # Keep only the final four results for a check outside the timed section.
        out = [None] * len(SHAPES)
        for i in range(len(host)):
            j = i % len(SHAPES)
            if path == "staged":
                weight = scratch[j].copy_(host[i], non_blocking=True)
            else:
                weight = (local if path == "local" else mapped)[i]
            out[j] = torch.nn.functional.linear(inputs[j][:n], weight)
        return out

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for n in ROWS:
        reference = run(n, "local")
        for path in ("staged", "mapped"):
            for a, b in zip(reference, run(n, path), strict=True):
                require(torch.equal(a, b), "projection check")
        torch.cuda.synchronize()
    rows = []
    for n, path in order():
        safe(snapshot())
        start.record()
        run(n, path)
        end.record()
        end.synchronize()
        ms = start.elapsed_time(end)
        info = snapshot()
        safe(info)
        rows.append(dict(rows=n, path=path, ms=ms, gpu=info))
        print(n, path, round(ms, 3), flush=True)
    return dict(
        before=before,
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        bytes=NBYTES,
        uva=offloader.uva_offloading,
        seed=SEED,
        passes=rows,
    )


def summary(doc):
    data = doc["passes"]
    require(doc["bytes"] == NBYTES and doc["uva"] and doc["seed"] == SEED, "mapped weights")
    require([(r["rows"], r["path"]) for r in data] == order(), "probe order")
    for r in data:
        safe(r["gpu"])
        require(0 < r["ms"] < math.inf, "event time")
    return {
        n: {
            path: statistics.median(r["ms"] for r in data if r["rows"] == n and r["path"] == path)
            for path in WAYS
        }
        for n in ROWS
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    target = Path("paths.json")
    if args.capture:
        require(not target.exists(), "do not replace the probe")
        record = capture()
        with target.open("x", encoding="utf8", newline="\n") as f:
            print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=f)
    print(json.dumps(summary(json.loads(target.read_bytes())), indent=2))
