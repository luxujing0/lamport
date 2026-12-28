"""Capture a one-way pinned copy on Windows and reconstruct this machine offline."""

from __future__ import annotations

import json
import math
import random
import statistics
import subprocess
from pathlib import Path

import yaml
from guard import cool, require, safe, snapshot

BASE = Path(__file__).resolve().parents[2]
DEVICE = "NVIDIA GeForce RTX 5060 Laptop GPU"
MACHINE = "rtx5060-laptop-host"
PROFILE = Path("machines") / (MACHINE + ".yaml")
CONTROL = "machines/rtx5060-laptop-bf16-1.yaml"
SIZES = (4, 32, 128)
COPIES = 8


def design():
    rng = random.Random(5060)
    order = []
    for _ in range(5):
        block = list(SIZES)
        rng.shuffle(block)
        order += block
    return order


def capture():
    """One device allocation, separate CUDA events for every group of copies."""
    before = cool()
    import torch

    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == DEVICE, "board")
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,pcie.link.gen.max,pcie.link.width.max,driver_version",
        "--format=csv,noheader,nounits",
    ]
    info = subprocess.check_output(command, text=True).strip()
    capacity = torch.cuda.get_device_properties(0).total_memory
    src = torch.empty(max(SIZES) << 20, dtype=torch.uint8, pin_memory=True).fill_(93)
    dst = torch.empty_like(src, device="cuda")
    rows = []
    for size in design():
        n = size << 20
        x, y = src[:n], dst[:n]
        safe(snapshot())
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(2):
            y.copy_(x, non_blocking=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(COPIES):
            y.copy_(x, non_blocking=True)
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end)
        require(y[0].item() == y[-1].item() == 93, "copy check")
        sample = snapshot()
        safe(sample)
        rows.append(dict(mib=size, total_ms=elapsed, **sample))
    return dict(
        before=before,
        smi=info,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device_bytes=capacity,
        copies=COPIES,
        records=rows,
    )


def rates(data):
    rows = data["records"]
    require(data["copies"] == COPIES and [r["mib"] for r in rows] == design(), "capture order")
    result = {size: [] for size in SIZES}
    for r in rows:
        safe(r)
        ms = r["total_ms"]
        require(math.isfinite(ms) and ms > 0, "event duration")
        result[r["mib"]].append((r["mib"] << 20) * COPIES * 1000 / ms)
    return result


def machine(data):
    doc = yaml.safe_load((BASE / CONTROL).read_bytes())
    require(data["smi"].split(", ")[1] == DEVICE, "device mismatch")
    require(
        data["before"]["total_mb"] >= 2048 and data["before"]["free_mb"] >= 4096, "host allowance"
    )
    dev = doc["device"]
    require(dev["tiers"][0]["capacity_bytes"] == data["device_bytes"], "board differs from #390")
    bio = round(statistics.median(rates(data)[max(SIZES)]))
    doc["name"] = MACHINE
    doc["description"] = "One RTX 5060 Laptop GPU. BF16 and a 2 GiB host weights allowance."
    dev["paths"].append(
        dict(
            id="pcie",
            read_bytes_per_s=bio,
            source=dict(
                ref="experiments/rtx5060_pairing/link.json, median of five pinned 128 MiB "
                "host-to-device bulk copy rates. Optimistic proxy for offload reads.",
                confidence="measured",
            ),
        )
    )
    dev["tiers"].append(
        dict(
            name="host",
            path="pcie",
            kind="host",
            capacity_bytes=2 << 30,
            uses=["weights"],
            source=dict(
                ref="2 GiB operator allocation. See available physical RAM "
                "before capture in experiments/rtx5060_pairing/link.json.",
                confidence="assumed",
            ),
        )
    )
    doc["capabilities"]["decode_from_host"] = True
    doc["source"] = dict(
        ref=f"{CONTROL} for local memory and BF16, plus experiments/rtx5060_pairing/link.json. "
        "The host tier models vLLM weight offload. No KV offload or measured UVA rate.",
        confidence="assumed",
    )
    return doc


def dump(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="requires the Windows test laptop")
    args = parser.parse_args()
    raw = Path("link.json")
    if args.capture:
        require(not raw.exists(), "preserve the previous capture")
        data = capture()
        with raw.open("xb") as f:
            f.write(dump(data))
    data = json.loads(raw.read_bytes())
    for size, values in rates(data).items():
        print(f"{size} MiB: {statistics.median(values) / 1e9:.3f} GB/s")
    PROFILE.parent.mkdir(exist_ok=True)
    profile = dump(machine(data))
    if PROFILE.exists():
        require(PROFILE.read_bytes() == profile, "profile does not replay")
    else:
        PROFILE.write_bytes(profile)
