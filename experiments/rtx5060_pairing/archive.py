"""Publish only benchmark records and allowlisted telemetry. No model or engine logs."""

from __future__ import annotations

import json
import re
from pathlib import Path

from capture import access, pack, trace
from design import ORDER, checked, phases
from guard import require
from tracecodec import encode

TIMING = ("prompt_tokens", "output_tokens", "start_s", "first_s", "end_s", "generated")


def lines(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def compact(row, cell):
    data = row["result"]
    checked(data, cell)
    return {
        **row,
        "result": {k: v for k, v in data.items() if k != "records"},
        "times": [[r[k] for k in TIMING] for r in data["records"]],
    }


def expand(row):
    records = [dict(zip(TIMING, values, strict=True), error=None) for values in row["times"]]
    return dict(row["result"], records=records)


def telemetry(tag):
    header, *rows = lines(trace(tag))
    del header["origin"]  # arbitrary monotonic-clock origin used only within each start
    require(all(kind in ("gpu", "poll", "cache") for _, kind, _ in rows), "incomplete start")
    if tag in ("primaryd", "primaryp"):
        label = "baseline" if tag == "primaryd" else "plan"
        log = Path(f"ab.{label}.0.log")
        header["http"] = access(log)
    else:
        log = Path(f"{tag}.log")
    if tag not in ("pilot", "training"):
        # Only numeric evidence from the launch. Do not export arbitrary log text.
        text = log.read_text(encoding="utf8", errors="ignore")
        header["engine"] = dict(
            uva="UVAOffloader" in text,
            amounts=re.findall(r"Total CPU offloaded parameters: ([0-9.]+)", text),
            cache_tokens=re.findall(r"GPU KV cache size: ([0-9,]+) tokens", text),
        )
    return dict(tag=tag, **header, samples=rows)


def export():
    observations = []
    traces = []
    for pair, order in enumerate(ORDER, 1):
        for index, arm in enumerate(order, 1):
            tag = "primary" + arm.lower() if pair == 1 else f"pair{pair:02d}{index}"
            traces.append(encode(telemetry(tag)))
            if pair == 1:
                continue  # ab.json stays exactly as written by the CLI
            rows = lines(Path(tag + ".jsonl"))
            for row, (key, cell) in zip(rows, phases(pair).items(), strict=True):
                require(row["phase"] == key, "phase order")
                if "failure" in row:
                    require(key != "F", "incomplete fixed arm")
                    observations.append(dict(tag=tag, **row))
                    continue
                short = compact(row, cell)
                require(expand(short) == row["result"], "lossless round trip")
                observations.append(dict(tag=tag, **short))
    for name, data in [("observations", observations), ("telemetry", traces)]:
        with Path(name + ".jsonl").open("x", encoding="utf8", newline="\n") as f:
            for item in data:
                print(pack(item), file=f)


if __name__ == "__main__":
    export()
