"""Separate cache-sizing and one-client controls. Never used for the score."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

from archive import compact, expand, lines, telemetry
from audit import server as counters
from capture import header, idle, launches, measure, pack
from design import COMMON, FIXED, MODEL, POOL, PORT, URL, Cell, checked, commands, match
from guard import require, safe, start_ready
from lamport import bench, serve
from tracecodec import decode, encode

DIR = Path(__file__).resolve().parent
EXTRA = "secondary.jsonl"


def jobs(i, fixed_pool=False):
    require(i in (1, 2), "secondary pair")
    order = "DP" if i == 1 else "PD"
    control = {"S": Cell(1, 6, 506101, 128, 32), "L": Cell(1, 6, 506102, 1920, 32)}
    todo = {} if fixed_pool else {"F": FIXED}
    todo.update({k: control[k] for k in ("SL" if i == 1 else "LS")})
    for j, arm in enumerate(order, 1):
        yield ("solo" if fixed_pool else "auto") + str(i) + str(j), arm, todo


def command(launch, exe, fixed_pool=False):
    original = commands(launch, exe)
    if fixed_pool:
        return original
    pair = ["--kv-cache-memory-bytes", str(POOL)]
    require(COMMON[-2:] == pair and original.argv[-2:] == pair, "check common budget")
    (cmd,) = serve.commands(launch, MODEL, COMMON[:-2], port=PORT, engine_bin=exe, base_env={})
    require(cmd.argv == original.argv[:-2] and cmd.env == original.env, "only remove fixed pool")
    return cmd


def capture(i, exe, fixed_pool):
    require(Path("pair102.jsonl").is_file(), "finish registered pairs first")
    choices = launches("plan")
    for tag, arm, cells in jobs(i, fixed_pool):
        idle()
        require(not Path(tag + ".trace").exists(), "keep earlier starts")
        cmd = command(choices[arm], exe, fixed_pool)
        env = {**os.environ, **cmd.env, "PAIR_TRACE": tag, "PAIR_OWNER_PID": str(os.getpid())}
        with Path(tag + ".log").open("xb") as log:
            proc = subprocess.Popen(cmd.argv, env=env, stdout=log, stderr=log)
            try:
                bench.wait_ready(URL, proc, 600)
                info = header(tag)
                require(info["args"] == cmd.argv[2:] and info["device"] == "0", "secondary CLI")
                measure(tag, info["origin"], cells)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=60)
                time.sleep(2)
                idle()


def export(fixed_pool):
    data = []
    for i in (1, 2):
        for tag, _, cells in jobs(i, fixed_pool):
            rows = lines(Path(tag + ".jsonl"))
            short = []
            for r, (k, cell) in zip(rows, cells.items(), strict=True):
                require(k == r["phase"], "secondary order")
                item = compact(r, cell)
                require(expand(item) == r["result"], "secondary round trip")
                short.append(item)
            data.append(dict(trace=encode(telemetry(tag)), phases=short))
    replay(data)
    with Path(EXTRA).open("x", encoding="utf8", newline="\n") as f:
        for obj in data:
            print(pack(obj), file=f)


def audit_cache(cache, fixed_pool):
    if not cache:
        return None
    require(cache["block_size"] == "16" and cache["enable_prefix_caching"] == "False", "KV")
    require(cache["gpu_memory_utilization"] == "0.6", "shared utilization ceiling")
    expected = str(POOL) if fixed_pool else "None"
    require(cache["kv_cache_memory_bytes"] == expected, "independent cache sizing")
    require(cache["num_gpu_blocks_override"] == "None", "no block override")
    return int(cache["num_gpu_blocks"])


def replay(data):
    plans = {"D": serve.load(DIR / "baseline.vllm.json"), "P": serve.load(DIR / "plan.vllm.json")}
    match(bench.baseline_launch(plans["P"]), plans["D"])
    require(len(data) == 4, "two secondary pairs")
    fixed_pool = data[0]["trace"]["tag"].startswith("solo")
    output = []
    stream = iter(data)
    last = None
    for i in (1, 2):
        pair = {}
        for tag, arm, cells in jobs(i, fixed_pool):
            record = next(stream)
            t = decode(record["trace"])
            args = command(plans[arm], "python", fixed_pool).argv[2:]
            require(t["tag"] == tag and t["args"] == args and t["device"] == "0", "assignment")
            require(start_ready(t["before"]), "start limits")
            utc = datetime.fromisoformat(t["utc"])
            require(last is None or last < utc, "start order")
            elapsed = 0
            for sec, kind, info in t["samples"]:
                require(sec >= elapsed, "sample order")
                elapsed = sec
                if kind == "gpu":
                    safe(info)
                elif kind == "cache":
                    audit_cache(info, fixed_pool)
                else:
                    require(kind == "poll" and not any(info[9:11]), "stop or failure")
            rows = {}
            end = 0
            for r, (k, cell) in zip(record["phases"], cells.items(), strict=True):
                require(r["phase"] == k and end < r["begin"] < r["end"], "secondary phase")
                end = r["end"]
                require(set(r["http"]) <= {"200"}, "HTTP failure")
                m = checked(expand(r), cell)
                require(m["duration_s"] <= end - r["begin"], "client interval")
                c = counters(r["before"], r["after"], cell)
                require(
                    not any(c["finished"].get(f"finish_{k}") for k in ("abort", "error")), "server"
                )
                rows[k] = dict(
                    blocks=audit_cache(r["cache"], fixed_pool),
                    tok_s=m["output_tok_s"],
                    ttft_ms=m["ttft_s"]["p50"] * 1000,
                    tpot_ms=m["tpot_s"]["mean"] * 1000,
                    preemptions=c["preemptions"],
                    http=r["http"],
                    gaps=c["unavailable_or_mismatched"],
                )
            last = utc + timedelta(seconds=max(elapsed, end))
            pair[arm] = rows
        p, d = pair["P"], pair["D"]
        report = dict(order="".join(pair), arms=pair)
        if "F" in p:
            report["auto_ratio"] = p["F"]["tok_s"] / d["F"]["tok_s"]
        for metric in ("ttft_ms", "tpot_ms"):
            excess = {k: p[k][metric] - d[k][metric] for k in "SL"}
            report[metric] = dict(excess=excess, long_minus_short=excess["L"] - excess["S"])
        output.append(report)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["1", "2", "export", "replay"], default="replay", nargs="?")
    p.add_argument(
        "--fixed-pool", action="store_true", help="isolated fallback if auto sizing fails"
    )
    p.add_argument("--engine-bin")
    a = p.parse_args()
    if a.action == "export":
        export(a.fixed_pool)
    elif a.action == "replay":
        print(json.dumps(replay(lines(DIR / EXTRA)), indent=2, allow_nan=False))
    else:
        require(a.engine_bin, "Windows engine interpreter")
        capture(int(a.action), a.engine_bin, a.fixed_pool)
