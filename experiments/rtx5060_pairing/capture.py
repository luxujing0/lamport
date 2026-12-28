"""Collect one assigned block at a time in a clean work directory, on Windows."""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from counters import TOTALS, boundary, delta
from design import (
    COMMON,
    FIXED,
    HOST,
    MODEL,
    ORDER,
    PILOT,
    PORT,
    URL,
    checked,
    checked_policy,
    commands,
    match,
    phases,
    training,
)
from guard import require
from lamport import bench, serve


def pack(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def trace(tag):
    return Path(f"{tag}.trace")


def header(tag):
    with trace(tag).open(encoding="utf8") as f:
        return json.loads(f.readline())


def access(log, offset=0):
    """Only aggregate status codes. Server logs stay local and can be incomplete."""
    with log.open("rb") as f:
        f.seek(offset)
        return dict(
            Counter(
                re.findall(
                    r'POST /v1/completions HTTP/[\d.]+"\s+(\d{3})\b',
                    f.read().decode("utf8", "ignore"),
                )
            )
        )


def check_trace(tag):
    with trace(tag).open(encoding="utf8") as f:
        next(f)
        for line in f:
            _, kind, values = json.loads(line)
            require(kind != "stop", "safety stop")
            if kind == "poll":
                require(not any(values[9:11]), "observed engine abort or error")


def idle(timeout=12):
    deadline = time.monotonic() + timeout
    while True:
        with socket.socket() as sock:
            sock.settimeout(0.25)
            if sock.connect_ex((HOST, PORT)) != 0:
                return
        require(time.monotonic() < deadline, "port in use")
        time.sleep(1)


def launches(source):
    plan = serve.load(source + ".vllm.json")
    base = bench.baseline_launch(plan)
    if source == "plan":
        match(serve.load("baseline.vllm.json"), base)
        settings = {k: json.loads(Path(f"settings-{k}.json").read_bytes()) for k in "DP"}
        checked_policy(
            json.loads(Path("admission.json").read_bytes()), {"D": base, "P": plan}, settings
        )
    return {"P": plan, "D": base}


def check_args(tag, launch, exe):
    info = header(tag)
    cmd = commands(launch, exe)
    require(cmd.argv[1] == "serve" and info["args"] == cmd.argv[2:], "actual CLI")
    require(info["device"] == cmd.env["CUDA_VISIBLE_DEVICES"] == "0", "device")
    return info["origin"]


@contextmanager
def server(exe, tag, launch):
    require(not trace(tag).exists(), "keep earlier starts")
    cmd = commands(launch, exe)
    idle()
    with Path(tag + ".log").open("xb") as log:
        env = {**os.environ, **cmd.env, "PAIR_TRACE": tag, "PAIR_OWNER_PID": str(os.getpid())}
        proc = subprocess.Popen(cmd.argv, env=env, stdout=log, stderr=log)
        try:
            bench.wait_ready(URL, proc, 600)
            yield check_args(tag, launch, exe)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=60)
            time.sleep(2)
            idle()


def measure(tag, origin, cells):
    path = Path(tag + ".jsonl")
    with path.open("x", encoding="utf8", newline="\n") as handle:
        for key, cell in cells.items():
            requests = cell.requests()
            log = Path(tag + ".log")
            offset = log.stat().st_size
            before, cache = boundary(PORT)
            start = time.perf_counter() - origin
            step = "client"
            try:
                result = bench.measure([URL], MODEL, requests, cell.clients, seed=cell.seed)
                stop = time.perf_counter() - origin
                step = "lengths or timings"
                summary = checked(result, cell)
                # A subsequent counter problem must not lose completed measurements.
                with Path(f"{tag}-{key}.timings").open("x", encoding="utf8") as raw:
                    raw.write(pack(result))
                after, _ = boundary(PORT, before.get(TOTALS[0], 0) + len(requests))
                total = delta(before, after)
                step = "engine abort or error"
                require(
                    not any(total.get(k) for k in ("finish_error", "finish_abort")),
                    "failed server requests including warmup",
                )
                step = "HTTP failure"
                codes = access(log, offset)
                require(set(codes) <= {"200"}, step)
            except (bench.BenchError, ValueError) as exc:
                if key not in ("A", "B", "C", "D"):
                    raise
                # No extra trials for a failed diagnostic. Keep F and flag the gap.
                failure = dict(
                    phase=key,
                    failure=f"{step}: {type(exc).__name__}",
                    begin=start,
                    end=time.perf_counter() - origin,
                )
                print(pack(failure), file=handle, flush=True)
                print(tag, key, "unavailable", failure["failure"], flush=True)
                continue
            row = dict(
                phase=key,
                begin=start,
                end=stop,
                cache=cache,
                before=before,
                after=after,
                http=codes,
                result=result,
            )
            print(pack(row), file=handle, flush=True)
            print(
                tag,
                key,
                round(summary["output_tok_s"], 1),
                "tok/s",
                total.get(TOTALS[0]),
                "including warmup",
                flush=True,
            )


def primary(exe):
    """The first DP is the upstream CLI itself, including baseline construction."""
    require(not Path("ab.json").exists(), "keep earlier ab.json")
    require(not any(trace(t).exists() for t in ("primaryd", "primaryp")), "previous starts")
    choices = launches("plan")
    c = FIXED
    args = [
        sys.executable, "-m", "lamport.cli", "bench", "ab", "plan.vllm.json",
        "--model", MODEL, "--engine-bin", exe, "--port", str(PORT),
        "--concurrency", str(c.clients), "--requests", str(c.count),
        "--prompt-tokens", str(c.inputs), "--output-tokens", str(c.outputs),
        "--seed", str(c.seed), "--startup-timeout", "600", "-o", "ab.json", "--", *COMMON,
    ]  # fmt: skip
    idle()
    env = {**os.environ, "PAIR_TRACE": "primary", "PAIR_OWNER_PID": str(os.getpid())}
    subprocess.run(args, env=env, check=True)
    idle()
    result = json.loads(Path("ab.json").read_bytes())
    for key, kind in (("baseline", "D"), ("plan", "P")):
        tag = "primary" + kind.lower()
        check_args(tag, choices[kind], exe)
        checked(result[key], c)
        check_trace(tag)
        codes = access(Path(f"ab.{key}.0.log"))
        require(set(codes) <= {"200"}, "primary HTTP failure")
        print(tag, "access log", codes, "expected", c.clients + c.count)
    match(result["comparison"], bench.compare(result["baseline"], result["plan"]))


def run(block, exe):
    if block in ("pilot", "training"):
        cells = (
            {"pilot": PILOT} if block == "pilot" else {str(i): c for i, c in enumerate(training())}
        )
        require(not Path(block + ".jsonl").exists(), "preserve earlier results")
        with server(exe, block, launches("dry")["D"]) as origin:
            measure(block, origin, cells)
        return
    i = int(block)
    cells = phases(i)
    if i == 1:
        primary(exe)
        return
    choices = launches("plan")
    for j, arm in enumerate(ORDER[i - 1], 1):
        tag = f"pair{i:02d}{j}"
        require(not Path(tag + ".jsonl").exists(), "preserve earlier results")
        with server(exe, tag, choices[arm]) as origin:
            measure(tag, origin, cells)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", help="pilot, training, 1 (stock CLI), or 2 through 10")
    p.add_argument("--engine-bin", required=True)
    a = p.parse_args()
    run(a.block, a.engine_bin)
