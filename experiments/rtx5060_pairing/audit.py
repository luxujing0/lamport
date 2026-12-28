"""Relate the client measurements to the scheduler without changing the timing sample."""

from __future__ import annotations

import itertools
import math
from datetime import datetime
from statistics import fmean, median

from counters import FINISH, STEPS, TIMES, TOTALS, delta
from design import BLOCK, POOL, checked
from guard import require, safe, start_ready


def cache_config(info):
    if not info:
        return None
    require(int(info["block_size"]) == BLOCK, "block size")
    require(info["enable_prefix_caching"] == "False", "prefix caching")
    require(int(info["kv_cache_memory_bytes"]) == POOL, "pool")
    require(info["num_gpu_blocks_override"] == "None", "block override")
    return int(info["num_gpu_blocks"])


def start(launch, argv):
    require(launch["args"] == argv and launch["device"] == "0", "effective launch")
    require(start_ready(launch["before"]), "launch conditions")
    now = datetime.fromisoformat(launch["utc"])
    require(now.utcoffset().total_seconds() == 0, "UTC clock")
    last = 0
    for t, kind, v in launch["samples"]:
        require(last <= t < math.inf, "sample order")
        last = t
        if kind == "gpu":
            safe(v)
        elif kind == "cache":
            cache_config(v)
        else:
            require(kind == "poll" and len(v) == 7 + len(FINISH), "telemetry schema")
            require(v[2] is None or 0 <= v[2] <= 1, "fraction of cache in use")
    return now


def server(before, after, cell):
    """Keep counter coverage separate. A missing counter cannot veto a timing result."""
    counts = delta(before, after)
    requests = cell.requests()
    n = len(requests)
    expected = [n, sum(q.prompt_tokens for q in requests), sum(q.output_tokens for q in requests)]
    gaps = []
    for key, target in zip(TOTALS[:3], expected, strict=True):
        if counts.get(key) != target:
            gaps.append(key)
    if counts.get("finish_length") != n:
        gaps.append("finish_length")
    means = {}
    for feature in TIMES:
        count, total = (counts.get(feature + suffix) for suffix in ("_count", "_sum"))
        if count == n and total is not None and total >= 0:
            means[feature] = total / n
        else:
            gaps.append(feature)
    return dict(
        requests=n,
        prompt=expected[1],
        generated=expected[2],
        finished={key: counts.get(key) for key in FINISH},
        preemptions=counts.get(TOTALS[3]),
        step_reports=counts.get(STEPS[0]),
        step_tokens=counts.get(STEPS[1]),
        hits=counts.get(TOTALS[4]),
        means=means,
        unavailable_or_mismatched=gaps,
    )


def samples(trace, begin, end, cap):
    """The denominators here are polls inside a phase, including warmups and drain."""
    part = [(t, k, v) for t, k, v in trace["samples"] if begin <= t <= end]
    polls = [(t, v) for t, k, v in part if k == "poll" and None not in v[:3]]
    gpu = [v for _, k, v in part if k == "gpu"]
    ts = [begin, *(t for t, _ in polls), end]
    out = dict(polls=len(polls), largest_gap_s=max(b - a for a, b in itertools.pairwise(ts)))
    if polls:
        running = [v[0] for _, v in polls]
        out.update(
            peak_running=max(running),
            above_cap=sum(r > cap for r in running),
            peak_waiting=max(v[1] for _, v in polls),
            peak_kv=max(v[2] for _, v in polls),
            mean_running=fmean(running),
            mean_waiting=fmean(v[1] for _, v in polls),
        )
    if gpu:
        out.update(
            max_deg_c=max(r["deg_c"] for r in gpu),
            min_gpu_free_mb=min(r["gpu_free_mb"] for r in gpu),
        )
        for k in ("watts", "core_mhz", "mem_mhz"):
            values = [r[k] for r in gpu if r.get(k) is not None]
            if values:
                out["median_" + k] = median(values)
    return out


def phase(trace, row, result, cell, cap):
    summary = checked(result, cell)
    require(set(row["http"]) <= {"200"}, "failed HTTP response")
    counts = server(row["before"], row["after"], cell)
    require(
        not any(counts["finished"].get(k) for k in ("finish_error", "finish_abort")),
        "server failure",
    )
    begin, end = row["begin"], row["end"]
    require(0 <= begin < end and summary["duration_s"] <= end - begin, "measurement clock")
    return dict(
        tok_s=summary["output_tok_s"],
        ttft_s=summary["ttft_s"]["p50"],
        tpot_s=summary["tpot_s"]["mean"],
        blocks=cache_config(row["cache"]),
        http=row["http"],
        counters=counts,
        sampled=samples(trace, begin, end, cap),
    )
