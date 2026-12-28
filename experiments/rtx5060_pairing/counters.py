"""A small allowlist for the single-engine vLLM Prometheus text endpoint."""

from __future__ import annotations

import http.client
import math
import re
import time

from guard import require

GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
TOTALS = (
    "request_success_total", "prompt_tokens_total", "generation_tokens_total",
    "num_preemptions_total", "prefix_cache_hits_total", "prefix_cache_queries_total",
    "prompt_tokens_cached_total",
)  # fmt: skip
TIMES = (
    "time_to_first_token_seconds", "request_queue_time_seconds", "request_prefill_time_seconds",
    "request_decode_time_seconds", "request_prefill_kv_computed_tokens",
)  # fmt: skip
FINISH = ("finish_length", "finish_stop", "finish_abort", "finish_error", "finish_repetition")
STEPS = ("iteration_tokens_total_count", "iteration_tokens_total_sum")
COUNTERS = (
    TOTALS
    + FINISH
    + STEPS
    + tuple(name + suffix for name in TIMES for suffix in ("_count", "_sum"))
)
CACHE = (
    "block_size", "num_gpu_blocks", "cache_dtype", "enable_prefix_caching",
    "kv_cache_memory_bytes", "gpu_memory_utilization", "num_gpu_blocks_override",
)  # fmt: skip


def parse(text):
    out = {}
    cache = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        key = re.split(r"[{\s]", line[5:], maxsplit=1)[0]
        if key == "cache_config_info":
            require(not cache, "multiple cache descriptions")
            labels = dict(re.findall(r'(\w+)="([^"]*)"', line))
            cache = {k: labels[k] for k in CACHE if k in labels}
        elif key in COUNTERS or key in GAUGES:
            require(key not in GAUGES or key not in out, "multiple engines")
            x = float(line.rsplit(None, 1)[1])
            require(math.isfinite(x) and x >= 0, "invalid counter")
            out[key] = out.get(key, 0) + x
            if key == TOTALS[0]:
                reason = re.search(r'finished_reason="([a-z]+)"', line)
                if reason and (name := "finish_" + reason[1]) in FINISH:
                    out[name] = out.get(name, 0) + x
    return out, cache


def read(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/metrics")
        res = conn.getresponse()
        if res.status == 200:
            return parse(res.read().decode())
    except (OSError, http.client.HTTPException, ValueError):
        pass
    finally:
        conn.close()
    return {}, {}


def boundary(port, target=0):
    """Allow the asynchronously exported counters to catch up. Timing is already over."""
    deadline = time.monotonic() + 5
    while True:
        row, cache = read(port)
        if row.get(TOTALS[0], -1) >= target or time.monotonic() >= deadline:
            return row, cache
        time.sleep(0.2)


def delta(before, after):
    return {k: after[k] - before[k] for k in COUNTERS if k in before and k in after}
