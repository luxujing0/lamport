"""Inputs and timing checks shared by the capture and the CPU-only replay."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import product

from guard import require
from lamport import bench, serve

HOST = "127.0.0.1"
PORT = 25061
URL = f"http://{HOST}:{PORT}"
MODEL = "models/qwen3-0.6b-base"
POOL = 3 << 30
BLOCK = 16
LIMIT = 2048
COMMON = [
    "--host", HOST, "--gpu-memory-utilization", "0.60", "--enforce-eager",
    "--attention-backend", "TRITON_ATTN", "--no-enable-prefix-caching",
    "--block-size", str(BLOCK), "--kv-cache-memory-bytes", str(POOL),
]  # fmt: skip
ORDER = ["DP", "PD", "DD", "PD", "DP", "DP", "PD", "DD", "PD", "DP"]
ROTATE = ("ABCD", "BADC", "CDAB", "DCBA")


@dataclass(frozen=True)
class Cell:
    clients: int
    count: int
    seed: int
    inputs: int = 0
    outputs: int = 0
    apart: bool = False

    def requests(self):
        n = self.clients + self.count
        if self.inputs:
            return bench.requests_from(
                n,
                self.seed,
                prompt_tokens=self.inputs,
                output_tokens=self.outputs,
                max_model_len=LIMIT,
            )[0]
        rng = random.Random(self.seed)
        requests = []
        for size in (self.clients, self.count):
            prompts = [256, 1792] * (size // 2)
            rng.shuffle(prompts)
            for p in prompts:
                long = (p == 1792) != self.apart
                requests.append(bench.Request(p, 224 if long else 32))
        return requests


PILOT = Cell(2, 6, 5060, 57, 13)
FIXED = Cell(30, 150, 506030, 1920, 128)


def training():
    grid = list(product((1, 3, 6, 10), (128, 640, 1408)))
    random.Random(5060).shuffle(grid)
    return [Cell(c, max(20, 4 * c), 50100 + i, p, 64) for i, (c, p) in enumerate(grid)]


def phases(pair):
    require(1 <= pair <= len(ORDER), "pair number")
    cells = {"F": FIXED}
    if pair > 1:
        for key in ROTATE[(pair - 2) % 4]:
            c, n = (30, 120) if key in "AB" else (8, 48)
            cells[key] = Cell(c, n, 60000 + 100 * pair + c, apart=key in "BD")
    return cells


def commands(launch, exe):
    serve.validate(launch)
    require(launch["engine"] == "vllm" and launch["realisable"], "engine launch")
    require(launch["replicas"] == launch["devices_per_replica"] == 1, "single device")
    (cmd,) = serve.commands(launch, MODEL, COMMON, port=PORT, engine_bin=exe, base_env={})
    return cmd


def checked_policy(decision, launches, settings):
    """Accept only the registered resident choice or the reviewed offload alternative."""
    require(decision and decision["clients"] == FIXED.clients, "admission policy")
    choice = decision["chosen"]
    require(choice in ("resident", "offload") and choice in decision, "unknown plan")
    cap = decision[choice]["slots"]
    match(bench.baseline_launch(launches["P"]), launches["D"])
    args = list(launches["P"]["args"])
    i = args.index("--max-num-seqs")
    require(args.pop(i + 1) == str(cap), "planner slot limit")
    args.pop(i)
    if choice == "resident":
        require(0 < cap < FIXED.clients, "resident cap")
    else:
        require(cap == FIXED.clients, "offload slots")
        size = decision["offload"]["offloaded_weight_bytes"] / 2**30
        gib = f"{size:.2f}"
        require(gib == "0.82" and args[-2:] == ["--cpu-offload-gb", gib], "offload budget")
        del args[-2:]
        match(
            settings["P"]["offload"],
            dict(kind="UVAOffloader", budget=int(float(gib) * 2**30), pinned=True, mapped=True),
        )
        match(
            settings["D"]["offload"],
            dict(kind="NoopOffloader", budget=0, pinned=False, mapped=False),
        )
        d, p = (dict(settings[k]["scheduler_config"]) for k in "DP")
        require(d.pop("max_num_seqs") >= cap == p.pop("max_num_seqs"), "slot settings")
        match(d, p)
        for field in ("model_config", "cache_config", "parallel_config"):
            match(settings["P"][field], settings["D"][field])
    require(args == launches["D"]["args"], "unexpected additional planner flags")
    for arm, launch in launches.items():
        resolved = settings[arm]
        match(resolved["argv"], commands(launch, "python").argv[2:])
        require(resolved["version"] == "0.34.0+cu132", "vLLM distribution")
        require(resolved["module"] == "0.34.0", "vLLM module")
        model, cache = resolved["model_config"], resolved["cache_config"]
        require(model["max_model_len"] == LIMIT and model["enforce_eager"], "model settings")
        require(not cache["enable_prefix_caching"], "prefix reuse")
        require(cache["kv_cache_memory_bytes"] == POOL and cache["block_size"] == BLOCK, "KV pool")
    require(settings["P"]["scheduler_config"]["max_num_seqs"] == cap, "resolved slot limit")
    return cap


def match(got, want):
    """Permit last-place differences, not missing values or non-finite measurements."""
    if isinstance(want, float):
        require(math.isclose(got, want, rel_tol=1e-10, abs_tol=1e-12), "replayed value")
    elif isinstance(want, dict):
        require(got.keys() == want.keys(), "replayed fields")
        for key in want:
            match(got[key], want[key])
    elif isinstance(want, list):
        for x, y in zip(got, want, strict=True):
            match(x, y)
    else:
        require(got == want, "replayed field")


def checked(result, cell):
    require(result["schema"] == "bench-result-v1", "benchmark schema")
    require(result["model"] == MODEL and result["urls"] == [URL], "endpoint")
    require(result["warmup"] == result["concurrency"] == cell.clients, "clients")
    require(result["seed"] == cell.seed, "prompt seed")
    records = [bench.Record(**r) for r in result["records"]]
    require(len(records) == cell.count, "request count")
    for r, q in zip(records, cell.requests()[cell.clients :], strict=True):
        require(r.ok and r.prompt_tokens == q.prompt_tokens, "request or prompt")
        require(r.generated == r.output_tokens == q.output_tokens, "output length")
        require(0 <= r.start_s < r.first_s < r.end_s < math.inf, "request timing")
    summary = bench.summarise(records)
    match(result["summary"], summary)
    return summary
