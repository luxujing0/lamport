"""Before scoring, refit on the 12 training cells and record the planner's choices.

Run in a separate work directory. The stock CLI produces the scored plan.
The other workload files below are counterfactuals, never launch inputs.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import date
from itertools import product
from pathlib import Path

from design import BLOCK, FIXED, LIMIT, MODEL, POOL, checked, commands, match, training
from guard import require
from hardware import MACHINE, PROFILE, dump
from lamport import bench, planner, serve

CALIBRATION = Path("calibrations/public") / f"{MACHINE}.vllm.calib.yaml"
ARGS = [
    "--model", MODEL, "--machine", PROFILE.as_posix(), "--mode", "engine", "--engine", "vllm",
    "--concurrency", str(FIXED.clients), "--context", str(LIMIT), "--max-model-len", str(LIMIT),
    "--weights", "bf16", "--kv", "bf16", "--compute", "bf16",
]  # fmt: skip
CLI = [sys.executable, "-m", "lamport.cli"]


def points(rows, revision, day):
    require(re.fullmatch("[a-f0-9]{40}", revision), "published training commit")
    base = f"https://github.com/luxujing0/lamport/blob/{revision}/experiments/rtx5060_pairing"
    result = []
    for i, (row, cell) in enumerate(zip(rows, training(), strict=True), 1):
        require(row["phase"] == str(i - 1), "training order")
        checked(row["result"], cell)
        # Preserve the published binary64 value across Python versions of sum().
        tpot = row["result"]["summary"]["tpot_s"]["mean"]
        result.append(
            dict(
                id=f"pairing-{cell.seed}",
                source=dict(
                    kind="open-benchmark",
                    url=f"{base}/training.jsonl#L{i}",
                    date=date.fromisoformat(day).isoformat(),
                    evidence="raw-file",
                ),
                engine="vllm",
                engine_version="0.34.0+cu132",
                model=Path(MODEL).name,
                machine=MACHINE,
                tp=1,
                dp=1,
                pp=1,
                weight_format="bf16",
                kv_format="bf16",
                metric="tpot",
                statistic="mean",
                unit="s",
                value=tpot,
                concurrency=cell.clients,
                isl=cell.inputs,
                osl=cell.outputs,
                single_batch=False,
            )
        )
    return {"points": result}


def demand(pairs, c, block_bytes):
    """Exact count over independent decode ages, unconstrained and without prefill.

    A slot with output O contributes O equally likely states. At step a,
    before the new output, it holds prompt+a tokens, a=0,...,O-1.
    """
    states = [p + a for p, o in pairs for a in range(o)]
    histogram = Counter((n + BLOCK - 1) // BLOCK for n in states)
    counts = {0: 1}
    for _ in range(c):
        nxt = Counter()
        for used, count in counts.items():
            for size, freq in histogram.items():
                nxt[used + size] += count * freq
        counts = nxt
    total = len(states) ** c
    require(sum(counts.values()) == total, "batch distribution")
    usable = POOL // block_bytes - 1  # one vLLM null block
    return dict(
        continuous_tokens=sum(states) / len(states) + 0.5,
        mean_batch_blocks=sum(k * n for k, n in counts.items()) / total,
        usable_blocks=usable,
        overflow_probability=sum(n for k, n in counts.items() if k > usable) / total,
    )


def plan(**kwargs):
    result = planner.plan(
        MODEL,
        PROFILE.as_posix(),
        mode="engine",
        engines=["vllm"],
        max_model_len=LIMIT,
        weight_format="bf16",
        compute_format="bf16",
        kv_format="bf16",
        calibration=CALIBRATION,
        **kwargs,
    )
    require(result is not None, "no feasible plan")
    return result


def forecasts():
    config = json.loads((Path(MODEL) / "config.json").read_bytes())
    block_bytes = (
        BLOCK
        * 2
        * 2
        * config["num_hidden_layers"]
        * config["num_key_value_heads"]
        * config["head_dim"]
    )
    prompts, outputs = [256, 1792], [32, 224]
    mixtures = dict(
        together=[[256, 32], [1792, 224]],
        apart=[[256, 224], [1792, 32]],
        independent=[list(pair) for pair in product(prompts, outputs)],
    )
    result = {}
    for c, label in product((30, 8), mixtures):
        pairs = mixtures[label]
        spec = dict(schema="workload-v1", concurrency=c, source="assumed")
        if label == "independent":
            spec.update(prompt_tokens={"samples": prompts}, output_tokens={"samples": outputs})
        else:
            spec["requests"] = pairs
        filename = Path(f"mix-{label}-{c}.yaml")
        filename.write_bytes(dump(spec))
        ref = plan(workload=filename)
        result[filename.stem] = dict(
            inputs=spec,
            demand=demand(pairs, c, block_bytes),
            lamport=ref["ir"]["provenance"]["workload"],
            args=ref["launch"]["vllm"]["args"],
        )
    return dict(bytes_per_block=block_bytes, mixes=result)


def refit(revision, day):
    """Rebuild training input and refit without a server, checkpoint or network."""
    require(not CALIBRATION.exists() and not Path("plan.json").exists(), "use a clean directory")
    rows = [json.loads(s) for s in Path("training.jsonl").read_bytes().splitlines()]
    Path("corpus.yaml").write_bytes(dump(points(rows, revision, day)))
    CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    fit = subprocess.check_output(
        [
            *CLI,
            "calibrate",
            "public",
            "corpus.yaml",
            "--machine",
            MACHINE,
            "--engine",
            "vllm",
            "--params",
            "bw",
            "--held-out",
            "--json",
            "-o",
            CALIBRATION.as_posix(),
        ]
    )
    obj = json.loads(fit)
    require(obj["points"] == 12 and obj["dropped_infeasible"] == 0, "all training cells")
    Path("fit.json").write_bytes(dump(obj))
    subprocess.run([*CLI, "plan", *ARGS, "--calibration", "public", "-o", "plan.json"], check=True)
    ref = plan(concurrency=FIXED.clients, context=LIMIT)
    match(json.loads(Path("plan.json").read_bytes()), ref["ir"])
    launch = serve.load("plan.vllm.json")
    match(launch, ref["launch"]["vllm"])
    baseline = bench.baseline_launch(launch)
    serve.validate(baseline)
    Path("baseline.vllm.json").write_bytes(dump(baseline))
    argv = {k: commands(v, "python").argv[2:] for k, v in {"D": baseline, "P": launch}.items()}
    Path("argv.json").write_bytes(dump(argv))
    Path("admission.json").write_bytes(dump(ref.get("admission")))
    Path("forecasts.json").write_bytes(dump(forecasts()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-revision")
    parser.add_argument("--utc-date")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    if args.dry:
        subprocess.run([*CLI, "plan", *ARGS, "-o", "dry.json"], check=True)
    else:
        refit(args.training_revision, args.utc_date)
