"""Offline checks, from public training provenance through the 20 independent starts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from archive import expand, lines
from audit import phase, start
from design import (
    FIXED,
    LIMIT,
    MODEL,
    ORDER,
    PILOT,
    checked,
    checked_policy,
    commands,
    match,
    phases,
    training,
)
from forecast import CALIBRATION, points
from guard import require
from hardware import BASE, PROFILE, dump, machine
from inference import analyze
from lamport import bench, public, serve
from prediction import forecast
from tracecodec import decode

DIR = Path(__file__).resolve().parent


def read(name):
    return json.loads((DIR / name).read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refit(revision, day):
    """Fresh directory, with just the recorded training observations and source files."""
    with TemporaryDirectory() as folder:
        scratch = Path(folder)
        for src, name in (
            (DIR, PROFILE),
            (BASE, Path(MODEL) / "config.json"),
            (DIR, Path("training.jsonl")),
        ):
            path = scratch / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / name, path)
        subprocess.run(
            [
                sys.executable,
                str(DIR / "forecast.py"),
                "--training-revision",
                revision,
                "--utc-date",
                day,
            ],
            cwd=scratch,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        match(
            yaml.safe_load((scratch / CALIBRATION).read_bytes()),
            yaml.safe_load((DIR / CALIBRATION).read_bytes()),
        )
        for name in ("fit", "plan", "plan.vllm", "baseline.vllm", "admission", "forecasts", "argv"):
            got, want = json.loads((scratch / f"{name}.json").read_bytes()), read(f"{name}.json")
            if "provenance" in got:
                # Floating-point roundoff in a regenerated fit may change its byte digest.
                require(
                    got["provenance"].pop("calibration") == digest(scratch / CALIBRATION),
                    "regenerated calibration",
                )
                want["provenance"].pop("calibration")
            match(got, want)


def setup(*, rebuild=False):
    require(dump(machine(read("link.json"))) == (DIR / PROFILE).read_bytes(), "machine inputs")
    provenance = read("freeze.json")
    revision, day = provenance["training_revision"], provenance["utc_date"]
    for path, sha in provenance["sha256"].items():
        require(digest(DIR / path) == sha, f"frozen input {path}")
    rows = lines(DIR / "training.jsonl")
    require(points(rows, revision, day) == read("corpus.yaml"), "changed training input")
    fit = read("fit.json")
    calibration = yaml.safe_load((DIR / CALIBRATION).read_bytes())
    data = public.corpus_sha256(public.load_corpus(DIR / "corpus.yaml"))
    require(fit["data_sha256"] == data == calibration["data_sha256"], "corpus provenance")
    require(set(fit["estimates"]) == {"bw"} and fit["points"] == 12, "fit")
    require(len(fit["errors"]["held_out"]["points"]) == 12, "training folds")
    launches = {"D": read("baseline.vllm.json"), "P": serve.load(DIR / "plan.vllm.json")}
    match(bench.baseline_launch(launches["P"]), launches["D"])
    match(bench.baseline_launch(read("dry.vllm.json"))["args"], launches["D"]["args"])
    ir = read("plan.json")
    require(ir["provenance"] == launches["P"]["provenance"], "IR and launch")
    for key, path in (
        ("calibration", DIR / CALIBRATION),
        ("machine_sha256", DIR / PROFILE),
        ("config_sha256", BASE / MODEL / "config.json"),
    ):
        require(ir["provenance"][key] == digest(path), key)
    settings = {arm: read(f"settings-{arm}.json") for arm in launches}
    cap = checked_policy(read("admission.json"), launches, settings)
    require(ir["provenance"]["workload"] == dict(concurrency=cap, mean_context=LIMIT), "plan")
    argv = read("argv.json")
    for arm, launch in launches.items():
        match(argv[arm], commands(launch, "python").argv[2:])
    (pilot,) = lines(DIR / "pilot.jsonl")
    for filename, series, cells in (
        ("pilot", [pilot], [PILOT]),
        ("training", rows, training()),
    ):
        trace = read(filename + "-trace.json")
        start(trace, argv["D"])
        for row, cell in zip(series, cells, strict=True):
            phase(trace, row, row["result"], cell, cap)
    if rebuild:
        refit(revision, day)
    return launches, argv, cap


def official(launches):
    ab = read("ab.json")
    require(
        ab["requests_from"] == dict(prompt_tokens=FIXED.inputs, output_tokens=FIXED.outputs),
        "CLI lengths",
    )
    for kind, arm in (("baseline", "D"), ("plan", "P")):
        expected = {k: launches[arm][k] for k in ("args", "env", "replicas")}
        match(ab[kind]["launch"], expected)
        checked(ab[kind], FIXED)
    match(ab["comparison"], bench.compare(ab["baseline"], ab["plan"]))
    require(not ab["comparison"]["warnings"], "incomplete primary")
    return ab


def replay(*, rebuild=False):
    launches, argv, cap = setup(rebuild=rebuild)
    calculated = forecast(read("link.json"), read("paths.json"))
    match(read("prediction.json"), json.loads(json.dumps(calculated)))
    ab = official(launches)
    telemetry = iter(lines(DIR / "telemetry.jsonl"))
    records = iter(lines(DIR / "observations.jsonl"))
    pairs, details = [], []
    previous = None
    for i, order in enumerate(ORDER, 1):
        pair = {"order": order}
        for j, (position, arm) in enumerate(zip(("first", "second"), order, strict=True), 1):
            trace = decode(next(telemetry))
            tag = "primary" + arm.lower() if i == 1 else f"pair{i:02d}{j}"
            require(trace["tag"] == tag, "launch order")
            now = start(trace, argv[arm])
            require(previous is None or now > previous, "overlapping starts")
            last = trace["samples"][-1][0]
            if i == 1:
                require(set(trace["http"]) <= {"200"}, "primary HTTP failure")
                for _, kind, values in trace["samples"]:
                    if kind == "poll":
                        require(not any(values[9:11]), "server abort or error")
                pair[position] = {"F": ab["baseline" if j == 1 else "plan"]}
            else:
                prior_end = 0
                results = {}
                for key, cell in phases(i).items():
                    row = next(records)
                    require((row["tag"], row["phase"]) == (tag, key), "phase order")
                    require(prior_end < row["begin"], "overlapping phases")
                    if "failure" in row:
                        require(key != "F" and row["failure"], "invalid diagnostic failure")
                        prior_end = row["end"]
                        details.append(
                            dict(pair=i, arm=arm, position=j, phase=key, failure=row["failure"])
                        )
                        continue
                    result = expand(row)
                    audit = phase(trace, row, result, cell, cap)
                    details.append(dict(pair=i, arm=arm, position=j, phase=key, **audit))
                    results[key] = result
                    prior_end = row["end"]
                last = max(last, prior_end)
                pair[position] = results
            previous = now + timedelta(seconds=last)
        pairs.append(pair)
    require(next(telemetry, None) is None and next(records, None) is None, "extra observations")
    return analyze(pairs), details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", action="store_true", help="check the pre-A/B evidence only")
    parser.add_argument("--refit", action="store_true", help="recalibrate and replan on CPU")
    parser.add_argument("--details", action="store_true", help="also print 90 phase audits")
    args = parser.parse_args()
    if args.before:
        _, _, cap = setup(rebuild=args.refit)
        calculated = forecast(read("link.json"), read("paths.json"))
        match(read("prediction.json"), json.loads(json.dumps(calculated)))
        print(json.dumps(dict(slots=cap, predicted_ms=calculated["tpot_delta_ms"]), indent=2))
        sys.exit(0)
    stats, audit = replay(rebuild=args.refit)
    print(
        json.dumps(
            dict(stats=stats, phases=audit) if args.details else stats, indent=2, allow_nan=False
        )
    )
