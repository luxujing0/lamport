"""Validate TRIGGER.md from recorded timings and launch traces without a server."""

from __future__ import annotations

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import median

from archive import compact, expand, lines, telemetry
from audit import cache_config, phase, start
from capture import access, pack
from counters import TOTALS, delta
from design import commands
from guard import require
from lamport import bench, serve
from tracecodec import decode, encode
from trigger import SIZES, assignments, control, plan_triplets

DIR = Path(__file__).resolve().parent
FILENAME = "trigger.jsonl"


def predictions(probe):
    def penalty(n):
        row = probe["projection_ms"][str(n)]
        return row["mapped"] - row["local"]

    full = penalty(1920) - penalty(14)
    return dict(long=full, middle=full * (960 - 14) / (1920 - 14))


def windows(row):
    m, o = row["meter"], row["other"]
    for r, n in ((m, 56), (o, 4)):
        require(
            len(r["times"]) == n
            and sum(r["events"]) == n
            and all(type(k) is int and k > 0 for k in r["events"]),
            "observed token count",
        )
        stamps = [r["send"], *r["times"], r["end"]]
        require(all(0 <= a <= b < math.inf for a, b in pairwise(stamps)), "client clock")
    t = m["times"]
    return dict(
        early_ms=1000 * (t[31] - t[11]),
        late_ms=1000 * (t[51] - t[31]),
        largest_gap_ms=1000 * max(b - a for a, b in pairwise(t[11:32])),
        release_ms=1000 * (o["send"] - t[11]),
        until_first_ms=1000 * (o["times"][0] - o["send"]),
        merged=sum(n > 1 for r in (m, o) for n in r["events"]),
        overlaps=t[11] < o["send"] < o["end"] < t[31],
    )


def arm_summary(block, shots, speed, covered):
    records = iter(shots)
    merged = 0
    missed, delays, counts = [], [], []
    warm_missed = []
    values = {k: [] for k in SIZES}
    for j, triplet in enumerate(plan_triplets(block)):
        for length in triplet:
            row = next(records, None)
            require(
                row and (row["index"], row["length"]) == (j, length), "missing or unordered trial"
            )
            m = windows(row)
            if j == 0:
                if not m["overlaps"]:
                    warm_missed.append(length)
                continue
            values[length].append(m)
            if not m["overlaps"]:
                missed.append([j, length])
            merged += m["merged"]
            delays.append(m["release_ms"])
            counts.append(m["largest_gap_ms"])
    require(next(records, None) is None, "extra trial")
    output = {}
    for name, length in (("middle", 959), ("long", 1919)):
        pairs = list(zip(values[length], values[13], strict=True))
        output[name] = {
            key: median(a[key] - b[key] for a, b in pairs)
            for key in ("early_ms", "late_ms", "largest_gap_ms", "until_first_ms")
        }
    return dict(
        fixed_tok_s=speed,
        complete=covered and not missed,
        missed=missed,
        warmup_missed=warm_missed,
        merged=merged,
        max_release_ms=max(delays),
        max_gap_ms=max(counts),
        **output,
    )


def effect(arms, pred):
    require(set(arms) == set("DCPHR"), "incomplete block")
    records = {}
    ok = all(a["complete"] for a in arms.values())
    for h, d in ("HD", "PC"):
        columns = {}
        for key, estimate in pred.items():
            a, b = arms[h][key], arms[d][key]
            diff = {k: a[k] - b[k] for k in a}
            diff["residual_ms"] = diff["early_ms"] - estimate
            diff["relative_error"] = diff["residual_ms"] / estimate
            columns[key] = diff
        v = columns["long"]
        ok &= (
            v["early_ms"] > 1000
            and abs(v["residual_ms"]) < abs(v["early_ms"])
            and abs(v["late_ms"]) < 100
        )
        records[h + "-" + d] = columns
    ratios = {
        p: arms[p[0]]["fixed_tok_s"] / arms[p[1]]["fixed_tok_s"] for p in ("HD", "PC", "CD", "RP")
    }
    consistent = (
        ratios["HD"] < 0.25
        and ratios["PC"] < 0.25
        and 0.8 <= ratios["CD"] <= 1.25
        and ratios["RP"] > 1
    )
    return dict(supports=ok, fixed_predictions=consistent, ratios=ratios, **records)


def score(blocks):
    require(len(blocks) == 4, "all four blocks")
    return sum(b["supports"] for b in blocks) >= 3


def export_block(block):
    for tag, _, cell in assignments(block):
        failure = Path(tag + ".failure")
        if failure.exists():
            partial = {
                ext: lines(path)
                for ext in ("jsonl", "shots")
                if (path := Path(tag + "." + ext)).is_file()
            }
            yield dict(failed=json.loads(failure.read_bytes()), partial=partial)
            continue
        (row,) = lines(Path(tag + ".jsonl"))
        fixed = compact(row, cell)
        require(expand(fixed) == row["result"], "timings did not round trip")
        trace = telemetry(tag)
        compressed = encode(trace)
        require(decode(compressed) == trace, "telemetry did not round trip")
        yield dict(
            trace=compressed,
            fixed=fixed,
            observations=lines(Path(tag + ".shots")),
            http=access(Path(tag + ".log")),
        )


def matching_pool(cache, fixed):
    blocks = (cache_config(cache), fixed)
    require(all(n is None or n == 1755 for n in blocks), "pool size")
    return None not in blocks


def check_block(block, data, pred):
    plans = {
        a: serve.load(DIR / (key + ".vllm.json")) for a, key in (("D", "baseline"), ("P", "plan"))
    }
    require(bench.baseline_launch(plans["P"]) == plans["D"], "baseline")
    report = {}
    for obj, (tag, arm, fixed) in zip(data, assignments(block), strict=True):
        if "failed" in obj:
            require(obj["failed"]["tag"] == tag and obj["failed"]["reason"], "failure record")
            report[arm] = dict(
                failed=obj["failed"],
                complete=False,
                shots=sum("index" in s for s in obj["partial"].get("shots", [])),
            )
            continue
        trace = decode(obj["trace"])
        require(trace["tag"] == tag, "launch order")
        when = start(trace, commands(control(plans, arm), "python").argv[2:])
        host = arm in "PH"
        status = trace["engine"]
        require(
            status["uva"] == host and status["amounts"] == (["0.82"] if host else []),
            "offload evidence",
        )
        require(status["cache_tokens"] == ["28,080"], "reported KV capacity")
        row = obj["fixed"]
        require(row["phase"] == "F", "fixed workload")
        limit = {"D": 256, "H": 256, "C": 30, "P": 30, "R": 14}[arm]
        m = phase(trace, row, expand(row), fixed, limit)
        begin, *shots, end = obj["observations"]
        pool = matching_pool(begin["cache"], m["blocks"])
        require(row["end"] <= begin["begin"] < end["end"], "window order")
        last = begin["begin"]
        for s in shots:
            require(last <= s["start"], "overlap between trials")
            last = s["start"] + max(s[k]["end"] for k in ("other", "meter"))
        require(last <= end["end"] + 1e-6, "last trial")
        c = delta(begin["before"], end["after"])
        expected = [42, 21 * 128 + 7 * sum(SIZES), 21 * (56 + 4), 0]
        actual = [c.get(k) for k in TOTALS[:4]]
        require(set(obj["http"]) <= {"200"}, "failed requests")
        covered = (
            pool
            and m["http"] == {"200": 90}
            and m["counters"]["finished"]["finish_length"] == 90
            and actual == expected
            and c.get("finish_length") == 42
            and not any(c.get("finish_" + k) for k in ("abort", "error"))
            and obj["http"] == {"200": 132}
        )
        result = arm_summary(block, shots, m["tok_s"], covered)
        report[arm] = dict(
            utc=when.timestamp(),
            last_s=max(end["end"], trace["samples"][-1][0]),
            counts=actual,
            pool_verified=pool,
            fixed_gaps=m["counters"]["unavailable_or_mismatched"],
            fixed_above_cap=m["sampled"].get("above_cap"),
            fixed_preemptions=m["counters"]["preemptions"],
            fixed_kv=m["sampled"].get("peak_kv"),
            http=obj["http"],
            **result,
        )
    if any("failed" in arm for arm in report.values()):
        return dict(order="".join(report), arms=report, supports=False, fixed_predictions=None)
    return dict(order="".join(report), arms=report, **effect(report, pred))


def replay(data):
    pred = predictions(json.loads((DIR / "prediction.json").read_bytes()))
    require(len(data) == 20, "start count")
    blocks = [check_block(i + 1, data[i * 5 : i * 5 + 5], pred) for i in range(4)]
    last = 0
    for block in blocks:
        for arm in block["arms"].values():
            if "failed" in arm:
                continue
            require(arm["utc"] > last, "overlapping starts")
            last = arm["utc"] + arm["last_s"]
    return dict(prediction_ms=pred, blocks=blocks, passes=score(blocks))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", action="store_true")
    args = cli.parse_args()
    if args.export:
        rows = [row for i in range(1, 5) for row in export_block(i)]
        replay(rows)
        with Path(FILENAME).open("x", encoding="utf8", newline="\n") as out:
            for row in rows:
                print(pack(row), file=out)
    else:
        print(json.dumps(replay(lines(DIR / FILENAME)), indent=2, allow_nan=False))
