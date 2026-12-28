"""Pre-specified repeat-start inference. Input arms are validated bench.measure results."""

from __future__ import annotations

import math
import random
from statistics import fmean

from lamport import bench

ORDERS = ("DP", "PD", "DD", "PD", "DP", "DP", "PD", "DD", "PD", "DP")
DRAWS = 20_000
SEED = 50601


def trimmed(result):
    """Generated tokens in completions C+1 to N-C over t[N-C] - t[C] (one-based)."""
    c = result["concurrency"]
    rows = sorted(result["records"], key=lambda r: r["end_s"])
    if c <= 0 or len(rows) <= 2 * c:
        raise ValueError("no interior completions")
    seconds = rows[-c - 1]["end_s"] - rows[c - 1]["end_s"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid completion interval")
    return sum(r["generated"] for r in rows[c:-c]) / seconds


def _pair(index, pair):
    order = pair["order"]
    base, plan = pair["first"], pair["second"]
    if order == "PD":
        base, plan = plan, base
    # DD retains the second/first direction. Recompute stock time-window ratios for F.
    comparison = bench.compare(base["F"], plan["F"])
    if comparison["warnings"]:
        raise ValueError(comparison["warnings"])
    stock = comparison["metrics"]["output_tok_s"]
    ratios = {"F": stock["ratio"]}
    interior = {"F": trimmed(plan["F"]) / trimmed(base["F"])}
    row = dict(
        pair=index,
        order=order,
        ratio=ratios,
        trimmed_ratio=interior,
        window_ci95=bench.finite(stock["ci95"]),
    )
    if index == 1:
        return row
    for phase in "ABCD":
        if base.get(phase) is None or plan.get(phase) is None:
            continue
        a, b = base[phase], plan[phase]
        ratios[phase] = b["summary"]["output_tok_s"] / a["summary"]["output_tok_s"]
        interior[phase] = trimmed(b) / trimmed(a)
    if len(ratios) == 5:
        row["contrast"] = {
            prefix + load: math.log(values[apart]) - math.log(values[together])
            for prefix, values in (("", ratios), ("trimmed_", interior))
            for load, together, apart in (("high", "A", "B"), ("low", "C", "D"))
        }
    return row


def _summary(rows, *, geometric=False):
    """One draw of indices per replicate shared across all columns, including high and low."""
    groups = {order: [v for o, v in rows if o == order] for order in ("DP", "PD", "DD")}

    def scale(x):
        return math.exp(x) if geometric else x

    def balanced(dp, pd, key):
        return scale((fmean(x[key] for x in dp) + fmean(x[key] for x in pd)) / 2)

    rng = random.Random(SEED)
    samples = {key: [] for key in rows[0][1]}
    for _ in range(DRAWS):
        dp, pd = (rng.choices(g, k=len(g)) for g in (groups["DP"], groups["PD"]))
        for key, draws in samples.items():
            draws.append(balanced(dp, pd, key))

    estimates = {}
    for key, draws in samples.items():
        by_order = {order: scale(fmean(x[key] for x in g)) for order, g in groups.items()}
        estimates[key] = dict(
            **by_order,
            estimate=balanced(groups["DP"], groups["PD"], key),
            ci95=[bench.percentile(draws, p) for p in (2.5, 97.5)],
        )
    return estimates


def _decision(high, low, controls):
    """Direction of the high-load interaction only. No attribution to a particular flag."""
    reasons = []
    if high["DP"] * high["PD"] < 0:
        reasons.append("sign reversal by order")
    if high["ci95"][0] <= 0 <= high["ci95"][1]:
        reasons.append("interval includes zero")
    if abs(high["estimate"]) <= max(abs(x) for x in (low["estimate"], *controls)):
        reasons.append("not larger than controls")
    if reasons:
        return "inconclusive", reasons
    return ("negative" if high["estimate"] < 0 else "positive"), []


def analyze(pairs):
    """Plan/default or DD second/first output tok/s ratios and apart-minus-together log ratios."""
    if tuple(p["order"] for p in pairs) != ORDERS:
        raise ValueError("expected the ten registered launch orders")
    rows = [_pair(i, p) for i, p in enumerate(pairs, 1)]
    fixed = [
        (
            r["order"],
            dict(throughput=math.log(r["ratio"]["F"]), trimmed=math.log(r["trimmed_ratio"]["F"])),
        )
        for r in rows
    ]
    missing = [r["pair"] for r in rows[1:] if "contrast" not in r]
    diagnostic = None
    if missing:
        decision, reasons = "inconclusive", ["missing diagnostic pair"]
    else:
        diagnostic = _summary([(r["order"], r["contrast"]) for r in rows[1:]])
        controls = [r["contrast"]["high"] for r in rows if r["order"] == "DD"]
        decision, reasons = _decision(diagnostic["high"], diagnostic["low"], controls)
    return dict(
        pairs=rows,
        bootstrap=dict(seed=SEED, draws=DRAWS, unit="launch pair within order"),
        fixed=_summary(fixed, geometric=True),
        diagnostic=diagnostic,
        missing=missing,
        decision=decision,
        reasons=reasons,
    )
