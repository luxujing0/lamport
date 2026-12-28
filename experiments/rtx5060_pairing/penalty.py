"""Test the advance forecasts in PREDICTIONS.md, including the two null differences."""

from __future__ import annotations

import json
from statistics import fmean

from archive import expand, lines
from design import ORDER, match
from guard import require
from prediction import forecast
from replay import DIR, read


def difference(d, p):
    def metric(s):
        return dict(
            mean_tpot=s["tpot_s"]["mean"] * 1000,
            median_ttft=s["ttft_s"]["p50"] * 1000,
            tail_ttft=s["ttft_s"]["p99"] * 1000,
            elapsed_per_output=1000 / s["output_tok_s"],
        )

    left, right = metric(d["summary"]), metric(p["summary"])
    return {k: right[k] - left[k] for k in left}


def contrast(runs, pred):
    """Positive residual means the measured slowdown exceeded the prediction."""
    require(tuple(order for order, _, _ in runs) == tuple(ORDER), "orders")
    estimates = pred["tpot_delta_ms"]
    rows = []
    for i, (order, first, second) in enumerate(runs, 1):
        d, p = (second, first) if order == "PD" else (first, second)
        delta = difference(d, p)
        row = dict(pair=i, order=order, delta_ms=delta)
        if order != "DD":
            errors = {k: delta["mean_tpot"] - v for k, v in estimates.items()}
            absolute = {k: abs(v) for k, v in errors.items()}
            row["residual_ms"] = errors
            row["absolute_ms"] = absolute
            row["elapsed_residual_ms"] = delta["elapsed_per_output"] - pred["shared_ms_per_output"]
            row["closer"] = absolute["with_prefill"] < min(
                v for k, v in absolute.items() if k != "with_prefill"
            )
        rows.append(row)

    scored = [r for r in rows if "closer" in r]
    wins = sum(r["closer"] for r in scored)
    by_order = {}
    for order in ("DP", "PD", "DD"):
        group = [r for r in rows if r["order"] == order]
        by_order[order] = {
            key: fmean(r["delta_ms"][key] for r in group) for key in rows[0]["delta_ms"]
        }
    return dict(
        pairs=rows,
        by_order_ms=by_order,
        closer=wins,
        meets_six_of_eight=wins >= 6,
        mean_absolute_ms={k: fmean(r["absolute_ms"][k] for r in scored) for k in estimates},
    )


def main():
    pred = read("prediction.json")
    match(pred, json.loads(json.dumps(forecast(read("link.json"), read("paths.json")))))
    ab = read("ab.json")
    pairs = [("DP", ab["baseline"], ab["plan"])]
    rest = [r for r in lines(DIR / "observations.jsonl") if r["phase"] == "F"]
    tags = [f"pair{i:02d}{j}" for i in range(2, 11) for j in (1, 2)]
    require([r["tag"] for r in rest] == tags, "fixed starts")
    for order, a, b in zip(ORDER[1:], rest[::2], rest[1::2], strict=True):
        pairs.append((order, expand(a), expand(b)))
    print(json.dumps(contrast(pairs, pred), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
