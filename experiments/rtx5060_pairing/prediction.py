"""Fixed before serving. Convert the shape probe to testable latency forecasts."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median

from hardware import SIZES, rates
from paths import NBYTES, summary


def forecast(link, timings):
    samples = summary(timings)
    bulk = NBYTES * 1000 / median(rates(link)[max(SIZES)])

    def cost(n, path):
        return samples[n][path] - samples[n]["local"]

    small = mean(cost(n, "mapped") for n in (13, 14))
    large = cost(1920, "mapped")
    staged = mean(cost(n, "staged") for n in (13, 14))

    def shared(batch):
        # For a slot already decoding, each *other* slot brings one
        # prompt per 128 output steps. At most one whole prompt fits.
        return small + (batch - 1) / 128 * (large - small)

    return dict(
        matrix_bytes=NBYTES,
        projection_ms=samples,
        tpot_delta_ms=dict(
            bulk=bulk,
            staged=staged,
            small=small,
            with_prefill=mean(shared(b) for b in (13, 14)),
        ),
        sensitivity_ms=[shared(b) for b in (13, 14)],
        prefill_delta_ms=large,
        shared_ms_per_output=mean((large + (128 / b - 1) * small) / 128 for b in (13, 14)),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            forecast(*(json.loads(Path(f"{f}.json").read_bytes()) for f in ("link", "paths"))),
            allow_nan=False,
            indent=2,
        )
    )
