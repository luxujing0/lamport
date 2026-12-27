# RTX 5060 Laptop GPU · Qwen3 decode calibration

[Protocol](protocol.md) · [Fit measurements](fit.json) · [Input to the fitter](measurements.yaml) · [Calibration](rtx5060-laptop-bf16-1.calib.yaml) · [Freeze](freeze.json)

How far does a batch overhead travel across prompt lengths? This branch
records the answer on the **fit data only**. The fit and evaluation code
are fixed before measuring either of the other grids. The grids were
announced on [Challenge 2](https://github.com/inferphysics/lamport/issues/33).

This is synchronous greedy decoding with static BF16 KV and a CUDA graph,
one GPU and one batch. Prefill produces the first token. Each timing covers
the next 64 steps, including feedback of the selected tokens. No user text,
weights, system inventory or local paths are part of the data. OpenAI Codex
implemented and ran this experiment for @luxujing0.

## What the fit already says

Seven fresh processes each measured all nine fit configurations.
The median absolute relative error across configurations changes from **55.35% to 7.27%**. The worst calibrated
miss is **18.49%**. The official fit adds 3.9293 ms plus 0.46785 ms per sequence
to the predicted device time. The [measured machine](../../machines/rtx5060-laptop-bf16-1.yaml)
provides the bandwidth. Only the two overhead coefficients are fitted.
They absorb everything missing from the model, including kernel costs.
They do not measure the CPU scheduler directly.

| Prompt length left out of the fit | Median absolute error on those three configurations |
|---:|---:|
| 512 | 23.46% |
| 768 | 3.54% |
| 1,152 | 14.17% |

The six remaining configurations train each fold. Batch overhead alone
cannot explain the prompt-length dependence. The intercept's fit interval
also includes zero. These diagnostics use only the initial nine configurations.
See [every residual and fold](fit-report.json).

## Reproduce without downloading weights

From the repository root after the [standard build](../../CONTRIBUTING.md#setup),
run with the project Python environment active.

~~~sh
d=experiments/rtx5060_decode
python "$d/checks.py"
python "$d/replay.py" fit local-fit
python "$d/replay.py" verify
python -m lamport.cli calibrate fit "$d/measurements.yaml" -o local-fit/from-cli.yaml
~~~

The checks include independent ordinary least squares, process omissions,
clock order, telemetry, grid separation and altered input. Verification
compares file digests, reads the original readings in seeded order and
recreates both the kit and the calibration with the official loader.
The model config comes from [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).

### Optional data collection

Capture used Windows, CPython 3.13.14, NVIDIA driver 621.24, PyTorch
2.15.0+cu132, Transformers 5.27.0 and AC power. It requires the exact
local checkpoint identified by the revision and SHA-256 in [plan.py](plan.py).
The [two correctness probes](check.json) compared full greedy trajectories
with poisoned future cache entries and checked the first token against a
separate no-cache path. All seven fit processes used the same capture scripts as the probes.

The original scripts log `rtx5060-laptop-bf16`. The scoring files use
`rtx5060-laptop-bf16-1` as requested in [the hardware review](https://github.com/inferphysics/lamport/pull/390#issuecomment-8112657225).
The old label stays in the original raw records and manifest keys.
`stage.py` copies the same frozen bytes into a fresh scratch directory
under the filenames the unchanged scripts read. It checks all ten digests
and leaves the public machine and calibration files alone.

~~~powershell
$d = 'experiments/rtx5060_decode'
$script = python "$d/stage.py" offline-copy
# Replace CHECKPOINT with the directory containing config.json and model.safetensors.
python $script CHECKPOINT check 0 offline-copy/check-new.json
~~~

For each timed grid use a fresh process per index 0 through 6. Pass
`fit`, `heldout` or `boundary` in place of `check` and a unique output path.
Keep partial runs if interrupted. Never mix new timings into this submission.
For the complete method and predeclared splits see [protocol.md](protocol.md).
