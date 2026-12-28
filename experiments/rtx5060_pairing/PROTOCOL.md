# When does a sequence limit actually bind?

[Challenge 1 registration](https://github.com/inferphysics/lamport/issues/32#issuecomment-8149133441) ·
[Base](https://github.com/inferphysics/lamport/tree/0dde64e14a047a09db50c14a8dd5f6b3499b442a)

On an 8 GB laptop, a long input can leave the KV pool almost as soon
as it enters, or stay for hundreds of steps. Does that change which
limit a server hits first, even when its prompt and output histograms
are identical? This is a prospective protocol. No vLLM measurements on
this machine went into it. Earlier synchronous GPU measurements in
#390 and #402 and the other entrants' results are known.

## What is being tested

[The 4060 study](https://github.com/inferphysics/lamport/pull/355)
showed an expensive alternative to admission control. With
[#431](https://github.com/inferphysics/lamport/pull/431) the planner
can compare admitting every client by offloading weights with keeping
the model resident and queueing some clients. I expect the latter here.
If the engine's own memory limit already keeps the live batch below
the plan's cap, the cap may buy very little. A cap can still matter
during bursts, or change the engine's own scheduling decisions.

The workload model in [workload.rs](https://github.com/inferphysics/lamport/blob/0dde64e14a047a09db50c14a8dd5f6b3499b442a/crates/lamport-core/src/workload.rs#L405-L466)
already knows about correlated requests when supplied as pairs. I'll
test the operational consequences of that distinction. This complements
the early slot release in [#459](https://github.com/inferphysics/lamport/pull/459),
the prefix reuse in [#406](https://github.com/inferphysics/lamport/pull/406)
and the arrival order in [#430](https://github.com/inferphysics/lamport/pull/430).

## One primary score

* One RTX 5060 Laptop GPU, BF16 weights, compute and KV, TP1, Windows,
  [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
  Use vLLM 0.34.0+cu132 for Windows, subject to a local smoke test.
  Use the stock engine-mode plan for 30 closed-loop clients at a
  context and maximum length of 2,048. Use the device profile from #390
  with a weights-only host tier. The GPU is absent from the stock
  detect table. Measure bulk host-to-device transfer separately as
  described below. It is an optimistic proxy for kernel-level reads.
* Score the **first valid default then plan pair**, using the upstream
  CLI `lamport bench ab` and `score.py bench`. Fixed lengths of 1,920
  input and 128 output tokens. Seed 506030. In each arm discard the
  first 30 assigned requests and count the next 150. Use the stock
  ratio of output tokens per second (plan over default) and its 95%
  interval. Keep startup time outside the score. Preserve both arms,
  their actual launches and every counted request. No change to the
  planner, simulator, benchmark, scorer or generated flags.
* The two arms share a loopback-only server, eager execution, Triton
  attention, sampling settings, no external traffic and a **3 GiB
  KV pool per process**. Use a common 16-token block size. Reserve
  room on this shared display GPU. Turn off prefix caching for these
  independent, random-token requests. Record any compatibility changes
  before scoring and hold them constant. The comparison is with the
  engine's default admission policy under that budget. The device
  file describes the hardware, not the free memory at server start.
* Check the effective launch arguments. If the planner does not select
  resident admission, report that result. Do not manufacture a smaller
  cap. Do not serve an unsupported plan. A pilot with up to two clients
  and a separate training series must finish before scoring.

## What stays separate

* Before serving, copy 4, 32 and 128 MiB from pinned host memory to
  preallocated GPU memory. Use five shuffled passes, two warmups and
  eight copies per size per pass. Use the median of the five largest-
  size rates. Keep the other sizes, clocks and negotiation observations.
  Limit the host tier to 2 GiB of available physical RAM. Unlike #355
  this is a bulk-copy estimate on the tested laptop.
* There is no shipped 5060 Laptop vLLM calibration. Fit only the public
  calibrator's bandwidth parameter on all twelve training cells from
  an independent default server. Shuffle the product of clients
  {1, 3, 6, 10} and inputs {128, 640, 1,408} with seed 5060. Each cell
  uses 64 output tokens, C warmups, max(20, 4C) timed requests and seed
  50100 + zero-based cell index. Publish the raw timings, refit, check
  leave-one-cell-out transfer and record the resulting plan and default
  before any scored run. These folds share a server. No scoring data
  enter calibration or parameter selection.
* The main experiment then uses ten **independent pairs of starts**.
  D means default, P means plan. Order by pair is DP, PD, DD, PD, DP,
  DP, PD, DD, PD, DP. The initial stock CLI pair is pair 1. Repeat
  the same fixed primary workload in every pair. Use stock
  `bench.measure` and `bench.compare` for the later pairs. Both orders
  keep default in the denominator. DD reports second over first.
  Compiler caches persist across starts. Record AC power, temperature,
  free memory, clocks and power where supported. No changes to clocks
  or system power policy.
* Report all ratios, geometric means by order and DD restart noise.
  For the eight real pairs also report a percentile interval from
  20,000 paired bootstrap draws, resampling **whole launch pairs**
  within DP and PD, seed 50601. The scorer's within-run windows and
  these repeat-start intervals answer different questions.

## Matched intervention on the same servers

After the fixed run on each server of pairs 2 through 10, run all four
diagnostics. Reuse the exact cap from the fixed plan. Hold the ordered
prompt vector constant within each comparison. Flip which output goes
with which input. No prefix reuse across phases.

| Pairing | Half the requests | Other half | Mean live context, tokens |
| --- | --- | --- | ---: |
| Together | 256 in, 32 out | 1,792 in, 224 out | 1,700 |
| Apart | 256 in, 224 out | 1,792 in, 32 out | 548 |
| Independent marginals, analytic reference | | | 1,124 |

For joint samples (P, O), weight a slot by its output length. At
uniform decode age the mean is **E[P O + O²/2] / E[O]**. Changing
pairing moves it by 1,152 tokens while keeping the total number of
input and output tokens unchanged. The discrete ages 0 through O−1
give 1,699.5 and 547.5 before block rounding. Use 28 layers × 8 KV
heads × 128 dimensions × K and V × 2 bytes = 114,688 bytes per
token. A 3 GiB pool holds at most 28,086 tokens before block rounding
and engine reserves. The full 30-client batch would average 51,000
and 16,440 tokens. The product is an unconstrained demand estimate.
It is neither a peak nor an engine prediction of actual occupancy.
Admission, preemption, chunked prefill and length-dependent step time
can all change the distribution.

* Use C = 30 with 120 counted requests per cell, and C = 8 with 48
  per cell as a lower-pressure control. The low-load batch fits even
  if all eight requests reach 2,048. Shuffle equal numbers of short and
  long prompts, separately in C warmups and counted requests. Use
  seed 60000 + 100 × one-based pair index + C for both the shuffle and
  stock token generator. Match D and P exactly. Rotate the four phases
  using the rows ABCD, BADC, CDAB, DCBA cyclically starting with pair 2.
  A, B are together and apart at 30, C, D together and apart at 8.
  The same phase order is used on both servers in a pair.
* Primary diagnostic contrast per real pair is the difference of log
  plan/default throughput ratios, **apart minus together** at 30.
  I expect a negative sign if the cap constrains the smaller-footprint
  mix more. Report all seven paired contrasts and the corresponding
  low-load contrasts. Treat a confidence interval crossing zero or a
  similarly large low-load or DD effect as inconclusive. Use the same
  whole-pair, order-stratified bootstrap as above. Do not treat requests
  or telemetry samples as independent experiments.
* Also compare running and waiting counts, sampled KV high water,
  preemptions, time to first text, queue and prefill time if available.
  Collect server counters around each phase, including warmups. Only
  use completed benchmark records for timed request statistics. Check
  block capacity, counts and coverage. Polling can miss short peaks.
  Distinguish the two paired planner inputs from their independent
  marginals. Report violations of forecasts and any observation that
  would instead suggest a compute effect.

## Decision rules and controls

* Give the two launch orders equal total weight on the log scale
  in both the reported contrast and each resample. For the diagnostics
  this is three DP and four PD pairs. Use linear-interpolated 2.5th
  and 97.5th percentiles and the same paired draw for high and low
  load. A sign reversal by order, an interval touching zero, a missing
  diagnostic pair or a point estimate no larger in absolute value
  than the largest absolute control (low-load average or either
  high-load DD contrast) means inconclusive. DD pairs substitute
  second over first for plan over default in both cells.
* The first C assignments can overlap the timed requests. In addition
  to primary throughput, sort the N counted completions by end time,
  remove the first and last C, and divide the remaining output count
  by the time from completion C through completion N−C, one-based.
  This sensitivity check reduces edge effects. It is a completion rate,
  not an integral of instantaneous decode speed.
* Record scheduler settings and compare the *observed* cache capacity
  with the plan's slot count. The nominal pool holds only 13 full
  2,048-token requests. A small mix might still reach the sequence
  limit. Without observing default running counts above the plan cap
  or if another scheduling parameter differs, don't attribute a
  contrast exclusively to that cap. Separate counter evidence from
  timing and distinguish changes in attention work from admission.
* Start only on AC, at or below 68 °C, with at least 5,600 MiB of
  GPU memory free, 4 GiB available physical RAM and 10 GiB free disk.
  Stop for AC loss, 85 °C, less than 512 MiB of available system RAM
  or less than 8 GiB of free disk. Retain the event in the run log.
  Cool down between fresh starts. Don't run a second GPU job.

## Exclusions and reporting

Keep losses and outliers. A failed start, wrong launch, incomplete
output, failed request, malformed timing record, power disconnect or
resource safety stop voids a pair. Retain the failure reason and repeat
the same assignment. A later diagnostic failure does not invalidate a
completed fixed comparison. A missing counter does not delete a timing
result. Pause for limited free memory, thermal pressure or battery use.
Document any deviation before resuming. No private inputs or served text
belong in the artifacts. This is one shared laptop and one small model.
OpenAI Codex designed and is running this study for @luxujing0.
