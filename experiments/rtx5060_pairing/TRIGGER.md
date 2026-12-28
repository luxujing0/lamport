# Can a new prompt pause a decoder that already has a slot?

This is a follow-up. I have seen the primary result (0.088×), the first
pair's latency difference (282.24 ms per output step) and partial
telemetry from ongoing repeats. The prefill-aware forecast was much
closer than a bulk copy alone. That agreement could be accidental.
I have yet to run the experiments below. The original A/B, forecast
tests, ten launch pairs and automatic-cache checks stand.

[#459](https://github.com/inferphysics/lamport/pull/459) asks how long
a newcomer waits to get a slot. Here the response of interest belongs
to a different client, one already producing output. Supply only two
requests so that even the smallest cap has twelve spare slots.
Vary the length of the new prompt, keeping its output and both requests'
arrival rule fixed. Compare two host placements with two local controls
and the planner's rejected local candidate.

## Five settings

D and P are the two frozen launches. C, H and R are explicit controls.
Keep all the common settings, including 3 GiB KV, prefix reuse off,
2,048 scheduled tokens and no graph capture. Do this only after the
original experiments. Verify each launch against its argument list.

| Label | Limit | CPU weight option |
|---|---:|---|
| D | implicit | absent |
| C | 30 | absent |
| H | implicit | 0.82 GiB |
| P | 30 | 0.82 GiB |
| R | 14 | absent |

The two matched comparisons are H against D and P against C. R is
the 14-slot alternative in [admission.json](admission.json). It is
not necessarily the largest feasible local batch.

Four fresh blocks, each with five independent server starts, in order
**RDCPH, CHDPR, RHPCD, PDHCR**. Excluding R the orders balance each
setting across positions and each immediate predecessor once. R comes
first twice and last twice. Preserve the same Windows safety limits,
loopback endpoint, GPU and model. Keep failures and missing cells.
A block with missing timings cannot count in favor of the prediction.
An interrupted start is retained with a failure record. Investigate
before resuming at the next assigned start. Do not rerun a failed
setting for this follow-up. Report missing data in the four-block total.

1. On each start repeat the fixed 30-client request shape with 30 warmups
   and **60 counted requests**, seed 507100 + block number (1–4).
   Compare output tokens/s within each block. Predict H/D and P/C
   below 0.25, C/D within [0.8, 1.25] and R faster than P. Check
   server completion, cache use and preemptions. These shortened runs
   separate launch options. They do not replace or extend the official
   score and are more sensitive to startup and drain.
2. On the same start, switch to the streaming experiment. Use random
   token IDs from Lamport's range, temperature zero, ignore EOS, length
   fixed, no shared prefix cache. A meter request has 128 input and
   56 output tokens. At receipt of its 12th generated token release
   an already waiting client to issue one of three prompts, **13, 959
   or 1,919 tokens**, then four outputs. Timestamp token arrivals
   with a shared monotonic clock using vLLM's streaming token IDs.
   Keep only timings and counts. Tokens batched in one event get the
   same timestamp. Count merged events. Do not infer kernel launch
   times from HTTP events.
3. Do one warmup triplet in increasing order. Then run all six
   permutations of the three lengths, shuffled using seed 507200 +
   block number. Each triplet has one fresh meter prompt and nested
   prefixes of one fresh newcomer prompt, shared across lengths and
   server settings. Seed 507300 + 10 × block number + triplet index,
   with warmup index zero. Complete both streams before another trial.
   This tests 18 arrivals per start plus three warmups. Record every
   start, timing and eligibility check, including the warmups.

## Predictions frozen for this follow-up

Measure elapsed time on the **meter** between tokens 12 and 32.
Use tokens 32 to 52 as an equal-length control after the intervention.
Compute long minus short, and middle minus short, within each triplet.
Report the median of each difference over six triplets within a start.
Subtract the local median from the host median for each matched
comparison within its block. Do not pool token gaps as replicates.

* A prompt plus one decoding row would occupy 14, 960 or 1,920 rows
  if scheduled together. From [the earlier probe](prediction.json),
  subtract mapped-minus-local at 14 rows from mapped-minus-local at
  1,920. The expected additional long-minus-short delay is **2,345.55
  ms** (use unrounded inputs). A model that charges one constant host
  transfer per step predicts zero. For 960 rows use straight-line
  interpolation between the endpoints as a separate check. Kernel
  changes, batching, scheduling and non-matrix work can break it.
* Expect the early long-minus-short effect to exceed one second and
  be closer to the shape prediction than zero in **both** matched
  comparisons in each of at least three blocks. Require the absolute
  late-window effect below 100 ms for both comparisons in the same
  blocks. Report signed and relative errors, the intermediate shape, the
  largest meter gap between tokens 12 and 32, and R's response.
* The newcomer must be released after token 12 and finish before
  token 32. Record its send time, first and last token and end. Flag
  any exception to this timing requirement, server abort, preemption
  or missing length. Keep all complete trials in the calculation.
  Treat a timing or coverage failure in a counted triplet as
  inconclusive for that block. Report results by block, without a
  claim of independence between trials on the same server. The
  threshold tests a direction and scale. Report forecast errors
  separately even if this test passes.

This design can locate a pause in an active stream and test the
effect of the two launch options. It cannot distinguish PCIe traffic
from kernel scheduling or prove the particular shape of an internal
GEMM. It covers one board, one model and synthetic requests.

OpenAI Codex designed this follow-up for @luxujing0.
