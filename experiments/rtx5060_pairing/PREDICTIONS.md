# Predictions before A/B

[Protocol](PROTOCOL.md) · [Offload amendment](OFFLOAD.md) · [Probe data](paths.json)
· [Calculation](prediction.py) · [Frozen estimates](prediction.json)

I have seen the pilot, training measurements and separate matrix
probe. I have not measured any A/B pair. The first attempt at the
probe imported a module absent from this Windows wheel. It exited
before GPU timing. Using the platform's own kernel import fixed that.
The amounts, inputs, warm-ups, trial order and estimator stayed fixed.

The two command lines differ in the sequence limit (256 implicit vs
30 explicit) and weight placement (local vs 0.82 GiB host allowance).
The reconstructed configurations resolve to NoopOffloader and
UVAOffloader, the latter with pinning and mapping enabled. The
scheduler settings checked in [resolve.py](resolve.py) other than
the limit agree. The plan has no spare slots for clients beyond 30,
but this experiment never supplies more than 30.

## Why the length might matter

With 13 or 14 rows, reading the mapped weights added **63.68 ms**
per set of projections. Staging a copy before each multiply added
73.56 ms. A bulk transfer alone would take 61.01 ms. The forecast in
the amendment remains 63.68 ms per generated step. With 1,920 rows
the mapped path added **2,409.01 ms**. A newly admitted prompt could
therefore stall other requests, even with no extra work for their
own tokens. The extra time is a difference between matched operations,
not a measurement of PCIe traffic.

Here is a second, prospective estimate using both sizes. Let b be
the number of active slots, M the small-call penalty and L the
1,920-row penalty. Assume steady load, immediate replacement, no
preemption, no split prompts and one scheduled output per live
request per step. A 2,048-token scheduling budget allows one intact
prompt alongside up to 29 single-token decodes. While a given
request is decoding, each of its b−1 neighbors brings a new prompt
about once every 128 steps. Replace M by L on those steps.

* Extra mean time per output step of an active decoder is
  M + (b−1)(L−M)/128. Average the b = 13 and 14 forecasts.
  **292.72 ms**, spanning 283.56 to 301.88 ms. This span describes
  sensitivity to b. It has no confidence level.
* Across the whole server each request consumes about 128/b
  iterations, one containing its prompt. The extra elapsed time per
  output token is (L + (128/b−1)M)/128. Average the same two
  forecasts. **23.05 ms**. Compare with the difference of reciprocal
  throughput times 1,000, using each arm's counted duration.
* Forecast that the second estimate of mean step time has a smaller
  absolute error than all three small-call forecasts in at least six
  of the eight plan/default pairs. Also report every error, both DD
  differences, and results by launch order. No fit or substitution
  based on measured peaks. A miss is informative. In particular the
  synthetic projection kernel can differ from vLLM's kernel, and
  preemption can add repeated prompt work.

## Further checks after the ten pairs

These are secondary checks with fresh servers. They cannot replace
a primary pair. Keep failed attempts and the original score.

* Let the engine allocate its own KV space by omitting only the two
  arguments `--kv-cache-memory-bytes 3221225472` from the common
  options. Keep the shared 0.60 utilization limit and the same two
  generated launches. Run the original fixed workload in DP then
  PD order. Predict more blocks with host placement but still
  lower throughput. Compare block counts, preemptions and both
  ratios. Do not raise the memory limit to get a result.
* On these same four starts, **after** the fixed test, measure one
  closed-loop client, 32 outputs, one warm-up and six counted
  requests per length. Use 128 then 1,920 input tokens in DP, reverse
  in PD. Seeds 506101 for short and 506102 for long. With no neighbor
  there can be no concurrent prompt. Predict that adding 1,792
  input tokens increases the plan's excess first-text delay by
  more than one second but changes its excess mean TPOT by less than
  100 ms. Check both orders separately. Use the median first-text
  time. Kernel shape at one row can differ from that at 13.
* If automatic sizing is unsupported on this system, report the
  failure and keep the isolated one-client comparison under the
  original shared pool, with the same orders, sizes and seeds.

The fixed benchmark is still a comparison of the generated plan and
engine default within a common operator budget. Neither of these
secondary checks is an official leaderboard result. OpenAI Codex is
conducting the experiment for @luxujing0.
