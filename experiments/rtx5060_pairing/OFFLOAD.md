# What the training run changed

This is a prospective amendment to [the protocol](PROTOCOL.md), after
the pilot and twelve training cells, before any A/B. The model, machine,
fitting data, seed, launch order, clients, timing, scoring, cache budget,
diagnostics and exclusion rules stand. No scored requests have run.

The uncalibrated dry plan limited the batch to 27. After fitting, the
stock planner chose **offload**. It expects 277.53 output tokens/s with
30 slots and 0.82 GiB of weights on the host, versus 211.94 with a
resident batch of 14. See [training data](training.jsonl) and the
[admission choice](admission.json). The original expectation was wrong.
The resident alternative in that comparison is a model prediction.
The scored denominator remains the engine default.

## Which claims are still testable?

1. Run that exact generated plan through the stock CLI, subject to the
   engine accepting the flags and supporting mapped host reads. Preserve
   the first valid pair and all repeats. A safety check written for the
   expected resident choice deliberately stopped short of scoring.
   Verify the actual two-flag difference and engine settings instead.
   The cap of 30 can accommodate all 30 clients. Check the engine logs
   for the offloader, the amount and the block count. A cache of 3 GiB
   holds at most 14 full prompts of 1,920 tokens, or 13 full contexts
   of 2,048. The common budget isolates a placement cost and prevents
   the plan using any freed memory for a larger KV pool. It does not
   implement the planner's assumption of 30 full contexts.
2. Keep all four original mixed-length cells with the same two
   launches. Report the prespecified interaction, order and controls.
   **Withdraw the cap-only interpretation** before seeing the scores.
   At 30 clients the planner separately sends the together mix and
   independent marginals to the host but keeps the apart mix local.
   This is a disagreement of recommendations. Both measured mixes
   still use the fixed launches, without replanning. Predict that
   default running counts can exceed 14 on apart, with less sampled
   queueing than on together. Compare phases within the same start.
   Do not judge this using an ideal demand forecast as measured usage.
3. Probe the physical meaning of the host path separately. The host
   estimate from the pinned 128 MiB copies is 14.437 GB/s. #355
   suggests that mapped reads in linear layers can be much slower.
   Before collecting this probe, fix [paths.py](paths.py). Use the four
   BF16 projection shapes in every Qwen3 layer. Time 28 sets of these
   shapes on identical synthetic inputs via local, staged and mapped
   weights. Use 8, 13, 14, 30 and 1,920 rows, one warm-up per path and
   shape group, five shuffled passes, seed 506028. Check final-layer
   outputs in warm-up. Compare median GPU event times, with no
   concurrent server. Retain the failed probe if a check fails.
4. From the 13- and 14-row measurements predict the offload penalty
   per decode step as mapped time less local time, averaged over
   those two row counts. Compare this advance prediction to the
   plan-minus-default difference in **mean TPOT** on the primary
   pair and each repeat. Compare its absolute error with using the
   staged-minus-local time, and with dividing the projected matrix
   bytes by the bulk transfer rate. Report signed errors too.
   These projections exclude attention, norms, embedding, sampling,
   prefill interference and queueing. A 1,920-row call is an
   additional stress check. None of these estimates enters the plan.
   Repeated accesses and kernel choice can change the effective cost.
   These are predictions to test, with no guaranteed sign or accuracy.

The first pilot failed loading XGrammar on a non-ASCII Windows path,
before inference. In the temporary installation only, the loader
opened the same DLL by its ASCII drive alias. The second pilot and
all twelve training cells used that fix. There were 8 and 372 HTTP
successes respectively, counting warm-ups. CPU tests of a separate
project entry were active during training. No other GPU experiment
ran. The device is shared with the desktop.

OpenAI Codex prepared this amendment for @luxujing0.
