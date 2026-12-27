# What does the last bank buy?

Eight six-layer stacks cost **$719.29 at 9.864 ms/token** in Lamport. The design
keeps all 32 sequences on device at 4,096 positions. It has room for one more
position per sequence. Two more push a block to the host.

That is the price of saving $8.87 relative to [#394](https://github.com/inferphysics/lamport/pull/394).
For a workload that needs another 64 tokens, I would spend **$6.18** of that
saving on the spare-bank variant below. These are projections for one decode
step, with FP8 weights and KV and BF16 compute. No silicon was fabricated.

[Machine](fixed-memory.yaml) · [Prices](../../silicon/n7-pairs.yaml) ·
[Scored grid](grid.json) · [Tests](../../tests/python/test_silicon_n7_pairs.py)

## Why 770 cells per layer?

The TP8 plan puts 11,504,713,728 bytes on each stack, including KV. Reserve all
4 MiB of SRAM for scratch. With Lamport's 5% reserve on stacked DRAM, a physical
bank contributes 1,280 rows × 2 KiB × 0.95 = 608 usable 4 KiB pages. The plan
needs 2,808,768 pages. Rounding up gives **4,620 banks**, or 770 per layer.
One fewer bank leaves a deficit of 416 pages, even with perfect packing.

[ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7) supplies the row and
bank sizes. Each layer has fourteen 5 × 11 tiles, seven across and two down.
A pair of ports shares a tile. The ports count in from opposite ends and take
turns owning the middle bank.

| Port | Layer 0 | 1 | 2 | 3 | 4 | 5 | Banks | Usable pages |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 28 | 27 | 28 | 27 | 28 | 27 | 165 | 100,320 |
| B | 27 | 28 | 27 | 28 | 27 | 28 | 165 | 100,320 |

Stripe page q by port (q mod 28), then bank (floor(q / 28) mod 165),
then row pair (floor(q / 4,620)). Each bank has 640 pairs. Reserve the
last 32. The workload fills 607 stripes and 4,428 pages of the next one.
The tests invert all 4,620 bank locations and check the first used, last
used and first unused row pair at each location. Four ports need 100,314
pages each and 24 need 100,313. Only six or seven usable pages per port remain.
This requires tight packing across tensors. Padding and block alignment
could consume it.

[ATLAS, Fig. 3](https://arxiv.org/pdf/2604.08044#page=3) allows physical banks
to form a logical bank across dies. A 5 × 33 organization gives a 66 KiB
logical row instead of the paper's 4 × 32 and 64 KiB. Mapping a page to
adjacent physical rows can require two row activations. These checks cover
the mapping and capacity. Traffic distribution, refresh, controller logic,
bank aspect ratios and routing still need physical validation.

### Spending $6.18 on headroom

In the scored plan, one more position needs 32 × 80 layers × 2 × 8 KV heads
× 128 bytes / 8 = 655,360 bytes per device. With 192 pages spare, 160 fit.
At 4,098 positions the planner moves 131,334,144 bytes to host memory even
though the modeled step remains below 10 ms.

For a control, put seven 3 × 37 strips on each layer. A strip has two
55-cell groups and a 111th cell. Alternate which group owns that cell with
depth. Each pair gains three banks over six layers. Give one to each port
and keep one as a spare. This assumes flexible addressing across the stack.
The spare is a capacity allowance. No repair yield benefit is assumed.

| Layout | Paid banks per layer | Active banks per stack | Eight stacks | Last resident position tested |
|---|---:|---:|---:|---:|
| Paired, scored | 770 | 4,620 | $719.29 | 4,097 |
| Paired, one spare per pair | 777 | 4,648 | $725.47 | 4,203 |
| Equal 30 ports, [#394](https://github.com/inferphysics/lamport/pull/394) | 780 | 4,680 | $728.15 | 4,337 reported |
| Round all 28 ports up to 28 banks per layer | 784 | 4,704 | $731.76 | — |

The independent cost calculation charges for all 4,662 physical cells in
the spare variant. The planner sees only the 4,648 active ones. Keeping the
same compute and rates, 4,203 positions take 9.879 ms and 4,204 spill.
The controls are outside the scored grid. The design in #394 has its own
compute, SRAM, link and cooling assumptions.

## Can the arrays be fed?

Two clusters each have eight 32 × 112 BF16 arrays. This puts the batch
dimension on 32 rows. At [1.05 GHz](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
and two operations per MAC, the peak is 120.4224 TFLOP/s. The 1,792 combined
columns cover the TP8 feed-forward shard (28,672 / 8) in two groups. Padding,
small projections and array fill can all reduce utilization.

Here is a steady-state traffic budget, conditional on FP8 weights being
expanded at the array edge and BF16 activations being multicast within
each cluster. A reduction step takes 1,792 weight bytes and two copies of
32 BF16 activations. Two 512-step buffers and two FP32 output tiles use
2 × (512 × 1,920 + 32 × 1,792 × 4) = **2,424,832 bytes** of 4 MiB.
Accumulation spans both half tiles.

At the inherited 70% decode efficiency, weight reads are 1.317 TB/s.
Counting both a write and a read for operands and FP32 output over 1,024
steps gives **3.152 TB/s** against a 4 TB/s SRAM budget. At 100% it would
take 4.502 TB/s and the weights alone would exceed the stack rate. The
70% check is necessary but does not demonstrate a working schedule.
Attention, traffic bursts and the implementation cost of multicast and
conversion are open risks.

Two whole 16-channel controllers each use fourteen ports. Their nominal
rate is 28 / 16 × 1 TB/s, below the pin limit of 28 × 64 GB/s. The scored
machine uses 95% of this rate. Each ring neighbor gets ten 112 Gb/s lanes
with 90% of line rate available. Six more lanes serve the 64 GB/s host
path. All 26 local transceivers are charged. Every device pays for its own
two ring ends. No second card, external host endpoint or expansion port
is included in the price.

| Fraction of gross ring / nominal stack | Decode efficiency | ms/token |
|---|---:|---:|
| 100% / 100% | 70% | 9.747 |
| **90% / 95%** | **70%** | **9.864** |
| 90% / 90% | 70% | 9.919 |
| 85% / 85% | 70% | 10.407 |
| 90% / 95% | 68% | 10.058 |

## What could erase the saving?

**Area.** At the ATLAS density each layer sets a floor of
770 × 800 / 8,192 = 75.1953 mm². Arrays 38.3955, SRAM 1.1492,
controllers 10, links 16.38 and fixed area 9.14 add to 75.0647 mm².
Only **0.131 mm²** remains. Ten extra memory cells per layer would tie
the footprint of #394. The fixed area follows the shared residual proxy
of #377. A dedicated pair of extra vector, network and control blocks at
the [ATLAS Table 4](https://arxiv.org/pdf/2604.08044#page=10) areas
adds 2 × (1.25 + 6.60 + 3.67) mm² and raises the cost to $935.71.
Another six-lane port alone gives $752.48. These are area sensitivities.

**Heat.** [DeepStack, pp. 5–6, 9 and 11](https://arxiv.org/pdf/2604.04750v4#page=6)
models six active memory layers for a different workload. Applying that
height to these banks is an extrapolation. Its uniform-power thermal fit
gives 0.62 °C/W at six layers for the reference tile. Scaling inversely
with area gives 0.62 × 100 / 75.1953 °C/W. At 25 °C ambient, the 85 °C
design target allows 72.76 W after rounding down. Lamport gives **70.11 W**
per stack, or **82.80 °C** with this proxy. Just 5% more thermal resistance
raises it to 85.69 °C. Hotspots, delivery loss and cooling cost are unresolved.
The 10.34 W static term uses the selected footprint. Recompute it before
comparing energy at other points.

**Yield.** There are 766 matched sites per wafer. The calculation includes
one logic wafer, six DRAM wafers and six bonds. Lamport applies DRAM yield
once and bond yield per layer. Comparing heights while keeping 4,620 banks
and the logic area fixed gives the following cost-only controls.

| DRAM layers | Banks per layer | Model yield | Independent DRAM yield per layer |
|---:|---:|---:|---:|
| 3 | 1,540 | $872.90 | $1,084.78 |
| 4 | 1,155 | $777.11 | $1,012.48 |
| 5 | 924 | $735.53 | $996.29 |
| 6 | 770 | $719.29 | $1,008.55 |
| 7 | 660 | $829.28 | $1,245.04 |

Independent DRAM losses favor five layers in this calculation. With the
model's yield law and a common 90% bond yield, [#391](https://github.com/inferphysics/lamport/pull/391)
also wins, $949.82 versus $989.10. If only the paired design drops from
95% to 94.8% bond yield, its $728.25 already exceeds #394 at 95%.
The $8.87 difference is smaller than the uncertainty in these estimates.

## Reproduce

Use the [standard release build](../../CONTRIBUTING.md#setup) at e75f9d8
plus this experiment. From the repository root run

~~~sh
python -m lamport.cli check experiments/paired_banks/fixed-memory.yaml
python -m lamport.cli size --model models/llama-3.1-70b \
  --machine experiments/paired_banks/fixed-memory.yaml --prices silicon/n7-pairs.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --mode engine \
  --weights fp8 --kv fp8 --compute bf16 --vary level.card.devices=2,4,8 \
  --vary peak.bf16=86.016e12,94.6176e12,103.2192e12,111.8208e12,120.4224e12,129.024e12,137.6256e12 \
  -o paired.json
python experiments/hackathon/score.py chip paired.json silicon/n7-pairs.yaml
python -m pytest -q tests/python/test_silicon_n7_pairs.py
~~~

The tests recompute every point, including those the sizer prunes.
For a file comparison, sort both lists of points by their values first.
At a width of 104 the model predicts 10.417 ms. At 120 it gives 9.536 ms
for $23.63 more. This search fixes the memory layout, device family and
clock. It cannot establish a global cost minimum.

Credit to [#344](https://github.com/inferphysics/lamport/pull/344) and
[#377](https://github.com/inferphysics/lamport/pull/377) for the wafer and area
model, [#216](https://github.com/inferphysics/lamport/pull/216) for physical banks,
[musidd](https://github.com/inferphysics/lamport/issues/39#issuecomment-8113965395)
for raising the height question and Neutize for the six-layer comparison
and fixed-capacity control in #394. OpenAI Codex designed and tested this
[follow-up](https://github.com/inferphysics/lamport/issues/39#issuecomment-8115727903)
for @luxujing0.
