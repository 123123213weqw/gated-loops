# Gated Loops

Does looping a transformer's own layers buy anything that more parameters cannot?
This repository is a small-scale study, mostly negative, with one clear positive
mechanism result.

Everything below is backed by a figure or by raw jsonl in `results/`.

## The short version

**Looping buys serial depth, and it saves parameters, not compute.** On a task
whose depth requirement is explicit (pointer chasing with `h` hops), a 4-layer
stack looped `L` times solves it exactly when `L >= h`. But unlooped stacks of
distinct layers solve the same task just as well at 24k steps (16 distinct
layers: 0.997 on 4 hops, the loop: 1.000). What the loop saves is parameters
(3.2M against 12.7M-19M) at equal or higher compute.

**On language modelling it does not pay.** Fine-tuning a pretrained LM with a
looped middle block, at matched FLOPs, is worse than fine-tuning the same model
without the loop, on three models (135M, 1.7B SmolLM2, 1.7B Qwen3), two corpora
(wikitext, TinyStories); with three seeds on SmolLM2-1.7B the deficit is
0.036 +- 0.002 nats and the paired-bootstrap CI excludes zero in every seed.
With the block in the middle the two tie at equal tokens; with it at the
front the loop is 0.009 better (section 13). Weight sharing itself costs
nothing detectable: shared against unshared is -0.0025 +- 0.0027.

**In the thinking regime the loop is a tie.** Qwen3-1.7B on GSM8K: an untrained
loop halves the model (0.770 to 0.495). Fine-tuned on its own correct traces it
lands where the dense arm does: 0.8075 against 0.8075 at equal FLOPs with the
block at the front, 0.815 against 0.8075 with it in the middle, and the trace
does not get shorter in either place (section 14).

**A loop at the front can beat the dense model at equal tokens.** Every earlier
run repeated a middle band of layers. With a 4-layer block at the front (2:6)
the loop is 0.007 nats better than the dense model when both see the same
tokens, in all three seeds, and 0.008 worse at equal FLOPs. Holding the width
fixed, the front beats the middle by 0.003 and the back by 0.007 at equal FLOPs.
A second front window (5:9), which costs nearly the same as 2:6 to duplicate
before training, ends up 0.018 worse than it and loses to the dense model: where
a loop helps is only roughly predicted by how it starts (section 13).

**Is the loop used at all?** Yes, but differently in the two settings. On the
synthetic task each pass of the shared block performs exactly one step of the
chase. In the fine-tuned LM the second pass is worth 0.016 nats and its update
is about 40% of the first pass's: a damped refinement the network is
calibrated to apply exactly twice, not an open-ended iteration (sections 2 and
13).

## Second pass: what changed when the holes were closed

A first audit of this repository found that most numbers rested on one seed,
none had an error bar, several tasks could not have shown an effect, and one
generation cap had invalidated a whole section. Everything below was re-run.

| hole | how it was closed | result |
|---|---|---|
| GSM8K "at the floor" (0.145) | same model, 3072-token budget | **0.770** on 200 problems at 1904 tokens; the floor was the cap |
| no error bars, one seed | 3 seeds, per-block losses, paired bootstrap | every retrofit comparison below has a CI |
| sharing "costs 0.018" | shared vs unshared, 3 seeds | -0.0025 +- 0.0027, sign not consistent: no cost |
| best checkpoint vs final | warmup + cosine | final is the best checkpoint in all 6 runs |
| "width cannot replace depth" | unlooped 16- and 24-layer stacks, 3 seeds, 24k steps | both match the loop; the loop saves parameters |
| is one extra pass too few? | 4 passes, 3 seeds | much worse: -0.249 +- 0.036 at equal FLOPs |
| HumanEval harness unvalidated | canonical solutions through the same sandbox | 164/164 |
| inference cost never measured | decode benchmark | linear in passes: 32 vs 24 passes is 0.77x |
| which layers get repeated was never varied | four 4-layer windows (2:6, 5:9, 9:13, 17:21), 3 seeds each, equal width; run twice, the second time with the training pool cleaned and 512 blocks scored | front beats middle by 0.003 and back by 0.007 at equal FLOPs; the earlier 0.027 was mostly window width |
| thinking regime never tested properly | self-distillation on 3162 own traces, 2 seeds, equal FLOPs, two window placements | tie at 0.81 in both, traces not shorter |
| is the loop doing anything at all? | pass-by-pass probes | synthetic: one hop per pass; LM: second pass worth 0.016 nats, 40% of the first pass's update |
| does the scored text overlap the training file? | replay each run's sampler; rerun the five arms with the training pool cleaned | 30% of the validation stories are in the training file, but a run had drawn only 1.8-2.3% of the scored tokens; rerun with the pool cleaned, every contrast on the same blocks is within 0.005 of the earlier one |
| every absolute score describes the easiest 65k tokens of the validation file | score 512 blocks instead of 128, cleaned pool, 3 seeds | dense final loss 0.88 on the first 128 blocks and 1.29 on the next 384; the contrasts are within 0.002 of those on the first 128 at equal tokens |

Two things did not survive and are retracted below: the GSM8K section and the
sharing-cost decomposition. One thing did not change: at equal FLOPs the loop
loses on next-token prediction, by about the same margin as before.

## 1. Looping buys depth; what it saves is parameters

![depth vs params](figures/fig1_depth_vs_params.png)

Pointer chasing, 4 shared layers, curriculum over hops, 24k steps. 3-hop
accuracy is at chance for `L=1`, `L=2`, and reaches 1.0 at `L=3` — identically
for 3.2M, 7.2M and 12.7M parameter models. Scaling width 4x does not move the
loop count at which the task becomes learnable. At 24k steps the same holds for
4 hops: 1.0 requires `L=6`, and `L=4` only reaches 0.33.

Two things had to be discovered the hard way:

- **Each new hop arrives as a phase change**, roughly 1000-1500 steps after the
  curriculum admits it. Runs stopped before the transition look like failures.
- **Deep supervision at every exit hurts** when early exits are unsolvable
  (`h=3` cannot be done in one pass). Supervision on the final exit only.

**Second pass (3 seeds, 24k steps, each model at its own trained depth).**

| run | params | 1-3 hops | 4 hops | 5-8 hops |
|---|---|---|---|---|
| 4 layers looped 6x (L=6) | 3.2M | 1.000 | 1.000 | chance |
| 24 distinct layers (L=1), equal compute | 19.0M | 1.000 | 0.986 | chance |
| 16 distinct layers (L=1), two thirds of the compute | 12.7M | 1.000 | 0.997 | chance |

So unlooped depth solves the task as well as looped depth, and it does not
need one layer per hop. The loop's advantage is parameters, not compute. The
earlier claim that width cannot replace depth rested on 12k-step single-seed
runs and is not established at this budget. The looped model is also tied to
its trained depth (mean of 3 seeds at L=4: 0.396 on 4 hops, L=2: 0.667 on
2 hops), which the unlooped stacks are not subject to.

## 2. Extra loops never teach a new hop

![extra loops](figures/fig2_extra_loops.png)

A model trained on <=2 hops holds accuracy out to `L=32` and never learns 3 or 4
hops at any loop count. The shared block learns to become near-identity once the
answer is settled; it does not learn to iterate further on its own.

**Correction from a pass-by-pass probe.** The explanation just given, that the
block becomes near-identity once the answer is settled, is wrong about the
mechanism. A linear probe on the state after each pass of the 4-layer block
(`probe_loop.py`), on problems that need 4 hops, reads off the node reached
after k hops at pass k+1 and not before:

| readable after pass | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| start node | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| after 1 hop | 0.17 | **1.00** | 1.00 | 1.00 | 1.00 |
| after 2 hops | 0.17 | 0.17 | **1.00** | 1.00 | 1.00 |
| after 3 hops | 0.17 | 0.20 | 0.20 | **0.99** | 1.00 |
| after 4 hops | 0.17 | 0.19 | 0.25 | 0.25 | **1.00** |

Each pass of the same block performs exactly one step of the chase. Passes
beyond what a problem needs still move the state by 10-16% per pass; they are
not identity, they merely stop changing the answer. The unlooped 24-layer model
reaches the same four nodes after 12, 16, 16 and 20 layers: it solves the task
with an uneven, one-off allocation of layers. Weight sharing is what produces
the reusable step. (One unexplained detail: on problems that need exactly 3
hops the final answer only becomes readable at pass 5, one pass late.)

## 3. A multiplicative residual gate is unidentifiable

![scale gate frozen](figures/fig3_scale_gate_frozen.png)

`h <- h + g * delta` with `g = sigmoid(W LN(h))` never moves from its initial
value: 0.119 in a 2.6M model over 6000 steps, 0.500 in a 135M pretrained LM over
2400 steps. The reason is a gauge freedom — shrinking `g` while scaling the block
output leaves the loss unchanged. Raising the gate's learning rate 50x moves it
to 0.126 and still does not make it task-dependent.

## 4. The same gate as a rotation is learnable

![rotation gate](figures/fig4_rot_gate_learns.png)

`theta = pi * sigmoid(W LN(h))` applied as a rotation of the update does learn:
LayerNorm removes scale but not rotation, so the block cannot absorb it. The
angle separates tasks and loop indices.

## 5. A priced gate can remove the loop entirely, without losing accuracy

![skip saves compute](figures/fig5_skip_saves_compute.png)

Make the angle decide whether a token runs the extra pass (straight-through hard
mask) and penalise the executed fraction: execution drops to zero while accuracy
stays at 1.0. The reason is that this run was trained on <=2 hops, and under
pressure the model folds 2 hops into a single pass.

## 6. A price applied from step 0 locks the depth shut

![price locks depth](figures/fig7_price_locks_depth.png)

With 4 loops always available and hops 1-3 mixed, no price keeps the gate open
through the 3-hop phase and 3-hop reaches 1.0. With a price the gate closes
within the first 2k steps, before the curriculum reaches 3-hop, and 3-hop never
exceeds 0.18. The gate also never separates by difficulty: it executes 0.95 of
extra loops for both 1-hop and 2-hop inputs, and closes at the same rate for
both.

## 7. Retrofitting a pretrained LM at matched FLOPs does not help

![retrofit](figures/fig6_retrofit.png)

Middle block looped twice, continued training, equal FLOPs for every pair
(looped runs take 33-36% more compute per step, so the baselines get
proportionally more steps).

| model | corpus | baseline | looped | gate |
|---|---|---|---|---|
| SmolLM-135M | wikitext-103 | **2.311** | 2.338 | 2.339 |
| SmolLM2-1.7B (2 seeds) | TinyStories 10x | **0.9461** | 0.9799 | 0.9784 |
| Qwen3-1.7B (2 seeds) | TinyStories 10x | **1.0250** | 1.0549 | 1.0577 |

Validation loss, lower is better, at matched training FLOPs; means over two
seeds. The seed-to-seed spread is at most 0.003 on SmolLM2 and at most 0.015 on
Qwen3, and the loop's deficit is 0.034 and 0.030. That is larger than the seed
noise, but it rests on two seeds per cell, and no confidence interval was
computed on the validation loss itself.

An earlier version of this repository reported that the loop lost because the
corpus was too small to avoid memorisation. That hypothesis was tested by
enlarging the pool 10x (20k -> 200k blocks, repetition 1.2 -> 0.12 passes): both
variants improved, the gap did not close.

**Second pass** (`results/retrofit8`): SmolLM2-1.7B on TinyStories, three
seeds per arm, warmup + cosine, 128 validation blocks scored per block so the
two arms of a comparison can be differenced block by block. Loss of the first
named arm minus the second; negative means the first is better. Mean +- sd
over seeds.

| comparison | equal tokens (step 2000) | equal FLOPs (final) |
|---|---|---|
| dense - loop x2 (layers 9:17) | +0.0003 +- 0.0012 | -0.0364 +- 0.0019 |
| dense - loop x4 (layers 7:13) | -0.1885 +- 0.0413 | -0.2493 +- 0.0357 |
| dense - unshared x2 | +0.0020 +- 0.0036 | -0.0339 +- 0.0039 |
| unshared x2 - shared x2 | -0.0017 +- 0.0025 | -0.0025 +- 0.0027 |

Three readings. At equal tokens the loop x2 arm ties the dense arm, so the
extra pass adds nothing that more data would not. At equal FLOPs it loses by
0.036, which is the price of having seen 25% fewer tokens. And looping harder
is worse, not better: four passes over a six-layer block is 0.19 nats behind
even before the FLOPs accounting.

## 8. Pretrained baselines, measured the same way

Bits-per-byte on the same TinyStories text (per-token loss is not comparable
across tokenizers), plus multiple-choice accuracy and single-sequence decode
throughput on one L40.

| model | params | passes | BPB | ARC-Easy | HellaSwag | WinoGrande | tok/s |
|---|---|---|---|---|---|---|---|
| SmolLM2-1.7B | 1.71B | 24 | 0.578 | 0.680 | 0.445 | 0.585 | 13.4k |
| Qwen3-1.7B | 1.72B | 28 | 0.770 | 0.535 | 0.350 | 0.550 | 17.9k |
| SmolLM3-3B | 3.08B | 36 | 0.566 | 0.610 | 0.465 | 0.630 | 9.8k |

Two observations that shaped the study:

- **A stronger model is not stronger here.** Qwen3-1.7B is far worse than
  SmolLM2-1.7B on this corpus; its training is aimed at reasoning and code, not
  simple narrative.
- **More parameters buy very little on this corpus**: 3B gains 0.012 BPB over
  1.7B for 1.5x the per-token compute and 1.8x the memory.

## 9. GSM8K: the thinking-model test

> **Retracted on re-verification.** Everything in this section was measured with a
> 384-token generation cap. This model's own thinking traces average about 2000
> tokens, so the cap cut nearly every trace off before the answer. Given a
> 3072-token budget, the same zero-shot model scores **0.760** on GSM8K (100
> problems, mean 2006 tokens), not 0.145. The fine-tuned models below were trained
> on GSM8K's short hand-written solutions and score 0.15-0.16: the fine-tuning took
> the model from 0.76 to 0.16. Nothing here supports a claim about looping. The
> original text is kept for the record.

Qwen3-1.7B has a thinking mode, so this is the regime the loop was designed for:
a task where a chain of reasoning has to happen before the answer. Fine-tuned on
GSM8K train, scored on 200 test problems by exact final number, at matched FLOPs
(dense 1000 steps x 28 passes, looped/gated 737 steps x 38 passes).

| run | accuracy | tokens generated |
|---|---|---|
| pretrained, no fine-tuning | 0.145 | **384 (never stops)** |
| dense fine-tune | **0.156** | **131** |
| middle block looped | 0.150 | 135 |
| looped + GLM-style gate | 0.120 | 153 |

Three things to read here.

**Fine-tuning mostly teaches the model to stop.** Zero-shot it writes until the
384-token cap; after fine-tuning it answers in 131 tokens at the same accuracy.
That is where the "shorter traces" effect lives, and it comes from supervision,
not from looping.

**The loop does not shorten traces.** 135 tokens against 131, and the gated
variant is worse on both axes (0.120, 153 tokens). GLM-5.4's claim is that the
loop replaces part of the chain of thought; here it does not.

**Elastic depth fails.** The same looped checkpoint, scored at other depths:
`L=1` gives 0.16 but never terminates (384 tokens), `L=3` collapses to 0.03. A
looped model works at its trained depth and nowhere else, which matches the
depth-specialisation seen in finding 7.

Caveats, because they matter for how much this can carry: 200 problems at 15%
accuracy has a standard error of 2.5 points, so the 0.006 gap between dense and
looped is noise and the 0.036 drop for the gate is barely one standard error.
The real content is the token counts and the depth-specialisation, not the
accuracy deltas. And 1.7B is small enough that GSM8K sits near the floor;
nothing here rules out a loop paying at 30B, where there is more reasoning to
compress.

## 10. Duplicating a layer is cheap at the front, destructive at the end

Before training, run every layer twice and measure the loss change on Qwen3-1.7B
(baseline 2.075):

| what is duplicated | best case | worst case |
|---|---|---|
| one layer | layer 1: -0.041 | layer 27: +9.06 |
| a 4-layer window | 2-5: -0.073 | 24-27: +2.33 |

Nothing helps by more than 0.073, which is 3.5% of the baseline. The model has
no segment whose computation is "unfinished". Note that the best window is 2-5,
not the semantically rich 23-26, and that duplicating the last layers destroys
the output distribution. Section 15 repeats this scan with per-block CIs on
three models: a repeat is cheap in the front and the middle — on Qwen3, 2:6
even helps by 0.07 nats before any training — and expensive only at the last
positions, where on SmolLM2 layer 22 duplicated in place costs 17 nats.

## 11. Weight sharing costs nothing detectable

**The first version of this section reported a sharing cost of 0.018 and split
the loop's deficit evenly between sharing and the extra pass. That does not
replicate.** The first number came from one seed at 135M with 64 evaluation
blocks, where a difference of 0.018 is about two standard errors.

With three seeds on SmolLM2-1.7B and a paired bootstrap:

| | loss |
|---|---|
| shared block, two passes | 0.9190 +- 0.0010 |
| deep-copied block per pass (about 15% more parameters, same compute) | 0.9165 +- 0.0031 |
| unshared - shared, per seed | +0.0004, -0.0050, -0.0029 |

The sign is not consistent across seeds and the mean (-0.0025 +- 0.0027) is
indistinguishable from zero. If anything the shared block is marginally better,
with fewer parameters. So the whole deficit of the loop in finding 7 is the
extra pass not paying for itself, and none of it is the sharing constraint.

## 12. On code, the loop reaches parity but never advantage

A synthetic Python corpus (391k functions with `while` loops, modular
arithmetic and conditionals — code whose output takes a number of sequential
steps) at equal FLOPs on Qwen3-1.7B:

| run | steps | passes | val loss at trained depth |
|---|---|---|---|
| dense | 1000 x 28 | 28 | **0.2568** |
| shared loop | 737 x 38 | 38 | **0.2567** |

A dead tie, and the looped model is depth-robust here (n=1 0.2575, n=3 0.2571)
where on narrative text it collapsed outside its trained depth. So the deficit
disappears when the task has serial structure — but it does not turn into a
gain. Paying 36% more compute to match the cheap baseline is not a win.

**This comparison is weaker than it looks.** Fine-tuning Qwen3-1.7B for 1000
steps at lr 1e-4 on the synthetic corpus destroyed its general coding ability:
HumanEval pass@1 went from **0.622 to 0.000** (164/164 stable-wrong). A rerun
at lr 1e-5 for 1500 steps gave 0.006, so it is the corpus, not the learning rate. Both arms
were destroyed, so the loss comparison holds, but no capability claim can be
made from these checkpoints.

**Status after the second pass: treat this section as void.** The synthetic
corpus is four function templates. Fine-tuning on it destroyed the model in
both arms (HumanEval 0.622 to 0.000 at lr 1e-4, and 0.006 at lr 1e-5 over
1500 steps), so the loss parity above describes two damaged models, and the
loop-count policy experiments planned on this corpus could not be run. The
raw logs were lost when another job on that host cleared the directory.

## 13. A loop at the front can beat the dense model at equal tokens; where to put it is only roughly predicted by the untrained cost

Every retrofit run above repeated a middle band of layers, chosen by proportion.
**The first version of this section compared a 4-layer loop at the front (2:6)
with an 8-layer loop in the middle (9:17) and read the 0.027 between them as
position. That was confounded: the wider loop pays twice the extra compute, so
at equal FLOPs it sees 25% fewer tokens.** The table below holds the width
fixed. Four different 4-layer windows, each run twice, each with three seeds on
SmolLM2-1.7B / TinyStories, at equal FLOPs to the dense arm (3086 steps of 28
passes against 3600 of 24) and therefore at equal tokens at step 2000.

Two things about the scoring were wrong the first time and are put right in the
numbers below (`results/retrofit10`). The runs had scored only the first 128
validation blocks, which are the easiest part of the file, and the training
pool held near-duplicates of some of what was scored. The table scores 512
blocks (262k tokens) and trains on a pool in which the 3,030 blocks sharing a
32-token window with the scored text are replaced by their nearest clean
neighbours: 1.5% of the pool, and the sampler's index sequence is unchanged.
Paired bootstrap over validation blocks, mean +- sd over seeds, loss of the
first named minus the second, so positive means the loop is worse.

| loop x2 on | to duplicate, untrained | loop - dense, equal tokens | loop - dense, equal FLOPs |
|---|---|---|---|
| 2:6 | +0.071 | **-0.0072 +- 0.0004** | +0.0079 +- 0.0006 |
| 5:9 | +0.082 | +0.0064 +- 0.0042 | +0.0255 +- 0.0028 |
| 9:13 | +0.071 | -0.0048 +- 0.0002 | +0.0108 +- 0.0006 |
| 17:21 | +0.251 | -0.0011 +- 0.0009 | +0.0152 +- 0.0011 |

The earlier run, on the first 128 blocks and the pool as it was, gave -0.0093,
+0.0120, -0.0052, -0.0020 at equal tokens and +0.0092, +0.0285, +0.0132,
+0.0162 at equal FLOPs. Rerun on those same 128 blocks with the cleaned pool
it gives -0.0075, +0.0079, -0.0038, -0.0019 and +0.0097, +0.0293, +0.0141,
+0.0170. So neither the contamination nor the small change to the pool moved a
contrast by more than 0.005, and the ordering is the same on the easy first 128
blocks as on the 384 that follow: at equal tokens every contrast is within
0.002 between the two. At equal FLOPs the loop's deficit is 0.002-0.005 smaller
on the later blocks than on the first ones, for all four windows.

Three things follow.

**Position is worth 0.003-0.007, not 0.027.** At equal width the front window
is 0.0028 +- 0.0002 ahead of the middle one at equal FLOPs and 0.0072 +- 0.0008
ahead of the back one; every seed's interval excludes zero, so the ordering
front > middle > back is real but small, a quarter of what the confounded
comparison suggested. The width effect comes from the earlier run, where the
8-layer loop in the middle is 0.0232 +- 0.0004 worse than the 4-layer one in
the same place (paired directly); it was not rerun.

**The untrained duplication cost is a rough guide, not a forecast.** On the 512
scored blocks, duplicating 2:6 and 9:13 before training costs +0.071 each, 5:9
+0.082, and 17:21 +0.251 (baseline 1.696). That order is not the trained one.
17:21 costs three times what the others do and trains about 0.010 better than
5:9. 2:6 and 9:13 cost the same and finish 0.0028 +- 0.0002 apart. 5:9 costs
0.011 more than 2:6 and finishes 0.0176 +- 0.0027 behind it at equal FLOPs and
0.0136 +- 0.0043 behind at equal tokens, the one window that loses to the dense
model. The scan does put 5:9 above 2:6, in the direction training goes, but a
0.011 gap before training and a 0.180 one both come out as less than 0.02
after it. Telling 2:6 from 9:13 took three seeds of training each.

**At equal tokens three of the four windows beat or match the dense model; at
equal FLOPs all four lose.** By 0.001 to 0.007 at equal tokens, and by 0.008 to
0.026 at equal FLOPs. So finding 7 holds as a statement about compute (the extra pass
does not pay for itself) but not as a statement about data: given the same
tokens the extra pass can add something. The size of that something, 0.007 nats
at best, is the honest measure of what a single extra pass of four layers is
worth here.

![matched windows](figures/fig9_matched_windows.png)

**Where the arms separate.** At step 250 the loops sit 0.003-0.008 behind the
dense model (the 2:6 mean of -0.008 is one seed at -0.030; the other two are
+0.004 and +0.001), and further behind by step 500-750. From step 1250 the 2:6
arm is ahead at every evaluation in all three seeds, by 0.005-0.008 between
steps 1500 and 2500. 9:13 and 17:21 cross zero between steps 1250 and 1750 and
are 0.001-0.005 ahead until the dense arm draws level again after step 2500.
5:9 is behind at every evaluation in all three seeds: furthest at step 750
(+0.016), nearest at step 2000 (+0.006). So the difference between 2:6 and 5:9
is not in where they start, which is why the untrained scan cannot see it, but
in what happens over the first few hundred steps. Why the block at 5:9 does not
catch up is not established here.

Step 2000 is the right place to read equal tokens and the right end of this
figure should not be read that way. The dense arm's cosine runs to 3600 steps
and the loop arms' to 3086, so past about step 2250 the loop arms are already
annealing while the dense arm is not, and every curve turns up. By 3000 the 2:6
lead has closed to 0.0014.

**What each pass contributes in the fine-tuned LM** (`probe_lm.py`; SmolLM2-1.7B
with layers 2:5 trained for two passes, 1000 steps, weights kept):

| passes of the block | 1 | 2 (trained) | 3 | 4 |
|---|---|---|---|---|
| validation loss | 0.9828 | 0.9669 | 0.9950 | 1.0739 |

The second pass is worth 0.016 nats, and no pass can be added or removed
without cost. Its update to the residual stream is about 40% of the first
pass's (relative norm 0.175 against 0.455) and under half that of an ordinary
later layer (mean 0.388 over the 18 layers after the block); a third pass moves
it less again (0.120). In the LM, then, the repeated block is a damped
refinement that the rest of the network is calibrated to apply exactly twice.
It is not the open-ended iteration the synthetic task shows, and its whole
contribution is of the same order as the 0.009-0.016 nats the loop moves the
loss by in the table above.

On Qwen3-1.7B the untrained scan also ranks the front highest (best window
2-5, -0.073; the 10-13 window used for its GSM8K runs was about 0), and a
front-window loop starts fine-tuning from a held-out loss of 0.209 on the dense
model's traces against 0.316 for a middle-window one (section 14). Neither was
trained at matched width on that model, and given the 5:9 result above the
starting loss is a rough guide at most.

## 14. Thinking regime, done properly

Qwen3-1.7B with thinking enabled on GSM8K. Test: 200 problems, greedy, 3072-token
budget. Fine-tuning data: traces the dense model sampled itself on 4000 training
problems, keeping the 3162 with a correct final answer; 2679 fit in 2560 tokens
and 200 were held out. AdamW at lr 1e-5, chosen on held-out trace loss, with the
loss on generated tokens only.

| model | passes | accuracy | tokens | capped |
|---|---|---|---|---|
| no fine-tuning, dense | 28 | 0.770 | 1904 | 44 |
| no fine-tuning, loop x2 on 10:20 | 38 | 0.495 | 2468 | 101 |
| fine-tuned, dense, 400 steps, 2 seeds | 28 | 0.810, 0.805 | 1869, 1836 | 39, 37 |
| fine-tuned, loop x2 on 10:20, 295 steps, 2 seeds, equal FLOPs | 38 | 0.840, 0.790 | 1730, 1834 | 31, 39 |
| fine-tuned, loop x2 on 2:6, 350 steps, 2 seeds, equal FLOPs | 32 | 0.795, 0.820 | 1807, 1851 | 37, 34 |
| fine-tuned, loop x2 on 2:6, 400 steps, 2 seeds, equal steps | 32 | 0.800, 0.825 | 1898, 1874 | 37, 36 |

Three readings. Untrained looping halves the model. Fine-tuning on its own
traces repairs it completely, to 0.815 against the dense arm's 0.8075, which is
a tie at this sample size (one standard error is about 2.8 points). And the
trace does not get shorter in any meaningful way: 1782 tokens against 1852,
less than the spread between the two seeds of the loop arm.

The loop arm on 10:20 was still improving on held-out loss at step 295 (0.159,
against 0.145 for the dense arm, which had plateaued by step 50), so it was the
less converged of the two. Placing the block at the front fixes that starting
point (held-out 0.256 before training, against 0.316) and changes nothing in
the outcome: 0.8075 against 0.8075 at equal FLOPs, 0.812 at equal steps,
and 1829 tokens at equal FLOPs against 1852.

Across the five looped arms, accuracy is 0.790-0.840 and trace length
1730-1898 tokens; both lie inside the spread of the dense arm's own two seeds. At this
scale, in this regime, looping neither helps nor hurts, and it does not move
thinking into depth: the token counts are within noise of the dense arm, while
each token costs 14-36% more to decode.

## 15. The layers are specialised by depth, not by function

Removing one middle layer costs almost nothing (section 10). That leaves two
readings — the layers are interchangeable, or they are specialised but redundant
— and the difference decides what a loop can mean. `layer_identity.py` asks the
question directly: inference only, 128 TinyStories validation blocks of 512
tokens, paired bootstrap over blocks. SmolLM2-1.7B (24 layers, baseline loss
1.4816), Qwen3-1.7B (28, 2.0614), SmolLM-135M (30, 1.9528).

**A few layers carry the model.** Ablation cost, worst few against the rest:

| | worst layers | everything else |
|---|---|---|
| SmolLM2-1.7B | 1: +13.14, 0: +7.98, 7: +3.24, 23: +2.13 | median +0.085, max +0.42 |
| Qwen3-1.7B | 0: +15.11, 1: +3.05, 2: +2.89 | median +0.093, max +0.28 |
| SmolLM-135M | 0: +8.12, 11: +1.70, 1: +1.05, 29: +0.65 | median +0.17, max +0.32 |

On Qwen3 the middle is not merely redundant, it is too deep: removing layer 10,
14, 15 or 27 makes the loss *better* (-0.019, -0.023, -0.026, -0.021), and
removing 10 and 14 together costs +0.024. No layer of either SmolLM is better
gone, but none of their middle layers is load-bearing either.

![layer identity](figures/fig8_layer_identity.png)

**The weights are not interchangeable — except with the neighbour.** Replace
layer i by a copy of another layer's weights (layer count unchanged, so this
measures the cost of losing layer i's own function):

| substitution | SmolLM2-1.7B | Qwen3-1.7B | SmolLM-135M |
|---|---|---|---|
| copy of i+1 into slot i | median +0.23 | median +0.16 | median +0.32 |
| copy of i+8 into slot i | median +1.63 | median +1.91 | median +0.82 |
| copy of i-8 into slot i | median +0.18 | median +0.04 | not run |
| far/next ratio | 7x | 12x | 2.6x |

A neighbouring layer can stand in for a layer; one eight layers away cannot. The
function changes smoothly with depth, and over eight layers it changes
completely. The ratio is smallest at 135M — depth specialisation grows with
model size, though these are three different families, so that is a hint rather
than a scaling law.

**What matters is the direction, not the distance.** Copying layer i-8 into slot
i leaves layer i-8 where it was and runs its weights again later; that costs a
median +0.18 on SmolLM2 (range +0.09..+0.23) and +0.04 on Qwen3 (-0.04..+0.14),
as cheap as the neighbour swap and 9x and 50x cheaper than the twin-far test,
which moves the same weights in the other direction. The sharpest pair: on
SmolLM2, putting a copy of layer 3 into slot 11 costs +0.086, while moving layer
11 back to position 3 costs +5.52. A layer's weights are matched to the state
they will see; a state that has been processed further is close enough, one that
has been processed less is not.

**Order matters globally, not locally.** Swapping two neighbours is free, and
sometimes helps; permuting the same 12 layers is catastrophic:

| | SmolLM2-1.7B | Qwen3-1.7B | SmolLM-135M |
|---|---|---|---|
| swap 3,4 | +0.022 | +0.013 | +0.031 |
| swap 11,12 | +0.050 | -0.001 | +0.195 |
| swap 15,16 | +0.094 | -0.067 | +0.124 |
| shuffle 6:17 (3 seeds) | +2.12, +6.65, +6.52 | +2.07, +3.34, +3.25 | +7.81, +6.26, +6.95 |
| reverse 6:17 | +5.25 | +4.64 | +8.44 |

Qwen3's neighbour swaps at 3,4 / 7,8 / 11,12 are +0.013, +0.012 and -0.001 with
CIs that include zero; every other number in the table excludes it.

So the model implements a *sequence* whose consecutive steps are close enough to
commute, and the sequence as a whole is load-bearing. A block is not portable in
either direction (move 2:5 after 12: +4.18/+5.93; move 10:13 to position 2:
+9.57/+3.23). A single layer is portable in one direction only: moving layer 5
to position 15 costs +0.108 on SmolLM2 and +0.007 on Qwen3 (CI includes zero),
while moving layer 11 back to position 3 costs +5.52 and +2.42. Applying a layer
to a *more* processed state is nearly harmless; applying it to a *less*
processed one is not. That is what "each layer is tuned to the statistics of the
residual stream at its depth" looks like when it is measured.

**Running a layer twice is the atom of a loop, and it costs little until the
end.** Duplicating a layer in place, or a window, before any training:

| | SmolLM2-1.7B | Qwen3-1.7B | SmolLM-135M |
|---|---|---|---|
| one layer, median over all layers | +0.10 | +0.06 | +0.06 |
| dup 2:6 | +0.079 | **-0.069** | +0.121 |
| dup 5:9 | +0.089 | not run | not run |
| dup 9:13 | +0.086 | +0.013 | +0.362 |
| dup 17:21 | +0.297 | not run | not run |
| dup 22 in place | +17.05 | +0.077 | +0.075 |
| append 2:6 at the end | +0.038 | +0.014 | +0.535 |

On SmolLM2 every layer from 2 to 21 can be run twice for between +0.014 and
+0.20 nats, one to thirteen percent of the baseline, except layer 6 (+0.41).
The ends are another matter: layers 0, 1, 23 and 22 cost +1.3, +2.3, +3.7 and
+17.1. On Qwen3 no layer costs more than +0.08, and the front window *improves*
the model by 0.07 nats before any training.

**The untrained cost is a rough guide, not a forecast.** On the 512 blocks
section 13 scores, the one window that starts expensively, 17:21 at +0.251,
ends 0.0072 +- 0.0008 behind 2:6 at equal FLOPs and ties the dense model at
equal tokens (-0.0011 +- 0.0009). Meanwhile 2:6, 5:9 and 9:13 cost +0.071,
+0.082 and +0.071 to duplicate, and after training they finish 0.018 apart at
equal FLOPs, with 5:9 0.006 worse than the dense model at equal tokens. So the
scan is only a rough guide: 17:21 is three times dearer than the rest and
trains about as well as 9:13; 2:6 and 9:13 are equally cheap and finish 0.003
apart; 5:9 is 0.011 dearer than 2:6 and finishes 0.018 behind it. Telling 2:6
from 9:13 took three seeds of training each.

What the scan does explain is the direction. A loop applies a block's weights at
a later depth, which the move and twin tests above show is the cheap direction:
a state that has been processed further is close enough to what the weights
expect, a state processed less is not. That is also what the loop is not. The
repeated block is not iterating; it applies the same function to a state it has
already produced once, and the later layers absorb that as a damped refinement
(the probe in section 13: the second pass is worth 0.016 nats and moves the
state 40% as much as the first).

## What this does and does not show

**Shown.** Looping supplies serial depth that width cannot (synthetic, 1-4 hops).
Scale gates on the residual are a dead end. Rotation gates and straight-through
halting are learnable and can remove compute. On next-token prediction over two
corpora the loop loses at matched FLOPs on every model tried (135M, 1.7B
SmolLM2, 1.7B Qwen3, two seeds). On GSM8K with a thinking model it neither
raises accuracy nor shortens the trace, and a looped checkpoint does not work at
depths other than the one it was trained at. The middle layers are redundant and
specialised by depth: a layer can trade places with its neighbour for free but
not with one eight layers away. A 4-layer block run twice is within 0.01 of the
dense model at equal tokens in three of four placements and loses at equal FLOPs
in all four.

**Not shown.** That the loop cannot pay at a scale where there is real reasoning
to compress. The thinking-regime result is a tie at 1.7B with two seeds. Why
two front windows that cost about the same to duplicate end 0.018 apart is not
explained. Nor
has any gate learned to allocate depth by difficulty: findings 3-6 are
single-seed synthetic results and were not re-run. All of it is at 135M-1.7B;
GLM-5.4 reports its gain from a 30B ablation with a middle-block loop, and
nothing here contradicts that.

**What a decisive test would need.** A model large enough that a reasoning task
sits well above its floor, a loop placed by measurement rather than by proportion,
and several seeds with per-item scores.

## Retractions

Three claims in earlier versions of this repository were wrong, and all three
were wrong for the same reason — runs stopped before the phase change:

| earlier claim | what happened |
|---|---|
| 3-hop is not learnable | learnable; needs 12k+ steps |
| a compute price locks the depth out | no; a priced run learned 3-hop at 15k steps |
| extra loops never teach a new hop | they do; 4-hop was learned at 24k steps |
| GSM8K sits near the floor for this model (0.145) | truncation: 0.760 with a 3072-token budget |
| fine-tuning mostly teaches the model to stop, accuracy held | it took accuracy from 0.76 to 0.16 |
| lr 1e-5 is safe on the synthetic code corpus | 1500 steps gave HumanEval 0.006 |
| width cannot replace depth | unlooped 16- and 24-layer stacks solve 4 hops as well as the loop; the loop saves parameters |
| weight sharing costs 0.018 | three seeds: -0.0025 +- 0.0027, sign not consistent |
| validation loss tables mixing best and final checkpoints | with cosine, final is best in all 6 runs |
| which layers are repeated is not the main factor | at matched width front against middle is 0.003, not 0.027; the front loop beats dense by 0.007 at equal tokens |
| the untrained duplication cost is a good prior for where to put a loop | 2:6, 5:9 and 9:13 cost +0.07 to +0.08 to duplicate and finish 0.018 apart at equal FLOPs; 17:21 costs 3.5 times as much and trains within 0.007 of 2:6 |
| after the answer is settled the extra passes become near-identity | they still move the state 10-16% per pass; what is true is that on this task each pass is one step of the chase |


## Pitfalls found the hard way

Each of these cost at least an hour, and every one would have been caught by a
six-step smoke test before the long run.

| symptom | cause |
|---|---|
| loss 0.0000, model useless | lr 1e-4 for 1000 steps is enough to destroy a 1.7B model on a narrow corpus (HumanEval 0.62 -> 0.00). Use 1e-5-scale lr and re-check general ability during training, not only at the end. |
| `IndexError: list index out of range` at layer 28 | Qwen3 indexes `config.layer_types[i]` per layer; a repeated layer list needs `layer_types` repeated too. |
| generation crashes with shape 238 vs 119 | weight-shared layers carry a fixed `layer_idx`, so two passes collide in the KV cache. Pass `use_cache=False` when the stack is repeated. |
| launch "succeeds" but nothing runs | zsh does not word-split `set -- $spec`; use `IFS= read` or a script file. |
| `unrecognized arguments: --seed 1` | the updated script had not been synced to that machine. |
| `Repo id must be in the form ...` for a local path | the model directory was incomplete (no `config.json` yet) when the run started. |
| `--eval_depths 1,2` rejected | that flag takes one int in `retrofit2.py` and a comma list in `gsm8k.py`. |
| a looped checkpoint loads silently into the wrong layers | a checkpoint saved at depth L lists the coda at shifted indices. Load into the base layout first (`scripts/canonicalize.py`), then repeat the stack. |
| looped stack with KV cache gives wrong or crashing output | every position needs its own `layer_idx`, the coda included. Deep-copy the block per pass and renumber all positions. |
| results and model directories vanished mid-project | another job on the shared host cleared `/data/wangyue/runs`. Keep logs in git; the 135M shared/unshared logs and the HumanEval stability data were not recoverable. |
| every validation loss is a little optimistic | the TinyStories train and valid files were cut from one stream: 6631 of 21,989 validation stories are in the training file verbatim, and 8.8% of the scored text lies in a 32-token stretch that is also in the training pool. A run samples with replacement from 200,000 blocks and draws 8-13% of them, so it had seen 1.8-2.3% of the scored tokens by the time it was scored. Arms with the same seed draw the same blocks, so a paired contrast is exposed on both sides up to the equal-token point and differs by 0.05-0.10% of scored tokens at equal FLOPs. `scripts/contamination.py` replays a run's sampler. New runs clean the training pool instead of the validation text: `scripts/decontaminate_pool.py` replaces the 3,030 blocks (1.5%) that share a 32-token window with the scored text by their nearest clean neighbour, which keeps the pool size and so the sampler's index sequence; `scripts/scored_overlap.py` checks the result. Taking the overlapping stories out of the validation file instead (`scripts/make_clean_valid.py`) leaves the atypical stories, which are the harder ones: a scored block with a near-duplicate in the pool reads 1.27 at step 250, one without 1.42. |
| every absolute validation loss is flattering | the runs scored 128 validation blocks, the first 65k tokens of a 4.7M-token file. At step 250 the same model reads 1.11 on them and 1.46 on the next 384 blocks; at the end of training 0.88 against 1.29. Absolute losses in retrofit8/9 describe an unusually easy slice; contrasts between arms on it are within 0.002 of those on the rest of the file at equal tokens. Score at least 512 blocks (`--eval_blocks`). |

## What to try next

The gate experiments failed because supervised loss carries no signal for "how
many loops should this example get", and because fixed-depth training makes the
loop count unusable at any other depth. Both have known fixes:

1. **Train with a random loop count** so the model is depth-robust. This was
   verified on the synthetic task (L sampled 1..6, model usable at every depth)
   but never applied to a pretrained-LM retrofit.
2. **Choose the loop count with a bandit or GRPO**, rewarding `correct - lambda
   * loops`. With only a handful of actions this needs REINFORCE with a
   baseline, not token-level policy gradients. The pieces already exist:
   `eval_code.py` generates and runs tests, `retrofit2.py` builds the loop.

Open question this repository cannot answer: whether looping pays when the
parameter budget, not the FLOP budget, is the binding constraint. That needs a
model large enough that a reasoning task sits well above its floor.

## Files

```
loopgate.py      synthetic task, looped model, gates, curriculum, eval
retrofit2.py     middle-block loop retrofit of a pretrained LM
gsm8k.py         thinking-model fine-tune + generation eval
measure.py       pretrained baselines: BPB, MC accuracy, decode throughput
eval_mc.py       multiple-choice scoring by log-likelihood
figures.py       builds figures/ from results/
fig_identity.py  builds fig8 from the layer_identity logs
fig_windows.py   builds fig9 from the matched-window retrofit runs
serve_status.py  read-only live status page over the jsonl logs
verify_stats.py  paired bootstrap over per-block validation losses
oracle_check.py  HumanEval harness check against the canonical solutions
decode_bench.py  decode throughput, cache handling for a repeated stack
gen_traces_fast.py  sample the model's own thinking traces (KV-cached loop)
sft_think.py     fine-tune on those traces, dense or looped, then score GSM8K
scripts/canonicalize.py  rewrite a checkpoint saved at any loop depth into base form
probe_loop.py     pass-by-pass readout of a looped synthetic model
probe_lm.py       loss and per-pass update size for 1-4 passes of a fine-tuned LM block
layer_identity.py is a layer's own weight / order / duplication needed? (ablate, twin, swap, move, dup)
scripts/identity_summary.py  condense those logs into the README numbers
scripts/window_compare.py  matched-width window comparison: 2:6, 5:9, 9:13 and 17:21 against dense
scripts/relay_runs.sh  copy a run directory from the training host to the status-page host via this Mac
scripts/contamination.py  replay a run's sampler and measure how much of the scored text it drew
scripts/decontaminate_pool.py  replace the training blocks that share a window with the scored text
scripts/scored_overlap.py  which scored blocks have a near-duplicate in a training pool
scripts/make_clean_valid.py  build a validation file with no text shared with the training file
scripts/         run launchers and log analysers
results/         raw jsonl (loopgate/, retrofit*/, qwen3/, gsm8k/, measure.jsonl); results/identity/ has the layer scans
```

Reproduce a figure:

```bash
python3 figures.py results figures
```

Run a synthetic experiment (one GPU, about 10 minutes):

```bash
python3 loopgate.py --variant loop_fixed --rope --hops_schedule --L_ge_hops \
  --hops_max_train 4 --fixed_L 6 --aux_mode last --d 256 --ffn 1024 --heads 8 \
  --steps 24000 --tag my_run
```

## References

- Saunshi et al., *Reasoning with Latent Thoughts: On the Power of Looped Transformers*, ICLR 2025, arXiv:2502.17416
- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent-Depth Approach*, arXiv:2502.05171
- Zhu et al., *Scaling Latent Reasoning via Looped Language Models* (Ouro), arXiv:2510.25741
- Bae et al., *Relaxed Recursive Transformers*, ICLR 2025, arXiv:2410.20672
- Li et al., *InfiLoop*, arXiv:2610.11570
- *Matched or Not? A Compute-Accounted Review of Looped Language Models*, zenodo.org/records/23245561
