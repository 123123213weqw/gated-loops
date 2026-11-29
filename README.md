# Gated Loops

Does looping a transformer's own layers buy anything that more parameters cannot?
This repository is a small-scale study, mostly negative, with one clear positive
mechanism result.

Everything below is backed by a figure or by raw jsonl in `results/`.

## The short version

**Looping buys serial depth.** On a task whose depth requirement is explicit
(pointer chasing with `h` hops), a 4-layer stack looped `L` times solves it
exactly when `L >= h`, at every model size, and no amount of width substitutes
for that.

**On language modelling it does not pay.** Fine-tuning a pretrained LM with a
looped middle block, at matched FLOPs, is worse than fine-tuning the same model
without the loop, on three models (135M, 1.7B SmolLM2, 1.7B Qwen3), two corpora
(wikitext, TinyStories) and two seeds.

**The likely reason is that next-token prediction does not need serial depth.**
The regime where looping should pay (a thinking model on a task requiring
multi-step reasoning) is the one tested last; see the GSM8K section.

## 1. Looping buys depth, and width cannot replace it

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

## 2. Extra loops never teach a new hop

![extra loops](figures/fig2_extra_loops.png)

A model trained on <=2 hops holds accuracy out to `L=32` and never learns 3 or 4
hops at any loop count. The shared block learns to become near-identity once the
answer is settled; it does not learn to iterate further on its own.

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
| SmolLM2-1.7B | TinyStories 10x | **0.9444** | 0.9784 | 0.9779 |
| Qwen3-1.7B (2 seeds) | TinyStories 10x | **1.0758** | 1.1050 | 1.1078 |

Validation loss, lower is better, at matched training FLOPs. The Qwen3 numbers
are means over two seeds; the seed spread is 0.005-0.011 and the loop's deficit
(0.028-0.034) is three times that.

An earlier version of this repository reported that the loop lost because the
corpus was too small to avoid memorisation. That hypothesis was tested by
enlarging the pool 10x (20k -> 200k blocks, repetition 1.2 -> 0.12 passes): both
variants improved, the gap did not close.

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

## What this does and does not show

**Shown.** Looping supplies serial depth that width cannot (synthetic, 1-4 hops).
Scale gates on the residual are a dead end. Rotation gates and straight-through
halting are learnable and can remove compute. On next-token-prediction
fine-tuning, the loop loses at matched FLOPs on every model and corpus tried.

**Not shown.** That looping is useless for the case it was designed for. All of
the LM results above are on tasks with no serial structure: a token is
predictable from its context without iterating. GLM-5.4's claim is about
thinking models, where the loop replaces part of an explicit chain of thought.
Measuring that regime came last, which is why the negative results here do not
contradict it.

## GSM8K: the test that actually exercises the claim

`gsm8k.py` fine-tunes Qwen3-1.7B (which has a thinking mode) on GSM8K and scores
generated answers, plus the number of tokens emitted. Dense, looped and gated
runs are matched on FLOPs, and looped runs are evaluated at several depths.
Results land in `results/gsm8k/results.jsonl`; this section will be rewritten
when they are in.

## Retractions

Three claims in earlier versions of this repository were wrong, and all three
were wrong for the same reason — runs stopped before the phase change:

| earlier claim | what happened |
|---|---|
| 3-hop is not learnable | learnable; needs 12k+ steps |
| a compute price locks the depth out | no; a priced run learned 3-hop at 15k steps |
| extra loops never teach a new hop | they do; 4-hop was learned at 24k steps |

## Files

```
loopgate.py      synthetic task, looped model, gates, curriculum, eval
retrofit2.py     middle-block loop retrofit of a pretrained LM
gsm8k.py         thinking-model fine-tune + generation eval
measure.py       pretrained baselines: BPB, MC accuracy, decode throughput
eval_mc.py       multiple-choice scoring by log-likelihood
figures.py       builds figures/ from results/
serve_status.py  read-only live status page over the jsonl logs
scripts/         run launchers and log analysers
results/         raw jsonl (loopgate/, retrofit*/, qwen3/, gsm8k/, measure.jsonl)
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
