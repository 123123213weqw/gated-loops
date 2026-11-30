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
multi-step reasoning) has **not** been tested properly yet: the first attempt
was invalidated by a generation cap (see section 9).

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

## 10. Duplicating any layer makes it worse

Before training, run every layer twice and measure the loss change on Qwen3-1.7B
(baseline 2.075):

| what is duplicated | best case | worst case |
|---|---|---|
| one layer | layer 1: -0.041 | layer 27: +9.06 |
| a 4-layer window | 2-5: -0.073 | 24-27: +2.33 |

Nothing helps by more than 0.073, which is 3.5% of the baseline. The model has
no segment whose computation is "unfinished". Note that the best window is 2-5,
not the semantically rich 23-26, and that duplicating the last layers destroys
the output distribution.

## 11. The cost of sharing is 0.018, and the cost of looping is another 0.018

Three-way comparison at equal FLOPs on SmolLM-135M (TinyStories, 120k pass-steps):

| run | passes | params | validation loss |
|---|---|---|---|
| dense | 30 | 135M | **1.2529** (at 90k passes) |
| unshared loop | 40 | 155M | 1.2711 |
| shared loop | 40 | 135M | 1.2888 |

```
shared -> unshared   -0.018   (gradients no longer accumulate across passes)
unshared -> dense    -0.018   (the extra 33% compute buys nothing)
```

Half the loop's deficit is the weight-sharing constraint, half is that the extra
pass does not pay for itself. Since looping *is* weight sharing, the first half
is not removable.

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

## What this does and does not show

**Shown.** Looping supplies serial depth that width cannot (synthetic, 1-4 hops).
Scale gates on the residual are a dead end. Rotation gates and straight-through
halting are learnable and can remove compute. On next-token prediction over two
corpora the loop loses at matched FLOPs on every model tried (135M, 1.7B
SmolLM2, 1.7B Qwen3, two seeds). On GSM8K with a thinking model it neither
raises accuracy nor shortens the trace, and a looped checkpoint does not work at
depths other than the one it was trained at.

**Not shown.** That the loop cannot pay at a scale where there is real reasoning
to compress. The negative results here are all at 135M-1.7B, on tasks either
without serial structure (language modelling). The one attempt in the
thinking regime was invalid (section 9). GLM-5.4 reports its gain from a 30B ablation with the same
middle-block loop; nothing in this repository contradicts that, and the
mechanism result in finding 1 is consistent with it.

**What a decisive test would need.** A model large enough that a reasoning task
sits well above its floor (>7B, >50% accuracy), a loop that spans enough layers
to matter, and enough compute to train it properly. That is out of reach of the
two machines used here.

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
