# Gated Loops

Can a small transformer stack be looped to get depth for free, with a learned
gate deciding how much of each extra pass to use?

This is a small-scale empirical study (1–13M parameter models, plus a 135M
retrofit). Every claim below is backed by a figure and the raw jsonl logs in
`results/`.

## Setup

**Synthetic task.** Pointer chasing over shuffled pairs. The model sees a list
of `(a, b)` pairs, a start token, and a hop count `h`; it must emit the token
`h` hops away. `h` is the serial depth requirement: one attention lookup per
hop. `copy` (emit the token at a given index) is the shallow control.

**Model.** 4 pre-norm transformer blocks (d=256, 8 heads, RoPE), shared across
`L` loop passes. Plain baseline is `4L` distinct blocks.

**Training.** Curriculum over hops (1 → 2 → 3), loop count sampled so that
`L ≥ h`, loss on the final exit only. 12k steps, batch 256.

All runs were done on 3× RTX 4090 D. Each run is 5–12 minutes.

## Findings

### 1. Required depth is set by the task, not by parameter count

![depth vs params](figures/fig1_depth_vs_params.png)

Scaling the model 4× (3.2M → 12.7M) does not change the loop count at which
3-hop locks in. It is always exactly `L=3`, and never `L=1` or `L=2`. Serial
steps cannot be bought with width.

### 2. Extra loops are harmless but do not add reasoning

![extra loops](figures/fig2_extra_loops.png)

A model trained on ≤2 hops holds ceiling out to `L=32` and never learns 3 or 4
hops at any loop count. The shared block learns to become near-identity once
the answer is settled; it does not learn to iterate further.

### 3. A multiplicative residual gate is unidentifiable

![scale gate frozen](figures/fig3_scale_gate_frozen.png)

A per-channel sigmoid gate on the residual update, `h ← h + g ⊙ Δ`, never
moves from its initial value, in a 2.6M model or in a 135M pretrained LM. The
reason is a gauge freedom: `g` can be shrunk while the block output is scaled
up, leaving the loss unchanged. Raising the gate's learning rate 50× only moves
it from 0.119 to 0.126 and does not make it task-dependent.

### 4. The same gate as a rotation angle is identifiable

![rotation gate](figures/fig4_rot_gate_learns.png)

Writing the gate as a per-token rotation `θ = π·σ(W·LN(h))` applied to the
update makes it learnable: LayerNorm removes scale but not rotation, so the
block cannot absorb it. The angle moves, and it separates tasks and loop steps.

### 5. With a compute price the gate shuts the loop off, and accuracy holds

![skip saves compute](figures/fig5_skip_saves_compute.png)

When the angle also decides whether a token runs the extra pass at all
(straight-through hard mask) and the executed fraction is penalised, execution
drops to zero at every price level while accuracy stays at 1.0.

This is the catch: the model does not allocate depth by difficulty. Given a
price it closes the loop for every input. Accuracy holds because this run was
trained on ≤2 hops, and under pressure the model folds 2-hop into a single
4-layer pass: with a price, 2-hop is 1.0 even at `L=1`, against 0.167 for the
fixed-step loop. It does not do this for 3 hops (finding 6).

### 6. A compute price applied too early locks the depth shut

![price locks depth](figures/fig7_price_locks_depth.png)

Direct test: 4 loops always available, hops 1–3 mixed, curriculum over hops.
With no price the gate stays open through the 3-hop phase and 3-hop reaches
1.0. With a price it closes within the first 2k steps, while the curriculum is
still on 1-hop, and 3-hop then never exceeds 0.18 at any price level.

Two things follow. The gate does not separate by difficulty: with no price it
executes 0.95 of extra loops for both 1-hop and 2-hop inputs, and with a price
it closes at the same rate for both. And a compute penalty cannot be applied
from step 0 without a warm-up, because it removes the depth the model has not
yet learned to use.

### 7. Retrofitting a pretrained LM does not beat plain continued training

![retrofit](figures/fig6_retrofit.png)

SmolLM-135M with the middle 10 of 30 layers looped (+33% passes, the
proportion GLM-5.4 uses) or the whole stack looped (+100%), then continued on
wikitext-103. Best validation loss is 2.311 without the loop versus 2.338–2.340
with it. Note the validation loss rises from the first eval while training loss
falls: wikitext is in SmolLM's pretraining data, so this metric overfits early
and the comparison should be read as "no advantage", not as a precise margin.

## What this does and does not show

**Shown.** Looping buys serial depth that width cannot. Scale gates on the
residual are a dead end for adaptive compute. Rotation gates are learnable. A
priced gate can remove the extra pass entirely without loss, but pricing from
step 0 prevents deeper tasks from being learned at all.

**Not shown.** Adaptive *allocation* of depth by difficulty. Every result here
is a gate that is uniformly open or uniformly closed.

**One unreplicated observation.** The no-price run with a fixed `L=4` is the
only run in the whole study that learned 3-hop (1.0 at 12000 steps); six
earlier seeds with randomly sampled `L` all stalled at 0.18–0.25. This is a
single seed and the difference may be the fixed loop count or chance. It has
not been followed up.

**Caveat.** The largest model is 135M with 5M tokens of continued training.
GLM-5.4 reports gains from the same middle-block loop at 30B, where more of the
computation is worth doing twice. Nothing here contradicts that; it says the
benefit is not present at small scale.

## Files

```
loopgate.py      synthetic task, looped model, gates, training, eval
retrofit.py      whole-stack loop on a pretrained LM
retrofit2.py     middle-block loop on a pretrained LM
figures.py       builds figures/ from results/
scripts/         run launchers and log analysers
results/         raw jsonl logs (loopgate/, retrofit/, retrofit2/)
```

Reproduce a figure:

```bash
python3 figures.py results figures
```

Run a synthetic experiment (needs one GPU):

```bash
python3 loopgate.py --variant loop_fixed --rope --hops_schedule --L_ge_hops \
  --hops_max_train 3 --aux_mode last --d 256 --ffn 1024 --heads 8 \
  --steps 12000 --tag my_run
```

## References

- Saunshi et al., *Reasoning with Latent Thoughts: On the Power of Looped Transformers*, ICLR 2025, arXiv:2502.17416
- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent-Depth Approach*, arXiv:2502.05171
- Zhu et al., *Scaling Latent Reasoning via Looped Language Models* (Ouro), arXiv:2510.25741
- Bae et al., *Relaxed Recursive Transformers*, ICLR 2025, arXiv:2410.20672
- Li et al., *InfiLoop*, arXiv:2610.11570
- *Matched or Not? A Compute-Accounted Review of Looped Language Models*, zenodo.org/records/23245561
