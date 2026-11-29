"""Minimal testbed for gated looping.

Question: does a state-dependent, zero-initialised per-layer gate let a small
stack loop more times than it was trained on, and does the gate close on easy
examples while staying open on depth-bound ones?

Three synthetic tasks share one vocabulary:
  - copy:    emit the token at a given index            (shallow)
  - modsum:  sum of n digits mod 10                     (medium)
  - ptr:     follow h pointer hops through shuffled pairs (depth ~ h)

Variants:
  - loop_gated: 4 shared layers, gate on the layer delta for loop >= 2
  - loop_fixed: same but gate == 1
  - plain:      4*train_loops distinct layers, no loop
"""

import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- vocabulary
BOS, SEP, Q = 10, 11, 12
T_PTR, T_COPY, T_SUM = 13, 14, 15
PAD = 16
IDX_BASE = 20  # 20..31 -> copy index 0..11
VOCAB = 40
MAXLEN = 64


# ------------------------------------------------------------------- task gen
def make_sample(task, rng, hops=None, n=None):
    if task == "copy":
        n = n or rng.randrange(4, 12)
        toks = [rng.randrange(0, 10) for _ in range(n)]
        idx = rng.randrange(0, n)
        return [BOS, T_COPY] + toks + [Q, IDX_BASE + idx], toks[idx]

    if task == "modsum":
        n = n or rng.randrange(4, 13)
        digs = [rng.randrange(0, 10) for _ in range(n)]
        return [BOS, T_SUM] + digs + [Q], sum(digs) % 10

    # ptr: chain over a random permutation of 9 tokens, pairs shuffled
    hops = hops or rng.randrange(1, 4)
    nodes = rng.sample(range(10), 9)
    pairs = [[nodes[i], nodes[i + 1]] for i in range(8)]
    rng.shuffle(pairs)
    flat = [t for p in pairs for t in p]
    return [BOS, T_PTR] + flat + [Q, nodes[0], hops], nodes[hops]


def batch(tasks, bs, device, rng, hops=None, n=None):
    xs, ys = [], []
    for i in range(bs):
        t = tasks[i % len(tasks)]
        h = hops[i % len(hops)] if hops else None
        x, y = make_sample(t, rng, hops=h, n=n)
        xs.append(x)
        ys.append(y)
    m = max(len(x) for x in xs)
    X = torch.full((len(xs), m), PAD, dtype=torch.long)
    for i, x in enumerate(xs):
        X[i, : len(x)] = torch.tensor(x)
    Y = torch.tensor(ys)
    return X.to(device), Y.to(device), None


def fixed_eval_sets(device, per=96, seed=1234):
    import random

    r = random.Random(seed)
    sets = {}
    for task, kw in [("copy", {}), ("modsum", {})]:
        xs, ys = [], []
        for _ in range(per):
            x, y = make_sample(task, r)
            xs.append(x)
            ys.append(y)
        m = max(len(x) for x in xs)
        X = torch.full((per, m), PAD, dtype=torch.long)
        for i, x in enumerate(xs):
            X[i, : len(x)] = torch.tensor(x)
        sets[task] = (X.to(device), torch.tensor(ys).to(device))
    for h in range(1, 9):
        xs, ys = [], []
        for _ in range(per):
            x, y = make_sample("ptr", r, hops=h)
            xs.append(x)
            ys.append(y)
        m = max(len(x) for x in xs)
        X = torch.full((per, m), PAD, dtype=torch.long)
        for i, x in enumerate(xs):
            X[i, : len(x)] = torch.tensor(x)
        sets[f"ptr{h}"] = (X.to(device), torch.tensor(ys).to(device))
    return sets


# -------------------------------------------------------------------- modules
class Block(nn.Module):
    def __init__(self, d, nh, ffn):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nh, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, h, mask, cos=None, sin=None):
        n = self.ln1(h)
        a, _ = self.attn(n, n, n, attn_mask=mask, need_weights=False)
        h = h + a
        return h + self.mlp(self.ln2(h))


def _rotate(x, cos, sin):
    """x: (B, nh, T, hd), cos/sin: (T, hd/2)"""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class RotaryBlock(nn.Module):
    """Pre-norm block with RoPE on q/k, so the token axis matches modern LLMs."""

    def __init__(self, d, nh, ffn):
        super().__init__()
        assert d % nh == 0
        self.nh, self.hd = nh, d // nh
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, h, mask, cos=None, sin=None):
        B, T, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(B, T, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        if cos is not None:
            q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        att = (att + mask).softmax(-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, d)
        h = h + self.proj(o)
        return h + self.mlp(self.ln2(h))


def rotate_by(h, theta):
    """Rotate each channel pair of h by its own angle. theta: (B, T, d/2)."""
    x1, x2 = h[..., 0::2], h[..., 1::2]
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class RotGate(nn.Module):
    """Adaptive depth as a rotation: one angle per token per channel pair.

    Norm-preserving, so it cannot be absorbed by rescaling the block output,
    unlike a multiplicative residual gate.
    """

    def __init__(self, d, bias):
        super().__init__()
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.proj = nn.Linear(d, d // 2, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, float(bias))

    def forward(self, h):
        return math.pi * torch.sigmoid(self.proj(self.ln(h)))


class Gate(nn.Module):
    """Per-channel sigmoid gate on the whole-layer delta, shared across loops."""

    def __init__(self, d, bias, use_step=False):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d))
        self.b = nn.Parameter(torch.full((d,), float(bias)))
        self.u = nn.Parameter(torch.zeros(d)) if use_step else None
        self.ln = nn.LayerNorm(d, elementwise_affine=False)

    def forward(self, h, se=None):
        out = self.w * self.ln(h) + self.b
        if se is not None and self.u is not None:
            out = out + self.u * se
        return torch.sigmoid(out)


class Net(nn.Module):
    def __init__(self, variant, layers, d, nh, ffn, b_init, max_train_loops,
                 step_emb="none", gate_step=False, hard_gate=False,
                 rope=False, loop_rot="none", rot_scale=1.0, gate_mode="scale",
                 skip=False, skip_tau=0.5, skip_temp=0.02):
        super().__init__()
        self.variant = variant
        self.skip = skip
        self.skip_tau = skip_tau
        self.skip_temp = skip_temp
        self.hard_gate = hard_gate
        self.gate_mode = gate_mode
        self.rotgate = RotGate(d, b_init) if gate_mode == "rot" else None
        self.loop_rot = loop_rot
        self.rot_scale = rot_scale
        self.use_rope = rope
        self.step_emb_mode = step_emb
        nblocks = layers * max_train_loops if variant == "plain" else layers
        cls = RotaryBlock if rope else Block
        self.blocks = nn.ModuleList([cls(d, nh, ffn) for _ in range(nblocks)])
        self.gates = nn.ModuleList([Gate(d, b_init, gate_step) for _ in range(layers)])
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Parameter(torch.randn(MAXLEN, d) * 0.02)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        mask = torch.triu(torch.full((MAXLEN, MAXLEN), float("-inf")), diagonal=1)
        self.register_buffer("mask", mask)
        # sinusoidal step index embedding, one vector per loop iteration
        steps = torch.arange(MAXLEN).float().unsqueeze(1)
        half = d // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(half).float() / half)
        pe = torch.zeros(MAXLEN, d)
        pe[:, 0::2] = torch.sin(steps * freq)
        pe[:, 1::2] = torch.cos(steps * freq)[:, : d - half]
        self.register_buffer("step_table", pe)
        # token-axis RoPE tables (only used by RotaryBlock)
        hd = d // nh
        inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2).float() / hd))
        ang = torch.arange(MAXLEN).float()[:, None] * inv[None, :]
        self.register_buffer("rope_cos", torch.cos(ang))
        self.register_buffer("rope_sin", torch.sin(ang))
        self.register_buffer("loop_freq", inv.clone())
        inv_d = 1.0 / (10000.0 ** (torch.arange(0, d, 2).float() / d))
        self.register_buffer("state_freq", inv_d)

    def rot_state(self, h, t):
        """Orthogonal rotation of the hidden state by an angle tied to the loop index."""
        ang = (self.rot_scale * t) * self.state_freq
        c, s = torch.cos(ang), torch.sin(ang)
        x1, x2 = h[..., 0::2], h[..., 1::2]
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)

    def rope_tables(self, T):
        return self.rope_cos[:T], self.rope_sin[:T]

    def step_vec(self, t, h):
        if self.step_emb_mode == "none" or t == 0:
            return None
        return self.step_table[t].to(h.dtype).view(1, 1, -1)

    def run(self, x, loops, collect=False):
        T = x.size(1)
        h = self.emb(x) if self.use_rope else self.emb(x) + self.pos[:T]
        m = self.mask[:T, :T]
        cos, sin = self.rope_tables(T)
        gate_log = []
        norms = []
        for t in range(loops):
            se = self.step_vec(t, h)
            if se is not None:
                h = h + se
            if self.loop_rot == "state" and t >= 1:
                h = self.rot_state(h, t)
            skip_w = None
            th = None
            if self.gate_mode == "rot" and t >= 1:
                th = self.rotgate(h)
                if self.skip:
                    # adaptive depth: small angle -> token is done -> skip this loop
                    mm = (th / math.pi).mean(-1)
                    hard = (mm > self.skip_tau).to(th.dtype)
                    soft = torch.sigmoid((mm - self.skip_tau) / self.skip_temp)
                    skip_w = (soft + (hard - soft).detach()).unsqueeze(-1)
                else:
                    h = rotate_by(h, th)
                if collect:
                    val = skip_w.mean() if skip_w is not None else (th / math.pi).mean()
                    gate_log.append((t, -1, val.detach()))
            for l, blk in enumerate(self.blocks):
                out = blk(h, m, cos, sin)
                delta = out - h
                if self.variant == "loop_gated" and self.gate_mode == "scale" and t >= 1:
                    g = self.gates[l](h, se)
                    if self.hard_gate:
                        g = g + ((g > 0.5).to(g.dtype) - g).detach()
                    h = h + g * delta
                    if collect:
                        gate_log.append((t, l, g.mean((0, 1)).detach()))
                elif skip_w is not None:
                    h = h + skip_w * rotate_by(delta, th)
                else:
                    h = h + delta
            norms.append(round(float(h.norm(dim=-1).mean()), 3))
        return h, gate_log, norms

    def logits(self, h, idx):
        last = h[torch.arange(h.size(0), device=h.device), idx]
        return self.head(self.norm(last))

def train_step(net, X, Y, task_ids, loops, rng, aux_weight, aux_mode="all"):
    T = X.size(1)
    h = net.emb(X) if net.use_rope else net.emb(X) + net.pos[:T]
    m = net.mask[:T, :T]
    cos, sin = net.rope_tables(T)
    last = (X != PAD).sum(1) - 1
    losses = []
    gates = []
    for t in range(loops):
        se = net.step_vec(t, h)
        if se is not None:
            h = h + se
        if net.loop_rot == "state" and t >= 1:
            h = net.rot_state(h, t)
        skip_w = None
        th = None
        if net.gate_mode == "rot" and t >= 1:
            th = net.rotgate(h)
            if net.skip:
                mm = (th / math.pi).mean(-1)
                hard = (mm > net.skip_tau).to(th.dtype)
                soft = torch.sigmoid((mm - net.skip_tau) / net.skip_temp)
                skip_w = (soft + (hard - soft).detach()).unsqueeze(-1)
                gates.append(skip_w.mean())
            else:
                h = rotate_by(h, th)
                gates.append((th / math.pi).mean())
        for l, blk in enumerate(net.blocks):
            delta = blk(h, m, cos, sin) - h
            if net.variant == "loop_gated" and net.gate_mode == "scale" and t >= 1:
                gs = net.gates[l](h, se)
                if net.hard_gate:
                    g = gs + ((gs > 0.5).to(gs.dtype) - gs).detach()
                else:
                    g = gs
                h = h + g * delta
                gates.append(gs.mean((0, 1)))
            elif skip_w is not None:
                h = h + skip_w * rotate_by(delta, th)
            else:
                h = h + delta
        logit = net.logits(h, last)
        losses.append(F.cross_entropy(logit, Y))
    total = losses[-1] if aux_mode == "last" else sum(losses) / len(losses)
    return total, losses, gates


@torch.no_grad()
def evaluate(net, sets, loops_list, gate_sets=("copy", "ptr1", "ptr2", "ptr3")):
    out = {}
    gates = {}
    if net.variant == "plain":
        loops_list = [1]
    for L in loops_list:
        accs = {}
        for name, (X, Y) in sets.items():
            h, gl, norms = net.run(X, L, collect=(name in gate_sets))
            last = (X != PAD).sum(1) - 1
            pred = net.logits(h, last).argmax(-1)
            accs[name] = (pred == Y).float().mean().item()
            if gl and name in gate_sets:
                gates[f"{name}@L{L}"] = {
                    f"t{t+1}l{l}": round(float(v.mean()), 3) for t, l, v in gl
                }
            if norms:
                gates[f"norm_{name}@L{L}"] = norms
        out[L] = accs
    return out, gates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="loop_gated",
                    choices=["loop_gated", "loop_fixed", "plain"])
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=512)
    ap.add_argument("--train_loops", type=int, default=4)
    ap.add_argument("--b_init", type=float, default=-2.0)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--aux_weight", type=float, default=1.0)
    ap.add_argument("--out", default="runs/loopgate")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--tasks", default="copy,modsum,ptr")
    ap.add_argument("--hops_max_train", type=int, default=3)
    ap.add_argument("--fixed_L", type=int, default=0, help=">0 forces a constant train loop count")
    ap.add_argument("--aux_mode", default="all", choices=["all", "last"])
    ap.add_argument("--hops_schedule", action="store_true",
                    help="curriculum: hops_max 1 -> 2 -> args.hops_max_train")
    ap.add_argument("--L_ge_hops", action="store_true",
                    help="sample train L >= batch max hops so every target is reachable")
    ap.add_argument("--step_emb", default="none", choices=["none", "sine"])
    ap.add_argument("--gate_step", action="store_true",
                    help="let the gate see the loop-step embedding")
    ap.add_argument("--gate_penalty", type=float, default=0.0,
                    help="price on mean gate value; breaks the gate/block scale gauge")
    ap.add_argument("--gate_lr_mult", type=float, default=1.0,
                    help="separate lr multiplier for gate parameters")
    ap.add_argument("--gate_wd", type=float, default=0.0,
                    help="weight decay for gate parameters (default 0: wd pulls g to 0.5)")
    ap.add_argument("--hard_gate", action="store_true",
                    help="straight-through hard gate: g in {0,1} in the forward pass")
    ap.add_argument("--rope", action="store_true",
                    help="use RoPE on q/k instead of learned absolute positions")
    ap.add_argument("--loop_rot", default="none", choices=["none", "state"],
                    help="rotate the hidden state by the loop index (depth-axis rotation)")
    ap.add_argument("--rot_scale", type=float, default=1.0)
    ap.add_argument("--gate_mode", default="scale", choices=["scale", "rot"],
                    help="rot: adaptive depth as a per-token rotation angle")
    ap.add_argument("--rot_bias", type=float, default=-1.0,
                    help="bias for the rotation angle logit; -1 -> theta0 ~ 0.84 rad")
    ap.add_argument("--skip", action="store_true",
                    help="let the rotation angle halt the loop per token (ST hard mask)")
    ap.add_argument("--skip_tau", type=float, default=0.5,
                    help="normalised-angle threshold below which a token skips the loop")
    ap.add_argument("--skip_temp", type=float, default=0.02)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.variant == "plain":
        args.step_emb = "none"
    if args.skip:
        args.gate_mode = "rot"
    device = "cuda"
    import random as pyrandom
    rng = pyrandom.Random(args.seed)

    net = Net(args.variant, args.layers, args.d, args.heads, args.ffn,
              args.b_init, args.train_loops, args.step_emb,
              args.gate_step, args.hard_gate, args.rope, args.loop_rot,
              args.rot_scale, args.gate_mode, args.skip, args.skip_tau,
              args.skip_temp).to(device)
    if args.gate_mode == "rot" and net.rotgate is not None:
        with torch.no_grad():
            net.rotgate.proj.bias.fill_(args.rot_bias)
    nparam = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))
    gate_params = [p for n, p in net.named_parameters()
                   if n.startswith("gates.") or n.startswith("rotgate.")]
    if gate_params and (args.gate_lr_mult != 1.0 or args.gate_wd != 0.01):
        other_params = [p for n, p in net.named_parameters()
                        if not (n.startswith("gates.") or n.startswith("rotgate."))]
        opt = torch.optim.AdamW([
            {"params": other_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": gate_params,
             "lr": args.lr * args.gate_lr_mult,
             "weight_decay": args.gate_wd},
        ], betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * max(0.1, 1 - s / args.steps))

    tasks = args.tasks.split(",")
    sets = fixed_eval_sets(device)
    eval_loops = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, f"{args.tag}.jsonl")
    logf = open(log_path, "w")

    def log(obj):
        logf.write(json.dumps(obj) + "\n")
        logf.flush()

    log({"config": vars(args), "nparam": nparam})
    print(f"[{args.tag}] params={nparam/1e6:.2f}M variant={args.variant}")

    t0 = time.time()
    run_loss = 0.0
    for step in range(1, args.steps + 1):
        batch_rng = pyrandom.Random(step * 1000003 + args.seed)
        hmax = args.hops_max_train
        if args.hops_schedule:
            # one curriculum phase per hop count, equal length
            frac = step / args.steps
            hmax = min(args.hops_max_train,
                       1 + int(frac * args.hops_max_train))
        hops = [batch_rng.randrange(1, hmax + 1) for _ in range(args.bs)]
        X, Y, _ = batch(tasks, args.bs, device, batch_rng, hops=hops)
        if args.fixed_L > 0:
            L = args.fixed_L
        elif args.L_ge_hops:
            L = rng.randrange(min(hmax, args.train_loops), args.train_loops + 1)
        else:
            L = rng.randrange(1, args.train_loops + 1)
        if args.variant == "plain":
            L = 1

        loss, per_loop, gates = train_step(net, X, Y, None, L, rng, args.aux_weight,
                                           args.aux_mode)
        pen = 0.0
        if args.gate_penalty > 0 and gates:
            pen = sum(g.mean() for g in gates) / len(gates)
            loss = loss + args.gate_penalty * pen
        pen_v = float(pen.detach()) if torch.is_tensor(pen) else float(pen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += loss.item()

        if step % args.eval_every == 0 or step == args.steps:
            res, gates = evaluate(net, sets, eval_loops)
            rec = {
                "step": step,
                "loss": run_loss / args.eval_every,
                "lr": sched.get_last_lr()[0],
                "min": round((time.time() - t0) / 60, 2),
                "pen": round(pen_v, 4),
                "acc": {str(L): {k: round(v, 4) for k, v in a.items()} for L, a in res.items()},
                "gates": gates,
            }
            run_loss = 0.0
            log(rec)
            ptr = rec["acc"][str(min(4, args.train_loops))] if args.variant != "plain" else rec["acc"]["1"]
            print(f"  step {step:5d} loss {rec['loss']:.3f} "
                  f"copy {ptr['copy']:.3f} sum {ptr['modsum']:.3f} "
                  f"ptr(h1,4,8) {ptr['ptr1']:.3f}/{ptr['ptr4']:.3f}/{ptr['ptr8']:.3f} "
                  f"{rec['min']}min", flush=True)

    torch.save({"cfg": vars(args), "state": net.state_dict()},
               os.path.join(args.out, f"{args.tag}.pt"))
    logf.close()
    print(f"[{args.tag}] done in {(time.time()-t0)/60:.1f} min -> {log_path}")


if __name__ == "__main__":
    main()
