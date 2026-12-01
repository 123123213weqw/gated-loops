"""Is the repeated block used as an iteration?

For a looped synthetic model (4 shared layers, pointer chasing), record the
hidden state after every pass and ask:
  1. how far each pass moves the state, and
  2. at which pass the answer to an h-hop problem becomes linearly decodable.
If the loop iterates, the answer to an h-hop problem should appear at about pass
h and not before, and passes beyond what a problem needs should move the state
less. The same readout is run on an unlooped stack for comparison.

    python3 probe_loop.py CKPT.pt [--per 4]
"""

import argparse
import random
import sys

import torch
import torch.nn.functional as _F  # noqa: F401

sys.path.insert(0, "/data/wangyue/code/loopgate")
import loopgate as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--n", type=int, default=4096)
ap.add_argument("--per", type=int, default=4, help="read out every this many layers")
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
c = ck["cfg"]
net = G.Net(c["variant"], c["layers"], c["d"], c["heads"], c["ffn"], c["b_init"],
            c["train_loops"], c["step_emb"], c["gate_step"], c["hard_gate"],
            c["rope"], c["loop_rot"], c["rot_scale"], c["gate_mode"], c["skip"],
            c["skip_tau"], c["skip_temp"]).cuda().eval()
net.load_state_dict(ck["state"])
loops = 1 if c["variant"] == "plain" else c["fixed_L"]
n_layers = len(net.blocks) * loops
print(f"{args.ckpt}: variant={c['variant']} distinct blocks={len(net.blocks)} "
      f"loops={loops} total layer passes={n_layers}", flush=True)


@torch.no_grad()
def run(X):
    """hidden state at the last real token after every layer pass"""
    T = X.size(1)
    h = net.emb(X) if net.use_rope else net.emb(X) + net.pos[:T]
    m, (cos, sin) = net.mask[:T, :T], net.rope_tables(T)
    last = (X != G.PAD).sum(1) - 1
    out = [h[torch.arange(h.size(0)), last].clone()]
    for _ in range(loops):
        for blk in net.blocks:
            h = blk(h, m, cos, sin)
            out.append(h[torch.arange(h.size(0)), last].clone())
    return torch.stack(out)          # [n_layers + 1, B, d]


def probe_acc(states, y, frac=0.8):
    """linear readout of the answer token, trained on 80% and tested on 20%"""
    n = states.size(1)
    ntr = int(n * frac)
    z = net.norm(states)                      # [P, n, d]
    z = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
    onehot = F_onehot(y)
    accs = []
    for p in range(z.size(0)):
        a = torch.cat([z[p, :ntr], torch.ones(ntr, 1, device="cuda")], 1)
        b = torch.cat([z[p, ntr:], torch.ones(n - ntr, 1, device="cuda")], 1)
        w = torch.linalg.lstsq(a, onehot[:ntr]).solution
        accs.append((b @ w).argmax(1).eq(y[ntr:]).float().mean().item())
    return accs


def F_onehot(y):
    o = torch.zeros(y.numel(), 10, device="cuda")
    o[torch.arange(y.numel()), y.clamp(max=9)] = 1.0
    return o


@torch.no_grad()
def own_acc(h_final, y):
    """the model's own head at the final state (states here are last-position only)"""
    return net.head(net.norm(h_final)).argmax(-1).eq(y).float().mean().item()


cols = list(range(0, n_layers + 1, args.per))
if cols[-1] != n_layers:
    cols.append(n_layers)
unit = "pass" if loops > 1 else f"{args.per} layers"
print(f"\nanswer linearly decodable after N units (1 unit = 4 layer passes); accuracy on held-out 20%\n")
print("hops | own acc | " + " ".join(f"{k // args.per:>5d}" for k in cols))
table = {}
for hops in range(1, 9):
    rng = random.Random(1000 + hops)
    xs, ys = [], []
    for _ in range(args.n):
        x, y = G.make_sample("ptr", rng, hops=hops)
        xs.append(x)
        ys.append(y)
    m = max(len(x) for x in xs)
    X = torch.full((len(xs), m), G.PAD, dtype=torch.long)
    for i, x in enumerate(xs):
        X[i, :len(x)] = torch.tensor(x)
    X, y = X.cuda(), torch.tensor(ys).cuda()
    st = run(X)
    acc = probe_acc(st, y)
    table[hops] = acc
    rel = [(st[k] - st[k - 1]).norm(dim=-1) / (st[k - 1].norm(dim=-1) + 1e-6)
           for k in range(1, st.size(0))]
    moves = torch.stack(rel).mean(1)         # per layer pass
    first = moves[:4].mean().item()
    print(f"{hops:4d} | {own_acc(st[-1], y):7.3f} | "
          + " ".join(f"{acc[k]:5.3f}" for k in cols)
          + f"   | state moved by first pass: {first:.3f}", flush=True)
    if loops > 1:
        per_pass = [moves[4 * t:4 * t + 4].mean().item() for t in range(loops)]
        print("     | relative state change per pass: "
              + " ".join(f"{v:.3f}" for v in per_pass), flush=True)


# ---------------------------------------------------------------- second probe
# For problems that need `H` hops, when does the node reached after k hops
# (k = 1..H) become readable? One hop per pass would give a staircase.
@torch.no_grad()
def chain_states(H, n, seed):
    rng = random.Random(seed)
    xs, chains = [], []
    for _ in range(n):
        nodes = rng.sample(range(10), 9)
        pairs = [[nodes[i], nodes[i + 1]] for i in range(8)]
        rng.shuffle(pairs)
        xs.append([G.BOS, G.T_PTR] + [t for p in pairs for t in p] + [G.Q, nodes[0], H])
        chains.append(nodes)
    m = max(len(x) for x in xs)
    X = torch.full((n, m), G.PAD, dtype=torch.long)
    for i, x in enumerate(xs):
        X[i, :len(x)] = torch.tensor(x)
    return run(X.cuda()), torch.tensor(chains).cuda()      # states, [n, 9]


print(f"\nnode reached after k hops, for {args.n} problems that need 4 hops")
st, chains = chain_states(4, args.n, 77)
print("k  | " + " ".join(f"{'after ' + str(k // args.per) + (' passes' if loops > 1 else 'x4 layers'):>14s}" for k in cols))
for k in range(1, 5):
    acc = probe_acc(st, chains[:, k])
    print(f"{k:2d} | " + " ".join(f"{acc[c]:14.3f}" for c in cols), flush=True)
print("start node (k=0) for reference:")
acc = probe_acc(st, chains[:, 0])
print(f" 0 | " + " ".join(f"{acc[c]:14.3f}" for c in cols), flush=True)
