"""Measure gate gradient magnitude, saturation and per-token noise."""
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/wangyue/code/loopgate")
from loopgate import Net, batch, train_step

torch.manual_seed(0)
dev = "cuda"
net = Net("loop_gated", 4, 256, 8, 1024, -2.0, 4, "sine", True).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)

gate_params = [p for n, p in net.named_parameters() if n.startswith("gates")]
block_params = [p for n, p in net.named_parameters() if not n.startswith("gates")]
print("gate params:", sum(p.numel() for p in gate_params),
      "block params:", sum(p.numel() for p in block_params))

rng = random.Random(0)
for step in range(1, 401):
    hmax = 1 if step < 120 else (2 if step < 240 else 3)
    brng = random.Random(step * 7 + 1)
    hops = [brng.randrange(1, hmax + 1) for _ in range(128)]
    X, Y, _ = batch(["copy", "ptr"], 128, dev, brng, hops=hops)
    L = rng.randrange(min(hmax, 4), 5)
    loss, per_loop, gates = train_step(net, X, Y, None, L, rng, 1.0, "last")
    opt.zero_grad()
    loss.backward()
    gn_g = torch.sqrt(sum((p.grad.norm() ** 2 for p in gate_params if p.grad is not None),
                          torch.zeros((), device=dev)))
    gn_b = torch.sqrt(sum((p.grad.norm() ** 2 for p in block_params if p.grad is not None),
                          torch.zeros((), device=dev)))
    if step in (50, 150, 300, 400):
        print(f"step {step:4d} loss {loss.item():.3f} "
              f"|grad| gate {gn_g.item():.3e} block {gn_b.item():.3e}")

    # per-token gate distribution on the current batch (last loop only)
    with torch.no_grad():
        h = net.emb(X) + net.pos[: X.size(1)]
        m = net.mask[: X.size(1), : X.size(1)]
        gs = []
        for t in range(L):
            se = net.step_vec(t, h)
            if se is not None:
                h = h + se
            for l, blk in enumerate(net.blocks):
                delta = blk(h, m) - h
                if t >= 1:
                    g = net.gates[l](h, se)
                    gs.append(g)
                    h = h + g * delta
                else:
                    h = h + delta
        if gs:
            allg = torch.cat([g.flatten() for g in gs])
            if step in (50, 150, 300, 400):
                print(f"          g mean {allg.mean():.3f} std {allg.std():.3f} "
                      f"sat<0.05 {(allg < 0.05).float().mean():.2f} "
                      f"sat>0.95 {(allg > 0.95).float().mean():.2f}")

    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
