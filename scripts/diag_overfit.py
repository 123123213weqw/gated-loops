"""Can the net overfit 32 fixed samples? If not, the wiring is wrong."""
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/wangyue/code/loopgate")
from loopgate import BOS, PAD, Q, T_COPY, T_PTR, T_SUM, VOCAB, Net, make_sample

torch.manual_seed(0)
task = sys.argv[1] if len(sys.argv) > 1 else "ptr"
rope = len(sys.argv) > 2 and sys.argv[2] == "rope"
n = 0 if task != "copy" else 6

samples = [make_sample(task, random.Random(i), hops=1 if task == "ptr" else None, n=n or None)
           for i in range(32)]
m = max(len(x) for x, _ in samples)
X = torch.full((32, m), PAD, dtype=torch.long)
for i, (x, _) in enumerate(samples):
    X[i, : len(x)] = torch.tensor(x)
Y = torch.tensor([y for _, y in samples]).cuda()
X = X.cuda()
last = (X != PAD).sum(1) - 1

for variant, layers in [("plain", 4), ("plain", 16), ("loop_gated", 4)]:
    net = Net(variant, layers, 128, 4, 512, -2.0, 4, rope=rope).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    for step in range(1, 501):
        h = net.emb(X) + net.pos[: X.size(1)]
        mm = net.mask[: X.size(1), : X.size(1)]
        for t in range(2 if variant == "loop_gated" else 1):
            for l, blk in enumerate(net.blocks):
                d = blk(h, mm) - h
                if variant == "loop_gated" and t >= 1:
                    h = h + net.gates[l](h) * d
                else:
                    h = h + d
        logit = net.logits(h, last)
        loss = F.cross_entropy(logit, Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            acc = (logit.argmax(-1) == Y).float().mean().item()
            print(f"{variant}{layers} step {step} loss {loss.item():.4f} acc {acc:.3f}", flush=True)

print("sample:", samples[0][0], "->", samples[0][1])
