import json
import sys

tag = sys.argv[1]
keys = [("copy", "t2l-1"), ("copy", "t3l-1"), ("ptr1", "t2l-1"), ("ptr1", "t3l-1")]
rows = [json.loads(l) for l in open(f"/data/wangyue/runs/loopgate/{tag}.jsonl")
        if '"gates"' in l]
print(f"{'step':>6s} " + " ".join(f"{a[:4]}_{b[:2]}" for a, b in keys))
for r in rows:
    vals = []
    for s, k in keys:
        g = r["gates"].get(f"{s}@L4", {})
        vals.append(f"{g.get(k, float('nan')):.3f}")
    print(f"{r['step']:6d} " + " ".join(f"{v:>8s}" for v in vals))
