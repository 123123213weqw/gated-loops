"""Per-run training trace: loss, accuracy per hop at a given L, gate on 2-hop."""
import json
import sys

tag = sys.argv[1]
L = sys.argv[2] if len(sys.argv) > 2 else "4"
rows = [json.loads(l) for l in open(f"/data/wangyue/runs/loopgate/{tag}.jsonl")
        if '"acc"' in l]
print(f"== {tag}  (accuracy at L={L})")
for r in rows:
    a = r["acc"][L]
    g = r.get("gates", {}).get(f"ptr2@L{L}", {})
    t2 = next((v for k, v in g.items() if k.startswith("t2")), None)
    gs = f"{t2:.3f}" if t2 is not None else "  -  "
    print(f"  {r['step']:6d} loss {r['loss']:.4f} | "
          f"p2 {a['ptr2']:.2f}  p3 {a['ptr3']:.2f}  p4 {a['ptr4']:.2f} | "
          f"gate t2 {gs}")
