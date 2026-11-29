import json
import sys

for tag in sys.argv[1:]:
    print("==", tag)
    try:
        rows = [json.loads(l) for l in open(f"/data/wangyue/runs/retrofit/{tag}.jsonl")]
    except FileNotFoundError:
        continue
    for r in rows:
        if "val" not in r:
            continue
        v = r["val"]
        g = r.get("gate")
        extra = ""
        if g:
            vals = list(g.values())
            extra = f" gate min {min(vals):.3f} max {max(vals):.3f}"
        print(f"  step {r['step']:5d} train {r['loss']:.4f} "
              f"L1 {v['1']:.4f} L2 {v['2']:.4f} L3 {v['3']:.4f} L4 {v['4']:.4f}{extra}")
