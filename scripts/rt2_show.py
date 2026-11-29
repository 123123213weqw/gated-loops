import json
import sys

for tag in sys.argv[1:]:
    print("==", tag)
    try:
        rows = [json.loads(l) for l in
                open(f"/data/wangyue/runs/retrofit2/{tag}.jsonl")]
    except FileNotFoundError:
        continue
    for r in rows:
        if "val" not in r:
            continue
        v = r["val"]
        extra = ""
        if "gate" in r:
            extra = f" gate[{r['gate']['min']:.3f},{r['gate']['max']:.3f}]"
        print(f"  step {r['step']:5d} train {r['loss']:.4f} "
              f"n1 {v['n1']:.4f} n2 {v['n2']:.4f} n3 {v['n3']:.4f}{extra}")
