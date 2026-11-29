import json
import sys

for tag in sys.argv[1:]:
    print("==", tag)
    rows = [json.loads(line) for line in
            open(f"/data/wangyue/runs/loopgate/{tag}.jsonl") if '"gates"' in line]
    for r in rows:
        g = r["gates"]
        out = []
        for s in ["copy", "ptr1", "ptr8"]:
            k = f"{s}@L4"
            if k in g:
                vals = [v for kk, v in g[k].items() if kk.startswith("t")]
                out.append(f"{s} {sum(vals)/len(vals):.3f}[{min(vals):.3f},{max(vals):.3f}]")
        print(f"  step {r['step']:4d} pen {r.get('pen',0):.4f} " + "  ".join(out))
