import json
import sys

for tag in sys.argv[1:]:
    print("==", tag)
    rows = [json.loads(l) for l in open(f"/data/wangyue/runs/loopgate/{tag}.jsonl")
            if '"gates"' in l]
    if not rows:
        continue
    last = rows[-1]
    g = last["gates"]
    for s in ["copy", "ptr1", "ptr2"]:
        k = f"{s}@L4"
        if k not in g:
            continue
        items = sorted(g[k].items())
        print(f"  {s:5s} " + " ".join(f"{kk}={vv:.3f}" for kk, vv in items))
    print(f"  (step {last['step']})")
