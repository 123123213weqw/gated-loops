import glob
import json
import sys

pat = sys.argv[1] if len(sys.argv) > 1 else "g_*.jsonl"
keys = ["copy", "modsum", "ptr1", "ptr2", "ptr3", "ptr4", "ptr8"]

for p in sorted(glob.glob("/data/wangyue/runs/loopgate/" + pat)):
    rows = [json.loads(line) for line in open(p) if '"acc"' in line]
    if not rows:
        continue
    print(p.split("/")[-1])
    for r in rows[::2]:
        a = r["acc"].get("4") or r["acc"].get("1", {})
        cells = " ".join(f"{k[:4]}={a.get(k, 0):.2f}" for k in keys)
        print(f"  {r['step']:6d} {cells}")
    print()
