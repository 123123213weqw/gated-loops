"""Summarise loopgate jsonl runs into readable tables."""
import glob
import json
import os
import sys

RUNS = "/data/wangyue/runs/loopgate"


def load(path):
    recs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "acc" in r:
                recs.append(r)
    return recs


def gate_avg(rec, key):
    g = rec.get("gates", {}).get(key)
    if not g:
        return None
    vals = [v for k, v in g.items() if k.startswith("t")]
    return sum(vals) / len(vals) if vals else None


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "g_*.jsonl"
    files = sorted(glob.glob(os.path.join(RUNS, pat)))
    if not files:
        print("no files")
        return

    print("== final accuracy vs loop count (ptr shown at hops 1/2/4/8) ==\n")
    hdr = (f"{'run':18s} {'L':>3s} {'copy':>6s} {'sum':>6s} {'p1':>6s} {'p2':>6s} "
           f"{'p3':>6s} {'p4':>6s} {'p8':>6s}")
    print(hdr)
    print("-" * len(hdr))
    for path in files:
        recs = load(path)
        if not recs:
            continue
        tag = os.path.basename(path)[:-6]
        last = recs[-1]
        for L in sorted(last["acc"], key=int):
            a = last["acc"][L]
            print(f"{tag:18s} {L:>3s} {a.get('copy',0):6.3f} {a.get('modsum',0):6.3f} "
                  f"{a.get('ptr1',0):6.3f} {a.get('ptr2',0):6.3f} {a.get('ptr3',0):6.3f} "
                  f"{a.get('ptr4',0):6.3f} {a.get('ptr8',0):6.3f}")
        print()

    print("== mean gate by eval set (loop>=2 only, avg over layers/steps) ==\n")
    print(f"{'run':18s} {'set':12s} " + " ".join(f"L{L:<2d}" for L in [2, 4, 8, 16, 32]))
    for path in files:
        recs = load(path)
        if not recs:
            continue
        tag = os.path.basename(path)[:-6]
        last = recs[-1]
        if not last.get("gates"):
            continue
        for s in ["copy", "modsum", "ptr1", "ptr8"]:
            row = []
            for L in [2, 4, 8, 16, 32]:
                v = gate_avg(last, f"{s}@L{L}")
                row.append(f"{v:5.3f}" if v is not None else "  -  ")
            print(f"{tag:18s} {s:12s} " + " ".join(row))
        print()

    print("== accuracy trajectory (last 4 evals) for ptr8 / modsum ==\n")
    for path in files:
        recs = load(path)
        if not recs:
            continue
        tag = os.path.basename(path)[:-6]
        for r in recs[-4:]:
            a4 = r["acc"].get("4", {})
            a8 = r["acc"].get("8", {})
            print(f"{tag:18s} step {r['step']:5d} loss {r['loss']:.3f} "
                  f"ptr@L4 {a4.get('ptr8',0):.3f} ptr@L8 {a8.get('ptr8',0):.3f} "
                  f"sum@L4 {a4.get('modsum',0):.3f} sum@L8 {a8.get('modsum',0):.3f}")
        print()


if __name__ == "__main__":
    main()
