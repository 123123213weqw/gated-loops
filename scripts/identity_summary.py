"""Summarise layer_identity.py logs into the handful of numbers the README quotes.

    python3 scripts/identity_summary.py results/identity/*.log
"""

import re
import statistics as st
import sys

LINE = re.compile(r"^\s{2}(.+?)\s+([+-]\d+\.\d+)\s+\[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]")
HEAD = re.compile(r"^\[(\d)\]")


def parse(path):
    sec, rows, base = None, {}, None
    for line in open(path):
        m = re.search(r"baseline loss ([\d.]+)", line)
        if m:
            base = float(m.group(1))
        h = HEAD.match(line)
        if h:
            sec = int(h.group(1))
            continue
        m = LINE.match(line)
        if m and sec:
            rows.setdefault(sec, []).append((m.group(1).strip(), float(m.group(2)),
                                             float(m.group(3)), float(m.group(4))))
    return base, rows


def mid(v):
    return f"{st.median(v):+.3f}" if v else "-"


for path in sys.argv[1:]:
    base, rows = parse(path)
    name = path.split("/")[-1].replace(".log", "")
    print(f"\n=== {name}  baseline {base}")
    ab = rows.get(1, [])
    if ab:
        vals = sorted(((v, n) for n, v, _, _ in ab), reverse=True)
        print(" ablation: worst " + ", ".join(f"{n} {v:+.2f}" for v, n in vals[:4]))
        rest = [v for v, _ in vals[4:]]
        print(f"           remaining {len(rest)} layers: median {st.median(rest):+.3f},"
              f" max {max(rest):+.3f}, min {min(rest):+.3f}")
        print("           layers that are better removed: "
              + ", ".join(f"{n} {v:+.3f}" for v, n in vals if v < 0))
    tn = [v for n, v, _, _ in rows.get(2, []) if n.startswith("twin-next")]
    tf = [v for n, v, _, _ in rows.get(2, []) if n.startswith("twin-far")]
    if tn:
        print(f" twin-next {len(tn)}: median {st.median(tn):+.3f}, range {min(tn):+.3f}..{max(tn):+.3f}")
    if tf:
        print(f" twin-far  {len(tf)}: median {st.median(tf):+.3f}, range {min(tf):+.3f}..{max(tf):+.3f}")
    for n, v, lo, hi in rows.get(3, []):
        if n.startswith(("swap", "shuffle", "reverse", "move")):
            print(f"   {n:28s} {v:+.3f}")
    dup = [(n, v) for n, v, _, _ in rows.get(5, []) if n.startswith(("dup", "append"))]
    if dup:
        ones = [v for n, v in dup if re.fullmatch(r"dup \d+", n)]
        wins = [(n, v) for n, v in dup if ":" in n or n.startswith("append")]
        print(f" duplicate one layer: median {st.median(ones):+.3f},"
              f" range {min(ones):+.3f}..{max(ones):+.3f}")
        print("   " + ", ".join(f"{n} {v:+.3f}" for n, v in wins))
