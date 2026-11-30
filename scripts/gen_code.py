"""Generate a synthetic Python corpus with real serial structure.

Continued pretraining on real code would need a corpus download that keeps
stalling, so this writes Python functions whose bodies contain loops and
conditionals -- the kind of code where computing the output takes a number of
sequential steps proportional to the input. That is the property a loop is
supposed to help with, and it is absent from the narrative corpora used earlier.

    python3 gen_code.py --out /data/wangyue/datasets/code/synth.py --mb 120
"""

import argparse
import random

TMPL = [
    '''def f_{i}(xs, k):
    """{doc}"""
    total = {init}
    for x in xs:
        if x % {m} == 0:
            total += x * {a}
        else:
            total -= {b}
        total = total % {mod}
    return total
''',
    '''def g_{i}(n, step):
    """{doc}"""
    acc = {init}
    i = 0
    while i < n:
        acc = (acc * {a} + i) % {mod}
        i += step
    return acc
''',
    '''def h_{i}(grid, rounds):
    """{doc}"""
    out = []
    for _ in range(rounds):
        row = []
        for v in grid:
            row.append((v * {a} + {b}) % {mod})
        out = row
    return out
''',
]

DOCS = [
    "Sum the multiples of {m} in xs, subtracting others, modulo {mod}.",
    "Iterate an affine map over n steps and return the residue.",
    "Apply a modular map to every cell, repeated for the given rounds.",
    "Accumulate a running total over a sequence with a periodic correction.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mb", type=float, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    target = args.mb * 1024 * 1024
    written = 0
    with open(args.out, "w") as f:
        i = 0
        while written < target:
            t = rnd.choice(TMPL)
            call = rnd.choice([
                f"print(f_{i}(list(range({rnd.randint(2, 40)})), {rnd.randint(1, 5)}))\n",
                f"print(g_{i}({rnd.randint(3, 60)}, {rnd.randint(1, 3)}))\n",
                f"print(h_{i}([1, 2, 3], {rnd.randint(1, 6)}))\n",
            ])
            snippet = t.format(
                i=i,
                doc=rnd.choice(DOCS).format(m=rnd.randint(2, 7), mod=rnd.randint(7, 97)),
                init=rnd.randint(0, 9), a=rnd.randint(2, 9), b=rnd.randint(1, 9),
                m=rnd.randint(2, 7), mod=rnd.randint(7, 97),
            ) + call
            f.write(snippet + "\n")
            written += len(snippet)
            i += 1
    print(f"{args.out}: {written/1e6:.1f} MB, {i} functions")


if __name__ == "__main__":
    main()
