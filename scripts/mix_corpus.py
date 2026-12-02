"""A mixed corpus for continued pretraining: web text with a share of maths.

The earlier fine-tuning runs used narrow data and damaged what they did not
teach (HumanEval -12.5 after 849 MBPP solutions). For the pretraining-style
runs the corpus is broad: FineWeb, with a fifth of the tokens being orca-math
questions and answers. Documents are shuffled across sources, each ends with the
end-of-text token, and the validation split is made of documents that come
after the training ones in each source.

    python3 scripts/mix_corpus.py --out_dir /data/wangyue/datasets/mix
"""

import argparse
import os
import random

import pyarrow as pa
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--fineweb", default="/data/wangyue/datasets/fineweb/000_00000.parquet")
ap.add_argument("--orca", default="/data/wangyue/datasets/math/orca.parquet")
ap.add_argument("--out_dir", default="/data/wangyue/datasets/mix")
ap.add_argument("--train_tokens", type=int, default=80_000_000)
ap.add_argument("--valid_tokens", type=int, default=500_000)
ap.add_argument("--orca_share", type=float, default=0.2)
ap.add_argument("--min_chars", type=int, default=500, help="drop web documents shorter than this")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
EOS = "<|endoftext|>"
rng = random.Random(args.seed)


def write(path, docs):
    pq.write_table(pa.table({"text": pa.array([d + EOS for d in docs], pa.string())}), path)
    print(f"wrote {path}: {len(docs)} documents", flush=True)


# web text, up to its share of each split
fw = {"train": [], "valid": []}
budget = {"train": args.train_tokens * (1 - args.orca_share), "valid": args.valid_tokens * (1 - args.orca_share)}
got = {"train": 0, "valid": 0}
for b in pq.ParquetFile(args.fineweb).iter_batches(batch_size=2000, columns=["text", "token_count"]):
    for text, n in zip(b.column("text").to_pylist(), b.column("token_count").to_pylist()):
        if len(text) < args.min_chars:
            continue
        for split in ("train", "valid"):
            if got[split] < budget[split]:
                fw[split].append(text)
                got[split] += n
                break
        else:
            break
    if all(got[k] >= budget[k] for k in got):
        break
print("web: " + ", ".join(f"{k} {len(v)} documents, about {got[k] / 1e6:.1f}M tokens" for k, v in fw.items()), flush=True)

# maths, one document per problem
rows = pq.read_table(args.orca).to_pylist()
rng.shuffle(rows)
orca, n = [], 0
limit = (args.train_tokens + args.valid_tokens) * args.orca_share
for r in rows:
    d = f"Question: {r['question']}\n\nAnswer: {r['answer']}"
    n += len(d) / 3.5                       # rough: about 3.5 characters per token
    if n > limit:
        break
    orca.append(d)
n_valid = max(1, int(len(orca) * args.valid_tokens / (args.train_tokens + args.valid_tokens)))
print(f"maths: {len(orca)} problems, about {n / 1e6:.1f}M tokens", flush=True)

os.makedirs(args.out_dir, exist_ok=True)
train = fw["train"] + orca[n_valid:]
valid = fw["valid"] + orca[:n_valid]
rng.shuffle(train)
rng.shuffle(valid)
write(os.path.join(args.out_dir, "train.parquet"), train)
write(os.path.join(args.out_dir, "valid.parquet"), valid)
