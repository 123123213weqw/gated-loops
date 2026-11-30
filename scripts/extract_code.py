"""Extract Python source from a codeparrot json.gz shard into a plain text file."""
import gzip
import json
import sys

src, dst, target_mb = sys.argv[1], sys.argv[2], float(sys.argv[3])
written = 0
target = target_mb * 1024 * 1024
with gzip.open(src, "rt") as f, open(dst, "w") as out:
    for line in f:
        try:
            doc = json.loads(line)
        except json.JSONDecodeError:
            continue
        c = doc.get("content") or ""
        if len(c) < 200:
            continue
        out.write(c)
        if not c.endswith("\n"):
            out.write("\n")
        written += len(c)
        if written >= target:
            break
print(f"{dst}: {written/1e6:.1f} MB")
