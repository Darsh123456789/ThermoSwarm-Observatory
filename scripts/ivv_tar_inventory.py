"""Inventory of the IV&V ephemeris tarball, read as an uncompressed tar stream on stdin (nothing is
stored): file count, directory structure, sizes per object class, and the first lines of a few
OCM files from each directory.
usage: curl ... | pigz -dc | python scripts/ivv_tar_inventory.py <out.json>"""
import json, re, sys, tarfile, time
from collections import Counter, defaultdict

def cls(name):
    m = re.search(r"(\d{5})", name.split("/")[-1])
    if not m:
        return "unknown"
    o = int(m.group(1))
    return "tle" if o < 90000 else "maneuver" if o < 95000 else "historical_cdm" if o < 99000 else \
        "fictitious" if o < 99996 else "osiris_rex"

out = sys.argv[1]
t0 = time.time()
n_files = 0; total = 0
dirs = Counter(); dir_bytes = Counter(); c_files = Counter(); c_bytes = Counter()
examples = defaultdict(list); ext = Counter(); largest = []
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tf:
    for m in tf:
        if not m.isfile():
            continue
        n_files += 1; total += m.size
        d = m.name.rsplit("/", 1)[0] if "/" in m.name else "."
        dirs[d] += 1; dir_bytes[d] += m.size
        c = cls(m.name); c_files[c] += 1; c_bytes[c] += m.size
        ext[m.name.rsplit(".", 1)[-1] if "." in m.name else ""] += 1
        largest.append((m.size, m.name)); largest = sorted(largest)[-10:]
        if len(examples[d]) < 2:
            f = tf.extractfile(m)
            head = f.read(6000).decode("utf-8", "replace") if f else ""
            examples[d].append(dict(name=m.name, size=m.size, head=head.splitlines()[:80]))
        if n_files % 5000 == 0:
            print(f"{n_files} files, {total/1e9:.1f} GB uncompressed, {time.time()-t0:.0f}s", flush=True)
res = dict(files=n_files, uncompressed_bytes=total, seconds=round(time.time() - t0),
           extensions=dict(ext), directories={d: dict(files=dirs[d], bytes=dir_bytes[d]) for d in sorted(dirs)},
           by_object_class={c: dict(files=c_files[c], bytes=c_bytes[c]) for c in c_files},
           largest=[dict(name=n, bytes=s) for s, n in reversed(largest)], examples=examples)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("examples", "directories")}, indent=1))
