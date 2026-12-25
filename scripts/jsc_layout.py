"""Layout report of the newest archived NASA issue of each series: file names, XML tags, metadata,
comments, odd time steps and detected events. Prints no states, but comments and events can show
planned reboosts: run it where the output is private, not in a public Actions log.

Run after `python -m observatory.ephem_archive update`. Needs no credentials itself."""
import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observatory import ephem_archive as ea                              # noqa: E402
from observatory import jsc_ephem as je                                  # noqa: E402
from observatory import reboosts                                         # noqa: E402


def layout(issue):
    raw = issue.path.read_bytes()
    files, e = je.unzip_all(raw), je.parse_ephemeris(raw)
    print("=====", issue.path.name, "| files:", [(n, len(b)) for n, b in files])
    for name, body in files:
        tags = collections.Counter(re.findall(r"<([A-Za-z_][\w:]*)", body.decode("utf-8", "replace")))
        print("tags in", name, dict(tags))
    print("metadata:", [s["metadata"] for s in e.meta["segments"]])
    print("comments:", len(e.meta["comments"]))
    for c in e.meta["comments"][:80]:
        print("  ", c)
    dt = e.df.t.diff().dt.total_seconds()
    usual = dt.mode()[0]
    print("steps (s):", dt.value_counts().to_dict())
    print("odd steps end at:", [(str(t), s) for t, s in zip(e.df.t, dt) if s > 0 and s != usual])
    print(reboosts.detect(e).to_string())


if __name__ == "__main__":
    for series in (je.FILE_15DAY, je.FILE_8WEEK):
        found = ea.issues(series=series)
        if found:
            layout(found[-1])
        else:
            print(series, "nothing archived yet")
