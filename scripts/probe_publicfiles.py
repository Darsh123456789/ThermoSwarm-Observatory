"""Probe Space-Track 'public files' for operator ephemerides (SpaceX Starlink with covariance,
Amazon Kuiper, NASA JSC): list folders, list the files of each, and keep the header of one sample
file per folder. Writes store/resources/publicfiles_probe.json (names and headers only)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory.spacetrack import BASE, SpaceTrack                      # noqa: E402


def j(r):
    try:
        return r.json()
    except Exception:                                                    # noqa: BLE001
        return r.text[:3000]


def main():
    st = SpaceTrack()
    st._login()
    out = {"dirs": j(st.s.get(f"{BASE}/publicfiles/query/class/dirs", timeout=300))}
    for path in ("publicfiles/query/class/files", "publicfiles/query/class/loadpublicdata"):
        r = st.s.get(f"{BASE}/{path}", timeout=600)
        v = j(r)
        out[path] = dict(status=r.status_code, type=type(v).__name__,
                         sample=(v[:5] if isinstance(v, list) else (dict(list(v.items())[:5]) if isinstance(v, dict) else v[:1500])),
                         n=len(v) if hasattr(v, "__len__") else None)
    for d in (out["dirs"] if isinstance(out["dirs"], list) else []):
        r = st.s.get(f"{BASE}/publicfiles/query/class/files/folder/{d}", timeout=600)
        v = j(r)
        rec = dict(status=r.status_code, type=type(v).__name__, n=len(v) if hasattr(v, "__len__") else None)
        names = []
        if isinstance(v, list):
            names = [x.get("name") if isinstance(x, dict) else str(x) for x in v]
            rec["keys"] = list(v[0].keys()) if v and isinstance(v[0], dict) else None
            rec["first"] = v[:3]
        elif isinstance(v, dict):
            rec["keys"] = list(v)[:10]
        else:
            rec["text"] = v[:800]
        rec["examples"] = names[:20]
        if names:
            q = st.s.get(f"{BASE}/publicfiles/query/class/download", params={"name": f"{d}/{names[0]}"}, timeout=600)
            rec["download_status"] = q.status_code
            rec["sample_head"] = q.content[:2500].decode("utf-8", "replace")
        out[d] = rec
    (ROOT / "store" / "resources").mkdir(parents=True, exist_ok=True)
    (ROOT / "store" / "resources" / "publicfiles_probe.json").write_text(json.dumps(out, indent=1, default=str)[:400000])
    print(json.dumps(out, default=str)[:3000])


if __name__ == "__main__":
    sys.exit(main())
