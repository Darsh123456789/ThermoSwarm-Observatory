"""Probe Space-Track 'public files' for operator ephemerides (e.g. SpaceX Starlink, with covariance,
72 h ahead, three updates a day): list the folders, count the files, and keep the names and the
header of one sample file. Writes store/resources/publicfiles_probe.json (no ephemeris data)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory.spacetrack import BASE, SpaceTrack                      # noqa: E402


def main():
    st = SpaceTrack()
    st._login()
    out = {}
    r = st.s.get(f"{BASE}/publicfiles/query/class/dirs", timeout=300)
    out["dirs_status"] = r.status_code
    try:
        dirs = r.json()
    except Exception:                                                    # noqa: BLE001
        dirs = r.text[:2000]
    out["dirs"] = dirs
    r = st.s.get(f"{BASE}/publicfiles/query/class/files", timeout=600)
    out["files_status"] = r.status_code
    try:
        files = r.json()
    except Exception:                                                    # noqa: BLE001
        files = []
        out["files_text"] = r.text[:2000]
    out["n_files"] = len(files) if isinstance(files, list) else None
    if isinstance(files, list) and files:
        out["file_record_keys"] = list(files[0].keys()) if isinstance(files[0], dict) else None
        names = [f.get("name") or f.get("FILE_NAME") or str(f) for f in files] if isinstance(files[0], dict) else [str(f) for f in files]
        star = [n for n in names if "STARLINK" in n.upper() or "SPACEX" in n.upper()]
        out["n_starlink"] = len(star)
        out["starlink_examples"] = star[:15]
        out["other_examples"] = [n for n in names if n not in star][:40]
        if star:
            q = st.s.get(f"{BASE}/publicfiles/query/class/download", params={"name": star[0]}, timeout=600)
            out["sample_status"] = q.status_code
            txt = q.content[:200000].decode("utf-8", "replace")
            out["sample_head"] = txt[:3000]
            out["sample_lines"] = txt.count("\n")
    (ROOT / "store" / "resources").mkdir(parents=True, exist_ok=True)
    (ROOT / "store" / "resources" / "publicfiles_probe.json").write_text(json.dumps(out, indent=1, default=str)[:400000])
    print({k: v for k, v in out.items() if k not in ("dirs", "sample_head", "other_examples", "starlink_examples")})


if __name__ == "__main__":
    sys.exit(main())
