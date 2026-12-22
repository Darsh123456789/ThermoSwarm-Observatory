"""First contact with the real servers for the contributed modules. Each check is independent.
Writes store/resources/live_checks.json: counts, spans, formats and errors only (no credentials, no
Space-Track file contents; an unreadable layout is reported as a mask with digits -> 9, letters -> a)."""
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "store" / "resources" / "live_checks.json"


def mask(raw, n=12):
    lines = raw[:6000].decode("utf-8", "replace").splitlines()[:n]
    return [re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "9", x))[:120] for x in lines]


def unzip_mask(raw):
    import io
    import zipfile
    if raw[:2] != b"PK":
        return mask(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return {re.sub(r"\d", "9", n): mask(z.read(n)) for n in z.namelist()[:4]}


def jsc():
    from observatory import jsc_ephem as je
    c, out = je.SpaceTrackPublicFiles(), {}
    for fid in (je.FILE_15DAY, je.FILE_8WEEK):
        try:
            raw = c.fetch_latest(fid)
        except Exception as ex:                                          # noqa: BLE001
            out[fid] = dict(fetch_error=f"{type(ex).__name__}: {str(ex)[:200]}")
            continue
        try:
            e = je.parse_ephemeris(raw)
            t = e.df["t"]
            out[fid] = dict(bytes=len(raw), format=e.meta["format"], object=e.meta["object_name"], object_id=e.meta["object_id"],
                            frame=e.meta["ref_frame"], n=len(t), first=str(t.iloc[0]), last=str(t.iloc[-1]),
                            covariance=e.cov is not None, segments=len(e.meta["segments"]),
                            steps_s=pd.Series(t.diff().dt.total_seconds()).value_counts().head(4).to_dict())
        except Exception as ex:                                          # noqa: BLE001
            out[fid] = dict(bytes=len(raw), parse_error=f"{type(ex).__name__}: {str(ex)[:200]}", layout=unzip_mask(raw))
    return out


def tudelft():
    from observatory import density_tudelft as td
    out = {}
    for sat, y, m in (("goce", 2010, 1), ("champ", 2004, 10), ("grace_a", 2005, 1), ("grace_fo", 2024, 5), ("swarm_c", 2024, 5)):
        try:
            p = td.download(sat, y, m, "/tmp/tudelft")
            d = td.parse(td.read_text(p), sat)
            r = td.resample_mean(d)
            out[sat] = dict(file=p.name, rows=len(d), rows_5min=len(r), alt=[float(d.alt_km.min()), float(d.alt_km.max())],
                            rho_median=float(d.rho.median()))
        except Exception as ex:                                          # noqa: BLE001
            out[sat] = f"{type(ex).__name__}: {str(ex)[:300]}"
            if isinstance(ex, td.DownloadError):
                out["stopped"] = "server unreachable"
                break
    return out


def truth():
    from observatory import truth_extra as te
    out = {}
    for norad, a, b in ((42063, "2026-11-15", "2026-11-16"), (60989, "2026-11-15", "2026-11-16"), (41335, "2026-11-15", "2026-11-16"),
                        (43437, "2026-11-15", "2026-11-16"), (46984, "2026-11-15", "2026-11-16")):
        name = te.EXTRA_TRUTH_SATS[norad][0]
        try:
            prefix = {41335: "S3A_OPER_AUX_POEORB", 43437: "S3B_OPER_AUX_POEORB"}.get(norad)
            d = te._load_cdse(prefix, norad, pd.Timestamp(a), pd.Timestamp(b)) if prefix else te.get_truth(norad, a, b)
            r = np.linalg.norm(d[["x", "y", "z"]].to_numpy(float), axis=1) / 1e3 if len(d) else np.array([np.nan])
            out[name] = dict(n=len(d), first=str(d.t.min()), last=str(d.t.max()), radius_km=[float(r.min()), float(r.max())])
        except Exception as ex:                                          # noqa: BLE001
            out[name] = f"{type(ex).__name__}: {str(ex)[:300]}"
    return out


def main():
    res = {}
    for f in [g for g in (jsc, tudelft, truth) if len(sys.argv) < 2 or g.__name__ in sys.argv[1:]]:
        t = time.time()
        try:
            res[f.__name__] = f()
        except Exception:                                                # noqa: BLE001
            res[f.__name__] = dict(error=traceback.format_exc()[-600:])
        res[f.__name__ + "_s"] = round(time.time() - t, 1)
        OUT.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
