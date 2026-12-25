"""Collect, in one run, the facts about the truth sources that only a machine with logins can see.

    python scripts/verify_truth_sources.py [files] [compare] [records]

files    Every CDDIS file behind one day per satellite: HTTP result, SP3 header (time system, frame, agency),
         first and last epoch, missing and predicted positions, longest gap. Explains partial days.
compare  The same day from CDDIS and from Copernicus (Sentinel-3A, 3B, 6A). The two are independent for
         Sentinel-3; the Copernicus files state UTC, so a wrong time system would show as a time offset
         (19 s for GPS taken for TAI, 37 s for UTC). Expected: centimetres and well under 1 ms.
records  Every manoeuvre file: rows, unreadable lines, dates, largest burn and the first lines as published.

Writes store/truth/source_check.json (no element sets, no credentials). Exit code 1 if a check failed."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                        # noqa: E402
from observatory import manoeuvre_truth as M                               # noqa: E402
from observatory import truth_extra as te                                  # noqa: E402

OUT = C.STORE / "truth" / "source_check.json"
# 2024-05-11 is partial for Jason-3 (201 of 1440 rows) and HY-2D (599) in the live check of 2026-12-22.
FILE_DAYS = {41240: ("2024-05-11", "2026-08-08"), 48621: ("2024-05-11",), 46984: ("2024-05-11", "2026-11-15"),
             41335: ("2024-05-11",), 54754: ("2024-05-11",), 69737: ("2026-10-01",), 100690: ("2026-10-02",)}
COMPARE = {41335: ("2026-08-08", "2024-05-11"), 43437: ("2026-08-08",), 46984: ("2026-08-08",)}
MAX_DIFF_M, MAX_OFFSET_S = 0.5, 0.001


def lagrange(t, xyz, tq, n=10):
    """Values and rates at tq of positions on a uniform grid t (s); NaN where n even samples are missing."""
    step = np.median(np.diff(t))
    out, rate = np.full((len(tq), 3), np.nan), np.full((len(tq), 3), np.nan)
    nodes = np.arange(n)
    for k, q in enumerate(tq):
        i = np.searchsorted(t, q) - n // 2
        if i < 0 or i + n > len(t) or abs(t[i + n - 1] - t[i] - (n - 1) * step) > 1e-3:
            continue
        c = np.polynomial.chebyshev.chebfit(2 * nodes / (n - 1) - 1, xyz[i:i + n] - xyz[i], n - 1)
        u = 2 * (q - t[i]) / ((n - 1) * step) - 1
        out[k] = np.polynomial.chebyshev.chebval(u, c) + xyz[i]
        rate[k] = np.polynomial.chebyshev.chebval(u, np.polynomial.chebyshev.chebder(c)) * 2 / ((n - 1) * step)
    return out, rate


def difference(a, b):
    """Orbit a against orbit b (t, x, y, z): 3-D difference (m) and time offset (s) at the epochs of a."""
    t0 = min(a.t.iloc[0], b.t.iloc[0])
    ta, tb = ((d.t - t0).dt.total_seconds().to_numpy() for d in (a, b))
    p, v = lagrange(tb, b[["x", "y", "z"]].to_numpy(float), ta)
    d = a[["x", "y", "z"]].to_numpy(float) - p
    ok = np.isfinite(d).all(1)
    if not ok.any():
        raise te.TruthError("the two orbits have no common stretch")
    d, v = d[ok], v[ok]
    dist, off = np.linalg.norm(d, axis=1), (d * v).sum(1) / (v**2).sum(1)
    return dict(epochs=int(ok.sum()), median_3d_m=float(np.median(dist)), max_3d_m=float(dist.max()),
                time_offset_s=float(np.median(off)))


def files():
    """Inventory of the CDDIS files behind each day of FILE_DAYS."""
    out, sessions = {}, te._cddis_sessions()
    for norad, days in FILE_DAYS.items():
        name, _, product = te.EXTRA_TRUTH_SATS[norad]
        for day in days:
            a = pd.Timestamp(day)
            rec = out[f"{name} {day}"] = {}
            for version, url in te._find_cddis(product, a, a + pd.Timedelta("1D")):
                try:
                    s = te.parse_sp3(te._download_cddis(url, sessions))
                    q = s.records
                    gap = q.t.diff().max()
                    rec[url.rsplit("/", 1)[1]] = dict(
                        solution=version, sp3=s.version, time_system=s.time_system, frame=s.frame, agency=s.agency,
                        satellites=s.satellites, rows=len(q), first_utc=str(q.t.min()), last_utc=str(q.t.max()),
                        rows_that_day=int(q.t.between(a, a + pd.Timedelta("1D")).sum()), missing=s.n_missing,
                        predicted=int(q.predicted.sum()), manoeuvre_flags=int(q.maneuver.sum()),
                        longest_gap_s=None if pd.isna(gap) else gap.total_seconds(), complete=s.complete)
                except te.TruthError as ex:
                    rec[url.rsplit("/", 1)[1]] = f"{type(ex).__name__}: {str(ex)[:200]}"
            print(name, day, json.dumps(rec), flush=True)
    return out


def compare():
    """CDDIS against Copernicus for the same day."""
    out = {}
    for norad, days in COMPARE.items():
        name, _, product = te.EXTRA_TRUTH_SATS[norad]
        for day in days:
            a = pd.Timestamp(day)
            b = a + pd.Timedelta("1D")
            try:
                x = te._load_cddis(product, norad, a, b)
                y = te._load_cdse(te._FALLBACK_SOURCES[norad][1], norad, a, b)
                r = difference(x[x.t.between(a, b)].reset_index(drop=True), y)
                r["ok"] = r["median_3d_m"] < MAX_DIFF_M and abs(r["time_offset_s"]) < MAX_OFFSET_S
            except (te.TruthError, IndexError) as ex:
                r = dict(ok=False, error=f"{type(ex).__name__}: {str(ex)[:300]}")
            out[f"{name} {day}"] = r
            print(name, day, r, flush=True)
    return out


def records():
    """What every published manoeuvre file contains."""
    out = {}
    for norad, (name, _, code) in M.MANOEUVRE_SATS.items():
        try:
            d = M.get_manoeuvres(norad, "2000-01-01", "2100-01-01")
            raw = sorted((te._cache_dir() / "manoeuvres").glob(f"{code}*"))[0].read_text("utf-8", "replace")
            size = np.sqrt((d[["dv_r_ms", "dv_t_ms", "dv_n_ms"]]**2).sum(axis=1, skipna=False))
            out[name] = dict(ok=True, source=str(d.source.iloc[-1]), burns=len(d), skipped=d.attrs["skipped"],
                             first=str(d.start_utc.min()), last=str(d.end_utc.max()),
                             updated=str(d.attrs.get("updated_utc", "")), without_dv=int(size.isna().sum()),
                             largest_ms=None if size.isna().all() else float(size.max()),
                             median_ms=None if size.isna().all() else float(size.median()),
                             head=[line[:170] for line in raw.splitlines()[:4]])
        except (te.TruthError, OSError, IndexError) as ex:
            out[name] = dict(ok=False, error=f"{type(ex).__name__}: {str(ex)[:300]}")
        print(name, {k: v for k, v in out[name].items() if k != "head"}, flush=True)
    return out


def main(argv=None):
    want = (sys.argv[1:] if argv is None else argv) or ["files", "compare", "records"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    failed = 0
    for f in (files, compare, records):
        if f.__name__ not in want:
            continue
        try:
            res[f.__name__] = got = f()
            failed += sum(isinstance(v, dict) and v.get("ok") is False for v in got.values())
        except (te.TruthError, OSError, ValueError, KeyError) as ex:
            failed += 1
            res[f.__name__] = dict(error=f"{type(ex).__name__}: {str(ex)[:300]}")
            print(f.__name__, res[f.__name__], flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, indent=1, default=str))
    print(f"{failed} checks failed")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
