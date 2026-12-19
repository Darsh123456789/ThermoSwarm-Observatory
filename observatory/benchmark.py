"""Live external benchmark: compare each day's Sentinel screening with two independent public services.

  cdm_public  conjunction messages published by the US Space Force on Space-Track (18/19 SDS, from
              special-perturbations orbits with real covariances; only the higher-risk events)
  SOCRATES    CelesTrak's daily all-vs-all screening of the public catalogue (5 km, 7 days)

For each, restricted to Sentinel's window and distance threshold: the share of their approaches that
Sentinel also found (same pair, TCA within 60 s), and the differences in TCA, miss distance and Pc.
"""
import io

import numpy as np
import pandas as pd
import requests

UA = {"User-Agent": "ThermoSwarm-Observatory (+https://github.com/Darsh123456789/ThermoSwarm-Observatory)"}


SOCRATES_URLS = ["https://celestrak.org/SOCRATES/sort-minRange.csv",
                  "https://celestrak.org/SOCRATES/socrates.csv"]


def fetch_socrates():
    """CelesTrak SOCRATES CSV (fields per the SOCRATES format page: NORAD_CAT_ID_1, OBJECT_NAME_1, DSE_1,
    NORAD_CAT_ID_2, OBJECT_NAME_2, DSE_2, TCA, TCA_RANGE [km], TCA_RELATIVE_SPEED [km/s], MAX_PROB, DILUTION)."""
    last = None
    for url in SOCRATES_URLS:
        try:
            r = requests.get(url, headers=UA, timeout=300)
            r.raise_for_status()
            d = pd.read_csv(io.StringIO(r.text))
            if "NORAD_CAT_ID_1" not in d:
                raise ValueError("unexpected SOCRATES format")
            break
        except Exception as ex:
            last = ex
    else:
        raise last
    return pd.DataFrame(dict(a=d.NORAD_CAT_ID_1.astype(int), b=d.NORAD_CAT_ID_2.astype(int),
                             tca=pd.to_datetime(d.TCA, format="mixed"), miss_km=d.TCA_RANGE.astype(float),
                             vrel_kms=d.TCA_RELATIVE_SPEED.astype(float),
                             pc=pd.to_numeric(d.MAX_PROB, errors="coerce")))


def fetch_cdm_public(st):
    recs = st.query("class/cdm_public/TCA/%3Enow/orderby/TCA%20asc/format/json", key="TCA")
    d = pd.DataFrame(recs)
    if d.empty:
        return d
    return pd.DataFrame(dict(a=pd.to_numeric(d.SAT_1_ID, errors="coerce"), b=pd.to_numeric(d.SAT_2_ID, errors="coerce"),
                             tca=pd.to_datetime(d.TCA, format="mixed"),
                             miss_km=pd.to_numeric(d.MIN_RNG, errors="coerce") / (1000.0 if pd.to_numeric(d.MIN_RNG, errors="coerce").median() > 50 else 1.0),
                             pc=pd.to_numeric(d.get("PC"), errors="coerce"))).dropna(subset=["a", "b"])


def compare(ours, ref, t0, t1, d_km=5.0, tol_s=60.0):
    """Recall of `ref` approaches inside [t0, t1] and d_km by `ours` (i, j, tca, miss_km, pc_nominal)."""
    if ref is None or ref.empty:
        return dict(reference_events=0)
    r = ref.copy()
    r["a"], r["b"] = r.a.astype(int), r.b.astype(int)
    r = r[(r.tca >= pd.Timestamp(t0)) & (r.tca <= pd.Timestamp(t1)) & (r.miss_km <= d_km)]
    r["lo"], r["hi"] = np.minimum(r.a, r.b), np.maximum(r.a, r.b)
    o = ours[["i", "j", "tca", "miss_km"] + [c for c in ("pc_nominal", "pc_storm") if c in ours]].copy()
    o["lo"], o["hi"] = np.minimum(o.i, o.j), np.maximum(o.i, o.j)
    m = r.reset_index().merge(o, on=["lo", "hi"], suffixes=("_ref", ""))
    m["dt"] = (m.tca - m.tca_ref).dt.total_seconds().abs()
    m = m[m.dt <= tol_s].sort_values("dt").drop_duplicates("index")
    q = [0.5, 0.9]
    out = dict(reference_events=int(len(r)), matched=int(len(m)), recall=round(len(m) / len(r), 4) if len(r) else None,
               abs_dTCA_s=dict(zip(map(str, q), np.quantile(m.dt, q).round(3).tolist())) if len(m) else {},
               abs_dmiss_km=dict(zip(map(str, q), np.quantile((m.miss_km - m.miss_km_ref).abs(), q).round(3).tolist())) if len(m) else {})
    if "pc" in m and m.pc.notna().any() and "pc_nominal" in m:
        mm = m[(m.pc > 0) & (m.pc_nominal > 0)]
        if len(mm):
            lr = np.log10(mm.pc_nominal / mm.pc)
            out["log10_pc_ratio_ours_over_ref"] = dict(median=round(float(np.median(lr)), 3),
                                                       p10=round(float(np.quantile(lr, 0.1)), 3),
                                                       p90=round(float(np.quantile(lr, 0.9)), 3), n=int(len(mm)))
    missed = r[~r.index.isin(m["index"])]
    out["missed_examples"] = [dict(a=int(x.a), b=int(x.b), tca=str(x.tca)[:19], miss_km=float(x.miss_km))
                              for x in missed.sort_values("miss_km").head(10).itertuples()]
    return out


def daily(ev, now, hours, path=None):
    """Run both comparisons for today's screening; failures are recorded, never raised. Appends one
    row per reference to `path` (CSV history) and returns the dict published in the feed."""
    import os
    t0, t1 = pd.Timestamp(now), pd.Timestamp(now) + pd.Timedelta(hours=hours)
    out = {}
    try:
        out["socrates"] = compare(ev, fetch_socrates(), t0, t1)
    except Exception as ex:
        out["socrates"] = dict(error=str(ex)[:200])
    if os.environ.get("SPACETRACK_USER"):
        try:
            from .spacetrack import SpaceTrack
            out["cdm_public"] = compare(ev, fetch_cdm_public(SpaceTrack()), t0, t1)
        except Exception as ex:
            out["cdm_public"] = dict(error=str(ex)[:200])
    if path is not None:
        rows = [dict(day=str(t0.date()), reference=k, **{kk: v.get(kk) for kk in ("reference_events", "matched", "recall")},
                     dTCA_s_median=v.get("abs_dTCA_s", {}).get("0.5"), dmiss_km_median=v.get("abs_dmiss_km", {}).get("0.5"),
                     error=v.get("error")) for k, v in out.items()]
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        if len(old):
            old = old[old.day != str(t0.date())]
        pd.concat([old, pd.DataFrame(rows)]).to_csv(path, index=False)
    return out
