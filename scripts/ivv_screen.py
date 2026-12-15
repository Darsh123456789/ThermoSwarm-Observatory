"""Phase A2: screen the IV&V week with our engine on the public element sets and compare with the
TraCSS / Aerospace CSieve answer keys (spherical 10 km and SFSH rectangular volumes).

Runs in GitHub Actions (needs SPACETRACK_USER / SPACETRACK_PASS). Raw element sets stay on the runner;
only derived comparison statistics and event lists (ids, times, distances) are written to store/ivv/.

Two element-set selections are screened:
  blind    - for each object the latest element set with epoch <= window start and >= 14 days before
             (the users-guide rule; what an independent provider would do)
  matched  - for each object the element set (epoch within Dec 18 - Jan 2) whose SGP4 position best
             reproduces the answer key's own J2000 states at that object's conjunctions; this isolates
             algorithm differences from "which element set" differences.

usage: python scripts/ivv_screen.py <spherical.csv.gz> <sfsh.csv.gz> [--jobs N] [--hours H]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C          # noqa: E402
from observatory.catalog import parse_omm    # noqa: E402
from observatory.screening import screen     # noqa: E402

WIN0, WIN1 = pd.Timestamp("2025-01-01 12:00:00"), pd.Timestamp("2025-01-08 12:00:00")
OUT = ROOT / "store" / "ivv"
WORK = Path(os.environ.get("IVV_WORK", "/tmp/ivv"))
WORK.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ element sets (Space-Track)
def fetch_history(ids, start="2024-12-18", end="2025-01-03", chunk=250):
    path = WORK / "gp_history.parquet"
    if path.exists():
        return pd.read_parquet(path)
    s = requests.Session()
    s.post("https://www.space-track.org/ajaxauth/login",
           data={"identity": os.environ["SPACETRACK_USER"], "password": os.environ["SPACETRACK_PASS"]},
           timeout=60).raise_for_status()
    rows = []
    for k in range(0, len(ids), chunk):
        part = ",".join(str(i) for i in ids[k:k + chunk])
        url = ("https://www.space-track.org/basicspacedata/query/class/gp_history/NORAD_CAT_ID/" + part +
               f"/EPOCH/{start}--{end}/predicates/NORAD_CAT_ID,EPOCH,CREATION_DATE,TLE_LINE1,TLE_LINE2"
               "/orderby/NORAD_CAT_ID,EPOCH/format/json")
        for attempt in range(5):
            r = s.get(url, timeout=600)
            if r.status_code == 200:
                break
            log("retry", r.status_code)
            time.sleep(30 * (attempt + 1))
        r.raise_for_status()
        rows.extend(r.json())
        log(f"element sets: {k + chunk}/{len(ids)} objects, {len(rows)} sets")
        time.sleep(2.5)                     # Space-Track: < 30 requests per minute
    s.get("https://www.space-track.org/ajaxauth/logout", timeout=30)
    df = pd.DataFrame(rows)
    df["norad"] = df.NORAD_CAT_ID.astype(int)
    df["epoch"] = pd.to_datetime(df.EPOCH)
    df["created"] = pd.to_datetime(df.CREATION_DATE)
    df = df.drop(columns=["NORAD_CAT_ID", "EPOCH", "CREATION_DATE"]).drop_duplicates(["norad", "TLE_LINE1"])
    df.to_parquet(path)
    return df


def to_catalog(sets):
    recs = [dict(NORAD_CAT_ID=r.norad, TLE_LINE1=r.TLE_LINE1, TLE_LINE2=r.TLE_LINE2) for r in sets.itertuples()]
    cat = parse_omm(recs, "spacetrack")
    for c in ("name", "type", "rcs"):
        cat[c] = ""
    return cat


# ------------------------------------------------------------------ frames
def teme_to_gcrs(r_km, v_kms, times):
    """TEME (SGP4 output) -> GCRS (~J2000 to tens of milliarcseconds) with astropy."""
    from astropy import units as u
    from astropy.coordinates import TEME, GCRS, CartesianRepresentation, CartesianDifferential
    from astropy.time import Time
    t = Time(pd.DatetimeIndex(times).to_pydatetime(), scale="utc")
    rep = CartesianRepresentation(r_km.T * u.km, differentials=CartesianDifferential(v_kms.T * u.km / u.s))
    g = TEME(rep, obstime=t).transform_to(GCRS(obstime=t))
    return g.cartesian.xyz.to_value(u.km).T, g.velocity.d_xyz.to_value(u.km / u.s).T


SET_DIAG = {}


def key_states(keys):
    """Per object: its J2000 states at the answer key's conjunctions (up to 4 per object)."""
    parts = []
    for k in keys:
        a = k[["obj1", "epoch", "x1", "y1", "z1", "vx1", "vy1", "vz1"]].rename(
            columns={"obj1": "norad", "x1": "x", "y1": "y", "z1": "z", "vx1": "vx", "vy1": "vy", "vz1": "vz"})
        b = k[["obj2", "epoch", "x2", "y2", "z2", "vx2", "vy2", "vz2"]].rename(
            columns={"obj2": "norad", "x2": "x", "y2": "y", "z2": "z", "vx2": "vx", "vy2": "vy", "vz2": "vz"})
        parts += [a, b]
    st = pd.concat(parts)
    st = st[st.norad < 90000].drop_duplicates(["norad", "epoch"])
    st = st.sample(frac=1.0, random_state=0)            # spread the chosen times over the week
    return st.groupby("norad").head(4).sort_values(["norad", "epoch"]).reset_index(drop=True)


def match_sets(hist, ks):
    """For each object choose the candidate element set whose position best reproduces the key."""
    from sgp4.api import Satrec, WGS72
    ks = ks.copy()
    # propagate every candidate to every key time of its object
    rows = []
    jd_all = pd.DatetimeIndex(ks.epoch).to_julian_date().to_numpy()
    ks["jd"] = jd_all
    groups = dict(tuple(ks.groupby("norad")))
    R, V, T, IDX = [], [], [], []
    meta = []
    for norad, g in hist.groupby("norad"):
        if norad not in groups:
            continue
        kg = groups[norad]
        for r in g.itertuples():
            s = Satrec.twoline2rv(r.TLE_LINE1, r.TLE_LINE2, WGS72)
            for kr in kg.itertuples():
                whole = np.floor(kr.jd - 0.5) + 0.5
                e, rr, vv = s.sgp4(whole, kr.jd - whole)
                if e:
                    continue
                R.append(rr); V.append(vv); T.append(kr.epoch)
                meta.append((norad, r.Index, kr.x, kr.y, kr.z, kr.vx, kr.vy, kr.vz))
    R, V = np.array(R), np.array(V)
    log(f"matching: {len(R)} propagations, converting TEME->GCRS")
    out = []
    for a in range(0, len(R), 200000):
        g_, _ = teme_to_gcrs(R[a:a + 200000], V[a:a + 200000], T[a:a + 200000])
        out.append(g_)
    G = np.vstack(out)
    m = pd.DataFrame(meta, columns=["norad", "set", "x", "y", "z", "vx", "vy", "vz"])
    D = G - m[["x", "y", "z"]].to_numpy()
    m["err_km"] = np.linalg.norm(D, axis=1)
    # resolve the difference in the key object's radial / along-track / cross-track frame
    rk, vk = m[["x", "y", "z"]].to_numpy(), m[["vx", "vy", "vz"]].to_numpy()
    Rh = rk / np.linalg.norm(rk, axis=1, keepdims=True)
    Nh = np.cross(rk, vk); Nh /= np.linalg.norm(Nh, axis=1, keepdims=True)
    Th = np.cross(Nh, Rh)
    m["dR"], m["dT"], m["dN"] = (D * Rh).sum(1), (D * Th).sum(1), (D * Nh).sum(1)
    m["dt_equiv_ms"] = m.dT / np.linalg.norm(vk, axis=1) * 1e3   # along-track error expressed as a time offset
    per = m.groupby(["norad", "set"]).err_km.median().reset_index()
    best = per.loc[per.groupby("norad").err_km.idxmin()]
    mb = m.merge(best[["norad", "set"]], on=["norad", "set"])
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    global SET_DIAG
    SET_DIAG = {c: dict(zip(map(str, q), np.quantile(mb[c], q).round(4).tolist())) for c in ("dR", "dT", "dN", "dt_equiv_ms")}
    SET_DIAG["share_of_error_along_track"] = float(np.median(mb.dT.abs() / mb.err_km.clip(lower=1e-9)))
    return best.set_index("norad")


# ------------------------------------------------------------------ comparison
def _unix(x):
    """Seconds since 1970 for any datetime resolution. (The key parses to microseconds and our TCAs are
    nanoseconds: int64 views of the two differ by 1000x, which made the first trial match nothing.)"""
    return pd.to_datetime(x).astype("datetime64[ns]").astype("int64").to_numpy() / 1e9

def compare(ours, key, cfg, set_err=None, tol_s=60.0):
    """Match our events to answer-key events (TLE objects only)."""
    k = key[(key.obj1 < 90000) & (key.obj2 < 90000)].copy()
    k["t"] = _unix(k.epoch)
    o = ours.copy()
    if cfg == "spherical":
        o = o[o.in_sphere]
    else:
        o = o[o.met1 | o.met2]
    o["t"] = _unix(o.tca)
    k["kidx"] = np.arange(len(k))
    o["oidx"] = np.arange(len(o))
    j = k[["obj1", "obj2", "t", "kidx", "min_range", "met_criteria1", "met_criteria2"]].merge(
        o[["i", "j", "t", "oidx", "miss_km", "met1", "met2"]], left_on=["obj1", "obj2"], right_on=["i", "j"],
        suffixes=("_k", "_o"))
    j["dt"] = (j.t_o - j.t_k).abs()
    j = j[j.dt <= tol_s].sort_values("dt")
    j = j.drop_duplicates("kidx").drop_duplicates("oidx")
    found_k = np.zeros(len(k), bool); found_k[j.kidx.values] = True
    found_o = np.zeros(len(o), bool); found_o[j.oidx.values] = True
    res = dict(config=cfg, key_events=int(len(k)), our_events=int(len(o)), matched=int(len(j)),
               recall=float(found_k.mean()) if len(k) else None, precision=float(found_o.mean()) if len(o) else None)
    dts = (j.t_o - j.t_k).to_numpy()
    dm = (j.miss_km - j.min_range).to_numpy() * 1e3
    q = [0.5, 0.9, 0.99, 0.999]
    res["abs_dTCA_s_quantiles"] = dict(zip(map(str, q), np.quantile(np.abs(dts), q).round(6).tolist())) if len(j) else {}
    res["abs_dmiss_m_quantiles"] = dict(zip(map(str, q), np.quantile(np.abs(dm), q).round(3).tolist())) if len(j) else {}
    if cfg == "sfsh" and len(j):
        res["met_flags_agree"] = float(((j.met1 == (j.met_criteria1 == 1)) & (j.met2 == (j.met_criteria2 == 1))).mean())
    # diagnose misses and extras
    mk, mo = k[~found_k].copy(), o[~found_o].copy()
    if set_err is not None:
        e = set_err.err_km
        for df, a, b in ((mk, "obj1", "obj2"), (mo, "i", "j")):
            df["set_err_km"] = np.maximum(df[a].map(e).fillna(np.inf), df[b].map(e).fillna(np.inf))
    def classify(df, miss_col, a, b, t):
        cls = np.full(len(df), "other", object)
        if "set_err_km" in df:
            cls[(df.set_err_km > 0.1).to_numpy()] = "different element set (>100 m from key state)"
        edge = ((df[t] - WIN0.value / 1e9).abs() < 120) | ((df[t] - WIN1.value / 1e9).abs() < 120)
        cls[(cls == "other") & edge.to_numpy()] = "within 2 min of window edge"
        if cfg == "spherical":
            near = (df[miss_col] - 10).abs() < 0.05
            cls[(cls == "other") & near.to_numpy()] = "within 50 m of the 10 km threshold"
        return pd.Series(cls).value_counts().to_dict()
    res["missed_by_class"] = classify(mk.assign(t=mk.t), "min_range", "obj1", "obj2", "t") if len(mk) else {}
    res["extra_by_class"] = classify(mo, "miss_km", "i", "j", "t") if len(mo) else {}
    if set_err is not None:
        same = lambda df, a, b: (df[a].map(set_err.err_km) < 0.1) & (df[b].map(set_err.err_km) < 0.1)
        ks_ = same(k, "obj1", "obj2").to_numpy()
        os_ = same(o, "i", "j").to_numpy()
        res["same_set_subset"] = dict(key_events=int(ks_.sum()), recall=float(found_k[ks_].mean()) if ks_.any() else None,
                                      our_events=int(os_.sum()), precision=float(found_o[os_].mean()) if os_.any() else None)
        jj = j[same(j, "obj1", "obj2").to_numpy()]
        if len(jj):
            res["same_set_subset"]["abs_dTCA_s_quantiles"] = dict(zip(map(str, q), np.quantile((jj.t_o - jj.t_k).abs(), q).round(6).tolist()))
            res["same_set_subset"]["abs_dmiss_m_quantiles"] = dict(zip(map(str, q), np.quantile((jj.miss_km - jj.min_range).abs() * 1e3, q).round(3).tolist()))
    return res, mk, mo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spherical"); ap.add_argument("sfsh")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--hours", type=float, default=None, help="shorten the window (testing)")
    ap.add_argument("--select", default="blind,matched")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    win1 = WIN0 + pd.Timedelta(hours=a.hours) if a.hours else WIN1
    keys = {}
    for name, f in (("spherical", a.spherical), ("sfsh", a.sfsh)):
        k = pd.read_csv(f, low_memory=False)
        k["epoch"] = pd.to_datetime(k.epoch)
        keys[name] = k[k.epoch <= win1]
    sv = pd.read_csv(ROOT / "data/ivv/AerospaceIVVDataset_20251009a_Size_ScreeningVolumes.csv.gz").drop_duplicates("catalog_num")
    volumes = {int(r.catalog_num): (r._4, r._5, r._6) for r in sv.itertuples()}
    ids = [int(x) for x in (ROOT / "data/ivv/tle_ids.txt").read_text().split()]
    hist = fetch_history(ids)
    log(f"history: {len(hist)} element sets for {hist.norad.nunique()} of {len(ids)} objects")
    summary = dict(window=[str(WIN0), str(win1)], objects_listed=len(ids), objects_with_sets=int(hist.norad.nunique()))
    ks = key_states(list(keys.values()))
    best = match_sets(hist, ks)
    errs = best.err_km
    summary["element_set_identification"] = dict(
        objects=int(len(errs)), median_err_m=float(errs.median() * 1e3),
        share_within_10m=float((errs < 0.01).mean()), share_within_100m=float((errs < 0.1).mean()),
        share_within_1km=float((errs < 1).mean()), share_over_10km=float((errs > 10).mean()))
    summary["element_set_identification"]["rtn_km_and_time_offset_quantiles"] = SET_DIAG
    # epoch of the identified element set per object (derived; no element data): lets Phase B relate the
    # key's COVGEN covariances to propagation time since epoch
    ep = hist.loc[best.set.values, ["norad", "epoch"]].reset_index(drop=True)
    ep["match_err_km"] = best.err_km.to_numpy()
    ep.to_csv(OUT / "matched_set_epochs.csv.gz", index=False)
    log("element-set identification", summary["element_set_identification"])
    selections = {}
    if "blind" in a.select:
        b = hist[(hist.epoch <= WIN0) & (hist.epoch >= WIN0 - pd.Timedelta("14D"))]
        selections["blind"] = b.sort_values("epoch").groupby("norad").tail(1)
    if "matched" in a.select:
        m = hist.loc[best.set.values]
        m = m[(m.epoch >= WIN0 - pd.Timedelta("14D"))]
        # objects that are in the listed population but have no key conjunctions: use the blind choice
        rest = hist[~hist.norad.isin(m.norad) & (hist.epoch <= WIN0) & (hist.epoch >= WIN0 - pd.Timedelta("14D"))]
        selections["matched"] = pd.concat([m, rest.sort_values("epoch").groupby("norad").tail(1)])
    for sel, sets in selections.items():
        cat = to_catalog(sets)
        log(f"[{sel}] screening {len(cat)} objects, {WIN0} .. {win1}, {a.jobs} processes")
        t = time.time()
        ev, n = screen(cat, WIN0, end=win1, d_km=10.0, volumes=volumes, max_alt_km=None, min_vrel=0.0,
                       n_jobs=a.jobs, keep_states=False, progress=lambda k, m: log(f"  scan {k}/{m}"))
        secs = time.time() - t
        log(f"[{sel}] {len(ev)} events in {secs:.0f} s")
        res = dict(objects_screened=n, screen_seconds=round(secs), events=int(len(ev)))
        for cfg in ("spherical", "sfsh"):
            r, mk, mo = compare(ev, keys[cfg], cfg, best if sel == "matched" else None)
            res[cfg] = r
            log(f"[{sel}/{cfg}]", json.dumps({x: r[x] for x in ("recall", "precision", "matched", "key_events", "our_events")}))
            cols_k = ["obj1", "obj2", "epoch", "min_range", "met_criteria1", "met_criteria2"] + (["set_err_km"] if "set_err_km" in mk else [])
            mk[cols_k].to_csv(OUT / f"screen_{sel}_{cfg}_missed.csv.gz", index=False)
            cols_o = ["i", "j", "tca", "miss_km", "met1", "met2", "range_rate_kms"] + (["set_err_km"] if "set_err_km" in mo else [])
            mo[cols_o].to_csv(OUT / f"screen_{sel}_{cfg}_extra.csv.gz", index=False)
        summary[sel] = res
        (OUT / "screening_verification.json").write_text(json.dumps(summary, indent=1, default=str))
    (OUT / "screening_verification.json").write_text(json.dumps(summary, indent=1, default=str))
    log("done")


if __name__ == "__main__":
    main()
