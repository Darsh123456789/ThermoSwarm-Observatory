"""Phase B check of the industry-standard covariance during a real storm week.

The TraCSS / Aerospace IV&V answer key gives, for every catalogue object in a conjunction, its J2000
state at TCA and the covariance that the standard public-data method (COVGEN, Peterson et al. 2001)
assigned to it. The week (2025-01-01T12 to 2025-01-08T12) opens with the G4 storm of 1 January 2025.

Truth: the object's position at the same instant from the first element set Space-Track published
for it AFTER the screening start and within 12 h of that instant (an independent orbit
determination, propagated at most 12 h, so its own error is small compared with a multi-day
prediction). For each sample:

    d = truth - key state,   in the key state's UVW (radial, in-track, cross-track) frame
    z_c = d_c / sigma_c(COVGEN)

If COVGEN were right, |z| <= 1.645 for 90% of samples in each component. We report that coverage by
altitude band and by days since the start of the week, the factor COVGEN would need to reach 90%,
and the coverage after applying (a) our empirical element-set error model and (b) the storm rule
(fitted on 41 other storms from Oct 2025 to Dec 2026, so January 2025 is out of sample).

usage: python scripts/covgen_check.py <spherical_key.csv.gz>
env: SPACETRACK_USER, SPACETRACK_PASS, COVGEN_WORK (scratch dir)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from observatory import config as C                       # noqa: E402
from observatory.drivers import parse_gfz                  # noqa: E402
from observatory.errmodel import ErrorModel                # noqa: E402
from observatory.stormrule import StormRule, ALT_BANDS     # noqa: E402

WORK = Path(os.environ.get("COVGEN_WORK", "/tmp/covgen"))
WORK.mkdir(parents=True, exist_ok=True)
OUT = C.STORE / "ivv" / "covgen_storm_check.json"
T0 = pd.Timestamp("2025-01-01T12:00")
Z90 = 1.6448536
GFZ_ALL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def samples(key_path, per_object=8, seed=0):
    k = pd.read_csv(key_path, low_memory=False)
    k["epoch"] = pd.to_datetime(k.epoch)
    parts = []
    for s in ("1", "2"):
        cols = {f"obj{s}": "norad", "epoch": "t"}
        cols.update({f"{a}{s}": a for a in ("x", "y", "z", "vx", "vy", "vz")})
        cols.update({f"c{s}_{ij}": f"c_{ij}" for ij in ("11", "12", "13", "22", "23", "33")})
        parts.append(k[list(cols)].rename(columns=cols))
    st = pd.concat(parts)
    st = st[(st.norad < 90000) & np.isfinite(st.c_22) & (st.c_11 > 0) & (st.c_22 > 0) & (st.c_33 > 0)]
    st = st.drop_duplicates(["norad", "t"]).sample(frac=1.0, random_state=seed)
    return st.groupby("norad").head(per_object).reset_index(drop=True)


def fetch_history(ids, start="2024-12-18", end="2025-01-10", chunk=250):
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
               f"/EPOCH/{start}--{end}/predicates/NORAD_CAT_ID,EPOCH,TLE_LINE1,TLE_LINE2"
               "/orderby/NORAD_CAT_ID,EPOCH/format/json")
        for attempt in range(5):
            r = s.get(url, timeout=600)
            if r.status_code == 200:
                break
            log("retry", r.status_code)
            time.sleep(30 * (attempt + 1))
        r.raise_for_status()
        rows.extend(r.json())
        if (k // chunk) % 10 == 0:
            log(f"element sets: {k + chunk}/{len(ids)} objects, {len(rows)} sets")
        time.sleep(2.5)
    s.get("https://www.space-track.org/ajaxauth/logout", timeout=30)
    df = pd.DataFrame(rows)
    df["norad"] = df.NORAD_CAT_ID.astype(int)
    df["epoch"] = pd.to_datetime(df.EPOCH)
    df = df.drop(columns=["NORAD_CAT_ID", "EPOCH"]).drop_duplicates(["norad", "TLE_LINE1"])
    df.to_parquet(path)
    return df


def teme_to_gcrs(r_km, times):
    from astropy import units as u
    from astropy.coordinates import TEME, GCRS, CartesianRepresentation
    from astropy.time import Time
    t = Time(pd.DatetimeIndex(times).to_pydatetime(), scale="utc")
    g = TEME(CartesianRepresentation(r_km.T * u.km), obstime=t).transform_to(GCRS(obstime=t))
    return g.cartesian.xyz.to_value(u.km).T


def main():
    key = sys.argv[1]
    st = samples(key)
    log(f"{len(st)} samples from {st.norad.nunique()} objects")
    hist = fetch_history(sorted(st.norad.unique().tolist()))
    hist = hist.sort_values(["norad", "epoch"])
    log(f"{len(hist)} element sets")
    from sgp4.api import Satrec, WGS72
    # start (OD-epoch proxy): latest set at or before T0; truth: first set after T0 within 12 h of t
    by = {n: g for n, g in hist.groupby("norad")}
    rows = []
    for s_ in st.itertuples():
        g = by.get(s_.norad)
        if g is None:
            continue
        before = g[g.epoch <= T0]
        if before.empty:
            continue
        e0 = before.epoch.iloc[-1]
        after = g[(g.epoch > T0 + pd.Timedelta("1h")) & ((g.epoch - s_.t).abs() <= pd.Timedelta("12h"))]
        if after.empty:
            continue
        tr = after.iloc[int(np.argmin((after.epoch - s_.t).abs().to_numpy()))]
        sat = Satrec.twoline2rv(tr.TLE_LINE1, tr.TLE_LINE2, WGS72)
        jd = pd.Timestamp(s_.t).to_julian_date()
        w = np.floor(jd - 0.5) + 0.5
        e, r, _ = sat.sgp4(w, jd - w)
        if e:
            continue
        rows.append(dict(norad=s_.norad, t=s_.t, e0=e0, truth_epoch=tr.epoch, rt=r,
                         r=np.array([s_.x, s_.y, s_.z]), v=np.array([s_.vx, s_.vy, s_.vz]),
                         C=np.array([[s_.c_11, s_.c_12, s_.c_13], [s_.c_12, s_.c_22, s_.c_23],
                                     [s_.c_13, s_.c_23, s_.c_33]])))
    d = pd.DataFrame(rows)
    log(f"{len(d)} samples with an independent truth set; converting frames")
    rt = teme_to_gcrs(np.vstack(d.rt.to_numpy()), d.t)
    R = np.vstack(d.r.to_numpy()); V = np.vstack(d.v.to_numpy())
    U = R / np.linalg.norm(R, axis=1, keepdims=True)
    W = np.cross(R, V); W /= np.linalg.norm(W, axis=1, keepdims=True)
    Vv = np.cross(W, U)
    dd = rt - R
    comp = np.stack([np.einsum("ij,ij->i", dd, U), np.einsum("ij,ij->i", dd, Vv), np.einsum("ij,ij->i", dd, W)], 1)
    Cs = np.stack(d.C.to_numpy())
    sig = np.sqrt(np.stack([Cs[:, 0, 0], Cs[:, 1, 1], Cs[:, 2, 2]], 1))
    d["alt"] = np.linalg.norm(R, axis=1) - C.RE_KM
    d["day"] = (d.t - T0).dt.total_seconds() / 86400
    d["lead"] = (d.t - d.e0).dt.total_seconds() / 86400
    d["truth_age_h"] = (d.truth_epoch - d.t).dt.total_seconds().abs() / 3600
    for c, nm in enumerate("RTN"):
        d[f"d{nm}"] = comp[:, c]
        d[f"z{nm}"] = comp[:, c] / sig[:, c]
        d[f"s{nm}"] = sig[:, c]
    # Mahalanobis (3-D): chi-square(3) 90% point = 6.2514
    Ci = np.linalg.inv(Cs)
    d["m2"] = np.einsum("ij,ijk,ik->i", comp, Ci, comp)

    # Kp of the week (out-of-sample storm) and the two corrections
    kp_max = np.nan
    try:
        three, _ = parse_gfz(requests.get(GFZ_ALL, timeout=300).text)
        kp = three.kp
        kp_max = float(kp[(kp.index >= pd.Timestamp("2024-12-30")) & (kp.index <= pd.Timestamp("2025-01-08"))].max())
    except Exception as ex:
        log("Kp download failed:", ex)
    rule_path = C.STORE / "storm" / "storm_rule.json"
    rule = StormRule.from_json(rule_path.read_text()) if rule_path.exists() else None
    em = ErrorModel.load()
    k_rule = np.array([rule.factor(kp_max, a, l) if rule else np.ones(3) for a, l in zip(d.alt, d.lead)])
    s_em = np.array([em.sigmas(a, l, "storm") for a, l in zip(d.alt, d.lead)])

    def cov(mask, scale=None, sig_override=None):
        g = d[mask]
        out = {}
        for c, nm in enumerate("RTN"):
            s = g[f"s{nm}"].to_numpy() if sig_override is None else sig_override[mask.to_numpy(), c]
            if scale is not None:
                s = s * scale[mask.to_numpy(), c]
            out[nm] = round(float(np.mean(np.abs(g[f"d{nm}"].to_numpy()) <= Z90 * s)), 4) if len(g) else None
        return out

    def need(mask):
        g = d[mask]
        return {nm: round(float(np.quantile(np.abs(g[f"z{nm}"]), 0.90) / Z90), 3) for nm in "RTN"} if len(g) > 30 else None

    allm = pd.Series(True, index=d.index)
    res = dict(
        week=["2025-01-01T12:00", "2025-01-08T12:00"], kp_max_week=kp_max,
        samples=int(len(d)), objects=int(d.norad.nunique()),
        truth=dict(median_truth_age_h=float(d.truth_age_h.median()), note="first Space-Track element set after "
                   "the week start within 12 h of each instant, propagated with SGP4, TEME->GCRS"),
        covgen_coverage_90=cov(allm), covgen_factor_needed=need(allm),
        covgen_mahalanobis_coverage_90_3d=round(float(np.mean(d.m2 <= 6.2514)), 4),
        with_storm_rule_coverage_90=cov(allm, scale=k_rule),
        thermoswarm_error_model_coverage_90=cov(allm, sig_override=s_em),
        median_abs_error_km={nm: round(float(d[f"d{nm}"].abs().median()), 4) for nm in "RTN"},
        median_covgen_sigma_km={nm: round(float(d[f"s{nm}"].median()), 4) for nm in "RTN"},
        by_altitude=[], by_day=[])
    for lo, hi in ALT_BANDS:
        m = (d.alt >= lo) & (d.alt < hi)
        if m.sum() >= 50:
            res["by_altitude"].append(dict(band=f"{lo}-{hi} km", n=int(m.sum()), covgen=cov(m), factor_needed=need(m),
                                           with_storm_rule=cov(m, scale=k_rule), thermoswarm_model=cov(m, sig_override=s_em)))
    for lo in range(0, 7):
        m = (d.day >= lo) & (d.day < lo + 1)
        if m.sum() >= 50:
            res["by_day"].append(dict(day=f"{lo}-{lo + 1}", n=int(m.sum()), covgen=cov(m), factor_needed=need(m),
                                      with_storm_rule=cov(m, scale=k_rule), thermoswarm_model=cov(m, sig_override=s_em)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    d.drop(columns=["rt", "r", "v", "C"]).to_csv(C.STORE / "ivv" / "covgen_storm_samples.csv.gz", index=False,
                                                  compression="gzip", float_format="%.6g")
    log(json.dumps({k: v for k, v in res.items() if k not in ("by_altitude", "by_day")}, indent=1, default=float))


if __name__ == "__main__":
    main()
