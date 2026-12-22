"""Phase 2: score the element-set error model against precise orbits.

For quiet and storm windows from May 2024 to February 2026, every public element set of the truth
satellites (Swarm A/B/C, GRACE-FO, Sentinel-1A/1C) is propagated up to 7 days and compared with the
satellite's precise orbit. Reports:

* how often the daily system's 90% bounds (stratified error model x storm rule) contain the TRUE error,
  by component, altitude, lead time, satellite, storm vs quiet, and inside vs outside the storm rule's
  fitting period (Oct 2025 - Dec 2026);
* how the proxy used so far ("compare with the next element set") relates to the true error.

Writes store/truth/truth_validation.json and store/truth/truth_errors.parquet (numeric errors only;
no element sets). Needs SPACETRACK_USER/PASS, SWARM_TOKEN, COPERNICUS_USER/PASS.
"""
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
from observatory import truth as T                                       # noqa: E402
from observatory.drivers import parse_gfz                                # noqa: E402
from observatory.errmodel import ErrorModel                              # noqa: E402
from observatory.spacetrack import SpaceTrack                            # noqa: E402
from observatory.stormrule import ALT_BANDS, KP_STORM, StormRule         # noqa: E402

OUT = ROOT / "store" / "truth"
GFZ_ALL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
RULE_FIT_START = pd.Timestamp("2025-10-01")
WINDOWS = [  # (label, first element-set epoch, last epoch, kind)
    ("2024-05 G5 (Gannon)", "2024-05-06", "2024-05-14", "storm"),
    ("2024-10 G4", "2024-10-06", "2024-10-13", "storm"),
    ("2025-01 G4 (IV&V week)", "2024-12-30", "2025-01-06", "storm"),
    ("2025-03 quiet", "2025-03-03", "2025-03-10", "quiet"),
    ("2025-06 G4", "2025-05-30", "2025-06-05", "storm"),
    ("2025-08 quiet", "2025-08-04", "2025-08-11", "quiet"),
    ("2025-11 G4", "2025-11-09", "2025-11-15", "storm"),
    ("2026-02 quiet", "2026-02-02", "2026-02-09", "quiet"),
]
# periods of the held-out test (docs/predictor_holdout_plan.md), chosen from the observed Kp only
HOLDOUT_WINDOWS = [
    ("2026-03 G3", "2026-03-18", "2026-03-24", "storm"),
    ("2026-07 G3", "2026-07-01", "2026-07-07", "storm"),
    ("2026-08 G2", "2026-08-05", "2026-08-11", "storm"),
    ("2026-10 G3", "2026-10-07", "2026-10-13", "storm"),
    ("2026-06 quiet", "2026-06-17", "2026-06-23", "quiet"),
    ("2026-09 quiet", "2026-09-16", "2026-09-22", "quiet"),
]
LEAD_EDGES = [0, 0.5, 1, 2, 3, 5, 7.01]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def truth_for(norad, src, prod, start, end, cdse):
    if src == "vires":
        df = T.vires_positions(prod, start, end, os.environ["SWARM_TOKEN"])
    elif src == "cddis":
        from observatory import truth_extra as te
        df = te.get_truth(norad, pd.Timestamp(start), pd.Timestamp(end))
    elif src == "extra":                               # Copernicus precise orbits, retries and overlap handling
        from observatory import truth_extra as te
        df = te._load_cdse(f"{prod}_OPER_AUX_POEORB", norad, pd.Timestamp(start), pd.Timestamp(end))
        if len(df):
            sec = (df.t - df.t.iloc[0]).dt.total_seconds().round().astype(int)
            df = df[(sec % 30 == 0) & (df.t >= pd.Timestamp(start)) & (df.t <= pd.Timestamp(end))].reset_index(drop=True)
    else:
        df = T.sentinel1_poeorb(prod, start, end, cdse)
    return df


def proxy_errors(tles, truth_err):
    """'Next element set' proxy: element set k propagated to the epoch of a later set j (j - k <= 7 d)
    minus set j at its own epoch, beside the true error of set k at that time."""
    from sgp4.api import Satrec
    rows = []
    tl = tles.sort_values("epoch").reset_index(drop=True)
    sats = [Satrec.twoline2rv(a, b) for a, b in zip(tl.TLE_LINE1, tl.TLE_LINE2)]
    ep = np.array([s.jdsatepoch + s.jdsatepochF for s in sats])
    te = truth_err.set_index(["epoch_jd"]).sort_index()
    for k, sk in enumerate(sats):
        for j in range(k + 1, len(sats)):
            lead = ep[j] - ep[k]
            if lead > 7:
                break
            if lead < 0.02:
                continue
            e1, r1, v1 = sk.sgp4(np.floor(ep[j]), ep[j] - np.floor(ep[j]))
            e2, r2, v2 = sats[j].sgp4(np.floor(ep[j]), ep[j] - np.floor(ep[j]))
            if e1 or e2:
                continue
            r2, v2 = np.array(r2), np.array(v2)
            rh = r2 / np.linalg.norm(r2)
            nh = np.cross(r2, v2)
            nh /= np.linalg.norm(nh)
            th = np.cross(nh, rh)
            d = np.array(r1) - r2
            if ep[k] not in te.index:
                continue
            g = te.loc[[ep[k]]]
            i = np.argmin(np.abs(g.jd.to_numpy() - ep[j]))
            if abs(g.jd.iloc[i] - ep[j]) * 1440 > 6:
                continue
            rows.append(dict(norad=int(tl.norad.iloc[k]), lead_days=lead, pR=d @ rh, pT=d @ th, pN=d @ nh,
                             tR=g.dR.iloc[i], tT=g.dT.iloc[i], tN=g.dN.iloc[i]))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = SpaceTrack()
    cdse = T.cdse_token(os.environ["COPERNICUS_USER"], os.environ["COPERNICUS_PASS"])
    sats = dict(T.TRUTH_SATS)
    try:
        s1c = st.query(f"class/satcat/INTLDES/{T.SENTINEL_1C_INTLDES}/format/json")
        sats[int(s1c[0]["NORAD_CAT_ID"])] = ("Sentinel-1C", "cdse", "S1C")
    except Exception as ex:                                              # noqa: BLE001
        log("Sentinel-1C lookup failed:", ex)
    r = requests.get(GFZ_ALL, timeout=300)
    r.raise_for_status()
    kp = parse_gfz(r.text)[0].kp

    errs, proxies, sources = [], [], []
    for label, a, b, kind in WINDOWS:
        t0, t1 = pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta("1D")
        tles = st.gp_history(sorted(sats), f"{t0:%Y-%m-%d}", f"{t1:%Y-%m-%d}",
                             predicates="NORAD_CAT_ID,EPOCH,TLE_LINE1,TLE_LINE2")
        log(label, "element sets:", len(tles))
        for norad, (name, src, prod) in sats.items():
            g = tles[tles.norad == norad] if len(tles) else tles
            if g.empty:
                sources.append(dict(window=label, sat=name, status="no element sets"))
                continue
            if prod == "S1C" and t0 < pd.Timestamp("2024-12-10"):
                continue
            try:
                df = truth_for(norad, src, prod, t0 - pd.Timedelta("1h"), t1 + pd.Timedelta("7D"), cdse)
            except Exception as ex:                                      # noqa: BLE001
                sources.append(dict(window=label, sat=name, status=f"truth failed: {str(ex)[:160]}"))
                log(label, name, "truth failed:", ex)
                continue
            if len(df) < 100:
                sources.append(dict(window=label, sat=name, status=f"truth has {len(df)} points"))
                continue
            tr = T.truth_teme(df)
            e = T.prediction_errors(g, tr, max_lead_days=7.0, step_min=30)
            if e.empty:
                continue
            e["sat"], e["window"], e["kind"] = name, label, kind
            errs.append(e)
            p = proxy_errors(g, e)
            if len(p):
                p["sat"], p["window"], p["kind"] = name, label, kind
                proxies.append(p)
            sources.append(dict(window=label, sat=name, status="ok", truth_points=len(df), element_sets=len(g),
                                samples=len(e), truth_span=[str(df.t.iloc[0]), str(df.t.iloc[-1])]))
            log(label, name, "samples", len(e))
    st.close()
    if not errs:
        raise SystemExit("no truth comparisons could be made")
    E = pd.concat(errs, ignore_index=True)
    P = pd.concat(proxies, ignore_index=True) if proxies else pd.DataFrame()

    em = ErrorModel.load()
    rule = StormRule.from_json((ROOT / "store" / "storm" / "storm_rule.json").read_text())
    E["kp_max"] = T.kp_max_between(kp, E.epoch_jd.to_numpy(), E.jd.to_numpy())
    base = em.sigmas_vec(E.alt_km.to_numpy(), E.lead_days.to_numpy(), "quiet")
    fac = np.array([rule.factor(k, a, l) for k, a, l in zip(E.kp_max, E.alt_km, E.lead_days)])
    sig = base * fac
    E["storm_crossed"] = E.kp_max >= KP_STORM - 1e-6
    E["epoch"] = pd.to_datetime(E.epoch_jd - 2440587.5, unit="D")
    E["in_rule_fit_period"] = E.epoch >= RULE_FIT_START
    E["alt_band"] = pd.cut(E.alt_km, [a for a, _ in ALT_BANDS] + [ALT_BANDS[-1][1]],
                           labels=[f"{a}-{b} km" for a, b in ALT_BANDS])
    E["lead_bin"] = pd.cut(E.lead_days, LEAD_EDGES, labels=[f"{a}-{b:g} d" for a, b in zip(LEAD_EDGES[:-1], LEAD_EDGES[1:])])

    def cov(mask=None, by=None, s=sig):
        m = np.ones(len(E), bool) if mask is None else mask.to_numpy()
        if by is None:
            x = E[m].assign(_all="all")
            return T.coverage_table(x, s[m], ["_all"]).drop(columns="_all").to_dict("records")[0]
        return T.coverage_table(E[m], s[m], by).to_dict("records")

    oos = ~E.in_rule_fit_period
    res = dict(
        description=("Share of TRUE prediction errors (element set vs precise orbit) inside the daily system's 90% "
                     "bounds (stratified error model x storm rule). Target 0.90 in every row."),
        windows=[dict(label=w[0], epochs=[w[1], w[2]], kind=w[3]) for w in WINDOWS],
        sources=sources, samples=int(len(E)), element_sets=int(E.epoch_jd.nunique()),
        coverage_all=cov(), coverage_without_storm_rule=cov(s=base),
        coverage_out_of_rule_fit_period=cov(oos),
        coverage_storm_crossed_out_of_fit=cov(oos & E.storm_crossed),
        coverage_storm_crossed_without_rule_out_of_fit=cov(oos & E.storm_crossed, s=base),
        coverage_quiet=cov(~E.storm_crossed),
        by_satellite=cov(by=["sat"]), by_alt_band=cov(by=["alt_band"]), by_lead=cov(by=["lead_bin"]),
        by_window=cov(by=["window"]),
        median_abs_error_km=E.groupby("lead_bin", observed=True)[["dR", "dT", "dN"]].agg(lambda x: float(np.median(np.abs(x))))
                            .round(4).reset_index().to_dict("records"),
    )
    if len(P):
        P["lead_bin"] = pd.cut(P.lead_days, LEAD_EDGES, labels=[f"{a}-{b:g} d" for a, b in zip(LEAD_EDGES[:-1], LEAD_EDGES[1:])])
        q = P.groupby("lead_bin", observed=True).apply(lambda g: pd.Series({
            "n": len(g), **{f"{c}_q90_proxy_over_true": float(np.quantile(np.abs(g[f"p{c}"]), .9) / max(1e-9, np.quantile(np.abs(g[f"t{c}"]), .9)))
                            for c in "RTN"}}), include_groups=False)
        res["proxy_vs_truth"] = dict(
            note="90th percentile of |next-element-set difference| divided by that of |true error|, same element sets and times. "
                 "Above 1: the proxy overstates error; below 1: it understates it.",
            by_lead=q.round(3).reset_index().to_dict("records"), pairs=int(len(P)))
    (OUT / "truth_validation.json").write_text(json.dumps(res, indent=1, default=str))
    keep = ["sat", "window", "kind", "norad", "epoch_jd", "lead_days", "alt_km", "dR", "dT", "dN", "kp_max"]
    E[keep].astype({c: "float32" for c in ("lead_days", "alt_km", "dR", "dT", "dN", "kp_max")}) \
        .to_parquet(OUT / "truth_errors.parquet", index=False)
    if len(P):
        P.to_parquet(OUT / "proxy_pairs.parquet", index=False)
    log("done:", len(E), "samples;", json.dumps(res["coverage_all"]))


if __name__ == "__main__":
    main()
