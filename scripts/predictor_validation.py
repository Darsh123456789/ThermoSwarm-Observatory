"""Score the ThermoSwarm Predictor against precise orbits, beside SGP4.

For every element set of the truth satellites inside each window, the Predictor fits the satellite's
orbit and drag coefficient to the element sets of the previous SPAN days (only what was public at that
moment) and predicts 7 days ahead. SGP4 from the same latest element set is the baseline. Both are
compared with the precise orbit in TEME, in radial / along-track / cross-track components.

Variants
  sgp4          the standard: SGP4 from the latest element set
  pred_obs      Predictor, NRLMSIS 2.1 with the space weather that actually happened (hindcast:
                the best a perfect space-weather forecast could do)
  pred_persist  Predictor, space weather held at its value at prediction time (no forecast; honest)
  pred_ml       Predictor with the AI density correction (median), persistence drivers   [if a model exists]
  pred_fcst     Predictor with the AI density and the NOAA SWPC 3-day Kp forecast as issued at the time
                (ONLY_FCST=1 computes just this variant and SGP4)

Input: $DATA (the release 'predictor-data'). Output: $OUT/predictor_errors.parquet and
$OUT/predictor_validation.json.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import predictor as P                                   # noqa: E402
from observatory.drivers import Drivers, parse_gfz                       # noqa: E402

SPAN = float(os.environ.get("SPAN_DAYS", "3"))
STEP_MIN = 30
PHYSCOV = os.environ.get("PHYSCOV", "1") == "1"
ONLY_FCST = os.environ.get("ONLY_FCST", "0") == "1"      # SGP4 + Predictor with the SWPC forecast as issued
CAL = os.environ.get("FCST_CAL", "0") == "1"           # bias-corrected forecast + forecast-uncertainty term
KPML = os.environ.get("KPML", "0") in ("1", "pure")    # ThermoSwarm Kp forecaster (trained before 2022)
KPML_PURE = os.environ.get("KPML", "0") == "pure"       # ThermoSwarm for all 3 days, no NOAA input
VNAME = ("pred_kpmlp" if KPML_PURE else "pred_kpml") if KPML else ("pred_fcst2" if CAL else "pred_fcst")
SUFFIX = (("_kpmlp" if KPML_PURE else "_kpml") if KPML else ("_fcst2" if CAL else "_fcst")) if ONLY_FCST else ""
SUFFIX += "" if P.FIT_MODE == "operational" else f"_{P.FIT_MODE}"
_KP = {}


def kpml_table(jd0, drv):
    """The ThermoSwarm Kp forecast as it would have been issued at jd0, in the NOAA table layout."""
    from observatory import kpml
    if not _KP:
        O = pd.read_parquet(ROOT / "store" / "drivers" / "omni_hourly.parquet").set_index("t")
        _KP["H"] = kpml.omni_features(O)
        _KP["m"] = kpml.KpForecaster.load(ROOT / "models" / "kp" / "A_2021")
        D = None
        f = ROOT / "store" / "drivers" / "donki_enlil.csv"
        if f.exists():
            D = pd.read_csv(f)
            for c in ("completed", "arrival"):
                D[c] = pd.to_datetime(D[c].astype(str).str.replace("Z", ""), errors="coerce")
            D = D.dropna(subset=["completed", "arrival"])
        _KP["D"] = D
    t = pd.Timestamp((jd0 - 2440587.5) * 86400, unit="s")
    issue = t.floor("3h")
    kp = drv.three.kp[drv.three.index < issue]
    X = kpml.build([issue], kp, drv.daily.f107, _KP["H"], _KP["D"], None, with_target=False)
    Pq = _KP["m"].predict(X)
    tab = pd.DataFrame(dict(issued=issue, valid=X.valid, kp_pred=Pq.q50.to_numpy().astype(float)))
    # hybrid: ThermoSwarm for the first 24 h (where it beats NOAA, storms included), NOAA's issued
    # forecast beyond (where NOAA's view of eruptions on the Sun wins)
    if FCST is not None and not KPML_PURE:
        f = FCST[(FCST.issued <= t) & (FCST.issued > t - pd.Timedelta("36h"))]
        if len(f):
            f = f[f.issued == f.issued.max()].drop_duplicates("valid").set_index("valid").kp_pred
            late = (tab.valid - issue) >= pd.Timedelta("24h")
            nv = f.reindex(tab.valid[late]).to_numpy()
            tab.loc[late, "kp_pred"] = np.where(np.isnan(nv), tab.loc[late, "kp_pred"], nv)
    return tab
_fc = ROOT / "store" / "drivers" / "swpc_kp_forecasts.csv"
FCST = pd.read_csv(_fc, parse_dates=["issued", "valid"]) if _fc.exists() else None
LEAD_EDGES = [0, 0.5, 1, 2, 3, 5, 7.01]
WINDOWS = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_drivers(data):
    three, daily = parse_gfz((Path(data) / "gfz_kp_ap_f107.txt").read_text())
    return Drivers(three, daily)


def truth_arrays(tr):
    t = pd.DatetimeIndex(tr.t)
    jd = t.to_julian_date().to_numpy()
    return jd, tr[["rx", "ry", "rz"]].to_numpy(float), tr[["vx", "vy", "vz"]].to_numpy(float)


def errors_at(jd_q, r_pred, jd_t, r_t, v_t):
    """RTN errors of predicted positions at jd_q (truth sampled at the same times)."""
    rh, th, nh = P.rtn(r_t, v_t)
    d = r_pred - r_t
    return (np.einsum("ij,ij->i", d, rh), np.einsum("ij,ij->i", d, th), np.einsum("ij,ij->i", d, nh))


def ml_multiplier(model, env, drivers):
    """AI density correction exp(median ln(rho/rho_MSIS)) along the environment grid."""
    from observatory.density_ml import features
    jd = env.jd0 + env.t / 86400.0
    t = pd.to_datetime((jd - 2440587.5) * 86400, unit="s")
    unix = (jd - 2440587.5) * 86400
    f107, f107a, aps = drivers(unix)
    three = drivers.three
    kp = three.kp.reindex(t.floor("3h"), method="ffill").to_numpy()
    kpmax = three.kp.rolling(8, min_periods=1).max().reindex(t.floor("3h"), method="ffill").to_numpy()
    ap24 = three.ap.rolling(8, min_periods=1).mean().reindex(t.floor("3h"), method="ffill").to_numpy()
    lst = (env.lon / 15.0 + ((jd - 0.5) % 1.0) * 24) % 24
    df = pd.DataFrame(dict(t=t, lat_gd=env.lat, alt_km=env.alt, lst_h=lst, f107=f107, f107a=f107a,
                           kp=kp, kp_max24=kpmax, ap24=ap24))
    med, lo, hi = model.predict(features(df, three))
    return np.exp(med), lo, hi


def run_one(args):
    """All element sets of one satellite in one window."""
    k, win, sat, tles, truth, data, ml_dir = args
    drv = load_drivers(data)
    model = None
    if ml_dir and Path(ml_dir).exists():
        from observatory.density_ml import DensityModel
        model = DensityModel.load(ml_dir)
    jd_t, r_t, v_t = truth_arrays(truth)
    a, b = pd.Timestamp(win[1]), pd.Timestamp(win[2]) + pd.Timedelta("1D")
    tl = tles.sort_values("epoch").reset_index(drop=True)
    from sgp4.api import Satrec
    rows = []
    every = int(os.environ.get("EVERY", "1"))
    cnt = -1
    for i, e in tl.iterrows():
        if not (a <= e.epoch < b):
            continue
        cnt += 1
        if cnt % every:
            continue
        hist = tl[(tl.epoch <= e.epoch) & (tl.epoch >= e.epoch - pd.Timedelta(days=SPAN))]
        if len(hist) < 3:
            continue
        lines = list(zip(hist.TLE_LINE1, hist.TLE_LINE2))
        s = Satrec.twoline2rv(e.TLE_LINE1, e.TLE_LINE2)
        jd0 = s.jdsatepoch + s.jdsatepochF
        m = (jd_t >= jd0) & (jd_t <= jd0 + 7.0)
        sel = np.where(m)[0]
        if len(sel) < 10:
            continue
        step = max(1, int(round(STEP_MIN * 60 / max(1.0, np.median(np.diff(jd_t[sel])) * 86400))))
        sel = sel[::step]
        jq = jd_t[sel]
        out = dict(sgp4=None)
        unc = None
        err, rp, _ = s.sgp4_array(np.floor(jq), jq - np.floor(jq))
        rp[err != 0] = np.nan
        out["sgp4"] = rp
        try:
            if ONLY_FCST:
                fit_info = {}
                if FCST is not None and model is not None:
                    if KPML:
                        drf = P.drivers_forecast(drv, jd0, kpml_table(jd0, drv))
                    elif CAL:
                        # forecast bias and uncertainty learned from forecasts outside this period
                        tab = P.kp_forecast_errors(FCST, drv.three, exclude=(pd.Timestamp(win[1]) - pd.Timedelta("10D"),
                                                                             pd.Timestamp(win[2]) + pd.Timedelta("10D")))
                        drf = P.drivers_forecast_calibrated(drv, jd0, FCST, tab)
                    else:
                        drf = P.drivers_forecast(drv, jd0, FCST)

                    def fnf(env, model=model, dr=drf):
                        m_, lo_, hi_ = ml_multiplier(model, env, dr)
                        return m_, (hi_ - lo_) / (2 * 1.6448536)
                    ff = P.fit_orbit(lines, drf, span_days=SPAN, horizon_days=7.05, mult_fn=fnf, **P.fit_settings())
                    tt, st = ff.predict((jq[-1] - jd0) * 86400 + 120, mult=ff.extra[0][None])
                    out[VNAME] = P.hermite(tt, st, (jq - jd0) * 86400)[:, 0]
                    fit_info = dict(B=ff.B, rms=ff.rms, n_obs=ff.n_obs, n_sets=ff.n_sets)
                    if PHYSCOV:
                        from observatory.physcov import uncertainty
                        sig = ff.extra[1]
                        if CAL:
                            ref = Satrec.twoline2rv(e.TLE_LINE1, e.TLE_LINE2)
                            sig = np.hypot(sig, P.storm_sigma_ln(ff.env, drf, ref))
                        unc = uncertainty(ff, (jq - jd0) * 86400, sigma_ln=sig, mult_nominal=ff.extra[0], n_ens=16)
                raise StopIteration
            for name, dr in (("pred_obs", drv), ("pred_persist", P.drivers_persistence(drv, jd0))):
                fit = P.fit_orbit(lines, dr, span_days=SPAN, horizon_days=7.05, **P.fit_settings())
                tt, st = fit.predict((jq[-1] - jd0) * 86400 + 120)
                out[name] = P.hermite(tt, st, (jq - jd0) * 86400)[:, 0]
                if name == "pred_obs":
                    fit_info = dict(B=fit.B, rms=fit.rms, n_obs=fit.n_obs, n_sets=fit.n_sets)
                if name == "pred_persist":
                    final_fit, mult, sig_ln = fit, None, None
                    if model is not None:
                        def fn(env, model=model, dr=dr):
                            m_, lo_, hi_ = ml_multiplier(model, env, dr)
                            return m_, (hi_ - lo_) / (2 * 1.6448536)
                        fit_ml = P.fit_orbit(lines, dr, span_days=SPAN, horizon_days=7.05, mult_fn=fn, **P.fit_settings())
                        mult, sig_ln = fit_ml.extra
                        tt, st = fit_ml.predict((jq[-1] - jd0) * 86400 + 120, mult=mult[None])
                        out["pred_ml"] = P.hermite(tt, st, (jq - jd0) * 86400)[:, 0]
                        final_fit = fit_ml
                    if PHYSCOV:
                        from observatory.physcov import uncertainty
                        u = uncertainty(final_fit, (jq - jd0) * 86400, sigma_ln=sig_ln,
                                        mult_nominal=None if mult is None else mult, n_ens=16)
                        unc = u
        except StopIteration:
            pass
        except Exception as ex:                                          # noqa: BLE001
            log(sat, e.epoch, "fit failed:", str(ex)[:120])
            out, fit_info, unc = {"sgp4": rp}, {}, None      # keep SGP4's row: failures must be countable
        final_variant = VNAME if VNAME in out else ("pred_ml" if "pred_ml" in out else "pred_persist")
        for name, rp in out.items():
            dR, dT, dN = errors_at(jq, rp, jd_t[sel], r_t[sel], v_t[sel])
            d = pd.DataFrame(dict(sat=sat, window=win[0], kind=win[3], variant=name,
                                  epoch_jd=jd0, lead_days=jq - jd0, dR=dR, dT=dT, dN=dN,
                                  alt_km=np.linalg.norm(r_t[sel], axis=1) - P.RE, **fit_info))
            if unc is not None and name == final_variant:
                for c, comp in enumerate("RTN"):
                    d[f"s_od_{comp}"] = unc["od"][:, c]
                    d[f"s_rho_{comp}"] = unc["density"][:, c]
            rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarise(E):
    E = E.dropna(subset=["dT"])
    E["lead_bin"] = pd.cut(E.lead_days, LEAD_EDGES, labels=[f"{a}-{b:g} d" for a, b in zip(LEAD_EDGES[:-1], LEAD_EDGES[1:])])
    E["pos3d"] = np.sqrt(E.dR ** 2 + E.dT ** 2 + E.dN ** 2)

    def tab(g):
        return pd.Series(dict(n=len(g), med_3d_km=g.pos3d.median(), p90_3d_km=g.pos3d.quantile(0.9),
                              med_absT_km=g.dT.abs().median(), med_absR_km=g.dR.abs().median(),
                              med_absN_km=g.dN.abs().median()))

    out = dict(variants=sorted(E.variant.unique()), samples=int(len(E)), element_sets=int(E.epoch_jd.nunique()))
    out["by_lead"] = E.groupby(["variant", "lead_bin"], observed=True).apply(tab, include_groups=False).round(4).reset_index().to_dict("records")
    out["by_window"] = E.groupby(["variant", "window"], observed=True).apply(tab, include_groups=False).round(4).reset_index().to_dict("records")
    out["by_satellite"] = E.groupby(["variant", "sat"], observed=True).apply(tab, include_groups=False).round(4).reset_index().to_dict("records")
    out["by_kind"] = E.groupby(["variant", "kind"], observed=True).apply(tab, include_groups=False).round(4).reset_index().to_dict("records")
    # paired comparison with SGP4 at the same element set and time
    piv = E.pivot_table(index=["sat", "epoch_jd", "lead_days"], columns="variant", values="pos3d")
    if "sgp4" in piv:
        pc = {}
        for v in piv.columns:
            if v == "sgp4":
                continue
            ok = piv[[v, "sgp4"]].dropna()
            pc[v] = dict(n=int(len(ok)), share_better_than_sgp4=float((ok[v] < ok.sgp4).mean()),
                         median_ratio_to_sgp4=float((ok[v] / ok.sgp4).median()))
        out["paired_vs_sgp4"] = pc
    return out


def main():
    global WINDOWS
    data = os.environ.get("DATA", "/tmp/predictor_data")
    out = Path(os.environ.get("OUT", ROOT / "store" / "predictor"))
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "scripts"))
    from truth_validation import HOLDOUT_WINDOWS, WINDOWS as W
    WINDOWS = W + HOLDOUT_WINDOWS if os.environ.get("HOLDOUT", "0") in ("1", "2") else W
    ml_dir = os.environ.get("ML_MODEL", str(ROOT / "models" / "density"))
    only = os.environ.get("ONLY_WINDOWS")
    jobs = []
    for k in range(len(WINDOWS)):
        if only and str(k) not in only.split(","):
            continue
        tp, rp = Path(data) / f"w{k}_tles.parquet", Path(data) / f"w{k}_truth.parquet"
        if not (tp.exists() and rp.exists()):
            continue
        tles, truth = pd.read_parquet(tp), pd.read_parquet(rp)
        tles["epoch"] = pd.to_datetime(tles.epoch)
        for norad, g in truth.groupby("norad"):
            tl = tles[tles.norad == norad]
            if len(tl) >= 3:
                jobs.append((k, WINDOWS[k], g.sat.iloc[0], tl, g.reset_index(drop=True), data, ml_dir))
    log("jobs", len(jobs))
    if os.environ.get("MERGE_ONLY") == "1":
        E = pd.concat([pd.read_parquet(f) for f in sorted(Path(os.environ["PARTS"]).glob("**/part_*.parquet"))],
                      ignore_index=True)
    else:
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count() or 2))) as ex:
            parts = [p for p in ex.map(run_one, jobs) if len(p)]
        E = pd.concat(parts, ignore_index=True)
        if os.environ.get("PART_NAME"):
            E.to_parquet(out / f"part_{os.environ['PART_NAME']}.parquet", index=False)
            log("part written", len(E))
            return 0
    E.astype({c: "float32" for c in ("lead_days", "dR", "dT", "dN", "alt_km")}).to_parquet(out / f"predictor_errors{SUFFIX}.parquet", index=False)
    res = summarise(E)
    res["span_days"] = SPAN
    (out / f"predictor_validation{SUFFIX}.json").write_text(json.dumps(res, indent=1, default=float))
    log(json.dumps(res.get("paired_vs_sgp4", {}), indent=1))


if __name__ == "__main__":
    sys.exit(main())
