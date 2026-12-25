"""ISS: NASA's prediction, SGP4 and the ThermoSwarm Predictor at equal lead times.

At the issue time of every archived NASA 15-day ephemeris, each method predicts the next 14 days from
what was public at that moment:

  nasa           the ephemeris itself (it knows the planned reboosts)
  sgp4           the latest element set created by then
  predictor      the operational Predictor: numerical orbit fitted to the element sets of the last 3 days,
                 AI density, NOAA Kp forecast as issued, blended with SGP4 (store/predictor/blend.json)
  predictor_raw  the same without the blend

All are compared at the same times with the same reference: the first REF_HOURS of LATER NASA issues.
Only times where every method has a position are used, so every row compares like with like.

HOW GOOD THE REFERENCE IS. It is NASA's own later prediction, less than a day old, not a measured
orbit. The output's "reference" block measures how far two consecutive issues disagree at the
handover. A method whose error is not clearly above that (flag "resolved") cannot be ranked. Errors
common to all NASA issues are invisible, and since the reference is NASA's, the comparison favours
"nasa", most of all in the first day or two. With one issue a day, lead times below about 0.9 days
cannot be scored. The blend was tuned to 7 days; beyond that its last weight is held.

Element sets, states and errors stay in store/jsc/cache/ (never committed). Written for the repository:
store/jsc/iss_validation.json, statistics only. Needs SPACETRACK_USER and SPACETRACK_PASS.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sgp4.api import Satrec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                      # noqa: E402
from observatory import ephem_archive as ea                              # noqa: E402
from observatory import jsc_ephem as je                                  # noqa: E402
from observatory import predict_daily as D                               # noqa: E402
from observatory import predictor as P                                   # noqa: E402
from observatory.blend import Blend                                      # noqa: E402

NORAD = 25544
MAX_ISSUES = int(os.environ.get("MAX_ISSUES", "60"))
OUT = C.STORE / "jsc" / "iss_validation.json"
SETS = je.DEFAULT_CACHE / "iss_gp.parquet"
ERRORS = je.DEFAULT_CACHE / "iss_validation_errors.parquet"
EDGES = [0, 0.25, 0.5, 1, 2, 3, 4, 5, 7, 10, 14]
METHODS = ["nasa", "sgp4", "predictor", "predictor_raw"]
SAME_OBJECT_KM = 100.0


def element_sets(first, st=None, path=SETS):
    """All ISS element sets from 5 days before `first` until now, cached; only new ones are requested."""
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    start = pd.Timestamp(first) - pd.Timedelta("5D")
    if len(old) and old.epoch.min() < start + pd.Timedelta("1D"):
        start = old.epoch.max() - pd.Timedelta("1D")             # overlap: sets can arrive late
    if st is None:
        from observatory.spacetrack import SpaceTrack
        st = SpaceTrack()
    new = st.gp_history([NORAD], f"{start:%Y-%m-%d}", f"{pd.Timestamp.now('UTC') + pd.Timedelta('2D'):%Y-%m-%d}",
                        predicates="NORAD_CAT_ID,EPOCH,CREATION_DATE,TLE_LINE1,TLE_LINE2")
    df = pd.concat([x for x in (old, new) if len(x)], ignore_index=True)
    # a set republished later keeps its first creation date: that is when it became public
    df = df.sort_values("created").drop_duplicates("TLE_LINE1").sort_values("epoch").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def kp_forecasts():
    """NOAA forecasts as issued: the archive, plus the NOAA column of our own forecast log (which has the
    NOAA values known at each run, so its issue time is an upper bound)."""
    parts = []
    f = C.STORE / "drivers" / "swpc_kp_forecasts.csv"
    if f.exists():
        parts.append(pd.read_csv(f, parse_dates=["issued", "valid"]))
    f = C.STORE / "drivers" / "kp_forecast_log.csv"
    if f.exists():
        d = pd.read_csv(f, parse_dates=["issue", "valid"]).dropna(subset=["noaa_kp"])
        parts.append(d.rename(columns=dict(issue="issued", noaa_kp="kp_pred"))[["issued", "valid", "kp_pred"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["issued", "valid", "kp_pred"])


def known_drivers(drv, now, fcst):
    """Space weather as known at `now` (naive UTC): finished 3-hour blocks, then forecast or persistence."""
    from observatory.drivers import Drivers
    past = Drivers(drv.three[drv.three.index + pd.Timedelta("3h") <= now], drv.daily)
    jd = now.to_julian_date()
    recent = len(fcst) and ((fcst.issued <= now) & (fcst.issued > now - pd.Timedelta("36h"))).any()
    return (P.drivers_forecast(past, jd, fcst), "forecast") if recent else (P.drivers_persistence(past, jd), "persistence")


def raised_before(sets, now):
    """True if the element sets of the fit span show a reboost: the median semi-major axis of three sets
    is more than 150 m (about 0.08 m/s) above, or 1 km below, that of the three sets before them. Drag
    only lowers it, by far less than 1 km between neighbours; single sets scatter by about 100 m."""
    s = sets[sets.epoch >= now - pd.Timedelta(days=D.SPAN_D + 0.5)]
    n = np.array([Satrec.twoline2rv(a, b).no_kozai for a, b in zip(s.TLE_LINE1, s.TLE_LINE2)]) / 60
    a = (P.MU / n ** 2) ** (1 / 3) * 1e3
    da = np.array([np.median(a[k:k + 3]) - np.median(a[max(0, k - 3):k]) for k in range(1, len(a))])
    return bool(((da > 150) | (da < -1000)).any())


def predict(sets, now, t, drv, fcst, model, blend):
    """TEME positions (n, 3) at times t (naive UTC) by sgp4, predictor and predictor_raw, from what was
    public at `now`. Returns (dict, info)."""
    known = sets[(sets.created <= now) & (sets.epoch <= now)].sort_values(["epoch", "created"])
    if not len(known):
        raise ValueError("no element set was public at the issue time")
    last = known.iloc[-1]
    sat = Satrec.twoline2rv(last.TLE_LINE1, last.TLE_LINE2)
    jd = pd.DatetimeIndex(t).to_julian_date().to_numpy()
    err, r, _ = sat.sgp4_array(np.floor(jd), jd - np.floor(jd))
    r[err != 0] = np.nan
    used = known[known.epoch >= last.epoch - pd.Timedelta(days=D.SPAN_D)]
    if len(used) < 3:                              # as in predict_daily and predictor_validation
        raise ValueError("fewer than three element sets in the fit span")
    d, source = known_drivers(drv, now, fcst)
    jd0 = sat.jdsatepoch + sat.jdsatepochF
    tq = (jd - jd0) * 86400
    fit = P.fit_orbit(list(zip(used.TLE_LINE1, used.TLE_LINE2)), d, span_days=D.SPAN_D,
                      horizon_days=tq.max() / 86400 + 0.1, **P.fit_settings(),
                      mult_fn=(lambda env: D._ml_mult(model, env, d)) if model is not None else None)
    tt, st = fit.predict(tq.max() + 120, mult=fit.extra[0][None] if fit.extra is not None else None)
    raw = P.hermite(tt, st, tq)[:, 0]
    info = dict(set_age_h=(now - last.epoch) / pd.Timedelta("1h"), n_sets=int(fit.n_sets), kp=source,
                burn_in_fit=raised_before(known, now))
    return dict(sgp4=r, predictor=blend.combine(raw, r, tq / 86400), predictor_raw=raw), info


def errors(iss, sets, drv, fcst, model, blend, log=print):
    """One row per issue, time and method: RTN error (km) against the later issues."""
    ref = ea.reference(iss, iss[0].issued, iss[-1].issued + pd.Timedelta(hours=ea.REF_HOURS))
    flown, rows = ea.reference_burns(iss, ref), []
    for k, i in enumerate(iss[:-1]):
        lead = (ref.t - i.issued) / pd.Timedelta("1D")
        R = ref[(ref.ref > k) & (lead > 0) & (lead <= ea.MAX_LEAD_D)].reset_index(drop=True)
        if not len(R):
            continue
        now, t = i.issued.tz_localize(None), R.t.dt.tz_localize(None)
        try:
            pos, info = predict(sets, now, t, drv, fcst, model, blend)
        except Exception as ex:                                          # noqa: BLE001
            log(i.issued, "skipped:", type(ex).__name__, str(ex)[:150])
            continue
        pos["nasa"] = je.interpolate(ea.load(i), R.t)[["x", "y", "z"]].to_numpy()
        apart = np.linalg.norm(pos["nasa"] - pos["sgp4"], axis=1)[:36]
        if not np.nanmedian(apart) < SAME_OBJECT_KM:             # the files name their object "8000", not ISS
            log(i.issued, f"skipped: NASA file and ISS element set are {np.nanmedian(apart):.0f} km apart")
            continue
        ok = np.all([np.isfinite(pos[m]).all(1) for m in METHODS], axis=0)
        plan = ea.burn_class(R.t, i.issued, ea.burns(i), flown)
        label = np.where((plan == "none") & info["burn_in_fit"], "burn before issue", plan)
        base = pd.DataFrame(dict(issued=i.issued, t=R.t, lead_d=(R.t - i.issued) / pd.Timedelta("1D"),
                                 ref_age_h=R.ref_age_h, burns=label, **info))[ok]
        for m in METHODS:
            d = ea.difference(pd.DataFrame(pos[m], columns=["x", "y", "z"]), R)[ok]
            rows.append(pd.concat([base, d], axis=1).assign(method=m))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summary(E, quality):
    """Statistics per burn class, method and lead-time bin, with the paired comparison and the flag
    `resolved`: the median error is more than 3 times the reference's own disagreement."""
    base = quality.get("distance_km", {}).get("median")
    table = ea.summarise(E, by=("burns", "method"), edges=EDGES)
    for r in table:
        r["resolved"] = None if base is None else bool(r["distance"]["median"] > 3 * base)
    W = E.assign(d=np.linalg.norm(E[ea.RTN], axis=1), lead_from_d=np.array(EDGES, float)[
        np.clip(np.digitize(E.lead_d, EDGES) - 1, 0, len(EDGES) - 2)])
    W = W.pivot_table(index=["burns", "lead_from_d", "issued", "t"], columns="method", values="d").reset_index()
    paired = []
    for (b, lo), g in W.groupby(["burns", "lead_from_d"]):
        m = g.groupby("issued")[METHODS].median()                # one vote per issue: its times are correlated
        paired.append(dict(burns=b, lead_from_d=lo, issues=len(m),
                           issues_predictor_beats_sgp4=int((m.predictor < m.sgp4).sum()),
                           issues_nasa_beats_predictor=int((m.nasa < m.predictor).sum())))
    return table, paired


def statement(quality):
    if "distance_km" not in quality:
        return ("The quality of the reference is UNKNOWN: there are no two consecutive issues to compare. "
                "It is NASA's own later prediction, not a measured orbit.")
    q = quality["distance_km"]
    return (f"The reference is NASA's own later prediction, not a measured orbit. At handover, {quality['age_h'][0]:.0f}-"
            f"{quality['age_h'][1]:.0f} h after issue, consecutive issues disagree by {q['median']:.3f} km (median) and "
            f"{q['p90']:.3f} km (90th percentile) over {quality['handovers']} handovers. Its absolute accuracy is not "
            "measured, and it favours the 'nasa' rows.")


def main():
    iss, bad = ea.readable(ea.issues())
    iss = iss[-MAX_ISSUES:]
    if bad:
        print("unreadable issues:", bad)
    if len(iss) < 2:
        print(f"{len(iss)} readable issue(s) archived; at least 2 are needed")
        return 0
    bf = P.fit_file("blend")
    E = errors(iss, element_sets(iss[0].issued.tz_localize(None)), D._drivers(), kp_forecasts(), D._model(),
               Blend.from_json(bf.read_text()))
    if not len(E):
        print("no issue could be scored")
        return 1
    ERRORS.parent.mkdir(parents=True, exist_ok=True)
    E.to_parquet(ERRORS, index=False)
    quality = ea.reference_quality(iss)
    table, paired = summary(E, quality)
    per = E.drop_duplicates("issued")
    res = dict(object="ISS (25544)", issues_archived=len(iss), issues_scored=int(E.issued.nunique()),
               first_issue=str(iss[0].issued), last_issue=str(iss[-1].issued), reference_hours=ea.REF_HOURS,
               reference=dict(statement=statement(quality), **quality),
               inputs=dict(kp_source=per.kp.value_counts().to_dict(), element_set_age_h_median=round(float(per.set_age_h.median()), 1),
                           density_model=D._model() is not None, drag_prior=False, fit=P.FIT_MODE),
               sign="prediction - reference; radial, along-track, cross-track; km",
               table=table, paired=paired)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(res["reference"]["statement"])
    for r in table:
        print(f"{r['burns']:18s} {r['lead_from_d']:5.2f}-{r['lead_to_d']:<5.2f} d {r['method']:14s} issues {r['issues']:3d}  "
              f"median {r['distance']['median']:8.3f} km  p90 {r['distance']['p90']:8.3f} km  resolved {r['resolved']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
