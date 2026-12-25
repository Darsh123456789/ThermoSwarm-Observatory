"""Daily physics layer: Predictor fits, physics-based collision risk and the course-deviation monitor.

For the objects in today's riskiest close approaches (and a watch list), every run:

1. fits each object's orbit and drag coefficient to its element sets of the last 3 days, with the AI
   density correction along its path and the day's space weather;
2. computes its physics-based position uncertainty at each of its approach times (orbit fit + an
   ensemble of plausible atmospheres from the AI model's intervals + the calibrated model-error
   term, store/predictor/floor.json) and recomputes the collision probability with it (pc_phys);
3. stores the fits (.cache/predictor_fits/<day>.parquet, private) so that tomorrow's run can test
   whether each object stayed on its predicted course, and runs that test on yesterday's fits:
   deviations get a cause (atmosphere, impulse, drag change, operator-plan departure, unexplained).
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import config as C
from . import predictor as P

FITS = C.CACHE / "predictor_fits"          # Actions cache, never committed (derived from Space-Track sets)
_FCST = None            # SWPC Kp forecasts (archive + live), loaded once per run in physics_layer
MAX_OBJECTS = int(os.environ.get("PHYS_MAX_OBJECTS", "120"))
BUDGET_S = float(os.environ.get("PHYS_BUDGET_S", "1800"))       # wall-clock budget for each of the two stages
SPAN_D = 3.0
HORIZON_D = 3.3


def _drivers():
    from .drivers import Drivers
    three = pd.read_csv(C.STORE / "drivers_3h.csv", index_col=0, parse_dates=True)
    daily = pd.read_csv(C.STORE / "drivers_daily.csv", index_col=0, parse_dates=True)
    if "f107a" in daily:
        daily["f107a"] = daily.f107a.fillna(daily.f107.rolling(81, min_periods=1, center=True).mean())
    return Drivers(three, daily)


def _model():
    from .density_ml import DensityModel
    d = C.ROOT / "models" / "density"
    return DensityModel.load(d) if (d / "meta.json").exists() else None


def _floor():
    from .physcov import Floor
    f = P.fit_file("floor")
    return Floor.from_json(f.read_text()) if f.exists() else Floor()


def _ml_mult(model, env, drivers):
    from .density_ml import features
    jd = env.jd0 + env.t / 86400.0
    t = pd.to_datetime((jd - 2440587.5) * 86400, unit="s")
    f107, f107a, _ = drivers((jd - 2440587.5) * 86400)
    th = drivers.three
    idx = t.floor("3h")
    df = pd.DataFrame(dict(t=t, lat_gd=env.lat, alt_km=env.alt, lst_h=(env.lon / 15.0 + ((jd - 0.5) % 1.0) * 24) % 24,
                           f107=f107, f107a=f107a,
                           kp=th.kp.reindex(idx, method="ffill").to_numpy(),
                           kp_max24=th.kp.rolling(8, min_periods=1).max().reindex(idx, method="ffill").to_numpy(),
                           ap24=th.ap.rolling(8, min_periods=1).mean().reindex(idx, method="ffill").to_numpy()))
    med, lo, hi = model.predict(features(df, th))
    return np.exp(med), (hi - lo) / (2 * 1.6448536)


def _init_worker(fc):
    global _FCST
    _FCST = fc


def fit_object(args):
    """Fit one object and return its record and its physics sigmas at the requested times."""
    norad, lines, jd_now, t_query_jd = args[:4]
    import time
    if len(args) > 4 and time.time() > args[4]:
        return dict(norad=norad, error="skipped: time budget"), None
    from .physcov import uncertainty
    drv = P.drivers_forecast(_drivers(), jd_now, _FCST) if _FCST is not None and len(_FCST) else P.drivers_persistence(_drivers(), jd_now)
    model = _model()
    floor = _floor()
    bp, bs = None, None      # P.b_prior (DISCOS) has not been validated: predictor_validation.py runs without it
    try:
        fn = (lambda env: _ml_mult(model, env, drv)) if model is not None else None
        fit = P.fit_orbit(lines, drv, span_days=SPAN_D, horizon_days=HORIZON_D, B_prior=bp,
                          B_prior_sig=bs or 1.0, mult_fn=fn, **P.fit_settings())
        mult, sig = (fit.extra if fit.extra is not None else (None, None))
    except Exception as ex:                                              # noqa: BLE001
        return dict(norad=norad, error=str(ex)[:160]), None
    tq = (np.asarray(t_query_jd, float) - fit.jd0) * 86400.0
    keep = (tq > 0) & (tq < (HORIZON_D - 0.05) * 86400)
    sig_q = np.full((len(tq), 3), np.nan)
    pos_q = np.full((len(tq), 3), np.nan)
    if keep.any():
        order = np.argsort(tq[keep])
        u = uncertainty(fit, tq[keep][order], sigma_ln=sig, mult_nominal=mult, n_ens=16)      # as validated
        s = floor.sigma(u["total_no_floor"], tq[keep][order] / 86400.0)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        sig_q[keep] = s[inv]
        pos_q[keep] = u["nominal"][inv]
    rec = dict(norad=int(norad), jd_now=float(jd_now), jd0=float(fit.jd0), B=float(fit.B), rms=float(fit.rms), n_sets=int(fit.n_sets),
               y0=[float(x) for x in fit.y0], cov=[float(x) for x in np.ravel(fit.cov)],
               ml=model is not None, b_prior=bp)
    return rec, (sig_q, pos_q, tq / 86400.0)


WATCH_N = int(os.environ.get("PHYS_WATCH_N", "300"))


def watch_list(n=WATCH_N, seed=20261220):
    """A fixed random sample of operator satellites (Starlink, OneWeb) whose own published orbits give
    true manoeuvres, to score the course-deviation monitor on real events."""
    f = C.STORE / "operators" / "plan_offsets.parquet"
    if not f.exists() or n <= 0:
        return []
    d = pd.read_parquet(f, columns=["file", "norad"]).drop_duplicates("norad")
    d = d[d.file.isin(["starlink", "oneweb"])].sort_values("norad")
    if not len(d):
        return []
    rng = np.random.default_rng(seed)
    k = min(n, len(d))
    return sorted(int(x) for x in rng.choice(d.norad.to_numpy(), k, replace=False))


SETS = C.CACHE / "predictor_sets.parquet"       # Actions cache, never committed


def with_stored_sets(hist, ids=None):
    """The daily catalogue's sets plus every set downloaded for the fitted objects."""
    cols = ["norad", "jd", "l1", "l2"]
    h = hist[cols] if ids is None else hist[hist.norad.isin(ids)][cols]
    if not SETS.exists():
        return h
    g = pd.read_parquet(SETS, columns=cols).dropna()
    out = pd.concat([h, g if ids is None else g[g.norad.isin(ids)]], ignore_index=True)
    return out[~out.assign(jd=out.jd.round(6)).duplicated(["norad", "jd"])].reset_index(drop=True)


def recent_sets(hist, ids, now):
    """Every element set of the last days for the objects to be fitted, as in the validation: the daily
    catalogue only adds the newest set of each run (about one a day).

    Space-Track asks that each historical set is downloaded once and kept. So the request is by creation
    date, from the moment of the last request for that object, and the replies are stored. Without
    credentials: what is already here."""
    ids, now = sorted(int(i) for i in ids), pd.Timestamp(now)
    if os.environ.get("SPACETRACK_USER") and os.environ.get("SPACETRACK_PASS") and ids:
        from .spacetrack import SpaceTrack
        old = pd.read_parquet(SETS) if SETS.exists() else pd.DataFrame(columns=["norad", "jd", "l1", "l2", "asked"])
        oldest = now - pd.Timedelta(days=SPAN_D + 1)
        asked = pd.to_datetime(old.groupby("norad").asked.max()).to_dict()
        since = {i: max(pd.Timestamp(asked.get(i, oldest)), oldest).floor("s") for i in ids}
        end = now.floor("s")
        st, parts = SpaceTrack(), [old]
        try:
            for t0 in sorted(set(since.values())):
                group = [i for i in ids if since[i] == t0 and t0 < end]
                for k in range(0, len(group), 200):
                    part = group[k:k + 200]
                    rows = st.query(f"class/gp_history/NORAD_CAT_ID/{','.join(map(str, part))}/CREATION_DATE/"
                                    f"{t0:%Y-%m-%dT%H:%M:%S}--{end:%Y-%m-%dT%H:%M:%S}/predicates/NORAD_CAT_ID,EPOCH,TLE_LINE1,"
                                    "TLE_LINE2/orderby/NORAD_CAT_ID,EPOCH/format/json")
                    parts.append(pd.DataFrame(dict(
                        norad=[int(r["NORAD_CAT_ID"]) for r in rows], jd=[pd.Timestamp(r["EPOCH"]).to_julian_date() for r in rows],
                        l1=[r["TLE_LINE1"] for r in rows], l2=[r["TLE_LINE2"] for r in rows], asked=end)))
                    parts.append(pd.DataFrame(dict(norad=part, jd=np.nan, l1=None, l2=None, asked=end)))   # asked, also if empty
        finally:
            st.close()
            new = pd.concat([p for p in parts if len(p)] or [old], ignore_index=True)
            new = new[pd.to_datetime(new.asked) > now - pd.Timedelta(days=10)]
            SETS.parent.mkdir(parents=True, exist_ok=True)
            new.to_parquet(SETS, index=False)
    return with_stored_sets(hist, ids)


def physics_layer(ev, hist, now, n_jobs=None, max_objects=MAX_OBJECTS):
    """Physics-based Pc for the riskiest events. Returns (events with new columns, fits DataFrame, log)."""
    from .collision import Conjunction
    from .screening import hbr_m
    from .swpc import forecasts
    global _FCST
    _FCST = forecasts()
    log = {"swpc_forecast_latest_issue": str(_FCST.issued.max()) if len(_FCST) else None}
    if ev is None or not len(ev):
        return ev, pd.DataFrame(), log
    jd_now = pd.Timestamp(now).to_julian_date()
    rank = ev.sort_values("pc_max", ascending=False)
    objs = []
    for e in rank.itertuples():
        for n in (int(e.i), int(e.j)):
            if n not in objs:
                objs.append(n)
        if len(objs) >= max_objects:
            break
    sel = ev[ev.i.isin(objs) & ev.j.isin(objs)].copy()
    watch = watch_list()
    objs_all = objs + [n for n in watch if n not in objs]
    tca_jd = pd.to_datetime(sel.tca).map(lambda t: t.to_julian_date()).to_numpy()
    all_sets = False
    try:
        hist = recent_sets(hist, objs_all, now)
        all_sets = SETS.exists()
    except Exception as ex:                                              # noqa: BLE001
        log["element_sets_error"] = f"{type(ex).__name__}: {ex}"[:200]
    h = hist[hist.norad.isin(objs_all) & (hist.jd >= jd_now - SPAN_D - 0.5) & (hist.jd <= jd_now + 0.01)]
    jobs = []
    for n, g in h.groupby("norad"):
        g = g.sort_values("jd")
        if len(g) < 3:                                                    # as in the validation
            continue
        lines = list(zip(g.l1, g.l2))
        tq = np.r_[tca_jd[sel.i.to_numpy() == n], tca_jd[sel.j.to_numpy() == n]]
        jobs.append((int(n), lines, jd_now, tq))
    jobs.sort(key=lambda j: j[0] not in set(objs))          # conjunction objects before the watch list
    import time
    from concurrent.futures import wait, FIRST_COMPLETED
    t_end = time.time() + BUDGET_S
    done_pairs = []
    # 'spawn', not fork: the parent may already run OpenMP threads (xgboost), and a forked child that
    # uses OpenMP again can deadlock
    import multiprocessing as mp
    ex = ProcessPoolExecutor(n_jobs or max(1, min(4, os.cpu_count() or 1)), mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(_FCST,))
    futs = {ex.submit(fit_object, j + (t_end - 60,)): j for j in jobs}
    pending = set(futs)
    while pending and time.time() < t_end:
        done, pending = wait(pending, timeout=max(1.0, t_end - time.time()), return_when=FIRST_COMPLETED)
        for f in done:
            try:
                done_pairs.append((futs[f], f.result()))
            except Exception as e_:                                      # noqa: BLE001
                done_pairs.append((futs[f], (dict(norad=futs[f][0], error=str(e_)[:160]), None)))
    for f in pending:
        f.cancel()
    ex.shutdown(wait=False, cancel_futures=True)
    log["skipped_for_time"] = len(pending)
    recs, sig = [], {}
    for (n, _, _, tq), (rec, res) in done_pairs:
        recs.append(rec)
        if res is not None:
            sig[n] = (tq, res[0], res[1], res[2])
    fits = pd.DataFrame(recs)
    if len(fits):
        fits["all_sets"] = all_sets
        fits["watch"] = fits.norad.isin(set(watch) - set(objs))
    n_err = int(fits["error"].notna().sum()) if "error" in fits else 0
    log["median_element_sets"] = float(fits.n_sets.median()) if "n_sets" in fits else None      # validation: 10
    log.update(objects=len(jobs), fitted=len(fits) - n_err, failed=n_err)

    def lookup(n, t):
        if n not in sig:
            return None, None, None
        tq, s, p, lead = sig[n]
        k = int(np.argmin(np.abs(tq - t)))
        return (s[k], p[k], lead[k]) if abs(tq[k] - t) < 1e-6 and np.isfinite(s[k]).all() else (None, None, None)

    from .blend import Blend
    bfile = P.fit_file("blend")
    blend = Blend.from_json(bfile.read_text()) if bfile.exists() else Blend([1.0] * 9)
    pc_phys, sT1, sT2, miss_pred = [], [], [], []
    n_rejected = 0
    for e, t in zip(sel.itertuples(), tca_jd):
        s1, p1, l1 = lookup(int(e.i), t)
        s2, p2, l2 = lookup(int(e.j), t)
        if s1 is None or s2 is None:
            pc_phys.append(np.nan), sT1.append(np.nan), sT2.append(np.nan), miss_pred.append(np.nan)
            continue
        c1 = np.diag((s1 * 1e3) ** 2)
        c2 = np.diag((s2 * 1e3) ** 2)
        # final Predictor positions: lead-dependent blend of the numerical prediction with SGP4
        # a fit that disagrees wildly with the latest element set (new object, unmodelled manoeuvre,
        # too few sets) is not trusted: no physics Pc for this event
        if (np.linalg.norm(p1 - np.array(e.r1, float)) > 25.0 + 5 * s1[1]
                or np.linalg.norm(p2 - np.array(e.r2, float)) > 25.0 + 5 * s2[1]
                or max(s1[1], s2[1]) > 50.0):
            pc_phys.append(np.nan), sT1.append(float(s1[1])), sT2.append(float(s2[1])), miss_pred.append(np.nan)
            n_rejected += 1
            continue
        p1 = blend.combine(p1, np.array(e.r1, float), l1)
        p2 = blend.combine(p2, np.array(e.r2, float), l2)
        r1, v1, r2, v2 = (np.array(x, float) * 1e3 for x in (p1, e.v1, p2, e.v2))
        conj = Conjunction(r1, v1, c1, r2, v2, c2, hbr_m(e.rcs_i, e.rcs_j, e.i, e.j), lead_h=e.lead_h)
        pc_phys.append(float(conj.pc()))
        sT1.append(float(s1[1]))
        sT2.append(float(s2[1]))
        miss_pred.append(float(np.linalg.norm(p1 - p2)))
    sel["pc_phys"], sel["sigT_phys_i_km"], sel["sigT_phys_j_km"], sel["miss_predictor_km"] = pc_phys, sT1, sT2, miss_pred
    ev = ev.merge(sel[["i", "j", "tca", "pc_phys", "sigT_phys_i_km", "sigT_phys_j_km", "miss_predictor_km"]],
                  on=["i", "j", "tca"], how="left")
    log["events_with_pc_phys"] = int(np.isfinite(sel.pc_phys).sum())
    log["events_fit_rejected"] = n_rejected
    return ev, fits, log


def save_fits(fits, now):
    FITS.mkdir(parents=True, exist_ok=True)
    if len(fits):
        fits.to_parquet(FITS / f"{pd.Timestamp(now).date()}.parquet", index=False)
    for f in sorted(FITS.glob("*.parquet"))[:-14]:                    # keep two weeks
        f.unlink()


def deviation_monitor(hist, now, max_age_d=2.5):
    """Test yesterday's (or the latest earlier) fits against the element sets that arrived since."""
    from .deviation import attribute, deviation_test, residuals
    from .physcov import uncertainty
    files = sorted(f for f in FITS.glob("*.parquet") if f.stem < str(pd.Timestamp(now).date()))
    if not files:
        return [], dict(note="no earlier fits")
    prev = pd.read_parquet(files[-1])
    if "error" in prev:
        prev = prev[prev.error.isna()]
    global _FCST
    if _FCST is None:
        from .swpc import forecasts
        _FCST = forecasts()
    drv_full = _drivers()
    model = _model()
    floor = _floor()
    hist = with_stored_sets(hist)                # the fit's own newest set may only be there
    alerts, tested, outcomes = [], 0, []
    rows_band = []
    import time
    t_end = time.time() + BUDGET_S
    for r in prev.itertuples():
        if time.time() > t_end:
            break
        new = hist[(hist.norad == r.norad) & (hist.jd > r.jd0) & (hist.jd <= r.jd0 + max_age_d)]
        if not len(new):
            continue
        h = hist[(hist.norad == r.norad) & (hist.jd <= r.jd0 + 1e-6)].sort_values("jd")
        if not len(h):
            continue
        from sgp4.api import Satrec
        ref = Satrec.twoline2rv(h.l1.iloc[-1], h.l2.iloc[-1])
        known = float(getattr(r, "jd_now", r.jd0))                        # space weather known when the fit was made
        drv = P.drivers_forecast(drv_full, known, _FCST) if _FCST is not None and len(_FCST) else P.drivers_persistence(drv_full, known)
        env = P.Environment(r.jd0, -600, (max_age_d + 0.2) * 86400, ref, drv)
        mult, sig = (_ml_mult(model, env, drv) if (model is not None and r.ml) else (None, None))
        fit = P.OrbitFit(r.jd0, np.array(r.y0), r.B, np.array(r.cov).reshape(7, 7), r.rms, env, 0, r.n_sets, 0.0)
        tq = np.linspace(600, max_age_d * 86400, 25)
        u = uncertainty(fit, tq, sigma_ln=sig, mult_nominal=mult, n_ens=12)
        s = floor.sigma(u["total_no_floor"], tq / 86400)

        class _F:
            pass
        f2 = _F()
        f2.jd0, f2.env = fit.jd0, env
        f2.predict = lambda t_end, fit=fit, mult=mult: fit.predict(t_end, mult=None if mult is None else mult[None])
        res = residuals(f2, list(zip(new.l1, new.l2)),
                        lambda t, tq=tq, s=s: np.vstack([np.interp(t, tq, s[:, c]) for c in range(3)]).T)
        if not res:
            continue
        tested += 1
        v = deviation_test(res)
        alt = float(np.linalg.norm(r.y0[:3]) - P.RE)
        outcomes.append(dict(norad=int(r.norad), fit_jd0=float(r.jd0), test_day=str(pd.Timestamp(now).date()),
                             n_sets=v["n_sets"], deviated=bool(v["deviated"]), z_max=float(v.get("z_max", np.nan)),
                             first_dev_jd=float(v.get("first_epoch_jd", np.nan)), alt_km=alt,
                             watch=bool(getattr(r, "watch", False))))
        rows_band += [dict(norad=int(r.norad), alt_km=alt, lead_d=x["lead_d"], dT_km=float(x["d_rtn_km"][1])) for x in res]
        if v["deviated"]:
            alerts.append(dict(norad=int(r.norad), alt_km=round(alt, 1), **{k: v[k] for k in ("lead_d", "z_max", "chi2", "d_rtn_km")},
                               sigma_T_km=next(float(x["sigma_pred_km"][1]) for x in res if x["epoch_jd"] == v["first_epoch_jd"])))
    # attribute with the band's common along-track offset
    from .deviation import band_offset_at
    for a in alerts:
        bd, bm = band_offset_at(rows_band, a["alt_km"], a["lead_d"], a["norad"])
        a.update(attribute(dict(d_rtn_km=a["d_rtn_km"]), a["sigma_T_km"], bd, bm))
    if outcomes:                       # history for scoring against operator-reported manoeuvres
        hf = C.STORE / "predictor" / "deviation_tests.parquet"
        old = pd.read_parquet(hf) if hf.exists() else pd.DataFrame()
        if len(old):
            old = old[old.test_day != outcomes[0]["test_day"]]
        pd.concat([old, pd.DataFrame(outcomes)], ignore_index=True).to_parquet(hf, index=False)
    return alerts, dict(tested=tested, deviated=len(alerts), fits_from=files[-1].stem)
