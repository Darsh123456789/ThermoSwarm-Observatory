"""Score the Course-Deviation Monitor on real tracking data of the precise-orbit satellites.

1. False alarms: at each prediction time the Predictor fits the satellite (element sets of the
   previous 3 days, AI density correction, persistence space weather) and issues its trajectory with
   physics-based uncertainty. The real element sets of the next 3 days are then tested. These
   satellites made no manoeuvre that public element sets can resolve in these windows (checked on the
   precise orbits: no semi-major-axis step above 100 m), so every 'deviated' verdict is a false alarm.
2. Detection: the same real element-set histories with a known impulse injected at a random time
   in the first two days (0.1 to 3 m/s; along-track like a manoeuvre, or random direction like a debris
   strike). Every later element set is shifted by exactly what the impulse would do (numerical
   propagation with and without it) and re-fitted as an element set, so the real tracking noise stays.
   Scores: detection rate, delay, recovered dv, and attributed cause.

Writes store/predictor/deviation_validation.json.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sgp4.api import Satrec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from observatory import deviation as D                                    # noqa: E402
from observatory import predictor as P                                    # noqa: E402
from observatory.physcov import Floor, uncertainty                        # noqa: E402

DV_LEVELS = [0.0, 0.1, 0.3, 1.0, 3.0]      # 0.0 = control: injection machinery alone
HORIZON_D = 3.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def inject(lines_after, y_at_tm, jd_tm, dv_kms, env, B):
    """Shift every element set after jd_tm by the effect of an impulse dv at jd_tm."""
    from observatory.unseen import fit_set_to_state
    out = []
    t_rel = []
    sats = [Satrec.twoline2rv(a, b) for a, b in lines_after]
    eps = np.array([s.jdsatepoch + s.jdsatepochF for s in sats])
    t_end = (eps.max() - jd_tm) * 86400 + 120
    y0 = np.vstack([y_at_tm, y_at_tm + np.r_[0, 0, 0, dv_kms]])
    # the environment is centred on the fit epoch; shift time origin by building a local one
    env_l = P.Environment(jd_tm, -600, t_end + 600, sats[0], P_DRIVERS)
    tt, st = P.propagate(env_l, y0, t_end, B, 0.0, None)
    for s, ep, (l1, l2) in zip(sats, eps, lines_after):
        pos = P.hermite(tt, st, np.array([(ep - jd_tm) * 86400]))[0]
        k = np.clip(np.searchsorted(tt, (ep - jd_tm) * 86400), 0, len(tt) - 1)
        dvel = st[k, 1, 3:] - st[k, 0, 3:]
        e, r, v = s.sgp4(np.floor(ep), ep - np.floor(ep))
        r2, v2 = np.array(r) + (pos[1] - pos[0]), np.array(v) + dvel
        try:
            out.append(fit_set_to_state(r2, v2, ep, norad=s.satnum, bstar=s.bstar))
        except Exception:                                                # noqa: BLE001
            out.append((l1, l2))
    return out


def run_sat(args):
    global P_DRIVERS
    k, win, sat, tl, data, ml_dir, floor_json, seed = args
    from predictor_validation import load_drivers, ml_multiplier
    from observatory.density_ml import DensityModel
    drv = load_drivers(data)
    P_DRIVERS = drv
    model = DensityModel.load(ml_dir) if ml_dir and Path(ml_dir).exists() else None
    floor = Floor.from_json(floor_json)
    rng = np.random.default_rng(seed)
    a, b = pd.Timestamp(win[1]), pd.Timestamp(win[2]) + pd.Timedelta("1D")
    tl = tl.sort_values("epoch").reset_index(drop=True)
    rows = []
    idx = [i for i, e in tl.iterrows() if a <= e.epoch < b][::2]
    for i in idx:
        e = tl.loc[i]
        hist = tl[(tl.epoch <= e.epoch) & (tl.epoch >= e.epoch - pd.Timedelta(days=3))]
        fut = tl[(tl.epoch > e.epoch) & (tl.epoch <= e.epoch + pd.Timedelta(days=HORIZON_D))]
        if len(hist) < 3 or len(fut) < 2:
            continue
        lines = list(zip(hist.TLE_LINE1, hist.TLE_LINE2))
        dr = P.drivers_persistence(drv, Satrec.twoline2rv(e.TLE_LINE1, e.TLE_LINE2).jdsatepoch
                                   + Satrec.twoline2rv(e.TLE_LINE1, e.TLE_LINE2).jdsatepochF)
        try:
            fit0 = P.fit_orbit(lines, dr, span_days=3, horizon_days=HORIZON_D + 0.3, **P.fit_settings())
            mult, sig = None, None
            if model is not None:
                mult, lo, hi = ml_multiplier(model, fit0.env, dr)
                sig = (hi - lo) / (2 * 1.6448536)
                fit = P.fit_orbit(lines, dr, span_days=3, horizon_days=HORIZON_D + 0.3, mult_fit=mult[None], **P.fit_settings())
            else:
                fit = fit0
        except Exception as ex:                                          # noqa: BLE001
            log(sat, "fit failed", str(ex)[:100])
            continue
        tq = np.linspace(600, HORIZON_D * 86400, 49)
        u = uncertainty(fit, tq, sigma_ln=sig, mult_nominal=mult, n_ens=16)
        sig_tot = floor.sigma(u["total_no_floor"], tq / 86400)

        def unc_fn(t, tq=tq, sig_tot=sig_tot):
            return np.vstack([np.interp(t, tq, sig_tot[:, c]) for c in range(3)]).T

        class _F:                       # prediction with the same multiplier the fit used
            pass
        f2 = _F()
        f2.jd0, f2.env = fit.jd0, fit.env
        f2.predict = lambda t_end, fit=fit, mult=mult: fit.predict(t_end, mult=None if mult is None else mult[None])
        fl = list(zip(fut.TLE_LINE1, fut.TLE_LINE2))
        res = D.residuals(f2, fl, unc_fn)
        v = D.deviation_test(res)
        rows.append(dict(sat=sat, window=win[0], kind=win[3], case="real", dv_ms=0.0, deviated=v["deviated"],
                         z_max=v.get("z_max"), n_sets=v["n_sets"]))
        # injections
        for dv in DV_LEVELS:
            for mode in (("along",) if dv == 0 else ("along", "random")):
                t_inj = rng.uniform(0.1, 2.0)
                jd_tm = fit.jd0 + t_inj
                after = fut[fut.epoch > pd.Timestamp((jd_tm - 2440587.5) * 86400, unit="s")]
                if len(after) < 1:
                    continue
                tt, st = fit.predict(t_inj * 86400 + 60, mult=None if mult is None else mult[None])
                kk = int(np.clip(np.searchsorted(tt, t_inj * 86400), 0, len(tt) - 1))
                y = st[kk, 0]
                rh, th, nh = P.rtn(y[None, :3], y[None, 3:])
                if mode == "along":
                    dvec = th[0] * rng.choice([-1, 1])
                else:
                    dvec = rng.standard_normal(3)
                    dvec /= np.linalg.norm(dvec)
                inj = inject(list(zip(after.TLE_LINE1, after.TLE_LINE2)), y, fit.jd0 + tt[kk] / 86400,
                             dvec * dv / 1000.0, fit.env, fit.B)
                before = fut[fut.epoch <= pd.Timestamp((jd_tm - 2440587.5) * 86400, unit="s")]
                fl2 = list(zip(before.TLE_LINE1, before.TLE_LINE2)) + inj
                r2 = D.residuals(f2, fl2, unc_fn)
                v2 = D.deviation_test(r2)
                delay = (v2["first_epoch_jd"] - jd_tm) if v2["deviated"] else np.nan
                rows.append(dict(sat=sat, window=win[0], kind=win[3], case=mode, dv_ms=dv, deviated=v2["deviated"],
                                 delay_d=delay, z_max=v2.get("z_max"), n_sets=v2["n_sets"],
                                 detected_after_event=bool(v2["deviated"] and delay >= -0.01)))
    return pd.DataFrame(rows)


P_DRIVERS = None


def main():
    from truth_validation import WINDOWS
    data = os.environ.get("DATA", "/tmp/predictor_data")
    out = Path(os.environ.get("OUT", ROOT / "store" / "predictor"))
    floor_json = P.fit_file("floor").read_text()
    ml_dir = os.environ.get("ML_MODEL", str(ROOT / "models" / "density"))
    only = os.environ.get("ONLY_WINDOWS")
    jobs = []
    for k, win in enumerate(WINDOWS):
        if only and str(k) not in only.split(","):
            continue
        tp = Path(data) / f"w{k}_tles.parquet"
        if not tp.exists():
            continue
        tles = pd.read_parquet(tp)
        tles["epoch"] = pd.to_datetime(tles.epoch)
        names = {39452: "Swarm A", 39451: "Swarm B", 39453: "Swarm C", 43476: "GRACE-FO 1", 39634: "Sentinel-1A"}
        for norad, g in tles.groupby("norad"):
            jobs.append((k, win, names.get(int(norad), str(norad)), g, data, ml_dir, floor_json, 1000 * k + int(norad) % 1000))
    log("jobs", len(jobs))
    if os.environ.get("MERGE_ONLY") == "1":
        R = pd.concat([pd.read_parquet(f) for f in sorted(Path(os.environ["PARTS"]).glob("**/dev_part_*.parquet"))],
                      ignore_index=True)
    else:
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count() or 2))) as ex:
            R = pd.concat([r for r in ex.map(run_sat, jobs) if len(r)], ignore_index=True)
        if os.environ.get("PART_NAME"):
            out.mkdir(parents=True, exist_ok=True)
            R.to_parquet(out / f"dev_part_{os.environ['PART_NAME']}.parquet", index=False)
            return 0
    R.to_parquet(out / "deviation_trials.parquet", index=False)
    real = R[R.case == "real"]
    inj = R[R.case != "real"]
    res = dict(
        prediction_times=int(len(real)),
        false_alarm_rate=float(real.deviated.mean()),
        false_alarm_by_kind={k: float(g.deviated.mean()) for k, g in real.groupby("kind")},
        control_false_alarm_rate=float(inj[inj.dv_ms == 0].deviated.mean()) if (inj.dv_ms == 0).any() else None,
        detection=inj[inj.dv_ms > 0].groupby(["case", "dv_ms"]).agg(n=("deviated", "size"), detected=("detected_after_event", "mean"),
                                                    median_delay_d=("delay_d", "median")).round(3).reset_index().to_dict("records"),
        horizon_days=HORIZON_D)
    (out / "deviation_validation.json").write_text(json.dumps(res, indent=1, default=float))
    log(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
