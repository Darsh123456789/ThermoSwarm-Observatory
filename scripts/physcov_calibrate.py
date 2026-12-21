"""Calibrate and test the physics-based uncertainty (Phase 5) on the Predictor's precise-orbit errors.

The model-error floor is fitted on early windows and tested on later ones (time-ordered split), and
also leave-one-window-out. Compared with the empirical element-set model x storm rule that the daily
system used so far, on the same predictions: coverage of the 90% bound and its mean width (sharpness:
a narrower bound that still holds is better).

Reads store/predictor/predictor_errors.parquet; writes store/predictor/floor.json and
store/predictor/physcov_validation.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                       # noqa: E402
from observatory.physcov import Floor, Z90                                 # noqa: E402

LEADS = [0, 0.5, 1, 2, 3, 5, 7.01]


def load():
    ff = next((C.STORE / "predictor" / n for n in ("predictor_errors_fcst.parquet", "predictor_errors_fcst2.parquet")
               if (C.STORE / "predictor" / n).exists()), C.STORE / "predictor" / "predictor_errors.parquet")
    E = pd.read_parquet(ff)
    E = E[E.s_od_T.notna()].dropna(subset=["dT"]).reset_index(drop=True)
    bf = C.STORE / "predictor" / "blend_errors.parquet"
    if bf.exists():           # score the uncertainty of the final (blended) prediction
        B = pd.read_parquet(bf)
        E = E.merge(B[["sat", "epoch_jd", "lead_days", "dR_blend", "dT_blend", "dN_blend"]],
                    on=["sat", "epoch_jd", "lead_days"], how="inner")
        for c in "RTN":
            E[f"d{c}"] = E[f"d{c}_blend"]
    for c in "RTN":
        E[f"s_phys_{c}"] = np.hypot(E[f"s_od_{c}"], E[f"s_rho_{c}"])
    return E


def empirical_sigmas(E):
    """The previous daily model: stratified element-set error model x storm rule at the Kp of the
    prediction time (the rule's factor uses the largest Kp of the following 24 h as forecast; here the
    persisted Kp, matching what was known)."""
    from observatory.errmodel import ErrorModel
    from observatory.stormrule import StormRule
    from observatory.drivers import parse_gfz
    em = ErrorModel.load()
    rule = StormRule.from_json((C.STORE / "storm" / "storm_rule.json").read_text())
    data = Path("/tmp/predictor_data/gfz_kp_ap_f107.txt")
    three, _ = parse_gfz(data.read_text())
    t0 = pd.to_datetime((E.epoch_jd - 2440587.5) * 86400, unit="s")
    kp = three.kp.reindex(t0.dt.floor("3h"), method="ffill").to_numpy()
    s = em.sigmas_vec(E.alt_km.to_numpy(), E.lead_days.to_numpy(), "quiet")
    k = np.array([rule.factor(max(float(q), 0.0), a, l) for q, a, l in zip(kp, E.alt_km, E.lead_days)])
    return s * k


def score(E, sig, mask):
    e = E.loc[mask, ["dR", "dT", "dN"]].to_numpy()
    s = sig[mask.to_numpy()]
    inside = np.abs(e) <= Z90 * s
    lb = pd.cut(E.loc[mask, "lead_days"], LEADS).astype(str).to_numpy()
    out = dict(n=int(mask.sum()))
    for c, comp in enumerate("RTN"):
        out[comp] = dict(coverage=round(float(inside[:, c].mean()), 4),
                         mean_bound_km=round(float(Z90 * s[:, c].mean()), 3),
                         median_bound_km=round(float(Z90 * np.median(s[:, c])), 3),
                         by_lead={b: round(float(inside[lb == b, c].mean()), 4) for b in sorted(set(lb))})
    return out


def main():
    E = load()
    err = E[["dR", "dT", "dN"]].to_numpy()
    phys = E[[f"s_phys_{c}" for c in "RTN"]].to_numpy()
    emp = empirical_sigmas(E)
    windows = list(dict.fromkeys(E.sort_values("epoch_jd").window))
    split = windows[: len(windows) // 2]
    train = E.window.isin(split)
    test = ~train
    f = Floor.fit(err[train.to_numpy()], phys[train.to_numpy()], E.lead_days.to_numpy()[train.to_numpy()])
    sig_test = f.sigma(phys, E.lead_days.to_numpy())
    res = dict(train_windows=split, test_windows=[w for w in windows if w not in split],
               floor_from_train=dict(coef=f.coef, scale=f.scale),
               physics_test=score(E, sig_test, test), empirical_test=score(E, emp, test),
               physics_without_floor_test=score(E, phys, test))
    # leave-one-window-out
    loo = []
    for w in windows:
        m = (E.window != w).to_numpy()
        fw = Floor.fit(err[m], phys[m], E.lead_days.to_numpy()[m])
        sw = fw.sigma(phys, E.lead_days.to_numpy())
        mk = E.window == w
        loo.append(dict(window=w, kind=E.loc[mk, "kind"].iloc[0], physics=score(E, sw, mk), empirical=score(E, emp, mk)))
    res["leave_one_window_out"] = loo
    # per satellite on the test windows
    res["by_satellite_test"] = {s: dict(physics=score(E, sig_test, test & (E.sat == s)), empirical=score(E, emp, test & (E.sat == s)))
                                for s in E.sat.unique() if (test & (E.sat == s)).any()}
    # operational floor: all windows
    fa = Floor.fit(err, phys, E.lead_days.to_numpy())
    (C.STORE / "predictor" / "floor.json").write_text(fa.to_json())
    (C.STORE / "predictor" / "physcov_validation.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("physics_test", "empirical_test", "physics_without_floor_test"):
        print(k, {c: (res[k][c]["coverage"], res[k][c]["median_bound_km"], res[k][c]["by_lead"]) for c in "RTN"})


if __name__ == "__main__":
    sys.exit(main())
