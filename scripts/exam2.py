"""Second held-out test (docs/predictor_holdout_plan_2.md): improved orbit fit against the operational one.

  freeze FIT   refit blend and error floor of one orbit fit ("operational", "improved") on the ORIGINAL data
               (store/predictor/predictor_errors_fcst[_improved].parquet, never held-out errors); scores are
               leave-one-period-out. Writes blend/floor[_improved].json and freeze_FIT.json.
  merge        combine the per-period parts in $PARTS (part_FIT_wK.parquet) into exam2_errors.parquet
  score        apply the frozen blends and write exam2_result.json. Do this once.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from holdout_eval import KEY, err                                          # noqa: E402
from observatory.blend import EDGES, Blend                                 # noqa: E402
from observatory.physcov import Floor, Z90                                 # noqa: E402
from observatory.predictor import FIT_SETTINGS, fit_file                   # noqa: E402
from truth_validation import HOLDOUT_WINDOWS, WINDOWS                      # noqa: E402

STORE = ROOT / "store" / "predictor"
FITS = ["operational", "improved"]
MAX_WORSE = 0.05                 # no lead bin may be worse by more than this
SEED, DRAWS = 20261222, 2000


def suffix(fit):
    return "" if fit == "operational" else f"_{fit}"


# ---------------------------------------------------------------- freeze
def freeze(fit, store=STORE):
    E = pd.read_parquet(store / f"predictor_errors_fcst{suffix(fit)}.parquet")
    W = Blend._wide(E, ("pred_fcst",))
    held = {w[0] for w in HOLDOUT_WINDOWS} & set(W.window)
    if held or len(set(W.window)) != len(WINDOWS):
        raise ValueError(f"needs exactly the original periods; held-out: {sorted(held)}, found {W.window.nunique()}")
    out = []
    for w in W.window.unique():                                            # each period with weights of the others
        bl = Blend.fit(W[W.window != w], ("pred_fcst",))
        te = W[W.window == w].copy()
        a = bl.w(te.lead_days)[:, 0]
        for c in "RTN":
            te[f"d{c}"] = te[f"d{c}_pred_fcst"] * a + te[f"d{c}_sgp4"] * (1 - a)
        out.append(te)
    O = pd.concat(out)
    U = E[(E.variant == "pred_fcst") & E.s_od_T.notna()]
    O = O.merge(U[["sat", "epoch_jd", "lead_days"] + [f"s_{k}_{c}" for k in ("od", "rho") for c in "RTN"]],
                on=["sat", "epoch_jd", "lead_days"])
    e = O[["dR", "dT", "dN"]].to_numpy(float)
    phys = np.stack([np.hypot(O[f"s_od_{c}"], O[f"s_rho_{c}"]) for c in "RTN"], axis=1).astype(float)
    lead = O.lead_days.to_numpy(float)
    cover = {}
    for w in O.window.unique():
        m = (O.window == w).to_numpy()
        s = Floor.fit(e[~m], phys[~m], lead[~m]).sigma(phys[m], lead[m])
        cover[w] = [round(float(x), 3) for x in (np.abs(e[m]) <= Z90 * s).mean(axis=0)]
    b = np.digitize(lead, EDGES) - 1
    e3 = np.linalg.norm(e, axis=1)
    raw, s4 = (np.sqrt(sum(O[f"d{c}_{v}"] ** 2 for c in "RTN")).to_numpy() for v in ("pred_fcst", "sgp4"))
    med = lambda x: [float(np.median(x[b == k])) for k in range(len(EDGES) - 1)]
    r4, rb, rr = med(s4), med(e3), med(raw)
    blend, floor = Blend.fit(W, ("pred_fcst",)), Floor.fit(e, phys, lead)
    res = dict(fit=fit, settings=FIT_SETTINGS[fit], rows=int(len(O)), fits=int(O.groupby(["sat", "window"]).epoch_jd.nunique().sum()),
               sgp4_rows_without_prediction=int(len(E[E.variant == "sgp4"]) - len(E[E.variant == "pred_fcst"])),
               lead_edges=EDGES, median_km=dict(sgp4=r4, blended=rb, raw=rr),
               mean_ratio_to_sgp4=dict(blended=float(np.mean(np.divide(rb, r4))), raw=float(np.mean(np.divide(rr, r4)))),
               coverage_of_90pct_bounds_RTN_by_period=cover, weights=[w[0] for w in blend.weights])
    (store / fit_file("blend", fit).name).write_text(blend.to_json())
    (store / fit_file("floor", fit).name).write_text(floor.to_json())
    (store / f"freeze_{fit}.json").write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- merge
def merge(parts, store=STORE):
    """Predictions of both fits side by side. Every row of SGP4 is kept, so failed fits can be counted."""
    W = None
    for fit in FITS:
        fs = sorted(Path(parts).glob(f"**/part_{fit}_w*.parquet"))
        if not fs:
            raise ValueError(f"no parts of the {fit} fit")
        d = pd.concat([pd.read_parquet(f, columns=KEY + ["variant", "dR", "dT", "dN"]) for f in fs]).drop_duplicates(KEY + ["variant"])
        gone = {w[0] for w in WINDOWS + HOLDOUT_WINDOWS} - set(d.window)
        if gone:
            raise ValueError(f"{fit}: no predictions for {sorted(gone)}; rerun those jobs before merging")
        for v, name in (("sgp4", "sgp4"), ("pred_fcst", fit)):
            if v == "sgp4" and W is not None:
                continue
            x = d[d.variant == v].drop(columns="variant").rename(columns={f"d{c}": f"d{c}_{name}" for c in "RTN"})
            W = x if W is None else W.merge(x, on=KEY, how="left")
    W.astype({c: "float32" for c in W if c.startswith("d")}).to_parquet(store / "exam2_errors.parquet", index=False)
    return W


# ---------------------------------------------------------------- score
def bins(E, b):
    """Median error of each method relative to SGP4's, by lead bin (nan: fewer than 20 predictions)."""
    out = {c: np.full(len(EDGES) - 1, np.nan) for c in E if c != "sgp4"}
    for k in range(len(EDGES) - 1):
        m = b == k
        if m.sum() >= 20:
            s = np.median(E["sgp4"][m])
            for c in out:
                out[c][k] = np.median(E[c][m]) / s
    return out


def compare(E, b, sat, win, draws=DRAWS):
    """Point values and 95% intervals; satellites and periods are resampled separately, because the
    satellites of one period share its space weather. (With 7 satellites and 14 periods the interval covers
    about 89% in simulations, so a result close to the limit is undecided.)"""
    s, w = pd.factorize(sat)[0], pd.factorize(win)[0]
    cells = {(i, j): x for i in range(s.max() + 1) for j in range(w.max() + 1) if len(x := np.flatnonzero((s == i) & (w == j)))}
    rng, B = np.random.default_rng(SEED), []
    stat = lambda r: [np.nanmean(r[f]) for f in FITS] + [np.nanmean(r["improved"] - r["operational"])]
    for _ in range(draws):
        ws = rng.integers(0, w.max() + 1, w.max() + 1)
        pick = [cells[i, j] for i in rng.integers(0, s.max() + 1, s.max() + 1) for j in ws if (i, j) in cells]
        if pick:
            i = np.concatenate(pick)
            B.append(stat(bins({c: x[i] for c, x in E.items()}, b[i])))
    p, q = bins(E, b), np.nanpercentile(np.array(B), [2.5, 97.5], axis=0)
    names = [f"{f}_to_sgp4" for f in FITS] + ["improved_minus_operational"]
    return dict(predictions=int(len(b)), satellites=int(s.max() + 1), periods=int(w.max() + 1),
                **{n: dict(estimate=float(x), ci95=[float(q[0, k]), float(q[1, k])]) for k, (n, x) in enumerate(zip(names, stat(p)))},
                ratio_by_lead={f: [None if np.isnan(x) else round(float(x), 4) for x in p[f]] for f in FITS})


def score(store=STORE, burns=None, draws=DRAWS):
    """burns: optional table (sat, start_utc) of recorded manoeuvres for the secondary result."""
    W0 = pd.read_parquet(store / "exam2_errors.parquet")
    failed = {f: W0[W0[f"dT_{f}"].isna()].groupby(["sat", "window"]).epoch_jd.nunique().rename("n").reset_index().to_dict("records") for f in FITS}
    W = W0.dropna().reset_index(drop=True)
    missing = {w[0] for w in WINDOWS + HOLDOUT_WINDOWS} - set(W.window)
    if missing:
        raise ValueError(f"periods without a prediction of both fits: {sorted(missing)}")
    E = {"sgp4": err(W, "sgp4")}
    for f in FITS:
        bl = Blend.from_json((store / fit_file("blend", f).name).read_text())
        E[f] = err(W, f, bl.w(W.lead_days)[:, 0])
    b = np.digitize(W.lead_days, EDGES) - 1
    sat, win = W.sat.to_numpy(), W.window.to_numpy()

    def part(m, n=draws):
        return compare({c: x[m] for c, x in E.items()}, b[m], sat[m], win[m], n) if m.sum() >= 200 else None
    new = W.window.isin([w[0] for w in HOLDOUT_WINDOWS]).to_numpy()
    storm = W.kind.eq("storm").to_numpy()
    res = dict(primary=part(np.ones(len(W), bool)), secondary=dict(
        unseen_periods=part(new, 500), original_periods=part(~new, 500), storm=part(storm, 500), quiet=part(~storm, 500)))
    if burns is not None and len(burns):
        t = pd.to_datetime(burns.start_utc).map(lambda x: x.to_julian_date()).to_numpy()
        hit = np.zeros(len(W), bool)
        for s_ in burns.sat.unique():
            tb = np.sort(t[(burns.sat == s_).to_numpy()])
            k = np.flatnonzero(sat == s_)
            lo = np.searchsorted(tb, W.epoch_jd.to_numpy()[k] - 3.0)       # burns in the fit span or the prediction
            hit[k] = np.searchsorted(tb, (W.epoch_jd + W.lead_days).to_numpy()[k]) > lo
        res["secondary"]["without_recorded_burns"] = part(~hit, 500)
        res["predictions_spanning_a_burn"] = int(hit.sum())
    res["failed_fits"] = failed
    res["coverage"] = W.groupby(["sat", "window"]).epoch_jd.nunique().rename("epochs").reset_index().to_dict("records")
    d, r = res["primary"]["improved_minus_operational"], res["primary"]["ratio_by_lead"]
    worse = [k for k, (o, i) in enumerate(zip(r["operational"], r["improved"])) if o is not None and i > o * (1 + MAX_WORSE)]
    res["lead_bins_worse_by_more_than_5pct"] = worse
    res["empty_lead_bins"] = [k for k, o in enumerate(r["operational"]) if o is None]
    res["goes_live"] = bool(d["ci95"][1] < 0 and not worse and not res["empty_lead_bins"])
    (store / "exam2_result.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    what = sys.argv[1]
    if what == "freeze":
        print(json.dumps(freeze(sys.argv[2]), indent=1))
    elif what == "merge":
        W = merge(os.environ["PARTS"])
        print(len(W), "predictions; failed:", {f: int(W[f"dT_{f}"].isna().sum()) for f in FITS})
    elif what == "score":
        if (STORE / "exam2_result.json").exists():
            raise SystemExit("already scored; the plan allows one score")
        f = STORE.parent / "truth" / "burns_exam2.csv"
        print(json.dumps(score(burns=pd.read_csv(f) if f.exists() else None), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
