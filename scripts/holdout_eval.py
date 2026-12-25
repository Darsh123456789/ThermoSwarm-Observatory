"""Scores the held-out test as fixed in docs/predictor_holdout_plan.md.
--merge: combine the per-period parts into store/predictor/holdout_errors.parquet (wide, one row per
prediction time). Without arguments: apply the frozen blend and write store/predictor/holdout_result.json."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from observatory.blend import EDGES, Blend                                 # noqa: E402
from truth_validation import HOLDOUT_WINDOWS, WINDOWS                      # noqa: E402

STORE = ROOT / "store" / "predictor"
KEY = ["sat", "window", "kind", "epoch_jd", "lead_days"]
VARS = ["sgp4", "pred_fcst", "pred_kpml", "pred_kpmlp"]


def merge(parts):
    """Rows present for every method, so all are scored on identical predictions."""
    W = None
    for v in VARS:
        fs = sorted(Path(parts).glob("**/part_*.parquet"))
        d = pd.concat([pd.read_parquet(f, columns=KEY + ["variant", "dR", "dT", "dN"], filters=[("variant", "==", v)]) for f in fs])
        gone = {w[0] for w in WINDOWS + HOLDOUT_WINDOWS} - set(d.window)
        if gone:
            raise ValueError(f"{v}: no predictions for {sorted(gone)}; rerun those jobs before merging")
        d = d.drop_duplicates(KEY).drop(columns="variant").rename(columns={f"d{c}": f"d{c}_{v}" for c in "RTN"})
        W = d if W is None else W.merge(d, on=KEY)
        print(v, len(d), "common", len(W), flush=True)
    W = W.dropna()
    W.astype({c: "float32" for c in W if c.startswith("d")}).to_parquet(STORE / "holdout_errors.parquet", index=False)


def err(W, v, w=None):
    if w is None:
        return np.sqrt(sum(W[f"d{c}_{v}"].to_numpy(float) ** 2 for c in "RTN"))
    return np.sqrt(sum((W[f"d{c}_{v}"].to_numpy(float) * w + W[f"d{c}_sgp4"].to_numpy(float) * (1 - w)) ** 2 for c in "RTN"))


def ratio(E, b, cols):
    """Mean over lead bins of median error / SGP4's median error."""
    out = {c: [] for c in cols}
    for k in range(len(EDGES) - 1):
        m = b == k
        if m.sum() < 20:
            continue
        s = np.median(E["sgp4"][m])
        for c in cols:
            out[c].append(np.median(E[c][m]) / s)
    return {c: float(np.mean(v)) for c, v in out.items()}


def summary(E, b, cols, groups, n=2000, seed=20261222):
    pt = ratio(E, b, cols)
    # satellites of one period share its space weather, and periods share satellites: resample both
    sat, win = (pd.factorize(np.array([g.split("|", 1)[k] for g in groups]))[0] for k in (0, 1))
    ns, nw = sat.max() + 1, win.max() + 1
    idx = {(s, w): i for s in range(ns) for w in range(nw) if len(i := np.flatnonzero((sat == s) & (win == w)))}
    rng = np.random.default_rng(seed)
    B = []
    for _ in range(n):
        ws = rng.integers(0, nw, nw)
        pick = [idx[s, w] for s in rng.integers(0, ns, ns) for w in ws if (s, w) in idx]
        if not pick:
            continue
        i = np.concatenate(pick)
        B.append(ratio({c: E[c][i] for c in E}, b[i], cols))
    B = pd.DataFrame(B)
    q = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    out = {c: dict(mean_ratio=pt[c], ci95=q(B[c])) for c in cols}
    for c in cols[1:]:
        out[c]["minus_operational"] = dict(estimate=pt[c] - pt[cols[0]], ci95=q(B[c] - B[cols[0]]))
    return dict(n=int(len(b)), pairs=len(idx), methods=out)


def main():
    if "--merge" in sys.argv:
        return merge(os.environ["PARTS"])
    W = pd.read_parquet(STORE / "holdout_errors.parquet")
    frozen = Blend.from_json((STORE / "blend.json").read_text())
    assert frozen.variants == ["pred_fcst"]
    weights = {"pred_fcst": frozen}
    for v, f in (("pred_kpml", "predictor_errors_kpml.parquet"), ("pred_kpmlp", "predictor_errors_kpmlp.parquet")):
        T = pd.read_parquet(STORE / f, columns=KEY + ["variant", "dR", "dT", "dN"])   # original data only
        weights[v] = Blend.fit(T, (v,))
    E = {"sgp4": err(W, "sgp4")}
    for v, bl in weights.items():
        E[v] = err(W, v, bl.w(W.lead_days)[:, 0])
    cols = list(weights)
    b = np.digitize(W.lead_days, EDGES) - 1
    groups = (W.sat + "|" + W.window).to_numpy()
    new_sat = W.sat.isin(["Sentinel-2B", "Sentinel-2C", "Sentinel-3A", "Sentinel-3B"]).to_numpy()
    new_win = W.window.str.startswith("2026-0").to_numpy() & ~W.window.eq("2026-02 quiet").to_numpy() | W.window.str.startswith("2026-10").to_numpy()
    storm = W.kind.eq("storm").to_numpy()
    res = {}
    for name, m in dict(all=np.ones(len(W), bool), unseen_satellites=new_sat, unseen_periods=new_win, both_unseen=new_sat & new_win,
                        storm=storm, quiet=~storm).items():
        res[name] = summary({c: e[m] for c, e in E.items()}, b[m], cols, groups[m], n=2000 if name == "all" else 500)
        print(name, json.dumps(res[name], default=float))
    D = pd.DataFrame(E).assign(lead=pd.cut(W.lead_days.to_numpy(), EDGES).astype(str), sat=W.sat.to_numpy(), window=W.window.to_numpy())
    for g in ("lead", "sat", "window"):
        t = D.groupby(g, sort=False)[["sgp4"] + cols].median()
        t["share_better_than_sgp4"] = (D.pred_fcst < D.sgp4).groupby(D[g], sort=False).mean()
        res["median_km_by_" + g] = t.round(4).reset_index().to_dict("records")
        print(t.round(3).to_string())
    op = res["all"]["methods"]
    res["primary_success"] = bool(op["pred_fcst"]["ci95"][1] < 1)
    res["replaces_noaa"] = [c for c in cols[1:] if op[c]["minus_operational"]["ci95"][1] < 0]
    (STORE / "holdout_result.json").write_text(json.dumps(res, indent=1, default=float))
    print("primary success:", res["primary_success"], "| replaces NOAA's forecast:", res["replaces_noaa"])


if __name__ == "__main__":
    sys.exit(main())
