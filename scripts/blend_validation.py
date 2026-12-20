"""Leave-one-window-out score of the blended Predictor against SGP4 on precise orbits; writes
store/predictor/blend.json (weights from all windows) and store/predictor/blend_validation.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                        # noqa: E402
from observatory.blend import EDGES, Blend                                 # noqa: E402


def e3(W, v):
    return np.sqrt(sum(W[f"d{c}_{v}"] ** 2 for c in "RTN"))


def main():
    E = pd.read_parquet(C.STORE / "predictor" / "predictor_errors.parquet")
    ff = C.STORE / "predictor" / "predictor_errors_fcst.parquet"
    if ff.exists():
        F = pd.read_parquet(ff)
        E = pd.concat([E, F[F.variant == "pred_fcst"]], ignore_index=True)
    res = {}
    OPS = "pred_fcst" if ff.exists() else "pred_ml"
    for variant, label in (("pred_fcst", "operational: AI density + NOAA SWPC 3-day Kp forecast as issued"),
                           ("pred_ml", "AI density, space weather held at its value at prediction time"),
                           ("pred_obs", "with perfect space-weather forecast (upper bound)")):
        if variant not in set(E.variant):
            continue
        W = Blend._wide(E, variant)
        parts = []
        for w in W.window.unique():
            bl = Blend.fit(W[W.window != w], variant)
            te = W[W.window == w].copy()
            a = bl.w(te.lead_days)
            for c in "RTN":
                te[f"d{c}_blend"] = a * te[f"d{c}_{variant}"] + (1 - a) * te[f"d{c}_sgp4"]
            parts.append(te)
        O = pd.concat(parts)
        O["e_sgp4"], O["e_blend"] = e3(O, "sgp4"), e3(O, "blend")
        O["lb"] = pd.cut(O.lead_days, EDGES)
        bylead = O.groupby("lb", observed=True).agg(sgp4_km=("e_sgp4", "median"), blend_km=("e_blend", "median"),
                                                    share_better=("e_blend", lambda x: float((x < O.loc[x.index, "e_sgp4"]).mean())))
        O["lb2"] = pd.cut(O.lead_days, [0, 1, 3, 7.01])
        res_kind = O.groupby(["kind", "lb2"], observed=True).agg(sgp4_km=("e_sgp4", "median"), blend_km=("e_blend", "median"))
        bywin = O.groupby(["window", "kind"]).agg(sgp4_km=("e_sgp4", "median"), blend_km=("e_blend", "median")).reset_index()
        res[variant] = dict(label=label, samples=int(len(O)),
                            median_sgp4_km=float(O.e_sgp4.median()), median_blend_km=float(O.e_blend.median()),
                            share_better_than_sgp4=float((O.e_blend < O.e_sgp4).mean()),
                            median_ratio_to_sgp4=float((O.e_blend / O.e_sgp4).median()),
                            by_lead=bylead.round(4).reset_index().astype({"lb": str}).to_dict("records"),
                            by_window=bywin.round(4).to_dict("records"),
                            by_kind_lead=res_kind.round(4).reset_index().astype({"lb2": str}).to_dict("records"))
        if variant == OPS:
            (C.STORE / "predictor" / "blend.json").write_text(Blend.fit(W, variant).to_json())
            O[["sat", "window", "kind", "epoch_jd", "lead_days", "dR_blend", "dT_blend", "dN_blend"]].to_parquet(
                C.STORE / "predictor" / "blend_errors.parquet", index=False)
    (C.STORE / "predictor" / "blend_validation.json").write_text(json.dumps(res, indent=1, default=float))
    for v, r in res.items():
        print(v, round(r["median_sgp4_km"], 3), round(r["median_blend_km"], 3), round(r["share_better_than_sgp4"], 3), round(r["median_ratio_to_sgp4"], 3))


if __name__ == "__main__":
    sys.exit(main())
