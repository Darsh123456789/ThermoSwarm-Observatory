"""Train and score the ThermoSwarm Kp forecaster against NOAA SWPC's issued forecasts.

Two models:
  A  solar wind + Kp history + recurrence + CME simulations (no NOAA input), trained 1996-2021;
  B  the same plus NOAA's issued forecast as an input. NOAA's archive starts in March 2022, so B is
     scored by rolling origin: trained up to the end of 2023 and tested on 2024; trained up to the end
     of 2024 and tested on 2025-2026.
Both are scored only on years they never saw, on the same rows as NOAA's forecast: MAE overall and
during storms, and storm detection (observed Kp >= 5) by lead time.

Writes store/drivers/kp_forecaster_eval.json and the operational models (trained on everything) to
models/kp/A and models/kp/B.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import kpml                                                # noqa: E402
from observatory.drivers import parse_gfz                                    # noqa: E402

GFZ_ALL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load():
    import os
    import requests
    gfz = os.environ.get("GFZ_FILE")
    text = Path(gfz).read_text() if gfz else requests.get(GFZ_ALL, timeout=300).text
    three, daily = parse_gfz(text)
    # GFZ Kp since 2010 (CC BY 4.0, https://doi.org/10.5880/Kp.0001), for work that cannot reach kp.gfz.de
    (ROOT / "store" / "drivers" / "gfz_kp.csv").write_text(three.kp["2010":].round(3).rename_axis("t").to_csv())
    O = pd.read_parquet(ROOT / "store" / "drivers" / "omni_hourly.parquet").set_index("t")
    H = kpml.omni_features(O)
    D = None
    df = ROOT / "store" / "drivers" / "donki_enlil.csv"
    if df.exists():
        D = pd.read_csv(df)
        for c in ("completed", "arrival"):
            D[c] = pd.to_datetime(D[c].astype(str).str.replace("Z", ""), errors="coerce")
        D = D.dropna(subset=["completed", "arrival"])
    F = pd.read_csv(ROOT / "store" / "drivers" / "swpc_kp_forecasts.csv", parse_dates=["issued", "valid"])
    return three, daily, H, D, F, O.index.max()


def by_lead(X, P, label):
    out = []
    for lo, hi in ((0, 6), (6, 24), (24, 48), (48, 72)):
        m = (X.lead >= lo) & (X.lead < hi)
        r = kpml.scores(X.y[m].to_numpy(), P.q50[m].to_numpy(), X.noaa_kp[m].to_numpy())
        r["lead_h"] = f"{lo}-{hi}"
        r["coverage_q10_q90"] = float(((X.y[m] >= P.q10[m]) & (X.y[m] <= P.q90[m])).mean())
        nm = m & X.noaa_kp.notna()
        if nm.any():                     # storm warnings (probability model) vs NOAA, same rows
            r["storm_warning"] = kpml._det(X.y[nm].to_numpy(), np.where(P.storm_warning[nm], 9.0, 0.0), 5.0)
        out.append(r)
    log(label, [(r["lead_h"], round(r["thermoswarm_on_noaa_rows"]["mae"], 3), round(r["noaa"]["mae"], 3),
                 "HSS warn", round(r["storm_warning"]["heidke"] or 0, 3), "HSS noaa", round(r["noaa"]["storm_detection"]["heidke"] or 0, 3),
                 "hit/far", r["storm_warning"]["hit_rate"], r["storm_warning"]["false_alarm_ratio"],
                 r["noaa"]["storm_detection"]["hit_rate"], r["noaa"]["storm_detection"]["false_alarm_ratio"])
                for r in out if "noaa" in r])
    return out


def worse(new, old, tol_mae=0.005, tol_hss=0.01):
    """True if either model lost accuracy (mean MAE) or storm-warning skill (mean Heidke) over the lead bins."""
    for k in ("A_test_2022_on", "B_test_2024_on"):
        mae = [np.mean([r["thermoswarm_on_noaa_rows"]["mae"] for r in e[k]]) for e in (new, old)]
        hss = [np.mean([r["storm_warning"]["heidke"] or 0 for r in e[k]]) for e in (new, old)]
        if mae[0] > mae[1] + tol_mae or hss[0] < hss[1] - tol_hss:
            return True
    return False


def main():
    three, daily, H, D, F, omni_end = load()
    kp = three.kp
    T = kp.index[(kp.index >= os.environ.get("KP_START", "1996-01-01")) & (kp.index <= min(omni_end, kp.index.max()) - pd.Timedelta("3D"))]
    log("building features", len(T), "issue times")
    X = kpml.build(T, kp, daily.f107, H, D, F)
    X = X.dropna(subset=["y", "kp0"])
    log("rows", len(X))
    res = dict(omni_end=str(omni_end), donki_simulations=int(len(D)) if D is not None else 0, noaa_issues=int(F.issued.nunique()))

    # model A: no NOAA input, trained on 1996-2021, tested 2022 onwards against NOAA
    trA = X[X.issue < "2022-01-01"]
    teA = X[X.issue >= "2022-03-01"]
    A = kpml.KpForecaster.train(trA.sample(min(len(trA), 1500000), random_state=0), with_noaa=False)
    PA = A.predict(teA)
    res["A_test_2022_on"] = by_lead(teA, PA, "A")

    # model B: with NOAA input, rolling origin
    parts = []
    for cut, end in (("2024-01-01", "2025-01-01"), ("2025-01-01", "2030-01-01")):
        tr = X[(X.issue < cut) & X.noaa_kp.notna()]
        trw = pd.concat([X[X.issue < "2022-01-01"].sample(400000, random_state=1), tr])    # history + NOAA era
        B = kpml.KpForecaster.train(trw, with_noaa=True)
        te = X[(X.issue >= cut) & (X.issue < end) & X.noaa_kp.notna()]
        parts.append((te, B.predict(te)))
    teB = pd.concat([p[0] for p in parts])
    PB = pd.concat([p[1] for p in parts])
    res["B_test_2024_on"] = by_lead(teB, PB, "B")
    keep = teB[["issue", "valid", "lead", "y", "noaa_kp", "noaa_age_h", "kp0"]].join(PB[["q10", "q50", "q90", "p_storm", "storm_warning"]])
    keep.astype({c: "float32" for c in keep.columns if keep[c].dtype.kind == "f"}).to_parquet(
        ROOT / "store" / "drivers" / "kp_test_predictions.parquet", index=False)          # for kp_significance.py
    # A on exactly B's rows, for a like-for-like comparison
    res["A_on_B_rows"] = by_lead(teB, A.predict(teB), "A on B rows")

    # operational models on all data
    A_all = kpml.KpForecaster.train(X.sample(min(len(X), 1800000), random_state=2), with_noaa=False)
    B_all = kpml.KpForecaster.train(pd.concat([X[X.issue < "2022-01-01"].sample(400000, random_state=3),
                                               X[X.noaa_kp.notna()]]), with_noaa=True)
    ev = ROOT / "store" / "drivers" / "kp_forecaster_eval.json"
    old = json.loads(ev.read_text()) if ev.exists() else None
    ok = old is None or not worse(res, old)
    log("models accepted" if ok else "models are weaker than the ones in use: kept out of operations")
    if not ok:
        ev.with_name("kp_forecaster_eval_rejected.json").write_text(json.dumps(res, indent=1, default=float))
        return
    A.save(ROOT / "models" / "kp" / "A_2021")        # never saw 2022 onwards: for honest orbit tests
    A_all.save(ROOT / "models" / "kp" / "A")
    B_all.save(ROOT / "models" / "kp" / "B")
    ev.write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    sys.exit(main())
