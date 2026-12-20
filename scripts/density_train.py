"""Phase 3b: train and test the machine-learned density correction (observatory/density_ml.py).

Splits (no satellite or period used for testing is seen in training):
  train        CHAMP, GRACE-A, Swarm A, Swarm C before 2024
  calibration  Swarm A and C in 2024 (early stopping and the conformal interval)
  test         GRACE-FO 1 and Swarm B, never seen; and every satellite from 2025 on (future period)

Baselines: NRLMSIS 2.1 alone, and an empirical storm-bias table (mean correction by Kp class and
altitude band, fitted on the training set), so the value of the learned model is measured, not assumed.

Inputs: $DENSITY_IN/*.parquet (release 'density-data'). Writes store/density/density_model_eval.json,
store/density/storm_tracks.csv (orbit-averaged series for the major storms), model to $MODEL_OUT.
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
from observatory.density_ml import DensityModel, features, scores        # noqa: E402
from observatory.drivers import parse_gfz                                 # noqa: E402

GFZ_ALL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
OUT = ROOT / "store" / "density"
MIN_CAT_TRAIN = 20000
TRAIN_SATS = ["CHAMP", "GRACE-A", "Swarm-A", "Swarm-C"]
HELD_OUT_SATS = ["GRACE-FO-1", "Swarm-B"]
STORMS = {"2024-05 G5": ("2024-05-08", "2024-05-16"), "2024-10 G4": ("2024-10-08", "2024-10-14"),
          "2025-01 G4": ("2025-01-01", "2025-01-06"), "2025-06 G4": ("2025-05-31", "2025-06-05"),
          "2025-11 G4": ("2025-11-11", "2025-11-16"), "2003-10 Halloween": ("2003-10-27", "2003-11-03"),
          "2015-03 St Patrick's": ("2015-03-16", "2015-03-21")}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def kp_class(k):
    return np.digitize(k, [3, 4.67, 5.67, 6.67, 7.67])


def alt_class(a):
    return np.digitize(a, [350, 400, 450, 500, 550])


def catalogue_experiment(d, X, cat_path):
    """Does the catalogue's live decay signal improve the model? Same rows, same splits, the model
    trained twice: without and with the causal catalogue nowcast at the satellite's altitude."""
    cat = pd.read_parquet(cat_path)
    cat["key_t"] = pd.to_datetime(cat.t)
    band = (np.floor((d.alt_km.astype(float) - 250) / 25) * 25 + 250).astype(int)
    key = pd.DataFrame(dict(key_t=d.t.dt.floor("3h"), band_lo_km=band))
    j = key.merge(cat[["key_t", "band_lo_km", "R_med", "R_q25", "R_q75", "n"]], on=["key_t", "band_lo_km"], how="left")
    Xc = X.copy()
    Xc["cat_lnR"] = np.log(j.R_med.to_numpy())
    Xc["cat_spread"] = np.log(j.R_q75.to_numpy() / j.R_q25.to_numpy())
    Xc["cat_n"] = j.n.to_numpy()
    have = np.isfinite(Xc.cat_lnR.to_numpy())
    t = d.t
    tr = (d.sat.isin(TRAIN_SATS) & (t < "2024-01-01")).to_numpy() & have
    ca = (d.sat.isin(TRAIN_SATS) & (t >= "2024-01-01") & (t < "2025-01-01")).to_numpy() & have
    te_sat = d.sat.isin(HELD_OUT_SATS).to_numpy() & have
    te_fut = (t >= "2025-01-01").to_numpy() & have
    if tr.sum() < MIN_CAT_TRAIN or ca.sum() < MIN_CAT_TRAIN // 10:
        return dict(skipped=f"too few rows with the catalogue signal (train {int(tr.sum())}, calibration {int(ca.sum())})")
    y = d.y.to_numpy()
    m0 = DensityModel.fit(X[tr], y[tr], X[ca], y[ca], nthread=os.cpu_count() or 4)
    m1 = DensityModel.fit(Xc[tr], y[tr], Xc[ca], y[ca], nthread=os.cpu_count() or 4)
    p0, l0, h0 = m0.predict(X)
    p1, l1, h1 = m1.predict(Xc)
    storm = (d.kp_max24 >= 4.67).to_numpy()
    out = dict(rows_with_signal=int(have.sum()), train=int(tr.sum()), calibration=int(ca.sum()))
    for name, mk in (("held_out_satellites", te_sat), ("held_out_satellites_storm", te_sat & storm),
                     ("future_2025_on", te_fut), ("future_2025_on_storm", te_fut & storm)):
        if mk.sum():
            out[name] = dict(msis=scores(y[mk], np.zeros(mk.sum())), ml=scores(y[mk], p0[mk], l0[mk], h0[mk]),
                             ml_plus_catalogue=scores(y[mk], p1[mk], l1[mk], h1[mk]))
    return out


def main():
    src = Path(os.environ.get("DENSITY_IN", "/tmp/density"))
    model_out = Path(os.environ.get("MODEL_OUT", "/tmp/density_model"))
    OUT.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in src.glob("*.parquet")}
    missing = sorted(set(TRAIN_SATS + HELD_OUT_SATS) - have)
    if missing:
        log("waiting for density data:", ", ".join(missing), "- nothing trained")
        return
    d = pd.concat([pd.read_parquet(p) for p in sorted(src.glob("*.parquet"))], ignore_index=True)
    d = d.dropna(subset=["rho", "rho_msis", "f107", "f107a", "kp", "kp_max24", "ap24"])
    d["y"] = np.log(d.rho.astype(float) / d.rho_msis.astype(float))
    d = d[np.abs(d.y) < 3].reset_index(drop=True)
    log("rows", len(d), d.groupby("sat").size().to_dict())
    r = requests.get(GFZ_ALL, timeout=300)
    r.raise_for_status()
    three, _ = parse_gfz(r.text)
    X = features(d, three)
    ok = X.notna().all(axis=1)
    d, X = d[ok].reset_index(drop=True), X[ok].reset_index(drop=True)

    t = d.t
    train = d.sat.isin(TRAIN_SATS) & (t < "2024-01-01")
    cal = d.sat.isin(TRAIN_SATS) & (t >= "2024-01-01") & (t < "2025-01-01")
    test_sat = d.sat.isin(HELD_OUT_SATS)
    test_future = t >= "2025-01-01"
    rng = np.random.default_rng(0)
    tr_idx = np.where(train)[0]
    if len(tr_idx) > 3_000_000:
        tr_idx = np.sort(rng.choice(tr_idx, 3_000_000, replace=False))
    cal_idx = np.where(cal)[0]
    log("train", len(tr_idx), "calibration", len(cal_idx), "held-out satellites", int(test_sat.sum()), "future", int(test_future.sum()))
    m = DensityModel.fit(X.iloc[tr_idx], d.y.iloc[tr_idx].to_numpy(), X.iloc[cal_idx], d.y.iloc[cal_idx].to_numpy(),
                         nthread=os.cpu_count() or 4)
    m.save(model_out)

    # empirical storm-bias table baseline
    tb = pd.DataFrame(dict(k=kp_class(d.kp_max24.iloc[tr_idx]), a=alt_class(d.alt_km.iloc[tr_idx]), y=d.y.iloc[tr_idx]))
    table = tb.groupby(["k", "a"]).y.mean()
    base_tab = pd.Series(list(zip(kp_class(d.kp_max24), alt_class(d.alt_km)))).map(table.to_dict()).fillna(0).to_numpy()

    med, lo, hi = m.predict(X)
    y = d.y.to_numpy()
    storm = (d.kp_max24 >= 4.67).to_numpy()

    def block(mask):
        mask = np.asarray(mask)
        if mask.sum() == 0:
            return None
        return dict(msis=scores(y[mask], np.zeros(mask.sum())), storm_bias_table=scores(y[mask], base_tab[mask]),
                    thermoswarm_ml=scores(y[mask], med[mask], lo[mask], hi[mask]))

    res = dict(
        target="ln(rho_observed / rho_NRLMSIS2.1); 'within_10pct' = share of points with density error under 10%",
        rows=int(len(d)), train_rows=int(len(tr_idx)), calibration_rows=int(len(cal_idx)),
        conformal_q90=m.conformal["q90"], model=m.meta,
        held_out_satellites=block(test_sat), held_out_satellites_storm=block(test_sat & storm),
        held_out_satellites_quiet=block(test_sat & ~storm),
        future_2025_on=block(test_future), future_2025_on_storm=block(test_future & storm),
        by_satellite={s: block((d.sat == s).to_numpy() & (test_sat | test_future).to_numpy()) for s in d.sat.unique()},
        storms={},
    )
    tracks = []
    for name, (a, b) in STORMS.items():
        w = ((t >= a) & (t < pd.Timestamp(b) + pd.Timedelta("1D"))).to_numpy()
        per = {}
        for s in d.sat[w].unique():
            mk = w & (d.sat == s).to_numpy()
            held = s in HELD_OUT_SATS or pd.Timestamp(a) >= pd.Timestamp("2025-01-01")
            per[s] = dict(unseen=bool(held), **block(mk))
            g = pd.DataFrame(dict(t=t[mk], y=y[mk], ml=med[mk], lo=lo[mk], hi=hi[mk], rho=d.rho[mk], msis=d.rho_msis[mk]))
            g = g.set_index("t").resample("90min").mean().dropna().reset_index()          # about one orbit
            g["storm"], g["sat"], g["unseen"] = name, s, held
            tracks.append(g)
        res["storms"][name] = per
    (OUT / "density_model_eval.json").write_text(json.dumps(res, indent=1, default=float))
    if tracks:
        tr = pd.concat(tracks)
        tr["rho_ml"] = tr.msis * np.exp(tr.ml)
        tr[["storm", "sat", "unseen", "t", "rho", "msis", "rho_ml", "lo", "hi"]].to_csv(OUT / "storm_tracks.csv", index=False, float_format="%.5g")
    cat_path = OUT / "catalogue_ratio_bands.parquet"
    if cat_path.exists():
        res["catalogue_assimilation"] = catalogue_experiment(d, X, cat_path)
        (OUT / "density_model_eval.json").write_text(json.dumps(res, indent=1, default=float))
    hs = res["held_out_satellites"]
    log("held-out satellites: MSIS rms", round(hs["msis"]["rms"], 3), "ML rms", round(hs["thermoswarm_ml"]["rms"], 3),
        "coverage", round(hs["thermoswarm_ml"]["coverage90"], 3))


if __name__ == "__main__":
    main()
