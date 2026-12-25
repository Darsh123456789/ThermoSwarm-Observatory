"""Verify the Kp forecaster on the real record since March 2022, offline.

Rebuilds the forecasts of model A_2021 (trained before 2022, no NOAA input) from
files in this repository only: OMNI solar wind and Kp, DONKI, NOAA's issued
forecasts. Kp is OMNI's copy of the GFZ index, restored to exact thirds. Then runs
verify, claim and monitor and prints the headline tables.

    python scripts/kp_verify_backtest.py [--out result.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import kpml                                                # noqa: E402
from observatory.forecast_claims import claim                               # noqa: E402
from observatory.forecast_monitor import monitor                            # noqa: E402
from observatory.forecast_verify import verify                              # noqa: E402

DRIVERS = ROOT / "store" / "drivers"


def observed_kp(omni):
    """3-hourly Kp in exact thirds; OMNI's fill value (9.9) becomes missing."""
    kp = omni.Kp.where(omni.Kp <= 9.05).groupby(omni.index.floor("3h")).first()
    return (np.round(kp * 3) / 3).dropna()


def backtest():
    """(forecast table for verify, observed Kp)."""
    omni = pd.read_parquet(DRIVERS / "omni_hourly.parquet").set_index("t")
    kp = observed_kp(omni)
    f107 = omni.F107.where(omni.F107 < 900).groupby(omni.index.floor("D")).first()
    donki = pd.read_csv(DRIVERS / "donki_enlil.csv")
    for c in ("completed", "arrival"):
        donki[c] = pd.to_datetime(donki[c].astype(str).str.replace("Z", ""), errors="coerce")
    donki = donki.dropna(subset=["completed", "arrival"])
    noaa = pd.read_csv(DRIVERS / "swpc_kp_forecasts.csv", parse_dates=["issued", "valid"])
    end = min(kp.index.max(), omni.V.dropna().index.max()) - pd.Timedelta("3D")
    issues = kp.index[(kp.index >= noaa.issued.min().ceil("3h")) & (kp.index <= end)]
    X = kpml.build(issues, kp, f107, kpml.omni_features(omni), donki, noaa)
    X = X.dropna(subset=["y", "kp0"]).reset_index(drop=True)
    P = kpml.KpForecaster.load(ROOT / "models" / "kp" / "A_2021").predict(X)
    return pd.concat([X[["issue", "valid", "lead", "noaa_kp"]], P], axis=1), kp


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="write the full result as JSON")
    args = ap.parse_args()
    table, kp = backtest()
    print(f"{len(table)} forecast rows, issues {table.issue.min()} .. {table.issue.max()}")
    result = verify(table, kp)
    verdict = claim(result, reasons=True)
    print("\nMAE on identical rows")
    for name, b in result["lead_bins"].items():
        print(f"  {name:7s} n={b['point']['n_rows']:6d}", *(
            f"{k}={b['point'][k]['mae']:.3f}"
            for k in ("ours", "noaa", "persistence", "climatology")))
    print("\nHeadline scores (ours minus reference)")
    for h in result["headline"]["scores"]:
        lo, hi = h["ci95"] or (np.nan, np.nan)
        v = verdict[h["name"]]
        print(f"  {h['name']:34s} {h['estimate']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
              f" holm={h['p_holm']:.2g} long={h['p_long_lag_holm']:.2g}"
              f" episodes={h['n_episodes']} -> {v['claim']}")
    lt = result["storm_lead_time"]
    print(f"\nStorm lead time, {lt['n_episodes']} episodes")
    for k, s in lt["summary"].items():
        print(f"  {k:20s} warned {s['n_warned']:3d}, median lead"
              f" {s['median_lead_h_when_warned']} h, mean with misses as 0:"
              f" {s['mean_lead_h_missed_as_0']} h")
    live = monitor(table, kp)
    print(f"\nMonitor replay from {live['start']}: {live['n_finished_blocks']} blocks")
    for s in live["series"]:
        print(f"  {s['name']:28s} mean {s['mean_difference']:+.3f}"
              f" [{s['interval'][0]:+.3f}, {s['interval'][1]:+.3f}]"
              f" -> {s['claim']} at {s['claimed_at']}")
    if args.out:
        args.out.write_text(json.dumps(
            {"verify": result, "claims": verdict, "monitor": live}, allow_nan=False))


if __name__ == "__main__":
    main()
