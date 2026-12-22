"""Is the ThermoSwarm Kp forecast (rolling origin, 2024 onwards) better than NOAA's beyond chance?
Reads store/drivers/kp_test_predictions.parquet (scripts/kp_train.py) and applies observatory/forecast_verify.py:
Diebold-Mariano with a long lag, 3-day block bootstrap (also 27-day blocks, one solar rotation), event counts.
"shown" needs every interval and p-value to agree. Writes store/drivers/kp_significance.json."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import forecast_verify as fv                              # noqa: E402


def main():
    d = pd.read_parquet(ROOT / "store" / "drivers" / "kp_test_predictions.parquet").drop_duplicates(["issue", "valid"])
    obs = d.drop_duplicates("valid").set_index("valid").y.astype(float).sort_index()
    f = d.drop(columns=["y"])
    f["noaa_kp"] = f.noaa_kp.clip(0, 9)
    res = {}
    for name, block in (("3-day blocks", 72), ("27-day blocks", 648)):
        fv.BLOCK_H = block
        res[name] = fv.verify(f, obs, n_boot=2000)
    out = dict(period=[str(d.issue.min()), str(d.issue.max())], lead_bins={})
    for b, r in res["3-day blocks"]["lead_bins"].items():
        dm = r["significance"]["diebold_mariano"]
        row = dict(n=r["n_paired_rows"], storm_intervals=r["storm_events"]["5"]["events"]["n_intervals"],
                   storm_episodes=r["storm_events"]["5"]["events"]["n_episodes"], dm_p=dm["p_value"], dm_p_long=dm["p_value_long_lag"],
                   auc=r["p_storm"]["auc"], brier_skill=r["p_storm"]["brier_skill"], coverage80=r["probabilistic"]["interval_80"]["coverage"])
        for key, label in (("mae", "mae"), ("kp5_ours_storm_warning_heidke", "heidke"), ("kp5_ours_storm_warning_equitable_threat", "ets"),
                           ("mae_storm", "mae_storm")):
            ci = {n: x["lead_bins"][b]["significance"]["bootstrap"]["ours_minus_noaa"][key] for n, x in res.items()}
            fav = {c["favours"] for c in ci.values()}
            if label == "mae" and max(dm["p_value"] or 1, dm["p_value_long_lag"] or 1) >= 0.05:
                fav.add(None)
            row[label] = dict(ours_minus_noaa=ci["3-day blocks"]["estimate"], ci95={n: c["ci95"] for n, c in ci.items()},
                              verdict="better" if fav == {"ours"} else "worse" if fav == {"noaa"} else "not shown")
        out["lead_bins"][b] = row
        print(b, json.dumps(row, default=float))
    (ROOT / "store" / "drivers" / "kp_significance.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
