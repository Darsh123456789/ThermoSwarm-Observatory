"""Is the ThermoSwarm Kp forecast (rolling origin, 2024 onwards) better than NOAA's, persistence and climatology
beyond chance? Reads store/drivers/kp_test_predictions.parquet (scripts/kp_train.py) and applies
observatory/forecast_verify.py and forecast_claims.py: Diebold-Mariano with a long lag, studentised block bootstrap
with automatic block length, Holm correction, event counts. Writes store/drivers/kp_significance.json."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory.forecast_claims import claim                               # noqa: E402
from observatory.forecast_verify import verify                              # noqa: E402


def summarise(d, n_boot=2000):
    d = d.drop_duplicates(["issue", "valid"])
    obs = d.drop_duplicates("valid").set_index("valid").y.astype(float).sort_index()
    f = d.drop(columns=["y"])
    f["noaa_kp"] = f.noaa_kp.clip(0, 9)
    r = verify(f, obs, n_boot=n_boot)
    out = dict(period=[str(d.issue.min()), str(d.issue.max())], lead_bins={})
    for b, x in r["lead_bins"].items():
        dm, boot = x["significance"]["diebold_mariano"], x["significance"]["bootstrap"]
        ev = x["storm_events"]["5"]["events"]
        row = dict(n=x["n_paired_rows"], storm_intervals=ev["n_intervals"], storm_episodes=ev["n_episodes"],
                   dm_p=dm["noaa"]["p_value"], dm_p_long=dm["noaa"]["p_value_long_lag"], auc=x["p_storm"]["auc"],
                   brier_skill=x["p_storm"]["brier_skill"], coverage80=x["probabilistic"]["interval_80"]["coverage"])
        for key, label in (("mae", "mae"), ("kp5_ours_storm_warning_heidke", "heidke"),
                           ("kp5_ours_storm_warning_equitable_threat", "ets"), ("mae_storm", "mae_storm")):
            c = boot["ours_minus_noaa"][key]
            row[label] = dict(ours_minus_noaa=c["estimate"], ci95=c["ci95"], block_days=c["block_days"])
        out["lead_bins"][b] = row
    out["claims"] = claim(r, reasons=True)        # the only place a verdict is given: corrected for all headline scores
    out["headline"] = r["headline"]
    out["storm_lead_time"] = r["storm_lead_time"]["summary"]
    return out


def main():
    out = summarise(pd.read_parquet(ROOT / "store" / "drivers" / "kp_test_predictions.parquet"))
    for name, c in out["claims"].items():
        print(name, "->", c["claim"], "; ".join(c["why_not"]))
    (ROOT / "store" / "drivers" / "kp_significance.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
