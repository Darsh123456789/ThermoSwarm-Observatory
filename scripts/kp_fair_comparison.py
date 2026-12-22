"""Is the ThermoSwarm Kp forecast better than NOAA's for a fair reason?

Model A_2021 (trained before 2022, no NOAA input) on every issue time since March 2022, on the rows
where NOAA had a forecast, compared with
  * NOAA's forecast as issued,
  * climatology (the median Kp of 2010-2021) and persistence (the last known Kp), and
repeated on issue times at most 3 h after a NOAA issue, so that neither side has fresher data.
Also shifts NOAA's valid times by -12..12 h: the error must be smallest at zero (alignment check).
Writes store/drivers/kp_fair_comparison.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from kp_train import load                                                  # noqa: E402
from observatory import kpml                                                # noqa: E402

BINS = {"0-6": (0, 6), "6-24": (6, 24), "24-48": (24, 48), "48-72": (48, 72)}


def table(Z):
    out = []
    for name, (a, b) in BINS.items():
        g = Z[(Z.lead >= a) & (Z.lead < b)]
        y = g.y.to_numpy()
        r = dict(lead_h=name, n=len(g), storm_intervals=int((y >= 5).sum()))
        for c in ("thermoswarm", "noaa_kp", "climatology", "persistence"):
            r[c] = dict(mae=float((g[c] - g.y).abs().mean()), rmse=float(((g[c] - g.y) ** 2).mean() ** 0.5),
                        bias=float((g[c] - g.y).mean()), corr=float(g[c].corr(g.y)) if g[c].std() > 0 else None)
        r["storm_warning_thermoswarm"] = kpml._det(y, np.where(g.warn, 9.0, 0.0), 5.0)
        r["storm_warning_noaa"] = kpml._det(y, g.noaa_kp.to_numpy(), 5.0)
        out.append(r)
    return out


def main():
    three, daily, H, D, F, omni_end = load()
    kp = three.kp
    T = kp.index[(kp.index >= F.issued.min().ceil("3h")) & (kp.index <= min(omni_end, kp.index.max()) - pd.Timedelta("3D"))]
    X = kpml.build(T, kp, daily.f107, H, D, F).dropna(subset=["y", "kp0", "noaa_kp"]).reset_index(drop=True)
    P = kpml.KpForecaster.load(ROOT / "models" / "kp" / "A_2021").predict(X)
    X["thermoswarm"], X["warn"] = P.q50.to_numpy(), P.storm_warning.to_numpy()
    X["climatology"], X["persistence"] = float(kp["2010":"2021"].median()), X.kp0
    shift = {}
    for s in range(-12, 13, 3):
        o = kp.reindex(F.valid + pd.Timedelta(hours=s)).to_numpy()
        shift[s] = float(np.nanmean(np.abs(F.kp_pred.to_numpy() - o)))
    res = dict(all_issue_times=table(X), within_3h_of_noaa_issue=table(X[X.noaa_age_h <= 3]), noaa_mae_by_time_shift_h=shift)
    (ROOT / "store" / "drivers" / "kp_fair_comparison.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("all_issue_times", "within_3h_of_noaa_issue"):
        for r in res[k]:
            print(k, r["lead_h"], r["n"], *(f"{c}={r[c]['mae']:.3f}" for c in ("thermoswarm", "noaa_kp", "climatology", "persistence")),
                  "HSS", r["storm_warning_thermoswarm"]["heidke"], r["storm_warning_noaa"]["heidke"])


if __name__ == "__main__":
    sys.exit(main())
