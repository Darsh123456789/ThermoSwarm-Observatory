"""Score the course-deviation monitor on real manoeuvres of operator satellites.

Truth: the operators' own orbits (CelesTrak SupGP, one snapshot per day, store/operators/
supgp_history.parquet). A manoeuvre is a change in semi-major axis between consecutive operator orbits
larger than drag can explain (MIN_DA_M, after removing the satellite's median decay rate).
Detections: the daily deviation tests of the watch-list satellites (store/predictor/deviation_tests.parquet).
A test covers the interval from its fit epoch to fit epoch + 2.5 days.

Writes store/predictor/operator_manoeuvre_score.json: detection rate of true manoeuvres inside tested
intervals, false-alarm rate on intervals with no manoeuvre, and detection delay."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                        # noqa: E402

MU = 398600.4418
MIN_DA_M = 200.0
WIN_D = 2.5


def manoeuvres(H):
    out = []
    for n, g in H.sort_values("epoch_jd").groupby("norad"):
        if len(g) < 3:
            continue
        a = (MU / (g.n_rev_day.to_numpy() * 2 * np.pi / 86400) ** 2) ** (1 / 3) * 1e3
        t = g.epoch_jd.to_numpy()
        rate = np.diff(a) / np.maximum(np.diff(t), 1e-3)
        base = np.median(rate)
        for k in range(len(rate)):
            da = (rate[k] - base) * (t[k + 1] - t[k])
            if abs(da) > MIN_DA_M:
                out.append(dict(norad=int(n), t0=float(t[k]), t1=float(t[k + 1]), da_m=float(da)))
    return pd.DataFrame(out)


def main():
    H = pd.read_parquet(C.STORE / "operators" / "supgp_history.parquet")
    T = pd.read_parquet(C.STORE / "predictor" / "deviation_tests.parquet")
    T = T[T.watch]
    M = manoeuvres(H)
    rows = []
    for t in T.itertuples():
        lo, hi = t.fit_jd0, t.fit_jd0 + WIN_D
        cov = H[(H.norad == t.norad)]
        if cov.epoch_jd.min() > lo or cov.epoch_jd.max() < hi - 1:
            continue                                        # operator truth does not cover this test
        m = M[(M.norad == t.norad) & (M.t1 > lo) & (M.t0 < hi)] if len(M) else M
        rows.append(dict(norad=t.norad, man=len(m) > 0, deviated=t.deviated,
                         delay_d=(t.first_dev_jd - m.t0.min()) if (len(m) and t.deviated) else np.nan))
    R = pd.DataFrame(rows)
    res = dict(tests=int(len(R)), manoeuvre_tests=int(R.man.sum()) if len(R) else 0,
               detection_rate=float(R[R.man].deviated.mean()) if len(R) and R.man.any() else None,
               false_alarm_rate=float(R[~R.man].deviated.mean()) if len(R) and (~R.man).any() else None,
               median_delay_d=float(R.delay_d.median()) if len(R) and R.delay_d.notna().any() else None,
               truth_manoeuvres=int(len(M)), min_da_m=MIN_DA_M)
    (C.STORE / "predictor" / "operator_manoeuvre_score.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    sys.exit(main())
