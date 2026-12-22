"""Which element-set information should the orbit fit use? Development experiment on the ORIGINAL
periods and satellites only (never the held-out ones). $OUT gets one row per epoch, configuration and lead."""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ONLY_FCST", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np                                                        # noqa: E402
import pandas as pd                                                       # noqa: E402
from concurrent.futures import ProcessPoolExecutor                        # noqa: E402
from sgp4.api import Satrec                                               # noqa: E402

import predictor_validation as V                                          # noqa: E402
from observatory import predictor as P                                    # noqa: E402
from observatory.density_ml import DensityModel                           # noqa: E402
from truth_validation import WINDOWS                                      # noqa: E402

def _c(back, sig, span=3.0, fwd=0.0, per=6):
    return dict(span_days=span, obs=dict(back_revs=back, fwd_revs=0.5, per_set=per, last_fwd_days=fwd), sigT_per_day=sig)


CONFIGS = {
    "now": dict(span_days=3.0),
    "b2_s1": _c(2, 1.0), "b4_s0.5": _c(4, 0.5), "b4_s1": _c(4, 1.0), "b4_s2": _c(4, 2.0),
    "b8_s1": _c(8, 1.0), "b8_s2": _c(8, 2.0),
    "b4_s1_span5": _c(4, 1.0, 5.0), "b4_s1_span2": _c(4, 1.0, 2.0),
    "b4_s1_f0.25": _c(4, 1.0, 3.0, 0.25), "b4_s1_f0.5": _c(4, 1.0, 3.0, 0.5),
}
LEADS = np.array([0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 6.95])
DATA = os.environ.get("DATA", "/tmp/pdata")


def one(a):
    k, sat, norad, i = a
    tl = pd.read_parquet(f"{DATA}/w{k}_tles.parquet")
    tl["epoch"] = pd.to_datetime(tl.epoch)
    tl = tl[tl.norad == norad].sort_values("epoch").reset_index(drop=True)
    truth = pd.read_parquet(f"{DATA}/w{k}_truth.parquet", filters=[("norad", "==", norad)]).reset_index(drop=True)
    drv = V.load_drivers(DATA)
    model = DensityModel.load(str(ROOT / "models" / "density"))
    jt, rt, vt = V.truth_arrays(truth)
    e = tl.loc[i]
    s = Satrec.twoline2rv(e.TLE_LINE1, e.TLE_LINE2)
    jd0 = s.jdsatepoch + s.jdsatepochF
    sel = np.unique(np.clip(np.searchsorted(jt, jd0 + LEADS), 0, len(jt) - 1))
    sel = sel[(jt[sel] > jd0) & (np.min(np.abs(jt[sel][:, None] - (jd0 + LEADS)[None]), axis=1) < 0.01)]
    jq = jt[sel]
    if len(jq) < 5:
        return pd.DataFrame()
    drf = P.drivers_forecast(drv, jd0, V.FCST)

    def fn(env):
        m, lo, hi = V.ml_multiplier(model, env, drf)
        return m, (hi - lo) / 3.29
    out = {"sgp4": s.sgp4_array(np.floor(jq), jq - np.floor(jq))[1]}
    rows, t0 = [], {}
    for name, c in CONFIGS.items():
        t = time.time()
        h = tl[(tl.epoch <= e.epoch) & (tl.epoch >= e.epoch - pd.Timedelta(days=c["span_days"]))]
        if len(h) < 3:
            return pd.DataFrame()
        try:
            f = P.fit_orbit(list(zip(h.TLE_LINE1, h.TLE_LINE2)), drf, horizon_days=7.05, mult_fn=fn, **c)
            tt, st = f.predict((jq[-1] - jd0) * 86400 + 120, mult=f.extra[0][None])
            out[name] = P.hermite(tt, st, (jq - jd0) * 86400)[:, 0]
        except Exception as ex:                                            # noqa: BLE001
            print(name, sat, e.epoch, type(ex).__name__, str(ex)[:100], flush=True)
        t0[name] = time.time() - t
    for name, r in out.items():
        R, T_, N = V.errors_at(jq, r, jt[sel], rt[sel], vt[sel])
        rows.append(pd.DataFrame(dict(window=WINDOWS[k][0], w=k, kind=WINDOWS[k][3], sat=sat, epoch_jd=jd0, config=name,
                                      lead_days=jq - jd0, dR=R, dT=T_, dN=N, s=t0.get(name, 0))))
    return pd.concat(rows)


def main():
    every, off = int(os.environ.get("EVERY", "10")), int(os.environ.get("OFFSET", "0"))
    only = os.environ.get("CONFIGS_ONLY")
    if only:
        for c in list(CONFIGS):
            if c not in only.split(","):
                CONFIGS.pop(c)
    jobs = []
    for k, w in enumerate(WINDOWS):
        tl = pd.read_parquet(f"{DATA}/w{k}_tles.parquet")
        tl["epoch"] = pd.to_datetime(tl.epoch)
        names = pd.read_parquet(f"{DATA}/w{k}_truth.parquet", columns=["norad", "sat"]).drop_duplicates()
        for r in names.itertuples():
            g = tl[tl.norad == r.norad].sort_values("epoch").reset_index(drop=True)
            idx = g.index[(g.epoch >= pd.Timestamp(w[1])) & (g.epoch < pd.Timestamp(w[2]) + pd.Timedelta("1D"))]
            jobs += [(k, r.sat, r.norad, i) for i in idx[off::every]]
    print("epochs", len(jobs), flush=True)
    out = os.environ.get("OUT", "/tmp/fit_exp.parquet")
    parts = []
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count() or 2))) as ex:
        for n, p in enumerate(ex.map(one, jobs)):
            parts.append(p)
            if n % 10 == 9:
                pd.concat(parts).to_parquet(out, index=False)
                print(n + 1, flush=True)
    pd.concat(parts).to_parquet(out, index=False)


if __name__ == "__main__":
    main()
