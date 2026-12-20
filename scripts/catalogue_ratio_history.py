"""Phase 3c data: the catalogue's own density signal, 2022-2025, for assimilation into the density model.

For the ThermoSwarm sensor network (store/network.csv, about 1,100 debris and rocket bodies at
200-800 km), every pair of public element sets 1-3 days apart gives an orbit-averaged density ratio
R = rho_true / rho_MSIS relative to the object's own quiet-time baseline (observatory/sensors.py,
as in the ThermoSwarm paper). This job computes those ratios for 2022-2025 and summarises them as a
causal nowcast: for each 3-hour slot and 25-km altitude band, the median R of intervals that ENDED in
the previous 24 hours (what an operator would have known at that time).

Writes store/density/catalogue_ratio_bands.parquet (band x slot series; no element sets).
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory.drivers import Drivers, parse_gfz                      # noqa: E402
from observatory.ingest import _omm_to_rows                             # noqa: E402
from observatory.sensors import calibrate_causal, make_intervals, quality_control   # noqa: E402
from observatory.spacetrack import SpaceTrack                           # noqa: E402

GFZ_ALL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
OUT = ROOT / "store" / "density"
START, END = os.environ.get("CAT_START", "2021-11-01"), os.environ.get("CAT_END", "2026-01-01")
BANDS = np.arange(250, 676, 25)
_DRV = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _init(three, daily):
    global _DRV
    _DRV = Drivers(three, daily)


def _chunk(els):
    return make_intervals(els, _DRV)


def band_series(iv):
    """Causal 3-hourly nowcast per altitude band: median R of intervals ending in the last 24 h."""
    iv = iv.assign(band=np.digitize(iv.alt, BANDS) - 1)
    iv = iv[(iv.band >= 0) & (iv.band < len(BANDS) - 1)]
    slots = pd.date_range(pd.Timestamp(START).ceil("D") + pd.Timedelta("30D"), END, freq="3h")
    t2 = iv.t2.to_numpy()
    rows = []
    for b, g in iv.groupby("band"):
        g = g.sort_values("t2")
        tt, rr = g.t2.to_numpy(), g.R.to_numpy()
        lo = np.searchsorted(tt, (slots - pd.Timedelta("24h")).to_numpy(), side="right")
        hi = np.searchsorted(tt, slots.to_numpy(), side="right")
        for s, a, z in zip(slots, lo, hi):
            if z - a >= 3:
                x = rr[a:z]
                rows.append(dict(t=s, band_lo_km=int(BANDS[b]), n=int(z - a), R_med=float(np.median(x)),
                                 R_q25=float(np.quantile(x, .25)), R_q75=float(np.quantile(x, .75))))
    del t2
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(ROOT / "store" / "network.csv").norad.astype(int).tolist()
    r = requests.get(GFZ_ALL, timeout=300)
    r.raise_for_status()
    three, daily = parse_gfz(r.text)
    st = SpaceTrack()
    parts = []
    for a, b in zip(pd.date_range(START, END, freq="6MS")[:-1], pd.date_range(START, END, freq="6MS")[1:]):
        h = st.gp_history(ids, f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}",
                          predicates="NORAD_CAT_ID,EPOCH,TLE_LINE1,TLE_LINE2,MEAN_MOTION,ECCENTRICITY")
        if len(h):
            h = h.rename(columns={"norad": "NORAD_CAT_ID"})
            parts.append(_omm_to_rows(h.to_dict("records")))
        log(a.date(), "element sets", len(h))
    st.close()
    els = pd.concat(parts, ignore_index=True)
    els = quality_control(els)
    log("after quality control:", len(els), "element sets,", els.norad.nunique(), "objects")
    groups = [g for _, g in els.groupby("norad")]
    chunks = [pd.concat(groups[k::64]) for k in range(64)]
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 4, initializer=_init, initargs=(three, daily)) as ex:
        iv = pd.concat([c for c in ex.map(_chunk, chunks) if len(c)], ignore_index=True)
    log("intervals", len(iv))
    _init(three, daily)
    iv["quiet"] = iv.ap_max_lead <= 15
    cal = calibrate_causal(iv)
    log("calibrated intervals", len(cal))
    bs = band_series(cal)
    bs.to_parquet(OUT / "catalogue_ratio_bands.parquet", index=False)
    log("band slots", len(bs), "objects used", cal.norad.nunique())


if __name__ == "__main__":
    main()
