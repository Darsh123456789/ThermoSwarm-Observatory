"""Data for developing and scoring the trajectory predictor: for every truth window, the truth
satellites' element-set history (5 days before the window to its end) and their precise orbits in TEME
(5 days before to 7 days after), plus the GFZ space-weather history. Written to $OUT as parquet; the
workflow keeps them as assets of the private release 'predictor-data'."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import truth as T                                       # noqa: E402
from observatory.spacetrack import SpaceTrack                            # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from truth_validation import GFZ_ALL, HOLDOUT_WINDOWS, WINDOWS, truth_for  # noqa: E402

HOLDOUT = os.environ.get("HOLDOUT", "0") in ("1", "2")      # docs/predictor_holdout_plan.md

LEAD_IN = pd.Timedelta("5D")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    out = Path(os.environ.get("OUT", "/tmp/predictor_data"))
    out.mkdir(parents=True, exist_ok=True)
    gfz = out / "gfz_kp_ap_f107.txt"
    for k in range(5):
        try:
            r = requests.get(GFZ_ALL, timeout=(20, 120))
            r.raise_for_status()
            gfz.write_text(r.text)
            break
        except requests.RequestException as ex:
            log("GFZ:", type(ex).__name__)
            time.sleep(20 * (k + 1))
    else:                                            # copy restored from the previous data cache, if recent enough
        last = [x for x in gfz.read_text().splitlines() if x.strip() and not x.startswith("#")][-1].split()[:3]
        if pd.Timestamp("-".join(last)) < pd.Timestamp("2026-10-25"):
            raise SystemExit("GFZ unreachable and the cached Kp history ends too early")
        log("GFZ unreachable; using the cached history to", last)
    st = SpaceTrack()
    cdse = T.cdse_token(os.environ["COPERNICUS_USER"], os.environ["COPERNICUS_PASS"])
    sats = dict(T.TRUTH_SATS)
    try:
        s1c = st.query(f"class/satcat/INTLDES/{T.SENTINEL_1C_INTLDES}/format/json")
        sats[int(s1c[0]["NORAD_CAT_ID"])] = ("Sentinel-1C", "cdse", "S1C")
    except Exception as ex:                                              # noqa: BLE001
        log("Sentinel-1C lookup failed:", ex)
    everything = {**sats, **T.HOLDOUT_SATS}
    for k, (label, a, b, kind) in enumerate(WINDOWS + HOLDOUT_WINDOWS if HOLDOUT else WINDOWS):
        if HOLDOUT:                                  # unseen satellites everywhere, all satellites in unseen periods
            sats = T.HOLDOUT_SATS if k < len(WINDOWS) else everything
            if os.environ["HOLDOUT"] == "2":
                sats = T.HOLDOUT2_SATS
        t0, t1 = pd.Timestamp(a) - LEAD_IN, pd.Timestamp(b) + pd.Timedelta("1D")
        tles = st.gp_history(sorted(sats), f"{t0:%Y-%m-%d}", f"{t1:%Y-%m-%d}",
                             predicates="NORAD_CAT_ID,EPOCH,TLE_LINE1,TLE_LINE2")
        tles["window"] = label
        tles.to_parquet(out / f"w{k}_tles.parquet", index=False)
        parts = []
        for norad, (name, src, prod) in sats.items():
            if prod == "S1C" and t0 < pd.Timestamp("2024-12-10"):
                continue
            try:
                df = truth_for(norad, src, prod, t0 - pd.Timedelta("1h"), t1 + pd.Timedelta("7D"), cdse)
            except Exception as ex:                                      # noqa: BLE001
                log(label, name, "truth failed:", ex)
                continue
            if len(df) < 100:
                continue
            df = df.iloc[::2] if np.median(np.diff(df.t.to_numpy()).astype("timedelta64[s]").astype(float)) < 45 else df
            tr = T.truth_teme(df)
            parts.append(pd.DataFrame(dict(sat=name, norad=norad, t=tr["t"],
                                           rx=tr["r"][:, 0], ry=tr["r"][:, 1], rz=tr["r"][:, 2],
                                           vx=tr["v"][:, 0], vy=tr["v"][:, 1], vz=tr["v"][:, 2])))
            log(label, name, "truth", len(df))
        if parts:
            pd.concat(parts, ignore_index=True).to_parquet(out / f"w{k}_truth.parquet", index=False)
        log(label, "element sets", len(tles))
    st.close()


if __name__ == "__main__":
    sys.exit(main())
