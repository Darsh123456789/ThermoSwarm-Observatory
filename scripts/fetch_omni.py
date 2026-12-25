"""NASA OMNI2 hourly solar-wind and IMF data (SPDF, public) for training the Kp forecaster.
https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_YYYY.dat (format: omni2.text).
Writes store/drivers/omni_hourly.parquet with t, B, Bz_gsm, By_gsm, V, N, T, Pdyn, Kp, Dst, F107."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{y}.dat"
COLS = {0: "year", 1: "doy", 2: "hour", 8: "B", 15: "By_gsm", 16: "Bz_gsm", 22: "T", 23: "N", 24: "V",
        28: "Pdyn", 38: "kp10", 40: "Dst", 50: "F107"}
FILL = {"B": 999.9, "By_gsm": 999.9, "Bz_gsm": 999.9, "T": 9999999.0, "N": 999.9, "V": 9999.0, "Pdyn": 99.99,
        "kp10": 99, "Dst": 99999, "F107": 999.9}


def main():
    parts = []
    for y in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1995, pd.Timestamp.now().year + 1):
        r = requests.get(URL.format(y=y), timeout=300)
        if r.status_code != 200:
            print("missing", y)
            continue
        d = pd.read_csv(io.StringIO(r.text), sep=r"\s+", header=None, usecols=list(COLS)).rename(columns=COLS)
        for c, v in FILL.items():
            d.loc[d[c] >= v * 0.999, c] = np.nan
        d["t"] = pd.to_datetime(d.year.astype(str), format="%Y") + pd.to_timedelta(d.doy - 1, "D") + pd.to_timedelta(d.hour, "h")
        d["Kp"] = d.kp10 / 10.0
        parts.append(d[["t", "B", "By_gsm", "Bz_gsm", "V", "N", "T", "Pdyn", "Kp", "Dst", "F107"]])
        print(y, len(d), flush=True)
    out = ROOT / "store" / "drivers"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).astype({c: "float32" for c in ["B", "By_gsm", "Bz_gsm", "V", "N", "T", "Pdyn", "Kp", "Dst", "F107"]}).to_parquet(out / "omni_hourly.parquet", index=False)


if __name__ == "__main__":
    sys.exit(main())
