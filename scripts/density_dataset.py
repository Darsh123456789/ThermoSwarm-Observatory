"""Phase 3a: in-situ thermosphere densities for training and testing the density model.

Downloads accelerometer- and orbit-derived neutral densities through VirES (SWARM_TOKEN) for
CHAMP (2000-2010), GRACE (2002-2017), GRACE-FO (2018-) and Swarm A/B/C (2014-), at 5-minute
sampling, adds NRLMSIS 2.1 with observed drivers and the 3-hourly Kp history, and writes one
parquet file per satellite to $DENSITY_OUT (uploaded as the release asset 'density-data').

Columns: t, sat, lat, lon, alt_km, lst_h, rho (kg/m3), rho_msis (kg/m3), f107, f107a, kp, kp_max24, ap24
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                        # noqa: E402
from observatory.drivers import parse_gfz                                # noqa: E402

GFZ_ALL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
PRODUCTS = {  # satellite -> (VirES collection, density variable, first day, last day)
    "CHAMP": ("CH_OPER_DNS_ACC_2_", "density", "2000-08-01", "2010-09-04"),
    "GRACE-A": ("GR_OPER_DNS1ACC_2_", "density", "2002-04-04", "2017-06-29"),
    "GRACE-FO-1": ("GF_OPER_DNS1ACC_2_", "density", "2018-05-29", "2026-12-01"),
    "Swarm-A": ("SW_OPER_DNSAPOD_2_", "density", "2014-07-15", "2026-12-01"),
    "Swarm-B": ("SW_OPER_DNSBPOD_2_", "density", "2014-07-15", "2026-12-01"),
    "Swarm-C": ("SW_OPER_DNSCACC_2_", "density", "2014-07-15", "2026-12-01"),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(collection, var, start, end, token, step="PT300S"):
    from viresclient import SwarmRequest
    out = []
    t = pd.Timestamp(start)
    while t < pd.Timestamp(end):
        t2 = min(t + pd.DateOffset(months=3), pd.Timestamp(end))
        for attempt in range(3):
            try:
                req = SwarmRequest(url="https://vires.services/ows", token=token)
                req.set_collection(collection)
                req.set_products(measurements=[var], sampling_step=step)
                d = req.get_between(t.to_pydatetime(), t2.to_pydatetime(), show_progress=False, asynchronous=True)
                df = d.as_dataframe()
                if len(df):
                    out.append(pd.DataFrame(dict(t=pd.DatetimeIndex(df.index).tz_localize(None), lat=df.Latitude.to_numpy(),
                                                 lon=df.Longitude.to_numpy(), radius=df.Radius.to_numpy(),
                                                 rho=df[var].to_numpy())))
                break
            except Exception as ex:                                      # noqa: BLE001
                msg = str(ex)
                if "No data" in msg or "not available" in msg.lower():
                    break
                log(collection, t.date(), "retry", attempt, msg[:160])
                time.sleep(30)
        t = t2
    if not out:
        return pd.DataFrame()
    df = pd.concat(out).dropna()
    return df[(df.rho > 0) & (df.rho < 1e-8)].drop_duplicates("t").reset_index(drop=True)


def geodetic_alt_km(lat_gc_deg, radius_m):
    """Geodetic altitude from geocentric latitude and radius (WGS84, accurate to ~10 m in LEO)."""
    a, f = 6378.137, 1 / 298.257223563
    lat = np.radians(lat_gc_deg)
    r = radius_m / 1e3
    rho_e = a * (1 - f * np.sin(lat) ** 2)               # ellipsoid radius at that latitude (approx.)
    return r - rho_e


def add_drivers(df, three, daily):
    d = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D")).ffill()
    day = df.t.dt.floor("D")
    prev = day - pd.Timedelta("1D")
    df["f107"] = d.f107.reindex(prev).to_numpy()
    f107c = d.f107.rolling(81, min_periods=27).mean()       # trailing, as in operation (drivers.parse_gfz)
    df["f107a"] = f107c.reindex(day).to_numpy()
    kp = three.kp
    df["kp"] = kp.reindex(df.t.dt.floor("3h")).to_numpy()
    k24 = kp.rolling(8, min_periods=1).max()
    a24 = three.ap.rolling(8, min_periods=1).mean()
    df["kp_max24"] = k24.reindex(df.t.dt.floor("3h")).to_numpy()
    df["ap24"] = a24.reindex(df.t.dt.floor("3h")).to_numpy()
    return df


def add_msis(df, three):
    import pymsis
    ap = three.ap
    idx = df.t.dt.floor("3h")
    daily_ap = ap.resample("D").mean()
    aps = np.c_[daily_ap.reindex(df.t.dt.floor("D")).to_numpy(), ap.reindex(idx).to_numpy(),
                ap.shift(1).reindex(idx).to_numpy(), ap.shift(2).reindex(idx).to_numpy(), ap.shift(3).reindex(idx).to_numpy(),
                ap.rolling(8).mean().shift(4).reindex(idx).to_numpy(), ap.rolling(8).mean().shift(12).reindex(idx).to_numpy()]
    ok = np.isfinite(aps).all(1) & np.isfinite(df.f107) & np.isfinite(df.f107a)
    rho = np.full(len(df), np.nan)
    sub = df[ok]
    for a in range(0, len(sub), 200_000):
        s = sub.iloc[a:a + 200_000]
        out = pymsis.calculate(s.t.to_numpy().astype("datetime64[us]"), s.lon.to_numpy(), s.lat_gd.to_numpy(), s.alt_km.to_numpy(),
                               f107s=s.f107.to_numpy(), f107as=s.f107a.to_numpy(), aps=aps[ok][a:a + 200_000], version=2.1,
                               geomagnetic_activity=C.MSIS_AP_MODE)
        rho[np.where(ok)[0][a:a + 200_000]] = out[:, 0]
    df["rho_msis"] = rho
    return df


def main():
    out = Path(os.environ.get("DENSITY_OUT", "/tmp/density"))
    out.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    r = requests.get(GFZ_ALL, timeout=300)
    r.raise_for_status()
    three, daily = parse_gfz(r.text)
    for sat, (col, var, a, b) in PRODUCTS.items():
        if only and sat not in only:
            continue
        log(sat, col, a, b)
        df = fetch(col, var, a, b, os.environ["SWARM_TOKEN"])
        if df.empty:
            log(sat, "no data")
            continue
        df["alt_km"] = geodetic_alt_km(df.lat, df.radius)
        # geodetic latitude for MSIS (small correction from geocentric)
        df["lat_gd"] = np.degrees(np.arctan(np.tan(np.radians(df.lat)) / (1 - 1 / 298.257223563) ** 2))
        df["lst_h"] = ((df.t - df.t.dt.floor("D")).dt.total_seconds() / 3600 + df.lon / 15) % 24
        df = add_drivers(df, three, daily)
        df = add_msis(df, three)
        df["sat"] = sat
        cols = ["t", "sat", "lat", "lat_gd", "lon", "alt_km", "lst_h", "rho", "rho_msis", "f107", "f107a", "kp", "kp_max24", "ap24"]
        df = df[cols].astype({c: "float32" for c in cols if c not in ("t", "sat")})
        df.to_parquet(out / f"{sat}.parquet", index=False)
        log(sat, len(df), "rows", f"{df.t.min()} - {df.t.max()}",
            "median log10(rho/msis):", float(np.nanmedian(np.log10(df.rho / df.rho_msis))))


if __name__ == "__main__":
    main()
