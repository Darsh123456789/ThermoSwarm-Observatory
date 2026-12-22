"""Live ThermoSwarm Kp forecast, run by the daily job (and by the space-weather job every 3 hours).

Real-time inputs: NOAA SWPC real-time solar wind (plasma and magnetic field, 7 days, 1-minute,
averaged to the hour), the GFZ Kp nowcast, NASA DONKI WSA-Enlil simulations (store/drivers/
donki_enlil.csv, refreshed every 6 hours) and NOAA's current 3-day forecast. Every forecast is logged
(store/drivers/kp_forecast_log.csv) beside NOAA's, so the two are scored prospectively as the
observed Kp arrives: a live record, not only a backtest.
"""
import numpy as np
import pandas as pd
import requests

from . import config as C
from . import kpml

PLASMA = "https://services.swpc.noaa.gov/products/solar-wind/plasma-7-day.json"
MAG = "https://services.swpc.noaa.gov/products/solar-wind/mag-7-day.json"
DST = "https://services.swpc.noaa.gov/products/kyoto-dst.json"
UA = {"User-Agent": "ThermoSwarm-Observatory (research)"}
LOG = C.STORE / "drivers" / "kp_forecast_log.csv"


def _table(url):
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    rows = r.json()
    d = pd.DataFrame(rows[1:], columns=rows[0])
    d["t"] = pd.to_datetime(d.pop(d.columns[0]))
    return d.set_index("t").apply(pd.to_numeric, errors="coerce")


def realtime_hourly():
    """Hourly solar wind in the OMNI layout (B, By_gsm, Bz_gsm, V, N, T, Pdyn, Dst)."""
    p = _table(PLASMA).rename(columns={"density": "N", "speed": "V", "temperature": "T"})
    m = _table(MAG).rename(columns={"bt": "B", "by_gsm": "By_gsm", "bz_gsm": "Bz_gsm"})
    h = pd.concat([p[["N", "V", "T"]].resample("1h").mean(), m[["B", "By_gsm", "Bz_gsm"]].resample("1h").mean()], axis=1)
    h["Pdyn"] = 1.6726e-6 * h.N * h.V ** 2
    try:
        dst = _table(DST)
        h["Dst"] = dst.iloc[:, 0].resample("1h").mean().reindex(h.index).ffill()
    except Exception:                                                    # noqa: BLE001
        h["Dst"] = np.nan
    h.index = h.index + pd.Timedelta("30min")                           # hour-average stamped at its end, like OMNI's use
    return h.dropna(how="all")


def forecast(now=None, model_dir=None):
    """Forecast table: issue, valid, lead, q10, q50, q90 (ThermoSwarm) and noaa_kp, for the next 72 h."""
    from .drivers import Drivers  # noqa: F401
    from .swpc import forecasts as noaa_forecasts
    now = pd.Timestamp(now or pd.Timestamp.now("UTC").tz_localize(None))
    issue = now.floor("3h")
    three = pd.read_csv(C.STORE / "drivers_3h.csv", index_col=0, parse_dates=True)
    daily = pd.read_csv(C.STORE / "drivers_daily.csv", index_col=0, parse_dates=True)
    kp = three.kp
    kp = kp[kp.index < issue]
    H = kpml.omni_features(realtime_hourly())
    D = None
    f = C.STORE / "drivers" / "donki_enlil.csv"
    if f.exists():
        D = pd.read_csv(f)
        for c in ("completed", "arrival"):
            D[c] = pd.to_datetime(D[c].astype(str).str.replace("Z", ""), errors="coerce")
        D = D.dropna(subset=["completed", "arrival"])
    F = noaa_forecasts()
    X = kpml.build([issue], kp.reindex(pd.date_range(kp.index.min(), issue + pd.Timedelta("3D"), freq="3h")),
                   daily.f107, H, D, F, with_target=False)
    use_noaa = X.noaa_kp.notna().all()
    md = model_dir or (C.ROOT / "models" / "kp" / ("B" if use_noaa else "A"))
    P = kpml.KpForecaster.load(md).predict(X)
    out = pd.DataFrame(dict(issue=X.issue, valid=X.valid, lead=X.lead, q10=P.q10.round(2), q50=P.q50.round(2),
                            q90=P.q90.round(2), noaa_kp=X.noaa_kp, model="B" if use_noaa else "A"))
    if "p_storm" in P:
        out["p_storm"] = P.p_storm.round(3)
        out["storm_warning"] = P.storm_warning
    return out


def log_forecast(fc):
    old = pd.read_csv(LOG, parse_dates=["issue", "valid"]) if LOG.exists() else pd.DataFrame()
    if len(old):
        old = old[old.issue != fc.issue.iloc[0]]
    pd.concat([old, fc], ignore_index=True).to_csv(LOG, index=False)


def live_scores():
    """Prospective record: every logged forecast against the observed Kp, beside NOAA's."""
    if not LOG.exists():
        return {}
    L = pd.read_csv(LOG, parse_dates=["issue", "valid"])
    three = pd.read_csv(C.STORE / "drivers_3h.csv", index_col=0, parse_dates=True)
    L["y"] = three.kp.reindex(L.valid).to_numpy()
    L = L.dropna(subset=["y"])
    if not len(L):
        return dict(forecasts=0)
    r = kpml.scores(L.y.to_numpy(), L.q50.to_numpy(), L.noaa_kp.to_numpy())
    r["forecasts"] = int(L.issue.nunique())
    r["coverage_q10_q90"] = float(((L.y >= L.q10) & (L.y <= L.q90)).mean())
    return r
