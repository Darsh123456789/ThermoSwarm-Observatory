"""Live ThermoSwarm Kp forecast, run by the daily job (and by the space-weather job every 3 hours).

Real-time inputs: NOAA SWPC real-time solar wind (plasma and magnetic field, 7 days, 1-minute,
averaged to the hour), the GFZ Kp nowcast, NASA DONKI WSA-Enlil simulations (store/drivers/
donki_enlil.csv, refreshed every 6 hours) and NOAA's current 3-day forecast. Every forecast is logged
(store/drivers/kp_forecast_log.csv) beside NOAA's, so the two are scored prospectively as the
observed Kp arrives: a live record, not only a backtest.
"""
import hashlib

import numpy as np
import pandas as pd
import requests

from . import config as C
from . import kpml

# NOAA SWPC real-time solar wind (replacement products since April 2026, SCN 26-21): 1-minute data
# for the last day, one row per spacecraft source with an "active" flag
WIND = "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json"
MAG = "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json"
DST = "https://services.swpc.noaa.gov/products/kyoto-dst.json"
UA = {"User-Agent": "ThermoSwarm-Observatory (research)"}
LOG = C.STORE / "drivers" / "kp_forecast_log.csv"


def _records(url):
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    d = pd.DataFrame(r.json())
    if "active" in d:
        d = d[d.active.astype(bool)]
    d["t"] = pd.to_datetime(d.time_tag)
    return d.set_index("t").sort_index()


def _dst(url):
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    j = r.json()
    d = pd.DataFrame(j[1:], columns=j[0]) if isinstance(j, list) and j and isinstance(j[0], list) else pd.DataFrame(j)
    d["t"] = pd.to_datetime(d.time_tag)
    return pd.to_numeric(d.set_index("t").dst, errors="coerce")


def merge_hourly(old, new):
    """New hours replace stored ones, except the first new hour: the 1-day file starts inside it, so a
    stored average of the whole hour is better."""
    keep = old.index.isin(new.index[:1]) | ~old.index.isin(new.index)
    old = old[keep]
    return pd.concat([old, new[~new.index.isin(old.index)]]).sort_index()


def realtime_hourly():
    """Hourly solar wind in the OMNI layout (B, By_gsm, Bz_gsm, V, N, T, Pdyn, Dst) from the last
    day of real-time 1-minute data, appended to a store that keeps every hour: the only record of what a
    live forecast could know (OMNI is cleaned afterwards)."""
    w = _records(WIND).rename(columns={"proton_density": "N", "proton_speed": "V", "proton_temperature": "T"})
    m = _records(MAG).rename(columns={"bt": "B", "by_gsm": "By_gsm", "bz_gsm": "Bz_gsm"})
    num = lambda d, cols: d[cols].apply(pd.to_numeric, errors="coerce")
    h = pd.concat([num(w, ["N", "V", "T"]).resample("1h").mean(), num(m, ["B", "By_gsm", "Bz_gsm"]).resample("1h").mean()], axis=1)
    h["Pdyn"] = 1.6726e-6 * h.N * h.V ** 2
    try:
        h["Dst"] = _dst(DST).resample("1h").mean().reindex(h.index).ffill()
    except Exception:                                                    # noqa: BLE001
        h["Dst"] = np.nan
    # an hour is labelled by its start, as in OMNI: kpml.build reads label T - 1h, i.e. T-1h .. T
    store = C.STORE / "drivers" / "rtsw_hourly.csv"
    if store.exists():
        h = merge_hourly(pd.read_csv(store, index_col=0, parse_dates=True), h)
    store.parent.mkdir(parents=True, exist_ok=True)
    h.to_csv(store)
    return h[h.index > h.index.max() - pd.Timedelta("30D")].dropna(how="all")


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
    # the newest interval can still be missing from the nowcast: carry the last known Kp (at most 6 h)
    kp = kp.reindex(pd.date_range(kp.index.min(), issue - pd.Timedelta("3h"), freq="3h")).ffill(limit=2)
    X = kpml.build([issue], kp,
                   daily.f107, H, D, F, with_target=False)
    # model B was trained and scored on the leads NOAA covers (never all 72 h): use it there, A elsewhere
    use_noaa = X.noaa_kp.notna().to_numpy() & (model_dir is None)
    P = kpml.KpForecaster.load(model_dir or C.ROOT / "models" / "kp" / "A").predict(X)
    if use_noaa.any():
        PB = kpml.KpForecaster.load(C.ROOT / "models" / "kp" / "B").predict(X)
        P = PB.where(pd.Series(use_noaa, index=PB.index), P)
    out = pd.DataFrame(dict(issue=X.issue, valid=X.valid, lead=X.lead, q10=P.q10.round(2), q50=P.q50.round(2),
                            q90=P.q90.round(2), noaa_kp=X.noaa_kp, model=np.where(use_noaa, "B", "A")))
    # XGBoost accepts missing values, so a frozen feed would otherwise give a normal-looking forecast
    out["missing_inputs"] = ",".join(k for k, c in (("kp", "kp0"), ("solar_wind", "V_1"), ("magnetic_field", "Bz_gsm_1")) if X[c].isna().any())
    out["made_at"] = pd.Timestamp.now("UTC").tz_localize(None).floor("s")
    out["noaa_issued"] = F[F.issued <= issue].issued.max() if len(F) else pd.NaT
    out["model_id"] = "/".join(model_id(C.ROOT / "models" / "kp" / m) for m in ("A", "B")) if model_dir is None else "custom"
    if "p_storm" in P:
        out["p_storm"] = P.p_storm.round(3)
        out["storm_warning"] = P.storm_warning
    return out


def model_id(folder):
    """Short fingerprint of a model's files, so that the live record says which model made a forecast."""
    h = hashlib.sha256()
    for f in sorted(folder.glob("*")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:8]


def log_forecast(fc):
    """Append-only: the first forecast of an issue time stands. A later run knows more, and replacing the
    row would flatter the live record."""
    old = pd.read_csv(LOG, parse_dates=["issue", "valid"]) if LOG.exists() else pd.DataFrame()
    if len(old) and (old.issue == fc.issue.iloc[0]).any():
        return False
    pd.concat([old, fc], ignore_index=True).to_csv(LOG, index=False)
    return True


def live_scores():
    """Prospective record: every logged forecast against the observed Kp, beside NOAA's."""
    if not LOG.exists():
        return {}
    L = pd.read_csv(LOG, parse_dates=["issue", "valid"]).drop_duplicates(["issue", "valid"])      # the first one stands
    three = pd.read_csv(C.STORE / "drivers_3h.csv", index_col=0, parse_dates=True)
    L["y"] = three.kp.reindex(L.valid).to_numpy()
    L = L.dropna(subset=["y"])
    if not len(L):
        return dict(forecasts=0)
    r = kpml.scores(L.y.to_numpy(), L.q50.to_numpy(), L.noaa_kp.to_numpy())
    r["forecasts"] = int(L.issue.nunique())
    r["coverage_q10_q90"] = float(((L.y >= L.q10) & (L.y <= L.q90)).mean())
    return r
