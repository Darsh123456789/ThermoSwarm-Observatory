"""Ground-truth orbits: what element-set predictions really get wrong.

The element-set error model was calibrated by comparing each prediction with the *next* element set,
which has errors of its own. This module replaces that proxy with precise orbits, accurate to
centimetres or decimetres, for satellites spread over the LEO altitudes:

* ESA Swarm A/B/C (about 430-510 km): positions from the Level 1b magnetic products via VirES
  (SWARM_TOKEN); they come from the Swarm precise orbit determination.
* GRACE-FO (about 490 km), CHAMP and GRACE: positions carried by their accelerometer density
  products via VirES.
* Copernicus Sentinel-1 (about 693 km): precise orbit ephemerides (AUX_POEORB) from the Copernicus
  Data Space Ecosystem (COPERNICUS_USER/PASS).

Every truth source is converted to TEME, the frame SGP4 works in, and errors are resolved into
radial / along-track / cross-track (RTN) components of the truth orbit.
"""
import io
import re
import zipfile

import numpy as np
import pandas as pd
import requests
from scipy.interpolate import CubicSpline
from sgp4.api import Satrec

UA = {"User-Agent": "ThermoSwarm-Observatory truth orbits (research)"}
CDSE_TOKEN = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_DOWNLOAD = "https://zipper.dataspace.copernicus.eu/odata/v1/Products({id})/$value"

# NORAD number -> (label, source, product). Sentinel-1C's number is resolved from its launch designator.
TRUTH_SATS = {
    39452: ("Swarm A", "vires", "SW_OPER_MAGA_LR_1B"),
    39451: ("Swarm B", "vires", "SW_OPER_MAGB_LR_1B"),
    39453: ("Swarm C", "vires", "SW_OPER_MAGC_LR_1B"),
    43476: ("GRACE-FO 1", "vires", "GF_OPER_DNS1ACC_2_"),
    39634: ("Sentinel-1A", "cdse", "S1A"),
}
# held-out satellites (docs/predictor_holdout_plan.md): never used to tune the predictor
HOLDOUT_SATS = {
    42063: ("Sentinel-2B", "extra", "S2B"),
    60989: ("Sentinel-2C", "extra", "S2C"),
    41335: ("Sentinel-3A", "extra", "S3A"),
    43437: ("Sentinel-3B", "extra", "S3B"),
}
# second held-out set (docs/predictor_holdout_plan_2.md), NASA CDDIS
HOLDOUT2_SATS = {
    41240: ("Jason-3", "cddis", "ja3"),
    46984: ("Sentinel-6A", "cddis", "s6a"),
    54754: ("SWOT", "cddis", "swo"),
    36508: ("CryoSat-2", "cddis", "cs2"),
    39086: ("SARAL", "cddis", "srl"),
    46469: ("HY-2C", "cddis", "h2c"),
    48621: ("HY-2D", "cddis", "h2d"),
}
SENTINEL_1C_INTLDES = "2024-235A"


# ---------------------------------------------------------------- frames

def ecef_to_teme(t, r_ecef_m):
    """ITRS (Earth-fixed) positions in metres -> TEME positions in km (astropy, IERS-A)."""
    from astropy import units as u
    from astropy.coordinates import ITRS, TEME, CartesianRepresentation
    from astropy.time import Time
    tt = Time(pd.DatetimeIndex(t).to_pydatetime(), scale="utc")
    itrs = ITRS(CartesianRepresentation(r_ecef_m[:, 0] * u.m, r_ecef_m[:, 1] * u.m, r_ecef_m[:, 2] * u.m), obstime=tt)
    teme = itrs.transform_to(TEME(obstime=tt))
    return np.c_[teme.x.to_value(u.km), teme.y.to_value(u.km), teme.z.to_value(u.km)]


def with_velocity(t, r_km):
    """Velocity (km/s) by a cubic spline through positions sampled every few tens of seconds.
    Gaps over 5 minutes split the spline."""
    s = (pd.DatetimeIndex(t) - pd.DatetimeIndex(t)[0]).total_seconds().to_numpy()
    v = np.full_like(r_km, np.nan)
    cut = np.r_[0, np.where(np.diff(s) > 300)[0] + 1, len(s)]
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a >= 4:
            v[a:b] = CubicSpline(s[a:b], r_km[a:b], axis=0)(s[a:b], 1)
    return v


def rtn_basis(r, v):
    rh = r / np.linalg.norm(r, axis=1, keepdims=True)
    h = np.cross(r, v)
    nh = h / np.linalg.norm(h, axis=1, keepdims=True)
    th = np.cross(nh, rh)
    return rh, th, nh


# ---------------------------------------------------------------- sources

def vires_positions(collection, start, end, token, step="PT30S"):
    """Positions (ITRS, m) from any VirES collection; every collection carries Latitude, Longitude
    (geocentric, deg) and Radius (m)."""
    from viresclient import SwarmRequest
    req = SwarmRequest(url="https://vires.services/ows", token=token)
    req.set_collection(collection)
    meas = ["F"] if "MAG" in collection else ["density"]
    req.set_products(measurements=meas, sampling_step=step)
    data = req.get_between(pd.Timestamp(start).to_pydatetime(), pd.Timestamp(end).to_pydatetime(),
                           show_progress=False, asynchronous=True)
    df = data.as_dataframe()
    if df.empty:
        return pd.DataFrame(columns=["t", "x", "y", "z"])
    lat, lon, rad = np.radians(df.Latitude.to_numpy()), np.radians(df.Longitude.to_numpy()), df.Radius.to_numpy()
    out = pd.DataFrame(dict(t=pd.DatetimeIndex(df.index).tz_localize(None),
                            x=rad * np.cos(lat) * np.cos(lon), y=rad * np.cos(lat) * np.sin(lon), z=rad * np.sin(lat)))
    return out.dropna().drop_duplicates("t").sort_values("t").reset_index(drop=True)


def cdse_token(user, password):
    r = requests.post(CDSE_TOKEN, data=dict(grant_type="password", username=user, password=password,
                                             client_id="cdse-public"), headers=UA, timeout=60)
    r.raise_for_status()
    return r.json()["access_token"]


def parse_eof(text):
    """Sentinel precise orbit file (Earth Explorer XML): UTC time and ITRF position (m)."""
    t = re.findall(r"<UTC>UTC=([0-9T:\-\.]+)</UTC>", text)
    xyz = [re.findall(rf"<{c} unit=\"m\">([-0-9\.E+]+)</{c}>", text) for c in ("X", "Y", "Z")]
    n = min(len(t), *(len(a) for a in xyz))
    return pd.DataFrame(dict(t=pd.to_datetime(t[:n]), x=np.array(xyz[0][:n], float),
                             y=np.array(xyz[1][:n], float), z=np.array(xyz[2][:n], float)))


def sentinel1_poeorb(mission, start, end, token, step_s=30):
    """Precise orbit files covering [start, end] for 'S1A' or 'S1C', merged and thinned to step_s."""
    s0, s1 = pd.Timestamp(start), pd.Timestamp(end)
    flt = (f"startswith(Name,'{mission}_OPER_AUX_POEORB') and ContentDate/Start lt {s1:%Y-%m-%dT%H:%M:%S.000Z} "
           f"and ContentDate/End gt {s0:%Y-%m-%dT%H:%M:%S.000Z}")
    r = requests.get(CDSE_CATALOGUE, params={"$filter": flt, "$top": 100, "$orderby": "ContentDate/Start"},
                     headers=UA, timeout=120)
    r.raise_for_status()
    frames = []
    for p in r.json().get("value", []):
        d = requests.get(CDSE_DOWNLOAD.format(id=p["Id"]), headers=dict(UA, Authorization=f"Bearer {token}"), timeout=300)
        d.raise_for_status()
        raw = d.content
        if raw[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                raw = z.read(next(n for n in z.namelist() if n.upper().endswith(".EOF")))
        frames.append(parse_eof(raw.decode("utf-8", "replace")))
    if not frames:
        return pd.DataFrame(columns=["t", "x", "y", "z"])
    df = pd.concat(frames).drop_duplicates("t").sort_values("t")
    df = df[(df.t >= s0) & (df.t <= s1)]
    sec = (df.t - df.t.iloc[0]).dt.total_seconds().round().astype(int)
    return df[sec % step_s == 0].reset_index(drop=True)


def truth_teme(df):
    """ITRS positions (m) -> TEME positions (km) and velocities (km/s)."""
    r = ecef_to_teme(df.t, df[["x", "y", "z"]].to_numpy(float))
    return dict(t=pd.DatetimeIndex(df.t), r=r, v=with_velocity(df.t, r))


# ---------------------------------------------------------------- errors

def prediction_errors(tles, truth, max_lead_days=7.0, step_min=10):
    """Every element set of one object propagated over [epoch, epoch + max_lead_days] and compared
    with truth: one row per (element set, truth time) with RTN errors in km."""
    t = truth["t"]
    jd_all = t.to_julian_date().to_numpy()
    keep_every = max(1, int(round(step_min * 60 / max(1.0, np.median(np.diff(jd_all)) * 86400))))
    sel = np.arange(0, len(t), keep_every)
    jd, r_t, v_t = jd_all[sel], truth["r"][sel], truth["v"][sel]
    ok = np.isfinite(v_t).all(axis=1)
    jd, r_t, v_t = jd[ok], r_t[ok], v_t[ok]
    rh, th, nh = rtn_basis(r_t, v_t)
    rows = []
    for _, e in tles.iterrows():
        sat = Satrec.twoline2rv(e.TLE_LINE1, e.TLE_LINE2)
        ep = sat.jdsatepoch + sat.jdsatepochF
        m = (jd >= ep) & (jd <= ep + max_lead_days)
        if m.sum() == 0:
            continue
        jj = jd[m]
        err, rp, _ = sat.sgp4_array(np.floor(jj), jj - np.floor(jj))
        good = err == 0
        d = rp[good] - r_t[m][good]
        rows.append(pd.DataFrame(dict(
            norad=int(e.norad), epoch_jd=ep, jd=jj[good], lead_days=jj[good] - ep,
            dR=np.einsum("ij,ij->i", d, rh[m][good]), dT=np.einsum("ij,ij->i", d, th[m][good]),
            dN=np.einsum("ij,ij->i", d, nh[m][good]),
            alt_km=np.linalg.norm(r_t[m][good], axis=1) - 6378.137)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def kp_max_between(kp, jd0, jd1):
    """Largest 3-hourly Kp between each pair of Julian dates (vectorised over rows)."""
    k_jd = kp.index.to_julian_date().to_numpy()
    k = kp.to_numpy(float)
    i0 = np.searchsorted(k_jd, np.asarray(jd0) - 0.125)
    i1 = np.searchsorted(k_jd, np.asarray(jd1), side="right")
    out = np.full(len(i0), np.nan)
    for n, (a, b) in enumerate(zip(i0, i1)):          # windows are at most 7 days (56 values)
        if b > a:
            out[n] = k[a:b].max()
    return out


def coverage_table(e, sig, by):
    """Share of |error| inside the 90% bound (1.645 sigma) per component, grouped by columns `by`."""
    z = 1.6448536
    g = e.assign(cR=np.abs(e.dR) <= z * sig[:, 0], cT=np.abs(e.dT) <= z * sig[:, 1], cN=np.abs(e.dN) <= z * sig[:, 2])
    out = g.groupby(by, observed=True).agg(n=("cR", "size"), R=("cR", "mean"), T=("cT", "mean"), N=("cN", "mean"))
    return out.round(4).reset_index()
