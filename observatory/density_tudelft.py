"""TU Delft thermosphere densities (CHAMP, GRACE, GOCE, GRACE-FO, Swarm), version 02.

Files:  https://thermosphere.tudelft.nl/data/data/version_02/<dir>/<stem>_<YYYY>_<MM>_v02[bc].zip
        (CHAMP alone separates year and month with a hyphen). One zip holds one .txt.

Format: '#' header describing each column, then blank-separated rows:
        date, time, time system, altitude [m], geodetic lon [deg], geodetic lat [deg],
        local solar time [h], argument of latitude [deg], density [kg/m3], ...
        Accelerometer files (10 s) add the orbit-mean density and flags; Swarm files (30 s)
        end at the density and carry no flag.

* Altitude and latitude are geodetic (GRS80). WGS-84 differs from GRS80 by about 0.1 mm in the
  polar radius, so they are used as WGS-84 values and the *geocentric* latitude is computed.
* The third column names the clock. Accelerometer files use GPS time, Swarm uses UTC.
  GPS is converted to UTC here.

Data (c) Delft University of Technology, CC BY 4.0. Cite Siemes et al. (2023),
https://doi.org/10.1051/swsc/2023014, and the paper for each mission.
"""

from __future__ import annotations

import io
import os
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://thermosphere.tudelft.nl/data/data/version_02"
USER_AGENT = "ThermoSwarm-Observatory/1.0 (research)"
VERSIONS = ("v02c", "v02b", "v02")  # newest reprocessing first
TIMEOUT = (10.0, 120.0)  # connect, read [s]
RETRIES = 4  # attempts per URL
BACKOFF_S = 2.0
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})

COLUMNS = ["t", "sat", "lat", "lat_gd", "lon", "alt_km", "lst_h", "rho"]
FLOAT_COLUMNS = ["lat", "lat_gd", "lon", "alt_km", "lst_h", "rho"]

# Far above any density at satellite height (about 2e-8 kg/m3 at 120 km): catches fill values.
RHO_MAX = 1e-6

WGS84_A_KM = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

# UTC date from which GPS - UTC has the given value [s]. Extend if a leap second is announced.
_GPS_MINUS_UTC = (
    ("1999-01-01", 13),
    ("2006-01-01", 14),
    ("2009-01-01", 15),
    ("2012-07-01", 16),
    ("2015-07-01", 17),
    ("2017-01-01", 18),
)


class FormatError(ValueError):
    """The file does not have the layout this module was verified against."""


class DownloadError(RuntimeError):
    """The server could not be reached or did not return a valid file."""


class NotAvailable(LookupError):
    """The server answered, but has no density file for this satellite and month."""


@dataclass(frozen=True)
class Satellite:
    directory: str
    stem: str
    first_year: int
    last_year: int | None = None  # None: mission still being processed
    sep: str = "_"


SATELLITES = {
    "champ": Satellite("CHAMP_data", "CH_DNS_ACC", 2000, 2010, sep="-"),
    "grace_a": Satellite("GRACE_data", "GA_DNS_ACC", 2002, 2017),
    "grace_b": Satellite("GRACE_data", "GB_DNS_ACC", 2002, 2017),
    "goce": Satellite("GOCE_data", "GO_DNS_ACC", 2009, 2013),
    "grace_fo": Satellite("GRACE-FO_data", "GC_DNS_ACC", 2018),
    "swarm_a": Satellite("Swarm_data", "SA_DNS_POD", 2013),
    "swarm_b": Satellite("Swarm_data", "SB_DNS_POD", 2013),
    "swarm_c": Satellite("Swarm_data", "SC_DNS_POD", 2013),
}


def normalise_sat(sat: str) -> str:
    """Map 'Swarm A', 'swarm-a', 'SwarmA', 'GRACE-FO', ... to a key of SATELLITES."""
    squeezed = re.sub(r"[\s_-]+", "", sat).lower()
    for key in SATELLITES:
        if squeezed == key.replace("_", ""):
            return key
    raise ValueError(f"unknown satellite {sat!r}; choose from {', '.join(SATELLITES)}")


# --------------------------------------------------------------------------- download


def candidate_names(sat: str, year: int, month: int) -> list[str]:
    """Zip names to look for, newest reprocessing first."""
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1..12, got {month}")
    spec = SATELLITES[normalise_sat(sat)]
    return [f"{spec.stem}_{year:04d}{spec.sep}{month:02d}_{v}.zip" for v in VERSIONS]


def find_cached(sat: str, year: int, month: int, cache_dir: str | Path) -> Path | None:
    """The newest cached zip for this month, or None."""
    folder = Path(cache_dir) / normalise_sat(sat)
    for name in candidate_names(sat, year, month):
        if (folder / name).is_file():
            return folder / name
    return None


def download(
    sat: str,
    year: int,
    month: int,
    cache_dir: str | Path,
    *,
    session: requests.Session | None = None,
    refresh: bool = False,
) -> Path:
    """Return the path of the cached zip for one satellite-month, fetching it if needed.

    A cached month makes no request, so a later reprocessing is only picked up with
    refresh=True. Raises NotAvailable if every version answers 404, else DownloadError.
    """
    sat = normalise_sat(sat)
    if not refresh and (cached := find_cached(sat, year, month, cache_dir)):
        return cached

    folder = Path(cache_dir) / sat
    http = session or requests.Session()
    try:
        for name in candidate_names(sat, year, month):
            content = _get(http, f"{BASE_URL}/{SATELLITES[sat].directory}/{name}")
            if content is None:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / name
            partial = folder / f"{name}.{os.getpid()}.part"
            try:
                partial.write_bytes(content)
                os.replace(partial, target)  # never leaves a half-written zip in the cache
            finally:
                partial.unlink(missing_ok=True)
            return target
    finally:
        if session is None:
            http.close()
    raise NotAvailable(f"no TU Delft density file for {sat} {year:04d}-{month:02d}")


def _get(http: requests.Session, url: str, is_valid=None) -> bytes | None:
    """Body accepted by is_valid (default: an intact zip), or None on 404."""
    is_valid = is_valid or _is_intact_zip
    problem = ""
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(BACKOFF_S * 2 ** (attempt - 1))
        try:
            reply = http.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
        except requests.RequestException as exc:
            problem = f"{type(exc).__name__}: {exc}"
            continue
        if reply.status_code == 404:
            return None
        if reply.status_code == 200:
            if is_valid(reply.content):
                return reply.content
            problem = "the reply is not an intact file of the expected kind"
            continue
        problem = f"HTTP {reply.status_code}"
        if reply.status_code not in RETRY_STATUS:
            break
    raise DownloadError(f"{url}: {problem}")


def _is_intact_zip(content: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            return archive.testzip() is None
    except (zipfile.BadZipFile, EOFError, OSError):
        return False


def read_text(path: str | Path) -> str:
    """Text of the single data file inside a downloaded zip."""
    with zipfile.ZipFile(path) as archive:
        names = [
            n
            for n in archive.namelist()
            if n.lower().endswith(".txt") and "_DNS_" in n and not n.startswith("__MACOSX")
        ]
        if len(names) != 1:
            raise FormatError(f"{path}: expected one density .txt, found {names}")
        return archive.read(names[0]).decode("utf-8")


# ----------------------------------------------------------------------------- geodesy


def geodetic_to_geocentric(lat_gd_deg, alt_km):
    """Geocentric latitude [deg] of a point at geodetic latitude and altitude (WGS-84)."""
    phi = np.radians(np.asarray(lat_gd_deg, dtype=float))
    alt = np.asarray(alt_km, dtype=float)
    n = WGS84_A_KM / np.sqrt(1.0 - WGS84_E2 * np.sin(phi) ** 2)
    z = (n * (1.0 - WGS84_E2) + alt) * np.sin(phi)
    p = (n + alt) * np.cos(phi)
    return np.degrees(np.arctan2(z, p))


def geocentric_to_geodetic(lat_gc_deg, radius_km):
    """Geodetic latitude [deg] and altitude [km] from geocentric latitude and radius (WGS-84).

    The version 02 files do not need this; it is the inverse for geocentric sources.
    """
    psi = np.radians(np.asarray(lat_gc_deg, dtype=float))
    r = np.asarray(radius_km, dtype=float)
    z, p = r * np.sin(psi), r * np.cos(psi)
    phi = np.arctan2(z, p * (1.0 - WGS84_E2))
    for _ in range(10):  # contracts by about e2 = 0.0067 per step
        n = WGS84_A_KM / np.sqrt(1.0 - WGS84_E2 * np.sin(phi) ** 2)
        phi = np.arctan2(z + WGS84_E2 * n * np.sin(phi), p)
    w = np.sqrt(1.0 - WGS84_E2 * np.sin(phi) ** 2)
    alt = p * np.cos(phi) + z * np.sin(phi) - WGS84_A_KM * w  # also exact at the poles
    return np.degrees(phi), alt


# ----------------------------------------------------------------------------- parsing


def gps_to_utc(t: pd.Series) -> pd.Series:
    """Convert naive GPS-time stamps to naive UTC stamps."""
    starts = np.array(
        [np.datetime64(d, "us") + np.timedelta64(s, "s") for d, s in _GPS_MINUS_UTC]
    )
    offsets = np.array([s for _, s in _GPS_MINUS_UTC], dtype="timedelta64[s]")
    values = t.to_numpy().astype("datetime64[us]")
    index = np.searchsorted(starts, values, side="right") - 1
    if (index < 0).any():
        raise FormatError("GPS time before 1999 is not supported")
    return pd.Series(values - offsets[index], index=t.index)


def _column_map(text: str) -> tuple[dict[str, int], int]:
    """Zero-based column positions from the '# Column N: ...' lines, and the column count."""
    found: dict[int, str] = {}
    for line in io.StringIO(text):
        if line.strip() and not line.startswith("#"):
            break
        if hit := re.match(r"#\s*Column\s+(\d+):\s*(.*)", line):
            found[int(hit[1])] = hit[2].strip().lower()
    if not found:
        raise FormatError("no '# Column N:' header lines")

    def first(what: str, *need: str, avoid: tuple[str, ...] = ()) -> int:
        for number in sorted(found):
            text_ = found[number]
            if all(n in text_ for n in need) and not any(a in text_ for a in avoid):
                return number - 1
        raise FormatError(f"header names no {what} column")

    # Requiring the unit and "geodetic" turns a silent change of convention into an error.
    columns = {
        "alt_m": first("altitude (m)", "altitude", "(m)"),
        "lon": first("geodetic longitude", "geodetic longitude", "(deg)"),
        "lat_gd": first("geodetic latitude", "geodetic latitude", "(deg)"),
        "lst_h": first("local solar time", "local solar time", "(h)"),
        "rho": first(
            "density (kg/m3)", "density", "(kg/m3)", avoid=("average", "error", "flag")
        ),
    }
    # The first flag column belongs to the density itself. Later ones describe the orbit mean
    # or (GOCE) conditions under which the density is still nominal.
    flags = [n - 1 for n in sorted(found) if re.search(r"\bflag\b", found[n])]
    if flags:
        columns["flag"] = flags[0]
    return columns, max(found)


def parse(text: str, sat: str) -> pd.DataFrame:
    """Parse one monthly file into COLUMNS at its native cadence (10 s or 30 s).

    Rows flagged anomalous and rows with a missing or fill density are dropped. Densities
    <= 0 are kept here: near the noise floor, dropping them before averaging biases the mean.
    """
    sat = normalise_sat(sat)
    columns, width = _column_map(text)
    try:
        raw = pd.read_csv(
            io.StringIO(text),
            sep=r"\s+",
            comment="#",
            header=None,
            dtype={0: str, 1: str, 2: str},
        )
    except pd.errors.EmptyDataError:
        return _empty()
    if raw.shape[1] != width:
        raise FormatError(f"header describes {width} columns, rows have {raw.shape[1]}")

    clocks = set(raw[2].unique())
    if clocks not in ({"GPS"}, {"UTC"}):
        raise FormatError(f"unexpected time system {clocks}")
    try:
        t = pd.to_datetime(raw[0] + " " + raw[1], format="%Y-%m-%d %H:%M:%S.%f")
        values = {name: raw[i].astype(float) for name, i in columns.items()}
    except ValueError as exc:
        raise FormatError(f"unreadable row: {exc}") from exc
    if clocks == {"GPS"}:
        t = gps_to_utc(t)
    return standard_rows(sat, t, values)


def standard_rows(sat: str, t: pd.Series, values: dict[str, pd.Series]) -> pd.DataFrame:
    """COLUMNS from naive UTC times and alt_m, lon, lat_gd, lst_h, rho and (optional) flag.

    Rows with a non-zero flag and rows with a missing or fill density are dropped.
    """
    alt_km = values["alt_m"] / 1000.0
    out = pd.DataFrame(
        {
            "t": t.astype("datetime64[us]").dt.tz_localize("UTC"),
            "sat": sat,
            "lat": geodetic_to_geocentric(values["lat_gd"], alt_km),
            "lat_gd": values["lat_gd"],
            "lon": _wrap180(values["lon"]),
            "alt_km": alt_km,
            "lst_h": values["lst_h"] % 24.0,
            "rho": values["rho"],
        }
    )[COLUMNS]
    keep = np.isfinite(out[FLOAT_COLUMNS]).all(axis=1) & (out["rho"].abs() < RHO_MAX)
    if "flag" in values:
        keep &= values["flag"] == 0
    return out[keep].sort_values("t", kind="stable").reset_index(drop=True)


def _empty() -> pd.DataFrame:
    data = {c: pd.Series(dtype=float) for c in COLUMNS}
    data["t"] = pd.Series(dtype="datetime64[us, UTC]")
    data["sat"] = pd.Series(dtype=str)
    return pd.DataFrame(data)[COLUMNS]


# -------------------------------------------------------------------------- resampling


def _wrap180(lon_deg):
    return (lon_deg + 180.0) % 360.0 - 180.0


def resample_mean(
    df: pd.DataFrame, freq: str = "5min", *, min_samples: int = 5, label: str = "center"
) -> pd.DataFrame:
    """Means over fixed UTC bins; circular means for lon (in [-180, 180)) and lst_h.

    t is the bin centre, which is where the mean position applies; label="left" gives the
    bin start. Bins with fewer than min_samples rows or a mean density <= 0 are dropped.
    """
    if label not in ("center", "left"):
        raise ValueError("label must be 'center' or 'left'")
    if df.empty:
        return df[COLUMNS].copy()

    lon = np.radians(df["lon"])
    lst = df["lst_h"] * (np.pi / 12.0)
    work = df[["sat", "lat", "lat_gd", "alt_km", "rho"]].assign(
        t=df["t"].dt.floor(freq),
        lon_s=np.sin(lon),
        lon_c=np.cos(lon),
        lst_s=np.sin(lst),
        lst_c=np.cos(lst),
    )
    groups = work.groupby(["sat", "t"], sort=True)
    mean = groups.mean()
    mean = mean[(groups.size() >= min_samples) & (mean["rho"] > 0)].reset_index()
    mean["lon"] = _wrap180(np.degrees(np.arctan2(mean["lon_s"], mean["lon_c"])))
    hours = np.arctan2(mean["lst_s"], mean["lst_c"]) * (12.0 / np.pi) % 24.0
    mean["lst_h"] = hours.where(hours < 24.0, 0.0)  # -tiny % 24 rounds up to 24.0
    if label == "center":
        mean["t"] += pd.Timedelta(freq) / 2
    return mean[COLUMNS]
