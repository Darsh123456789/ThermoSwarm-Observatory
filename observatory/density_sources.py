"""Official ESA copies of the version-02 thermosphere densities, for when TU Delft is unreachable.

Two open ESA services carry the TU Delft processing. Neither needs an account or a token.

"vires"  VirES HAPI, https://vires.services/hapi: CHAMP, GRACE A/B, GRACE-FO, Swarm A/B/C.
         CSV with a '#' JSON header that names every column and its unit.
"esa"    ESA Swarm dissemination server, https://swarm-diss.eo.esa.int: the same products as
         daily CDF files, and the only open source of GOCE version 02. Reading CDF needs cdflib.

Both give UTC, geodetic latitude and altitude (GRS80), density in kg/m3 and a validity flag
(0 nominal, 1 anomalous). Anomalous rows hold either 9.99e32 or an ordinary-looking value (for
example GRACE A on 2002-04-25, 100 times too dense), so the flag must be used; they are dropped.
Times sit on whole 10 s or 30 s of UTC: the accelerometer products are the TU Delft values
interpolated from GPS time, so they agree with the text files closely but not digit for digit.

Terms: ESA Earth observation data policy, https://vires.services/data_terms; credit ESA and
TU Delft. Papers to cite are listed in density_tudelft and in Hladczuk et al. (2025),
https://doi.org/10.1016/j.asr.2025.09.043, for GOCE.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import quote, urlencode

import numpy as np
import pandas as pd
import requests

from . import density_tudelft as td

HAPI_URL = "https://vires.services/hapi"
ESA_URL = "https://swarm-diss.eo.esa.int/"
HAPI_DATASETS = {
    "champ": "CH_OPER_DNS_ACC_2_",
    "grace_a": "GR_OPER_DNS1ACC_2_",
    "grace_b": "GR_OPER_DNS2ACC_2_",
    "grace_fo": "GF_OPER_DNS1ACC_2_",
    "swarm_a": "SW_OPER_DNSAPOD_2_",
    "swarm_b": "SW_OPER_DNSBPOD_2_",
    "swarm_c": "SW_OPER_DNSCPOD_2_",
}
ESA_FOLDERS = {  # {year}: the folder is split by year
    "champ": "swarm/Multimission/CHAMP/DNS",
    "goce": "swarm/Multimission/GOCE/DNS",
    "grace_a": "swarm/Multimission/GRACE/DNS/Sat_1/{year}",
    "grace_b": "swarm/Multimission/GRACE/DNS/Sat_2/{year}",
    "grace_fo": "swarm/Multimission/GRACE-FO/DNS/Sat_1/{year}",
    "swarm_a": "swarm/Level2daily/Latest_baselines/DNS/POD/Sat_A",
    "swarm_b": "swarm/Level2daily/Latest_baselines/DNS/POD/Sat_B",
    "swarm_c": "swarm/Level2daily/Latest_baselines/DNS/POD/Sat_C",
}
BEST_SOURCE = {sat: "vires" if sat in HAPI_DATASETS else "esa" for sat in ESA_FOLDERS}

_HAPI_COLUMNS = {  # name in the file -> (name in standard_rows, unit)
    "Latitude_GD": ("lat_gd", "deg"),
    "Longitude_GD": ("lon", "deg"),
    "Height_GD": ("alt_m", "m"),
    "local_solar_time": ("lst_h", "h"),
    "density": ("rho", "kg/m3"),
    "validity_flag": ("flag", None),
}
_CDF_COLUMNS = {
    "altitude": "alt_m",
    "latitude": "lat_gd",
    "longitude": "lon",
    "local_solar_time": "lst_h",
    "density": "rho",
    "validity_flag": "flag",
}
_CDF_MAGIC = (b"\xcd\xf3\x00\x01", b"\xcd\xf2\x60\x02")
_CDF_EPOCH_1970_MS = 62_167_219_200_000  # CDF_EPOCH counts ms from year 0
_ESA_NAME = re.compile(r"_(\d{8})T\d{6}_\d{8}T\d{6}_(\d{4})\.(cdf|zip)$", re.IGNORECASE)
_LIST_PAGE = 2000


def load(
    sat: str,
    start,
    end,
    cache_dir: str | Path,
    *,
    source: str | None = None,
    freq: str | None = "5min",
    min_samples: int = 5,
    label: str = "center",
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Densities of one satellite for start <= t < end (UTC) in density_tudelft.COLUMNS.

    freq=None keeps the native 10 s or 30 s rows; otherwise see density_tudelft.resample_mean.
    source defaults to BEST_SOURCE. Months or days without data are skipped.
    """
    sat = td.normalise_sat(sat)
    source = source or BEST_SOURCE[sat]
    if source not in ("vires", "esa"):
        raise ValueError("source must be 'vires' or 'esa'")
    if source == "vires" and sat not in HAPI_DATASETS:
        raise ValueError(f"VirES has no {sat} density; use source='esa'")
    start, end = _utc(start), _utc(end)
    if end <= start:
        raise ValueError("end must be after start")

    http = session or requests.Session()
    reader = _vires_chunks if source == "vires" else _esa_chunks
    parts = []
    try:
        for rows in reader(http, sat, start, end, Path(cache_dir)):
            rows = rows[(rows["t"] >= start) & (rows["t"] < end)]
            if freq is not None:  # chunks end at midnight UTC, so no bin is split
                rows = td.resample_mean(rows, freq, min_samples=min_samples, label=label)
            if not rows.empty:
                parts.append(rows)
    finally:
        if session is None:
            http.close()
    return pd.concat(parts, ignore_index=True) if parts else td._empty()


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def _store(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        partial.write_bytes(content)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


# ------------------------------------------------------------------------------- VirES


def _is_json_ok(content: bytes) -> bool:
    try:
        return json.loads(content)["status"]["code"] == 1200
    except (ValueError, KeyError, TypeError):
        return False


def _is_hapi_csv(content: bytes) -> bool:
    # The server streams the rows, so a cut connection can look complete: ask for a whole line.
    return content.startswith(b"#") and content.endswith(b"\n")


def _vires_chunks(http, sat, start, end, cache_dir):
    """One frame per calendar month; complete months are cached as CSV."""
    dataset = HAPI_DATASETS[sat]
    span = None
    month = start.normalize().replace(day=1)
    while month < end:
        after = month + pd.DateOffset(months=1)
        path = cache_dir / "vires" / sat / f"{dataset}{month:%Y%m}.csv.gz"
        if path.is_file():
            yield parse_hapi_csv(gzip.decompress(path.read_bytes()).decode("utf-8"), sat)
            month = after
            continue
        if span is None:
            url = f"{HAPI_URL}/info?{urlencode({'dataset': dataset})}"
            info = td._get(http, url, _is_json_ok)
            if info is None:
                raise td.DownloadError(f"{url}: HTTP 404")
            info = json.loads(info)
            span = _utc(info["startDate"]), _utc(info["stopDate"])
        first, last = max(month, span[0]), min(after, span[1] + pd.Timedelta(seconds=1))
        if first < last:
            query = {
                "dataset": dataset,
                "parameters": ",".join(_HAPI_COLUMNS),
                "start": f"{first:%Y-%m-%dT%H:%M:%SZ}",
                "stop": f"{last:%Y-%m-%dT%H:%M:%SZ}",
                "format": "csv",
                "include": "header",
            }
            url = f"{HAPI_URL}/data?{urlencode(query)}"
            content = td._get(http, url, _is_hapi_csv)
            if content is None:
                raise td.DownloadError(f"{url}: HTTP 404")
            rows = parse_hapi_csv(content.decode("utf-8"), sat)
            if span[1] >= after - pd.Timedelta(minutes=1):  # else the month is still growing
                _store(path, gzip.compress(content))
            yield rows
        month = after


def parse_hapi_csv(text: str, sat: str) -> pd.DataFrame:
    """Parse a VirES HAPI CSV reply (with its header) into density_tudelft.COLUMNS."""
    sat = td.normalise_sat(sat)
    header = []
    for line in io.StringIO(text):
        if not line.startswith("#"):
            break
        header.append(line[1:])
    try:
        parameters = json.loads("".join(header))["parameters"]
    except (ValueError, KeyError) as exc:
        raise td.FormatError("no HAPI header in the CSV") from exc
    units = {p["name"]: p["units"] for p in parameters}
    for name, unit in {"Timestamp": "UTC", **{k: u for k, (_, u) in _HAPI_COLUMNS.items()}}.items():
        if units.get(name, "missing") != unit:
            raise td.FormatError(f"{name}: expected unit {unit}, got {units.get(name, 'missing')}")
    try:
        raw = pd.read_csv(io.StringIO(text), comment="#", header=None, dtype={0: str})
    except pd.errors.EmptyDataError:
        return td._empty()
    if raw.shape[1] != len(parameters):
        raise td.FormatError(f"header names {len(parameters)} columns, rows have {raw.shape[1]}")
    raw.columns = [p["name"] for p in parameters]
    try:
        t = pd.to_datetime(raw["Timestamp"], format="%Y-%m-%dT%H:%M:%S.%fZ")
        values = {new: raw[old].astype(float) for old, (new, _) in _HAPI_COLUMNS.items()}
    except ValueError as exc:
        raise td.FormatError(f"unreadable row: {exc}") from exc
    return td.standard_rows(sat, t, values)


# ----------------------------------------------------------------- ESA dissemination server


def list_esa_files(sat: str, year: int, session: requests.Session) -> dict[str, tuple[str, int]]:
    """Newest file per day in the satellite's folder: {'YYYYMMDD': (server path, bytes)}."""
    folder = ESA_FOLDERS[td.normalise_sat(sat)].format(year=year)
    newest: dict[str, tuple[str, str, int]] = {}
    position = 0
    while True:
        query = {"do": "list", "maxfiles": _LIST_PAGE, "pos": position, "file": folder}
        content = td._get(session, f"{ESA_URL}?{urlencode(query)}", _is_listing)
        entries = json.loads(content)["results"] if content is not None else []
        if not entries:
            break
        for entry in entries:
            if hit := _ESA_NAME.search(entry["name"]):
                found = (hit[2], entry["path"], int(entry["size"]))
                newest[hit[1]] = max(found, newest.get(hit[1], found))
        position += len(entries)
    return {day: (path, size) for day, (_, path, size) in newest.items()}


def _is_listing(content: bytes) -> bool:
    try:
        reply = json.loads(content)
        return reply["success"] is True and isinstance(reply["results"], list)
    except (ValueError, KeyError, TypeError):
        return False


def _esa_chunks(http, sat, start, end, cache_dir):
    """One frame per day; every file is cached."""
    folder = cache_dir / "esa" / sat
    cached = {hit[1]: p for p in sorted(folder.glob("*")) if (hit := _ESA_NAME.search(p.name))}
    listings: dict[str, dict[str, tuple[str, int]]] = {}
    for day in pd.date_range(start.normalize(), end, freq="D", inclusive="left"):
        key = f"{day:%Y%m%d}"
        if key not in cached:
            remote = ESA_FOLDERS[sat].format(year=day.year)
            if remote not in listings:
                listings[remote] = list_esa_files(sat, day.year, http)
            if key not in listings[remote]:
                continue
            path, size = listings[remote][key]
            content = td._get(
                http,
                f"{ESA_URL}?do=download&file={quote(path, safe='')}",
                lambda body, size=size: len(body) == size
                and (body[:4] in _CDF_MAGIC or td._is_intact_zip(body)),
            )
            if content is None:
                raise td.DownloadError(f"{path}: listed by the server but HTTP 404")
            cached[key] = folder / Path(path).name
            _store(cached[key], content)
        yield read_esa_cdf(cached[key], sat)


def read_esa_cdf(path: str | Path, sat: str) -> pd.DataFrame:
    """Read one daily DNS file (.cdf, or .zip holding one) into density_tudelft.COLUMNS.

    GOCE also carries quality_flag_ion_thruster. It is not used: ESA's catalogue gives no
    meaning for it, and users of the same data report that it marks noisier, not wrong, rows.
    """
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as scratch:
            names = [n for n in archive.namelist() if n.lower().endswith(".cdf")]
            if len(names) != 1:
                raise td.FormatError(f"{path}: expected one .cdf, found {names}")
            inner = Path(scratch) / "data.cdf"
            inner.write_bytes(archive.read(names[0]))
            return read_esa_cdf(inner, sat)

    try:
        import cdflib
    except ImportError as exc:
        raise ImportError("reading ESA density files needs cdflib (pip install cdflib)") from exc
    sat = td.normalise_sat(sat)
    cdf = cdflib.CDF(path)
    info = cdf.cdf_info()
    present = {*info.zVariables, *info.rVariables}
    if absent := {"time", *_CDF_COLUMNS} - present:
        raise td.FormatError(f"{path.name}: missing variables {sorted(absent)}")
    if (kind := cdf.varinq("time").Data_Type_Description) != "CDF_EPOCH":
        raise td.FormatError(f"{path.name}: time is {kind}, expected CDF_EPOCH")
    epoch = np.atleast_1d(cdf.varget("time")).astype(float)
    values = {
        new: pd.Series(np.atleast_1d(cdf.varget(old)).astype(float))
        for old, new in _CDF_COLUMNS.items()
    }
    if any(len(v) != len(epoch) for v in values.values()):
        raise td.FormatError(f"{path.name}: variables differ in length")
    if not values["alt_m"].median() > 1e5:
        raise td.FormatError(f"{path.name}: altitude is not in metres")
    ms = np.round(epoch - _CDF_EPOCH_1970_MS).astype("int64")
    t = pd.Series(ms.astype("datetime64[ms]").astype("datetime64[us]"))
    return td.standard_rows(sat, t, values)
