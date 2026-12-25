"""NASA JSC ephemerides from Space-Track "public files": download, parse, compare.

Typical use::

    from observatory import jsc_ephem as je

    raw = je.SpaceTrackPublicFiles().fetch_latest(je.FILE_15DAY)   # cached, rate limited
    eph = je.parse_ephemeris(raw)                                  # opens zips, detects the format
    out = je.compare(eph, predicted_teme_df)                       # R / A / C differences

Credentials come only from SPACETRACK_USER and SPACETRACK_PASS. They are read at
login, are not stored on any object, and never appear in logs or exceptions.

Endpoint status (live, 2026-12-22): login, ``dirs``, ``loadpublicdata`` and
``download?name=<link>`` work; ``download?fileId=<number>`` answers HTTP 400, so
the numbers below name a series, not a file. ``python -m observatory.jsc_ephem``
repeats the check and prints the ReadMe.

Conventions: km, km/s, UTC (tz-aware); covariances in km^2, km^2/s, km^2/s^2,
ordered x, y, z, vx, vy, vz.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import time
import warnings
import zipfile
import zlib
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import astropy.units as u
import erfa
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import (
    GCRS,
    TEME,
    CartesianDifferential,
    CartesianRepresentation,
)
from astropy.time import Time
from astropy.utils import iers

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

BASE_URL = "https://www.space-track.org"
LOGIN_URL = f"{BASE_URL}/ajaxauth/login"
PUBLIC_URL = f"{BASE_URL}/publicfiles/query/class"

# Series numbers as they appear in the file names, NASAJSC_..._<series>_...zip
FILE_README = 23643
FILE_15DAY = 23644
FILE_8WEEK = 23645

DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "store" / "jsc" / "cache"

# Space-Track's documentation page: public files at most once every 8 hours and
# no more than 10 downloads per 15 minutes; all API use < 30/min and < 300/h.
MIN_REFRESH_S = 8 * 3600
API_WINDOWS = ((25, 60.0), (250, 3600.0))  # (max requests, window in s)
DOWNLOAD_WINDOWS = ((10, 900.0),)
MAX_SLEEP_S = 60.0

STATE_COLS = ["x", "y", "z", "vx", "vy", "vz"]
COLUMNS = ["t", *STATE_COLS]

# Spellings that mean the same axes. ICRF here means "ICRF axes at the given
# centre", which for an Earth-centred file is GCRF.
_FRAME_ALIASES = {
    "EME2000": "EME2000", "J2000": "EME2000", "MEME": "EME2000",
    "MEMEJ2000": "EME2000", "MEME2000": "EME2000",
    "GCRF": "GCRF", "GCRS": "GCRF", "ICRF": "GCRF",
    "TEME": "TEME", "TEMEOFDATE": "TEME",
}
_RTN_FRAMES = {"RTN", "RSW", "UVW", "RIC", "RTN_INERTIAL", "RSW_INERTIAL"}
_TNW_FRAMES = {"TNW", "TNW_INERTIAL"}

_TRIL = np.tril_indices(6)  # row by row: (0,0) (1,0) (1,1) (2,0) ...


class JscEphemError(Exception):
    """Base class for errors raised by this module."""


class CredentialsError(JscEphemError):
    """Credentials are missing or Space-Track rejected them."""


class RateLimitError(JscEphemError):
    """The request would break (or has broken) a Space-Track limit."""


class AccessError(JscEphemError):
    """Space-Track did not return the requested file."""


class FormatError(JscEphemError, ValueError):
    """The text is not a valid or supported ephemeris."""


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------


class RateLimiter:
    """Sliding-window limiter whose history survives between runs.

    Sleeps for waits up to MAX_SLEEP_S and raises RateLimitError beyond that.
    It does not lock its file, so do not run two downloaders at the same time.
    """

    def __init__(self, path: Path, *, clock=time.time, sleep=time.sleep):
        self._path = path
        self._clock = clock
        self._sleep = sleep

    def _load(self, now: float) -> list[list]:
        try:
            events = json.loads(self._path.read_text())
            return [e for e in events if 0 <= now - e[0] < 3600.0]
        except (OSError, ValueError, TypeError, IndexError):
            return []

    @staticmethod
    def _wait(times: list[float], windows, now: float) -> float:
        wait = 0.0
        for limit, span in windows:
            recent = sorted(t for t in times if now - t < span)
            if len(recent) >= limit:
                wait = max(wait, recent[-limit] + span - now)
        return wait

    def acquire(self, kind: str = "api") -> None:
        """Wait for a slot and record it. kind is 'api' or 'download'."""
        while True:
            now = self._clock()
            events = self._load(now)
            wait = self._wait([e[0] for e in events], API_WINDOWS, now)
            if kind == "download":
                times = [e[0] for e in events if e[1] == "download"]
                wait = max(wait, self._wait(times, DOWNLOAD_WINDOWS, now))
            if wait <= 0:
                break
            if wait > MAX_SLEEP_S:
                raise RateLimitError(
                    f"Space-Track limit reached; try again in {wait:.0f} s"
                )
            self._sleep(wait + 0.05)
        events.append([now, kind])
        _atomic_write(self._path, json.dumps(events).encode())


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class SpaceTrackPublicFiles:
    """Minimal client for Space-Track public files, with an on-disk cache.

    A cached item younger than ``max_age_s`` is returned without any network
    access. ``max_age_s`` cannot go below Space-Track's 8-hour interval.
    """

    def __init__(
        self,
        cache_dir: Path | str = DEFAULT_CACHE,
        *,
        session: requests.Session | None = None,
        max_age_s: float = MIN_REFRESH_S,
        timeout_s: float = 60.0,
        clock=time.time,
        sleep=time.sleep,
    ):
        self.cache_dir = Path(cache_dir)
        self._session = session if session is not None else requests.Session()
        self._max_age = max(float(max_age_s), MIN_REFRESH_S)
        self._timeout = timeout_s
        self._clock = clock
        self._limiter = RateLimiter(
            self.cache_dir / "requests.json", clock=clock, sleep=sleep
        )
        self._logged_in = False

    # -- session -----------------------------------------------------------

    def login(self) -> None:
        user = os.environ.get("SPACETRACK_USER")
        password = os.environ.get("SPACETRACK_PASS")
        if not user or not password:
            raise CredentialsError("set SPACETRACK_USER and SPACETRACK_PASS")
        self._limiter.acquire()
        resp = self._session.post(
            LOGIN_URL,
            data={"identity": user, "password": password},
            timeout=self._timeout,
            allow_redirects=False,
        )
        # A bad login is answered with HTTP 200 and {"Login":"Failed"}.
        # The body is never echoed, in case it repeats what was sent.
        if resp.status_code != 200 or "failed" in resp.text[:500].lower():
            raise CredentialsError(
                f"Space-Track login was rejected (HTTP {resp.status_code})"
            )
        self._logged_in = True
        log.info("logged in to Space-Track")

    def _get(self, url: str, params: dict | None, kind: str) -> requests.Response:
        for attempt in (1, 2):
            if not self._logged_in:
                self.login()
            self._limiter.acquire(kind)
            resp = self._session.get(url, params=params, timeout=self._timeout)
            expired = resp.status_code == 401 or "/auth/login" in (resp.url or "")
            if not expired:
                break
            self._logged_in = False
            if attempt == 2:
                raise AccessError(f"{urlsplit(url).path}: still asked to log in")
        body = resp.content[:2000].lower()
        if resp.status_code == 429 or b"rate limit" in body:
            raise RateLimitError("Space-Track reports a rate-limit violation; stop")
        if resp.status_code != 200:
            raise AccessError(f"{urlsplit(url).path}: HTTP {resp.status_code}")
        if not resp.content:
            raise AccessError(f"{urlsplit(url).path}: empty response")
        if body.lstrip().startswith((b"<!doctype html", b"<html")):
            raise AccessError(f"{urlsplit(url).path}: got a web page, not a file")
        # Space-Track reports some errors as HTTP 200 with a small JSON object.
        if re.match(rb'\s*\{\s*"error"', body):
            raise AccessError(f"{urlsplit(url).path}: {resp.content[:200].decode('utf-8', 'replace')}")
        return resp

    # -- cache -------------------------------------------------------------

    def _cached(self, key: str, url: str, params: dict | None, kind: str) -> bytes:
        data_path = self.cache_dir / f"{key}.dat"
        meta_path = self.cache_dir / f"{key}.json"
        try:
            meta = json.loads(meta_path.read_text())
            data = data_path.read_bytes()
            fresh = 0 <= self._clock() - meta["fetched_at"] < self._max_age
            if fresh and hashlib.sha256(data).hexdigest() == meta["sha256"]:
                log.debug("cache hit: %s", key)
                return data
        except (OSError, ValueError, KeyError, TypeError):
            pass
        resp = self._get(url, params, kind)
        _atomic_write(data_path, resp.content)
        meta = {
            "fetched_at": self._clock(),
            "sha256": hashlib.sha256(resp.content).hexdigest(),
            "path": urlsplit(url).path,
            "params": params,
            "content_type": resp.headers.get("Content-Type"),
            "content_disposition": resp.headers.get("Content-Disposition"),
        }
        _atomic_write(meta_path, json.dumps(meta, indent=1).encode())
        log.info("fetched %s (%d bytes)", key, len(resp.content))
        return resp.content

    # -- endpoints ---------------------------------------------------------

    def list_dirs(self) -> Any:
        """Public-file folders (class ``dirs``)."""
        return self._json("dirs")

    def list_files(self) -> Any:
        """Per-file records (class ``loadpublicdata``: name, link, date, ...)."""
        return self._json("loadpublicdata")

    def _json(self, cls: str) -> Any:
        raw = self._cached(f"list_{cls}", f"{PUBLIC_URL}/{cls}", None, "api")
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise AccessError(f"class {cls} did not return JSON") from exc

    def fetch_latest(self, series: int) -> bytes:
        """Newest file of a series, looked up in the listing. Checked live on 2026-12-22: ``?fileId=``
        answers HTTP 400; files are named ``NASAJSC_Ephemeris_23644_15Day_<UTC>_01.zip``."""
        hits = [r for r in self.list_files() if isinstance(r, dict) and f"_{int(series)}_" in str(r.get("link", ""))]
        if not hits:
            raise AccessError(f"no public file of series {series} is listed")
        return self.fetch_by_name(max(hits, key=lambda r: str(r.get("date", "")))["link"])

    def download(self, name: str) -> bytes:
        """Download by ``link`` without keeping a copy in the cache (for callers that archive it)."""
        return self._get(f"{PUBLIC_URL}/download", {"name": name}, "download").content

    def fetch_by_name(self, name: str) -> bytes:
        """Download by the ``link`` value of a list_files() record (``?name=``)."""
        key = "name_" + hashlib.sha256(name.encode()).hexdigest()[:16]
        return self._cached(key, f"{PUBLIC_URL}/download", {"name": name}, "download")


# --------------------------------------------------------------------------
# Ephemeris container and epochs
# --------------------------------------------------------------------------


@dataclass
class Ephemeris:
    """A parsed ephemeris.

    df         columns t (UTC), x, y, z (km), vx, vy, vz (km/s); df.attrs holds
               ref_frame, center, object_name, object_id, time_system (of the
               file), format, segments and comments
    cov        (n, 6, 6) aligned with df, NaN where the file has none, or None
    cov_frame  (n,) covariance frame names, "" where there is none, or None
    segment    (n,) index into df.attrs["segments"]; never interpolate across
    """

    df: pd.DataFrame
    cov: np.ndarray | None
    cov_frame: np.ndarray | None
    segment: np.ndarray

    @property
    def meta(self) -> dict:
        return self.df.attrs


_EPOCH = re.compile(
    r"(\d{4})-(?:(\d{3})|(\d\d)-(\d\d))T(\d\d):(\d\d)(?::(\d\d)(?:\.(\d*))?)?Z?"
)


def _parse_epoch(text: str) -> np.datetime64:
    """CCSDS ASCII time, calendar or day-of-year, as datetime64[ns]."""
    m = _EPOCH.fullmatch(text.strip())
    if not m:
        raise FormatError(f"bad epoch {text!r}")
    year, doy, month, day, hh, mm, ss, frac = m.groups()
    return _make_epoch(int(year), doy, month, day, hh, mm, ss or "0", frac)


def _make_epoch(year, doy, month, day, hh, mm, ss, frac) -> np.datetime64:
    if int(ss) > 59:
        raise FormatError("epochs inside a leap second are not supported")
    if int(hh) > 23 or int(mm) > 59:
        raise FormatError(f"bad time of day {hh}:{mm}:{ss}")
    if doy is not None:
        date = np.datetime64(f"{year:04d}-01-01") + np.timedelta64(int(doy) - 1, "D")
        if date.astype("datetime64[Y]") != np.datetime64(f"{year:04d}"):
            raise FormatError(f"bad day of year {doy}")
    else:
        try:
            date = np.datetime64(f"{year:04d}-{month}-{day}")
        except ValueError as exc:
            raise FormatError(f"bad date {year}-{month}-{day}") from exc
    ns = (int(hh) * 3600 + int(mm) * 60 + int(ss)) * 10**9
    ns += int((frac or "0")[:9].ljust(9, "0"))
    return date.astype("datetime64[ns]") + np.timedelta64(ns, "ns")


def _to_utc(epochs: np.ndarray, system: str) -> np.ndarray:
    system = system.strip().upper()
    if system == "UTC":
        return epochs
    if system == "GPS":
        system, epochs = "TAI", epochs + np.timedelta64(19, "s")
    if system not in {"TAI", "TT", "TDB", "TCB", "TCG", "UT1"}:
        raise FormatError(f"unsupported TIME_SYSTEM {system!r}")
    with _offline_iers():
        utc = Time(epochs, format="datetime64", scale=system.lower()).utc
        return utc.to_value("datetime64").astype("datetime64[ns]")


def _utc_series(t: pd.Series) -> pd.Series:
    """Any datetime column as tz-aware UTC in ns; naive input is taken as UTC."""
    return pd.to_datetime(t, utc=True).astype("datetime64[ns, UTC]")


def _astropy_time(t: pd.Series) -> Time:
    values = _utc_series(t).dt.tz_localize(None).to_numpy()
    return Time(values, format="datetime64", scale="utc")


# --------------------------------------------------------------------------
# Parsers
# --------------------------------------------------------------------------


def _frame_name(name: str) -> str:
    name = name.strip().upper()
    return _FRAME_ALIASES.get(re.sub(r"[\s_.\-]", "", name), name)


def _new_segment(meta: dict | None = None) -> dict:
    return {"meta": meta or {}, "epochs": [], "states": [], "cov": []}


def _build(segments: list[dict], fmt: str, comments: list[str],
           object_id: str | None = None) -> Ephemeris:
    """Assemble parsed segments: {meta, epochs, states, cov: [(epoch, frame, 21)]}."""
    if object_id is not None:
        segments = [
            s for s in segments
            if object_id in (s["meta"].get("OBJECT_ID"), s["meta"].get("OBJECT_NAME"))
        ]
        if not segments:
            raise FormatError(f"no segment for object {object_id!r}")
    segments = [s for s in segments if s["epochs"]]
    if not segments:
        raise FormatError("no state vectors found")

    def common(key: str) -> str:
        values = {s["meta"].get(key, "").strip() for s in segments}
        if key == "REF_FRAME":
            values = {_frame_name(v) for v in values}
        if len(values) > 1:
            hint = "; pass object_id" if key.startswith("OBJECT") else ""
            raise FormatError(f"segments differ in {key}: {sorted(values)}{hint}")
        value = values.pop()
        if not value and not key.startswith("OBJECT"):
            raise FormatError(f"{key} is missing")
        return value

    object_id_ = common("OBJECT_ID")
    object_name = common("OBJECT_NAME")
    ref_frame, center = common("REF_FRAME"), common("CENTER_NAME").upper()

    ts, xs, covs, frames, seg_index, seg_info = [], [], [], [], [], []
    unmatched = 0
    for k, seg in enumerate(segments):
        meta = seg["meta"]
        system = meta.get("TIME_SYSTEM", "")
        if not system:
            raise FormatError("TIME_SYSTEM is missing")
        raw_t = np.array(seg["epochs"], dtype="datetime64[ns]")
        if np.any(np.diff(raw_t) < np.timedelta64(0, "ns")):
            raise FormatError(f"epochs go backwards in segment {k}")
        states = np.array(seg["states"], dtype=float)
        if not np.isfinite(states).all():
            raise FormatError(f"non-finite state in segment {k}")
        cov = np.full((len(raw_t), 6, 6), np.nan)
        frame = np.full(len(raw_t), "", dtype=object)
        for epoch, cov_frame, values in seg["cov"]:
            rows = np.flatnonzero(raw_t == epoch)
            if not rows.size:
                unmatched += 1
                continue
            p = np.zeros((6, 6))
            p[_TRIL] = values
            cov[rows] = p + np.tril(p, -1).T
            frame[rows] = _frame_name(cov_frame or meta.get("REF_FRAME", ""))
        utc = _to_utc(raw_t, system)

        def bound(key: str, default: np.datetime64) -> pd.Timestamp:
            value = meta.get(key)
            if value:
                default = _to_utc(np.array([_parse_epoch(value)]), system)[0]
            return pd.Timestamp(default, tz="UTC")

        seg_info.append({
            "start": bound("USEABLE_START_TIME", utc[0]),
            "stop": bound("USEABLE_STOP_TIME", utc[-1]),
            "metadata": dict(meta),
        })
        ts.append(utc)
        xs.append(states)
        covs.append(cov)
        frames.append(frame)
        seg_index.append(np.full(len(raw_t), k))

    if unmatched:
        warnings.warn(
            f"{unmatched} covariance matrices match no state epoch and were dropped",
            stacklevel=3,
        )
    df = pd.DataFrame(np.concatenate(xs), columns=STATE_COLS)
    df.insert(0, "t", pd.Series(np.concatenate(ts)).dt.tz_localize("UTC"))
    df.attrs = {
        "ref_frame": ref_frame, "center": center,
        "object_name": object_name, "object_id": object_id_,
        "time_system": segments[0]["meta"]["TIME_SYSTEM"].upper(),
        "format": fmt, "segments": seg_info, "comments": comments,
    }
    cov = np.concatenate(covs)
    cov_frame = np.concatenate(frames)
    if not (cov_frame != "").any():
        cov = cov_frame = None
    return Ephemeris(df, cov, cov_frame, np.concatenate(seg_index))


def _floats(tokens: list[str], where: str) -> list[float]:
    try:
        return [float(v) for v in tokens]
    except ValueError as exc:
        raise FormatError(f"bad number in {where}") from exc


def parse_oem_kvn(text: str, object_id: str | None = None) -> Ephemeris:
    """Parse a CCSDS OEM in keyword=value notation."""
    segments: list[dict] = []
    comments: list[str] = []
    seg: dict | None = None
    mode = "header"
    cov_epoch, cov_frame, cov_values = None, None, []
    seen_version = False

    def close_matrix() -> None:
        nonlocal cov_epoch, cov_values
        if cov_epoch is None:
            return
        if len(cov_values) != 21:
            raise FormatError(f"covariance has {len(cov_values)} values, not 21")
        seg["cov"].append((cov_epoch, cov_frame, cov_values))
        cov_epoch, cov_values = None, []

    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        where = f"line {number}"
        if not line:
            continue
        if line == "COMMENT" or line.startswith("COMMENT "):
            comments.append(line[7:].strip())
        elif line == "META_START":
            seg = _new_segment()
            segments.append(seg)
            mode = "meta"
        elif line == "META_STOP":
            mode = "data"
        elif line == "COVARIANCE_START":
            if mode != "data":
                raise FormatError(f"{where}: COVARIANCE_START outside a segment")
            mode, cov_frame = "cov", None
        elif line == "COVARIANCE_STOP":
            close_matrix()
            mode = "data"
        elif "=" in line:
            key, value = (p.strip() for p in line.split("=", 1))
            if mode == "header":
                seen_version |= key == "CCSDS_OEM_VERS"
            elif mode == "meta":
                seg["meta"][key] = value
            elif mode == "cov" and key == "EPOCH":
                close_matrix()
                cov_epoch = _parse_epoch(value)
            elif mode == "cov" and key == "COV_REF_FRAME":
                # Kept for later matrices of the same block that omit it.
                cov_frame = value
            else:
                raise FormatError(f"{where}: unexpected keyword {key}")
        elif mode == "data":
            parts = line.split()
            if len(parts) not in (7, 10):  # 10 = with accelerations, not used
                raise FormatError(f"{where}: expected 7 or 10 fields")
            seg["epochs"].append(_parse_epoch(parts[0]))
            seg["states"].append(_floats(parts[1:7], where))
        elif mode == "cov" and cov_epoch is not None:
            cov_values += _floats(line.split(), where)
        else:
            raise FormatError(f"{where}: unexpected content")
    if not seen_version:
        raise FormatError("CCSDS_OEM_VERS is missing")
    if mode != "data":
        raise FormatError(f"file ends inside its {mode} section")
    return _build(segments, "OEM-KVN", comments, object_id)


_XYZ = ["X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT"]
_COV_TAGS = [f"C{_XYZ[i]}_{_XYZ[j]}" for i, j in zip(*_TRIL)]


def parse_oem_xml(text: str, object_id: str | None = None) -> Ephemeris:
    """Parse a CCSDS OEM in XML, bare or wrapped in <ndm>."""
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise FormatError("XML with a DTD is refused")
    try:
        # The declared encoding no longer applies to an already decoded string.
        root = ET.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", text))
    except ET.ParseError as exc:
        raise FormatError(f"invalid XML: {exc}") from exc
    for el in root.iter():
        if isinstance(el.tag, str):
            el.tag = el.tag.rsplit("}", 1)[-1]

    def value(parent: ET.Element, tag: str, units: str | None = None) -> str:
        el = parent.find(tag)
        if el is None or not (el.text or "").strip():
            raise FormatError(f"<{tag}> is missing in <{parent.tag}>")
        got = el.get("units")
        if units and got and got.replace("**", "").lower() != units:
            raise FormatError(f"<{tag}> has units {got!r}, expected {units!r}")
        return el.text.strip()

    segments = []
    for node in root.iter("segment"):
        meta_node, data = node.find("metadata"), node.find("data")
        if meta_node is None or data is None:
            raise FormatError("<segment> lacks metadata or data")
        seg = _new_segment({
            c.tag: (c.text or "").strip() for c in meta_node if c.tag != "COMMENT"
        })
        for sv in data.findall("stateVector"):
            seg["epochs"].append(_parse_epoch(value(sv, "EPOCH")))
            row = [value(sv, k, "km") for k in _XYZ[:3]]
            row += [value(sv, k, "km/s") for k in _XYZ[3:]]
            seg["states"].append(_floats(row, "<stateVector>"))
        for cm in data.findall("covarianceMatrix"):
            values = _floats([value(cm, k) for k in _COV_TAGS], "<covarianceMatrix>")
            frame = cm.findtext("COV_REF_FRAME")
            seg["cov"].append((_parse_epoch(value(cm, "EPOCH")), frame, values))
        segments.append(seg)
    comments = [(c.text or "").strip() for c in root.iter("COMMENT")]
    return _build(segments, "OEM-XML", comments, object_id)


_ITC_TIME = re.compile(r"(\d{4})(\d{3})(\d\d)(\d\d)(\d\d)(?:\.(\d*))?")
# Neither ITC layout names its frame, centre or time system. These are the
# Spaceflight Safety Handbook's rules (MEME of J2000), with UTC and Earth assumed.
_ITC_META = {"REF_FRAME": "EME2000", "CENTER_NAME": "EARTH", "TIME_SYSTEM": "UTC"}


def parse_modified_itc(text: str) -> Ephemeris:
    """Parse the "modified ITC" layout.

    Four header lines, the fourth naming the covariance frame (usually UVW = RTN);
    then per epoch one line ``yyyyDOYhhmmss.sss x y z vx vy vz`` and three lines
    with the 21 lower-triangle covariance values, row by row. The handbook does not
    state that order; real Starlink files confirm it (tests/test_modified_itc.py).
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    header, body = lines[:4], lines[4:]
    if len(header) < 4 or not body or len(body) % 4:
        raise FormatError("modified ITC needs 4 header lines and 4 lines per epoch")
    cov_frame = header[3].upper()
    seg = _new_segment(dict(_ITC_META))
    for k in range(0, len(body), 4):
        parts = body[k].split()
        m = _ITC_TIME.fullmatch(parts[0])
        if not m or len(parts) != 7:
            raise FormatError(f"bad state line {body[k][:40]!r}")
        year, doy, hh, mm, ss, frac = m.groups()
        epoch = _make_epoch(int(year), doy, None, None, hh, mm, ss, frac)
        values = _floats(" ".join(body[k + 1:k + 4]).split(), "covariance")
        if len(values) != 21:
            raise FormatError(f"covariance has {len(values)} values, not 21")
        seg["epochs"].append(epoch)
        seg["states"].append(_floats(parts[1:], "state line"))
        seg["cov"].append((epoch, cov_frame, values))
    return _build([seg], "ITC-MODIFIED", header[:3])


_NASA_LINE = re.compile(r"(\d\d)(\d{3})\s+(\d\d)(\d\d)(\d\d)(?:\.(\d*))?((?:\s+\S+){6})")


def parse_nasa_itc(text: str) -> Ephemeris:
    """Parse the header-less NASA layout: ``YYDOY HHMMSS.SSS x y z vx vy vz``."""
    seg = _new_segment(dict(_ITC_META))
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        m = _NASA_LINE.fullmatch(line.strip())
        if not m:
            raise FormatError(f"line {number}: not a NASA ephemeris line")
        yy, doy, hh, mm, ss, frac, rest = m.groups()
        year = int(yy) + (2000 if int(yy) < 57 else 1900)
        seg["epochs"].append(_make_epoch(year, doy, None, None, hh, mm, ss, frac))
        seg["states"].append(_floats(rest.split(), f"line {number}"))
    return _build([seg], "NASA-ITC", [])


def detect_format(text: str) -> str:
    """Return OEM-XML, OEM-KVN, NASA-ITC or ITC-MODIFIED; else raise FormatError."""
    head = text.lstrip()[:4000]
    lines = [ln.strip() for ln in head.splitlines() if ln.strip()]
    if head.startswith("<"):
        if re.search(r"<(\w+:)?oem\b", head):
            return "OEM-XML"
        raise FormatError("markup, but not an OEM (a web page or another message?)")
    if any(ln.startswith("CCSDS_OEM_VERS") for ln in lines):
        return "OEM-KVN"
    if lines and _NASA_LINE.fullmatch(lines[0]):
        return "NASA-ITC"
    if len(lines) > 4 and _ITC_TIME.fullmatch(lines[4].split()[0]):
        return "ITC-MODIFIED"
    raise FormatError("unrecognised ephemeris format")


ZIP_MAGIC = b"PK\x03\x04"


def unzip_all(data: bytes, depth: int = 0) -> list[tuple[str, bytes]]:
    """(name, content) of every file in a zip, opening zips inside it (JSC nests them) to depth 3."""
    out = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                if info.file_size > 200_000_000:
                    raise FormatError(f"{info.filename} is larger than 200 MB")
                raw = z.read(info)
                out += unzip_all(raw, depth + 1) if raw[:4] == ZIP_MAGIC and depth < 3 else [(info.filename, raw)]
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:   # damaged or encrypted
        raise FormatError(f"unreadable zip: {exc}") from exc
    return out


def _unzip(data: bytes) -> bytes:
    """The one ephemeris in a zip. The same ephemeris in several encodings: KVN first, then XML."""
    found = {}
    for name, raw in unzip_all(data):
        try:
            found.setdefault(detect_format(raw[:20000].decode("utf-8-sig", "replace")), []).append((name, raw))
        except FormatError:
            continue
    for fmt in ("OEM-KVN", "OEM-XML", "ITC-MODIFIED", "NASA-ITC"):
        if fmt in found:
            if len(found[fmt]) > 1:
                raise FormatError(f"zip holds {len(found[fmt])} {fmt} ephemerides: {[n for n, _ in found[fmt]][:5]}")
            return found[fmt][0][1]
    raise FormatError("no ephemeris in the zip")


def parse_ephemeris(data: bytes | str, object_id: str | None = None) -> Ephemeris:
    """Detect the format and parse. object_id selects one object of an OEM. A zip must hold one file."""
    if isinstance(data, bytes) and data[:4] == ZIP_MAGIC:
        data = _unzip(data)
    if isinstance(data, bytes):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
    else:
        text = data.removeprefix("\ufeff")
    fmt = detect_format(text)
    if fmt == "OEM-KVN":
        return parse_oem_kvn(text, object_id)
    if fmt == "OEM-XML":
        return parse_oem_xml(text, object_id)
    if object_id is not None:
        raise FormatError(f"{fmt} files do not name their object")
    return parse_modified_itc(text) if fmt == "ITC-MODIFIED" else parse_nasa_itc(text)


# --------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------


@contextmanager
def _offline_iers():
    """Use astropy's bundled Earth-orientation table; never go to the network.

    UT1 and polar motion enter GCRS -> ITRS -> TEME once in each direction and
    cancel, so a stale table does not matter for this conversion.
    """
    with (
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("iers_degraded_accuracy", "ignore"),
    ):
        yield


def frame_bias() -> np.ndarray:
    """B in r_EME2000 = B @ r_GCRF (IAU 2000; about 23 mas, 0.8 m in LEO)."""
    return erfa.bp00(erfa.DJ00, 0.0)[0]


def _states_to(df: pd.DataFrame, src: str, dst: str) -> np.ndarray:
    """(n, 6) states of df rotated between the supported inertial frames."""
    states = df[STATE_COLS].to_numpy(float)
    if src == dst:
        return states
    if src not in ("EME2000", "GCRF"):
        raise ValueError(f"cannot convert from frame {src!r} to {dst!r}")
    r, v = states[:, :3], states[:, 3:]
    if src == "EME2000":
        r, v = r @ frame_bias(), v @ frame_bias()  # row vectors: B.T applied
    if dst == "GCRF":
        return np.hstack([r, v])
    if dst == "EME2000":
        return np.hstack([r @ frame_bias().T, v @ frame_bias().T])
    if dst != "TEME":
        raise ValueError(f"cannot convert from frame {src!r} to {dst!r}")
    rep = CartesianRepresentation(
        r.T * u.km, differentials=CartesianDifferential(v.T * u.km / u.s)
    )
    with _offline_iers():
        obstime = _astropy_time(df["t"])
        out = GCRS(rep, obstime=obstime).transform_to(TEME(obstime=obstime))
        return np.vstack([
            out.cartesian.xyz.to_value(u.km),
            out.velocity.d_xyz.to_value(u.km / u.s),
        ]).T


def to_teme(ephem: Ephemeris | pd.DataFrame,
            ref_frame: str | None = None) -> Ephemeris | pd.DataFrame:
    """Convert to TEME of date; the return type matches the input.

    The source frame is ``ref_frame`` or df.attrs["ref_frame"]. EME2000/J2000
    goes through the frame bias to GCRF first; GCRF and TEME are accepted too.
    For an Ephemeris, covariances come back in RTN, which does not depend on the
    inertial frame.
    """
    if isinstance(ephem, Ephemeris):
        df = to_teme(ephem.df, ref_frame)
        if ephem.cov is None:
            return Ephemeris(df, None, None, ephem.segment)
        frames = np.where(ephem.cov_frame != "", "RTN", "").astype(object)
        cov = covariance_rtn(ephem, ref_frame)
        return Ephemeris(df, cov, frames, ephem.segment)

    src = ref_frame or ephem.attrs.get("ref_frame")
    if not src:
        raise ValueError("source frame unknown: pass ref_frame")
    if ephem.attrs.get("center", "EARTH").upper() != "EARTH":
        raise ValueError("TEME needs an Earth-centred ephemeris")
    out = ephem.copy()
    out[STATE_COLS] = _states_to(ephem, _frame_name(src), "TEME")
    out.attrs = {**ephem.attrs, "ref_frame": "TEME"}
    return out


def _rtn_basis(states: np.ndarray) -> np.ndarray:
    """(n, 3, 3); rows are the radial, along-track, cross-track unit vectors."""
    r, v = states[:, :3], states[:, 3:]
    radial = r / np.linalg.norm(r, axis=1, keepdims=True)
    cross = np.cross(r, v)
    cross /= np.linalg.norm(cross, axis=1, keepdims=True)
    return np.stack([radial, np.cross(cross, radial), cross], axis=1)


def _tnw_basis(states: np.ndarray) -> np.ndarray:
    """(n, 3, 3); rows are T (velocity), N = W x T, W (orbit normal)."""
    r, v = states[:, :3], states[:, 3:]
    t = v / np.linalg.norm(v, axis=1, keepdims=True)
    w = np.cross(r, v)
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    return np.stack([t, np.cross(w, t), w], axis=1)


def covariance_rtn(ephem: Ephemeris, ref_frame: str | None = None) -> np.ndarray:
    """Covariances rotated to RTN, (n, 6, 6), NaN where the file has none.

    RTN and TNW are treated as inertially fixed at each epoch: velocity terms are
    rotated, with no omega-cross-r term.
    """
    if ephem.cov is None:
        raise ValueError("ephemeris has no covariance")
    src = _frame_name(ref_frame or ephem.meta["ref_frame"])
    out = np.full_like(ephem.cov, np.nan)
    for name in set(ephem.cov_frame) - {""}:
        rows = np.flatnonzero(ephem.cov_frame == name)
        cov = ephem.cov[rows]
        if name in _RTN_FRAMES:
            out[rows] = cov
            continue
        df = ephem.df.iloc[rows]
        if name in _TNW_FRAMES:
            states = df[STATE_COLS].to_numpy(float)
            rot = _rtn_basis(states) @ _tnw_basis(states).transpose(0, 2, 1)
        else:
            rot = _rtn_basis(_states_to(df, src, name))
        m = np.zeros((len(rows), 6, 6))
        m[:, :3, :3] = m[:, 3:, 3:] = rot
        out[rows] = m @ cov @ m.transpose(0, 2, 1)
    return out


# --------------------------------------------------------------------------
# Interpolation
# --------------------------------------------------------------------------


def _hermite(tn: np.ndarray, rn: np.ndarray, vn: np.ndarray, t: np.ndarray):
    """Osculating Hermite interpolation, one node window per query.

    tn (m, N), rn and vn (m, N, 3), t (m,). Degree is 2N - 1. Returns r, v.
    """
    n = tn.shape[1]
    scale = (tn[:, -1] - tn[:, 0])[:, None]
    x = (tn - tn[:, :1]) / scale
    s = (t[:, None] - tn[:, :1]) / scale
    r = np.zeros((len(t), 3))
    v = np.zeros((len(t), 3))
    for j in range(n):
        others = [k for k in range(n) if k != j]
        gap = x[:, [j]] - x[:, others]
        lj = np.prod((s - x[:, others]) / gap, axis=1)
        dlj = sum(
            np.prod((s - x[:, rest]) / (x[:, [j]] - x[:, rest]), axis=1)
            / (x[:, j] - x[:, k])
            for k in others
            for rest in [[q for q in others if q != k]]
        )
        slope = np.sum(1.0 / gap, axis=1)  # l_j'(x_j)
        d = s[:, 0] - x[:, j]
        h = (1 - 2 * d * slope) * lj**2
        dh = -2 * slope * lj**2 + (1 - 2 * d * slope) * 2 * lj * dlj
        g = d * lj**2
        dg = lj**2 + 2 * d * lj * dlj
        r += h[:, None] * rn[:, j] + (g[:, None] * scale) * vn[:, j]
        v += dh[:, None] / scale * rn[:, j] + dg[:, None] * vn[:, j]
    return r, v


def _smooth_runs(tn: np.ndarray, max_ratio: float = 10.0) -> np.ndarray:
    """Label each interval with a run of comparable steps.

    JSC files switch from minutes to seconds during a burn, where acceleration
    jumps. A window mixing the two would smear the jump over the long step, so
    windows stay inside one run. Repeated epochs also end a run.
    """
    dt = np.diff(tn)
    if dt.size == 0:
        return np.zeros(0, dtype=int)
    a, b = dt[:-1], dt[1:]
    small, large = np.minimum(a, b), np.maximum(a, b)
    return np.concatenate([[0], np.cumsum((small <= 0) | (large > max_ratio * small))])


def interpolate(ephem: Ephemeris, t: pd.Series, n_nodes: int = 4) -> pd.DataFrame:
    """Hermite-interpolate states, in the ephemeris' own frame, at UTC times t.

    Uses n_nodes states around each time (degree 2 * n_nodes - 1). Never crosses
    a segment or a step-size change, and gives NaN outside the usable spans.
    Column n_nodes reports how many states were used (0 = outside).
    """
    if n_nodes < 2:
        raise ValueError("n_nodes must be at least 2")
    query = _utc_series(pd.Series(t).reset_index(drop=True))
    out, used, _ = _interpolate(ephem, query, n_nodes)
    df = pd.DataFrame(out, columns=STATE_COLS)
    df.insert(0, "t", query)
    df["n_nodes"] = used
    df.attrs = dict(ephem.meta)
    return df


def _interpolate(ephem: Ephemeris, query: pd.Series, n_nodes: int):
    """Returns states (m, 6), nodes used (m,), segment index (m,) or -1."""
    m = len(query)
    out = np.full((m, 6), np.nan)
    used = np.zeros(m, dtype=int)
    seg_of = np.full(m, -1)
    if m == 0:
        return out, used, seg_of
    tq, te = _elapsed(ephem, query)
    states = ephem.df[STATE_COLS].to_numpy(float)
    # Later segments win where usable spans touch (post-manoeuvre state).
    for k, info in enumerate(ephem.meta["segments"]):
        rows = np.flatnonzero(ephem.segment == k)
        if len(rows) < 2:
            continue
        tn, sn = te[rows], states[rows]
        inside = np.flatnonzero(
            (query >= info["start"]).to_numpy() & (query <= info["stop"]).to_numpy()
            & (tq >= tn[0]) & (tq <= tn[-1])
        )
        if not inside.size:
            continue
        run = _smooth_runs(tn)
        i = np.clip(np.searchsorted(tn, tq[inside], side="right") - 1, 0, len(run) - 1)
        first = np.searchsorted(run, run[i], side="left")
        last = np.searchsorted(run, run[i], side="right")  # last node of the run
        size = np.minimum(n_nodes, last - first + 1)
        start = np.clip(i - (size // 2 - 1), first, last - size + 1)
        for n in np.unique(size):
            pick = size == n
            idx = start[pick][:, None] + np.arange(n)
            if np.any(tn[idx[:, -1]] <= tn[idx[:, 0]]):
                raise FormatError("segment ends in repeated epochs")
            r, v = _hermite(tn[idx], sn[idx, :3], sn[idx, 3:], tq[inside[pick]])
            out[inside[pick]] = np.hstack([r, v])
            used[inside[pick]] = n
        seg_of[inside] = k
    return out, used, seg_of


def _elapsed(ephem: Ephemeris, query: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Elapsed SI seconds (leap seconds counted) of query and ephemeris epochs."""
    with _offline_iers():
        te = _astropy_time(ephem.df["t"])
        t0 = te[0]
        return (_astropy_time(query) - t0).to_value("s"), (te - t0).to_value("s")


def _interpolate_cov(ephem: Ephemeris, query: pd.Series, seg_of: np.ndarray):
    """Linear in RTN between covariance epochs of one segment (stays PSD)."""
    out = np.full((len(query), 6, 6), np.nan)
    tq, te = _elapsed(ephem, query)
    have = ephem.cov_frame != ""
    for k in set(seg_of) - {-1}:
        rows = np.flatnonzero(have & (ephem.segment == k))
        if not rows.size:
            continue
        tn, pn = te[rows], ephem.cov[rows]
        q = np.flatnonzero((seg_of == k) & (tq >= tn[0]) & (tq <= tn[-1]))
        hi = np.minimum(np.searchsorted(tn, tq[q], side="right"), len(tn) - 1)
        lo = np.maximum(hi - 1, 0)
        span = tn[hi] - tn[lo]
        w = np.where(span > 0, (tq[q] - tn[lo]) / np.where(span > 0, span, 1), 0.0)
        w = w[:, None, None]
        out[q] = (1 - w) * pn[lo] + w * pn[hi]
    return out


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------


def compare(ephem: Ephemeris, predicted_teme_df: pd.DataFrame,
            n_nodes: int = 4) -> pd.DataFrame:
    """Predicted minus ephemeris, in the ephemeris' RTN frame, at common times.

    predicted_teme_df needs t, x, y, z in TEME km; vx, vy, vz (km/s) are optional.
    Predictions outside the ephemeris' usable spans are dropped.

    Columns: t, radial, along, cross, distance (km); with predicted velocities
    also v_radial, v_along, v_cross (km/s, inertial difference projected on RTN);
    interp_nodes. With covariance also mahalanobis (position, 3 degrees of
    freedom), NaN where the covariance is absent or not positive definite. It uses
    the ephemeris covariance only, not the prediction's own uncertainty.

    "along" is the transverse axis, equal to the velocity direction only for a
    circular orbit.
    """
    missing = {"t", "x", "y", "z"} - set(predicted_teme_df.columns)
    if missing:
        raise ValueError(f"prediction lacks columns {sorted(missing)}")
    frame = predicted_teme_df.attrs.get("ref_frame", "TEME")
    if _frame_name(frame) != "TEME":
        raise ValueError(f"prediction is in {frame}, not TEME")

    pred = predicted_teme_df.reset_index(drop=True)
    query = _utc_series(pred["t"])
    if query.isna().any():
        raise ValueError("prediction has missing times")
    ref = to_teme(ephem)
    states, used, seg_of = _interpolate(ref, query, n_nodes)
    keep = used > 0
    pred, query, states = pred[keep], query[keep], states[keep]
    basis = _rtn_basis(states)

    diff = pred[["x", "y", "z"]].to_numpy(float) - states[:, :3]
    rtn = np.einsum("nij,nj->ni", basis, diff)
    out = pd.DataFrame(rtn, columns=["radial", "along", "cross"])
    out.insert(0, "t", query.to_numpy())
    out["t"] = _utc_series(out["t"])
    out["distance"] = np.linalg.norm(rtn, axis=1)
    if {"vx", "vy", "vz"} <= set(pred.columns):
        dv = pred[["vx", "vy", "vz"]].to_numpy(float) - states[:, 3:]
        out[["v_radial", "v_along", "v_cross"]] = np.einsum("nij,nj->ni", basis, dv)
    out["interp_nodes"] = used[keep]
    if ref.cov is not None:
        cov = _interpolate_cov(ref, query, seg_of[keep])
        out["mahalanobis"] = _mahalanobis(rtn, cov[:, :3, :3])
    out.attrs = {"object_name": ref.meta["object_name"],
                 "object_id": ref.meta["object_id"], "sign": "predicted - ephemeris"}
    return out


def _mahalanobis(d: np.ndarray, cov: np.ndarray) -> np.ndarray:
    out = np.full(len(d), np.nan)
    ok = np.isfinite(cov).all(axis=(1, 2)) & np.isfinite(d).all(axis=1)
    rows = np.flatnonzero(ok)
    if rows.size:
        eig = np.linalg.eigvalsh(cov[rows])
        rows = rows[eig[:, 0] > 1e-14 * np.abs(eig[:, -1])]
    if rows.size:
        solved = np.linalg.solve(cov[rows], d[rows, :, None])[:, :, 0]
        out[rows] = np.sqrt(np.einsum("ni,ni->n", d[rows], solved))
    return out


# --------------------------------------------------------------------------
# Live check
# --------------------------------------------------------------------------


def verify_live() -> None:
    """Exercise every endpoint once and print what came back (no secrets)."""
    client = SpaceTrackPublicFiles()

    def attempt(label, func):
        try:
            return func()
        except (JscEphemError, requests.RequestException) as exc:
            print(f"{label}: FAILED: {type(exc).__name__}: {exc}")
            return None

    dirs = attempt("dirs", client.list_dirs)
    if dirs is not None:
        print("dirs:", json.dumps(dirs)[:600])
    files = attempt("loadpublicdata", client.list_files)
    if files is not None:
        records = files if isinstance(files, list) else [files]
        hits = [r for r in records if "nasajsc" in json.dumps(r).lower()]
        print(f"loadpublicdata: {len(records)} records, {len(hits)} mention nasajsc")
        print(json.dumps(hits[:5], indent=1)[:3000])
    readme = attempt("ReadMe", lambda: unzip_all(client.fetch_latest(FILE_README)))
    for name, raw in readme or []:
        print(f"--- {name} ({len(raw)} bytes) ---")
        print(raw[:8000].decode("utf-8", "replace"))
    for file_id in (FILE_15DAY, FILE_8WEEK):
        eph = attempt(
            f"series {file_id}", lambda i=file_id: parse_ephemeris(client.fetch_latest(i))
        )
        if eph is not None:
            m, t = eph.meta, eph.df["t"]
            print(f"{file_id}: {m['format']} {m['object_name']!r} {m['object_id']!r} "
                  f"{m['ref_frame']}/{m['center']} n={len(t)} "
                  f"{t.iloc[0]} .. {t.iloc[-1]} covariance={eph.cov is not None}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    verify_live()
