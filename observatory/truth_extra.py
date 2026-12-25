"""Extra orbit-truth sources: precise orbits of altimetry and Sentinel satellites.

Every loader returns a DataFrame with columns ``t, x, y, z``:

* ``t``       naive ``datetime64[ns]``, UTC
* ``x, y, z`` Earth-fixed (ITRF) centre-of-mass position in METRES

Sources
-------
CDDIS   CNES/SSALTO POE orbits (SP3, ``.Z``) archived by the International DORIS
        Service. Files are found through NASA's public CMR search; downloading
        needs an Earthdata login (EARTHDATA_TOKEN, or EARTHDATA_USER and
        EARTHDATA_PASS).
CDSE    Copernicus POD Service AUX_POEORB files (EOF XML) for Sentinel-1/2/3 and
        the CNES POE package (a tar holding one EOF file) for Sentinel-6. Searching is public; downloading
        needs CDSE_USER and CDSE_PASS.

Credentials are read from environment variables only (``.netrc`` is ignored).
The cache directory is ``$THERMOSWARM_TRUTH_CACHE``, else
``~/.cache/thermoswarm/truth_extra``.

``.Z`` files
------------
``.Z`` is Unix ``compress`` (LZW), which neither gzip nor zlib in the standard
library can read. :func:`unlzw` is a small pure-Python decoder, so no extra
package is needed. By hand, ``gzip -dc file.Z`` or ``uncompress`` also works.

Time scales
-----------
The time system comes from the SP3 header and is never assumed: DORIS orbits may
be in TAI (UTC + 37 s since 2017) while GNSS orbits are normally in GPS time
(UTC + 18 s). Confusing the two is a 19 s error, about 140 km along track. A file
that does not state its time system raises :class:`TimeSystemError`.
"""

from __future__ import annotations

import gzip
import io
import logging
import os
import random
import re
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests

__all__ = [
    "EXTRA_TRUTH_SATS",
    "UNAVAILABLE_TRUTH_SATS",
    "AuthError",
    "DownloadError",
    "NotFoundError",
    "Sp3Data",
    "Sp3FormatError",
    "TimeSystemError",
    "TruthError",
    "TruthUnavailableError",
    "decompress",
    "get_truth",
    "parse_eof",
    "parse_sp3",
    "to_utc",
    "unlzw",
]

log = logging.getLogger(__name__)

USER_AGENT = "ThermoSwarm-Observatory/1.0 (research)"
TIMEOUT = (15, 120)  # connect, read (seconds)
MAX_ATTEMPTS = 5
BACKOFF_BASE_S = 2.0
BACKOFF_MAX_S = 60.0
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})

CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
CMR_COLLECTION = "C1602851234-CDDIS"  # DORIS satellite orbit products
CDDIS_HOST = "cddis.nasa.gov"
URS_HOST = "urs.earthdata.nasa.gov"

CDSE_TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
)
CDSE_CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products({id})/$value"
CDSE_DOMAIN = "dataspace.copernicus.eu"

#: {norad_id: (name, source, product)}.
#: CDDIS product: directory below https://cddis.nasa.gov/archive/doris/products/orbits/
#: CDSE product:  product-name prefix in the OData catalogue.
EXTRA_TRUTH_SATS: dict[int, tuple[str, str, str]] = {
    41240: ("Jason-3", "CDDIS", "ssa/ja3"),
    41335: ("Sentinel-3A", "CDDIS", "ssa/s3a"),
    43437: ("Sentinel-3B", "CDDIS", "ssa/s3b"),
    46984: ("Sentinel-6A Michael Freilich", "CDDIS", "ssa/s6a"),
    66514: ("Sentinel-6B", "CDDIS", "ssa/s6b"),
    54754: ("SWOT", "CDDIS", "ssa/swo"),
    36508: ("CryoSat-2", "CDDIS", "ssa/cs2"),
    39086: ("SARAL", "CDDIS", "ssa/srl"),
    46469: ("HY-2C", "CDDIS", "ssa/h2c"),
    48621: ("HY-2D", "CDDIS", "ssa/h2d"),
    69737: ("HY-2E", "CDDIS", "ssa/h2e"),
    100690: ("Sentinel-3C", "CDDIS", "ssa/s3c"),  # commissioning: one arc by 2026-12-22
    39634: ("Sentinel-1A", "CDSE", "S1A_OPER_AUX_POEORB"),
    62261: ("Sentinel-1C", "CDSE", "S1C_OPER_AUX_POEORB"),
    66315: ("Sentinel-1D", "CDSE", "S1D_OPER_AUX_POEORB"),  # from 2026-01-09
    40697: ("Sentinel-2A", "CDSE", "S2A_OPER_AUX_POEORB"),  # until 2025-01-22
    42063: ("Sentinel-2B", "CDSE", "S2B_OPER_AUX_POEORB"),
    60989: ("Sentinel-2C", "CDSE", "S2C_OPER_AUX_POEORB"),
}

#: Second source, tried when the first fails or has nothing for the interval.
_FALLBACK_SOURCES: dict[int, tuple[str, str]] = {
    41335: ("CDSE", "S3A_OPER_AUX_POEORB"),
    43437: ("CDSE", "S3B_OPER_AUX_POEORB"),
    46984: ("CDSE", "S6A_AX____POE__AX"),
    66514: ("CDSE", "S6B_AX____POE__AX"),
}

#: Reprocessed files published under another name: {product: (other prefix, last day)}.
_REPROCESSED: dict[str, tuple[str, str]] = {
    "S3A_OPER_AUX_POEORB": ("S3A_REP1_AUX_POEORB", "2016-04-02"),
}

#: Satellites asked for but without a public precise-orbit product.
UNAVAILABLE_TRUTH_SATS: dict[int, tuple[str, str]] = {
    43613: (
        "ICESat-2",
        "no public precise-orbit file was found: NASA's CMR lists only ATL02/ATL03 "
        "science granules for this mission, not the GSFC POD ephemeris",
    ),
}

# IAG SP3 satellite codes; only needed if a file holds several satellites.
_SP3_IDS: dict[int, str] = {
    41240: "L39",
    41335: "L74",
    43437: "L75",
    46984: "L40",
    54754: "L76",
    36508: "L12",
    39086: "L46",
    46469: "L69",
    48621: "L78",
}

_TRUTH_COLUMNS = ["t", "x", "y", "z"]


class TruthError(RuntimeError):
    """Base class for errors raised by this module."""


class Sp3FormatError(TruthError, ValueError):
    """The file is not usable SP3."""


class TimeSystemError(Sp3FormatError):
    """The time system is missing or unknown."""


class DownloadError(TruthError):
    """A product could not be found or downloaded."""


class NotFoundError(DownloadError):
    """The server does not have the file (HTTP 404 or 410)."""


class AuthError(DownloadError):
    """Credentials are missing or were refused."""


class TruthUnavailableError(TruthError, KeyError):
    """No precise-orbit source is known for this satellite."""

    def __str__(self) -> str:  # KeyError would show the repr
        return str(self.args[0]) if self.args else ""


# --------------------------------------------------------------------------
# Time scales
# --------------------------------------------------------------------------

# (UTC date from which it applies, TAI - UTC in seconds), IERS Bulletin C.
# Add a row here if a new leap second is announced.
_LEAP_SECONDS = (
    ("1972-01-01", 10), ("1972-07-01", 11), ("1973-01-01", 12), ("1974-01-01", 13),
    ("1975-01-01", 14), ("1976-01-01", 15), ("1977-01-01", 16), ("1978-01-01", 17),
    ("1979-01-01", 18), ("1980-01-01", 19), ("1981-07-01", 20), ("1982-07-01", 21),
    ("1983-07-01", 22), ("1985-07-01", 23), ("1988-01-01", 24), ("1990-01-01", 25),
    ("1991-01-01", 26), ("1992-07-01", 27), ("1993-07-01", 28), ("1994-07-01", 29),
    ("1996-01-01", 30), ("1997-07-01", 31), ("1999-01-01", 32), ("2006-01-01", 33),
    ("2009-01-01", 34), ("2012-07-01", 35), ("2015-07-01", 36), ("2017-01-01", 37),
)  # fmt: skip
_LEAP_OFFSETS = np.array([s for _, s in _LEAP_SECONDS], dtype="timedelta64[s]").astype(
    "timedelta64[ns]"
)
_LEAP_STARTS_TAI = np.array([d for d, _ in _LEAP_SECONDS], dtype="datetime64[ns]") + _LEAP_OFFSETS

# TAI minus system time, in seconds, for the SP3 time systems tied to TAI.
_TAI_MINUS_SYSTEM = {"TAI": 0, "GPS": 19, "GAL": 19, "QZS": 19, "IRN": 19, "BDT": 33}
# SP3 defines GLO as the GLONASS UTC scale.
_UTC_SYSTEMS = frozenset({"UTC", "GLO"})


def to_utc(times, time_system: str) -> np.ndarray:
    """Convert epochs in an SP3 time system to UTC ``datetime64[ns]``.

    ``datetime64`` has no 23:59:60, so an epoch inside a leap second gets the label
    of the following second (00:00:00.x), as POSIX time does.
    """
    t = np.asarray(times, dtype="datetime64[ns]")
    system = time_system.strip().upper()
    if system in _UTC_SYSTEMS:
        return t.copy()
    if system not in _TAI_MINUS_SYSTEM:
        raise TimeSystemError(f"unknown SP3 time system {time_system!r}")
    tai = t + np.timedelta64(_TAI_MINUS_SYSTEM[system], "s")
    index = np.searchsorted(_LEAP_STARTS_TAI, tai, side="right") - 1
    if np.any(index < 0):
        raise TimeSystemError("epochs before 1972 are not supported")
    return tai - _LEAP_OFFSETS[index]


def _utc_timestamp(value) -> pd.Timestamp:
    """Naive UTC timestamp; naive input is taken as UTC."""
    ts = pd.Timestamp(value)
    if ts is pd.NaT:
        raise ValueError("start_utc and end_utc must be valid times")
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo else ts


# --------------------------------------------------------------------------
# Decompression
# --------------------------------------------------------------------------


def unlzw(data: bytes) -> bytes:
    """Decode a Unix ``compress`` (``.Z``) stream."""
    if len(data) < 3 or data[:2] != b"\x1f\x9d":
        raise ValueError("not a .Z (Unix compress) stream")
    max_bits, block_mode = data[2] & 0x1F, bool(data[2] & 0x80)
    if not 9 <= max_bits <= 16:
        raise ValueError(f"unsupported .Z code width {max_bits}")

    literals = [bytes((i,)) for i in range(256)]
    first_table = literals + [b""] if block_mode else literals  # 256 is CLEAR
    table = list(first_table)
    max_size = 1 << max_bits
    out: list[bytes] = []
    previous: bytes | None = None
    width = 9
    pos = segment = 24  # bit positions; a segment is a run of one code width
    total_bits = len(data) * 8

    while True:
        clear = False
        if len(table) > (1 << width) - 1 and width < max_bits:
            next_width = width + 1
        else:
            if pos + width > total_bits:
                break
            chunk = int.from_bytes(data[pos >> 3 : (pos >> 3) + 4], "little")
            code = (chunk >> (pos & 7)) & ((1 << width) - 1)
            pos += width
            clear = block_mode and code == 256
            next_width = 9

        if clear or next_width > width:
            # The encoder writes codes in groups of eight and pads the last group
            # whenever the width changes.
            group = width * 8
            pos = segment + -(-(pos - segment) // group) * group
            segment, width = pos, next_width
            if clear:
                table, previous = list(first_table), None
            continue

        if code < len(table):
            entry = table[code]
        elif code == len(table) and previous is not None:
            entry = previous + previous[:1]
        else:
            raise ValueError("corrupt .Z stream")
        out.append(entry)
        if previous is not None and len(table) < max_size:
            table.append(previous + entry[:1])
        previous = entry
    return b"".join(out)


def decompress(data: bytes) -> bytes:
    """Undo gzip or ``.Z`` compression, recognised by content, not file name."""
    if data[:2] == b"\x1f\x8b":
        return gzip.decompress(data)
    if data[:2] == b"\x1f\x9d":
        return unlzw(data)
    return data


def _read_bytes(source) -> bytes:
    """Accept a path, raw bytes, or a binary file object."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if hasattr(source, "read"):
        return source.read()
    return Path(source).read_bytes()


# --------------------------------------------------------------------------
# SP3
# --------------------------------------------------------------------------

_BAD_KM = 999999.0
_INERTIAL_FRAMES = ("ECI", "J2000", "GCRF", "GCRS", "ICRF", "EME", "TEME", "TOD", "MOD")


@dataclass
class Sp3Data:
    """Parsed SP3 file. ``records`` has columns sat, t, x, y, z, predicted, maneuver."""

    version: str
    time_system: str
    frame: str
    orbit_type: str
    agency: str
    satellites: list[str]
    records: pd.DataFrame
    n_missing: int = 0
    complete: bool = True
    comments: list[str] = field(default_factory=list)

    def truth(self, sat: str | None = None, *, include_predicted: bool = False) -> pd.DataFrame:
        """Return ``t, x, y, z`` for one satellite, sorted by time.

        ``sat`` may be left out only when the file holds a single satellite.
        """
        if sat is None:
            if len(self.satellites) != 1:
                raise ValueError(f"file holds {self.satellites}; name one satellite")
            sat = self.satellites[0]
        elif sat not in self.satellites:
            raise KeyError(f"satellite {sat!r} not in file (has {self.satellites})")
        rows = self.records[self.records["sat"] == sat]
        if not include_predicted:
            rows = rows[~rows["predicted"]]
        return (
            rows[_TRUTH_COLUMNS]
            .drop_duplicates("t", keep="last")
            .sort_values("t")
            .reset_index(drop=True)
        )


def _sat_id(raw: str) -> str:
    """Normalise ' 1', 'G 1' and 'G01' to 'G01' (a blank system means GPS)."""
    raw = raw.ljust(3)
    system = raw[0] if raw[0] != " " else "G"
    return system + raw[1:3].strip().rjust(2, "0")


def _sp3_epoch(line: str, line_no: int) -> np.datetime64:
    try:
        year, month, day, hour, minute, second = line[1:].split()[:6]
        base = np.datetime64(f"{int(year):04d}-{int(month):02d}-{int(day):02d}", "ns")
        whole = (int(hour) * 60 + int(minute)) * 60 * 10**9
        return base + np.timedelta64(whole + round(float(second) * 1e9), "ns")
    except ValueError as exc:
        raise Sp3FormatError(f"line {line_no}: bad epoch {line.rstrip()!r}") from exc


def parse_sp3(source, *, default_time_system: str | None = None) -> Sp3Data:
    """Parse SP3-c or SP3-d (SP3-a/b also work), plain, gzip or ``.Z``.

    source
        Path, bytes, or binary file object.
    default_time_system
        Used only if an SP3-c/d header leaves the time system blank ("ccc").
        Without it such a file raises :class:`TimeSystemError`.

    A position is missing when any coordinate is unreadable or +/-999999.999999,
    or when all three are zero (the official SP3 marker). Such rows are dropped
    and counted in ``n_missing``. A bad clock does not affect the position.
    """
    text = decompress(_read_bytes(source)).decode("ascii", errors="replace")
    lines = text.splitlines()
    if not lines or not re.match(r"#[a-dA-D]", lines[0]):
        raise Sp3FormatError("not an SP3 file: first line must start with #a, #b, #c or #d")

    head = lines[0].ljust(60)
    version = head[1].lower()
    frame = head[46:51].strip()
    if frame.upper().startswith(_INERTIAL_FRAMES):
        raise Sp3FormatError(f"coordinate system {frame!r} is not Earth-fixed")
    try:
        n_epochs_header = int(head[32:39])
    except ValueError:
        n_epochs_header = None

    time_system = "GPS" if version in "ab" else None  # a and b have no such field
    seen_c = saw_eof = False
    comments: list[str] = []
    header_sats: list[str] = []
    epoch: np.datetime64 | None = None
    n_epochs = n_missing = 0
    sats, times, xyz, predicted, maneuver = [], [], [], [], []

    for line_no, line in enumerate(lines[1:], start=2):
        kind = line[:1]
        if kind == "P":
            if epoch is None:
                raise Sp3FormatError(f"line {line_no}: position before first epoch")
            sat = _sat_id(line[1:4])
            try:
                pos = (float(line[4:18]), float(line[18:32]), float(line[32:46]))
            except ValueError:
                pos = (np.nan,) * 3
            bad = not all(np.isfinite(pos)) or any(abs(v) >= _BAD_KM for v in pos)
            if bad or pos == (0.0, 0.0, 0.0):
                n_missing += 1
                continue
            sats.append(sat)
            times.append(epoch)
            xyz.append(pos)
            maneuver.append(line[78:79] == "M")
            predicted.append(line[79:80] == "P")
        elif kind == "*":
            epoch = _sp3_epoch(line, line_no)
            n_epochs += 1
        elif line.startswith("EOF"):
            saw_eof = True
            break
        elif line.startswith("%c") and not seen_c:
            seen_c = True
            declared = line[9:12].strip().upper()
            if version in "cd" and declared and declared != "CCC":
                time_system = declared
        elif line.startswith("/*"):
            comments.append(line[2:].strip())
        elif line.startswith("+ "):
            ids = (line[i : i + 3] for i in range(9, min(len(line), 60), 3))
            header_sats += [_sat_id(s) for s in ids if s.strip() not in ("", "0", "00")]
        # V, EP, EV, ++, ##, %f and %i lines carry nothing needed here.

    if time_system is None:
        if default_time_system is None:
            raise TimeSystemError(
                "the SP3 header does not state a time system; pass default_time_system"
            )
        time_system = default_time_system.strip().upper()

    complete = saw_eof and (n_epochs_header is None or n_epochs == n_epochs_header)
    if not complete:
        log.warning(
            "SP3 file looks truncated: header says %s epochs, found %d, EOF line %s",
            n_epochs_header, n_epochs, "present" if saw_eof else "missing",
        )  # fmt: skip

    metres = np.array(xyz, dtype=float).reshape(-1, 3) * 1000.0
    records = pd.DataFrame(
        {
            "sat": pd.Series(sats, dtype=object),
            "t": to_utc(np.array(times, dtype="datetime64[ns]"), time_system),
            "x": metres[:, 0],
            "y": metres[:, 1],
            "z": metres[:, 2],
            "predicted": np.array(predicted, dtype=bool),
            "maneuver": np.array(maneuver, dtype=bool),
        }
    )
    return Sp3Data(
        version=version,
        time_system=time_system,
        frame=frame,
        orbit_type=head[52:55].strip(),
        agency=head[56:60].strip(),
        satellites=list(dict.fromkeys(header_sats + sats)),
        records=records,
        n_missing=n_missing,
        complete=complete,
        comments=comments,
    )


# --------------------------------------------------------------------------
# Copernicus EOF (AUX_POEORB)
# --------------------------------------------------------------------------


def _is_nominal(quality: str) -> bool:
    """True for a good state vector: "NOMINAL" (Copernicus) or "3_ADJUST_NOMI" (CNES)."""
    return quality == "NOMINAL" or quality.endswith("_NOMI")


def parse_eof(source, *, drop_degraded: bool = True) -> pd.DataFrame:
    """Parse a Copernicus or CNES orbit file (EOF XML) into ``t, x, y, z``.

    Only Earth-fixed state vectors in metres are accepted. State vectors whose
    Quality is not nominal are dropped unless ``drop_degraded`` is False. A file with
    nothing left because its flags are unknown raises, so that a new flag cannot
    pass for "no data".
    """
    rows: list[tuple] = []
    dropped: dict[str, int] = {}
    try:
        for _, element in ET.iterparse(io.BytesIO(decompress(_read_bytes(source)))):
            tag = element.tag.rpartition("}")[2]
            if tag == "Ref_Frame" and (element.text or "").strip() != "EARTH_FIXED":
                raise TruthError(f"EOF reference frame {element.text!r} is not EARTH_FIXED")
            if tag != "OSV":
                continue
            values = {child.tag.rpartition("}")[2]: child for child in element}
            quality = (values["Quality"].text or "").strip() if "Quality" in values else "NOMINAL"
            if drop_degraded and not _is_nominal(quality):
                dropped[quality] = dropped.get(quality, 0) + 1
            else:
                if any(values[axis].get("unit", "m") != "m" for axis in "XYZ"):
                    raise TruthError("EOF positions are not in metres")
                stamp = values["UTC"].text.strip().removeprefix("UTC=")
                rows.append((stamp, *(float(values[axis].text) for axis in "XYZ")))
            element.clear()
    except (ET.ParseError, KeyError) as exc:
        raise TruthError(f"bad EOF orbit file: {exc!r}") from exc
    if dropped:
        log.warning("EOF file: dropped state vectors by Quality flag: %s", dropped)
        if not rows and not all(flag.startswith("DEGRADED") for flag in dropped):
            raise TruthError(f"EOF file has only unknown Quality flags: {sorted(dropped)}")
    frame = pd.DataFrame(rows, columns=_TRUTH_COLUMNS)
    return _clean(
        frame.assign(t=np.array(frame["t"].tolist(), dtype="datetime64[ns]")).astype(
            {"x": float, "y": float, "z": float}
        )
    )


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


def _host_in(url: str, domain: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and (host == domain or host.endswith("." + domain))


def _no_auth(request):
    """Session auth that adds nothing; being set, it stops requests using .netrc."""
    return request


class _Session(requests.Session):
    """Session that releases credentials only to the hosts they belong to.

    bearer: (token, domain) sent to that domain only.
    basic:  (user, password, host) sent to that host only.
    """

    def __init__(self, bearer=None, basic=None):
        super().__init__()
        self.headers["User-Agent"] = USER_AGENT
        self.auth = _no_auth
        self.bearer = bearer
        self.basic = basic

    def _authorise(self, prepared) -> None:
        prepared.headers.pop("Authorization", None)
        if self.bearer and _host_in(prepared.url, self.bearer[1]):
            prepared.headers["Authorization"] = f"Bearer {self.bearer[0]}"
        elif self.basic and _host_in(prepared.url, self.basic[2]):
            prepared.prepare_auth(self.basic[:2])

    def prepare_request(self, request):
        prepared = super().prepare_request(request)
        self._authorise(prepared)
        return prepared

    def rebuild_auth(self, prepared_request, response):
        self._authorise(prepared_request)


def _retry_delay(attempt: int, response=None) -> float:
    if response is not None:
        try:
            return min(max(float(response.headers.get("Retry-After", "")), 0.0), BACKOFF_MAX_S)
        except ValueError:
            pass
    return min(BACKOFF_BASE_S * 2**attempt, BACKOFF_MAX_S) * random.uniform(0.5, 1.0)


def _request(session: requests.Session, method: str, url: str, **kwargs) -> requests.Response:
    """Send a request, read the whole body, and retry transient failures."""
    kwargs.setdefault("timeout", TIMEOUT)
    where = urlsplit(url).hostname
    for attempt in range(MAX_ATTEMPTS):
        response = None
        try:
            response = session.request(method, url, **kwargs)
            declared = response.headers.get("Content-Length", "")
            if (
                response.ok
                and declared.isdigit()
                and "Content-Encoding" not in response.headers
                and len(response.content) != int(declared)
            ):
                raise requests.ConnectionError("body shorter than Content-Length")
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            problem, response = f"{type(exc).__name__}: {exc}", None
        else:
            if response.status_code in (401, 403):
                raise AuthError(f"{where} refused access (HTTP {response.status_code})")
            if response.ok:
                return response
            problem = f"HTTP {response.status_code}"
            if response.status_code in (404, 410):
                raise NotFoundError(f"{where}: {problem} for {urlsplit(url).path}")
            if response.status_code not in RETRY_STATUS:
                raise DownloadError(f"{where}: {problem}")
        if attempt + 1 < MAX_ATTEMPTS:
            delay = _retry_delay(attempt, response)
            log.info("%s: %s; retrying in %.1f s", where, problem, delay)
            time.sleep(delay)
    raise DownloadError(f"{where}: gave up after {MAX_ATTEMPTS} attempts ({problem})")


def _cache_dir() -> Path:
    configured = os.environ.get("THERMOSWARM_TRUTH_CACHE")
    return (
        Path(configured).expanduser()
        if configured
        else Path.home() / ".cache" / "thermoswarm" / "truth_extra"
    )


def _store(path: Path, data: bytes) -> None:
    """Write a cache file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".part-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------
# Reading and merging products
# --------------------------------------------------------------------------


def _orbit_members(data: bytes, depth: int = 0) -> list[tuple[str, bytes]]:
    """Find SP3 and EOF orbit files in a plain, compressed, tar or zip product."""
    data = decompress(data)
    if re.match(rb"#[a-dA-D][PV]", data):
        return [("SP3", data)]
    # The file must start with markup: an uncompressed tar (Sentinel-6) also shows the XML
    # of its first member within the first few hundred bytes.
    xml_start = data[:3] in (b"\xef\xbb\xbf", b"<?x", b"<Ea")
    if xml_start and b"<Earth_Explorer_File" in data[:4096] and b"<List_of_OSVs" in data:
        return [("EOF", data)]
    if depth >= 3:
        return []
    inner: list[bytes] = []
    if data[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            inner = [archive.read(i) for i in archive.infolist() if not i.is_dir()]
    elif tarfile.is_tarfile(io.BytesIO(data)):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
            inner = [archive.extractfile(m).read() for m in archive if m.isfile()]
    return [found for blob in inner for found in _orbit_members(blob, depth + 1)]


def _read_product(data: bytes, name: str, sp3_id: str | None) -> pd.DataFrame:
    members = _orbit_members(data)
    if not members:
        raise TruthError(f"{name}: no SP3 or EOF orbit file inside")
    kind, blob = members[0]
    if kind == "EOF":
        return parse_eof(blob)
    sp3 = parse_sp3(blob)
    log.info("%s: time system %s, frame %s", name, sp3.time_system, sp3.frame)
    if len(sp3.satellites) == 1:
        return sp3.truth()
    if sp3_id not in sp3.satellites:
        raise TruthError(f"{name}: cannot pick the satellite among {sp3.satellites}")
    return sp3.truth(sp3_id)


def _cached_orbit(relative: str, sp3_id: str | None, fetch) -> pd.DataFrame:
    """Read a product from the cache, or fetch it; only readable files are kept."""
    path = _cache_dir() / relative
    if path.is_file():
        try:
            return _read_product(path.read_bytes(), path.name, sp3_id)
        except (TruthError, ValueError, EOFError, OSError) as exc:
            log.warning("cached %s is unreadable (%s); downloading it again", path.name, exc)
    data = fetch()
    orbit = _read_product(data, path.name, sp3_id)
    _store(path, data)
    return orbit


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame[_TRUTH_COLUMNS]
        .drop_duplicates("t", keep="last")
        .sort_values("t")
        .reset_index(drop=True)
    )


def _merge_arcs(arcs: list[tuple[int, pd.DataFrame]]) -> pd.DataFrame:
    """Join overlapping (solution version, orbit) arcs.

    Where arcs share an epoch, the higher version wins, then the arc in which the
    epoch lies further from an end, because orbit fits are weakest at their ends.
    """
    parts = []
    for version, arc in arcs:
        if not arc.empty:
            margin = np.minimum(arc["t"] - arc["t"].iloc[0], arc["t"].iloc[-1] - arc["t"])
            parts.append(arc.assign(_version=version, _margin=margin))
    if not parts:
        return _empty_truth()
    return _clean(pd.concat(parts, ignore_index=True).sort_values(["t", "_version", "_margin"]))


def _empty_truth() -> pd.DataFrame:
    return pd.DataFrame(
        {"t": np.array([], dtype="datetime64[ns]"), **{c: np.array([], float) for c in "xyz"}}
    )


# --------------------------------------------------------------------------
# CDDIS
# --------------------------------------------------------------------------


def _find_cddis(product: str, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[int, str]]:
    """List (solution version, URL) of final orbit files; needs no login.

    Daily ``EXTRAPOLATED/ext*`` files are predictions and are never returned, nor
    are superseded series kept in subdirectories such as ``POE-F``.
    """
    centre, sat = product.split("/")
    margin = pd.Timedelta(hours=3)
    params = {
        "collection_concept_id": CMR_COLLECTION,
        "producer_granule_id": f"*{centre}_{sat}_{centre}{sat}*",
        "options[producer_granule_id][pattern]": "true",
        "temporal": f"{start - margin:%Y-%m-%dT%H:%M:%SZ},{end + margin:%Y-%m-%dT%H:%M:%SZ}",
        "page_size": 500,
    }
    name_re = re.compile(
        rf"https://{re.escape(CDDIS_HOST)}/archive/doris/products/orbits/{centre}/{sat}/"
        rf"{centre}{sat}(?P<version>\d\d)\.(?P<arc>b\d{{5}}\.e\d{{5}})\.[D_][G_][S_]"
        r"\.sp3\.(?P<issue>\d{3})\.Z"
    )
    newest: dict[tuple[int, str], tuple[int, str]] = {}
    session, page = _Session(), 1
    while True:
        reply = _request(session, "GET", CMR_GRANULES_URL, params={**params, "page_num": page})
        entries = reply.json()["feed"]["entry"]
        for entry in entries:
            for link in entry.get("links", []):
                match = name_re.fullmatch(link.get("href", ""))
                if match:
                    key = (int(match["version"]), match["arc"])
                    newest[key] = max(newest.get(key, (0, "")), (int(match["issue"]), match[0]))
        if len(entries) < params["page_size"]:
            break
        page += 1
    # CMR goes on listing a superseded version of an arc after CDDIS has removed the file.
    best = {arc: max(v for v, a in newest if a == arc) for _, arc in newest}
    return sorted((v, url) for (v, arc), (_, url) in newest.items() if v == best[arc])


def _cddis_sessions() -> list[_Session]:
    env = os.environ.get
    sessions = []
    if env("EARTHDATA_TOKEN"):
        sessions.append(_Session(bearer=(env("EARTHDATA_TOKEN"), CDDIS_HOST)))
    if env("EARTHDATA_USER") and env("EARTHDATA_PASS"):
        sessions.append(_Session(basic=(env("EARTHDATA_USER"), env("EARTHDATA_PASS"), URS_HOST)))
    return sessions


def _download_cddis(url: str, sessions: list[_Session]) -> bytes:
    if not sessions:
        raise AuthError("set EARTHDATA_TOKEN, or EARTHDATA_USER and EARTHDATA_PASS")
    for session in list(sessions):
        try:
            data = _request(session, "GET", url, headers={"Accept-Encoding": "identity"}).content
        except AuthError as exc:
            log.warning("CDDIS: %s", exc)
        else:
            if data[:2] in (b"\x1f\x9d", b"\x1f\x8b") or data[:1] == b"#":
                return data
            log.warning("CDDIS sent a web page, not an orbit file: login not accepted")
        sessions.remove(session)  # do not repeat a refused login for every file
    raise AuthError(
        "CDDIS did not accept the Earthdata login. Log in once at "
        "https://cddis.nasa.gov/archive/ in a browser to authorise CDDIS, then retry"
    )


def _load_cddis(product, norad, start, end) -> pd.DataFrame:
    sessions = _cddis_sessions()
    arcs, missing = [], None
    for version, url in _find_cddis(product, start, end):
        name = url.rpartition("/")[2]
        try:
            orbit = _cached_orbit(
                f"cddis/{product}/{name}",
                _SP3_IDS.get(norad),
                lambda url=url: _download_cddis(url, sessions),
            )
        except NotFoundError as exc:
            log.warning("listed by CMR but gone from CDDIS: %s", name)
            missing = exc
            continue
        arcs.append((version, orbit))
    if missing and not arcs:
        raise missing
    return _merge_arcs(arcs)


# --------------------------------------------------------------------------
# Copernicus Data Space Ecosystem
# --------------------------------------------------------------------------


def _find_cdse(product: str, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[str, str]]:
    """List (id, name) of matching products, newest issue per time span; no login.

    Early Sentinel-3A files exist only as ``S3A_REP1_AUX_POEORB...``; they are added
    when the interval reaches back that far.
    """
    found = _search_cdse(product, start, end)
    other, last_day = _REPROCESSED.get(product, ("", "1900-01-01"))
    if start < pd.Timestamp(last_day):
        found = _search_cdse(other, start, end) + found
    return found


def _search_cdse(product: str, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[str, str]]:
    params = {
        "$filter": (
            f"startswith(Name,'{product}') "
            f"and ContentDate/Start lt {end:%Y-%m-%dT%H:%M:%S.000Z} "
            f"and ContentDate/End gt {start:%Y-%m-%dT%H:%M:%S.000Z}"
        ),
        "$orderby": "ContentDate/Start asc",
        "$top": 200,
    }
    newest: dict[tuple[str, str], dict] = {}
    session, skip = _Session(), 0
    while True:
        reply = _request(session, "GET", CDSE_CATALOGUE_URL, params={**params, "$skip": skip})
        items = reply.json()["value"]
        for item in items:
            key = (item["ContentDate"]["Start"], item["ContentDate"]["End"])
            if (
                not item["Name"].startswith(product)
                or _utc_timestamp(key[0]) > end
                or _utc_timestamp(key[1]) < start
            ):
                raise DownloadError("the CDSE catalogue ignored the search filter")
            if key not in newest or item["PublicationDate"] > newest[key]["PublicationDate"]:
                newest[key] = item
        if len(items) < params["$top"]:
            break
        skip += len(items)
    return [(item["Id"], item["Name"]) for _, item in sorted(newest.items())]


class _CdseClient:
    """Downloads products, renewing the short-lived access token when needed."""

    def __init__(self):
        self._session: _Session | None = None
        self._expires = 0.0

    def _login(self) -> _Session:
        user, password = os.environ.get("CDSE_USER"), os.environ.get("CDSE_PASS")
        if not (user and password):
            raise AuthError("set CDSE_USER and CDSE_PASS")
        with _Session() as session:
            try:
                reply = _request(
                    session, "POST", CDSE_TOKEN_URL, allow_redirects=False,
                    data={
                        "client_id": "cdse-public",
                        "grant_type": "password",
                        "username": user,
                        "password": password,
                    },
                )  # fmt: skip
                token = reply.json()
                self._session = _Session(bearer=(token["access_token"], CDSE_DOMAIN))
            except (AuthError, KeyError, ValueError) as exc:
                raise AuthError("Copernicus Data Space refused CDSE_USER/CDSE_PASS") from exc
        self._expires = time.monotonic() + float(token.get("expires_in", 600)) - 60
        return self._session

    def download(self, product_id: str) -> bytes:
        url = CDSE_DOWNLOAD_URL.format(id=product_id)
        fresh = self._session is None or time.monotonic() >= self._expires
        session = self._login() if fresh else self._session
        headers = {"Accept-Encoding": "identity"}
        try:
            return _request(session, "GET", url, headers=headers).content
        except AuthError:
            if fresh:
                raise
        return _request(self._login(), "GET", url, headers=headers).content


def _load_cdse(product, norad, start, end) -> pd.DataFrame:
    client = _CdseClient()
    arcs = []
    for product_id, name in _find_cdse(product, start, end):
        if not re.fullmatch(r"[\w.\-]+", name) or not re.fullmatch(r"[0-9a-fA-F\-]+", product_id):
            raise DownloadError("unexpected characters in a catalogue entry")
        orbit = _cached_orbit(
            f"cdse/{product}/{name}",
            _SP3_IDS.get(norad),
            lambda pid=product_id: client.download(pid),
        )
        arcs.append((1 if "_REP" in name else 0, orbit))  # reprocessed orbits win
    return _merge_arcs(arcs)


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

_LOADERS = {"CDDIS": _load_cddis, "CDSE": _load_cdse}


def _check_leo(frame: pd.DataFrame, name: str) -> None:
    """Catch unit or satellite mix-ups: every satellite here flies at 700-1400 km."""
    radius_km = np.sqrt((frame[["x", "y", "z"]] ** 2).sum(axis=1)) / 1000.0
    if not radius_km.between(6900, 7900).all():
        raise TruthError(
            f"{name}: orbit radius {radius_km.min():.0f}-{radius_km.max():.0f} km is implausible"
        )


def get_truth(norad: int, start_utc, end_utc) -> pd.DataFrame:
    """Precise orbit of one satellite as ``t, x, y, z`` (UTC, ITRF metres).

    norad: a key of :data:`EXTRA_TRUTH_SATS`.
    start_utc, end_utc: anything pandas can read as a time; naive means UTC. Both
    ends are included.

    Returns an empty frame only if every source was searched and none has a final orbit
    for the interval (they usually appear 2 to 5 weeks late, sometimes more). Raises if
    no source supplied data and at least one of them failed. One call never mixes two
    sources, and partial coverage is logged as a warning.
    """
    start, end = _utc_timestamp(start_utc), _utc_timestamp(end_utc)
    if end <= start:
        raise ValueError("end_utc must be after start_utc")
    norad = int(norad)
    if norad in UNAVAILABLE_TRUTH_SATS:
        name, reason = UNAVAILABLE_TRUTH_SATS[norad]
        raise TruthUnavailableError(f"{name} ({norad}): {reason}")
    if norad not in EXTRA_TRUTH_SATS:
        raise TruthUnavailableError(f"NORAD {norad} is not in EXTRA_TRUTH_SATS")

    name, *primary = EXTRA_TRUTH_SATS[norad]
    sources = [tuple(primary)]
    if norad in _FALLBACK_SOURCES:
        sources.append(_FALLBACK_SOURCES[norad])

    errors: list[tuple[str, Exception]] = []
    for source, product in sources:
        try:
            orbit = _LOADERS[source](product, norad, start, end)
        except (
            TruthError,
            requests.RequestException,
            OSError,
            EOFError,
            ValueError,
            KeyError,
        ) as exc:
            log.warning("%s from %s failed: %s", name, source, exc)
            errors.append((source, exc))
            continue
        orbit = orbit[orbit["t"].between(start, end)].reset_index(drop=True)
        if orbit.empty:
            log.info("%s: %s has no final orbit for %s to %s", name, source, start, end)
            continue
        _check_leo(orbit, name)
        slack = pd.Timedelta(minutes=5)
        first, last = orbit["t"].iloc[0], orbit["t"].iloc[-1]
        if first > start + slack or last < end - slack:
            log.warning("%s: %s covers only %s to %s", name, source, first, last)
        return orbit

    if errors:
        detail = "; ".join(f"{source}: {exc}" for source, exc in errors)
        kind = AuthError if all(isinstance(e, AuthError) for _, e in errors) else DownloadError
        raise kind(f"{name} ({norad}): {detail}") from errors[0][1]
    return _empty_truth()
