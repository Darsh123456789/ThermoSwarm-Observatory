"""Real manoeuvre records of satellites whose operators publish them.

Sources (both public, no login)
-------------------------------
IDS   https://ids-doris.org/documents/BC/satellites/<sat>man.txt, one line per manoeuvre with
      one or more burns; format in man.readme in the same directory. Times are TAI.
      Jason-3, Sentinel-3A/3B/3C, Sentinel-6A/6B, SWOT, CryoSat-2, SARAL, HY-2C/2D.
CPOD  Copernicus POD Service files linked from https://sentiwiki.copernicus.eu/web/s1-processing
      and .../s2-processing: ``s1c.man`` holds start and stop records with accelerations in
      km/s^2; ``s1a.out`` holds outages, including manoeuvre times without a size. Times are UTC.
      The links contain a hash that changes with every update, so they are read from the page.

Frame: R along the radius (outward), N along the orbital angular momentum, T = N x R (close to the
velocity). IDS defines exactly this for its type 007 (Jason, SWOT). For type 006 (Sentinel, CryoSat-2,
SARAL, HY-2) and for the CPOD files it says only "radial, along track, cross track"; the sign of N is
assumed to be the same. scripts/cross_check_manoeuvres.py tests that assumption on inclination burns.

The delta-v values are the operators' or orbit analysts' own; an IDS record normally carries the
value estimated in the orbit solution, but the newest ones may still be the planned value.
"""
from __future__ import annotations

import html
import logging
import re
import time
from urllib.parse import urljoin, urlsplit

import numpy as np
import pandas as pd

from observatory import truth_extra as te

__all__ = ["MANOEUVRE_SATS", "COLUMNS", "ManoeuvreFormatError", "get_manoeuvres", "parse_cpod_man",
           "parse_cpod_out", "parse_ids"]

log = logging.getLogger(__name__)

IDS_URL = "https://ids-doris.org/documents/BC/satellites/{}man.txt"
CPOD_HOST = "sentiwiki.copernicus.eu"
CPOD_PAGE = "https://sentiwiki.copernicus.eu/web/s{}-processing"
CACHE_HOURS = 12.0

#: {norad_id: (name, source, file code)}
MANOEUVRE_SATS: dict[int, tuple[str, str, str]] = {
    41240: ("Jason-3", "IDS", "ja3"),
    41335: ("Sentinel-3A", "IDS", "s3a"),
    43437: ("Sentinel-3B", "IDS", "s3b"),
    100690: ("Sentinel-3C", "IDS", "s3c"),
    46984: ("Sentinel-6A Michael Freilich", "IDS", "s6a"),
    66514: ("Sentinel-6B", "IDS", "s6b"),
    54754: ("SWOT", "IDS", "swo"),
    36508: ("CryoSat-2", "IDS", "cs2"),
    39086: ("SARAL", "IDS", "srl"),
    46469: ("HY-2C", "IDS", "h2c"),
    48621: ("HY-2D", "IDS", "h2d"),
    39634: ("Sentinel-1A", "CPOD", "s1a"),
    62261: ("Sentinel-1C", "CPOD", "s1c"),
    66315: ("Sentinel-1D", "CPOD", "s1d"),
    40697: ("Sentinel-2A", "CPOD", "s2a"),
    42063: ("Sentinel-2B", "CPOD", "s2b"),
    60989: ("Sentinel-2C", "CPOD", "s2c"),
}

COLUMNS = ["start_utc", "end_utc", "dv_r_ms", "dv_t_ms", "dv_n_ms", "source"]
MAX_BAD_SHARE = 0.05                  # refuse a file in which more lines than this are unreadable


class ManoeuvreFormatError(te.TruthError, ValueError):
    """The file does not have the documented format."""


def _frame(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in ("start_utc", "end_utc"):
        df[c] = np.array(df[c].tolist(), dtype="datetime64[ns]")
    for c in ("dv_r_ms", "dv_t_ms", "dv_n_ms"):
        df[c] = df[c].astype(float)
    return df.sort_values("start_utc", kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------ IDS

_IDS_HEAD = re.compile(r"\s*([A-Za-z0-9\-]{5})\s+(\d{4})\s+(\d{1,3})\s+(\d\d)\s+(\d\d)\s+(\d{4})\s+(\d{1,3})"
                       r"\s+(\d\d)\s+(\d\d)\s+(?:MC[CO]\s+)?(\d{3})\s+(\d{1,2})\s+(.*)$")
_BURN_FIELDS = 15                     # year doy hh mm ss.sss duration, 3 dv, 3 acc, 3 delta acc
_RTN_TYPES = {"006", "007"}


def _tai(year, doy, hour, minute, second=0.0) -> np.datetime64:
    ns = ((int(doy) - 1) * 86400 + int(hour) * 3600 + int(minute) * 60) * 10**9 + round(float(second) * 1e9)
    return np.datetime64(f"{int(year):04d}-01-01", "ns") + np.timedelta64(ns, "ns")


def _ids_line(line: str, source: str) -> list[tuple]:
    m = _IDS_HEAD.match(line)
    if not m:
        raise ValueError("header")
    burns, tail = int(m[11]), m[12].split()
    if burns < 1 or len(tail) != burns * _BURN_FIELDS:
        raise ValueError(f"{len(tail)} fields for {burns} burns")
    if m[10] not in _RTN_TYPES:
        raise ValueError(f"parameter type {m[10]} is not radial/along/cross")
    first, last = _tai(*m.group(2, 3, 4, 5)), _tai(*m.group(6, 7, 8, 9))
    rows = []
    for k in range(burns):
        f = tail[k * _BURN_FIELDS:(k + 1) * _BURN_FIELDS]
        mid = _tai(*f[:5])
        dur, *num = (float(v.replace("D", "e").replace("d", "e")) for v in f[5:])
        if dur < 0 or not np.isfinite([dur, *num]).all():
            raise ValueError("bad number")
        hour = np.timedelta64(1, "h")
        if not first - hour <= mid <= last + hour:
            raise ValueError("burn outside its manoeuvre")
        dv, acc = np.array(num[:3]), np.array(num[3:6]) * 1e-6
        # SWOT lines carry zero accelerations; elsewhere the two must agree.
        if acc.any() and np.abs(dv - acc * dur).max() > 1e-4 + 0.02 * np.abs(dv).max():
            log.warning("%s: delta-v and acceleration x duration differ in %r", source, line[:35])
        half = np.timedelta64(round(dur * 5e8), "ns")
        start, end = te.to_utc(np.array([mid - half, mid + half]), "TAI")
        rows.append((start, end, *dv, source))
    return rows


def parse_ids(text: str, source: str = "IDS") -> pd.DataFrame:
    """Parse an IDS manoeuvre file; one row per burn, times converted from TAI to UTC.

    The burn epoch in the file is the middle of the burn. Unreadable lines are logged, counted in
    ``.attrs["skipped"]`` and refused altogether above MAX_BAD_SHARE.
    """
    rows, bad, n = [], 0, 0
    for line in text.splitlines():
        if not line.strip():
            continue
        n += 1
        try:
            rows += _ids_line(line, source)
        except ValueError as exc:
            bad += 1
            log.warning("%s: skipped line %d (%s): %s", source, n, exc, line[:60])
    if not rows or bad > MAX_BAD_SHARE * n:
        raise ManoeuvreFormatError(f"{source}: {bad} of {n} lines do not have the IDS manoeuvre format")
    df = _frame(rows)
    df.attrs.update(skipped=bad)
    return df


# ------------------------------------------------------------------ Copernicus POD Service

_EPOCH = r"(\d{4}/\d\d/\d\d-\d\d:\d\d:\d\d(?:\.\d+)?)"
_CPOD_EPOCH = re.compile(r"\s*" + _EPOCH + r"([^\r\n]*)")
_CPOD_MAN = re.compile(r"\s*([+-]?\d*\.\d+(?:[DdEe][+-]?\d+)?)" * 3 + r"\s+(\d+)\s*$")
_CPOD_OUT = re.compile(r"\s*" + _EPOCH + r"\s+" + _EPOCH + r"\s+(GAP|MAN|MIX)\b")


def _utc(text: str) -> np.datetime64:
    return np.datetime64(text[:10].replace("/", "-") + "T" + text[11:], "ns")


def _updated(text: str, source: str) -> np.datetime64:
    """The file's own date: the first epoch in it."""
    if "\x00" in text or not _CPOD_EPOCH.search(text[:4096].lstrip("\ufeff")):
        raise ManoeuvreFormatError(f"{source}: not a Copernicus POD text file")
    return _utc(_CPOD_EPOCH.search(text)[1])


def parse_cpod_man(text: str, source: str = "CPOD") -> pd.DataFrame:
    """Parse a Copernicus POD manoeuvre history (``.man``); one row per constant-thrust segment.

    A record is an epoch, three accelerations (km/s^2) and a flag: 0 ends the thrust, 1 starts it
    with components radial, along-track, cross-track, 2 starts it with J2000 components. The last
    kind needs the orbit to be turned into R, T, N, so its delta-v is returned as NaN.
    """
    updated = _updated(text, source)
    rows, bad, n, start = [], 0, 0, None
    for line in text.splitlines():
        epoch = _CPOD_EPOCH.match(line.lstrip("\ufeff"))
        if not epoch or re.fullmatch(r"\s*\d*\s*", epoch[2]):
            continue                                                     # text or the header record
        n += 1
        m = _CPOD_MAN.match(epoch[2])
        if not m:
            bad += 1
            log.warning("%s: skipped %r", source, line[:80])
            continue
        t, flag = _utc(epoch[1]), int(m[4])
        if start is not None:
            t0, acc, flag0 = start
            dur = (t - t0) / np.timedelta64(1, "s")
            if not 0 < dur < 6 * 3600:
                bad += 1
                log.warning("%s: burn from %s has length %s s; skipped", source, t0, dur)
            else:
                rows.append((t0, t, *(acc * 1e3 * dur if flag0 == 1 else np.full(3, np.nan)), source))
        elif flag == 0:
            bad += 1
            log.warning("%s: end without a start at %s", source, epoch[1])
        acc = np.array([float(m[k].upper().replace("D", "e")) for k in (1, 2, 3)])
        start = (t, acc, flag) if flag else None
    if start is not None:
        bad += 1
        log.warning("%s: last burn has no end record", source)
    if not rows or bad > max(1, MAX_BAD_SHARE * n):
        raise ManoeuvreFormatError(f"{source}: {bad} of {n} records are not usable")
    df = _frame(rows)
    df.attrs.update(skipped=bad, updated_utc=updated)
    return df


def parse_cpod_out(text: str, source: str = "CPOD outages") -> pd.DataFrame:
    """Manoeuvre times from a Copernicus POD outage file (``.out``); delta-v is NaN.

    MAN is a manoeuvre; MIX is a manoeuvre joined to a GNSS gap, so its interval can be hours longer
    than the burn. GAP lines carry no manoeuvre.
    """
    updated = _updated(text, source)
    found = [_CPOD_OUT.match(line) for line in text.splitlines()]
    found = [m for m in found if m]
    if not found:
        raise ManoeuvreFormatError(f"{source}: no outage records")
    df = _frame([(_utc(m[1]), _utc(m[2]), np.nan, np.nan, np.nan, f"{source} {m[3]}")
                 for m in found if m[3] != "GAP"])
    df.attrs.update(skipped=0, updated_utc=updated)
    return df


# ------------------------------------------------------------------ download

def _get(url: str) -> bytes:
    return te._request(te._Session(), "GET", url).content


def _cached(name: str, fetch, parse) -> pd.DataFrame:
    """Parse a cached file, renewed every CACHE_HOURS; an older copy is used if renewal fails."""
    path = te._cache_dir() / "manoeuvres" / name
    old = path.is_file()
    if old and time.time() - path.stat().st_mtime < CACHE_HOURS * 3600:
        return parse(path.read_text("utf-8", "replace"))
    try:
        data = fetch()
        df = parse(data.decode("utf-8", "replace"))
    except (te.TruthError, OSError) as exc:
        if not old:
            raise
        log.warning("%s could not be renewed (%s); using the copy of %s", name, exc,
                    pd.Timestamp(path.stat().st_mtime, unit="s").floor("s"))
        return parse(path.read_text("utf-8", "replace"))
    te._store(path, data)
    return df


def _cpod_link(page: str, base: str, name: str) -> str | None:
    """Address of file ``name`` on a SentiWiki page, or None if the page does not link it."""
    for href in re.findall(r'href\s*=\s*["\']([^"\']+)["\']', page):
        url = urljoin(base, html.unescape(href))
        parts = urlsplit(url)
        if parts.scheme == "https" and parts.hostname == CPOD_HOST and parts.path.rsplit("/", 1)[-1] == name:
            return url
    return None


def _load_ids(code: str) -> pd.DataFrame:
    name = f"{code}man.txt"
    return _cached(name, lambda: _get(IDS_URL.format(code)), lambda text: parse_ids(text, f"IDS {name}"))


def _load_cpod(code: str) -> pd.DataFrame:
    """The ``.man`` file, or the outage file (times only) if the page does not link one."""
    base = CPOD_PAGE.format(code[1])
    page: list[str] = []

    def fetch(name):
        if not page:
            page.append(_get(base).decode("utf-8", "replace"))
        url = _cpod_link(page[0], base, name)
        if url is None:
            raise te.DownloadError(f"{base} does not link {name}")
        return _get(url)

    try:
        return _cached(f"{code}.man", lambda: fetch(f"{code}.man"),
                       lambda text: parse_cpod_man(text, f"CPOD {code}.man"))
    except te.TruthError as exc:
        log.warning("%s; using the outage file, which has times but no delta-v", exc)
        return _cached(f"{code}.out", lambda: fetch(f"{code}.out"),
                       lambda text: parse_cpod_out(text, f"CPOD {code}.out"))


def get_manoeuvres(norad: int, start, end) -> pd.DataFrame:
    """Recorded burns that overlap [start, end] (UTC; naive input means UTC), one row per burn.

    Columns: start_utc, end_utc (naive UTC datetime64), dv_r_ms, dv_t_ms, dv_n_ms (m/s) and source.
    Delta-v is NaN where the operator publishes the time only.

    An empty frame means that the file was read and lists no burn in the interval. It cannot tell "no
    burn" from "not published yet"; ``.attrs["last_record_utc"]`` is the end of the file's last burn and
    ``.attrs["updated_utc"]`` the file's own date, where it has one. Raises if the file cannot be read.
    """
    t0, t1 = te._utc_timestamp(start), te._utc_timestamp(end)
    if t1 <= t0:
        raise ValueError("end must be after start")
    norad = int(norad)
    if norad not in MANOEUVRE_SATS:
        raise te.TruthUnavailableError(f"no public manoeuvre file is known for NORAD {norad}")
    _, source, code = MANOEUVRE_SATS[norad]
    df = {"IDS": _load_ids, "CPOD": _load_cpod}[source](code)
    attrs = dict(df.attrs, last_record_utc=df["end_utc"].max())
    df = df[(df["end_utc"] >= t0) & (df["start_utc"] <= t1)].reset_index(drop=True)
    df.attrs = attrs
    return df
