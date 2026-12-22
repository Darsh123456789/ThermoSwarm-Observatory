"""Solar-source features for the 24-72 h Kp forecast, as known at issue time.

Sources
-------
* NASA/CCMC DONKI: FLR, CMEAnalysis, HSS, IPS (features) and GST (label check only).
* NOAA SWPC 27-day outlook: live text product plus the NCEI archive of "The Weekly" PDFs.

Leakage rule
------------
A row is usable at issue time T only if ``available_at <= T``.

DONKI: records are edited after the event, and by default the API returns only the
latest revision, stamped with the *latest* submissionTime. Every request here therefore
uses ``version=ALL``, which returns each revision with its own ``submissionTime`` and
``versionId``. At T we use, per record, the newest revision submitted by T.

* available_at = submissionTime + 1 min (the API truncates seconds) + ``latency``.
* Revisions are grouped by the numeric id in ``link``. The activity id (flrID, hssID ...)
  is NOT stable: it contains the event time and changes when that time is edited.
* No submissionTime -> the revision is never used. There is no fallback to event time,
  nor to sentNotifications, which describe an earlier revision than the one returned.
* Never used as inputs: ``linkedEvents`` and ``sentNotifications`` (back-filled onto old
  revisions), ``isMostAccurate`` (flipped in place on older records), and all of GST
  (``allKpIndex`` grows under an unchanged submissionTime).

Outlook: the text product uses its ``:Issued:`` stamp + 1 min. Archive PDFs carry a date
only, so they count as available at 00:00 UTC on the day AFTER the issue date.
"""
from __future__ import annotations

import argparse
import io
import logging
import os
import random
import re
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

STORE = Path("store/drivers/solar")
# api.nasa.gov/DONKI was superseded by CCMC's own host on 2026-09-30 and is now unreliable
# (FLR redirects to an HTML page), so it is only the fallback.
CCMC_BASE = "https://ccmc.gsfc.nasa.gov/DONKI-API/get"
NASA_BASE = "https://api.nasa.gov/DONKI"
DONKI_BASES = (CCMC_BASE, NASA_BASE)
OUTLOOK_URL = "https://services.swpc.noaa.gov/text/27-day-outlook.txt"
WEEKLY_URL = ("https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/"
              "weekly_reports/PRFs_of_SGD")

DONKI_FILES = {"FLR": "flr", "CMEAnalysis": "cme_analysis", "HSS": "hss",
               "IPS": "ips", "GST": "gst"}
MAX_SPAN_DAYS = 59      # the API rejects ranges over 60 days
SETTLE_DAYS = 90        # quarters are re-fetched until this long after they end
CATALOG = "M2M_CATALOG"  # other catalogs are retrospective studies

FLARE_WINDOW = pd.Timedelta(hours=72)
CME_LOOKBACK = pd.Timedelta(days=5)
CME_MAX_LON = 45.0
CME_MIN_SPEED = 800.0
ARRIVED_GRACE = pd.Timedelta(hours=12)
HSS_WINDOW = pd.Timedelta(days=3)
HSS_REPORT_MAX_AGE = pd.Timedelta(days=10)
SOLAR_ROTATION = pd.Timedelta(days=27.27)
RECURRENCE_TOL = pd.Timedelta(days=1.5)

R_SUN_KM = 6.957e5
AU_KM = 1.495978707e8
DBM_GAMMA = 0.2e-7      # 1/km
DBM_WIND = 450.0        # km/s

FEATURES = [
    "flr_known", "flr_max_class_72h", "flr_max_lon_72h", "flr_max_age_h", "flr_count_m_72h",
    "cme_known", "cme_fast_earth_count", "cme_fast_earth_max_speed", "cme_arrival_minus_valid_h",
    "hss_known", "hss_reported_3d", "hss_started_3d", "hss_recurrence_27d",
    "ips_known", "ips_days_since",
    "outlook_ap", "outlook_kp", "outlook_f107", "outlook_age_days",
]


class SolarFetchError(RuntimeError):
    """No host returned usable data. Cached data is left untouched."""


# --------------------------------------------------------------------------- HTTP

class RateLimiter:
    """At most ``limit`` calls in any ``period`` seconds, and ``min_gap`` between calls."""

    def __init__(self, limit=1000, period=3600.0, min_gap=0.25,
                 clock=time.monotonic, sleep=time.sleep):
        self.limit, self.period, self.min_gap = limit, period, min_gap
        self._clock, self._sleep, self._calls = clock, sleep, deque()

    def acquire(self):
        now = self._clock()
        while self._calls and now - self._calls[0] >= self.period:
            self._calls.popleft()
        wait = self.min_gap - (now - self._calls[-1]) if self._calls else 0.0
        if len(self._calls) >= self.limit:
            wait = max(wait, self.period - (now - self._calls[0]))
        if wait > 0:
            if wait > 30:
                log.warning("rate limit reached, sleeping %.0f s", wait)
            self._sleep(wait)
        self._calls.append(self._clock())


def _api_key():
    return os.environ.get("NASA_API_KEY") or "DEMO_KEY"


_LIMITERS = {}


def _limiter(url):
    host = url.split("/")[2]
    # DEMO_KEY is limited to 30 requests/hour on api.nasa.gov.
    limit = 30 if host == "api.nasa.gov" and _api_key() == "DEMO_KEY" else 1000
    if (host, limit) not in _LIMITERS:
        _LIMITERS[host, limit] = RateLimiter(limit)
    return _LIMITERS[host, limit]


def _get(url, params=None, *, retries=5, timeout=60, session=None, sleep=time.sleep):
    """GET with backoff on 429, 5xx and connection errors. Redirects are errors here.

    Messages contain the bare URL only: the query string can hold the API key.
    """
    session = session or requests
    problem = "no attempt made"
    for attempt in range(retries):
        _limiter(url).acquire()
        retry_after = None
        try:
            r = session.get(url, params=params, timeout=timeout, allow_redirects=False)
        except requests.RequestException as exc:
            problem = type(exc).__name__
        else:
            if r.status_code == 200:
                return r
            problem = f"HTTP {r.status_code}"
            if r.status_code != 429 and r.status_code < 500:
                break
            retry_after = r.headers.get("Retry-After")
        if attempt + 1 < retries:
            delay = min(2.0 ** (attempt + 1), 120.0) + random.random()
            if retry_after and retry_after.isdigit():
                delay = max(delay, float(retry_after))
            log.info("%s from %s, retrying in %.0f s", problem, url, delay)
            sleep(delay)
    raise SolarFetchError(f"{problem} from {url}")


def _get_donki(endpoint, start, end, *, bases=DONKI_BASES, **kw):
    """All revisions of all records with an event date in [start, end], both inclusive."""
    problems = []
    for base in bases:
        params = {"startDate": f"{start:%Y-%m-%d}", "endDate": f"{end:%Y-%m-%d}",
                  "version": "ALL"}
        if endpoint == "CMEAnalysis":  # defaults to true, which hides superseded analyses
            params["mostAccurateOnly"] = "false"
        if "api.nasa.gov" in base:
            params["api_key"] = _api_key()
        url = f"{base}/{endpoint}"
        try:
            data = _get(url, params, **kw).json()
        except SolarFetchError as exc:
            problems.append(str(exc))
            continue
        except ValueError:  # an HTML page with status 200
            problems.append(f"non-JSON reply from {url}")
            continue
        if isinstance(data, list):
            return data, base
        problems.append(f"unexpected JSON from {url}")
    raise SolarFetchError("; ".join(problems))


# ------------------------------------------------------------------ normalization

_LINK_ID = re.compile(r"/view/[^/]+/(\d+)/")
_LOCATION = re.compile(r"^\s*([NS])\s*(\d{1,2})\s*([EW])\s*(\d{1,3})\s*$", re.I)
_CLASS = re.compile(r"^\s*([ABCMX])\s*(\d+(?:\.\d+)?)?\s*$", re.I)
_CLASS_SCALE = {"A": 0.01, "B": 0.1, "C": 1.0, "M": 10.0, "X": 100.0}


def parse_location(text):
    """'S07W33' -> (-7.0, 33.0). West is positive. (nan, nan) if unknown."""
    m = _LOCATION.match(text) if isinstance(text, str) else None
    if not m:
        return np.nan, np.nan
    lat = float(m[2]) * (1 if m[1].upper() == "N" else -1)
    lon = float(m[4]) * (1 if m[3].upper() == "W" else -1)
    return lat, lon


def parse_flare_class(text):
    """GOES class in units of 1e-6 W/m2: C1 -> 1, M1 -> 10, X9.3 -> 930."""
    m = _CLASS.match(text) if isinstance(text, str) else None
    return _CLASS_SCALE[m[1].upper()] * float(m[2] or 1) if m else np.nan


def _entity(link, fallback):
    m = _LINK_ID.search(link or "")
    return m[1] if m else str(fallback)


def _instruments(rec):
    return "|".join(i.get("displayName", "") for i in rec.get("instruments") or [])


def _common(rec, activity_id, event_time):
    return {"entity_id": _entity(rec.get("link"), activity_id),
            "version_id": int(rec.get("versionId") or 0), "activity_id": activity_id,
            "event_time": event_time, "submission_time": rec.get("submissionTime"),
            "catalog": rec.get("catalog") or CATALOG}


def _norm_flr(r):
    lat, lon = parse_location(r.get("sourceLocation"))
    return [_common(r, r.get("flrID"), r.get("peakTime") or r.get("beginTime")) | {
        "class_type": r.get("classType"), "class_value": parse_flare_class(r.get("classType")),
        "source_location": r.get("sourceLocation"), "latitude": lat, "longitude": lon}]


def _norm_cme(r):
    cme_id = r.get("associatedCMEID")
    return [_common(r, cme_id, r.get("associatedCMEstartTime")) | {
        "cme_key": _entity(r.get("associatedCMELink"), cme_id), "time21_5": r.get("time21_5"),
        "latitude": r.get("latitude"), "longitude": r.get("longitude"),
        "half_angle": r.get("halfAngle"), "speed": r.get("speed"), "type": r.get("type"),
        "feature_code": r.get("featureCode"), "is_most_accurate": r.get("isMostAccurate")}]


def _norm_hss(r):
    return [_common(r, r.get("hssID"), r.get("eventTime")) | {"instruments": _instruments(r)}]


def _norm_ips(r):
    return [_common(r, r.get("activityID"), r.get("eventTime")) | {
        "location": r.get("location"), "instruments": _instruments(r)}]


def _norm_gst(r):
    base = _common(r, r.get("gstID"), r.get("startTime"))
    return [base | {"observed_time": k.get("observedTime"), "kp": k.get("kpIndex"),
                    "kp_source": k.get("source")} for k in r.get("allKpIndex") or []]


_NORMALIZERS = {"FLR": _norm_flr, "CMEAnalysis": _norm_cme, "HSS": _norm_hss,
                "IPS": _norm_ips, "GST": _norm_gst}
_BASE_COLS = ["entity_id", "version_id", "activity_id", "event_time", "submission_time",
              "catalog"]
_EXTRA_COLS = {
    "FLR": ["class_type", "class_value", "source_location", "latitude", "longitude"],
    "CMEAnalysis": ["cme_key", "time21_5", "latitude", "longitude", "half_angle", "speed",
                    "type", "feature_code", "is_most_accurate"],
    "HSS": ["instruments"], "IPS": ["location", "instruments"],
    "GST": ["observed_time", "kp", "kp_source"]}
OUTLOOK_COLS = ["source", "issued", "available_at", "date", "f107", "ap", "kp"]
_TIME_COLS = ("event_time", "submission_time", "time21_5", "observed_time",
              "issued", "available_at", "date")
_ID_COLS = {"entity_id": str, "cme_key": str, "activity_id": str}


def _typed(df):
    df = df.copy()
    for c in _TIME_COLS:
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601").astype(
                "datetime64[ns, UTC]")
    return df


def normalize_donki(endpoint, records):
    """Raw DONKI JSON records -> tidy table, one row per revision (GST: per Kp value)."""
    rows = [row for rec in records for row in _NORMALIZERS[endpoint](rec)]
    return _typed(pd.DataFrame(rows, columns=_BASE_COLS + _EXTRA_COLS[endpoint]))


# --------------------------------------------------------------- 27-day outlook

_ISSUED = re.compile(r":Issued:\s*(\d{4} [A-Z][a-z]{2} \d{1,2} \d{4})\s*UTC")
_TEXT_ROW = re.compile(r"^(\d{4} [A-Z][a-z]{2} \d{1,2})\s+(\d+)\s+(\d+)\s+(\d)\s*$", re.M)
# PDF extractors often drop spaces, so none is required next to a letter.
_PRF_HEAD = re.compile(r"PRF\s*(\d{3,4})\s+(\d{1,2})\s*([A-Z][a-z]+)\s*(\d{4})")
_PRF_TITLE = re.compile(r"Twenty-?\s*seven\s*Day\s*Outlook", re.I)
_PRF_ROW = re.compile(r"(?<![\d.])(\d{1,2})\s+(?:[A-Z][a-z]{2}\s+)?"
                      r"(\d{2,3})\s+(\d{1,3})\s+(\d)(?!\d)")


def _outlook_frame(source, issued, available_at, dates, rows):
    dates = pd.DatetimeIndex(dates)
    if len(dates) != 27 or (np.diff(dates.values) != np.timedelta64(1, "D")).any():
        raise ValueError(f"{source}: expected 27 consecutive days, got {len(dates)}")
    df = pd.DataFrame(rows, columns=["f107", "ap", "kp"], dtype=float)
    return _typed(df.assign(source=source, issued=issued, available_at=available_at,
                            date=dates)[OUTLOOK_COLS])


def parse_outlook_text(text):
    """Parse SWPC's 27-day-outlook.txt."""
    text = text.replace("\r", "")
    m = _ISSUED.search(text)
    if not m:
        raise ValueError("no ':Issued:' line in 27-day outlook")
    issued = pd.to_datetime(m[1], format="%Y %b %d %H%M", utc=True)
    rows = _TEXT_ROW.findall(text)
    dates = pd.to_datetime([r[0] for r in rows], format="%Y %b %d", utc=True)
    return _outlook_frame(f"text:{issued:%Y%m%d%H%M}", issued,
                          issued + pd.Timedelta(minutes=1), dates, [r[1:] for r in rows])


def parse_weekly_text(text):
    """Parse the outlook table from the extracted text of one Weekly (PRF) PDF.

    The table is printed as two side-by-side blocks, and only the first row of a month
    names the month. 27 consecutive days never repeat a day-of-month, so each row's date
    follows from its day number, in whatever order the extractor emits the rows. Anything
    but exactly 27 matching days raises.
    """
    head = _PRF_HEAD.search(text)
    if not head:
        raise ValueError("no PRF header found")
    source = f"prf:{head[1]}"
    issued = pd.to_datetime(" ".join(head.groups()[1:]), format="%d %B %Y", utc=True)
    for title in _PRF_TITLE.finditer(text):
        rows = {}
        for m in list(_PRF_ROW.finditer(text, title.end()))[:27]:
            rows[int(m[1])] = m.groups()[1:]
        for shift in (0, 1, -1, 2):  # normally starts on the issue date
            dates = pd.date_range(issued + pd.Timedelta(days=shift), periods=27)
            if set(rows) == set(dates.day):
                return _outlook_frame(source, issued, issued + pd.Timedelta(days=1),
                                      dates, [rows[d] for d in dates.day])
    raise ValueError(f"{source}: outlook table not recognized")


def _pdf_text(content):
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("the outlook backfill needs pypdf (pip install pypdf)") from exc
    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(content)).pages)


# ------------------------------------------------------------------------- cache

def _read(path, columns):
    if not path.exists():
        return _typed(pd.DataFrame(columns=columns))
    return _typed(pd.read_csv(path, dtype=_ID_COLS))


def _write(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _merge(old, new, keys, keep):
    parts = [d for d in (old, new) if len(d)]
    if not parts:
        return old
    return pd.concat(parts, ignore_index=True).drop_duplicates(keys, keep=keep)


def _utc_day(value):
    t = pd.Timestamp(value)
    return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).normalize()


def _windows(start, end):
    """Split [start, end] into inclusive date windows the API accepts."""
    n = -(-((end - start).days + 1) // MAX_SPAN_DAYS)
    edges = pd.date_range(start, end + pd.Timedelta(days=1), periods=n + 1).normalize()
    return [(a, b - pd.Timedelta(days=1)) for a, b in zip(edges[:-1], edges[1:])]


def update_donki(endpoint, start="2013-01-01", end=None, *, store=STORE, max_age="1h",
                 refresh=False, now=None, **kw):
    """Bring the cache for one endpoint up to date, quarter by quarter, and return it.

    A quarter is final once fetched more than SETTLE_DAYS after its end. Newer quarters are
    re-fetched when older than ``max_age``. ``refresh=True`` re-fetches everything.
    Existing revisions are never overwritten.
    """
    store = Path(store)
    now = pd.Timestamp.now("UTC") if now is None else pd.Timestamp(now)
    today = _utc_day(now)
    start, end = _utc_day(start), min(_utc_day(end or now), today)
    first_quarter = start.replace(month=3 * start.quarter - 2, day=1)
    path, log_path = store / f"{DONKI_FILES[endpoint]}.csv", store / "fetch_log.csv"
    table = _read(path, _BASE_COLS + _EXTRA_COLS[endpoint])
    keys = ["entity_id", "version_id"] + (["observed_time"] if endpoint == "GST" else [])

    for q0 in pd.date_range(first_quarter, end, freq="QS"):
        q_end = q0 + pd.offsets.QuarterEnd(startingMonth=3)
        name = f"{q0.year}Q{q0.quarter}"
        done = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(
            columns=["endpoint", "quarter", "fetched_at", "source", "records"])
        mine = (done["endpoint"] == endpoint) & (done["quarter"] == name)
        if mine.any() and not refresh:
            fetched = pd.Timestamp(done.loc[mine, "fetched_at"].iloc[-1])
            if (fetched > q_end + pd.Timedelta(days=SETTLE_DAYS)
                    or now - fetched < pd.Timedelta(max_age)):
                continue
        records, source = [], ""
        # Ask to the quarter's end, or to today for the current quarter.
        for a, b in _windows(q0, min(q_end, today)):
            part, source = _get_donki(endpoint, a, b, **kw)
            records += part
        new = normalize_donki(endpoint, records)
        table = _merge(table, new, keys, "last" if endpoint == "GST" else "first")
        _write(table, path)
        entry = pd.DataFrame([[endpoint, name, now.isoformat(), source, len(records)]],
                             columns=done.columns)
        _write(entry if done[~mine].empty else pd.concat([done[~mine], entry]), log_path)
        log.info("%s %s: %d revisions from %s", endpoint, name, len(records), source)
    return table


def update_outlook(*, store=STORE, **kw):
    """Fetch the current 27-day outlook and append it to the cache."""
    path = Path(store) / "outlook27.csv"
    new = parse_outlook_text(_get(OUTLOOK_URL, **kw).text)
    table = _merge(_read(path, OUTLOOK_COLS), new, ["source", "date"], "first")
    _write(table, path)
    return table


def backfill_outlook(start="2013-01-01", end=None, *, store=STORE, **kw):
    """Fetch past outlooks from NCEI's archive of Weekly PDFs.

    Already cached issues are skipped. Returns (table, failures); a PDF that cannot be
    parsed is listed in ``failures`` and retried on the next call.
    """
    path = Path(store) / "outlook27.csv"
    table = _read(path, OUTLOOK_COLS)
    have, failures = set(table["source"]), {}
    end = pd.Timestamp.now("UTC").tz_localize(None) if end is None else pd.Timestamp(end)
    for month in pd.period_range(start, end, freq="M"):
        folder = f"{WEEKLY_URL}/{month.year}/{month.month:02d}/"
        try:
            index = _get(folder, **kw).text
        except SolarFetchError as exc:
            failures[folder] = str(exc)
            continue
        found = []
        for name in sorted(set(re.findall(r'href="(prf\d+\w*\.pdf)"', index, re.I))):
            number = re.search(r"\d+", name)[0]
            if f"prf:{number}" in have:
                continue
            try:
                found.append(parse_weekly_text(_pdf_text(_get(folder + name, **kw).content)))
            except ImportError:
                raise
            except Exception as exc:  # one bad PDF must not stop a 13-year backfill
                failures[folder + name] = str(exc)
        if found:
            table = _merge(table, pd.concat(found), ["source", "date"], "first")
            _write(table, path)
    for url, why in failures.items():
        log.warning("outlook backfill skipped %s: %s", url, why)
    return table, failures


def load_tables(store=STORE):
    """Read the cached CSVs into the ``tables`` dict that solar_features expects."""
    store = Path(store)
    tables = {e: _read(store / f"{f}.csv", _BASE_COLS + _EXTRA_COLS[e])
              for e, f in DONKI_FILES.items()}
    tables["OUTLOOK27"] = _read(store / "outlook27.csv", OUTLOOK_COLS)
    return tables


def update_all(start="2013-01-01", *, store=STORE, max_age="1h", **kw):
    """Real-time refresh: every DONKI endpoint and the current outlook."""
    for endpoint in DONKI_FILES:
        update_donki(endpoint, start, store=store, max_age=max_age, **kw)
    update_outlook(store=store, **kw)
    return load_tables(store)


# ---------------------------------------------------------------- drag-based model

def drag_transit_hours(speed, gamma=DBM_GAMMA, wind=DBM_WIND, r0_rsun=21.5, r1_km=AU_KM):
    """Hours from ``r0_rsun`` to 1 AU in the drag-based model (Vrsnak et al. 2013).

    dv/dt = -gamma (v - w) |v - w| with constant gamma [1/km] and wind w [km/s].
    """
    v0 = np.atleast_1d(np.asarray(speed, float))
    dist = r1_km - r0_rsun * R_SUN_KM
    dv = v0 - wind
    lo, hi = np.zeros_like(v0), np.full_like(v0, dist / min(wind, 100.0))
    for _ in range(60):  # distance grows monotonically with time
        mid = (lo + hi) / 2
        r = np.sign(dv) / gamma * np.log1p(gamma * np.abs(dv) * mid) + wind * mid
        lo, hi = np.where(r < dist, mid, lo), np.where(r < dist, hi, mid)
    return np.where(v0 > 0, hi / 3600.0, np.nan)


# ----------------------------------------------------------------------- features

def _ns(values):
    """Anything date-like -> datetime64[ns] in UTC. Naive input is taken as UTC."""
    idx = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
    return idx.tz_localize(None).to_numpy().astype("datetime64[ns]")


def _revisions(table, latency):
    """Usable revisions with the half-open interval [avail, until) in which each is current."""
    if table is None or not len(table):
        return None
    df = table[table["submission_time"].notna() & (table["catalog"] == CATALOG)].copy()
    if df.empty:
        return None
    df["avail"] = _ns(df["submission_time"]) + (pd.Timedelta(minutes=1) + latency).to_timedelta64()
    df = df.sort_values(["entity_id", "avail", "version_id"], kind="stable")
    group = df.groupby("entity_id")["avail"]
    df["until"] = group.shift(-1).fillna(pd.Timestamp("2200-01-01"))
    df["first_avail"] = group.transform("min")
    df["event"] = _ns(df["event_time"])
    return df


def _arr(df, *cols):
    return [df[c].to_numpy() for c in cols]


def _by_issue(df, issues):
    """Yield (i, T, mask of revisions current at T) once any record is known at T."""
    avail, until = _arr(df, "avail", "until")
    first = avail.min()
    for i, t in enumerate(issues):
        if t >= first:
            yield i, t, (avail <= t) & (t < until)


def _flare_features(df, issues, out):
    df = df[df["class_value"].notna() & df["event"].notna()]
    if df.empty:
        return
    event, cls, lon = _arr(df, "event", "class_value", "longitude")
    window = FLARE_WINDOW.to_timedelta64()
    for i, t, cur in _by_issue(df, issues):
        idx = np.flatnonzero(cur & (event <= t) & (event > t - window))
        out["flr_max_class_72h"][i] = 0.0
        out["flr_count_m_72h"][i] = (cls[idx] >= 10).sum()
        if idx.size:
            # Strongest flare; the most recent one on ties.
            k = idx[np.lexsort((event[idx], cls[idx]))[-1]]
            out["flr_max_class_72h"][i] = cls[k]
            out["flr_max_lon_72h"][i] = lon[k]
            out["flr_max_age_h"][i] = (t - event[k]) / np.timedelta64(1, "h")


def _cme_features(df, issues, out):
    """Returns the earliest pending arrival per issue (NaT if none)."""
    arrival = np.full(len(issues), np.datetime64("NaT", "ns"))
    df = df[df["event"].notna() & (df["speed"] > 0)].copy()
    if df.empty:
        return arrival
    # Within a CME the last row is the newest analysis; the faster one on ties.
    df = df.sort_values(["cme_key", "avail", "speed"], kind="stable")
    speed = df["speed"].to_numpy(float)
    t21 = _ns(df["time21_5"])
    rise = 20.5 * R_SUN_KM / speed  # seconds from the surface to 21.5 solar radii
    t21 = np.where(np.isnat(t21), df["event"].to_numpy() + rise.astype("timedelta64[s]"), t21)
    eta = t21 + (drag_transit_hours(speed) * 3600).astype("timedelta64[s]")
    key, event = _arr(df, "cme_key", "event")
    key = pd.factorize(key)[0]
    target = (df["longitude"].abs() < CME_MAX_LON).to_numpy() & (speed > CME_MIN_SPEED)
    lookback, grace = CME_LOOKBACK.to_timedelta64(), ARRIVED_GRACE.to_timedelta64()
    for i, t, cur in _by_issue(df, issues):
        idx = np.flatnonzero(cur & (event <= t) & (event > t - lookback))
        if idx.size:  # choose one analysis per CME BEFORE testing direction and speed
            idx = idx[np.append(key[idx][1:] != key[idx][:-1], True)]
            idx = idx[target[idx]]
        out["cme_fast_earth_count"][i] = idx.size
        if idx.size:
            out["cme_fast_earth_max_speed"][i] = speed[idx].max()
            pending = eta[idx][eta[idx] >= t - grace]
            if pending.size:
                arrival[i] = pending.min()
    return arrival


def _hss_features(df, issues, out, pair_issue, valid):
    recurrence = np.full(len(valid), np.nan)
    # STEREO is not at L1, so a stream seen only there was not observed at Earth.
    df = df[df["event"].notna() & ~df["instruments"].fillna("").str.fullmatch(
        r"STEREO [AB]:[^|]*(?:\|STEREO [AB]:[^|]*)*")]
    if df.empty:
        return recurrence
    event, first = _arr(df, "event", "first_avail")
    window, max_age = HSS_WINDOW.to_timedelta64(), HSS_REPORT_MAX_AGE.to_timedelta64()
    order = np.argsort(pair_issue, kind="stable")
    bounds = np.searchsorted(pair_issue[order], np.arange(len(issues) + 1))
    target = valid - SOLAR_ROTATION.to_timedelta64()
    for i, t, cur in _by_issue(df, issues):
        cur = cur & (event <= t)
        out["hss_started_3d"][i] = (cur & (event > t - window)).any()
        out["hss_reported_3d"][i] = (cur & (first > t - window) & (event > t - max_age)).any()
        rows = order[bounds[i]:bounds[i + 1]]
        gap = np.abs(event[cur][None, :] - target[rows][:, None])
        recurrence[rows] = (gap <= RECURRENCE_TOL.to_timedelta64()).any(axis=1)
    return recurrence


def _ips_features(df, issues, out):
    df = df[df["event"].notna() & (df["location"] == "Earth")]
    if df.empty:
        return
    event = df["event"].to_numpy()
    for i, t, cur in _by_issue(df, issues):
        past = event[cur & (event <= t)]
        if past.size:
            out["ips_days_since"][i] = (t - past.max()) / np.timedelta64(1, "D")


def _outlook_features(table, issue, valid, latency):
    cols = ["outlook_f107", "outlook_ap", "outlook_kp", "outlook_age_days"]
    if table is None or not len(table):
        return pd.DataFrame(np.nan, index=range(len(issue)), columns=cols)
    right = pd.DataFrame({"avail": _ns(table["available_at"]) + latency.to_timedelta64(),
                          "date": _ns(table["date"]), "issued": _ns(table["issued"]),
                          "outlook_f107": table["f107"].to_numpy(float),
                          "outlook_ap": table["ap"].to_numpy(float),
                          "outlook_kp": table["kp"].to_numpy(float)})
    right = right.dropna(subset=["avail", "date"]).sort_values(["avail", "issued"])
    left = pd.DataFrame({"issue": issue, "row": np.arange(len(issue)),
                         "date": valid.astype("datetime64[D]").astype("datetime64[ns]")})
    got = pd.merge_asof(left.sort_values("issue"), right, left_on="issue", right_on="avail",
                        by="date").sort_values("row", ignore_index=True)
    got["outlook_age_days"] = (got["issue"] - got["issued"]) / pd.Timedelta(days=1)
    return got[cols]


def solar_features(issue, valid, tables, *, latency="0min"):
    """Features for each (issue, valid) pair using only what was published by ``issue``.

    issue, valid : equal-length datetimes, naive meaning UTC (a scalar is broadcast).
    tables       : dict from load_tables(). Missing or empty tables give NaN features.
    latency      : extra delay before a published row counts as known. Set it to your
                   polling interval so training matches real time.

    Returns one row per pair, in input order, with the index of ``issue`` if it is a
    Series. In the ``*_known`` columns, 0 means the source had published nothing by then:
    its features are NaN rather than "quiet".
    """
    index = issue.index if isinstance(issue, pd.Series) else None
    issue, valid = (_ns([x] if np.ndim(x) == 0 else x) for x in (issue, valid))
    if len(valid) == 1 or len(issue) == 1:
        n = max(len(issue), len(valid))
        issue = np.repeat(issue, n) if len(issue) == 1 else issue
        valid = np.repeat(valid, n) if len(valid) == 1 else valid
    if len(issue) != len(valid):
        raise ValueError(f"issue has {len(issue)} rows but valid has {len(valid)}")
    if np.isnat(issue).any() or np.isnat(valid).any():
        raise ValueError("issue and valid must not contain missing times")
    if (valid < issue).any():
        raise ValueError("valid must not be earlier than issue")
    if index is None or len(index) != len(issue):
        index = pd.RangeIndex(len(issue))
    latency = pd.Timedelta(latency)

    issues, pair = np.unique(issue, return_inverse=True)
    out = {name: np.full(len(issues), np.nan) for name in FEATURES}
    arrival = np.full(len(issues), np.datetime64("NaT", "ns"))
    recurrence = np.full(len(issue), np.nan)
    for endpoint, prefix in (("FLR", "flr"), ("CMEAnalysis", "cme"), ("HSS", "hss"),
                             ("IPS", "ips")):
        df = _revisions(tables.get(endpoint), latency)
        out[f"{prefix}_known"][:] = 0.0
        if df is None:
            continue
        out[f"{prefix}_known"][:] = issues >= df["avail"].to_numpy().min()
        if endpoint == "FLR":
            _flare_features(df, issues, out)
        elif endpoint == "CMEAnalysis":
            arrival = _cme_features(df, issues, out)
        elif endpoint == "HSS":
            recurrence = _hss_features(df, issues, out, pair, valid)
        else:
            _ips_features(df, issues, out)

    result = pd.DataFrame({name: col[pair] for name, col in out.items()})
    result["cme_arrival_minus_valid_h"] = (arrival[pair] - valid) / np.timedelta64(1, "h")
    result["hss_recurrence_27d"] = recurrence
    outlook = _outlook_features(tables.get("OUTLOOK27"), issue, valid, latency)
    for name in outlook:
        result[name] = outlook[name].to_numpy()
    result.index = index
    return result[FEATURES]


# -------------------------------------------------------------------- diagnostics

def availability_report(tables):
    """Per endpoint and event year: record count and how fast records were first published.

    Use this to choose a training start: years with a low ``within_72h`` were back-filled,
    so a forecaster could not have seen those records in time.
    """
    rows = []
    for endpoint in ("FLR", "CMEAnalysis", "HSS", "IPS"):
        t = tables.get(endpoint)
        if t is None or not len(t):
            continue
        first = t.sort_values(["submission_time", "version_id"]).drop_duplicates("entity_id")
        first = first[first["event_time"].notna()]
        lag = (first["submission_time"] - first["event_time"]) / pd.Timedelta(hours=1)
        for year, x in lag.groupby(first["event_time"].dt.year):
            rows.append({"endpoint": endpoint, "year": int(year), "records": len(x),
                         "no_submission_time": int(x.isna().sum()),
                         "median_lag_h": x.median(), "within_24h": (x <= 24).mean(),
                         "within_72h": (x <= 72).mean()})
    return pd.DataFrame(rows)


def gst_labels(tables):
    """DONKI storm Kp by 3-hour interval END time, for checking labels. Never a feature."""
    t = tables["GST"].sort_values("submission_time")
    return (t.dropna(subset=["observed_time", "kp"]).groupby("observed_time")["kp"].max()
            .rename("donki_kp").reset_index())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["update", "backfill-outlook", "report"])
    p.add_argument("--start", default="2013-01-01")
    p.add_argument("--store", default=str(STORE))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "update":
        update_all(args.start, store=args.store)
    elif args.command == "backfill-outlook":
        table, failures = backfill_outlook(args.start, store=args.store)
        print(f"{table['source'].nunique()} issues cached, {len(failures)} skipped")
    else:
        print(availability_report(load_tables(args.store)).to_string(index=False))


if __name__ == "__main__":
    main()
