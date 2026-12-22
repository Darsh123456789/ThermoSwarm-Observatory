"""Offline tests. Records marked (live) are trimmed copies of DONKI API replies."""
import json
import socket

import numpy as np
import pandas as pd
import pytest
import requests

from observatory import solar_features as sf

VIEW = "https://ccmc.gsfc.nasa.gov/DONKI/view"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("test tried to use the network")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(requests.Session, "request", refuse)
    monkeypatch.setattr(sf, "_LIMITERS", {})
    monkeypatch.setattr(sf.RateLimiter, "acquire", lambda self: None)


def flr(entity, version, submitted, peak, cls="M1.0", loc="N10W10", **extra):
    return {"flrID": f"{peak}-FLR-001", "catalog": "M2M_CATALOG", "peakTime": peak,
            "beginTime": peak, "classType": cls, "sourceLocation": loc,
            "link": f"{VIEW}/FLR/{entity}/{version}", "submissionTime": submitted,
            "versionId": version} | extra


def cme(entity, version, submitted, start, speed=1000.0, lon=0.0, cme_id=1, **extra):
    return {"catalog": "M2M_CATALOG", "isMostAccurate": True, "time21_5": start,
            "latitude": 0.0, "longitude": lon, "halfAngle": 40.0, "speed": speed, "type": "O",
            "associatedCMEID": f"{start}-CME-001", "associatedCMEstartTime": start,
            "associatedCMELink": f"{VIEW}/CME/{cme_id}/-1", "featureCode": "LE",
            "link": f"{VIEW}/CMEAnalysis/{entity}/{version}", "submissionTime": submitted,
            "versionId": version} | extra


def hss(entity, version, submitted, event, instruments=("ACE: MAG",), **extra):
    return {"hssID": f"{event}-HSS-001", "eventTime": event,
            "instruments": [{"displayName": i} for i in instruments],
            "link": f"{VIEW}/HSS/{entity}/{version}", "submissionTime": submitted,
            "versionId": version} | extra


def ips(entity, version, submitted, event, location="Earth", **extra):
    return {"catalog": "M2M_CATALOG", "activityID": f"{event}-IPS-001", "location": location,
            "eventTime": event, "instruments": [{"displayName": "ACE: MAG"}],
            "link": f"{VIEW}/IPS/{entity}/{version}", "submissionTime": submitted,
            "versionId": version} | extra


def tables(**records):
    return {k: sf.normalize_donki(k, v) for k, v in records.items()}


def one(issue, tabs, lead_h=48, **kw):
    issue = pd.Timestamp(issue)
    return sf.solar_features([issue], [issue + pd.Timedelta(hours=lead_h)], tabs, **kw).iloc[0]


# (live) the X9.3 flare of 2017-09-06: four revisions, three different flrIDs
X93 = [flr(13010, 1, "2017-09-06T12:04Z", "2017-09-06T11:56Z", "M5", "NA"),
       flr(13010, 2, "2017-09-06T12:21Z", "2017-09-06T12:02Z", "X9.3", "S7W33"),
       flr(13010, 3, "2017-09-06T12:59Z", "2017-09-06T12:02Z", "X9.3", "S7W33"),
       flr(13010, 4, "2017-09-10T23:36Z", "2017-09-06T12:02Z", "X9.3", "S07W33")]

# (live) shock 30704 of May 2024: its event time was edited days later
IPS_30704 = [ips(30704, 1, "2024-05-10T22:09Z", "2024-05-10T21:39Z"),
             ips(30704, 2, "2024-05-14T19:47Z", "2024-05-11T08:55Z"),
             ips(30704, 3, "2024-05-15T01:35Z", "2024-05-11T09:30Z")]

# (live) four analyses of the CME of 2017-09-06T12:24
CME_2017 = [
    cme(13014, 1, "2017-09-06T16:07Z", "2017-09-06T12:24Z", 1816.0, 28.0, 13013,
        time21_5="2017-09-06T14:03Z", isMostAccurate=False),
    cme(13018, 1, "2017-09-06T17:17Z", "2017-09-06T12:24Z", 1881.0, 28.0, 13013,
        time21_5="2017-09-06T14:03Z", isMostAccurate=False),
    cme(13025, 1, "2017-09-06T22:11Z", "2017-09-06T12:24Z", 1430.0, 23.0, 13013,
        time21_5="2017-09-06T14:30Z", isMostAccurate=False),
    cme(13032, 1, "2017-09-06T23:58Z", "2017-09-06T12:24Z", 1238.0, 23.0, 13013,
        time21_5="2017-09-06T14:57Z")]

# (live) 27-day-outlook.txt issued 2026-12-21
LIVE_TEXT = """:Product: 27-day Space Weather Outlook Table 27DO.txt
:Issued: 2026 Dec 21 0103 UTC
# Prepared by the US Dept. of Commerce, NOAA, Space Weather Prediction Center
#
#      27-day Space Weather Outlook Table
#                Issued 2026-12-21
#
#   UTC      Radio Flux   Planetary   Largest
#  Date       10.7 cm      A Index    Kp Index
""" + "\n".join(
    f"{d:%Y %b %d}     {f}          {a}          {k}" for d, (f, a, k) in zip(
        pd.date_range("2026-12-21", periods=27),
        [(80, 25, 5), (78, 15, 4), (78, 5, 2), (78, 5, 2), (82, 8, 3), (84, 15, 4), (84, 8, 3),
         (90, 5, 2), (100, 5, 2), (110, 5, 2), (120, 10, 4), (125, 8, 3), (125, 8, 3),
         (120, 5, 2), (120, 5, 2), (120, 5, 2), (120, 5, 2), (110, 8, 3), (105, 8, 3),
         (105, 5, 2), (100, 12, 4), (95, 12, 4), (90, 5, 2), (85, 5, 2), (85, 5, 2),
         (85, 5, 2), (85, 5, 2)])) + "\n"

# (live) table text of prf2192.pdf
WEEKLY_TEXT = """6 SWPC PRF 2192 04 September 2017
Twenty-seven Day Outlook
Date Radio Flux 10.7cm Planetary A Index Largest Kp Index
04 Sep 120 10 4 18 Sep 88 5 2
05 118 8 3 19 92 5 2
06 116 5 2 20 92 8 3
07 116 15 4 21 92 5 2
08 116 15 4 22 95 5 2
09 105 8 3 23 98 8 3
10 90 5 2 24 100 5 2
11 85 5 2 25 105 8 3
12 80 5 2 26 110 5 2
13 80 25 5 27 110 20 5
14 85 30 6 28 110 20 5
15 85 30 6 29 110 20 5
16 85 25 5 30 110 12 4
17 85 12 4
SWPC PRF 2192 04 September 2017 7
"""


# ------------------------------------------------------------------- parsing

@pytest.mark.parametrize("text, expected", [
    ("S07W33", (-7, 33)), ("N10E89", (10, -89)), ("S7W33", (-7, 33)),
    ("NA", None), ("", None), (None, None)])
def test_parse_location(text, expected):
    got = sf.parse_location(text)
    assert np.isnan(got).all() if expected is None else got == expected


@pytest.mark.parametrize("text, expected", [
    ("X9.3", 930), ("M5", 50), ("C1.0", 1), ("B2", 0.2), ("", np.nan), (None, np.nan)])
def test_parse_flare_class(text, expected):
    assert sf.parse_flare_class(text) == pytest.approx(expected, nan_ok=True)


def test_outlook_text_parser():
    t = sf.parse_outlook_text(LIVE_TEXT)
    assert len(t) == 27
    assert t["issued"].iloc[0] == pd.Timestamp("2026-12-21 01:03", tz="UTC")
    assert t["date"].iloc[-1] == pd.Timestamp("2027-01-16", tz="UTC")
    assert t.loc[0, ["f107", "ap", "kp"]].tolist() == [80, 25, 5]


def test_outlook_text_parser_rejects_truncated_file():
    with pytest.raises(ValueError, match="27 consecutive"):
        sf.parse_outlook_text("\n".join(LIVE_TEXT.splitlines()[:-3]))


def _column_order(text):
    lines = [line.split() for line in text.splitlines()[3:-1]]
    split = [5] + [4] * 12 + [4]
    left = [" ".join(x[:4]) if i else " ".join(x[:5]) for i, x in enumerate(lines)]
    right = [" ".join(x[n:]) for x, n in zip(lines, split)]
    return "\n".join(text.splitlines()[:3] + left + right)


@pytest.mark.parametrize("text", [
    WEEKLY_TEXT, _column_order(WEEKLY_TEXT), WEEKLY_TEXT.replace(" ", "\n"),
    WEEKLY_TEXT.replace("September 2017", "September2017").replace("seven Day", "sevenDay")])
def test_weekly_parser_tolerates_extraction_layout(text):
    t = sf.parse_weekly_text(text).set_index("date")
    assert len(t) == 27
    assert t.loc["2017-09-14", ["f107", "ap", "kp"]].tolist() == [85, 30, 6]
    assert t.loc["2017-09-30", ["f107", "ap", "kp"]].tolist() == [110, 12, 4]
    assert (t["available_at"] == pd.Timestamp("2017-09-05", tz="UTC")).all()


def test_weekly_parser_raises_on_missing_row():
    with pytest.raises(ValueError, match="not recognized"):
        sf.parse_weekly_text(WEEKLY_TEXT.replace("17 85 12 4\n", ""))


# ------------------------------------------------------------------- leakage

def base_tables():
    t = tables(FLR=X93, CMEAnalysis=CME_2017,
               HSS=[hss(12954, 1, "2017-08-31T11:43Z", "2017-08-31T04:40Z"),
                    hss(13016, 1, "2017-09-06T16:15Z", "2017-09-04T19:12Z")],
               IPS=[ips(13033, 1, "2017-09-07T00:52Z", "2017-09-06T23:08Z")])
    t["OUTLOOK27"] = sf.parse_weekly_text(WEEKLY_TEXT)
    return t


def test_later_records_and_revisions_do_not_change_features():
    """The core guarantee, checked at many issue times."""
    issue = pd.date_range("2017-08-30", "2017-09-09", freq="3h").repeat(3)
    valid = issue + pd.to_timedelta(np.tile([24, 48, 72], len(issue) // 3), unit="h")
    base = base_tables()
    before = sf.solar_features(issue, valid, base)

    for cutoff in pd.date_range("2017-08-30", "2017-09-09", freq="12h"):
        sub = f"{cutoff + pd.Timedelta(minutes=1):%Y-%m-%dT%H:%MZ}"
        event = f"{cutoff - pd.Timedelta(hours=6):%Y-%m-%dT%H:%MZ}"
        later = tables(
            FLR=[flr(99, 1, sub, event, "X20", "N00W00"),
                 flr(13010, 9, sub, event, "X30", "N00E80")],
            CMEAnalysis=[cme(98, 1, sub, event, 3000.0, 0.0, 77),
                         cme(97, 1, sub, "2017-09-06T12:24Z", 2500.0, 80.0, 13013)],
            HSS=[hss(96, 1, sub, event), hss(12954, 9, sub, event, ["STEREO A: IMPACT"])],
            IPS=[ips(95, 1, sub, event), ips(13033, 9, sub, event, "STEREO A")])
        outlook = base["OUTLOOK27"].assign(
            source="text:later", available_at=cutoff.tz_localize("UTC") + pd.Timedelta("1min"),
            ap=400.0, kp=9.0)
        merged = {k: pd.concat([base[k], later[k]]) for k in later}
        merged["OUTLOOK27"] = pd.concat([base["OUTLOOK27"], outlook])
        after = sf.solar_features(issue, valid, merged)
        past = issue <= cutoff
        pd.testing.assert_frame_equal(before[past], after[past])
        assert not before[~past].equals(after[~past]) or not (~past).any()


def test_flare_uses_revision_current_at_issue():
    t = tables(FLR=X93)
    early = one("2017-09-06T12:10", t)
    assert early["flr_max_class_72h"] == 50 and np.isnan(early["flr_max_lon_72h"])
    later = one("2017-09-06T12:30", t)  # four days before the final submissionTime
    assert later["flr_max_class_72h"] == pytest.approx(930)
    assert later["flr_max_lon_72h"] == 33
    assert later["flr_count_m_72h"] == 1  # one flare, although flrID changed


def test_shock_edit_applies_only_after_it_was_submitted():
    t = tables(IPS=IPS_30704)
    assert one("2024-05-14T00:00", t)["ips_days_since"] == pytest.approx(
        pd.Timedelta("3D") / pd.Timedelta("1D") + 141 / 1440)
    assert one("2024-05-16T00:00", t)["ips_days_since"] == pytest.approx(4 + 870 / 1440)


def test_minute_truncation_and_latency():
    t = tables(FLR=[flr(1, 1, "2024-01-01T00:00Z", "2023-12-31T20:00Z", "X1")])
    assert one("2024-01-01T00:00", t)["flr_known"] == 0
    assert one("2024-01-01T00:01", t)["flr_max_class_72h"] == 100
    assert one("2024-01-01T00:01", t, latency="30min")["flr_known"] == 0


def test_missing_submission_time_is_never_used():
    t = tables(FLR=[flr(1, 1, "2024-01-01T00:00Z", "2023-12-31T20:00Z", "M1"),
                    flr(2, 1, None, "2023-12-31T21:00Z", "X5"),
                    flr(1, 2, None, "2023-12-31T20:00Z", "X9")])
    assert one("2024-01-02", t)["flr_max_class_72h"] == 10


def test_unsafe_fields_and_gst_are_ignored():
    base = base_tables()
    changed = base_tables()
    changed["CMEAnalysis"]["is_most_accurate"] = ~changed["CMEAnalysis"]["is_most_accurate"]
    changed["GST"] = sf.normalize_donki("GST", [GST])
    issue = pd.Series(pd.date_range("2017-09-05", periods=20, freq="6h"))
    pd.testing.assert_frame_equal(sf.solar_features(issue, issue, base),
                                  sf.solar_features(issue, issue, changed))


# ------------------------------------------------------------------ features

def test_newest_cme_analysis_wins_and_arrival_is_relative_to_valid():
    t = tables(CMEAnalysis=CME_2017)
    a, b = one("2017-09-06T18:00", t, 24), one("2017-09-07T00:00", t, 24)
    assert (a["cme_fast_earth_count"], a["cme_fast_earth_max_speed"]) == (1, 1881)
    assert (b["cme_fast_earth_count"], b["cme_fast_earth_max_speed"]) == (1, 1238)
    eta = (pd.Timestamp("2017-09-06T14:57") - pd.Timestamp("2017-09-08T00:00"))
    assert b["cme_arrival_minus_valid_h"] == pytest.approx(
        eta / pd.Timedelta("1h") + sf.drag_transit_hours(1238.0)[0], abs=1e-3)


def test_superseded_fast_analysis_is_not_counted():
    t = tables(CMEAnalysis=[cme(1, 1, "2024-01-01T06:00Z", "2024-01-01T00:00Z", 1500),
                            cme(2, 1, "2024-01-01T12:00Z", "2024-01-01T00:00Z", 600)])
    assert one("2024-01-01T08:00", t)["cme_fast_earth_count"] == 1
    assert one("2024-01-01T14:00", t)["cme_fast_earth_count"] == 0


def test_cme_direction_speed_and_catalog_limits():
    s, e = "2024-01-01T06:00Z", "2024-01-01T00:00Z"
    t = tables(CMEAnalysis=[
        cme(1, 1, s, e, 900, 44, 1), cme(2, 1, s, e, 900, -45, 2), cme(3, 1, s, e, 800, 0, 3),
        cme(4, 1, s, e, 900, 999, 4), cme(5, 1, s, e, 900, 0, 5, catalog="SEPVAL_CME_CATALOG")])
    assert one("2024-01-01T12:00", t)["cme_fast_earth_count"] == 1


def test_drag_model():
    hours = sf.drag_transit_hours([450.0, 1000.0, 2000.0, 300.0])
    dist = sf.AU_KM - 21.5 * sf.R_SUN_KM
    assert hours[0] == pytest.approx(dist / 450 / 3600)
    assert dist / 1000 / 3600 < hours[1] < hours[0] < hours[3]
    v, r, n = 1000.0, 0.0, 0  # direct integration in 60 s steps
    while r < dist:
        v -= sf.DBM_GAMMA * (v - 450) * abs(v - 450) * 60
        r, n = r + v * 60, n + 1
    assert hours[1] == pytest.approx(n / 60, abs=0.1)


def test_hss_reported_started_recurrence_and_stereo():
    t = tables(HSS=[hss(1, 1, "2024-01-06T00:00Z", "2024-01-01T00:00Z"),
                    hss(2, 1, "2024-01-06T00:00Z", "2024-01-05T00:00Z", ["STEREO A: IMPACT"])])
    r = one("2024-01-07", t)
    assert (r["hss_reported_3d"], r["hss_started_3d"]) == (1, 0)
    assert one("2024-01-26", t, 48)["hss_recurrence_27d"] == 1
    assert one("2024-01-22", t, 48)["hss_recurrence_27d"] == 0


def test_outlook_uses_latest_issue_known_and_the_valid_day():
    old = sf.parse_weekly_text(WEEKLY_TEXT)
    new = old.assign(source="text:x", ap=99.0, issued=pd.Timestamp("2017-09-07", tz="UTC"),
                     available_at=pd.Timestamp("2017-09-07 00:01", tz="UTC"))
    t = {"OUTLOOK27": pd.concat([new, old])}
    assert np.isnan(one("2017-09-04T23:00", t)["outlook_ap"])
    r = one("2017-09-05T00:00", t, 9 * 24 + 23)
    assert (r["outlook_ap"], r["outlook_kp"], r["outlook_age_days"]) == (30, 6, 1)
    assert one("2017-09-08", t, 24)["outlook_ap"] == 99
    assert np.isnan(one("2017-09-08", t, 24 * 30)["outlook_ap"])


def test_unknown_differs_from_quiet():
    t = tables(FLR=[flr(1, 1, "2024-01-01T00:00Z", "2023-12-31T00:00Z")])
    before, quiet = one("2023-12-01", t), one("2024-02-01", t)
    assert before["flr_known"] == 0 and np.isnan(before["flr_max_class_72h"])
    assert quiet["flr_known"] == 1 and quiet["flr_max_class_72h"] == 0
    empty = one("2024-01-01", {})
    known = [c for c in sf.FEATURES if c.endswith("_known")]
    assert (empty[known] == 0).all() and empty.drop(known).isna().all()


def test_rows_stay_aligned_with_input():
    rng = np.random.default_rng(0)
    issue = pd.Series(pd.Timestamp("2017-09-01") + pd.to_timedelta(
        rng.integers(0, 240, 200), unit="h"), index=rng.permutation(200) + 1000)
    valid = issue + pd.to_timedelta(rng.integers(0, 72, 200), unit="h")
    t = base_tables()
    got = sf.solar_features(issue, valid, t)
    assert got.index.equals(issue.index) and list(got) == sf.FEATURES
    for k in range(0, 200, 23):
        single = sf.solar_features([issue.iloc[k]], [valid.iloc[k]], t)
        pd.testing.assert_series_equal(got.iloc[k], single.iloc[0], check_names=False)


def test_timezones_and_bad_input():
    t = base_tables()
    utc = sf.solar_features(["2017-09-07T00:00"], ["2017-09-08T00:00"], t)
    chicago = sf.solar_features(["2017-09-06T19:00-05:00"], ["2017-09-07T19:00-05:00"], t)
    pd.testing.assert_frame_equal(utc, chicago)
    with pytest.raises(ValueError, match="rows"):
        sf.solar_features(["2024-01-01"] * 2, ["2024-01-02"] * 3, t)
    with pytest.raises(ValueError, match="earlier"):
        sf.solar_features(["2024-01-02"], ["2024-01-01"], t)


# --------------------------------------------------------- fetching and cache

class Reply:
    def __init__(self, payload="", status=200, headers=None):
        self.status_code, self.headers = status, headers or {}
        self.text = payload if isinstance(payload, str) else json.dumps(payload)

    def json(self):
        return json.loads(self.text)


class FakeSession:
    def __init__(self, handler):
        self.handler, self.calls = handler, []

    def get(self, url, params=None, **kwargs):
        assert kwargs["allow_redirects"] is False
        self.calls.append((url, dict(params or {})))
        return self.handler(url, params or {})


def test_update_chunks_requests_and_cache(tmp_path):
    s = FakeSession(lambda u, p: Reply(X93 if p["startDate"] <= "2017-09-06" <= p["endDate"]
                                       else []))
    kw = dict(store=tmp_path, session=s, now=pd.Timestamp("2018-06-01", tz="UTC"))
    t = sf.update_donki("FLR", "2017-07-01", "2017-12-31", **kw)
    assert len(t) == 4
    days = []
    for url, p in s.calls:
        assert url == f"{sf.CCMC_BASE}/FLR" and p["version"] == "ALL" and "api_key" not in p
        a, b = pd.Timestamp(p["startDate"]), pd.Timestamp(p["endDate"])
        assert (b - a).days <= 60
        days += list(pd.date_range(a, b))
    assert days == list(pd.date_range("2017-07-01", "2017-12-31"))  # no gap, no overlap
    n = len(s.calls)
    sf.update_donki("FLR", "2017-07-01", "2017-12-31", **kw)
    assert len(s.calls) == n  # final quarters come from the cache
    loaded = sf.load_tables(tmp_path)
    assert one("2017-09-06T12:30", loaded)["flr_max_class_72h"] == pytest.approx(930)


def test_recent_quarter_is_refreshed_and_revisions_accumulate(tmp_path):
    state = {"n": 1}
    s = FakeSession(lambda u, p: Reply(X93[:state["n"]]
                                       if p["startDate"] <= "2017-09-06" <= p["endDate"] else []))
    first = pd.Timestamp("2017-09-06T12:10", tz="UTC")
    sf.update_donki("FLR", "2017-07-01", store=tmp_path, session=s, now=first)
    calls, state["n"] = len(s.calls), 2
    sf.update_donki("FLR", "2017-07-01", store=tmp_path, session=s,
                    now=first + pd.Timedelta("20min"))
    assert len(s.calls) == calls  # younger than max_age
    t = sf.update_donki("FLR", "2017-07-01", store=tmp_path, session=s,
                        now=first + pd.Timedelta("20min"), max_age="10min")
    assert t["version_id"].tolist() == [1, 2]


def test_falls_back_to_api_nasa_gov_without_leaking_key(monkeypatch):
    monkeypatch.setenv("NASA_API_KEY", "SECRET")
    s = FakeSession(lambda u, p: Reply("<html>", 200) if "ccmc" in u else Reply(CME_2017))
    day = pd.Timestamp("2017-09-06")
    data, base = sf._get_donki("CMEAnalysis", day, day, session=s)
    assert base == sf.NASA_BASE and len(data) == 4
    assert "api_key" not in s.calls[0][1] and s.calls[1][1]["api_key"] == "SECRET"
    assert s.calls[1][1]["mostAccurateOnly"] == "false"
    s = FakeSession(lambda u, p: Reply(status=301))
    with pytest.raises(sf.SolarFetchError) as err:
        sf._get_donki("FLR", day, day, session=s)
    assert "SECRET" not in str(err.value) and len(s.calls) == 2  # redirects are not retried


def test_retries_honor_retry_after():
    replies = iter([Reply(status=503), Reply(status=429, headers={"Retry-After": "90"}),
                    Reply([])])
    naps = []
    r = sf._get("https://x.test/a", session=FakeSession(lambda u, p: next(replies)),
                sleep=naps.append)
    assert r.json() == [] and 2 <= naps[0] < 4 and naps[1] == 90


def test_rate_limiter(monkeypatch):
    monkeypatch.undo()
    clock = [0.0]
    lim = sf.RateLimiter(3, 100, 0, clock=lambda: clock[0],
                         sleep=lambda s: clock.__setitem__(0, clock[0] + s))
    for _ in range(3):
        lim.acquire()
    assert clock[0] == 0
    lim.acquire()
    assert clock[0] == 100


def test_outlook_update_and_backfill(tmp_path, monkeypatch):
    s = FakeSession(lambda u, p: Reply(LIVE_TEXT))
    sf.update_outlook(store=tmp_path, session=s)
    assert len(sf.update_outlook(store=tmp_path, session=s)) == 27  # no duplicates

    def archive(url, params):
        if url.endswith(".pdf"):
            r = Reply()
            r.content = b"good" if "2192" in url else b"bad"
            return r
        return Reply('<a href="prf2192.pdf">x</a><a href="prf2193.pdf">y</a>')
    monkeypatch.setattr(sf, "_pdf_text", lambda b: WEEKLY_TEXT if b == b"good" else "?")
    s = FakeSession(archive)
    t, failures = sf.backfill_outlook("2017-09-01", "2017-09-30", store=tmp_path, session=s)
    assert len(t) == 54 and [u[-11:] for u in failures] == ["prf2193.pdf"]
    sf.backfill_outlook("2017-09-01", "2017-09-30", store=tmp_path, session=s)
    assert sum("prf2192.pdf" in u for u, _ in s.calls) == 1


# --------------------------------------------------------------- diagnostics

# (live) storm of 2017-09-07
GST = {"gstID": "2017-09-07T21:00:00-GST-001", "startTime": "2017-09-07T21:00Z",
       "allKpIndex": [{"kpIndex": 8.0, "observedTime": "2017-09-08T00:00Z", "source": "NOAA"},
                      {"kpIndex": 8.0, "observedTime": "2017-09-08T03:00Z", "source": "NOAA"}],
       "link": f"{VIEW}/GST/13054/1", "submissionTime": "2017-09-08T00:40Z", "versionId": 1}


def test_gst_labels_and_availability_report():
    labels = sf.gst_labels({"GST": sf.normalize_donki("GST", [GST])})
    assert labels["donki_kp"].tolist() == [8, 8]
    # (live) a January 2013 shock that was entered in November 2016
    rep = sf.availability_report(tables(IPS=[
        ips(11561, 1, "2016-11-11T20:51Z", "2013-01-17T16:00Z")] + IPS_30704)).set_index("year")
    assert rep.loc[2013, "within_72h"] == 0
    assert rep.loc[2024, ["records", "within_24h"]].tolist() == [1, 1]
