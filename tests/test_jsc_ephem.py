"""Offline tests for observatory.jsc_ephem. All samples are synthetic."""

import json
import logging

import erfa
import numpy as np
import pandas as pd
import pytest
from astropy.time import Time

from observatory import jsc_ephem as je

MU = 398600.4418
T0 = pd.Timestamp("2026-12-21T00:00:00Z")

KVN = """\
CCSDS_OEM_VERS = 2.0
COMMENT  synthetic sample
CREATION_DATE = 2026-12-21T00:00:00
ORIGINATOR = TEST

META_START
OBJECT_NAME = TESTSAT
OBJECT_ID = 2099-001-A
CENTER_NAME = EARTH
REF_FRAME = EME2000
TIME_SYSTEM = UTC
START_TIME = 2026-12-21T00:00:00.000
STOP_TIME = 2026-12-21T00:08:00.000
META_STOP

COMMENT MASS=1000
2026-12-21T00:00:00.000 6800.0 0.0 0.0 0.0 4.7 6.0
2026-355T00:04:00.000 6500.5 1100.0 1400.0 -2.0 4.5 5.7 0.0 0.0 0.0
2026-12-21T00:08:00.000Z 5700.0 2150.0 2750.0 -4.0 3.9 5.0

COVARIANCE_START
EPOCH = 2026-12-21T00:00:00.000
COV_REF_FRAME = RTN
1
2 3
4 5 6
7 8 9 10
11 12 13 14 15
16 17 18 19 20 2.1e1
EPOCH = 2026-12-21T00:08:00.000
2
0 2
0 0 2
0 0 0 2
0 0 0 0 2
0 0 0 0 0 2
COVARIANCE_STOP
"""


XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<ndm xmlns="urn:ccsds:schema:ndmxml">
<oem id="CCSDS_OEM_VERS" version="2.0">
<header><CREATION_DATE>2026-12-21T00:00:00</CREATION_DATE>
<ORIGINATOR>TEST</ORIGINATOR></header>
<body><segment>
<metadata>
<OBJECT_NAME>TESTSAT</OBJECT_NAME><OBJECT_ID>2099-001-A</OBJECT_ID>
<CENTER_NAME>EARTH</CENTER_NAME><REF_FRAME>EME2000</REF_FRAME>
<TIME_SYSTEM>UTC</TIME_SYSTEM>
<START_TIME>2026-12-21T00:00:00.000</START_TIME>
<STOP_TIME>2026-12-21T00:08:00.000</STOP_TIME>
</metadata>
<data>
<COMMENT>MASS=1000</COMMENT>
<stateVector><EPOCH>2026-12-21T00:00:00.000</EPOCH>
<X units="km">6800.0</X><Y units="km">0.0</Y><Z units="km">0.0</Z>
<X_DOT units="km/s">0.0</X_DOT><Y_DOT units="km/s">4.7</Y_DOT>
<Z_DOT units="km/s">6.0</Z_DOT></stateVector>
<stateVector><EPOCH>2026-355T00:04:00.000</EPOCH>
<X>6500.5</X><Y>1100.0</Y><Z>1400.0</Z>
<X_DOT>-2.0</X_DOT><Y_DOT>4.5</Y_DOT><Z_DOT>5.7</Z_DOT></stateVector>
<stateVector><EPOCH>2026-12-21T00:08:00.000</EPOCH>
<X>5700.0</X><Y>2150.0</Y><Z>2750.0</Z>
<X_DOT>-4.0</X_DOT><Y_DOT>3.9</Y_DOT><Z_DOT>5.0</Z_DOT></stateVector>
<covarianceMatrix><EPOCH>2026-12-21T00:00:00.000</EPOCH>
<COV_REF_FRAME>RTN</COV_REF_FRAME>
<CX_X units="km**2">1</CX_X>
<CY_X>2</CY_X><CY_Y>3</CY_Y>
<CZ_X>4</CZ_X><CZ_Y>5</CZ_Y><CZ_Z>6</CZ_Z>
<CX_DOT_X>7</CX_DOT_X><CX_DOT_Y>8</CX_DOT_Y><CX_DOT_Z>9</CX_DOT_Z>
<CX_DOT_X_DOT>10</CX_DOT_X_DOT>
<CY_DOT_X>11</CY_DOT_X><CY_DOT_Y>12</CY_DOT_Y><CY_DOT_Z>13</CY_DOT_Z>
<CY_DOT_X_DOT>14</CY_DOT_X_DOT><CY_DOT_Y_DOT>15</CY_DOT_Y_DOT>
<CZ_DOT_X>16</CZ_DOT_X><CZ_DOT_Y>17</CZ_DOT_Y><CZ_DOT_Z>18</CZ_DOT_Z>
<CZ_DOT_X_DOT>19</CZ_DOT_X_DOT><CZ_DOT_Y_DOT>20</CZ_DOT_Y_DOT>
<CZ_DOT_Z_DOT>21</CZ_DOT_Z_DOT>
</covarianceMatrix>
</data>
</segment></body></oem></ndm>
"""


def orbit(sec, a=6790.0, e=0.001, inc=0.9):
    """Two-body states (n, 6) at seconds past perigee."""
    n = np.sqrt(MU / a**3)
    mean = n * np.atleast_1d(np.asarray(sec, float))
    ecc = mean.copy()
    for _ in range(20):
        ecc -= (ecc - e * np.sin(ecc) - mean) / (1 - e * np.cos(ecc))
    b = np.sqrt(1 - e**2)
    rate = n / (1 - e * np.cos(ecc))
    p = np.stack([a * (np.cos(ecc) - e), a * b * np.sin(ecc)])
    v = np.stack([-a * np.sin(ecc) * rate, a * b * np.cos(ecc) * rate])
    rot = np.array([[1, 0], [0, np.cos(inc)], [0, np.sin(inc)]])
    return np.hstack([(rot @ p).T, (rot @ v).T])


def make_eph(sec, states, frame="TEME", cov=None, cov_frame="RTN", split=()):
    sec = np.asarray(sec, float)
    epochs = (T0.tz_localize(None) + pd.to_timedelta(sec, unit="s")).to_numpy()
    meta = {"REF_FRAME": frame, "CENTER_NAME": "EARTH", "TIME_SYSTEM": "UTC"}
    segments = []
    for part in np.split(np.arange(len(sec)), list(split)):
        segments.append({
            "meta": meta,
            "epochs": list(epochs[part]),
            "states": [list(s) for s in states[part]],
            "cov": [] if cov is None else [
                (epochs[i], cov_frame, cov[i][je._TRIL]) for i in part],
        })
    return je._build(segments, "TEST", [])


def frame_of(sec, states):
    df = pd.DataFrame(states, columns=je.STATE_COLS)
    df.insert(0, "t", T0 + pd.to_timedelta(np.asarray(sec, float), unit="s"))
    return df


# -- parsers ---------------------------------------------------------------


def test_kvn():
    eph = je.parse_ephemeris(KVN.encode())
    assert list(eph.df.columns) == je.COLUMNS
    assert str(eph.df.t.dt.tz) == "UTC"
    assert eph.df.t[1] == pd.Timestamp("2026-12-21T00:04:00Z")  # day-of-year form
    assert eph.df.loc[1, "vz"] == 5.7  # accelerations ignored
    assert (eph.meta["ref_frame"], eph.meta["center"]) == ("EME2000", "EARTH")
    assert eph.meta["object_id"] == "2099-001-A"
    assert "MASS=1000" in eph.meta["comments"]
    assert eph.cov.shape == (3, 6, 6)
    assert np.array_equal(eph.cov[0], eph.cov[0].T)
    assert eph.cov[0][5, 0] == 16 and eph.cov[0][2, 1] == 5 and eph.cov[0][5, 5] == 21
    assert np.isnan(eph.cov[1]).all()
    assert list(eph.cov_frame) == ["RTN", "", "RTN"]


def test_xml_matches_kvn():
    kvn = je.parse_ephemeris(KVN)
    xml = je.parse_ephemeris(XML)
    assert xml.meta["format"] == "OEM-XML"
    pd.testing.assert_frame_equal(kvn.df, xml.df, check_exact=True)
    np.testing.assert_array_equal(kvn.cov[0], xml.cov[0])
    assert list(xml.cov_frame) == ["RTN", "", ""]
    assert xml.meta["ref_frame"] == "EME2000"


def test_kvn_without_covariance():
    eph = je.parse_ephemeris(KVN.split("COVARIANCE_START")[0])
    assert eph.cov is None and eph.cov_frame is None


def test_unmatched_covariance_warns():
    text = KVN.replace("EPOCH = 2026-12-21T00:08:00.000", "EPOCH = 2026-12-21T00:07:00")
    with pytest.warns(UserWarning, match="1 covariance"):
        je.parse_ephemeris(text)


def test_cov_frame_defaults_to_ref_frame():
    eph = je.parse_ephemeris(KVN.replace("COV_REF_FRAME = RTN\n", ""))
    assert eph.cov_frame[0] == "EME2000"


@pytest.mark.parametrize("system, shift", [("GPS", 18.0), ("TAI", 37.0), ("TT", 69.184)])
def test_time_systems(system, shift):
    eph = je.parse_ephemeris(KVN.replace("TIME_SYSTEM = UTC", f"TIME_SYSTEM = {system}"))
    assert (T0 - eph.df.t[0]).total_seconds() == pytest.approx(shift, abs=1e-6)


@pytest.mark.parametrize("old, new", [
    ("6800.0 0.0 0.0 0.0", "6800.0 0.0 0.0"),
    ("6800.0", "nan"),
    ("REF_FRAME = EME2000\n", ""),
    ("16 17 18", "16 17"),
    ("COVARIANCE_STOP\n", ""),
    ("2026-12-21T00:00:00.000 6800", "2026-13-21T00:00:00.000 6800"),
    ("2026-12-21T00:00:00.000 6800", "2026-12-21T00:05:00.000 6800"),
])
def test_bad_kvn_is_rejected(old, new):
    assert old in KVN
    with pytest.raises(je.FormatError):
        je.parse_ephemeris(KVN.replace(old, new, 1))


def test_two_objects_need_a_choice():
    body = KVN[KVN.index("META_START"):]
    text = KVN + body.replace("2099-001-A", "2099-002-A")
    with pytest.raises(je.FormatError, match="object_id"):
        je.parse_ephemeris(text)
    assert je.parse_ephemeris(text, "2099-002-A").meta["object_id"] == "2099-002-A"


def test_xml_wrong_units_and_dtd():
    with pytest.raises(je.FormatError, match="units"):
        je.parse_ephemeris(XML.replace('units="km"', 'units="m"'))
    with pytest.raises(je.FormatError, match="DTD"):
        je.parse_oem_xml("<!DOCTYPE x>" + XML)


def test_modified_itc():
    text = (
        "created:2026-12-21 00:00:00 UTC\n"
        "ephemeris_start:2026-12-21 00:00:00 UTC step_size:60\n"
        "ephemeris_source:synthetic\nUVW\n"
        "2026355000000.000 6800.0 0.0 0.0 0.0 4.7 6.0\n"
        "1 2 3 4 5 6 7\n8 9 10 11 12 13 14\n15 16 17 18 19 20 21\n"
        "2026355000100.500 6785.0 281.0 359.0 -0.5 4.68 5.98\n"
        "1 0 1 0 0 1 0\n0 0 1 0 0 0 0\n1 0 0 0 0 0 1\n"
    )
    eph = je.parse_ephemeris(text)
    assert eph.meta["format"] == "ITC-MODIFIED"
    assert eph.meta["ref_frame"] == "EME2000"
    assert eph.df.t[1] == pd.Timestamp("2026-12-21T00:01:00.5Z")
    assert eph.cov[0][3, 0] == 7 and eph.cov[0][3, 3] == 10 and eph.cov[0][0, 5] == 16
    np.testing.assert_array_equal(eph.cov[1], np.eye(6))
    np.testing.assert_array_equal(je.covariance_rtn(eph), eph.cov)  # UVW is RTN


def test_nasa_itc():
    eph = je.parse_ephemeris(
        "26355 000000.000 6800.0 0.0 0.0 0.0 4.7 6.0\n"
        "26355 000400.000 6500.5 1100.0 1400.0 -2.0 4.5 5.7\n"
    )
    assert eph.meta["format"] == "NASA-ITC" and eph.cov is None
    assert eph.df.t[1] == pd.Timestamp("2026-12-21T00:04:00Z")


@pytest.mark.parametrize("text", ["", "This folder contains ...", "<html></html>"])
def test_unknown_format(text):
    with pytest.raises(je.FormatError):
        je.parse_ephemeris(text)


# -- frames ----------------------------------------------------------------


def test_teme_published_case():
    """GCRF -> TEME for the 2004-04-06 case of Vallado et al., AIAA 2006-6753."""
    df = pd.DataFrame(
        [[pd.Timestamp("2004-04-06T07:51:28.386009Z"),
          5102.50895790, 6123.01140070, 6378.13692820,
          -4.7432201570, 0.7905364970, 5.5337557270]], columns=je.COLUMNS)
    out = je.to_teme(df, "GCRF")[je.STATE_COLS].to_numpy()[0]
    np.testing.assert_allclose(
        out[:3], [5094.18016210, 6127.64465950, 6380.34453270], atol=1e-5)
    np.testing.assert_allclose(
        out[3:], [-4.7461314870, 0.7858180410, 5.5319312880], atol=1e-6)


def test_j2000_matches_iau76_80_chain():
    """EME2000 -> TEME agrees with precession-76 / nutation-80 to about a metre."""
    states = orbit([0, 1500, 3000, 4500])
    df = frame_of([0, 1500, 3000, 4500], states)
    df.attrs = {"ref_frame": "J2000", "center": "EARTH"}
    out = je.to_teme(df)
    assert out.attrs["ref_frame"] == "TEME" and df.attrs["ref_frame"] == "J2000"
    tt = Time(T0.to_datetime64(), scale="utc").tt
    jd = (tt.jd1, tt.jd2)
    eqeq = erfa.eqeq94(*jd)
    c, s = np.cos(eqeq), np.sin(eqeq)
    m = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ erfa.nutm80(*jd) @ erfa.pmat76(*jd)
    err = out[["x", "y", "z"]].to_numpy() - states[:, :3] @ m.T
    assert np.linalg.norm(err, axis=1).max() < 2.5e-3
    err_v = out[["vx", "vy", "vz"]].to_numpy() - states[:, 3:] @ m.T
    assert np.linalg.norm(err_v, axis=1).max() < 3e-6


def test_frame_bias_is_applied():
    df = frame_of([0], orbit([700]))
    shift = np.linalg.norm(
        je.to_teme(df, "EME2000")[["x", "y", "z"]].to_numpy()
        - je.to_teme(df, "GCRF")[["x", "y", "z"]].to_numpy())
    assert 1e-4 < shift < 8e-4  # km; the bias is about 23 mas
    # Sign: ICRF pole offset in J2000 has xi0 = -16.617 mas in x (IERS 2010, 5.33).
    mas = np.degrees(je.frame_bias() @ [0, 0, 1]) * 3.6e6
    np.testing.assert_allclose(mas[:2], [16.617, 6.819], atol=0.01)


def test_to_teme_refuses_unknowns():
    df = frame_of([0], orbit([0]))
    with pytest.raises(ValueError, match="unknown"):
        je.to_teme(df)
    with pytest.raises(ValueError, match="cannot convert"):
        je.to_teme(df, "ITRF")
    df.attrs = {"ref_frame": "EME2000", "center": "MOON"}
    with pytest.raises(ValueError, match="Earth"):
        je.to_teme(df)


@pytest.mark.parametrize("frame", ["EME2000", "TNW"])
def test_covariance_rotation(frame):
    states = orbit([0, 240])
    p_rtn = np.diag([1.0, 100.0, 4.0, 1e-6, 1e-7, 1e-6])
    basis = je._rtn_basis(states)
    if frame == "TNW":
        basis = basis @ je._tnw_basis(states).transpose(0, 2, 1)
    m = np.zeros((2, 6, 6))
    m[:, :3, :3] = m[:, 3:, 3:] = basis
    native = m.transpose(0, 2, 1) @ p_rtn @ m
    eph = make_eph([0, 240], states, "EME2000", native, frame)
    for e in (eph, je.to_teme(eph)):
        np.testing.assert_allclose(
            je.covariance_rtn(e), np.stack([p_rtn] * 2), atol=1e-10)


# -- interpolation ---------------------------------------------------------


def test_hermite_accuracy():
    sec = np.arange(0, 6001, 240.0)
    q = np.linspace(0, 6000, 777)
    got = je.interpolate(make_eph(sec, orbit(sec)), frame_of(q, orbit(q)).t)
    err = got[je.STATE_COLS].to_numpy() - orbit(q)
    inner = (q > 240) & (q < 5760)
    assert np.abs(err[inner, :3]).max() < 1e-5  # 1 cm
    assert np.abs(err[:, :3]).max() < 1e-4      # end intervals are one-sided
    assert np.abs(err[:, 3:]).max() < 1e-6


def test_nodes_are_reproduced():
    sec = np.arange(0, 2401, 240.0)
    eph = make_eph(sec, orbit(sec))
    got = je.interpolate(eph, eph.df.t)
    np.testing.assert_allclose(got[je.STATE_COLS], eph.df[je.STATE_COLS], atol=1e-9)


def test_segment_boundary_not_crossed():
    sec = np.r_[np.arange(0, 1441, 240.0), np.arange(1440, 2881, 240.0)]
    states = orbit(sec)
    after = np.arange(len(sec)) >= 7
    states[after] = orbit(sec[after], a=6900.0)  # a jump at 1440 s
    eph = make_eph(sec, states, split=[7])
    q = np.array([1300.0, 1440.0, 1600.0])
    want = np.vstack([orbit(q[:1]), orbit(q[1:], a=6900.0)])
    got = je.interpolate(eph, frame_of(q, want).t)[["x", "y", "z"]].to_numpy()
    np.testing.assert_allclose(got, want[:, :3], atol=1e-4)


def test_burn_with_dense_steps():
    """A 240 s grid that turns into 2 s steps when an acceleration starts."""
    acc = 2e-5  # km/s^2, constant in x after t = 1440 s

    def truth(t):
        s = orbit(t)
        dt = np.maximum(np.asarray(t) - 1440.0, 0)
        s[:, 0] += 0.5 * acc * dt**2
        s[:, 3] += acc * dt
        return s

    sec = np.r_[np.arange(0, 1440, 240.0), np.arange(1440, 1501, 2.0)]
    q = np.array([1210.0, 1320.0, 1439.0, 1441.0, 1477.3])
    got = je.interpolate(make_eph(sec, truth(sec)), frame_of(q, truth(q)).t)
    err = np.abs(got[["x", "y", "z"]].to_numpy() - truth(q)[:, :3])
    assert err.max() < 1e-4


def test_useable_span_and_outside():
    text = KVN.replace("STOP_TIME = 2026-12-21T00:08:00.000",
                       "STOP_TIME = 2026-12-21T00:08:00.000\n"
                       "USEABLE_STOP_TIME = 2026-12-21T00:05:00")
    t = pd.Series(pd.to_datetime(
        ["2026-12-20T23:59:59Z", "2026-12-21T00:02:00Z", "2026-12-21T00:06:00Z"]))
    got = je.interpolate(je.parse_ephemeris(text), t)
    assert list(got.n_nodes) == [0, 3, 0]
    assert np.isnan(got.x[2])


# -- comparison ------------------------------------------------------------


def _offset(sec, rtn):
    states = orbit(sec)
    states[:, :3] += np.einsum("nji,j->ni", je._rtn_basis(states), np.asarray(rtn))
    return frame_of(sec, states)


def test_compare_recovers_offset_and_mahalanobis():
    sec = np.arange(0, 6001, 240.0)
    cov = np.stack([np.diag([0.01, 1.0, 0.04, 1e-8, 1e-8, 1e-8])] * len(sec))
    q = np.array([-50.0, 333.0, 1000.0, 4321.0, 7000.0])
    pred = _offset(q, [0.1, -2.0, 0.2])
    out = je.compare(make_eph(sec, orbit(sec), cov=cov), pred)
    assert len(out) == 3  # first and last lie outside the ephemeris
    np.testing.assert_allclose(
        out[["radial", "along", "cross"]], [[0.1, -2.0, 0.2]] * 3, atol=2e-5)
    np.testing.assert_allclose(out.mahalanobis, np.sqrt(1 + 4 + 1), atol=1e-3)
    np.testing.assert_allclose(out.v_along, 0, atol=1e-6)


def test_compare_from_j2000_ephemeris():
    sec = np.arange(0, 3001, 240.0)
    eph = make_eph(sec, orbit(sec), "EME2000")
    q = np.array([500.0, 1700.0])
    pred = je.to_teme(frame_of(q, orbit(q)), "EME2000").drop(columns=["vx", "vy", "vz"])
    pred["t"] = pred["t"].dt.tz_localize(None)  # naive times mean UTC
    out = je.compare(eph, pred)
    assert out.distance.max() < 1e-5
    assert "mahalanobis" not in out and "v_along" not in out


def test_compare_sparse_or_singular_covariance():
    sec = np.arange(0, 2401, 240.0)
    eph = make_eph(sec, orbit(sec), cov=np.zeros((len(sec), 6, 6)))
    pred = _offset([300.0], [0, 1, 0])
    assert np.isnan(je.compare(eph, pred).mahalanobis[0])  # all-zero placeholder
    eph.cov[:] = np.eye(6)
    eph.cov[3:], eph.cov_frame[3:] = np.nan, ""
    out = je.compare(eph, _offset([300.0, 600.0], [0, 1, 0]))
    assert out.mahalanobis[0] == pytest.approx(1, abs=1e-4)
    assert np.isnan(out.mahalanobis[1])


def test_compare_rejects_wrong_frame_and_no_overlap():
    sec = np.arange(0, 2401, 240.0)
    eph = make_eph(sec, orbit(sec))
    pred = _offset([99999.0], [0, 0, 0])
    assert je.compare(eph, pred).empty
    pred.attrs["ref_frame"] = "GCRF"
    with pytest.raises(ValueError, match="not TEME"):
        je.compare(eph, pred)


# -- download --------------------------------------------------------------


class Response:
    def __init__(self, content=b"", status=200, url=""):
        self.content, self.status_code, self.url = content, status, url
        self.text, self.headers = content.decode(), {}


class Session:
    """Stands in for requests.Session; replies come from a list."""

    def __init__(self, *replies, login=b'""'):
        self.replies, self.login = list(replies), login
        self.posts, self.gets = [], []

    def post(self, url, **kw):
        self.posts.append((url, kw))
        return Response(self.login)

    def get(self, url, **kw):
        self.gets.append((url, kw.get("params")))
        return self.replies.pop(0)


class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.now += s


@pytest.fixture
def creds(monkeypatch):
    monkeypatch.setenv("SPACETRACK_USER", "someone@example.org")
    monkeypatch.setenv("SPACETRACK_PASS", "s3cret-value")


def client(tmp_path, session, clock=None):
    clock = clock or Clock()
    return je.SpaceTrackPublicFiles(
        tmp_path, session=session, clock=clock, sleep=clock.sleep)


def test_fetch_caches_for_eight_hours(tmp_path, creds, caplog):
    caplog.set_level(logging.DEBUG)
    clock, session = Clock(), Session(Response(b"one"), Response(b"two"))
    assert client(tmp_path, session, clock).fetch_by_name("a.zip") == b"one"
    assert session.posts[0][0] == "https://www.space-track.org/ajaxauth/login"
    assert session.gets == [(
        "https://www.space-track.org/publicfiles/query/class/download",
        {"name": "a.zip"})]
    clock.now += 7.9 * 3600
    assert client(tmp_path, session, clock).fetch_by_name("a.zip") == b"one"
    assert len(session.gets) == 1 and len(session.posts) == 1
    clock.now += 0.2 * 3600
    assert client(tmp_path, session, clock).fetch_by_name("a.zip") == b"two"
    on_disk = b"".join(p.read_bytes() for p in tmp_path.iterdir()).decode()
    for secret in ("someone@example.org", "s3cret-value"):
        assert secret not in caplog.text + on_disk


def test_missing_and_rejected_credentials(tmp_path, monkeypatch, creds):
    session = Session(login=b'{"Login":"Failed"}')
    with pytest.raises(je.CredentialsError) as err:
        client(tmp_path, session).fetch_by_name("1")
    assert "s3cret" not in str(err.value)
    monkeypatch.delenv("SPACETRACK_PASS")
    session = Session()
    with pytest.raises(je.CredentialsError, match="SPACETRACK_PASS"):
        client(tmp_path, session).fetch_by_name("1")
    assert not session.posts


def test_session_expiry_logs_in_again_once(tmp_path, creds):
    session = Session(Response(status=401), Response(b"data"))
    assert client(tmp_path, session).fetch_by_name("1") == b"data"
    assert len(session.posts) == 2
    session = Session(Response(status=401), Response(status=401))
    with pytest.raises(je.AccessError):
        client(tmp_path, session).fetch_by_name("2")


@pytest.mark.parametrize("reply, error", [
    (Response(b"<!DOCTYPE html><html>"), je.AccessError),
    (Response(b""), je.AccessError),
    (Response(b"x", 404), je.AccessError),
    (Response(b'{"error":"no such file"}'), je.AccessError),       # HTTP 200
    (Response(b"You've violated your query rate limit", 500), je.RateLimitError),
    (Response(b"x", 429), je.RateLimitError),
])
def test_bad_replies_are_not_cached(tmp_path, creds, reply, error):
    with pytest.raises(error):
        client(tmp_path, Session(reply)).fetch_by_name("5")
    assert not list(tmp_path.glob("*.dat"))


def test_download_limit_survives_restart(tmp_path, creds):
    clock = Clock()
    for i in range(10):
        client(tmp_path, Session(Response(b"x")), clock).fetch_by_name(f"{i}")
    session = Session(Response(b"x"), Response(b"x"))
    with pytest.raises(je.RateLimitError):
        client(tmp_path, session, clock).fetch_by_name("99")
    assert not session.gets
    clock.now += 901
    assert client(tmp_path, session, clock).fetch_by_name("99") == b"x"


def test_limiter_sleeps_through_short_waits(tmp_path):
    clock = Clock()
    limiter = je.RateLimiter(tmp_path / "r.json", clock=clock, sleep=clock.sleep)
    start = clock.now
    for _ in range(26):
        limiter.acquire()
    assert 60 <= clock.now - start < 61


def test_listing_and_name_download(tmp_path, creds):
    records = [{"name": "a", "link": "nasajsc/a.txt"}]
    session = Session(Response(json.dumps(records).encode()), Response(b"body"))
    c = client(tmp_path, session)
    assert c.list_files() == records
    assert c.fetch_by_name(records[0]["link"]) == b"body"
    assert [g[0].rsplit("/", 1)[1] for g in session.gets] == ["loadpublicdata", "download"]
    assert session.gets[1][1] == {"name": "nasajsc/a.txt"}


def test_latest_file_of_a_series_and_zip(tmp_path, creds):
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("e.oem", KVN)
    outer = io.BytesIO()                                    # as delivered: a zip inside a zip, text and XML
    with zipfile.ZipFile(buf, "a") as z:
        z.writestr("e.xml", XML)
        z.writestr("notes.txt", "not an ephemeris")
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("15Day_SpaceTrack_Public.zip", buf.getvalue())
    buf = outer
    recs = [{"date": f"2026-12-{d} 18:30:50", "link": f"NASAJSC_Ephemeris_23644_15Day_2026-12-{d}_01.zip"} for d in (20, 21)]
    recs.append({"date": "2026-12-22 00:00:00", "link": "NASAJSC_Ephemeris_23645_8Week_x_01.zip"})

    class Zip(Response):
        def __init__(self, raw):
            super().__init__(b"")
            self.content = raw

    session = Session(Response(json.dumps(recs).encode()), Zip(buf.getvalue()))
    raw = client(tmp_path, session).fetch_latest(je.FILE_15DAY)
    assert session.gets[1][1] == {"name": recs[1]["link"]}
    assert len(je.parse_ephemeris(raw).df) == 3


def test_listing_error_object_is_not_cached(tmp_path, creds):
    link = "NASAJSC_Ephemeris_23644_15Day_2026-12-21UTC18:30:40_01.zip"
    good = json.dumps([{"date": "2026-12-21 18:30:50", "link": link}]).encode()
    session = Session(Response(b'{"error":"try later"}'), Response(good), Response(b"data"))
    c = client(tmp_path, session)
    with pytest.raises(je.AccessError, match="try later"):
        c.fetch_latest(je.FILE_15DAY)
    assert c.fetch_latest(je.FILE_15DAY) == b"data"
    with pytest.raises(je.AccessError, match="23645"):
        c.fetch_latest(je.FILE_8WEEK)


def test_damaged_zip_is_a_format_error():
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("e.oem", KVN)
    raw = buf.getvalue()
    for bad in (raw[:-40], raw[:60] + b"\xff" * 40 + raw[100:]):
        with pytest.raises(je.FormatError, match="zip"):
            je.parse_ephemeris(bad)


def test_live_check_reads_the_zipped_readme(monkeypatch, capsys):
    import io
    import zipfile

    def zipped(name, text):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(name, text)
        return buf.getvalue()

    class Client:
        def list_dirs(self):
            return ["public-data-files-23644-nasajsc-prod"]

        def list_files(self):
            return [{"link": "NASAJSC_ReadMe_23643_x.zip"}]

        def fetch_latest(self, series):
            return zipped("ReadMe.txt", "about the files") if series == je.FILE_README else zipped("e.oem", KVN)

    monkeypatch.setattr(je, "SpaceTrackPublicFiles", Client)
    je.verify_live()
    out = capsys.readouterr().out
    assert "about the files" in out and "23645: OEM-KVN 'TESTSAT'" in out and "FAILED" not in out
