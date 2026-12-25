"""Archive, drift and ISS validation on synthetic issues (no network, no real element sets)."""
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from observatory import ephem_archive as ea
from observatory import jsc_ephem as je
from observatory import predictor as P

T0 = pd.Timestamp("2026-12-01T18:30:40Z")
DAY = pd.Timedelta("1D")
L1 = "1 25544U 98067A   26334.51782528  .00010000  00000-0  18000-3 0  2927"      # made up
L2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.50125391563537"


def drivers():
    from observatory.drivers import Drivers
    t3 = pd.date_range("2026-11-01", "2026-12-31", freq="3h")
    td = pd.date_range("2026-11-01", "2026-12-31", freq="1D")
    return Drivers(pd.DataFrame(dict(kp=2.0, ap=7.0), index=t3), pd.DataFrame(dict(Ap=7.0, f107=150.0, f107a=150.0), index=td))


@pytest.fixture(scope="module")
def truth():
    """9 days of a drag-perturbed orbit every minute: start time, states (n, 6)."""
    from sgp4.api import Satrec
    s = Satrec.twoline2rv(L1, L2)
    jd = s.jdsatepoch + s.jdsatepochF
    env = P.Environment(jd, -3600, 10 * 86400, s, drivers())
    _, r, v = s.sgp4(np.floor(jd), jd - np.floor(jd))
    _, x = P.propagate(env, np.r_[r, v][None], 9 * 86400, 0.01, 0.0)
    return pd.to_datetime(jd - 2440587.5, unit="D", utc=True).round("us"), x[:, 0]


def zipped(text, name="ISS.txt"):
    inner, outer = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, text)
    with zipfile.ZipFile(outer, "w") as z:                       # NASA's files are a zip in a zip
        z.writestr("inner.zip", inner.getvalue())
    return outer.getvalue()


def oem(t, x):
    head = ("CCSDS_OEM_VERS = 2.0\nMETA_START\nOBJECT_NAME = 8000\nOBJECT_ID = 01\nCENTER_NAME = EARTH\n"
            "REF_FRAME = TEME\nTIME_SYSTEM = UTC\nMETA_STOP\n")
    return head + "".join(f"{a:%Y-%m-%dT%H:%M:%S.%f} " + " ".join(f"{c:.9f}" for c in b) + "\n" for a, b in zip(t, x))


def link(issued, series=23644, kind="15Day"):
    return f"NASAJSC_Ephemeris_{series}_{kind}_{issued:%Y-%m-%d}UTC{issued:%H:%M:%S}_01.zip"


def make_issue(root, truth, k, err=lambda d: 0.1 * d ** 2, kick=None):
    """Issue k days after T0, starting 2.5 h earlier like NASA's, wrong along-track by err(lead in days)."""
    start, x = truth
    t = pd.Series(start + pd.to_timedelta(60 * np.arange(len(x)), unit="s"))
    issued = T0 + k * DAY
    m = ((t >= issued - pd.Timedelta("2.5h")) & (np.arange(len(t)) % 4 == 0)).to_numpy()
    lead = ((t - issued) / DAY).to_numpy()
    off = err(np.maximum(lead, 0))[:, None] * je._rtn_basis(x)[:, 1]
    y = (x + np.c_[off, np.gradient(off, 60.0, axis=0)])[m]      # velocities that match the positions
    path = root / f"23644_{issued:%Y%m%dT%H%M%S}Z_01.zip"
    path.write_bytes(zipped(oem(t[m], y)))


@pytest.fixture
def archive(tmp_path, truth):
    for k in range(5):
        make_issue(tmp_path, truth, k)
    return ea.issues(tmp_path)


class Client:
    def __init__(self, files):
        self.files, self.asked = files, []

    def list_files(self):
        return [{"link": n, "date": "x"} for n in self.files]

    def download(self, name):
        self.asked.append(name)
        if isinstance(self.files[name], Exception):
            raise self.files[name]
        return self.files[name]


def test_update_keeps_every_issue_once(tmp_path):
    a, b, w = link(T0), link(T0 + DAY), link(T0, 23645, "8Week")
    c = Client({a: zipped("x"), w: zipped("y"), "NASAJSC_ReadMe_23643_a.zip": b"", "NASAJSC_Ephemeris_23644_new.zip": b""})
    got = ea.update(c, tmp_path)
    assert got["new"] == ["23644_20261201T183040Z_01.zip", "23645_20261201T183040Z_01.zip"]
    assert got["unrecognised"] == ["NASAJSC_Ephemeris_23644_new.zip"]        # reported, not silently lost
    c = Client({b: zipped("z"), w: zipped("y")})                 # the first issue is no longer listed
    got = ea.update(c, tmp_path)
    assert got["new"] == ["23644_20261202T183040Z_01.zip"] and len(got["known"]) == 1 and c.asked == [b]
    assert [i.issued for i in ea.issues(tmp_path)] == [T0, T0 + DAY]
    assert len(ea.issues(tmp_path, je.FILE_8WEEK)) == 1


def test_update_stores_no_broken_download(tmp_path):
    c = Client({link(T0): zipped("x")[:120], link(T0 + DAY): b"not a zip", link(T0 + 2 * DAY): je.AccessError("HTTP 500")})
    got = ea.update(c, tmp_path)
    assert len(got["failed"]) == 3 and not list(tmp_path.glob("*.zip"))


def test_archive_is_ignored_by_git():
    ignore = (Path(ea.__file__).parents[1] / ".gitignore").read_text().split()
    assert "store/jsc/cache/" in ignore
    assert ea.ARCHIVE.parent == je.DEFAULT_CACHE and je.DEFAULT_CACHE.parts[-3:] == ("store", "jsc", "cache")


def test_reference_uses_the_newest_issue(archive):
    ref = ea.reference(archive, archive[0].issued, archive[-1].issued + DAY)
    assert ref.t.is_monotonic_increasing and ref.t.is_unique
    assert ref.ref_age_h.min() >= -2.5 and ref.ref_age_h.max() < 24
    for k in range(5):                                           # each file takes over where it starts
        assert abs((ref.t[ref.ref == k].iloc[0] - archive[k].issued) / pd.Timedelta("1h") - (0 if k == 0 else -2.5)) < 0.2


def test_drift_recovers_the_known_error(archive):
    E = ea.drift(archive)
    age = np.maximum(E.ref_age_h, 0) / 24
    np.testing.assert_allclose(E.along, 0.1 * (E.lead_d ** 2 - age ** 2), atol=2e-3)
    assert E.radial.abs().max() < 2e-3 and E.cross.abs().max() < 2e-3
    assert (E.burns == "none").all() and E.lead_d.max() > 4.5
    row = next(r for r in ea.summarise(E) if r["lead_from_d"] == 3)
    assert row["lead_to_d"] == 4 and row["issues"] == 2 and 0.8 < row["along"]["median"] < 1.6


def test_successive_and_reference_quality(archive):
    S = ea.successive(archive)
    np.testing.assert_allclose(S.along, 0.1 * (S.lead_d ** 2 - (S.lead_d - 1) ** 2), atol=2e-3)
    q = ea.reference_quality(archive)
    assert q["handovers"] == 4 and q["handovers_with_changed_burns"] == 0
    assert 24 <= q["age_h"][0] and q["age_h"][1] <= 30.1
    assert 0.1 < q["distance_km"]["median"] < 0.15               # 0.1 (1.125^2 - 0.125^2) = 0.125
    assert ea.reference_quality(archive[:1])["handovers"] == 0


def test_burn_class():
    def b(*rows):
        return pd.DataFrame([dict(t=T0 + pd.Timedelta(hours=h), dv_radial_ms=0.0, dv_along_ms=dv, dv_cross_ms=0.0) for h, dv in rows],
                            columns=["t", "dv_radial_ms", "dv_along_ms", "dv_cross_ms"])
    t = pd.Series([T0 + pd.Timedelta(hours=h) for h in (1, 11, 21)])
    assert list(ea.burn_class(t, T0, b((10, 1.0), (20, 1.0)), b((10.05, 1.02), (20, 0.5)))) == ["none", "as planned", "changed"]
    assert list(ea.burn_class(t, T0, b(), b((10, 1.0)))) == ["none", "changed", "changed"]
    assert list(ea.burn_class(t, T0, b((-5, 1.0)), b((-5, 2.0)))) == ["none"] * 3      # before the issue


def test_changed_reboost_is_kept_apart(tmp_path):
    """The second issue halves a burn that the first one planned."""
    from test_reboosts import T0 as start, listed, orbit
    for k, dv in ((0, 1.0), (1, 0.5)):
        s, x = orbit(40, [(108060, 120, (0, dv, 0))])
        m = (listed(s) | (s == 108060)) & (s >= k * 86400)
        issued = start + k * DAY + pd.Timedelta("2.5h")
        (tmp_path / f"23644_{issued:%Y%m%dT%H%M%S}Z_01.zip").write_bytes(
            zipped(oem(start + pd.to_timedelta(s[m], unit="s"), x[m])))
    iss = ea.issues(tmp_path)
    ref = ea.reference(iss, iss[0].issued, iss[1].issued + DAY)
    flown = ea.reference_burns(iss, ref)
    assert len(flown) == 1 and flown.dv_along_ms[0] == pytest.approx(0.5, abs=0.03)
    E = ea.drift(iss)
    tig = start + pd.Timedelta("108060s")
    assert set(E.burns[E.t < tig - pd.Timedelta("5min")]) == {"none"}
    assert set(E.burns[E.t > tig + pd.Timedelta("5min")]) == {"changed"}
    assert E.along[E.burns == "none"].abs().max() < 1e-3 < E.along[E.burns == "changed"].abs().max()


def test_report_has_no_states_or_times_of_burns(archive, tmp_path):
    (tmp_path / "23644_20261215T000000Z_01.zip").write_bytes(zipped("not an ephemeris"))
    out, bad = ea.report(tmp_path)
    assert out["issues"] == 5 and list(bad) == ["23644_20261215T000000Z_01.zip"]
    assert out["file_start_minus_issue_h"] == pytest.approx(-2.5, abs=0.1)
    assert out["last_issue_steps_s"] == {"240": pytest.approx(1200, abs=700)} and out["last_issue_events"] == {}
    assert len(json.dumps(out)) < 20000


# ---------------------------------------------------------------- scripts/iss_validation.py

@pytest.fixture(scope="module")
def iv():
    f = Path(ea.__file__).parents[1] / "scripts" / "iss_validation.py"
    spec = importlib.util.spec_from_file_location("iss_validation", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sets(truth):
    from observatory.unseen import fit_set_to_state
    start, x = truth
    jd0 = start.tz_localize(None).to_julian_date()
    rows = []
    for k in range(0, 26):
        l1, l2 = fit_set_to_state(x[k * 480, :3], x[k * 480, 3:], jd0 + k / 3, norad=25544, bstar=1.4e-4)
        ep = start.tz_localize(None) + pd.Timedelta(hours=8 * k)
        rows.append(dict(norad=25544, epoch=ep, created=ep + pd.Timedelta("1h"), TLE_LINE1=l1, TLE_LINE2=l2))
    return pd.DataFrame(rows)


def test_validation_end_to_end(iv, truth, sets, tmp_path):
    from observatory.blend import Blend
    start = truth[0]
    first = int(np.ceil((start + 2.2 * DAY - T0) / DAY))         # leave two days of element sets before it
    for k in range(first, first + 4):
        make_issue(tmp_path, truth, k, err=lambda d: 0.02 * d ** 2)
    iss = ea.issues(tmp_path)
    fcst = pd.DataFrame(columns=["issued", "valid", "kp_pred"])
    E = iv.errors(iss, sets, drivers(), fcst, None, Blend([0.5] * 9))
    assert set(E.method) == set(iv.METHODS) and E.issued.nunique() == 3
    n = E.groupby(["issued", "method"]).t.apply(list).unstack()
    assert all(n.loc[i, m] == n.loc[i, "nasa"] for i in n.index for m in iv.METHODS)       # equal times
    assert (E.burns == "none").all() and (E.kp == "persistence").all()
    d = E.assign(d=np.linalg.norm(E[ea.RTN], axis=1)).groupby("method").d.median()
    assert d["nasa"] < 0.2 and d["predictor_raw"] < 5 and d["sgp4"] < 60
    q = ea.reference_quality(iss)
    table, paired = iv.summary(E, q)
    assert {r["method"] for r in table} == set(iv.METHODS) and all(isinstance(r["resolved"], bool) for r in table)
    assert paired[0]["issues"] >= 2
    assert "not a measured orbit" in iv.statement(q) and "UNKNOWN" in iv.statement(ea.reference_quality(iss[:1]))
    assert "TLE_LINE1" not in E and not any(L in json.dumps(table) for L in sets.TLE_LINE1)


def test_only_public_information_is_used(iv, sets, truth):
    from observatory.blend import Blend
    now = truth[0].tz_localize(None) + pd.Timedelta("80.5h")     # the set of hour 80 is not public before hour 81
    t = pd.Series(now + pd.to_timedelta([1, 5], unit="h"))
    args = (now, t, drivers(), pd.DataFrame(columns=["issued", "valid", "kp_pred"]), None, Blend([0.5] * 9))
    pos, info = iv.predict(sets, *args)
    assert info["set_age_h"] == pytest.approx(8.5) and not info["burn_in_fit"]
    late = sets.copy()
    late.loc[late.created > now, ["TLE_LINE1", "TLE_LINE2"]] = "garbage"
    again, _ = iv.predict(late, *args)
    np.testing.assert_array_equal(pos["predictor"], again["predictor"])


def test_drivers_do_not_look_ahead(iv):
    drv = drivers()
    now = pd.Timestamp("2026-12-10 13:00")
    drv.three.loc[drv.three.index > now - pd.Timedelta("3h"), ["kp", "ap"]] = 9.0, 400.0
    d, source = iv.known_drivers(drv, now, pd.DataFrame(columns=["issued", "valid", "kp_pred"]))
    assert source == "persistence" and d.three.kp.max() == 2.0
    f = pd.DataFrame(dict(issued=pd.Timestamp("2026-12-10 12:30"), valid=pd.date_range("2026-12-10", periods=24, freq="3h"), kp_pred=4.0))
    d, source = iv.known_drivers(drv, now, f)
    assert source == "forecast" and d.three.kp.loc["2026-12-11"].eq(4.0).all()


def test_reboost_in_the_element_sets(iv, sets):
    now = sets.epoch.iloc[9]
    assert not iv.raised_before(sets.iloc[:10], now)
    s = sets.iloc[:10].copy()
    l2 = s.TLE_LINE2.iloc[9]
    s.loc[s.index[9], "TLE_LINE2"] = l2[:52] + f"{float(l2[52:63]) - 0.004:11.8f}" + l2[63:]        # about 1 km higher
    assert iv.raised_before(s, now)


def test_element_sets_are_requested_incrementally(iv, sets, tmp_path):
    asked = []

    class ST:
        def gp_history(self, ids, start, end, predicates):
            asked.append((ids, start))
            assert "CREATION_DATE" in predicates
            return sets
    f = tmp_path / "gp.parquet"
    a = iv.element_sets(sets.epoch.min() + pd.Timedelta("5D"), ST(), f)
    b = iv.element_sets(sets.epoch.min() + pd.Timedelta("5D"), ST(), f)
    assert len(a) == len(b) == len(sets)
    assert asked[1] == ([25544], f"{sets.epoch.max() - DAY:%Y-%m-%d}") and asked[0][1] < asked[1][1]
