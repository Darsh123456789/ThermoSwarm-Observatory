"""Tests of scripts/breakup_validation.py on synthetic break-ups. No network: a stub break-up model stands in
for observatory/breakup.py and a small in-memory server answers the Space-Track query paths."""
import gzip
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pytest
from sgp4 import exporter
from sgp4.api import WGS72, Satrec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import breakup_validation as B                                            # noqa: E402

EVENT = pd.Timestamp("2021-03-10 07:11:00")
JD = B.to_jd(EVENT)
TP = 2 * np.pi


# ---------------------------------------------------------------- stub break-up model
def make_sat(jd, a, e, i, raan, argp, ma, bstar=0.0, norad=99999):
    """Satrec whose SGP4 mean semi-major axis at epoch is a (sgp4init wants the Kozai mean motion)."""
    want = np.sqrt(B.MU / a ** 3) * 60
    n = want
    for _ in range(4):
        s = Satrec()
        s.sgp4init(WGS72, "i", norad, jd - 2433281.5, bstar, 0.0, 0.0, e, argp % TP, i, ma % TP, n, raan % TP)
        s.sgp4_tsince(0.0)
        n *= want / s.nm
    return s


def equinoctial(r, v):
    """a, e cos w, e sin w, i, RAAN, w + M (osculating)"""
    h = np.cross(r, v)
    inc, raan = np.arccos(h[2] / np.linalg.norm(h)), np.arctan2(h[0], -h[1])
    ev = np.cross(v, h) / B.MU - r / np.linalg.norm(r)
    p = np.array([np.cos(raan), np.sin(raan), 0])
    q = np.cross(h / np.linalg.norm(h), p)
    ex, ey, e = ev @ p, ev @ q, np.linalg.norm(ev)
    a = 1 / (2 / np.linalg.norm(r) - v @ v / B.MU)
    f = np.arctan2(r @ q, r @ p) - np.arctan2(ey, ex)
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(f / 2), np.sqrt(1 + e) * np.cos(f / 2))
    return np.array([a, ex, ey, inc, raan, np.arctan2(ey, ex) + E - e * np.sin(E)])


def sat_from_state(jd, r, v, bstar):
    """Mean elements reproducing the state: fixed-point iteration on the osculating-minus-mean difference."""
    target = equinoctial(r, v)
    x = target.copy()
    for _ in range(6):
        w = np.arctan2(x[2], x[1])
        s = make_sat(jd, x[0], np.hypot(x[1], x[2]), x[3], x[4], w, x[5] - w, bstar)
        _, rr, vv = s.sgp4_tsince(0.0)
        d = target - equinoctial(np.array(rr), np.array(vv))
        d[4:] = (d[4:] + np.pi) % TP - np.pi
        x += d
    return s


class Stub:
    """Signatures of observatory/breakup.py; `truth_scale` lets a test build a catalogue the model misses."""

    def __init__(self, n=25, sigma=0.05):
        self.n, self.sigma, self.calls = n, sigma, []

    def sbm_fragments(self, kind, parent_mass_kg, *, projectile_mass_kg, impact_speed_kms, parent_is_rocket_body,
                      lc_min_m, rng):
        self.calls.append((kind, projectile_mass_kg, impact_speed_kms, parent_is_rocket_body))
        lc, am = lc_min_m * rng.uniform(1, 5, self.n), 10 ** rng.normal(-1.7, 0.2, self.n)
        area = 0.5 * lc ** 2
        return pd.DataFrame(dict(lc_m=lc, am_m2kg=am, area_m2=area, mass_kg=area / am,
                                 dv_kms=self.sigma * np.sqrt(rng.chisquare(3, self.n))))

    def cloud_states(self, r_teme_km, v_teme_kms, fragments, rng):
        u = rng.normal(size=(len(fragments), 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        return np.tile(r_teme_km, (len(u), 1)), v_teme_kms + u * fragments.dv_kms.to_numpy()[:, None]

    def cloud_satrecs(self, epoch_utc, r, v, am_m2kg, cd=2.2):
        bstar = cd * np.asarray(am_m2kg) / 12.741621
        return [sat_from_state(B.to_jd(epoch_utc), *x) for x in zip(r, v, bstar)]


# ---------------------------------------------------------------- stub Space-Track
class Server:
    """Evaluates gp_history paths the way Space-Track documents them."""

    def __init__(self, rows):
        self.rows, self.paths, self.times = rows, [], []

    def query(self, path):
        self.paths.append(path)
        part = unquote(path).split("/")
        assert part[0] == "class" and part[1] in ("gp_history", "satcat") and len(part) % 2 == 0
        if part[1] == "satcat":                                               # one row per object, no element sets
            one = {r["NORAD_CAT_ID"]: dict(NORAD_CAT_ID=r["NORAD_CAT_ID"], INTLDES=r["OBJECT_ID"], OBJECT_TYPE=r["OBJECT_TYPE"]) for r in self.rows}
            q = dict(zip(part[2::2], part[3::2]))
            assert q["INTLDES"][0] == "^" and q["CURRENT"] == "Y"
            return [r for _, r in sorted(one.items(), key=lambda x: int(x[0])) if r["INTLDES"].startswith(q["INTLDES"][1:])]
        q = dict(zip(part[2::2], part[3::2]))
        rows = self.rows
        if "NORAD_CAT_ID" in q:
            ids = set(q["NORAD_CAT_ID"].split(","))
            rows = [r for r in rows if r["NORAD_CAT_ID"] in ids]
        if "OBJECT_ID" in q:
            assert q["OBJECT_ID"][0] == "^"
            rows = [r for r in rows if r["OBJECT_ID"].startswith(q["OBJECT_ID"][1:])]
        if "EPOCH" in q:
            if q["EPOCH"][0] == ">":
                rows = [r for r in rows if r["EPOCH"] > q["EPOCH"][1:]]
            else:
                a, b = q["EPOCH"].split("--")
                rows = [r for r in rows if a <= r["EPOCH"] <= b]
        rows = [{k: r[k] for k in q["predicates"].split(",")} for r in rows]
        if "distinct" in q:
            rows = [dict(t) for t in {tuple(r.items()) for r in rows}]
        key, _ = q["orderby"].split(" ")
        return sorted(rows, key=lambda r: r[key])[:int(q.get("limit", 10 ** 9))]

    def close(self):
        pass


def row(sat, norad, object_id, kind):
    l1, l2 = exporter.export_tle(sat)
    t = pd.Timestamp("1950-01-01") + pd.Timedelta(days=B.satrec_epoch(sat) - 2433282.5)
    return dict(NORAD_CAT_ID=str(norad), OBJECT_ID=object_id, OBJECT_TYPE=kind, EPOCH=t.isoformat(),
                TLE_LINE1=l1, TLE_LINE2=l2)


def resample(sat, tsince_min, norad):
    """Element set of the same object at a later epoch, as a tracking network would publish it."""
    sat.sgp4_tsince(tsince_min)
    a, e, i, om, w, m = sat.am * B.RE, sat.em, sat.im, sat.Om, sat.om, sat.mm
    return make_sat(B.satrec_epoch(sat) + tsince_min / 1440, a, e, i, om, w, m, sat.bstar, norad)


def world(truth_scale=1.0, n=120, seed=5, parent_ages=(3.2, 0.4)):
    """Rows of a launch: parent, a payload, the rocket stage, debris shed before the event, and n fragments drawn
    from the stub with dv x truth_scale. Each first appears 3 to 120 days later (only those still in orbit by
    then, as in reality) and gets up to four sets."""
    rng = np.random.default_rng(seed)
    parent = make_sat(JD - 5, B.RE + 808, 0.0012, np.radians(98.6), 1.0, 0.7, 2.0, 2e-5, 27453)
    rows = [row(resample(parent, (5 - d) * 1440, 27453), 27453, "2002-032A", "PAYLOAD") for d in parent_ages]
    other = make_sat(JD + 2, B.RE + 820, 0.001, np.radians(98.6), 1.1, 0, 0, 0, 27454)
    rows += [row(other, 27454, "2002-032B", "ROCKET BODY"), row(other, 27455, "2002-032C", "PAYLOAD")]
    rows += [row(resample(parent, k * 1440, 27460), 27460, "2002-032D", "DEBRIS") for k in (1, 9)]
    rows += [row(other, 50000, "2002-0321A", "DEBRIS")]                 # not a real id: must not match the prefix
    _, r, v = parent.sgp4_tsince(5 * 1440)
    m = Stub(3 * n)
    f = m.sbm_fragments("explosion", 1457, projectile_mass_kg=None, impact_speed_kms=None,
                        parent_is_rocket_body=False, lc_min_m=0.1, rng=rng)
    f["dv_kms"] *= truth_scale
    sats = m.cloud_satrecs(EVENT, *m.cloud_states(np.array(r), np.array(v), f, rng), f.am_m2kg.to_numpy())
    first = {}
    for s, lag in zip(sats, 3 + 117 * rng.random(3 * n) ** 2):
        k = len(first)
        if k == n or not np.isfinite(B.mean_elements(s, lag * 1440)[0]):
            continue
        first[60000 + k] = lag
        rows += [row(resample(s, (lag + d) * 1440, 60000 + k), 60000 + k, f"2002-032{chr(69 + k % 20)}X", "DEBRIS")
                 for d in (0, 0.5, 1.5, 30) if np.isfinite(B.mean_elements(s, (lag + d) * 1440)[0])]
    assert len(first) == n
    rng.shuffle(rows)
    return SimpleNamespace(rows=rows, first=first, parent=parent)


def events(**kw):
    e = dict(name="synthetic", parent_norad=27453, intl_designator_prefix="2002-032", event_utc=EVENT,
             kind="explosion", parent_mass_kg=1457.0, source_url="https://example.org")
    return pd.DataFrame([{**e, **kw}])


@pytest.fixture(scope="module")
def nominal(tmp_path_factory):
    out, w = tmp_path_factory.mktemp("out"), world()
    doc, df = B.run(events(), Server(w.rows), Stub(), out, n_clouds=12)
    return SimpleNamespace(out=out, w=w, doc=doc, df=df, m=doc["events"]["synthetic"]["metrics"])


# ---------------------------------------------------------------- events table
def test_events_table():
    ev = B.load_events()
    assert len(ev) >= 6 and ev.source_url.str.contains("orbitaldebris.jsc.nasa.gov").all()
    assert ev.intl_designator_prefix.str.fullmatch(r"\d{4}-\d{3}").all()
    assert (ev.event_utc.dt.year >= ev.intl_designator_prefix.str[:4].astype(int)).all()
    assert set(ev[ev.kind == "collision"].parent_norad) <= set(B.PROJECTILE)


# ---------------------------------------------------------------- Space-Track access
def test_cache_logs_in_once_and_keeps_request_times(tmp_path):
    w, made = world(n=3), []

    def factory():
        made.append(Server(w.rows))
        return made[-1]
    path = B.roster_path("2002-032")
    a = B.CachedSpaceTrack(tmp_path, factory).query(path)
    b = B.CachedSpaceTrack(tmp_path, factory)
    assert b.query(path) == a and len(made) == 1                          # second time: no login, no request
    b.query(B.parent_path(27453, EVENT))
    assert len(made) == 2 and len(made[1].times) == 2                     # earlier login remembered + this one
    assert (tmp_path / ".gitignore").read_text() == "*\n"
    assert "store/breakup/cache/" in (ROOT / ".gitignore").read_text()


def test_credentials_only_from_environment_and_never_stored(tmp_path, monkeypatch, capsys):
    import observatory.spacetrack as S
    sent = []

    class Session:
        def post(self, url, data, timeout):
            sent.append(data)
            return SimpleNamespace(raise_for_status=lambda: None)

        def get(self, url, timeout):
            return SimpleNamespace(status_code=200, text="", json=lambda: [{"NORAD_CAT_ID": "1"}])
    monkeypatch.setattr(S.requests, "Session", Session)
    monkeypatch.delenv("SPACETRACK_USER", raising=False)
    with pytest.raises(SystemExit, match="SPACETRACK_USER"):
        B.CachedSpaceTrack(tmp_path).query("class/gp_history/x/1")
    monkeypatch.setenv("SPACETRACK_USER", "user-canary")
    monkeypatch.setenv("SPACETRACK_PASS", "pass-canary")
    B.CachedSpaceTrack(tmp_path).query("class/gp_history/x/1")
    assert sent == [{"identity": "user-canary", "password": "pass-canary"}]
    text = "".join(gzip.open(f, "rt").read() if f.suffix == ".gz" else f.read_text()
                   for f in tmp_path.iterdir()) + "".join(capsys.readouterr())
    assert "canary" not in text and "canary" not in Path(B.__file__).read_text()


@pytest.mark.parametrize("limit", [7, 40, 5000])
def test_paging_finds_the_true_first_set_of_every_object(limit):
    w = world(n=60)
    srv = Server(w.rows)
    got = B.first_element_sets(srv, sorted(w.first), chunk=25, limit=limit)
    assert set(got) == set(w.first)
    for i, r in got.items():
        assert r["EPOCH"] == min(x["EPOCH"] for x in w.rows if x["NORAD_CAT_ID"] == str(i))
    if limit == 5000:
        assert len(srv.paths) == 3


def test_only_debris_first_seen_after_the_event_counts():
    w = world(n=10)
    df, book = B.catalogued_fragments(Server(w.rows), "2002-032", 27453, EVENT)
    assert set(df.norad) == set(w.first)
    assert np.allclose(df.set_index("norad").lag_days.sort_index(), pd.Series(w.first).sort_index(), atol=1e-6)
    assert book == dict(n_other_objects_of_launch=2, n_debris_before_event=1, n_debris_without_element_set=0,
                        n_first_set_unusable=0)


def test_parent_set_is_the_last_before_the_event():
    p = B.parent_set(Server(world(n=1, parent_ages=(3.2, 0.4, -0.2)).rows), 27453, EVENT)
    assert p["source"] == "last_before_event" and p["age_days"] == pytest.approx(0.4, abs=1e-6)


# ---------------------------------------------------------------- orbital elements
def test_interpolated_cloud_equals_direct_sgp4():
    """Over 5 years (RAAN turns five times) including satellites that re-enter on the way."""
    sats = [make_sat(JD, B.RE + h, e, np.radians(i), 1.0, 0.5, 0.1, b) for h, e, i, b in
            [(800, .001, 98.6, 1e-5), (900, .02, 74, 5e-5), (600, .01, 86.4, 1e-4), (420, .001, 97, 1e-3)]]
    lags = np.sort(np.random.default_rng(0).uniform(1, 1800, 300))
    cl = B.Cloud(sats, range(4), JD, lags, 0.3)
    for lag in lags[::7]:
        x, mem = cl.at(lag)
        for row_, k in zip(x, mem):
            d = row_ - B.features(*B.mean_elements(sats[k], lag * 1440), lag, 0.3)
            d[4] = (d[4] + 180) % 360 - 180
            assert np.all(np.abs(d) < B.NOISE), (lag, k, d)
    assert 3 not in cl.at(lags[-1])[1] and 0 in cl.at(lags[-1])[1]


def test_drift_corrected_raan_stays_put():
    s = make_sat(JD, B.RE + 780, 0.001, np.radians(74), 2.0, 0.3, 0.2)
    for lag in (0, 10, 100):
        x = B.features(*B.mean_elements(s, lag * 1440), lag, 2.0)
        assert abs(x[4]) < 0.01 * lag + 1e-9                              # raw drift: about 2 deg/day
    assert x[0] == pytest.approx(100.3, abs=0.3) and x[1] - x[2] == pytest.approx(2 * 0.001 * (B.RE + 780), abs=0.01)


# ---------------------------------------------------------------- scoring
def test_true_model_is_calibrated_and_wins(nominal):
    m = nominal.m
    assert 0.88 <= m["sbm"]["fraction_inside95"] <= 1.0
    assert 0.88 <= m["sbm"]["fraction_covered"] <= 1.0
    assert m["sbm"]["ks_pit"]["p"] > 0.01
    assert m["best_by_nlpd"] == "sbm"
    assert m["dv_x0.5"]["fraction_inside95"] < m["sbm"]["fraction_inside95"] - 0.15
    assert m["dv_x2"]["fraction_inside95"] >= m["sbm"]["fraction_inside95"]        # wider always covers more ...
    assert m["dv_x2"]["nlpd_mean"] > m["sbm"]["nlpd_mean"] + 0.5                   # ... and is still worse
    assert m["parent_only"]["fraction_inside95"] < 0.1 and m["parent_only"]["nlpd_mean"] > 100
    assert m["sbm"]["ks_period"]["d"] < min(m[v]["ks_period"]["d"] for v in ("dv_x0.5", "dv_x2", "parent_only"))


@pytest.mark.parametrize("scale,best", [(0.5, "dv_x0.5"), (2.0, "dv_x2")])
def test_wrong_delta_v_is_detected(tmp_path, scale, best):
    doc, _ = B.run(events(), Server(world(scale).rows), Stub(), tmp_path, n_clouds=8)
    m = doc["events"]["synthetic"]["metrics"]
    assert m["best_by_nlpd"] == best and m["sbm"]["ks_pit"]["p"] < 0.01
    if scale == 2:
        assert m["sbm"]["fraction_inside95"] < 0.8


def test_cloud_that_has_re_entered_is_a_miss():
    s = B.score_one(np.zeros(5), np.zeros((3, 5)), np.random.default_rng(0))
    assert not s["inside95"] and not s["covered"] and np.isnan(s["maha"])


def test_local_coverage_sees_the_hole_the_ellipsoid_misses():
    rng = np.random.default_rng(1)
    ring = np.tile([100, 800, 780, 98, 0.0], (3000, 1)) + rng.normal(0, 0.3, (3000, 5)) * [.1, 1, 1, .1, .1]
    t = rng.uniform(0, TP, 3000)
    ring[:, 1] += 200 * np.cos(t)
    ring[:, 2] += 200 * np.sin(t)
    s = B.score_one(np.array([100, 800, 780, 98, 0.0]), ring, rng)
    assert s["inside95"] and not s["covered"]


# ---------------------------------------------------------------- model interface, pooling, outputs
def test_model_receives_collision_and_rocket_body_arguments(tmp_path):
    rows = world(n=8).rows
    for r in rows:
        r["NORAD_CAT_ID"] = {"27453": "22675"}.get(r["NORAD_CAT_ID"], r["NORAD_CAT_ID"])
        if r["NORAD_CAT_ID"] == "22675":
            r["OBJECT_TYPE"] = "ROCKET BODY"
    m = Stub()
    B.run(events(parent_norad=22675, kind="collision"), Server(rows), m, tmp_path, n_clouds=2)
    assert set(m.calls) == {("collision", 560.0, 11.6, True)}


def test_fragments_without_an_element_set_are_left_out(tmp_path):
    class Hyperbolic(Stub):
        def cloud_satrecs(self, *a, **kw):
            sats = super().cloud_satrecs(*a, **kw)
            return [None, *sats[1:]] if len(sats) > 1 else sats
    doc, df = B.run(events(), Server(world(n=8).rows), Hyperbolic(), tmp_path, n_clouds=2)
    assert len(df) == 8 and doc["events"]["synthetic"]["n_simulated_per_cloud"] == 24


def test_backpropagated_parent_is_flagged_and_left_out_of_the_main_pool(tmp_path):
    a, b = world(n=30), world(n=30, seed=6, parent_ages=(-0.3, -1.0))
    for r in b.rows:
        r["NORAD_CAT_ID"] = str(int(r["NORAD_CAT_ID"]) + 1000)
        r["OBJECT_ID"] = r["OBJECT_ID"].replace("2002-032", "2003-001")
    ev = pd.concat([events(), events(name="no set before", parent_norad=28453, intl_designator_prefix="2003-001"),
                    events(name="unknown", parent_norad=1, intl_designator_prefix="1999-999")])
    doc, df = B.run(ev, Server(a.rows + b.rows), Stub(), tmp_path, n_clouds=3)
    assert doc["events"]["no set before"]["parent_set"] == "first_after_event_backpropagated"
    assert doc["pooled"]["events"] == ["synthetic"] and doc["pooled"]["sbm"]["n"] == 30
    assert doc["pooled_including_backpropagated_parents"]["sbm"]["n"] == 60 == len(df)
    assert list(doc["not_scored"]) == ["unknown"]


def test_outputs_hold_derived_numbers_only(nominal):
    text = (nominal.out / "breakup_validation.json").read_text()
    doc = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-standard JSON {c}"))
    df = pd.read_parquet(nominal.out / "fragments_scored.parquet")
    assert len(df) == 120 == doc["events"]["synthetic"]["n_catalogued"]
    assert sum(b["sbm"]["n"] for b in doc["events"]["synthetic"]["by_lag"].values()) == 120
    assert abs(doc["events"]["synthetic"]["zero_dv_roundtrip"]["period_min"]) < 1e-3
    lines = {x for r in nominal.w.rows for x in (r["TLE_LINE1"], r["TLE_LINE2"])}
    blob = text + df.to_csv()
    assert not any(x in blob for x in lines) and not B.TLE_RE.search(text)
    assert not [c for c in df.columns if re.search("tle|bstar|mean_anom|argp|epoch", c, re.I)]
    with pytest.raises(RuntimeError, match="raw element sets"):
        B.check_derived_only(text, df.assign(x=sorted(lines)[0]))


def test_same_seed_same_result(tmp_path):
    rows = world(n=20).rows
    a = B.run(events(), Server(rows), Stub(), tmp_path, n_clouds=2, seed=1)[1]
    b = B.run(events(), Server(rows), Stub(), tmp_path, n_clouds=2, seed=1)[1]
    c = B.run(events(), Server(rows), Stub(), tmp_path, n_clouds=2, seed=2)[1]
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a.sbm_maha, c.sbm_maha)


def test_print_queries_needs_no_network_or_credentials(capsys, monkeypatch):
    monkeypatch.delenv("SPACETRACK_USER", raising=False)
    B.main(["--print-queries", "--events", "NOAA-17"])
    out = capsys.readouterr().out
    assert "class/gp_history/NORAD_CAT_ID/27453/EPOCH/2021-02-08--2021-03-20/" in out
    assert "class/satcat/INTLDES/%5E2002-032/" in out and "identity" not in out
