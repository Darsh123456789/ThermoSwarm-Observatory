"""observatory/breakup_detect.py and its two scripts on synthetic catalogues. Offline, fixed seeds."""
import json
import sys
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pytest
from sgp4.api import Satrec

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import breakup_detect_events as E                                         # noqa: E402
import breakup_detect_study as S                                          # noqa: E402
from observatory import breakup_detect as D                               # noqa: E402


@pytest.fixture(scope="module")
def pop():
    return S.parametric_population(np.random.default_rng(0), n=600)


def one(pop, seed, n=20, delay=3, **kw):
    new, hist, truth = S.breakup_event(pop, n, delay, np.random.default_rng(seed), **kw)
    return new, hist, truth, D.detect(new, hist)


# ---------------------------------------------------------------- pinch point
def test_time_and_place_of_a_break_up(pop):
    new, hist, truth, found = one(pop, 1)
    d = found[0]
    assert d.alarm and d.t_lo <= D.to_time(truth["jd"]) <= d.t_hi
    assert abs(d.jd - truth["jd"]) * 86400 < 30
    assert abs(d.place["alt_km"] - D.geodetic(truth["r"], truth["jd"])[2]) < 5
    assert set(d.members) <= set(range(20)) and len(d.members) >= 15                  # the decoys are not members
    assert sum(w[2] for w in d.windows) == pytest.approx(1)


def test_interval_covers_the_truth_and_widens_with_fewer_fragments(pop):
    cover, width = [], {5: [], 40: []}
    for seed in range(6):
        for n in width:
            _, _, truth, found = one(pop, 100 + seed, n=n, delay=1)
            if found:
                cover.append(found[0].t_lo <= D.to_time(truth["jd"]) <= found[0].t_hi)
                width[n].append((found[0].t_hi - found[0].t_lo).total_seconds())
    assert len(cover) >= 10 and np.mean(cover) >= 0.8
    assert np.median(width[5]) > np.median(width[40])


def test_likelihood_agrees_with_direct_evaluation(pop):
    """The resampled likelihood with every object once equals the plain one; doubling an object counts it twice."""
    new, _, truth = S.breakup_event(pop, 8, 2, np.random.default_rng(3), n_decoys=2)
    p = D.Pinch(new, D.SetErrors(new, 2.0), truth["jd"] + np.array([-60, 0, 5, 60]) / 86400, n_iter=30)
    assert np.allclose(p.resampled(np.ones((1, 10)))[0], p.L, atol=0.02 * np.abs(p.L).max())
    m = np.ones((1, 10))
    m[0, 0] = 2
    q = D.Pinch([new[0], *new], D.SetErrors([new[0], *new], 2.0), p.jd, n_iter=30)
    assert np.allclose(p.resampled(m)[0][1:3], q.L[1:3], atol=1.5)


def test_an_object_catalogued_before_the_event_cannot_be_a_fragment(pop):
    new, _, truth = S.breakup_event(pop, 8, 2, np.random.default_rng(3), n_decoys=0)
    early = S.at_epoch(new[0], truth["jd"] - 0.01)
    p = D.Pinch([early, *new[1:]], D.SetErrors([early, *new[1:]], 2.0), np.array([truth["jd"]]))
    assert p.w[0, 0] < 1e-6 and np.isfinite(p.resampled(np.ones((3, 8)))).all()


def test_plane_linking_equals_dbscan():
    from sklearn.cluster import DBSCAN
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = np.concatenate([rng.normal(c, 0.01, (rng.integers(1, 40), 3)) for c in rng.uniform(0, 0.3, (6, 3))])
        a, b = D._link(x, 0.012), DBSCAN(eps=0.012, min_samples=3).fit(x)
        core = b.core_sample_indices_                       # edge objects between two groups may go to either
        assert ((a < 0) == (b.labels_ < 0)).all()
        assert len({*zip(a[core], b.labels_[core])}) == len({*a[core]}) == len({*b.labels_[core]})


def test_geodetic_against_astropy_free_reference():
    # at J2000.0 the sidereal angle is 280.46062 deg; a point on the equator at that right ascension is on Greenwich
    a = np.radians(280.46062)
    lat, lon, alt = D.geodetic(np.array([np.cos(a), np.sin(a), 0]) * 7000, 2451545.0)
    assert abs(lat) < 1e-9 and abs(lon) < 1e-3 and alt == pytest.approx(7000 - 6378.137, abs=1e-6)
    assert D.geodetic(np.array([0, 0, 7000.0]), 2451545.0)[2] == pytest.approx(7000 - 6356.752, abs=1e-2)
    assert D.to_time(D.to_jd("2021-11-15T02:50:00Z")) == pd.Timestamp("2021-11-15 02:50")


# ---------------------------------------------------------------- parents
def test_parent_is_named_and_a_missing_one_is_not_replaced(pop):
    _, _, truth, found = one(pop, 5, absent=False)
    p = found[0].parents
    assert p.norad[0] == truth["parent"] and p.probability[0] > 0.95 and found[0].p_not_in_catalogue < 0.05
    assert p.probability.sum() + found[0].p_not_in_catalogue == pytest.approx(1)
    _, _, _, found = one(pop, 5, absent=True)
    assert found[0].p_not_in_catalogue > 0.9


def test_calibration_recovers_known_constants():
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(800):
        s = rng.normal(0, 4, 5)
        p, p0 = D.parent_probabilities(s, 0.6, 2.0)
        k = rng.choice(6, p=np.r_[p, p0])
        cases.append((s, None if k == 5 else int(k)))
    slope, none = D.calibrate_parents(cases)
    assert slope == pytest.approx(0.6, abs=0.1) and none == pytest.approx(2.0, abs=0.4)


def test_manoeuvring_parent_gets_a_larger_error():
    rng = np.random.default_rng(2)
    base = S.make_sat(S.JD0, S.RE + 600, 0.001, 1.7, 1.0, 1.0, 1.0, 1e-4)
    quiet = [S.at_epoch(base, S.JD0 + k * 0.7) for k in range(8)]
    burns = [S.make_sat(D.epoch_of(s), s.a * S.RE + rng.normal(0, 1), s.ecco, s.inclo, s.nodeo, s.argpo, s.mo, 1e-4) for s in quiet]
    h = pd.DataFrame(dict(ep=[D.epoch_of(s) for s in quiet], k=range(8)))
    assert D._own_error(quiet, h) == 1.0 and D._own_error(burns, h) > 3


# ---------------------------------------------------------------- type and delta-v
@pytest.mark.parametrize("kind", ["explosion", "collision"])
def test_type_and_delta_v_spread(pop, kind):
    _, _, truth, found = one(pop, 21, n=50, delay=1, kind=kind, absent=False, dv_scale=1.0)
    d = found[0]
    assert max(d.p_type, key=d.p_type.get) == kind
    assert d.dv["median_ms"] == pytest.approx(truth["dv_median"], rel=0.25)


def test_bunched_velocities_are_told_from_a_break_up():
    rng = np.random.default_rng(0)
    cloud = rng.normal(0, 0.05, (30, 3))
    stages = np.repeat(rng.normal(0, 0.05, (3, 3)), 10, axis=0) + rng.normal(0, 0.001, (30, 3))
    a = D.separate_groups(cloud, rng)
    b = D.separate_groups(stages, rng)
    assert a[0] < D.BUNCHED < b[0] and np.median(b[1]) < 0.005
    assert D.separate_groups(rng.normal(0, 0.03, (1500, 3)), rng)[0] < D.BUNCHED          # density alone is not bunching


# ---------------------------------------------------------------- false alarms
@pytest.mark.parametrize("kind", S.LAUNCHES)
def test_no_alarm_on_ordinary_launches(pop, kind):
    alarms = [d.alarm for seed in range(3) for d in D.detect(S.launch_event(kind, 20, 3, np.random.default_rng(seed), pop=pop))]
    assert not any(alarms)


def test_too_few_objects_give_nothing(pop):
    assert D.detect([]) == [] and D.detect(S.decoys(pop, np.random.default_rng(0), S.JD0, 3, 3)) == []


# ---------------------------------------------------------------- generator
def test_noise_has_the_intended_size(pop):
    """Backward error of the synthetic element sets against the error model they are drawn from."""
    rng, z = np.random.default_rng(0), []
    sat = S.make_sat(S.JD0, S.RE + 800, 0.002, 1.7, 1.0, 1.0, 1.0, 1e-4)
    sd = np.sqrt(D.SetErrors([sat], 2.0).variance(S.JD0 - 5, 0.0)[0, 0])
    r0, v0, _ = D.states([sat], S.JD0 - 5)
    ax = D._axes(r0[0, 0], v0[0, 0])
    for _ in range(300):
        r, _, _ = D.states([S.as_sat(S.noisy(sat, rng, 2.0, 5.0))], S.JD0 - 5)
        z.append(ax @ (r[0, 0] - r0[0, 0]) / sd)
    q = np.quantile(np.abs(z), 0.9, axis=0) / 1.645
    assert np.all(q > 0.5) and np.all(q < 2.0)


# ---------------------------------------------------------------- the real-event script
class Server:
    """gp_history paths evaluated on rows in memory."""

    def __init__(self, rows):
        self.rows, self.paths = rows, []

    @staticmethod
    def _match(have, want):
        have = str(have)
        num = have.replace(".", "", 1).isdigit()

        def conv(x):
            return float(x) if num else x
        if want[0] in "<>":
            return conv(have) < conv(want[1:]) if want[0] == "<" else conv(have) > conv(want[1:])
        if "--" in want:
            a, b = want.split("--")
            return conv(a) <= conv(have) <= conv(b)
        return have in want.split(",")

    def query(self, path):
        self.paths.append(path)
        part = unquote(path).split("/")
        assert part[:2] == ["class", "gp_history"] and len(part) % 2 == 0
        q = dict(zip(part[2::2], part[3::2]))
        rows = [r for r in self.rows if all(self._match(r[k], v) for k, v in q.items() if k.isupper())]
        rows = [{k: r[k] for k in q["predicates"].split(",")} for r in rows]
        if "distinct" in q:
            rows = [dict(t) for t in {tuple(r.items()) for r in rows}]
        key, way = q["orderby"].split(" ")
        rows.sort(key=lambda r: (float(r[key]) if key == "NORAD_CAT_ID" else r[key]), reverse=way == "desc")
        return rows[:int(q.get("limit", 10 ** 9))]


def gp_row(norad, l1, l2, object_id, kind, delay_h=6):
    s = Satrec.twoline2rv(l1, l2)
    t, a = D.to_time(D.epoch_of(s)), s.a * S.RE
    return dict(NORAD_CAT_ID=str(norad), OBJECT_ID=object_id, OBJECT_TYPE=kind, EPOCH=t.isoformat(),
                CREATION_DATE=(t + pd.Timedelta(hours=delay_h)).isoformat(), TLE_LINE1=l1, TLE_LINE2=l2,
                INCLINATION=np.degrees(s.inclo), RA_OF_ASC_NODE=np.degrees(s.nodeo),
                PERIAPSIS=a * (1 - s.ecco) - S.RE, APOAPSIS=a * (1 + s.ecco) - S.RE)


@pytest.fixture(scope="module")
def archive(pop):
    """A break-up whose fragments are published 1 to 9 days later, a launch of 12 satellites, and the catalogue."""
    from sgp4 import exporter
    rng, truth = np.random.default_rng(11), dict(alt=0)
    while truth["alt"] < 750:                                  # high enough for every fragment to last ten days
        new, hist, truth = S.breakup_event(pop, 24, 9, rng, kind="explosion", absent=False, dv_scale=1.0, n_decoys=0)
        fr = [S.at_epoch(s, truth["jd"] + d) for s, d in zip(new, np.linspace(1, 9, 24))]
        truth["alt"] *= all(s is not None for s in fr)
    t0 = truth["jd"]
    rows = [gp_row(n, a, b, f"1999-{n % 900:03d}A", "PAYLOAD") for n, a, b in hist.itertuples(index=False)]
    rows.append(gp_row(60000, *exporter.export_tle(S.make_sat(t0 - 35.3, 7200, .001, 1, 1, 1, 1, 0)), "2026-001A", "PAYLOAD"))
    rows += [gp_row(60100 + k, *exporter.export_tle(s), "2000-055" + chr(66 + k), "DEBRIS") for k, s in enumerate(fr)]
    sats = S.launch_event("springs", 12, 2, rng)
    rows += [gp_row(60200 + k, *exporter.export_tle(s), "2026-300" + chr(65 + k), "PAYLOAD") for k, s in enumerate(sats)]
    ev = pd.DataFrame([dict(name="test", parent_norad=truth["parent"], intl_designator_prefix="2000-055", event_utc=D.to_time(t0),
                            kind="explosion", parent_mass_kg=1000.0, source_url="https://example.org")])
    return rows, ev, truth


def test_event_script_uses_only_what_was_public(archive, tmp_path):
    rows, ev, truth = archive
    doc = E.run(ev, Server(rows), (3, 10), tmp_path / "x.json")
    a, b = doc["events"]["test"]["after_days"]
    assert a["fragments_public"] in (5, 6) and b["fragments_public"] == 24
    assert b["detected"] and b["ordinary_launches"] == ["2026-300"] and doc["alarms_on_ordinary_launches"] == []
    hit = next(d for d in b["detections"] if d["is_event"])
    assert abs(hit["time_error_min"]) < 1 and hit["interval_covers"]
    assert hit["parent_rank"] == 1 and hit["parent_probability"] > 0.9
    # sets published after the cut-off change nothing
    late = [dict(r, CREATION_DATE=(pd.Timestamp(r["CREATION_DATE"]) + pd.Timedelta(days=20)).isoformat())
            if r["NORAD_CAT_ID"] == "60100" else r for r in rows]
    assert E.run(ev, Server(late), (3,), tmp_path / "y.json")["events"]["test"]["after_days"][0]["fragments_public"] == a["fragments_public"] - 1
    text = (tmp_path / "x.json").read_text()
    assert not any(r["TLE_LINE1"] in text or r["TLE_LINE2"] in text for r in rows)


def test_event_script_does_not_use_the_answer(archive, tmp_path):
    """With every designator and type blanked and the parent unknown, the detections are the same."""
    rows, ev, _ = archive
    a = E.run(ev, Server(rows), (10,), tmp_path / "a.json")["events"]["test"]["after_days"][0]["detections"]
    blank = [dict(r, OBJECT_ID="", OBJECT_TYPE="") for r in rows]
    b = E.run(ev.assign(parent_norad=1), Server(blank), (10,), tmp_path / "b.json")["events"]["test"]["after_days"][0]["detections"]
    keys = ("t_utc", "t_lo", "t_hi", "members", "alarm", "type_probability", "parents", "dv")
    assert [[d[k] for k in keys] for d in a] == [[d[k] for k in keys] for d in b] and a


def test_events_are_saved_one_by_one_and_added_to(archive, tmp_path):
    rows, ev, _ = archive
    out = tmp_path / "x.json"
    bad = ev.assign(name="no data", event_utc=pd.Timestamp("1990-01-01"))
    doc = E.run(pd.concat([ev, bad]), Server(rows), (10,), out)
    assert list(doc["events"]) == ["test"] and list(doc["not_run"]) == ["no data"]
    doc = E.run(ev.assign(name="again"), Server(rows), (10,), out)
    assert list(doc["events"]) == ["test", "again"] and doc["summary"]["10"]["events"] == 2 and doc["ordinary_launches"] == 1
    assert list(E.run(ev, Server(rows), (10,), out, fresh=True)["events"]) == ["test"]


def test_failure_gives_an_error_code(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "OUT", tmp_path / "x.json")
    monkeypatch.setattr(E.V, "CachedSpaceTrack", lambda path: type("Empty", (Server,), {"close": lambda self: None})([]))
    monkeypatch.setattr(E.run, "__defaults__", (E.DAYS, tmp_path / "x.json", False))
    with pytest.raises(SystemExit, match="NOAA-17"):
        E.main(["--events", "NOAA-17"])


def test_six_digit_catalogue_numbers():
    def srv(numbers):
        return Server([dict(NORAD_CAT_ID=str(n), EPOCH=e) for n, e in numbers])
    d = pd.Timestamp
    assert E.new_number_spans(srv([(47500, "2021-02-02T10:00:00")]), d("2021-02-03"), d("2021-04-10")) == [(47501, 79999)]
    late = [(69990, "2026-07-22T10:00:00"), (100200, "2026-07-22T11:00:00"), (270001, "2026-07-22T11:00:00")]
    assert E.new_number_spans(srv(late), d("2026-07-23"), d("2026-09-27")) == [(100201, 199999)]
    assert E.new_number_spans(srv([(69500, "2026-05-19T10:00:00")]), d("2026-05-20"), d("2026-07-20")) == [(69501, 79999), (100000, 199999)]


def test_events_without_a_mass_are_only_for_the_detector():
    a, b = E.V.load_events(), E.load_events()
    extra = b[~b.name.isin(a.name)]
    assert len(extra) == 2 and extra.parent_mass_kg.isna().all() and not b.parent_norad.duplicated().any()


def test_candidate_query_wraps_the_node():
    p = dict(t=pd.Timestamp("2021-03-10"), alt_km=800.0, inc_deg=98.6, node_deg=3.0, node_rate_deg_day=1.0)
    q = [unquote(x) for x in E.candidate_paths(p)]
    assert "RA_OF_ASC_NODE/352.0--360.0" in q[0] and "RA_OF_ASC_NODE/0.0--14.0" in q[1]
    assert len(E.candidate_paths(dict(p, node_deg=100.0))) == 1


def test_reloaded_archive_dates_are_not_trusted():
    d = pd.DataFrame(dict(epoch=pd.to_datetime(["2009-02-12"] * 3), created=pd.to_datetime(["2012-05-01"] * 3)))
    when, assumed = E.published(d)
    assert assumed and (when == pd.Timestamp("2009-02-13")).all()


# ---------------------------------------------------------------- the study script
def test_study_runs_and_writes_strict_json(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "NS", (10,))
    monkeypatch.setattr(S, "DELAYS", (3,))
    monkeypatch.setattr(S, "LAUNCHES", ("springs",))
    small = S.parametric_population(np.random.default_rng(0), n=300)
    monkeypatch.setattr(S, "parametric_population", lambda rng, n=0: small)
    S.main(["--trials", "2", "--jobs", "1", "--out", str(tmp_path / "s.json")])
    doc = json.loads((tmp_path / "s.json").read_text(), parse_constant=lambda c: pytest.fail(c))
    assert len(doc["cells"]) == 2 and doc["launches"][0]["false_alarm"]["n"] == 6
    assert set(doc["fitted"]) == {"PARENT_SLOPE", "PARENT_NONE"}
