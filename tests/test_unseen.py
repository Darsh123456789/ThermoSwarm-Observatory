"""Tests for unseen-object inference: impulse reconstruction, impactor planes, releases, proximity."""
import numpy as np
import pandas as pd

from observatory import config as C
from observatory.unseen import (MU, _prop, _sat, classify_activity, cluster_impactors, docking_candidates,
                                elements, fit_set_to_state, gauss_dv, impactor_fan_from, impulse,
                                release_candidates, summarise_fan)

JD0 = 2461000.5


def circ(alt, inc, raan, u):
    a = C.RE_KM + alt
    inc, raan, u = np.radians([inc, raan, u])
    node = np.array([np.cos(raan), np.sin(raan), 0])
    h = np.array([np.sin(raan) * np.sin(inc), -np.cos(raan) * np.sin(inc), np.cos(inc)])
    perp = np.cross(h, node)
    return a * (np.cos(u) * node + np.sin(u) * perp), np.sqrt(MU / a) * (-np.sin(u) * node + np.cos(u) * perp)


def state(lines, jd):
    r, v = _prop(_sat(*lines), jd)
    return r[0], v[0]


def row(norad, lines, typ="PAYLOAD", intl="", name=""):
    s = _sat(*lines)
    a = (MU / (s.no_kozai / 60) ** 2) ** (1 / 3)
    return dict(norad=norad, l1=lines[0], l2=lines[1], jd=s.jdsatepoch + s.jdsatepochF, type=typ, intl=intl,
                name=name or str(norad), incl=np.degrees(s.inclo), perigee_km=a * (1 - s.ecco) - C.RE_KM,
                apogee_km=a * (1 + s.ecco) - C.RE_KM, rcs="")


def test_fit_set_reproduces_state():
    r, v = circ(600, 53, 40, 10)
    l = fit_set_to_state(r, v, JD0)
    rr, vv = state(l, JD0)
    assert np.linalg.norm(rr - r) < 0.05 and np.linalg.norm(vv - v) < 5e-5   # TLE text precision


def test_gauss_dv_recovers_kick_independent_of_phase():
    r, v = circ(700, 98, 10, 70)
    R = r / np.linalg.norm(r); N = np.cross(r, v); N /= np.linalg.norm(N); T = np.cross(N, R)
    kick = np.array([0.0002, -0.0005, 0.0003])                     # km/s R, T, N
    g = gauss_dv(r, v, r, v + kick[0] * R + kick[1] * T + kick[2] * N)
    assert np.allclose(g, kick, atol=2e-6)


def test_impulse_and_impactor_plane_noise_free():
    r0, v0 = circ(780, 60, 200, 0)
    pre = fit_set_to_state(r0, v0, JD0)
    te = JD0 + 0.6
    r, v = state(pre, te)
    # impactor: circular, in a plane at inclination 98 through the same point
    h_imp = np.cross(r, v)
    imp_v = np.linalg.norm(v) * np.cross(np.array([0, 0, 1.0]), r / np.linalg.norm(r))
    imp_v = imp_v / np.linalg.norm(imp_v) * np.linalg.norm(v)
    imp_v = np.cos(np.radians(70)) * imp_v + np.sin(np.radians(70)) * np.linalg.norm(v) * np.cross(r / np.linalg.norm(r), imp_v / np.linalg.norm(imp_v))
    dv = (imp_v - v) / np.linalg.norm(imp_v - v) * 2e-3              # 2 m/s
    post_exact = fit_set_to_state(r, v + dv, te)
    t1 = te + 0.5
    r1, v1 = state(post_exact, t1)
    post = fit_set_to_state(r1, v1, t1)
    imp = impulse(pre, post)
    assert abs(imp["jd"] - te) * 86400 < 120
    assert abs(imp["dv_ms"] - 2.0) < 0.1
    ang = np.degrees(np.arccos(imp["dv_kms"] @ dv / (np.linalg.norm(imp["dv_kms"]) * np.linalg.norm(dv))))
    assert ang < 5
    sm = summarise_fan(impactor_fan_from(imp, n=200), imp["jd"], te)
    tru = elements(r, imp_v)
    assert abs(sm["inc_deg"] - tru["inc_deg"]) < 4


def test_cluster_impactors_groups_one_plane():
    rng = np.random.default_rng(0)
    rows = [dict(norad=100 + k, t=pd.Timestamp("2026-01-01") + pd.Timedelta(days=k), inc_deg=98.6 + rng.normal(0, 0.5),
                 raan_ref_deg=140 + rng.normal(0, 2), alt_km=780 + rng.normal(0, 10)) for k in range(5)]
    rows += [dict(norad=200 + k, t=pd.Timestamp("2026-01-01"), inc_deg=rng.uniform(0, 120),
                  raan_ref_deg=rng.uniform(0, 360), alt_km=rng.uniform(400, 1000)) for k in range(10)]
    g = cluster_impactors(pd.DataFrame(rows), inc_tol=2, raan_tol=8, alt_tol=60)
    assert len(g) == 1 and set(g[0]["objects"]) >= set(range(100, 105))


def test_release_detected_and_traced_to_parent():
    r0, v0 = circ(550, 97.5, 80, 0)
    parent0 = fit_set_to_state(r0, v0, JD0, norad=40000)
    t_rel = JD0 + 1.3
    r, v = state(parent0, t_rel)
    child = fit_set_to_state(r, v + v / np.linalg.norm(v) * 2e-3, t_rel, norad=40001)     # 2 m/s along-track
    now = pd.Timestamp(JD0 + 3.0 - 2440587.5, unit="D")
    other = fit_set_to_state(*circ(800, 53, 10, 0), JD0, norad=40002)
    cat = pd.DataFrame([row(40000, parent0, intl="2024-050A"), row(40001, child, intl="2024-050C"),
                        row(40002, other, intl="2020-001A")])
    rel = release_candidates(cat, known_ids=[40000, 40002], now=now)
    assert len(rel) == 1 and rel.parent[0] == 40000 and rel.kind[0] == "possible sub-satellite release"
    assert abs(pd.Timestamp(rel.t_release[0]).to_julian_date() - t_rel) * 86400 < 300
    # a brand-new launch is not a release
    new_launch = pd.DataFrame([row(40000, parent0, intl="2024-050A"), row(40003, child, intl="2026-111A")])
    assert release_candidates(new_launch, [40000], now).empty


def test_activity_labels():
    r, v = circ(500, 51.6, 0, 0)
    a = fit_set_to_state(r, v, JD0, 50000)
    b = fit_set_to_state(r + v / np.linalg.norm(v) * 2.0, v, JD0, 50001)      # 2 km ahead, co-orbital
    c_ = fit_set_to_state(*circ(900, 20, 100, 0), JD0, 50002)
    cat = pd.DataFrame([row(50000, a), row(50001, b), row(50002, c_, typ="DEBRIS")])
    t = pd.Timestamp(JD0 - 2440587.5, unit="D")
    ev = classify_activity(pd.DataFrame(dict(norad=[50000, 50002], t=[t, t])), cat)
    assert ev.activity.tolist() == ["proximity operation", "possible impact by an untracked object"]
    gaps = pd.DataFrame(dict(norad=[50001]))
    d = docking_candidates([dict(i=50000, j=50001, min_km=0.3)], gaps)
    assert d and d[0]["silent"] == [50001]
