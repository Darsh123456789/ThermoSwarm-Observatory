"""Tests for the Sentinel layer: screening, avoidance, error model, anomalies, catalogue parsing."""
import json

import numpy as np
import pandas as pd
import pytest
from sgp4.api import Satrec, WGS72
from sgp4 import exporter

from observatory import config as C

MU = 398600.4418


def _jd(t):
    return pd.Timestamp(t).to_julian_date()


def make_tle(norad, epoch, a_km, ecc, inc, raan, argp, ma, bstar=0.0):
    s = Satrec()
    n = np.sqrt(MU / a_km ** 3) * 60                  # rad/min
    s.sgp4init(WGS72, "i", norad, _jd(epoch) - 2433281.5, bstar, 0.0, 0.0, ecc, np.radians(argp),
               np.radians(inc), np.radians(ma), n, np.radians(raan))
    return exporter.export_tle(s)


def rv2coe(r, v):
    """Two-body classical elements from an ECI state (km, km/s)."""
    r, v = np.asarray(r), np.asarray(v)
    h = np.cross(r, v); n = np.cross([0, 0, 1], h)
    e = ((np.dot(v, v) - MU / np.linalg.norm(r)) * r - np.dot(r, v) * v) / MU
    ecc = np.linalg.norm(e)
    a = 1 / (2 / np.linalg.norm(r) - np.dot(v, v) / MU)
    inc = np.degrees(np.arccos(h[2] / np.linalg.norm(h)))
    raan = np.degrees(np.arctan2(n[1], n[0])) % 360
    argp = np.degrees(np.arccos(np.clip(np.dot(n, e) / (np.linalg.norm(n) * ecc), -1, 1)))
    if e[2] < 0:
        argp = 360 - argp
    nu = np.degrees(np.arccos(np.clip(np.dot(e, r) / (ecc * np.linalg.norm(r)), -1, 1)))
    if np.dot(r, v) < 0:
        nu = 360 - nu
    E = 2 * np.arctan(np.sqrt((1 - ecc) / (1 + ecc)) * np.tan(np.radians(nu) / 2))
    M = np.degrees(E - ecc * np.sin(E)) % 360
    return a, ecc, inc, raan, argp, M


def random_catalog(n, epoch, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        a = C.RE_KM + rng.uniform(500, 560)
        l1, l2 = make_tle(10000 + k, epoch, a, rng.uniform(0.0001, 0.002), rng.uniform(50, 99),
                          rng.uniform(0, 360), rng.uniform(0, 360), rng.uniform(0, 360))
        rows.append(dict(norad=10000 + k, l1=l1, l2=l2, jd=_jd(epoch), perigee_km=a - C.RE_KM - 2,
                         apogee_km=a - C.RE_KM + 2, name=f"T{k}", type="PAYLOAD", rcs="MEDIUM"))
    return pd.DataFrame(rows)


def test_screening_finds_every_close_approach():
    from observatory.screening import screen, refine, _satrec_array, _jd_split
    epoch = pd.Timestamp("2026-01-01")
    cat = random_catalog(120, epoch)
    H, D = 2.0, 60.0
    ev, n = screen(cat, epoch, hours=H, d_km=D)
    sa, sats, keep = _satrec_array(cat)
    times = pd.DatetimeIndex(epoch + pd.to_timedelta(np.arange(0, H * 3600 + 1, 2.0), unit="s"))
    jd, fr = _jd_split(times)
    e, r, v = sa.sgp4(jd, fr)
    truth = []
    for a in range(len(cat)):
        d = np.linalg.norm(r[a + 1:] - r[a], axis=2)
        for k in np.where(d.min(axis=1) < D * 2)[0]:
            dd = d[k]
            loc = np.where((dd[1:-1] < dd[:-2]) & (dd[1:-1] <= dd[2:]))[0] + 1
            for l in loc:
                x = refine(sats[a], sats[a + 1 + k], times[l], 4.0)
                if x and x["miss_km"] < D and 0 < (x["tca"] - epoch).total_seconds() < H * 3600:
                    truth.append((min(cat.norad[a], cat.norad[a + 1 + k]), max(cat.norad[a], cat.norad[a + 1 + k]), x["tca"]))
    assert len(truth) > 3
    found = [((ev[["i", "j"]].min(axis=1) == i) & (ev[["i", "j"]].max(axis=1) == j) &
              ((ev.tca - t).abs() < pd.Timedelta("30s"))).any() for i, j, t in truth]
    assert all(found), f"missed {len(found) - sum(found)} of {len(found)}"


def test_hill_burn_displacement_matches_numerical_integration():
    from scipy.integrate import solve_ivp
    from observatory.avoid import cw_shift
    from observatory.collision import rtn_basis
    mu, J2, RE = 398600.4418e9, 1.08263e-3, 6378137.0

    def f(t, y):
        r = y[:3]; R = np.linalg.norm(r); z = r[2]
        k = 1.5 * J2 * mu * RE ** 2 / R ** 5
        acc = -mu * r / R ** 3 + k * np.array([r[0] * (5 * z * z / R ** 2 - 1), r[1] * (5 * z * z / R ** 2 - 1),
                                                r[2] * (5 * z * z / R ** 2 - 3)])
        return np.r_[y[3:], acc]
    a = RE + 550e3; v = np.sqrt(mu / a); inc = np.radians(53)
    y0 = np.array([a, 0, 0, 0, v * np.cos(inc), v * np.sin(inc)]); n = np.sqrt(mu / a ** 3); T = 2 * 2 * np.pi / n
    B = rtn_basis(y0[:3], y0[3:]); y1 = y0.copy(); y1[3:] += B[1] * 0.05
    s0 = solve_ivp(f, (0, T), y0, rtol=1e-11, atol=1e-6).y[:, -1]
    s1 = solve_ivp(f, (0, T), y1, rtol=1e-11, atol=1e-6).y[:, -1]
    d = rtn_basis(s0[:3], s0[3:]) @ (s1[:3] - s0[:3])
    cw = cw_shift(0.05, 0, T, n)
    assert abs(d[1] - cw[1]) / abs(cw[1]) < 0.01


def test_avoidance_plan_brings_pc_below_target():
    from observatory.avoid import plan
    from observatory.collision import Conjunction
    r = np.array([6928e3, 0, 0]); v1 = np.array([0, 7585.0, 0]); v2 = np.array([0, 0, 7585.0])
    cov = np.diag([30.0 ** 2, 200.0 ** 2, 30.0 ** 2])
    c = Conjunction(r, v1, cov, r + np.array([0, 20.0, 15.0]), v2, cov, hbr=10, lead_h=30)
    assert c.pc() > 1e-4
    p = plan(c)
    assert p["recommended"] is not None and p["recommended"]["pc_after"] <= 1e-6 * 1.001
    dvs = [abs(o["dv_mm_s"]) for o in p["options"] if o["kind"] == "along-track"]
    hs = [o["burn_before_tca_h"] for o in p["options"] if o["kind"] == "along-track"]
    assert dvs[np.argmax(hs)] <= dvs[np.argmin(hs)]          # earlier burns need less delta-v


def test_pc_upper_bound_holds():
    from observatory.collision import Conjunction
    rng = np.random.default_rng(1)
    for _ in range(20):
        r = np.array([6928e3, 0, 0]); v1 = np.array([0, 7585.0, 0]); v2 = np.array([0, 3000.0, 7000.0])
        cov = np.diag(rng.uniform(10, 500, 3) ** 2)
        c = Conjunction(r, v1, cov, r + rng.normal(0, 200, 3), v2, cov, hbr=rng.uniform(1, 20))
        m, S = c._projected()
        assert c.pc() <= c.hbr ** 2 / (2 * np.sqrt(np.linalg.det(S))) * (1 + 1e-9)


def test_error_model_recovers_known_growth():
    from observatory.errmodel import ErrorModel, LAGS, Z90
    rng = np.random.default_rng(0)
    rows = []
    true = dict(R=(0.05, 0.03, 0.0), T=(0.3, 0.4, 0.2), N=(0.05, 0.02, 0.0))
    for lag in LAGS:
        for _ in range(3000):
            dt = lag * rng.uniform(0.9, 1.1)
            s = {c: np.sqrt(a ** 2 + (b * dt) ** 2 + (cc * dt * dt) ** 2) for c, (a, b, cc) in true.items()}
            rows.append(dict(norad=1, alt=500, band=2, regime="quiet", dt=dt,
                             dR=rng.normal(0, s["R"]), dT=rng.normal(0, s["T"]), dN=rng.normal(0, s["N"])))
    em = ErrorModel.fit(pd.DataFrame(rows))
    for dt in (1.0, 3.0):
        got = em.sigmas(500, dt)
        want = [np.sqrt(a ** 2 + (b * dt) ** 2 + (cc * dt * dt) ** 2) for a, b, cc in true.values()]
        assert np.allclose(got, want, rtol=0.12)
    assert abs(em.checks["2|quiet"]["inside90_T"] - 0.90) < 0.03


def test_breakup_time_recovered_from_fragments():
    from observatory.anomalies import breakup_time
    tb = pd.Timestamp("2026-02-01 05:17:00")
    l1, l2 = make_tle(30000, tb, C.RE_KM + 780, 0.001, 98.6, 40, 90, 10)
    p = Satrec.twoline2rv(l1, l2, WGS72)
    jd = tb.to_julian_date(); _, r, v = p.sgp4(np.floor(jd - 0.5) + 0.5, jd - (np.floor(jd - 0.5) + 0.5))
    rng = np.random.default_rng(3)
    a, e, i, O, w, M = rv2coe(r, v)
    parent = make_tle(30000, tb, a, max(e, 1e-5), i, O, w, M)
    pieces = []
    for k in range(12):
        dv = rng.normal(0, 0.012, 3)                         # ~20 m/s ejection
        a, e, i, O, w, M = rv2coe(r, np.array(v) + dv)
        pieces.append(make_tle(30001 + k, tb, a, max(e, 1e-5), i, O, w, M))
    est = breakup_time(parent, pieces, tb + pd.Timedelta("3D"), days=5, step_min=1)
    assert abs((est["t_breakup"] - tb).total_seconds()) < 120
    assert 5 < est["ejection_ms"] < 60


def test_swarm_index_prevents_storm_false_alarms():
    from observatory.anomalies import detect_manoeuvres
    rng = np.random.default_rng(0)
    rows = []
    t0 = 2461000.5
    storm = (t0 + 30, t0 + 33)
    for k in range(40):
        a = C.RE_KM + 300 + rng.uniform(0, 40)
        for d in np.arange(0, 45, 0.5):
            jd = t0 + d
            rate = -0.3 * (4.0 if storm[0] <= jd < storm[1] else 1.0)   # storm: 4x faster decay
            a += rate * 0.5 + rng.normal(0, 0.004)
            rows.append(dict(norad=k, jd=jd, a_km=a, incl=51.6 + rng.normal(0, 0.0005), ecc=0.001))
    h = pd.DataFrame(rows)
    naive, _ = detect_manoeuvres(h, use_swarm=False)
    aware, _ = detect_manoeuvres(h, use_swarm=True)
    assert len(naive) > 20                    # the naive detector calls the storm a lowering campaign
    assert len(aware) <= 2


def test_reentry_windows_and_launch_parsing():
    from observatory.anomalies import ReentryWindows, launch_of, remaining_days
    w = ReentryWindows.fit(np.random.default_rng(0).normal(0, 0.2, 999))
    assert -0.36 < w.q_lo < -0.29 and 0.29 < w.q_hi < 0.36
    assert launch_of("1999-025DXJ") == "1999-025" and launch_of("99025A") == "1999-025" and launch_of("24001B") == "2024-001"
    assert remaining_days(220, -5.0) < remaining_days(300, -1.0)


def test_parse_tracss_omm_records():
    from observatory.catalog import parse_omm
    l1, l2 = make_tle(25544, pd.Timestamp("2026-01-01"), C.RE_KM + 420, 0.0005, 51.6, 10, 20, 30)
    recs = [{"omm": {"NORAD_CAT_ID": 25544, "OBJECT_NAME": "ISS (ZARYA)", "OBJECT_ID": "1998-067A",
                     "OBJECT_TYPE": "PAYLOAD", "USER_DEFINED_TLE_LINE_1": l1, "USER_DEFINED_TLE_LINE_2": l2}},
            {"NORAD_CAT_ID": "bad"}]
    df = parse_omm(recs, "tracss")
    assert len(df) == 1 and df.norad[0] == 25544 and abs(df.perigee_km[0] - 418) < 5 and df.type[0] == "PAYLOAD"


def test_small_disk_closed_form_matches_quadrature():
    import observatory.collision as col
    rng = np.random.default_rng(4)
    for _ in range(30):
        S = np.diag(rng.uniform(80, 2000, 2) ** 2); S[0, 1] = S[1, 0] = 0.3 * np.sqrt(S[0, 0] * S[1, 1])
        m = rng.normal(0, 1500, 2); hbr = 0.04 * np.sqrt(np.linalg.eigvalsh(S).min())
        fast = col.pc_2d(m, S, hbr)
        old = col.SMALL_DISK; col.SMALL_DISK = 0.0
        exact = col.pc_2d(m, S, hbr)
        col.SMALL_DISK = old
        assert abs(fast - exact) <= 0.005 * exact + 1e-300


def test_window_box_and_slow_pairs_match_bruteforce():
    """IV&V semantics: local minima only, TCA inside [start, end], rectangular UVW volumes per
    primary (asymmetric), slow pairs kept when min_vrel=0, parallel == serial."""
    from observatory.screening import screen, refine, _satrec_array, _jd_split, _uvw
    epoch = pd.Timestamp("2026-01-01")
    cat = random_catalog(90, epoch, seed=7)
    # add a slow co-orbiting pair (3 m/s relative speed, range oscillating 2.8-5.5 km each orbit)
    l1, l2 = make_tle(20001, epoch, C.RE_KM + 530, 0.0010, 60, 10, 0, 0.0)
    m1, m2 = make_tle(20002, epoch, C.RE_KM + 530, 0.0014, 60, 10, 0, 0.0)
    cat = pd.concat([cat, pd.DataFrame([dict(norad=20001, l1=l1, l2=l2, jd=_jd(epoch), perigee_km=520, apogee_km=540),
                                        dict(norad=20002, l1=m1, l2=m2, jd=_jd(epoch), perigee_km=520, apogee_km=540)])],
                    ignore_index=True)
    rng = np.random.default_rng(1)
    vols = {int(n): (0.4, float(rng.choice([25, 44])), float(rng.choice([25, 51]))) for n in cat.norad if rng.random() < 0.7}
    start, end = epoch + pd.Timedelta("17min"), epoch + pd.Timedelta("2h")
    ev, n = screen(cat, start, end=end, d_km=10.0, volumes=vols, max_alt_km=None, min_vrel=0.0)
    ev2, _ = screen(cat, start, end=end, d_km=10.0, volumes=vols, max_alt_km=None, min_vrel=0.0, n_jobs=2)
    key = lambda d: set(zip(d.i, d.j, d.tca.dt.round("1s")))
    assert key(ev) == key(ev2)
    # brute force: 2-s grid local minima, refined, then the same acceptance rules
    sa, sats, keep = _satrec_array(cat)
    times = pd.DatetimeIndex(start - pd.Timedelta("1min") + pd.to_timedelta(np.arange(0, 2 * 3600, 2.0), unit="s"))
    jd, fr = _jd_split(times)
    e, r, v = sa.sgp4(jd, fr)
    truth = set()
    ids = cat.norad.to_numpy()
    for a in range(len(cat)):
        d = np.linalg.norm(r[a + 1:] - r[a], axis=2)
        for k in np.where(d.min(axis=1) < 80)[0]:
            b = a + 1 + k
            dd = d[k]
            for l in np.where((dd[1:-1] < dd[:-2]) & (dd[1:-1] <= dd[2:]))[0] + 1:
                x = refine(sats[a], sats[b], times[l], 4.0)
                if not x or not x["local_min"] or not (start <= x["tca"] <= end):
                    continue
                r1, v1, r2, v2 = (np.array(x[q]) for q in ("r1", "v1", "r2", "v2"))
                U, V, W = (q[0] for q in _uvw(r1[None], v1[None]))
                U2, V2, W2 = (q[0] for q in _uvw(r2[None], v2[None]))
                ra, rb = r2 - r1, r1 - r2
                inb = lambda o, rel, B: o in vols and all(abs(rel @ q) <= lim for q, lim in zip(B, vols[o]))
                if x["miss_km"] <= 10 or inb(int(ids[a]), ra, (U, V, W)) or inb(int(ids[b]), rb, (U2, V2, W2)):
                    truth.add((min(ids[a], ids[b]), max(ids[a], ids[b]), x["tca"].round("1s")))
    got = key(ev)
    missing = {t for t in truth if not any(g[0] == t[0] and g[1] == t[1] and abs((g[2] - t[2]).total_seconds()) <= 2 for g in got)}
    extra = {g for g in got if not any(g[0] == t[0] and g[1] == t[1] and abs((g[2] - t[2]).total_seconds()) <= 2 for t in truth)}
    assert len(truth) >= 4 and not missing and not extra, (len(truth), missing, extra)
    assert ((ev.i == 20001) & (ev.j == 20002)).any()          # slow pair reported


def test_batch_assess_matches_per_event_storm_aware():
    from observatory.screening import assess, hbr_m
    from observatory.collision import Conjunction, storm_aware
    from observatory.errmodel import ErrorModel
    em = ErrorModel({f"{b}|quiet": dict(R=[0.05, 0.03, 0.0], T=[0.3, 0.5, 0.2], N=[0.05, 0.02, 0.0]) for b in range(7)})
    rng = np.random.default_rng(7)
    now = pd.Timestamp("2026-01-01")
    rows = []
    for k in range(60):
        r = np.array([C.RE_KM + 500, 0, 0]) + rng.normal(0, 1, 3)
        v1 = np.array([0, 7.6, 0.2]); v2 = np.array([0, 1.0, 7.5]) + rng.normal(0, 0.3, 3)
        rows.append(dict(i=k, j=1000 + k, tca=now + pd.Timedelta(hours=rng.uniform(2, 70)), alt_km=500.0,
                         epoch_i=now.to_julian_date() - rng.uniform(0, 1), epoch_j=now.to_julian_date() - rng.uniform(0, 2),
                         rcs_i="SMALL", rcs_j="LARGE", r1=r.tolist(), v1=v1.tolist(),
                         r2=(r + rng.normal(0, 0.3, 3)).tolist(), v2=v2.tolist()))
    ev = pd.DataFrame(rows)
    bt = {k: dict(bound72_km=20.0, shift72_km=2.0) for k in range(12)}
    out = assess(ev, em, bt, now=now)
    for e, o in zip(ev.itertuples(), out.itertuples()):
        tj = e.tca.to_julian_date()
        c = Conjunction(np.array(e.r1) * 1e3, np.array(e.v1) * 1e3, em.cov_rtn_m2(500, tj - e.epoch_i),
                        np.array(e.r2) * 1e3, np.array(e.v2) * 1e3, em.cov_rtn_m2(500, tj - e.epoch_j),
                        hbr_m(e.rcs_i, e.rcs_j, e.i, e.j), lead_h=max((e.tca - now).total_seconds() / 3600, 1), alt1=500, alt2=500)
        ref = storm_aware(c, bt, n_scan=9)
        for col in ("pc_nominal", "pc_storm"):
            assert abs(getattr(o, col) - ref[col]) <= 1e-3 * ref[col] + 1e-300
        if not o.pc_max_is_bound:      # 1%: the per-event engine's small-disk shortcut is looser at shifted points
            assert abs(o.pc_max - ref["pc_max"]) <= 1e-2 * ref["pc_max"] + 1e-300


def test_storm_rule_recovers_known_inflation_and_generalises():
    from observatory.stormrule import storms, underestimation, StormRule, leave_one_storm_out, coverage
    rng = np.random.default_rng(3)
    idx = pd.date_range("2025-10-01", "2026-10-01", freq="3h")
    kp = pd.Series(rng.uniform(0.3, 3.3, len(idx)), index=idx)
    peaks = {}
    for k, day in enumerate(pd.date_range("2025-10-15", "2026-09-15", freq="12D")):
        pk = [5.0, 5.67, 6.33, 7.0, 8.0][k % 5]
        kp[day:day + pd.Timedelta("9h")] = pk
        peaks[day] = pk
    st = storms(kp)
    assert len(st) == len(peaks) and st.kp_max.round(2).tolist() == [round(v, 2) for v in peaks.values()]
    # synthetic prediction errors: standard sigma 1 km along-track; storms inflate by 1 + 0.6 (kp - 4.67)
    rows = []
    jd0s = rng.uniform(idx[0].to_julian_date(), idx[-1].to_julian_date() - 3, 60000)
    for jd0 in jd0s:
        dt = rng.uniform(0.2, 3)
        rows.append((1, jd0, jd0 + dt, 500.0))
    d = pd.DataFrame(rows, columns=["norad", "jd0", "jd1", "alt"])
    d["dR"] = d["dN"] = 0.0
    d["dT"] = 0.0
    tag = underestimation(d.assign(dT=1.0), lambda a, t: np.ones((len(a), 3)), st)
    infl = np.where(np.isfinite(tag.kp_max), 1 + 0.6 * (tag.kp_max - 4.67), 1.0)
    tag["dT"] = rng.normal(0, 1, len(tag)) * infl
    tag = underestimation(tag[["norad", "jd0", "jd1", "alt", "dR", "dT", "dN"]], lambda a, t: np.ones((len(a), 3)), st)
    rule = StormRule.fit(tag, n_boot=20)
    assert abs(rule.factor(7.0, 500, 1.5)[1] - (1 + 0.6 * 2.33)) < 0.35
    assert rule.factor(3.0, 500, 1.5)[1] == 1.0
    lo = leave_one_storm_out(tag, n_boot=5)
    assert lo["T"].mean() > 0.85 and lo["T_standard"].mean() < 0.8


def test_assess_applies_storm_rule_only_in_storms():
    from observatory.screening import assess
    from observatory.errmodel import ErrorModel
    from observatory.stormrule import StormRule
    em = ErrorModel({f"{b}|quiet": dict(R=[0.05, 0.03, 0.0], T=[0.3, 0.5, 0.2], N=[0.05, 0.02, 0.0]) for b in range(7)})
    rule = StormRule(model={f"2|{l}|{c}": [np.log(2.0), 0.0] for l in range(5) for c in "RTN"})
    now = pd.Timestamp("2026-01-01")
    r = [C.RE_KM + 500, 0, 0]
    ev = pd.DataFrame([dict(i=1, j=2, tca=now + pd.Timedelta("12h"), alt_km=500.0, epoch_i=now.to_julian_date(),
                            epoch_j=now.to_julian_date(), rcs_i="", rcs_j="", r1=r, v1=[0, 7.6, 0],
                            r2=[r[0], 0.2, 0.1], v2=[0, 0, 7.6])])
    q = assess(ev, em, {}, now=now, storm_rule=rule, kp_storm=3.0).iloc[0]
    s = assess(ev, em, {}, now=now, storm_rule=rule, kp_storm=6.0).iloc[0]
    assert q.storm_factor_T1 == 1.0 and abs(s.storm_factor_T1 - 2.0) < 1e-9
    assert abs(s.sigT1_km / q.sigT1_km - 2.0) < 1e-9


def test_cdm_roundtrip_preserves_pc(tmp_path):
    from observatory.cdm import write_cdm
    from observatory.cdm_check import validate_cdm
    from observatory.collision import read_cdm
    from observatory.errmodel import ErrorModel
    from observatory.screening import assess, screen
    epoch = pd.Timestamp("2026-01-01")
    cat = random_catalog(150, epoch, seed=2)
    ev, _ = screen(cat, epoch, hours=3, d_km=20)
    assert len(ev)
    a = assess(ev, ErrorModel.load(), {}, now=epoch)
    for e in a.head(5).to_dict("records"):
        text = write_cdm(e, created=epoch)
        c = read_cdm(text)
        assert abs(c.hbr - e["hbr_m"]) < 1e-6
        assert "REF_FRAME = EME2000" in text and "COLLISION_PROBABILITY =" in text
        (tmp_path / "m.cdm").write_text(text)
        assert validate_cdm(tmp_path / "m.cdm") == []
        assert abs(c.tca - pd.Timestamp(e["tca"])) <= pd.Timedelta("1us")    # rounded, not cut to 1 ms
        pc_back = c.pc()
        assert abs(pc_back - e["pc_nominal"]) <= 1e-3 * e["pc_nominal"] + 1e-30


def test_cdm_does_not_invent_values(tmp_path):
    from observatory.cdm import write_cdm
    from observatory.cdm_check import validate_cdm
    e = dict(i=5, j=70001, tca=pd.Timestamp("2026-01-02T06:00:00.123456", tz="America/Chicago"), name_i="Mixed Case 1",
             name_j=np.nan, type_i="PAYLOAD", type_j="UNKNOWN", intl_i="2026-001A", intl_j="", pc_nominal=np.nan,
             r1=[7000.0, 0, 0], v1=[0, 7.5, 0], r2=[7000.1, 0, 0], v2=[0, 0, 7.5],
             **{f"sig{c}{k}_km": 0.1 for c in "RTN" for k in (1, 2)})
    a = write_cdm(e, created=pd.Timestamp("2026-01-01T18:00", tz="America/Chicago"))
    (tmp_path / "m.cdm").write_text(a)
    assert validate_cdm(tmp_path / "m.cdm") == []
    assert "TCA = 2026-01-02T12:00:00.123456" in a and "CREATION_DATE = 2026-01-02T00:00:00.000" in a
    assert "COLLISION_PROBABILITY" not in a and "HBR" not in a          # unknown, so left out, not 0
    assert "OBJECT_NAME = MIXED CASE 1" in a and "OBJECT_NAME = 70001" in a
    assert "INTERNATIONAL_DESIGNATOR = 2026-001A" in a and "INTERNATIONAL_DESIGNATOR = UNKNOWN" in a
    assert "MANEUVERABLE = NO" not in a                                 # neither object is known to be passive
    b = write_cdm(e, created=pd.Timestamp("2026-01-02T18:00", tz="America/Chicago"))
    ids = [t.split("MESSAGE_ID = ")[1].split()[0] for t in (a, b)]
    assert ids[0] != ids[1]
    with pytest.raises(ValueError, match="missing"):
        write_cdm(dict(e, sigT1_km=np.nan))


def test_storm_watch_flags_sensitive_encounters():
    from observatory.errmodel import ErrorModel
    from observatory.screening import assess, screen
    from observatory.stormrule import StormRule
    from observatory.stormwatch import build, level
    from observatory import config as C
    assert level(None) == "NONE" and level(5.0) == "WATCH" and level(7.0) == "WARNING"
    epoch = pd.Timestamp("2026-01-01")
    ev, _ = screen(random_catalog(150, epoch, seed=2), epoch, hours=3, d_km=20)
    rule = StormRule.from_json((C.ROOT / "store" / "storm" / "storm_rule.json").read_text())
    em = ErrorModel.load()
    sw = build(assess(ev, em, {}, now=epoch), em, rule, None, {}, epoch, assess, near_km=20.0)
    assert sw["level"] == "NONE" and sw["scenario"]["what_if"] and sw["scenario"]["cls"] == "G2"
    assert sw["error_table"] and all(r["sigma_T_storm_km"] >= r["sigma_T_quiet_km"] for r in sw["error_table"])
    assert sw["counts"]["assessed"] > 0


def test_ephemeris_grid_screening_matches_element_set_screening(tmp_path):
    from observatory.ephem import GridStore, parse_ocm, write_ocm
    from observatory.screening import _jd_split, _satrec_array, screen
    epoch = pd.Timestamp("2026-01-01")
    cat = random_catalog(120, epoch, seed=5)
    H = 2.0
    ref, sats, keep = _satrec_array(cat)
    t = pd.date_range(epoch - pd.Timedelta("10min"), epoch + pd.Timedelta(hours=H) + pd.Timedelta("10min"), freq="65s")
    jd, fr = _jd_split(t)
    e, r, v = ref.sgp4(jd, fr)
    gsz = int(((H * 3600) + 1200) / 60) + 2
    store = GridStore(tmp_path / "g", epoch - pd.Timedelta("10min"), 60.0, gsz, len(cat) + 1)
    rows = []
    for k in range(len(cat)):
        meta, tt, x = parse_ocm(write_ocm(cat.norad[k], t, np.c_[r[k], v[k]]))
        kk = store.add(meta, tt, x, f"{cat.norad[k]}.ocm")
        rows.append(dict(norad=int(cat.norad[k]), k=kk, file=f"{cat.norad[k]}.ocm", name="", type="", rcs=""))
    # a candidate ephemeris of object 0 (same designator) must never be screened against object 0
    meta, tt, x = parse_ocm(write_ocm(cat.norad[0], t, np.c_[r[0], v[0]] + np.r_[0.01, 0, 0, 0, 0, 0]))
    rows.append(dict(norad=int(cat.norad[0]), k=store.add(meta, tt, x, "cand.ocm"), file="cand.ocm", name="", type="", rcs=""))
    store.close()
    g, _ = screen(pd.DataFrame(rows), epoch, hours=H, d_km=40, grid=dict(root=tmp_path / "g", t_ref=epoch - pd.Timedelta("10min")))
    s, _ = screen(cat, epoch, hours=H, d_km=40)
    assert len(s) > 5
    assert not ((g.i == g.j)).any()
    key = lambda d: set(zip(d.i, d.j, d.tca.dt.round("2s")))
    gs_ = g[(g.file_i != "cand.ocm") & (g.file_j != "cand.ocm")]
    m = s.merge(gs_, on=["i", "j"], suffixes=("_s", "_g"))
    m = m[(m.tca_s - m.tca_g).abs() < pd.Timedelta("5s")]
    assert len(m) == len(s) == len(gs_)
    assert (m.tca_s - m.tca_g).abs().max() < pd.Timedelta("20ms")
    assert (m.miss_km_s - m.miss_km_g).abs().max() < 0.005            # 5 m (float32 grid + interpolation)


def test_slow_pair_minima_suppressed():
    from observatory.screening import suppress_slow
    t0 = pd.Timestamp("2025-01-03")
    rows = [dict(i=1, j=2, tca=t0 + pd.Timedelta(minutes=m), miss_km=0.02 + 0.001 * abs(m - 4), vrel_kms=3e-5)
            for m in range(0, 12)]
    rows += [dict(i=1, j=2, tca=t0 + pd.Timedelta(minutes=95), miss_km=0.03, vrel_kms=3e-5),
             dict(i=3, j=4, tca=t0, miss_km=1.0, vrel_kms=14.0), dict(i=3, j=4, tca=t0 + pd.Timedelta(minutes=5), miss_km=1.2, vrel_kms=14.0)]
    d = pd.DataFrame(rows)
    d["_t"] = (d.tca - pd.Timestamp("2000-01-01")).dt.total_seconds()
    k = suppress_slow(d)
    assert len(k[(k.i == 1)]) == 2 and k[(k.i == 1)].miss_km.min() == 0.02 and len(k[k.i == 3]) == 2


def test_multi_segment_ocm(tmp_path):
    from observatory.ephem import GridStore, parse_ocm_segments
    t1 = pd.date_range("2025-01-01T12:00", periods=60, freq="60s")
    t2 = pd.date_range("2025-01-01T12:30", periods=60, freq="60s")
    x1 = np.c_[np.linspace(7000, 7001, 60)[:, None] * np.ones((1, 3)), np.ones((60, 3))]
    x2 = x1 + 5.0
    def blk(t, x, lo, hi):
        rows = [f"{a:%Y-%m-%dT%H:%M:%S} " + " ".join(map(str, r)) for a, r in zip(t, x)]
        return "\n".join(["TRAJ_START", "TRAJ_REF_FRAME = EME2000", "USEABLE_START_TIME = " + lo,
                          "USEABLE_STOP_TIME = " + hi] + rows + ["TRAJ_STOP", ""])
    text = ("META_START\nOBJECT_DESIGNATOR = 90011\nMETA_STOP\n" + blk(t1, x1, "2025-01-01T12:00:00", "2025-01-01T12:30:00")
            + blk(t2, x2, "2025-01-01T12:30:00", "2025-01-01T13:29:00"))
    meta, segs = parse_ocm_segments(text)
    assert meta["OBJECT_DESIGNATOR"] == "90011" and len(segs) == 2
    st = GridStore(tmp_path / "g", pd.Timestamp("2025-01-01T12:00"), 60.0, 100, 2)
    k = st.add_segments(meta, segs, "90011.ocm")
    g = np.asarray(st.data[k])
    assert np.isfinite(g[85, 0]) and abs(g[45, 0] - (x2[15, 0])) < 1e-3     # second block used after 12:30


def test_benchmark_compare():
    from observatory.benchmark import compare
    t0 = pd.Timestamp("2026-12-20")
    ref = pd.DataFrame(dict(a=[5, 7, 9], b=[6, 8, 10], tca=[t0 + pd.Timedelta(hours=h) for h in (1, 2, 3)],
                            miss_km=[0.5, 1.0, 4.0], pc=[1e-4, 1e-6, np.nan]))
    ours = pd.DataFrame(dict(i=[6, 7], j=[5, 8], tca=[t0 + pd.Timedelta(hours=1, seconds=2), t0 + pd.Timedelta(hours=2, seconds=90)],
                             miss_km=[0.52, 1.0], pc_nominal=[2e-4, 1e-6]))
    r = compare(ours, ref, t0, t0 + pd.Timedelta(hours=24))
    assert r["reference_events"] == 3 and r["matched"] == 1 and abs(r["log10_pc_ratio_ours_over_ref"]["median"] - 0.301) < 1e-3


def test_candidate_files_kept_apart():
    from observatory.screening import suppress_slow
    t0 = pd.Timestamp("2025-01-02")
    d = pd.DataFrame([dict(i=43476, j=57426, file_i=f"43476_candidate{k:02d}.ocm", file_j="57426.ocm", tca=t0,
                           miss_km=7.18, vrel_kms=0.005) for k in (2, 3, 4)])
    d["_t"] = (d.tca - pd.Timestamp("2000-01-01")).dt.total_seconds()
    assert len(suppress_slow(d)) == 3
