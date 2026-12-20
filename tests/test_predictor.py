import numpy as np
import pandas as pd

from observatory import predictor as P


def _drivers():
    from observatory.drivers import Drivers
    t3 = pd.date_range("2026-11-01", "2026-12-31", freq="3h")
    td = pd.date_range("2026-11-01", "2026-12-31", freq="1D")
    three = pd.DataFrame(dict(kp=2.0, ap=7.0), index=t3)
    daily = pd.DataFrame(dict(Ap=7.0, f107=150.0, f107a=150.0), index=td)
    return Drivers(three, daily)


L1 = "1 25544U 98067A   26340.51782528  .00010000  00000-0  18000-3 0  2927"
L2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.50125391563537"


def test_full_field_zonal_part_matches_closed_form():
    r = np.array([4000.0, 3000.0, 4500.0])
    out = np.zeros(3)
    env = np.ones((10, 9)) * np.r_[0, 400, 50, 1e12, 0, 0, 1e12, 0, 0]
    V, W = np.zeros((22, 22)), np.zeros((22, 22))
    P._accel(0.0, r, np.zeros(3), 0.0, 0.0, np.ones(10), env, 0.0, out, 0.0, 0, V, W)
    g = np.array(P._grav_bf(*r, 20, V, W))
    assert np.allclose(g, out, rtol=0, atol=5e-7)          # tesseral terms are < 5e-7 km/s^2 here


def test_fit_recovers_drag_coefficient():
    from sgp4.api import Satrec
    from observatory.unseen import fit_set_to_state
    drv = _drivers()
    s = Satrec.twoline2rv(L1, L2)
    jdA = s.jdsatepoch + s.jdsatepochF
    env = P.Environment(jdA, -3600, 5 * 86400, s, drv)
    e, r, v = s.sgp4(np.floor(jdA), jdA - np.floor(jdA))
    tt, st = P.propagate(env, np.r_[r, v][None], 4.5 * 86400, 0.01, 0.0)
    tles = [fit_set_to_state(st[int(k * 8 * 60), 0, :3], st[int(k * 8 * 60), 0, 3:], jdA + k * 8 / 24,
                             norad=25544, bstar=1.4e-4) for k in range(10)]
    fit = P.fit_orbit(tles, drv, span_days=3.0, horizon_days=2.0)
    assert abs(fit.B / 0.01 - 1) < 0.05
    tq = np.array([86400.0])
    tp, sp = fit.predict(tq[-1] + 120)
    truth = P.hermite(tt, st, (fit.jd0 - jdA) * 86400 + tq)[:, 0]
    assert np.linalg.norm(P.hermite(tp, sp, tq)[0, 0] - truth[0]) < 0.3


def test_floor_calibration_reaches_target():
    from observatory.physcov import Floor
    rng = np.random.default_rng(1)
    lead = rng.uniform(0, 7, 5000)
    s_phys = np.c_[0.1 + 0 * lead, 0.5 + lead, 0.1 + 0 * lead]
    err = rng.standard_normal((5000, 3)) * s_phys * 2.0
    f = Floor.fit(err, s_phys, lead)
    sg = f.sigma(s_phys, lead)
    assert (np.abs(err) <= 1.6449 * sg).mean(axis=0).min() >= 0.89


def test_deviation_attribution():
    from observatory.deviation import attribute
    dev = dict(d_rtn_km=[0.1, 8.0, 0.1])
    a = attribute(dev, 1.0, band_dT_km=7.5, band_mad_km=0.5)
    assert a["cause"].startswith("atmosphere")
    b = attribute(dev, 1.0, band_dT_km=0.2, band_mad_km=0.3, impulse=dict(dv_ms=5.0, dv_sigma_ms=0.2), can_manoeuvre=True)
    assert b["cause"] == "manoeuvre"
