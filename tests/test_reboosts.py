"""Reboost detection on synthetic ISS-like orbits (own integrator: gravity, drag, thrust)."""
import numpy as np
import pandas as pd
import pytest

from observatory import jsc_ephem as je
from observatory import predictor as P
from observatory import reboosts as rb
from sgp4.propagation import gstime

T0 = pd.Timestamp("2026-12-21T12:00:00Z")
JD0 = T0.tz_localize(None).to_julian_date()
Y0 = np.array([4200.0, -3300.0, 4180.0, 4.95, 5.55, -0.6])
Y0[3:] *= np.sqrt(P.MU / np.linalg.norm(Y0[:3])) / np.linalg.norm(Y0[3:])


def orbit(hours, burns=(), drag=3e-9, h=10.0):
    """States every h seconds. burns: (start_s, duration_s, dv m/s in R, T, N). drag in km/s^2."""
    V, W = np.zeros((22, 22)), np.zeros((22, 22))
    th0, out = gstime(JD0), [Y0.copy()]

    def f(t, y, thrust):
        th = th0 + P.OMEGA * t
        c, s = np.cos(th), np.sin(th)
        x, yy, z = y[:3]
        gx, gy, gz = P._grav_bf(c * x + s * yy, -s * x + c * yy, z, 20, V, W)
        acc = np.array([c * gx - s * gy, s * gx + c * gy, gz]) - drag * y[3:] / np.linalg.norm(y[3:])
        if thrust is not None:
            acc = acc + thrust @ je._rtn_basis(y[None])[0]
        return np.r_[y[3:], acc]

    for k in range(int(hours * 3600 / h)):
        t, y = k * h, out[-1]
        thrust = sum((np.array(dv) / 1e3 / dur for t1, dur, dv in burns if t1 <= t < t1 + dur), np.zeros(3))
        thrust = thrust if np.any(thrust) else None
        k1 = f(t, y, thrust)
        k2 = f(t + h / 2, y + h / 2 * k1, thrust)
        k3 = f(t + h / 2, y + h / 2 * k2, thrust)
        k4 = f(t + h, y + h * k3, thrust)
        out.append(y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return h * np.arange(len(out)), np.array(out)


def eph(s, x, pick):
    seg = dict(meta={"REF_FRAME": "TEME", "CENTER_NAME": "EARTH", "TIME_SYSTEM": "UTC"}, cov=[],
               epochs=list((T0.tz_localize(None) + pd.to_timedelta(s[pick], unit="s")).to_numpy()), states=x[pick].tolist())
    return je._build([seg], "TEST", [])


def listed(s, dense=()):
    """Every 4 minutes, and every 10 s inside the dense spans."""
    return (s % 240 == 0) | np.any([(s >= a) & (s <= b) for a, b in dense] or [np.zeros(len(s), bool)], axis=0)


def test_burn_with_small_steps():
    s, x = orbit(16, [(28800, 600, (0.05, 1.2, 0.1))])
    d = rb.detect(eph(s, x, listed(s, [(28800, 29400)])))
    assert len(d) == 1 and d.burn[0] and d.evidence[0] == "step+sma"
    assert d.start[0] == T0 + pd.Timedelta("8h") and d.stop[0] == T0 + pd.Timedelta("8h10min")
    assert abs((d.t[0] - T0).total_seconds() - 29100) < 15
    np.testing.assert_allclose(d.loc[0, ["dv_radial_ms", "dv_along_ms", "dv_cross_ms"]].astype(float), [0.05, 1.2, 0.1], atol=0.01)
    assert d.dv_sma_ms[0] == pytest.approx(1.2, abs=0.05)
    assert d.step_s[0] == 10


@pytest.mark.parametrize("dv", [0.15, 0.6, -0.4])
def test_burn_without_small_steps(dv):
    s, x = orbit(16, [(28900, 300, (0, dv, 0))])                 # hidden in a plain 4-minute grid
    d = rb.detect(eph(s, x, listed(s)))
    assert len(d) == 1 and d.evidence[0] == "sma" and d.burn[0]
    assert abs((d.t[0] - T0).total_seconds() - 29050) < 240
    assert d.start[0] <= T0 + pd.Timedelta("28900s") and d.stop[0] >= T0 + pd.Timedelta("29200s")
    assert d.dv_along_ms[0] == pytest.approx(dv, abs=0.02)
    assert d.dv_sma_ms[0] == pytest.approx(dv, abs=0.04)


@pytest.mark.parametrize("dur", [10, 120])
def test_burn_marked_by_one_extra_epoch(dur):
    """The layout of the Space-Track files: a 240 s grid with one interval split into 60 s + 180 s."""
    s, x = orbit(16, [(28860, dur, (0.02, 0.9, 0))])
    d = rb.detect(eph(s, x, listed(s) | (s == 28860)))
    assert len(d) == 1 and d.burn[0] and d.evidence[0] == "step+sma" and d.step_s[0] == 60
    assert d.start[0] <= T0 + pd.Timedelta("28860s") <= d.stop[0]
    assert abs((d.t[0] - T0).total_seconds() - 28860 - dur / 2) < 120
    assert d.dv_along_ms[0] == pytest.approx(0.9, abs=0.03) and d.dv_sma_ms[0] == pytest.approx(0.9, abs=0.04)


def test_extra_epoch_without_a_burn():
    s, x = orbit(16)
    d = rb.detect(eph(s, x, listed(s) | (s == 28860)))
    assert len(d) == 1 and d.evidence[0] == "step" and not d.burn[0] and d.dv_ms[0] < 0.01


def test_coast_has_no_burns_and_dense_coast_is_not_a_burn():
    s, x = orbit(16)
    assert rb.detect(eph(s, x, listed(s))).empty
    d = rb.detect(eph(s, x, listed(s, [(28800, 29400)])))
    assert len(d) == 1 and d.evidence[0] == "step" and not d.burn[0] and d.dv_ms[0] < 0.01


def test_two_burns_half_an_orbit_apart():
    s, x = orbit(16, [(28800, 200, (0, 0.8, 0)), (31600, 200, (0, 0.5, 0))])
    d = rb.detect(eph(s, x, listed(s, [(28800, 29000), (31600, 31800)])))
    assert len(d) == 2
    np.testing.assert_allclose(d.dv_along_ms, [0.8, 0.5], atol=0.01)
    assert d.dv_sma_ms.isna().all()                              # each hides the other's before/after orbit


def test_burn_near_the_end_of_the_file():
    s, x = orbit(9, [(30000, 300, (0, 1.0, 0))])
    d = rb.detect(eph(s, x, listed(s, [(30000, 30300)])))
    assert len(d) == 1 and d.dv_along_ms[0] == pytest.approx(1.0, abs=0.01) and np.isnan(d.dv_sma_ms[0])
