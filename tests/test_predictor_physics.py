"""observatory.predictor: force model and integrator against independent references (offline)."""
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import lpmv
from sgp4.api import Satrec

from observatory import config as C
from observatory import physics
from observatory import predictor as P
from observatory.drivers import Drivers
from test_sentinel import make_tle

EPOCH = pd.Timestamp("2026-12-06 12:00")
T3 = pd.date_range("2026-11-01", "2026-12-31", freq="3h")
TD = pd.date_range("2026-11-01", "2026-12-31")
DEG = 20


def drivers(ap3=7.0, Ap=7.0):
    return Drivers(pd.DataFrame(dict(kp=2.0, ap=ap3), index=T3), pd.DataFrame(dict(Ap=Ap, f107=150.0, f107a=150.0), index=TD))


def sat(alt=400.0, ecc=0.001, inc=51.6):
    return Satrec.twoline2rv(*make_tle(99999, EPOCH, P.RE + alt, ecc, inc, 40, 20, 0))


def start(s):
    jd0 = s.jdsatepoch + s.jdsatepochF
    e, r, v = s.sgp4(s.jdsatepoch, s.jdsatepochF)
    assert e == 0
    return jd0, np.array(r), np.array(v)


# ------------------------------------------------------------------ gravity

def _coefficients():
    out = {}
    for line in (Path(P.__file__).resolve().parents[1] / "data" / "gravity" / "egm96_n20.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            n, m, c, s = line.split()
            if 2 <= int(n) <= DEG:
                out[int(n), int(m)] = float(c), float(s)
    return out


COEF = _coefficients()


def potential(r):
    """Spherical-harmonic potential from scipy's Legendre functions: shares no code with the recursion."""
    R = np.linalg.norm(r)
    lam, u = np.arctan2(r[1], r[0]), 1.0
    for (n, m), (c, s) in COEF.items():
        k = np.sqrt((1 if m == 0 else 2) * (2 * n + 1) * factorial(n - m) / factorial(n + m)) * (-1) ** m
        u += (P.R_EGM / R) ** n * k * lpmv(m, n, r[2] / R) * (c * np.cos(m * lam) + s * np.sin(m * lam))
    return P.GM_EGM / R * u


def test_gravity_equals_the_gradient_of_an_independent_potential():
    rng, V, W, h = np.random.default_rng(0), np.zeros((DEG + 2,) * 2), np.zeros((DEG + 2,) * 2), 0.5
    for _ in range(6):
        r = rng.normal(size=3)
        r *= rng.uniform(6650, 8000) / np.linalg.norm(r)
        g = np.array([(8 * (potential(r + h * e) - potential(r - h * e)) - potential(r + 2 * h * e) + potential(r - 2 * h * e))
                      / (12 * h) for e in np.eye(3)])
        a = np.array(P._grav_bf(*r, DEG, V, W))
        perturbation = np.linalg.norm(a + P.GM_EGM * r / np.linalg.norm(r) ** 3)
        assert np.linalg.norm(a - g) < 1e-6 * perturbation


# ------------------------------------------------------------------ energy and step size

def test_jacobi_integral_is_conserved_without_drag_and_third_bodies():
    """In a rotating gravity field v^2/2 - U - omega.(r x v) is constant; this also ties the Earth's
    rotation angle used for gravity to its rotation rate."""
    s = sat(500)
    jd0, r, v = start(s)
    env = P.Environment(jd0, -600, 1.1 * 86400, s, drivers())
    env.env[:, 3:] *= 1e9                                                      # Sun and Moon out of reach
    tt, st = P.propagate(env, np.r_[r, v], 86400, 0.0)

    def jacobi(t, y):
        a = env.theta0 + P.OMEGA * t
        c, q = np.cos(a), np.sin(a)
        rb = np.array([c * y[0] + q * y[1], -q * y[0] + c * y[1], y[2]])
        return y[3:] @ y[3:] / 2 - potential(rb) - P.OMEGA * (y[0] * y[4] - y[1] * y[3])
    J = [jacobi(tt[k], st[k, 0]) for k in range(0, 1441, 90)]
    assert np.ptp(J) / abs(J[0]) < 3e-8                                        # < 0.3 m in semi-major axis


@pytest.mark.parametrize("alt, ecc", [(350, 0.001), (550, 0.001), (17800, 0.72)])
def test_default_step_is_converged_over_one_day(alt, ecc):
    s = sat(alt, ecc)
    jd0, r, v = start(s)
    env = P.Environment(jd0, -600, 1.1 * 86400, s, drivers())
    end = [P.propagate(env, np.r_[r, v], 86400, 0.02, h=h)[1][-1, 0, :3] for h in (P.STEP_S, 5.0)]
    assert np.linalg.norm(end[0] - end[1]) < 0.05                              # km


# ------------------------------------------------------------------ drag, radiation pressure, Sun and Moon

def _acc(env, r, v, B, cram):
    out, V, W = np.zeros(3), np.zeros((DEG + 2,) * 2), np.zeros((DEG + 2,) * 2)
    P._accel(0.0, r, v, B, cram, np.ones(len(env.t)), env.env, env.tg0, out, env.theta0, DEG, V, W)
    return out.copy()


def test_drag_opposes_motion_relative_to_the_rotating_atmosphere():
    s = sat(400)
    jd0, r, v = start(s)
    env = P.Environment(jd0, -600, 3600, s, drivers())
    a = _acc(env, r, v, 0.02, 0.0) - _acc(env, r, v, 0.0, 0.0)
    rho = env.env[10, 0]                                                       # kg/m3 on the grid at t = 0
    vr = (v - np.cross([0, 0, P.OMEGA], r)) * 1e3                              # m/s
    assert np.allclose(a * 1e3, -0.5 * 0.02 * rho * np.linalg.norm(vr) * vr, rtol=1e-3)
    assert 1e-13 < rho < 1e-10


def test_radiation_pressure_pushes_away_from_the_sun_and_stops_in_shadow():
    s = sat(600)
    jd0, r, v = start(s)
    env = P.Environment(jd0, -600, 3600, s, drivers())
    u = env.env[10, 3:6] / np.linalg.norm(env.env[10, 3:6])
    side = np.cross(u, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    push = lambda x: (_acc(env, x, v, 0.0, 0.02) - _acc(env, x, v, 0.0, 0.0)) @ u * 1e3 / (4.56e-6 * 0.02)
    assert push(6978 * u) == pytest.approx(-1, abs=0.04)                       # 1 AU +- orbit eccentricity
    assert push(-6978 * u) == 0
    assert push(-6978 * np.cos(1.0) * u + 6978 * np.sin(1.0) * side) == 0      # 57 deg from anti-Sun: eclipse
    assert push(-6978 * np.cos(1.3) * u + 6978 * np.sin(1.3) * side) < -0.9    # 74 deg: sunlit


def test_sun_and_moon_agree_with_astropy():
    from astropy import units as u
    from astropy.coordinates import TEME, get_body
    from astropy.time import Time
    from astropy.utils import iers
    jd = 2461041.5 + np.arange(0, 365, 9.3)
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("iers_degraded_accuracy", "ignore"):
        t = Time(jd, format="jd", scale="utc")
        for name, ours, tol in zip(("sun", "moon"), P.sun_moon_teme(jd), (0.02, 0.4)):
            ref = get_body(name, t).transform_to(TEME(obstime=t)).cartesian.xyz.to_value(u.km).T
            cos = (ref * ours).sum(1) / np.linalg.norm(ref, axis=1) / np.linalg.norm(ours, axis=1)
            assert np.degrees(np.arccos(np.clip(cos, -1, 1))).max() < tol, name
            assert np.abs(np.linalg.norm(ours, axis=1) / np.linalg.norm(ref, axis=1) - 1).max() < 0.005


# ------------------------------------------------------------------ atmosphere drivers

def test_msis_density_responds_to_the_3_hourly_ap(monkeypatch):
    """drivers.Drivers builds the 7-element ap array, which NRLMSIS only reads in storm-time mode."""
    monkeypatch.setattr(C, "MSIS_AP_MODE", -1)
    s = sat(450)
    jd0, _, _ = start(s)
    rho = [P.Environment(jd0, -600, 600, s, drivers(ap3=a, Ap=20.0)).env[10, 0] for a in (4.0, 200.0)]
    assert rho[1] > 1.3 * rho[0]


def test_drag_integral_responds_to_the_3_hourly_ap(monkeypatch):
    monkeypatch.setattr(C, "MSIS_AP_MODE", -1)
    l1, l2 = make_tle(99999, EPOCH, P.RE + 450, 0.001, 51.6, 40, 20, 0)
    jd = EPOCH.to_julian_date()
    I = [physics.drag_integrals(l1, l2, jd, jd + 0.5, drivers(ap3=a, Ap=20.0))["I"] for a in (4.0, 200.0)]
    assert I[1] > 1.3 * I[0]


def test_missing_3_hourly_value_does_not_shift_the_later_ones():
    three = pd.DataFrame(dict(kp=0.0, ap=np.arange(len(T3), dtype=float)), index=T3)
    daily = pd.DataFrame(dict(Ap=7.0, f107=150.0, f107a=150.0), index=TD)
    t = np.array([(T3[300] - pd.Timestamp("1970-01-01")).total_seconds() + 60])
    assert Drivers(three, daily)(t)[2][0, 1] == 300
    assert Drivers(three.drop(T3[100]), daily)(t)[2][0, 1] == 300
