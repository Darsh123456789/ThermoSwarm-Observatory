"""Offline tests of the scale factor between density data sets, on simulated orbits."""

import numpy as np
import pandas as pd
import pytest

from observatory import density_calibration as dc

TRUE_H = 45.0  # km, scale height of the simulated air


def orbit(days, alt, incl, plane, phase, step_s=60):
    """Circular polar-type orbit over a rotating Earth: t, lat, lon, alt_km."""
    t = np.arange(0, days * 86400, step_s, dtype=float)
    u = phase + t * np.sqrt(398600.4418 / (6378.137 + alt) ** 3)
    i, node = np.radians(incl), np.radians(plane) - 7.2921159e-5 * t
    x = np.cos(node) * np.cos(u) - np.sin(node) * np.sin(u) * np.cos(i)
    y = np.sin(node) * np.cos(u) + np.cos(node) * np.sin(u) * np.cos(i)
    return pd.DataFrame(
        {
            "t": pd.Timestamp("2010-06-01", tz="UTC") + pd.to_timedelta(t, "s"),
            "lat": np.degrees(np.arcsin(np.sin(u) * np.sin(i))),
            "lon": np.degrees(np.arctan2(y, x)),
            "alt_km": alt,
        }
    )


def air(d, scale, seed, model_h=TRUE_H, model_bias=0.8):
    """Density with a weather factor shared by all satellites, and a biased model of it."""
    rng = np.random.default_rng(seed)
    hours = (d["t"] - pd.Timestamp("2010-06-01", tz="UTC")).dt.total_seconds() / 3600
    weather = 1 + 0.3 * np.sin(hours / 30) + 0.2 * np.sin(np.radians(d["lon"]) + hours / 10)
    truth = 4e-11 * weather * np.exp(-(d["alt_km"] - 260) / TRUE_H)
    model = model_bias * 4e-11 * np.exp(-(d["alt_km"] - 260) / model_h)
    return d.assign(rho=scale * truth * np.exp(rng.normal(0, 0.05, len(d))), rho_msis=model)


@pytest.fixture(scope="module")
def pair():
    a = air(orbit(60, 262, 96.7, 0, 0.0), 1.0, 1)
    b = air(orbit(60, 285, 87.3, 40, 1.0), 1 / 1.15, 2)
    return a, b


def test_recovers_a_known_factor(pair):
    est = dc.estimate_scale(*pair)
    assert est.scale == pytest.approx(1.15, rel=0.01)
    assert est.low < 1.15 < est.high
    assert est.n_blocks >= 10
    assert est.dalt_km == pytest.approx(-23)
    assert est.model_step == pytest.approx(23 / TRUE_H)
    assert est.sigma_model == pytest.approx(0.1 * 23 / TRUE_H)
    assert est.drift_z < 3


def test_direction_and_apply_scale(pair):
    a, b = pair
    forward, back = dc.estimate_scale(a, b), dc.estimate_scale(b, a)
    assert forward.scale * back.scale == pytest.approx(1, rel=0.01)
    fixed = dc.apply_scale(b, forward)
    assert dc.estimate_scale(a, fixed).scale == pytest.approx(1, rel=1e-9)
    assert fixed["rho_msis"].equals(b["rho_msis"])
    assert not fixed["rho"].equals(b["rho"])


def test_a_wrong_model_scale_height_is_covered_by_the_interval():
    a = air(orbit(60, 262, 96.7, 0, 0.0), 1.0, 1, model_h=TRUE_H * 1.08)
    b = air(orbit(60, 285, 87.3, 40, 1.0), 1 / 1.15, 2, model_h=TRUE_H * 1.08)
    est = dc.estimate_scale(a, b)
    assert abs(np.log(est.scale / 1.15)) > 3 * est.sigma_stat  # the scatter alone misses it
    assert est.low < 1.15 < est.high


def test_same_orbit_two_processings():
    d = orbit(20, 350, 87.3, 0, 0.0)
    est = dc.estimate_scale(air(d, 1.0, 1), air(d, 0.8, 2))
    assert est.scale == pytest.approx(1.25, rel=0.005)
    assert est.sigma_model == 0 and est.dalt_km == 0


def test_a_factor_that_changes_is_reported():
    d = orbit(40, 350, 87.3, 0, 0.0)
    a, b = air(d, 1.0, 1), air(d, 1.0, 2)
    b.loc[len(b) // 2 :, "rho"] *= 0.9
    est = dc.estimate_scale(a, b)
    assert est.drift_z > 3
    assert est.second_half / est.first_half == pytest.approx(1 / 0.9, rel=0.01)


def test_limits_of_a_conjunction():
    row = {"t": pd.Timestamp("2010-06-01 12:00"), "lat": 0.0, "lon": 179.9, "alt_km": 260.0,
           "rho": 4e-11, "rho_msis": 4e-11}
    a = pd.DataFrame([row])

    def pairs(**change):
        return len(dc.find_conjunctions(a, pd.DataFrame([{**row, **change}])))

    assert pairs() == 1
    assert pairs(lon=-179.9) == 1  # 22 km across the date line
    assert pairs(lon=170.0) == 0  # 1100 km
    assert pairs(t=pd.Timestamp("2010-06-01 12:14")) == 1
    assert pairs(t=pd.Timestamp("2010-06-01 12:16")) == 0
    assert pairs(alt_km=300.0) == 1
    assert pairs(alt_km=320.0) == 0
    assert pairs(rho=0.0) == 0 and pairs(rho=np.nan) == 0


def test_too_few_passes_is_an_error(pair):
    a, b = pair
    early = b[b["t"] < pd.Timestamp("2010-06-06", tz="UTC")]
    with pytest.raises(dc.TooFewConjunctions):
        dc.estimate_scale(a, early)
    with pytest.raises(dc.TooFewConjunctions):
        dc.estimate_scale(a, b.assign(alt_km=500.0))


def test_model_column_is_required(pair):
    a, b = pair
    with pytest.raises(ValueError, match="rho_msis"):
        dc.estimate_scale(a, b.drop(columns="rho_msis"))
