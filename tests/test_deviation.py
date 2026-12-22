"""observatory.deviation: test threshold, RTN residuals and attribution (offline, synthetic orbit).

The synthetic truth is SGP4 itself: the fake fit predicts the orbit of one element set, optionally
displaced by a known offset in R, T, N, so the expected residual is known exactly."""
from types import SimpleNamespace

import numpy as np
import pytest
from sgp4.api import Satrec

from observatory import predictor as P
from observatory.deviation import CHI2_99_3, SIG_OBS, attribute, band_offsets, deviation_test, residuals

L1 = "1 25544U 98067A   26340.51782528  .00010000  00000-0  18000-3 0  2927"


def line2(inc=51.6416, argp=130.5360, ma=229.4640):
    """Element set line 2; by default the epoch is at the ascending node (argp + M = 360 deg)."""
    return f"2 25544 {inc:8.4f} 247.4627 0006703 {argp:8.4f} {ma:8.4f} 15.50125391563537"


_S = Satrec.twoline2rv(L1, line2())
EPOCH = _S.jdsatepoch + _S.jdsatepochF


class FakeFit:
    """Stands in for predictor.OrbitFit: jd0, env.t and predict(t_end) -> (times, states (k, 1, 6))."""

    def __init__(self, l2, jd0, offset_rtn=(0, 0, 0), horizon_d=3.0):
        self.s, self.jd0, self.off = Satrec.twoline2rv(L1, l2), jd0, np.asarray(offset_rtn, float)
        self.env = SimpleNamespace(t=np.arange(0, horizon_d * 86400 + 60, 60.0))

    def _pos(self, t):
        jd = self.jd0 + t / 86400
        _, r, v = self.s.sgp4_array(np.floor(jd), jd - np.floor(jd))
        return r + sum(o * u for o, u in zip(self.off, P.rtn(r, v)))

    def predict(self, t_end):
        t = np.arange(0, t_end + 60, 60.0)                                     # starts at the fit epoch
        return t, np.c_[self._pos(t), self._pos(t + 0.5) - self._pos(t - 0.5)][:, None, :]


def one(l2_new=None, offset=(0, 0, 0), lead_d=1.0, l2_fit=None, **kw):
    res = residuals(FakeFit(l2_fit or line2(), EPOCH - lead_d, offset), [(L1, l2_new or line2())], **kw)
    assert len(res) == 1
    return res[0]


# ------------------------------------------------------------------ threshold

def test_threshold_is_the_chi_square_99_percent_point():
    from scipy.stats import chi2
    assert CHI2_99_3 == pytest.approx(chi2.ppf(0.99, df=3), abs=5e-4)
    assert CHI2_99_3 == 11.345


def test_threshold_false_alarm_rate_is_one_percent():
    z = np.random.default_rng(0).standard_normal((200_000, 3))
    assert ((z ** 2).sum(1) > CHI2_99_3).mean() == pytest.approx(0.01, abs=0.001)


def _set(chi2, lead):
    return dict(epoch_jd=100.0 + lead, lead_d=lead, d_rtn_km=np.array([0, lead, 0.0]),
                z_rtn=np.array([0, -np.sqrt(chi2), 0]), chi2=chi2)


def test_deviation_test_boundary_and_empty():
    assert deviation_test([]) == dict(deviated=False, n_sets=0)
    assert deviation_test([_set(11.345, 1)])["deviated"] is False
    assert deviation_test([_set(11.346, 1)])["deviated"] is True


def test_deviation_test_reports_the_first_deviating_set():
    v = deviation_test([_set(1, 0.5), _set(20, 1.0), _set(4, 1.5), _set(100, 2.0)])
    assert v["deviated"] and v["lead_d"] == 1.0 and v["first_epoch_jd"] == 101.0 and v["chi2"] == 20
    assert v["d_rtn_km"] == [0.0, 1.0, 0.0]
    assert v["z_max"] == pytest.approx(10) and v["share_deviating"] == 0.5 and v["n_sets"] == 4


# ------------------------------------------------------------------ residuals

def test_same_orbit_has_zero_residual():
    r = one()
    assert np.abs(r["d_rtn_km"]).max() < 1e-3 and r["chi2"] < 1e-4
    assert r["lead_d"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_offset_appears_on_its_own_axis_with_its_size(axis):
    off = np.zeros(3)
    off[axis] = 2.0
    r = one(offset=off)
    assert np.allclose(np.abs(r["d_rtn_km"]), off, atol=2e-3)
    assert np.allclose(np.abs(r["z_rtn"]), off / SIG_OBS, atol=2e-2)
    assert r["chi2"] == pytest.approx((2.0 / SIG_OBS[axis]) ** 2, rel=5e-3)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_residual_sign_is_observed_minus_predicted(axis):
    """Module docstring: z_c = (observed_c - predicted_c) / sigma."""
    off = np.zeros(3)
    off[axis] = 2.0                                                            # predicted = observed + 2 km
    assert one(offset=off)["d_rtn_km"][axis] == pytest.approx(-2.0, abs=2e-3)


def test_predicted_sigma_adds_in_quadrature_at_the_lead_time():
    seen = []

    def unc(t):
        seen.append(t)
        return np.array([[0.3, 4.0, 0.5]])
    r = one(offset=(0, 5.0, 0), unc_fn=unc)
    assert abs(r["z_rtn"][1]) == pytest.approx(5 / np.hypot(4.0, SIG_OBS[1]), rel=1e-3)
    assert np.allclose(seen[0], 86400, atol=1)


def test_sets_before_the_fit_or_past_its_horizon_are_skipped():
    new = [(L1, line2())]
    assert residuals(FakeFit(line2(), EPOCH), new) == []
    assert residuals(FakeFit(line2(), EPOCH + 0.5), new) == []
    assert residuals(FakeFit(line2(), EPOCH - 1, horizon_d=0.9), new) == []


@pytest.mark.parametrize("minutes", [2, 10, 20])
def test_set_shortly_after_the_fit_epoch_is_not_a_false_deviation(minutes):
    """Samples reach a quarter orbit (23 min) before the set's epoch, i.e. before the prediction starts."""
    r = one(lead_d=minutes / 1440)
    assert np.abs(r["d_rtn_km"]).max() < 0.01
    assert not deviation_test([r])["deviated"]


@pytest.mark.parametrize("arg_lat", [0, 90])
def test_inclination_change_is_detected_wherever_the_epoch_is(arg_lat):
    """0.05 deg of inclination is up to 5.9 km cross-track, 33 sigma, on every orbit."""
    ma = (arg_lat - 130.5360) % 360
    r = one(l2_new=line2(inc=51.6916, ma=ma), l2_fit=line2(ma=ma), lead_d=0.1)
    assert deviation_test([r])["deviated"], r["z_rtn"]


# ------------------------------------------------------------------ band offsets and attribution

def dev(R=0.1, T=8.0, N=0.1):
    return dict(deviated=True, d_rtn_km=[R, T, N])


KICK = dict(dv_ms=5.0, dv_sigma_ms=0.2)


def test_band_offset_is_a_median_that_ignores_one_manoeuvre():
    rows = [dict(alt_km=420, day=0, dT_km=x) for x in (4.0, 5.0, 6.0, 5.0, 500.0)] + [dict(alt_km=530, day=0, dT_km=1.0)]
    b = band_offsets(rows)
    assert b.median_dT_km.tolist() == [5.0, 1.0] and b.mad_dT_km.tolist() == [1.0, 0.0] and b.n.tolist() == [5, 1]
    assert len(band_offsets([])) == 0


def test_whole_band_offset_is_atmosphere_even_with_an_impulse_fit():
    a = attribute(dev(), 1.0, 7.5, 0.5, impulse=KICK, can_manoeuvre=True)
    assert a["cause"].startswith("atmosphere") and 0.8 < a["confidence"] <= 1


@pytest.mark.parametrize("can, want", [(True, "manoeuvre"), (False, "impact or fragmentation"),
                                       (None, "impulse (manoeuvre or impact)")])
def test_impulse_cause_depends_on_the_object(can, want):
    a = attribute(dev(), 1.0, 0.2, 0.3, impulse=KICK, can_manoeuvre=can)
    assert a["cause"] == want and a["confidence"] == pytest.approx(5 / 8)


def test_small_impulse_is_judged_against_the_velocity_floor():
    a = attribute(dev(), 1.0, 0.2, 0.3, impulse=dict(dv_ms=2.0, dv_sigma_ms=0.01), can_manoeuvre=True)
    assert a["evidence"]["impulse_snr"] == pytest.approx(2.0) and a["cause"] == "unexplained"


@pytest.mark.parametrize("change", [0.8, -0.8])
def test_drag_change_in_either_direction(change):
    a = attribute(dev(), 1.0, 0.2, 0.3, lnB_change=change, lnB_sigma=0.1)
    assert a["cause"].startswith("drag change") and a["confidence"] == 1.0


@pytest.mark.parametrize("offset", [10.0, -10.0])
def test_plan_departure_in_either_direction(offset):
    a = attribute(dev(), 1.0, 0.2, 0.3, plan_dev_km=offset, plan_sigma_km=1.0)
    assert a["cause"] == "departed from operator plan"


def test_nothing_known_is_unexplained():
    assert attribute(dev(), 1.0) == dict(cause="unexplained", confidence=0.0, evidence={})
    assert attribute(dev(), 1.0, float("nan"), None)["cause"] == "unexplained"


@pytest.mark.parametrize("impulse, want", [(KICK, "manoeuvre"), (None, "unexplained")])
def test_cross_track_deviation_is_not_blamed_on_the_atmosphere(impulse, want):
    """5 km out of plane, nothing along-track, quiet band: density cannot do this."""
    a = attribute(dev(R=0.0, T=0.0, N=5.0), 1.0, 0.0, 0.1, impulse=impulse, can_manoeuvre=True)
    assert a["cause"] == want, a
