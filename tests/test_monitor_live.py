"""Live solar-wind store, causal F10.7 and the altitude-band offset used for attribution (offline)."""
import numpy as np
import pandas as pd
import pytest

from observatory import kpml
from observatory.deviation import attribute, band_offset_at
from observatory.kp_live import merge_hourly


def test_first_partial_hour_does_not_replace_the_stored_full_hour():
    t = pd.date_range("2026-12-20", periods=6, freq="1h")
    old = pd.DataFrame(dict(V=400.0), index=t[:4])
    new = pd.DataFrame(dict(V=500.0), index=t[2:])                # file starts inside hour 2
    m = merge_hourly(old, new)
    assert list(m.index) == list(t) and m.V.tolist() == [400, 400, 400, 500, 500, 500]


def test_live_and_training_use_the_same_newest_hour():
    """build() at T reads the hour labelled T - 1h; both stores label an hour by its start."""
    t = pd.date_range("2026-11-01", "2026-12-20", freq="1h")
    w = pd.DataFrame(dict(B=5.0, By_gsm=1.0, Bz_gsm=-1.0, V=np.arange(len(t), dtype=float), N=5.0, Pdyn=2.0, Dst=-5.0), index=t)
    T = pd.Timestamp("2026-12-19 03:00")
    kp = pd.Series(2.0, pd.date_range("2026-11-01", T - pd.Timedelta("3h"), freq="3h"))
    X = kpml.build([T], kp, pd.Series(150.0, pd.date_range("2026-11-01", "2026-12-20")), kpml.omni_features(w), with_target=False)
    assert X.V_1.iloc[0] == w.V[T - pd.Timedelta("1h")]
    assert X.kp0.notna().all()


def _rows(lead_scale=1.0):
    return [dict(norad=n, alt_km=420 + n, lead_d=L, dT_km=10.0 * L * lead_scale) for n in range(8) for L in (0.5, 1.0, 2.0)]


def test_band_offset_compares_sets_of_the_same_age():
    assert band_offset_at(_rows(), 424, 1.0)[0] == pytest.approx(10.0)
    assert band_offset_at(_rows(), 424, 2.0)[0] == pytest.approx(20.0)


def test_band_offset_leaves_the_object_out_and_needs_five_others():
    rows = _rows() + [dict(norad=99, alt_km=424, lead_d=1.0, dT_km=900.0)]
    assert band_offset_at(rows, 424, 1.0, norad=99) == (pytest.approx(10.0), pytest.approx(0.0))
    assert band_offset_at(rows[:9], 424, 1.0) == (None, None)
    assert band_offset_at(rows, 800, 1.0) == (None, None)


def test_strong_impulse_with_partial_band_match_is_not_unexplained():
    dev = dict(deviated=True, d_rtn_km=[0.1, 8.0, 0.1])
    a = attribute(dev, 1.0, 5.5, 0.0, impulse=dict(dv_ms=10.0, dv_sigma_ms=0.2), can_manoeuvre=True)
    assert a["cause"] == "manoeuvre"
