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


def test_storm_classifier_parts_thresholds_and_reload(tmp_path):
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    n = 60000                    # the far classifier needs many rows per leaf (min_child_weight)
    X = pd.DataFrame(0.0, index=range(n), columns=kpml.FEATURES_BASE)
    X = X.assign(issue=pd.Timestamp("1980-01-01") + pd.to_timedelta(np.arange(n) * 6, unit="h"),
                 lead=rng.choice(np.arange(0, 72, 3), n).astype(float), a_1=rng.normal(size=n), cme_n=rng.integers(0, 3, n).astype(float))
    X["valid"] = X.issue + pd.to_timedelta(X.lead, unit="h")
    X["y"] = np.clip(2 + 2 * X.a_1 + 0.3 * rng.normal(size=n), 0, 9)
    m = kpml.KpForecaster.train(X, False, n_estimators=60)
    assert len(m.meta["storm_thresholds"]) == 4 and all(0 < t < 1 for t in m.meta["storm_thresholds"])
    assert "cme_n" not in m.meta["quantile_features"]
    p = m.predict(X)
    assert kpml._det(X.y.to_numpy(), np.where(p.storm_warning, 9.0, 0.0), 5.0)["heidke"] > 0.6
    m.save(tmp_path)
    pd.testing.assert_frame_equal(p, kpml.KpForecaster.load(tmp_path).predict(X))


def test_models_saved_before_the_split_still_load():
    from pathlib import Path
    d = Path(__file__).resolve().parents[1] / "models" / "kp" / "A"
    m = kpml.KpForecaster.load(d)
    X = pd.DataFrame(0.0, index=range(3), columns=m.features).assign(lead=[0.0, 12.0, 60.0])
    assert m.predict(X)[["q10", "q50", "q90", "p_storm"]].notna().all().all()
