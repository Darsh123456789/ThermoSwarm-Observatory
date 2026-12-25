"""Tests for the anytime-valid monitor."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from observatory import forecast_monitor as fm
from observatory.forecast_monitor import monitor
from observatory.forecast_verify import LEAD_BINS, _prepare
from test_forecast_verify import T0, make_case

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kp_verify_calibration import YEARS2, errors, ever_claimed              # noqa: E402


def test_e_value_equals_bayes_factor_integral():
    # noncentral t density averaged over delta ~ N(0, g), over the central t density
    x = np.array([0.3, -0.1, 0.8, 0.5, 0.9, 0.2])
    n = len(x)
    t = math.sqrt(n) * x.mean() / x.std(ddof=1)
    top = integrate.quad(
        lambda d: stats.nct.pdf(t, n - 1, math.sqrt(n) * d)
        * stats.norm.pdf(d, scale=math.sqrt(fm.PRIOR_G)), -8, 8)[0]
    assert fm.log_e_process(x)[-1] == pytest.approx(
        math.log(top / stats.t.pdf(t, n - 1)), abs=1e-6)


def test_e_process_is_a_fair_bet_and_obeys_ville():
    x = np.random.default_rng(0).normal(0, 3.7, (40_000, 50))
    log_e = fm.log_e_process(x)
    # mean 1 under the null at every n (checked early, before the mean is carried
    # by outcomes too rare to sample)
    for n in (2, 3, 4):
        e = np.exp(log_e[:, n - 1])
        assert e.mean() == pytest.approx(1, abs=4 * e.std() / 200)
    ever = (log_e.max(axis=1) >= math.log(20)).mean()
    assert 0.01 < ever < 0.05


def test_confidence_sequence_inverts_the_test():
    x = np.random.default_rng(1).normal(0.4, 1, 30)
    lo, hi = fm.confidence_sequence(x)
    for edge in (lo, hi):
        assert fm.log_e_process(x - edge)[-1] == pytest.approx(math.log(20))
    assert fm.confidence_sequence(x[:2]) is None


def test_degenerate_blocks():
    assert (fm.log_e_process(np.zeros(5)) == 0).all()
    assert np.isfinite(fm.log_e_process(np.ones(5))).all()


def test_blocks_share_no_verifying_interval():
    issue = pd.date_range(T0, periods=8 * 60, freq="3h")
    hours = ((issue - T0) / pd.Timedelta("1h")).to_numpy()
    inside = hours % (24 * fm.CYCLE_DAYS) < 24 * fm.BLOCK_DAYS
    cycle = hours // (24 * fm.CYCLE_DAYS)
    for c in range(3):
        last_verified = issue[inside & (cycle == c)].max() + pd.Timedelta("72h")
        assert last_verified <= issue[cycle == c + 1].min()


def test_block_means_by_hand():
    issue = pd.date_range(T0, periods=45, freq="D")
    d = np.arange(45.0)
    now = T0 + pd.Timedelta("45D")
    x = fm.block_means(d, issue, T0, now)
    # days 0-11, 15-26, 30-41; days 12-14 etc. are the gaps
    assert x.to_dict() == {0: 5.5, 1: 20.5, 2: 35.5}
    early = fm.block_means(d, issue, T0, now - pd.Timedelta("3h"))
    assert list(early.index) == [0, 1]
    thin = np.ones(45, bool)
    thin[15:22] = False  # 5 of 12 issues left in the second block
    assert list(fm.block_means(d[thin], issue[thin], T0, now).index) == [0, 2]


def test_looking_often_gives_the_same_history_as_looking_once():
    """State at any moment depends only on data up to then, and claims stand."""
    df, kp = make_case(2, days=300, sd_ours=0.5, sd_noaa=0.8)
    df["valid_end"] = df["valid"] + pd.Timedelta("3h")
    claimed = {}
    for day in range(15, 301, 5):
        now = T0 + pd.Timedelta(days=day) + pd.Timedelta("6h")
        seen = monitor(df[df["issue"] < now], kp[kp.index < now], start=T0)
        assert seen["n_finished_blocks"] == day // 15
        for s in seen["series"]:
            if s["claimed_at"]:
                assert pd.Timestamp(s["claimed_at"]) <= now
                claimed.setdefault(s["name"], (s["claimed_at"], s["claim"]))
    final = monitor(df, kp, start=T0)
    now = {s["name"]: (s["claimed_at"], s["claim"]) for s in final["series"]
           if s["claimed_at"]}
    assert claimed and all(now[k] == v for k, v in claimed.items())
    assert all("better" == c for k, (_, c) in now.items() if "noaa" in k)


def test_monitor_finds_the_worse_forecaster():
    out = monitor(*make_case(3, days=300, sd_ours=1.0, sd_noaa=0.4))
    said = {s["name"]: s["claim"] for s in out["series"]}
    assert all(v == "worse" for k, v in said.items() if "noaa" in k)
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize("phi", [None, 0.9, 0.98])
def test_false_claims_over_two_years_of_three_hourly_looks(phi):
    """Family of 8 series, forecasters of equal skill, forecasts overlapping 72 h."""
    rng = np.random.default_rng(4)
    n, false = 400, 0
    for _ in range(n):
        ours, a, b = (np.abs(errors(rng, YEARS2, 1, phi)) for _ in range(3))
        d = np.array([(ours - r)[:, lo // 3:hi // 3].mean(axis=1)
                      for lo, hi in LEAD_BINS for r in (a, b)])
        false += ever_claimed(d)[0]
    assert false / n < 0.05


def test_simulation_shortcut_equals_monitor():
    """The rule simulated in scripts/kp_verify_calibration.py is monitor's rule."""
    agree = set()
    for seed, sd in ((5, 0.6), (6, 0.9), (7, 0.62), (8, 0.5)):
        df, kp = make_case(seed, days=300, sd_ours=0.6, sd_noaa=sd)
        kp_before = pd.Series([2.0], index=[T0 - pd.Timedelta("3h")])
        kp = pd.concat([kp_before, kp])
        rows = _prepare(df, kp, 4 / 3)[0]
        d = []
        for lo, hi in LEAD_BINS:
            g = rows[(rows["lead"] >= lo) & (rows["lead"] < hi)]
            x = (g["q50"] - g["obs"]).abs() - (g["noaa"] - g["obs"]).abs()
            daily = x.groupby(g["issue"]).mean().to_numpy()
            d.append(np.repeat(daily, 8))  # daily issues on the 3-hourly grid
        full = monitor(df, kp, start=T0, references=("noaa",))
        claimed = any(s["claimed_at"] for s in full["series"])
        assert ever_claimed(np.array(d))[0] == claimed
        agree.add(claimed)
    assert agree == {True, False}


def test_history_must_reach_back_to_the_start():
    # the live Kp file is a rolling 30-day window; older blocks must not vanish
    df, kp = make_case(8, days=60)
    with pytest.raises(ValueError, match="kp_obs starts"):
        monitor(df, kp[kp.index >= T0 + pd.Timedelta("30D")])


def test_young_record():
    df, kp = make_case(9, days=5)
    out = monitor(df, kp[kp.index < T0 + pd.Timedelta("5D")])
    assert out["n_finished_blocks"] == 0
    assert all(s["claim"] == "not shown yet" and s["e_value"] == 1 for s in out["series"])
