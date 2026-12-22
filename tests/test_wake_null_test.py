"""Tests on synthetic data. Run with: python -m pytest tests/test_wake_null_test.py -v -s"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import binom
from sgp4.api import Satrec, SatrecArray
from wake_synth import DAY0, simulate, to_tles, wake

FAST = wake.Config(draws=999)


def run(seed, effect=0.0, **kw):
    elements, approaches = simulate(seed, effect, **kw)
    return wake.run_test(elements, approaches, replace(FAST, seed=seed))


@pytest.fixture(scope="module")
def null_runs():
    return [run(seed) for seed in range(300)]


@pytest.fixture(scope="module")
def mde(null_runs):
    """Average MDE of the null runs as a sustained normalised rate change."""
    m = [r["minimum_detectable_effect"] for r in null_runs]
    return float(np.mean([x["normalised"] / x["dilution_factor"] for x in m]))


# ------------------------------------------------------------------ building blocks


def test_semi_major_axis_matches_sgp4_and_survives_tle_round_trip():
    elements, _ = simulate(1, n_obj=30, days=5)
    tles = to_tles(elements)
    parsed = wake.parse_elements(tles)
    assert len(parsed) == len(elements)
    sgp4_a = [
        Satrec.twoline2rv(a, b).a * wake.RE72 for a, b in zip(tles.TLE_LINE1, tles.TLE_LINE2)
    ]
    np.testing.assert_allclose(parsed.a_km, sgp4_a, rtol=0, atol=1e-6)
    np.testing.assert_allclose(parsed.a_km, elements.a_km, rtol=0, atol=5e-5)  # 5 cm


def test_misdated_and_corrupt_rows_are_rejected():
    tles = to_tles(simulate(1, n_obj=10, days=3)[0])
    tles.loc[0, "epoch"] += pd.Timedelta(hours=1)
    tles.loc[1, "TLE_LINE2"] = "garbage"
    assert len(wake.parse_elements(tles)) == len(tles) - 2


def _flat_population(jump_m=0.0, slow_from=None):
    """40 objects decaying 50 m/day, noiseless; object 0 is disturbed at day 10.3."""
    t = np.arange(0, 20, 0.5)
    rows = []
    for k in range(40):
        fall = 50.0 * t
        if k == 0:
            fall = fall - jump_m * (t > 10.3)
            if slow_from is not None:
                fall = fall + slow_from * np.maximum(t - 10.3, 0)
        a = wake.RE_EQ + 460 - fall / 1000
        rows.append(pd.DataFrame({"norad": k + 1, "t": DAY0 + t, "a_km": a, "ecc": 0.0}))
    return pd.concat(rows, ignore_index=True)


def test_metric_captures_a_sudden_change_in_full():
    tr = wake.build_tracks(_flat_population(jump_m=-30.0), FAST)
    w = wake.window_change(tr, [0, 1], [DAY0 + 10.3, DAY0 + 10.3], FAST)
    assert w["valid"].all()
    assert w["d"][0] * w["bg"][0] * w["after_d"][0] == pytest.approx(30.0, rel=1e-6)
    assert w["d"][1] == pytest.approx(0.0, abs=1e-6)


def test_metric_dilutes_a_sustained_change_by_the_reported_factor():
    tr = wake.build_tracks(_flat_population(slow_from=10.0), FAST)
    w = wake.window_change(tr, [0], [DAY0 + 10.3], FAST)
    dilution = 1 - w["lag_d"][0] / w["after_d"][0]
    assert w["d"][0] * w["bg"][0] == pytest.approx(10.0 * dilution, rel=1e-6)


def test_manoeuvres_are_flagged_not_measured():
    tr = wake.build_tracks(_flat_population(jump_m=400.0), FAST)
    w = wake.window_change(tr, [0], [DAY0 + 10.3], FAST)
    assert w["flagged"][0] and not w["valid"][0]


def test_exposure_distance_shrinks_with_crowding():
    chosen = {}
    for rate in (0.05, 4.0, 30.0):
        elements, approaches = simulate(3, rate_20km=rate)
        tr = wake.build_tracks(elements, FAST)
        units = wake.approach_units(tr, approaches)
        chosen[rate], _ = wake.choose_distance(tr, units, FAST)
    assert chosen == {0.05: 20.0, 4.0: 2.0, 30.0: 1.0}


def test_cases_are_isolated():
    elements, approaches = simulate(4)
    tr = wake.build_tracks(elements, FAST)
    units = wake.approach_units(tr, approaches)
    cases, _ = wake.matched_sets(tr, units, 2.0, FAST, np.random.default_rng(0))
    assert len(cases) > 100
    near = units[units.miss_km <= 2.0]
    for case in cases.itertuples():
        gaps = np.abs(near.t[near.obj == case.obj] - case.t)
        assert (gaps <= 3).sum() == 1


def test_holm():
    adjusted = wake.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adjusted == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5})


def test_sign_flip_matches_exact_enumeration():
    sums = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    p, _ = wake.sign_flip(sums, 200_000, np.random.default_rng(0))
    assert p == pytest.approx(2 / 32, abs=0.003)


# ----------------------------------------------------------------------- screening


def test_screening_matches_brute_force():
    elements, _ = simulate(5, n_obj=150, days=2, alt=(420.0, 480.0))
    tles = to_tles(elements)
    sc = wake.ScreenConfig()
    found = wake.build_approaches(tles, sc, start_day=DAY0, end_day=DAY0 + 1)

    # same element sets as the screen uses, then every pair on a 5 s grid
    parsed = wake.parse_elements(tles)
    parsed["age"] = (parsed.t - (DAY0 + 0.5)).abs()
    rows = parsed.sort_values("age", kind="stable").drop_duplicates("norad").sort_values("norad")
    sats = [Satrec.twoline2rv(tles.TLE_LINE1[r], tles.TLE_LINE2[r]) for r in rows.row]
    norad = rows.norad.to_numpy()
    jd = wake.JD_T0 + DAY0
    grid = np.arange(-5, 86406, 5.0)
    _, pos, _ = SatrecArray(sats).sgp4(np.full(len(grid), jd), grid / 86400)

    def distance(s, i, j):
        a = np.array(sats[i].sgp4(jd, s / 86400)[1])
        return float(np.linalg.norm(a - np.array(sats[j].sgp4(jd, s / 86400)[1])))

    expected = []
    for i in range(len(sats)):
        gap = np.linalg.norm(pos[i + 1 :] - pos[i], axis=2)
        low = (gap[:, 1:-1] <= gap[:, :-2]) & (gap[:, 1:-1] < gap[:, 2:]) & (gap[:, 1:-1] < 62)
        for dj, k in zip(*np.nonzero(low)):
            j, s = i + 1 + dj, grid[k + 1]
            best = minimize_scalar(
                distance, bounds=(s - 5, s + 5), args=(i, j), method="bounded",
                options={"xatol": 1e-5},
            )  # fmt: skip
            if best.fun < 20 and 0 <= best.x < 86400:
                expected.append((norad[i], norad[j], best.x, best.fun))
    expected = sorted(expected)
    assert len(expected) > 50
    seconds = (wake.to_days(found.tca) - DAY0) * 86400
    got = sorted(zip(found.norad_i, found.norad_j, seconds, found.miss_km))
    assert [g[:2] for g in got] == [e[:2] for e in expected]
    diff = np.array([g[2:] for g in got]) - np.array([e[2:] for e in expected])
    print(f"\n{len(got)} approaches; worst error {np.abs(diff).max(axis=0)} (s, km)")
    assert np.abs(diff[:, 0]).max() < 0.05
    assert np.abs(diff[:, 1]).max() < 0.01


# ---------------------------------------------------------- error rate and power


def test_false_positive_rate_is_alpha(null_runs):
    assert all(r["status"] == "ok" for r in null_runs)
    hits = sum(r["primary"]["p"] < 0.05 for r in null_runs)
    print(f"\nfalse positives: {hits}/{len(null_runs)} = {hits / len(null_runs):.3f}")
    lo, hi = binom.ppf([0.0005, 0.9995], len(null_runs), 0.05)
    assert lo <= hits <= hi
    covered = np.mean([r["primary"]["ci95"][0] <= 0 <= r["primary"]["ci95"][1] for r in null_runs])
    print(f"95% interval covers zero: {covered:.3f}")
    assert covered > 0.90
    assert not any(r["verdict"] == "detection_needs_replication" for r in null_runs)


def test_injected_effect_at_mde_is_detected_with_stated_power(mde):
    runs = [run(1000 + s, mde) for s in range(200)]
    power = np.mean([r["primary"]["p"] < 0.05 for r in runs])
    recovered = np.mean(
        [r["primary"]["estimate"] / r["minimum_detectable_effect"]["dilution_factor"] for r in runs]
    )
    print(f"\ninjected {mde:.4f}; mean recovered {recovered:.4f}; power {power:.3f}")
    assert 0.70 <= power <= 0.90
    assert recovered == pytest.approx(mde, rel=0.15)


def test_large_effect_is_always_found(mde):
    assert all(run(2000 + s, 3 * mde)["primary"]["p"] < 0.05 for s in range(20))


# --------------------------------------------------------------------- end to end


def test_command_line_end_to_end(tmp_path):
    elements, approaches = simulate(7)
    to_tles(elements).to_parquet(tmp_path / "tles.parquet")
    approaches.to_parquet(tmp_path / "approaches.parquet")
    (tmp_path / "plan.md").write_text("plan")
    out = tmp_path / "store" / "wake" / "wake_null_test.json"
    wake.main(
        ["test", "--tles", str(tmp_path / "tles.parquet"), "--plan", str(tmp_path / "plan.md"),
         "--approaches", str(tmp_path / "approaches.parquet"), "--out", str(out)]
    )  # fmt: skip
    result = json.loads(out.read_text())
    assert result["status"] == "ok"
    assert result["config"]["draws"] == 10_000
    assert result["minimum_detectable_effect"]["power_check"] == pytest.approx(0.8, abs=0.05)
    assert result["minimum_detectable_effect"]["ratio_to_predicted_dv"] > 1e6
    print("\n" + json.dumps(result["minimum_detectable_effect"], indent=2))
    print(json.dumps(result["primary"], indent=2))
