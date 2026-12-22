"""Tests for observatory.forecast_verify on synthetic data with known truth."""

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import signal, stats

import observatory.forecast_verify as fv
from observatory.forecast_verify import verify

T0 = pd.Timestamp("2025-01-01", tz="UTC")
BINS = ("0-6h", "6-24h", "24-48h", "48-72h")


def ar1(rng, n, phi):
    e = rng.standard_normal(n) * math.sqrt(1 - phi**2)
    e[0] = rng.standard_normal()
    return signal.lfilter([1], [1, -phi], e)


def make_case(seed, days=200, sd_ours=0.6, sd_noaa=0.6, phi=0.9,
              persistent=False):
    """Daily issues, leads 0-69 h.

    Default errors accumulate the innovations between issue and valid time, as
    an optimal forecast's do: they grow with lead and issues are dependent only
    through overlap. With ``persistent`` they are AR(1) in valid time, so
    dependence outlives the overlap.
    """
    rng = np.random.default_rng(seed)
    n = days * 8 + 24
    times = pd.date_range(T0, periods=n, freq="3h")
    kp = np.clip(np.round(2.2 * np.exp(0.5 * ar1(rng, n, 0.85)) * 3) / 3, 0, 9)
    issue = np.repeat(np.arange(days) * 8, 24)
    lead = np.tile(np.arange(24), days)
    v = issue + lead

    def forecast(sd):
        if persistent:
            noise = 0.8 * ar1(rng, n, phi)[v] + 0.6 * rng.standard_normal(len(v))
        else:
            eps = rng.standard_normal(n)[v].reshape(days, 24)
            noise = signal.lfilter([math.sqrt(1 - phi**2)], [1, -phi], eps).ravel()
        return np.clip(kp[v] + sd * noise, 0, 9)

    q50, noaa = forecast(sd_ours), forecast(sd_noaa)
    p = stats.norm.sf((5 - q50) / max(sd_ours, 1e-3))
    df = pd.DataFrame({
        "issue": times[issue], "valid": times[v], "lead": lead * 3,
        "q10": q50 - 1.2816 * sd_ours, "q50": q50, "q90": q50 + 1.2816 * sd_ours,
        "p_storm": p, "storm_warning": p > 0.4, "noaa_kp": noaa})
    return df, pd.Series(kp, index=times)


def tiny(obs, **cols):
    """Rows at lead 0, one per 3-hour interval."""
    n = len(obs)
    t = pd.date_range(T0, periods=n, freq="3h")
    base = dict(issue=t, valid=t, lead=0, q10=1.0, q50=2.0, q90=3.0,
                p_storm=0.5, storm_warning=False, noaa_kp=2.0)
    return pd.DataFrame(base | cols, index=range(n)), pd.Series(obs, index=t, dtype=float)


# -- known winner ----------------------------------------------------------

@pytest.mark.parametrize("ours_better", [True, False])
def test_better_forecaster_wins_with_significance(ours_better):
    sds = (0.4, 1.0) if ours_better else (1.0, 0.4)
    out = verify(*make_case(1, sd_ours=sds[0], sd_noaa=sds[1]))
    winner = "ours" if ours_better else "noaa"
    for name in BINS:
        sig = out["lead_bins"][name]["significance"]
        dm = sig["diebold_mariano"]
        assert dm["p_value"] < 0.001
        assert (dm["statistic"] < 0) == ours_better
        for key in ("mae", "rmse"):
            d = sig["bootstrap"]["ours_minus_noaa"][key]
            assert d["excludes_zero"] and d["favours"] == winner
            assert d["ci95"][0] < d["estimate"] < d["ci95"][1]
        for key in ("heidke", "equitable_threat"):
            d = sig["bootstrap"]["ours_minus_noaa"][f"kp5_ours_q50_{key}"]
            assert (d["estimate"] > 0) == ours_better


# -- calibration under the null --------------------------------------------

def test_dm_p_values_uniform_for_equal_forecasters():
    p = {b: [] for b in BINS}
    for seed in range(400):
        out = verify(*make_case(1000 + seed), n_boot=0)
        for b in BINS:
            p[b].append(out["lead_bins"][b]["significance"]
                        ["diebold_mariano"]["p_value"])
    for b, values in p.items():
        values = np.array(values)
        assert stats.kstest(values, "uniform").pvalue > 0.01, b
        assert 0.02 < np.mean(values < 0.05) < 0.09, b


def test_long_lag_p_value_guards_against_persistent_errors():
    short, long = [], []
    for seed in range(300):
        dm = (verify(*make_case(5000 + seed, phi=0.98, persistent=True), n_boot=0)
              ["lead_bins"]["6-24h"]["significance"]["diebold_mariano"])
        assert (dm["hac_lag"], dm["long_lag"]) == (0, 3)
        short.append(dm["p_value"] < 0.05)
        long.append(dm["p_value_long_lag"] < 0.05)
    # nominal 0.05: the overlap-only lag is badly overconfident here, and the
    # long lag removes most, not all, of the excess
    assert np.mean(short) > 0.15
    assert np.mean(long) < 0.6 * np.mean(short)


def test_literally_identical_forecasts_give_no_p_value():
    df, kp = make_case(3)
    df["noaa_kp"] = df["q50"]
    sig = verify(df, kp, n_boot=200)["lead_bins"]["24-48h"]["significance"]
    dm = sig["diebold_mariano"]
    assert dm["mean_loss_difference"] == 0 and dm["p_value"] is None
    assert "identical" in dm["reason"]
    mae = sig["bootstrap"]["ours_minus_noaa"]["mae"]
    assert mae["ci95"] == [0, 0] and not mae["excludes_zero"]


# -- hand calculations -----------------------------------------------------

def test_brier_and_auc_by_hand():
    p, y = [0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]
    # (0.01 + 0.16 + 0.4225 + 0.04) / 4; 3 of 4 event/non-event pairs ordered
    assert fv.brier_score(p, y) == pytest.approx(0.158125)
    assert fv.roc_auc(p, y) == pytest.approx(0.75)


def test_p_storm_section_by_hand():
    p = [0.9, 0.8, 0.7, 0.6, 0.3, 0.4, 0.2, 0.2, 0.1, 0.3]
    df, kp = tiny([6] * 5 + [2] * 5, p_storm=p)
    s = verify(df, kp)["lead_bins"]["0-6h"]["p_storm"]
    # squared errors: events 0.79, non-events 0.34; climatology 0.5 * 0.5
    assert s["brier"] == pytest.approx(0.113)
    assert s["brier_climatology"] == pytest.approx(0.25)
    assert s["brier_skill"] == pytest.approx(1 - 0.113 / 0.25)
    # 4 events beat all 5 non-events; the last beats 3 and ties 1
    assert s["auc"] == pytest.approx(23.5 / 25)
    x = [r["false_alarm_rate"] for r in s["roc"]]
    h = [r["hit_rate"] for r in s["roc"]]
    assert (x[0], h[0], x[-1], h[-1]) == (0, 0, 1, 1)
    assert np.trapezoid(h, x) == pytest.approx(s["auc"])
    rel = s["reliability"]
    assert [r["n"] for r in rel] == [0, 1, 2, 2, 1, 0, 1, 1, 1, 1]
    assert [r["n_events"] for r in rel] == [0, 0, 0, 1, 0, 0, 1, 1, 1, 1]
    assert rel[3]["observed_frequency"] == 0.5
    assert rel[0]["observed_frequency"] is None


def test_supplied_climatology():
    df, kp = tiny([6] * 5 + [2] * 5, p_storm=0.5)
    s = verify(df, kp, climatology=0.1)["lead_bins"]["0-6h"]["p_storm"]
    assert s["brier_climatology"] == pytest.approx((5 * 0.81 + 5 * 0.01) / 10)


def test_contingency_scores_finley_tornadoes():
    s = fv.contingency_scores(28, 72, 23, 2680)
    expected = dict(hit_rate=28 / 51, false_alarm_ratio=0.72, heidke=0.355,
                    peirce=0.523, equitable_threat=0.216)
    for k, v in expected.items():
        assert s[k] == pytest.approx(v, abs=6e-4)


def test_point_scores_by_hand():
    df, kp = tiny([2, 2, 5, 5, 5, 5, 5], q50=[3, 1, 5, 5, 5, 4, 3],
                  q10=0, q90=9, noaa_kp=[2, 2, 5, 5, 5, 5, 7])
    r = verify(df, kp)["lead_bins"]["0-6h"]
    ours = r["point"]["ours"]
    assert ours["mae"] == pytest.approx(5 / 7)
    assert ours["rmse"] == pytest.approx(1.0)
    assert ours["bias"] == pytest.approx(-3 / 7)
    assert ours["mae_storm"] == pytest.approx(3 / 5)
    assert r["point"]["noaa"]["mae"] == pytest.approx(2 / 7)
    assert r["storm_events"]["5"]["ours_q50"]["hit_rate"] == pytest.approx(3 / 5)


# -- probabilistic scores --------------------------------------------------

def test_calibrated_gaussian_scores():
    rng = np.random.default_rng(0)
    mu = rng.normal(0, 3, 200_000)
    y = mu + rng.standard_normal(len(mu))
    z = stats.norm.ppf(0.9)
    q = (mu - z, mu, mu + z)
    # exact CRPS of a perfect N(mu, 1) forecast is 1 / sqrt(pi)
    assert fv.crps_from_quantiles(y, *q).mean() == pytest.approx(
        1 / math.sqrt(math.pi), rel=0.01)
    assert fv.pinball_loss(y, q[1], 0.5).mean() == pytest.approx(
        stats.norm.pdf(0), rel=0.01)
    np.testing.assert_allclose(
        fv.pit_histogram(y, *q)["relative_density"], 1, atol=0.02)


def test_crps_of_point_forecast_is_absolute_error():
    np.testing.assert_allclose(
        fv.crps_from_quantiles([1.0, 5.0], [3, 3], [3, 3], [3, 3]), [2, 2])


def test_pit_splits_ties_in_proportion():
    # y == q10 == q50: PIT interval [0, 0.9], split 1 : 4 : 4
    h = fv.pit_histogram([0.0], [0.0], [0.0], [2.0])
    np.testing.assert_allclose(h["counts"], [1 / 9, 4 / 9, 4 / 9, 0])


def test_interval_coverage_is_closed():
    df, kp = tiny([1, 2, 3, 4, 0], q10=1.0, q90=3.0)
    i = verify(df, kp)["lead_bins"]["0-6h"]["probabilistic"]["interval_80"]
    assert (i["coverage"], i["fraction_below_q10"], i["fraction_above_q90"]) == (
        0.6, 0.2, 0.2)


# -- significance machinery against direct implementations ------------------

def test_dm_matches_textbook_formula():
    rng = np.random.default_rng(5)
    n, h = 120, 3
    d = ar1(rng, n, 0.5) + 0.2
    lag = 3 * (h - 1)
    e = d - d.mean()
    lrv = e @ e / n + 2 * sum(
        (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lag + 1))
    t = d.mean() / math.sqrt(lrv / n)
    t *= math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    out = fv.dm_test(d, pd.date_range(T0, periods=n, freq="D"), 72)
    assert (out["overlap_h_steps"], out["hac_lag"]) == (h, lag)
    assert out["statistic"] == pytest.approx(t)
    assert out["p_value"] == pytest.approx(
        2 * stats.t.sf(abs(t), 1.5 * n / (lag + 1)))


def test_dm_without_overlap_is_a_paired_t_test():
    d = np.random.default_rng(6).normal(0.1, 1, 50)
    out = fv.dm_test(d, pd.date_range(T0, periods=50, freq="D"), 6)
    assert out["hac_lag"] == 0 and out["df"] == 49
    ref = stats.ttest_1samp(d, 0)
    assert out["statistic"] == pytest.approx(ref.statistic)
    assert out["p_value"] == pytest.approx(ref.pvalue)


def test_duplicating_rows_within_issue_adds_no_significance():
    d = np.random.default_rng(7).normal(0.1, 1, 60)
    t = pd.date_range(T0, periods=60, freq="D")
    one = fv.dm_test(d, t, 48)
    many = fv.dm_test(np.repeat(d, 8), t.repeat(8), 48)
    assert many["p_value"] == pytest.approx(one["p_value"])


def test_bootstrap_sums_match_explicit_resampling():
    rng = np.random.default_rng(8)
    slot = np.sort(rng.integers(0, 250, 400))
    slot[[0, -1]] = 0, 249
    x = rng.normal(size=400)
    b = fv.BlockBootstrap(T0 + pd.to_timedelta(slot * 3, unit="h"), 5, 0)
    assert b.reason is None and b.n_blocks == 11
    fast = b.sums(x[:, None])[:, 0]
    for r in range(5):
        drawn = np.concatenate([np.arange(s, s + 24) for s in b.starts[r]])[:250]
        assert fast[r] == pytest.approx(sum(x[slot == s].sum() for s in drawn))


# -- honesty rules ---------------------------------------------------------

def test_identical_rows_and_missing_noaa():
    df, kp = make_case(9)
    df.loc[::3, "noaa_kp"] = np.nan
    a = verify(df, kp, n_boot=50)["lead_bins"]["6-24h"]
    assert a["point"]["n_rows"] == a["n_paired_rows"] < a["n_rows"]
    spoiled = df.copy()
    unpaired = spoiled["noaa_kp"].isna()
    spoiled.loc[unpaired, ["q10", "q50", "q90"]] = 9.0
    b = verify(spoiled, kp, n_boot=50)["lead_bins"]["6-24h"]
    for key in ("point", "storm_events", "significance"):
        assert a[key] == b[key]
    assert a["probabilistic"] != b["probabilistic"]


def test_no_noaa_at_all():
    df, kp = make_case(10)
    df["noaa_kp"] = np.nan
    r = verify(df, kp, n_boot=50)["lead_bins"]["0-6h"]
    assert r["point"]["ours"]["mae"] is None
    assert r["probabilistic"]["crps_approx"] > 0


def test_repeated_forecasts_of_one_storm_are_not_many_events():
    # 4 storm intervals, each forecast from 6 issues inside the 6-24 h bin
    kp = pd.Series(2.0, index=pd.date_range(T0, periods=60, freq="3h"))
    kp.iloc[20:24] = 6.0
    rows = [(kp.index[i], kp.index[i + k], 3 * k)
            for i in range(50) for k in range(2, 8)]
    df = pd.DataFrame(rows, columns=["issue", "valid", "lead"]).assign(
        q10=1.0, q50=2.0, q90=3.0, p_storm=0.2, storm_warning=False, noaa_kp=3.0)
    r = verify(df, kp)["lead_bins"]["6-24h"]
    ev = r["storm_events"]["5"]
    assert ev["events"] == {"n_rows": 24, "n_intervals": 4, "n_episodes": 1}
    for rule in ("ours_q50", "ours_storm_warning", "noaa"):
        assert ev[rule]["n_events"] == 4
        assert all(ev[rule][k] is None for k in fv.EVENT_SCORES)
    assert r["point"]["ours"]["mae"] is not None
    assert r["point"]["ours"]["mae_storm"] is None
    ps = r["p_storm"]
    assert all(ps[k] is None for k in ("brier", "brier_skill", "auc", "roc"))
    assert ps["reliability"][2]["n"] == 300
    assert ps["reliability"][2]["observed_frequency"] is None

    kp.iloc[24] = 5.0
    r = verify(df, kp)["lead_bins"]["6-24h"]
    assert r["storm_events"]["5"]["noaa"]["hit_rate"] == 0
    assert r["storm_events"]["5"]["noaa"]["false_alarm_ratio"] is None  # 0/0
    assert r["storm_events"]["6"]["noaa"]["hit_rate"] is None


def test_short_record_gives_no_inference():
    df, kp = make_case(11, days=8)
    sig = verify(df, kp)["lead_bins"]["0-6h"]["significance"]
    assert sig["diebold_mariano"]["p_value"] is None
    assert sig["bootstrap"]["ours_minus_noaa"]["mae"]["ci95"] is None
    assert sig["bootstrap"]["ours_minus_noaa"]["mae"]["estimate"] is not None


def test_threshold_margin_matches_noaa_labels():
    df, kp = tiny([14 / 3] * 6 + [2.0] * 4)
    literal = verify(df, kp)["lead_bins"]["0-6h"]["storm_events"]["5"]
    noaa = verify(df, kp, threshold_margin=0.34)["lead_bins"]["0-6h"]
    assert literal["events"]["n_intervals"] == 0
    assert noaa["storm_events"]["5"]["events"]["n_intervals"] == 6


# -- interface -------------------------------------------------------------

def test_output_is_strict_json_and_deterministic():
    df, kp = make_case(12, days=60)
    a = verify(df, kp, n_boot=200)
    text = json.dumps(a, allow_nan=False)
    assert json.loads(text) == a
    assert list(a["lead_bins"]) == list(BINS)
    shuffled = verify(df.sample(frac=1, random_state=0), kp, n_boot=200)
    assert json.dumps(shuffled, allow_nan=False) == text


def test_empty_overlap_with_observations():
    df, kp = make_case(13, days=20)
    out = verify(df, kp.iloc[:0])
    json.dumps(out, allow_nan=False)
    assert out["meta"]["n_scored_rows"] == 0


def test_lead_bin_edges():
    df, kp = make_case(14, days=20)
    n = {k: v["n_rows"] for k, v in verify(df, kp, n_boot=0)["lead_bins"].items()}
    assert n == {"0-6h": 40, "6-24h": 120, "24-48h": 160, "48-72h": 160}


def test_naive_times_are_utc():
    df, kp = make_case(15, days=20)
    naive = df.assign(issue=df["issue"].dt.tz_localize(None),
                      valid=df["valid"].dt.tz_localize(None))
    assert verify(naive, kp.tz_localize(None), n_boot=0) == verify(df, kp, n_boot=0)


@pytest.mark.parametrize("column, value, message", [
    ("p_storm", 1.2, "p_storm"),
    ("noaa_kp", -1.0, "noaa_kp"),
    ("q10", 9.5, "cross"),
    ("lead", 48, "disagrees"),
    ("valid", T0 + pd.Timedelta("1h"), "grid"),
    ("storm_warning", None, "storm_warning"),
])
def test_bad_forecasts_are_rejected(column, value, message):
    df, kp = make_case(16, days=5)
    df = df.astype({column: object}) if column == "storm_warning" else df
    df = df.astype({column: float}) if column == "lead" else df
    df.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        verify(df, kp)


def test_missing_sentinel_and_duplicates_are_rejected():
    df, kp = make_case(17, days=5)
    with pytest.raises(ValueError, match="kp_obs"):
        verify(df, kp.where(kp.index != kp.index[3], -1.0))
    with pytest.raises(ValueError, match="duplicate"):
        verify(pd.concat([df, df.iloc[:1]]), kp)
    with pytest.raises(ValueError, match="duplicate"):
        verify(df, pd.concat([kp, kp.iloc[:1]]))
    with pytest.raises(ValueError, match="missing columns"):
        verify(df.drop(columns="q90"), kp)
