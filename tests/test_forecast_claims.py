"""Tests for the reference forecasts, intervals, Holm correction, claims and lead time."""

import math

import numpy as np
import pandas as pd
import pytest

from observatory import forecast_bootstrap as fb
from observatory.forecast_claims import HEADLINE_SCORES, claim, holm
from observatory.forecast_leadtime import episode_onsets, storm_lead_times
from observatory.forecast_verify import _prepare, contingency_scores, verify
from test_forecast_verify import BINS, T0, ar1, make_case, tiny


def mean_of(s):
    return s[..., 1] / s[..., 0]


def heidke_of(s):
    return contingency_scores(*np.moveaxis(s, -1, 0))["heidke"]


# -- references --------------------------------------------------------------

def test_references_by_hand():
    # observed: 2 (before the first issue), then 4, 6, 3; each issue at lead 0
    df, kp = tiny([4, 6, 3], q50=[4, 5, 3], q10=0, q90=9, noaa_kp=[2, 2, 3])
    p = verify(df, kp, climatology_kp=1.0)["lead_bins"]["0-6h"]["point"]
    assert p["ours"]["mae"] == pytest.approx(1 / 3)
    assert p["noaa"]["mae"] == pytest.approx((2 + 4 + 0) / 3)
    assert p["persistence"]["mae"] == pytest.approx((2 + 2 + 3) / 3)
    assert p["climatology"]["mae"] == pytest.approx((3 + 5 + 2) / 3)


def test_persistence_uses_only_finished_intervals():
    df, kp = make_case(20, days=20)
    changed = kp.copy()
    changed.iloc[80:] = 0.0  # everything from the interval of issue 10 onwards
    issue = kp.index[80]
    one = df[df["issue"] == issue]
    before = _prepare(one, kp, 1.0)[0]["persistence"]
    after = _prepare(one, changed, 1.0)[0]["persistence"]
    assert (before == after).all() and before.iloc[0] == kp.iloc[79]


def test_persistence_carries_at_most_two_further_intervals():
    df, kp = make_case(21, days=20)
    one = df[df["issue"] == kp.index[80]]
    kp.iloc[78:80] = np.nan
    assert _prepare(one, kp, 1.0)[0]["persistence"].iloc[0] == kp.iloc[77]
    kp.iloc[77] = np.nan
    out, counts, _ = _prepare(one, kp, 1.0)
    assert out["persistence"].isna().all() and not out["paired"].any()
    assert counts["n_unpaired_no_persistence"] == len(one)


def test_all_references_share_rows():
    df, kp = make_case(22, days=80)
    df.loc[::3, "noaa_kp"] = np.nan
    a = verify(df, kp, n_boot=0)["lead_bins"]["24-48h"]
    keep = df["noaa_kp"].notna()
    b = verify(df[keep], kp, n_boot=0)["lead_bins"]["24-48h"]
    assert a["point"] == b["point"] and a["point"]["n_rows"] < a["n_rows"]


# -- bootstrap ---------------------------------------------------------------

@pytest.mark.parametrize("f, k", [(mean_of, 2), (heidke_of, 4)])
def test_gradient_is_exact_and_influence_sums_to_zero(f, k):
    rng = np.random.default_rng(0)
    cols = rng.integers(1, 9, (50, k)).astype(float)
    s = cols.sum(axis=0)
    step = 1e-4
    ref = [(f(s + step * e) - f(s - step * e)) / (2 * step) for e in np.eye(k)]
    np.testing.assert_allclose(fb.gradient(f, s), ref, rtol=1e-5)
    assert fb.influence(f, cols).sum() == pytest.approx(0, abs=1e-8)


def test_interval_matches_explicit_resampling():
    rng = np.random.default_rng(1)
    slot = np.sort(rng.integers(0, 640, 900))
    slot[[0, -1]] = 0, 639
    x = rng.normal(0.3, 1, 900)
    b = fb.BlockBootstrap(T0 + pd.to_timedelta(3 * slot, unit="h"), 200, 5)
    out = b.interval(np.column_stack([np.ones(900), x]), mean_of)
    length = out["block_days"] * 8
    num, den = (np.bincount(slot, w, 640) for w in (x, np.ones(900)))
    mean = x.mean()

    def block(s):
        i = np.arange(s, s + length) % 640
        return num[i].sum(), den[i].sum()

    se = math.sqrt(sum((n - mean * d) ** 2 for n, d in map(block, range(640)))
                   / length) / 900
    t = []
    for starts in b.starts(length):
        parts = np.array([block(s) for s in starts])
        m = parts[:, 0].sum() / parts[:, 1].sum()
        rep = math.sqrt(((parts[:, 0] - m * parts[:, 1]) ** 2).sum()) / parts[:, 1].sum()
        t.append(abs(m - mean) / rep)
    q = np.quantile(t, 0.95, method="higher")
    assert out["ci95"] == pytest.approx([mean - q * se, mean + q * se], rel=1e-6)


def test_block_length_grows_with_persistence():
    rng = np.random.default_rng(2)
    short = np.median([fb.politis_white(ar1(rng, 700, 0.1)) for _ in range(20)])
    long = np.median([fb.politis_white(ar1(rng, 700, 0.8)) for _ in range(20)])
    # theory for AR(1): (2 G^2 / D)^(1/3) n^(1/3), G/g = 2 phi / (1 - phi^2)
    theory = (1.5 * (2 * 0.8 / 0.36) ** 2 * 700) ** (1 / 3)
    assert short < 5 and long == pytest.approx(theory, rel=0.35)


@pytest.mark.parametrize("persistent", [False, True])
def test_interval_coverage(persistent):
    # nominal 95%; the method this replaced gave 90-93% here
    miss = []
    for seed in range(400):
        df, kp = make_case(30000 + seed, persistent=persistent)
        g = df[df["lead"] >= 48]
        y = kp.reindex(g["valid"]).to_numpy()
        d = (g["q50"] - y).abs() - (g["noaa_kp"] - y).abs()
        ci = fb.BlockBootstrap(g["valid"], 300, seed).interval(
            np.column_stack([np.ones(len(d)), d]), mean_of)["ci95"]
        miss.append(ci[0] > 0 or ci[1] < 0)
    assert np.mean(miss) < 0.08  # 0.05 + 2.75 standard errors


def test_rarely_defined_score_has_no_interval():
    # hit rate when all events sit in one short stretch: most resamples miss it
    n = 800
    event = np.zeros(n)
    event[100:106] = 1
    hit = event * (np.arange(n) % 2)
    out = fb.BlockBootstrap(pd.date_range(T0, periods=n, freq="3h"), 200, 0).interval(
        np.column_stack([event, hit]), mean_of)
    assert out["ci95"] is None and "undefined" in out["reason"]


# -- Holm and claims ---------------------------------------------------------

def test_holm_by_hand():
    # sorted .01 .02 .03 .04 -> x4 .04, x3 .06, x2 .06, x1 .04 -> monotone
    assert holm([0.04, 0.01, 0.03, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert holm([0.01, None]) == pytest.approx([0.02, 1.0])
    assert holm([]) == []


def result_with(**change):
    row = {"name": "x", "estimate": -0.2, "higher_is_better": False,
           "ci95": [-0.3, -0.1], "p_holm": 0.01, "p_long_lag_holm": 0.02,
           "n_episodes": 12} | change
    return {"headline": {"alpha": 0.05, "min_episodes": 10, "scores": [row]}}


@pytest.mark.parametrize("change, expected", [
    ({}, "better"),
    ({"p_holm": 0.06}, "not shown"),
    ({"p_long_lag_holm": 0.06}, "not shown"),
    ({"p_long_lag_holm": None}, "not shown"),
    ({"ci95": [-0.3, 0.01]}, "not shown"),
    ({"ci95": None}, "not shown"),
    ({"n_episodes": 9}, "not shown"),
    ({"estimate": 0.2, "ci95": [0.1, 0.3]}, "worse"),
    ({"estimate": 0.2, "ci95": [0.1, 0.3], "n_episodes": 0}, "worse"),
    ({"estimate": 0.2, "ci95": [0.1, 0.3], "higher_is_better": True}, "better"),
])
def test_claim_needs_every_condition(change, expected):
    r = result_with(**change)
    assert claim(r) == {"x": expected}
    full = claim(r, reasons=True)["x"]
    assert full["claim"] == expected
    assert bool(full["why_not"]) == (expected == "not shown")


def test_claims_end_to_end():
    said = claim(verify(*make_case(1, sd_ours=0.4, sd_noaa=1.0), n_boot=500))
    assert list(said) == [f"{s} {b} vs {r}" for s, b, r in HEADLINE_SCORES]
    assert all(said[f"mae {b} vs noaa"] == "better" for b in BINS)
    said = claim(verify(*make_case(1, sd_ours=1.0, sd_noaa=0.4), n_boot=500))
    assert all(said[f"mae {b} vs noaa"] == "worse" for b in BINS)


def test_untestable_scores_stay_in_the_family():
    df, kp = make_case(23, days=80)
    kp = kp.clip(upper=4)  # no storms: every Heidke score is unavailable
    r = verify(df, kp, n_boot=100)["headline"]
    assert r["family_size"] == len(HEADLINE_SCORES) == 20
    best = min((s for s in r["scores"] if s["p_value"] is not None),
               key=lambda s: s["p_value"])
    assert best["p_holm"] == pytest.approx(min(1, 20 * best["p_value"]))
    assert all(s["p_value"] is None for s in r["scores"] if s["score"] == "heidke_kp5")


def test_custom_headline_is_flagged_and_checked():
    df, kp = make_case(24, days=80)
    r = verify(df, kp, n_boot=0, headline=[("mae", "0-6h", "noaa")])["headline"]
    assert r["family_size"] == 1 and not r["is_default_list"]
    with pytest.raises(ValueError, match="headline"):
        verify(df, kp, n_boot=0, headline=[("mae", "0-6h", "nobody")])


def test_kp_significance_script_gives_one_verdict_per_headline_score():
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from kp_significance import summarise
    df, kp = make_case(1, sd_ours=0.4, sd_noaa=1.0)
    out = summarise(df.assign(y=kp.reindex(df["valid"]).to_numpy()), n_boot=200)
    json.dumps(out, allow_nan=False, default=float)
    assert len(out["claims"]) == 20
    assert out["claims"]["mae 0-6h vs noaa"]["claim"] == "better"
    assert out["lead_bins"]["0-6h"]["mae"]["ours_minus_noaa"] < 0


# -- storm lead time ---------------------------------------------------------

def lead_case(warn_issues, onset=60, step=2, drop=()):
    """One storm at slot ``onset``; issues every ``step`` slots, leads 0-69 h.

    warn_issues: name -> issue slots that forecast a storm at the onset interval.
    """
    t = pd.date_range(T0, periods=120, freq="3h")
    kp = pd.Series(2.0, index=t)
    kp.iloc[onset:onset + 3] = 6.0
    pairs = [(i, i + k) for i in range(20, 90, step) if i not in drop for k in range(24)]
    rows = pd.DataFrame({"issue": [t[i] for i, _ in pairs],
                         "valid": [t[v] for _, v in pairs]})
    warnings = {k: [v == onset and i in w for i, v in pairs]
                for k, w in warn_issues.items()}
    return storm_lead_times(rows, kp, warnings, 5.0)


def test_lead_time_counts_only_the_warning_that_was_kept():
    r = lead_case({
        "kept": {52, 54, 56, 58},       # unbroken from 24 h before
        "dropped": {42, 44, 46, 56, 58},  # early warning withdrawn, back at 12 h
        "withdrawn": {42, 44, 46},      # nothing standing at onset
        "late": {60, 62},               # only once the storm had begun
        "never": set()})
    e = r["episodes"][0]
    assert r["n_episodes"] == 1
    assert e["lead_h"] == {"kept": 24, "dropped": 12, "withdrawn": None,
                           "late": None, "never": None}
    s = r["summary"]
    assert s["dropped"]["kept_earlier"] == 1 and s["kept"]["same"] == 1
    assert s["kept"]["fraction_warned"] is None  # one episode is not a rate


def test_lead_time_survives_one_skipped_issue_and_marks_the_horizon():
    r = lead_case({"a": set(range(20, 60))}, drop={54})
    e = r["episodes"][0]
    # slot 38 (66 h before) is the first issue whose 69 h reach the onset interval
    assert e["lead_h"]["a"] == 66
    gap = lead_case({"a": set(range(20, 60))}, drop=set(range(44, 54)))
    e = gap["episodes"][0]
    assert e["lead_h"]["a"] == 18 and e["at_least"]["a"]


def test_lead_time_tolerates_timing_errors_up_to_six_hours():
    t = pd.date_range(T0, periods=100, freq="3h")
    kp = pd.Series(2.0, index=t)
    kp.iloc[60] = 5.0
    rows = pd.DataFrame({"issue": [t[50]] * 24 + [t[58]] * 24,
                         "valid": list(t[50:74]) + list(t[58:82])})
    at = pd.DatetimeIndex(rows["valid"])
    r = storm_lead_times(rows, kp, {"near": at == t[62], "far": at == t[63]}, 5.0)
    assert r["episodes"][0]["lead_h"] == {"near": 6.0, "far": None}


def test_episode_onsets():
    t = pd.date_range(T0, periods=80, freq="3h")
    kp = pd.Series(1.0, index=t)
    kp.iloc[[3, 20, 21, 28, 40]] = 5.0  # 28 is 21 h after 21; 40 is 36 h after 28
    assert list(episode_onsets(kp, 5.0)) == [t[20], t[40]]  # t[3]: too little history
    kp.iloc[35] = np.nan
    assert list(episode_onsets(kp, 5.0)) == [t[20]]


def test_persistence_never_warns_before_an_onset():
    out = verify(*make_case(25), n_boot=0)["storm_lead_time"]
    assert out["n_episodes"] > 5
    assert out["summary"]["persistence"]["n_warned"] == 0
