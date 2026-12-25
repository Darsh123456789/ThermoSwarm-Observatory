"""observatory.cme_kp: no leakage, components recover known truths, scores mean what they say (offline)."""
import numpy as np
import pandas as pd
import pytest

from observatory import cme_kp as ck
from observatory import solar_features as sf
from observatory.kpml import LEADS_H, omni_features

START, END = pd.Timestamp("2020-01-01"), pd.Timestamp("2021-07-01")
CUTOFF = pd.Timestamp("2021-01-01")
H = pd.Timedelta("1h")


def run(i, completed, arrival, kp=6.0, speed=900.0, glancing=False):
    return dict(sim_id=f"WSA-ENLIL/{i}/1", completed=f"{completed:%Y-%m-%dT%H:%MZ}",
                arrival=f"{arrival:%Y-%m-%dT%H:%MZ}", kp_90=kp, kp_135=kp, kp_180=kp,
                glancing=glancing, speed=speed)


def shock_table(events, delay_h=6.0):
    return sf.normalize_donki("IPS", [
        dict(activityID=f"{t}", eventTime=f"{t:%Y-%m-%dT%H:%MZ}", location="Earth", versionId=1,
             submissionTime=f"{t + delay_h * H:%Y-%m-%dT%H:%MZ}", catalog=sf.CATALOG,
             link=f"https://x/view/IPS/{i}/1") for i, t in enumerate(events)])


def make_inputs(seed=3):
    """Eighteen months with a CME every six days; three in four arrive and bring about the predicted Kp."""
    rng = np.random.default_rng(seed)
    t3, t1 = (pd.date_range(START, END, freq=f, inclusive="left") for f in ("3h", "1h"))
    kp = pd.Series(np.clip(rng.gamma(2.0, 0.9, len(t3)), 0, 5.7), t3)
    runs, events = [], []
    for i, due in enumerate(pd.date_range(START + 5 * 24 * H, END - 5 * 24 * H, freq="6D")):
        due += rng.integers(0, 48) * H
        level = float(rng.integers(3, 9))
        runs.append(run(i, due - 55 * H, due, kp=level, glancing=i % 2 == 1))
        if rng.random() < 0.75:
            hit = (due + rng.normal(0, 8) * H).round("min")
            events.append(hit)
            v = pd.date_range(hit.floor("3h"), periods=8, freq="3h")
            kp.loc[v] = np.clip(level + rng.normal(0, 1, 8), 0, 9)
    n = len(t1)
    wind = pd.DataFrame(dict(B=rng.uniform(2, 12, n), By_gsm=rng.normal(0, 3, n),
                             Bz_gsm=rng.normal(0, 3, n), V=rng.uniform(300, 600, n),
                             N=rng.uniform(1, 15, n), Pdyn=rng.uniform(1, 5, n),
                             Dst=rng.normal(-10, 10, n)), t1)
    days = pd.date_range(START, END, freq="7D", tz="UTC")
    outlook = pd.concat([pd.DataFrame(dict(
        source=f"prf:{i}", issued=d, available_at=d + 24 * H, date=pd.date_range(d, periods=27),
        f107=100.0, ap=rng.uniform(4, 30, 27), kp=3.0)) for i, d in enumerate(days)])
    return ck.Inputs(kp=kp, wind=omni_features(wind), runs=pd.DataFrame(runs),
                     shocks=shock_table(events), outlook=outlook)


@pytest.fixture(scope="module")
def inputs():
    return make_inputs()


@pytest.fixture(scope="module")
def model(inputs):
    return ck.CmeKpModel.fit(inputs, CUTOFF, START)


def altered_after(inputs, T):
    """The same inputs with everything that became known at T or later replaced."""
    kp, wind = inputs.kp.copy(), inputs.wind.copy()
    kp[kp.index >= T - 2 * H] = 9.0                       # interval T-3h ends at T: still allowed
    wind[wind.index >= T] = 5000.0
    runs = inputs.runs.copy()
    late = pd.to_datetime(runs["completed"]).dt.tz_localize(None) >= T
    runs.loc[late, ["kp_90", "kp_135", "kp_180", "speed"]] = [9.0, 9.0, 9.0, 3000.0]
    extra = pd.DataFrame([run(900 + k, T, T + 30 * H + k * 20 * H, 9.0, 3000.0) for k in range(3)])
    shocks = inputs.shocks[inputs.shocks["submission_time"] < T.tz_localize("UTC")]
    fake = shock_table([T - 5 * H, T - 20 * H], delay_h=48).assign(entity_id=["a", "b"])
    outlook = inputs.outlook[inputs.outlook["available_at"] <= T.tz_localize("UTC")]
    newer = outlook.assign(available_at=T.tz_localize("UTC") + H, ap=300.0)
    return ck.Inputs(kp=kp, wind=wind, runs=pd.concat([runs, extra]),
                     shocks=pd.concat([shocks, fake]), outlook=pd.concat([outlook, newer]))


# ------------------------------------------------------------------- leakage

@pytest.mark.parametrize("T", [pd.Timestamp("2021-02-10 06:00"), pd.Timestamp("2021-04-03 21:00")])
def test_forecast_does_not_use_anything_known_later(inputs, model, T):
    issues = pd.date_range(T - 48 * H, T, freq="3h")
    a, b = model.predict(inputs, issues), model.predict(altered_after(inputs, T), issues)
    pd.testing.assert_frame_equal(a, b)
    later = [T + 6 * H]                                   # control: the change does show afterwards
    changed = model.predict(altered_after(inputs, T), later)["p5"]
    assert not np.allclose(model.predict(inputs, later)["p5"], changed)


def test_fit_does_not_use_anything_after_the_cutoff(inputs, model):
    again = ck.CmeKpModel.fit(altered_after(inputs, CUTOFF), CUTOFF, START)
    assert again.describe() == model.describe()


def test_each_fitted_component_is_small(model):
    d = model.describe()
    assert {k: len(v) for k, v in d.items()} == {
        "arrival": 7, "impact": 8, "background": 10, "calibration": 3,
        "thresholds Kp 5": 4, "thresholds Kp 6": 4}


# ------------------------------------------------------------------ CME runs

def test_repeated_runs_are_combined_without_looking_ahead():
    t = pd.Timestamp("2021-01-01")
    d = pd.DataFrame([run(1, t, t + 50 * H, 4), run(2, t + 5 * H, t + 58 * H, 8),
                      run(3, t + 6 * H, t + 90 * H, 5, glancing=True),
                      run(4, t + 100 * H, t + 95 * H, 9)])          # completed after its arrival
    s = ck.combine_runs(d)
    assert s["cme"].tolist() == [0, 0, 1] and s["runs"].tolist() == [1, 2, 1]
    assert s["arrival"].tolist() == [t + 50 * H, t + 54 * H, t + 90 * H]
    assert s["kp"].tolist() == [4, 6, 5]
    assert s["until"].iloc[0] == t + 5 * H == s["since"].iloc[1]


def test_missing_kp_in_a_rerun_keeps_the_earlier_value():
    t = pd.Timestamp("2021-01-01")
    s = ck.combine_runs(pd.DataFrame([run(1, t, t + 50 * H, 7), run(2, t + H, t + 50 * H, np.nan)]))
    assert s["kp"].tolist() == [7, 7]


# ---------------------------------------------------------------- components

def test_arrival_model_recovers_miss_bias_and_spread():
    rng = np.random.default_rng(0)
    start, n = pd.Timestamp("2000-01-01"), 1500
    due = pd.DatetimeIndex(start + np.arange(1, n + 1) * pd.Timedelta("7D"))
    glancing = np.arange(n) % 2 == 1
    states = pd.DataFrame(dict(cme=range(n), arrival=due, glancing=glancing))
    came = rng.random(n) > np.where(glancing, 0.5, 0.2)
    error = np.where(glancing, rng.logistic(-3, 7, n), rng.logistic(4, 5, n))
    end = due[-1] + pd.Timedelta("7D")
    noise = start + pd.to_timedelta(rng.uniform(0, (end - start) / H, 500), unit="h")
    events = (due + pd.to_timedelta(error, unit="h"))[came].append(noise).sort_values()
    m = ck.ArrivalModel().fit(states, pd.DataFrame(dict(event=events)), start, end)
    assert m.miss[False] == pytest.approx(0.2, abs=0.06)
    assert m.miss[True] == pytest.approx(0.5, abs=0.08)
    assert (m.bias[False], m.bias[True]) == (pytest.approx(4, abs=1.2), pytest.approx(-3, abs=2))
    assert (m.scale[False], m.scale[True]) == (pytest.approx(5, abs=0.8), pytest.approx(7, abs=1.2))
    assert m.rate * 24 == pytest.approx(500 / (n * 7), rel=0.25)


def test_arrival_probability_updates_with_what_was_seen(model):
    none = np.array([])
    w = lambda gap, seen=none: model.arrival.weights([gap], False, [seen])[0].sum()
    assert 0 < w(-30.0) < w(-10.0) < w(40.0) < 1          # overdue: a miss becomes likelier
    assert w(2.0, np.array([-1.0])) > w(2.0)              # a shock on time: very likely this CME


def test_impact_grows_with_predicted_kp_and_ends(model):
    lo, hi = (model.impact.kernel(5, k, 800.0, False) for k in (3.0, 8.0))
    assert model.impact.coef[4] > 0 and (hi >= lo).all()
    tau = LEADS_H[None, :] - ck.GRID[:, None]
    assert (hi[(tau <= -3) | (tau >= ck.IMPACT_H)] == 0).all() and hi.max() < 1
    assert (model.impact.kernel(6, 8.0, 800.0, False) <= hi).all()


def test_a_cme_raises_the_risk_around_its_arrival(inputs, model):
    T = pd.Timestamp("2021-03-01")
    without = ck.Inputs(**{**vars(inputs), "runs": inputs.runs.iloc[:0]})
    with_one = ck.Inputs(**{**vars(inputs), "runs": pd.DataFrame([run(1, T - H, T + 36 * H, 8, 1500)])})
    a, b = model.predict(without, [T]), model.predict(with_one, [T])
    assert (a["p5_cme"] == 0).all() and (b["p5"] >= a["p5"] - 1e-12).all()
    assert 33 <= b.loc[b["p5_cme"].idxmax(), "lead"] <= 54
    assert (b["p6"] <= b["p5"]).all() and b["p5"].between(0, 1).all()


# ------------------------------------------------------- thresholds and scores

def test_best_threshold_finds_the_split():
    p = np.r_[np.full(900, 0.05), np.full(100, 0.4)]
    assert 0.05 < ck.best_threshold(p, p > 0.2) <= 0.4


def test_score_level_6_matches_a_direct_count():
    rng = np.random.default_rng(1)
    issue = pd.date_range("2022-01-01", periods=400, freq="3h")
    d = pd.DataFrame(dict(issue=issue, valid=issue + 30 * H, lead=30, y=rng.uniform(0, 9, 400),
                          noaa_kp=rng.uniform(0, 9, 400), p6=rng.random(400)))
    d["warning6"] = d["p6"] > 0.5
    r = ck.score(d, "p6", "warning6", level=6, n_boot=0)["24-48h"]
    assert r["brier"] == pytest.approx(((d["p6"] - (d["y"] >= 6)) ** 2).mean())        # needs no reference: all rows
    d = d[d["issue"] > d["valid"].min()]          # verify() scores rows that persistence can forecast too
    assert r["rows"] == len(d)
    storm = d["y"] >= 6
    assert r["ours"]["table"]["hits"] == (d["warning6"] & storm).sum()
    assert r["reference"]["table"]["false_alarms"] == ((d["noaa_kp"] >= 6) & ~storm).sum()


def test_walk_forward_and_blend_train_on_earlier_years_only(inputs):
    issued = pd.date_range("2020-06-01 00:30", END, freq="12h")
    noaa = pd.concat([pd.DataFrame(dict(issued=t, valid=pd.date_range(t.ceil("3h"), periods=24, freq="3h"),
                                        kp_pred=3.0 + (i % 5))) for i, t in enumerate(issued)])
    data = ck.Inputs(**{**vars(inputs), "noaa": noaa})
    test, models = ck.walk_forward(data, years=[2021], start=START)
    m = ck.CmeKpModel.fit(data, CUTOFF, START)
    assert models[2021].describe() == m.describe() and (test["issue"] >= CUTOFF).all()
    rows = ck.make_rows(data, START, END)
    out = m.predict_rows(data, rows).assign(y=rows["y"])
    out = pd.concat([out, ck.noaa_features(out["issue"], out["valid"], noaa)], axis=1)
    a = ck.add_blend(out, years=[2021])
    changed = out.copy()
    changed.loc[(changed["valid"] >= CUTOFF) & changed["y"].notna(), "y"] = 9.0
    b = ck.add_blend(changed, years=[2021])
    pd.testing.assert_series_equal(a["blend_p5"], b["blend_p5"])
    assert (a["issue"] >= CUTOFF).all() and a["blend_p5"].between(0, 1).all()


def test_unordered_rows_and_off_grid_issues_are_refused(inputs, model):
    rows = ck.make_rows(inputs, "2021-02-01", "2021-02-02")
    with pytest.raises(ValueError, match="every lead"):
        model.predict_rows(inputs, rows.iloc[1:])
    with pytest.raises(ValueError, match="3-hour"):
        ck.make_rows(inputs, issues=["2021-02-01 01:00"])


def test_fill_values_in_omni_kp_are_not_storms(tmp_path):
    t = pd.date_range("2026-12-01", periods=48, freq="1h")
    pd.DataFrame(dict(t=t, Kp=np.where(t < "2026-12-02", 2.0, 9.9), **{
        c: 1.0 for c in ("B", "By_gsm", "Bz_gsm", "V", "N", "T", "Pdyn", "Dst", "F107")})
    ).to_parquet(tmp_path / "omni_hourly.parquet")
    pd.DataFrame(columns=["issued", "valid", "kp_pred"]).to_csv(tmp_path / "swpc_kp_forecasts.csv")
    pd.DataFrame([run(1, t[0], t[9])]).to_csv(tmp_path / "donki_enlil.csv", index=False)
    kp = ck.load_inputs(tmp_path).kp
    assert kp.max() == 2.0 and kp.isna().sum() == 8
