"""observatory.kpml.build: no feature may depend on data from the issue time T or later (offline).

Each source is altered on its own from T on and the features must not move. Timestamps follow the
module's inputs: Kp is labelled by the start of its 3-h interval, OMNI by the start of its hour, so
the last usable labels are T-3h and T-1h. Each source also has a control that alters the last usable
value and requires the features to move, so a pass cannot come from a dead input."""
import numpy as np
import pandas as pd
import pytest

from observatory import kpml

START, END = pd.Timestamp("2026-09-01"), pd.Timestamp("2027-01-10")
ISSUES = [pd.Timestamp(x) for x in ("2026-12-10 00:00", "2026-12-10 03:00", "2026-12-10 12:00", "2026-12-31 21:00")]
WIND = ["B", "By_gsm", "Bz_gsm", "V", "N", "Pdyn", "Dst"]
H1, H3, D1 = pd.Timedelta("1h"), pd.Timedelta("3h"), pd.Timedelta("1D")
at_issue = pytest.mark.parametrize("T", ISSUES, ids=lambda t: t.strftime("%m%dT%H"))


class Data:
    """Synthetic raw inputs; every value random, so any use of an altered value shows."""

    def __init__(self):
        rng = np.random.default_rng(7)
        t3, t1, td = (pd.date_range(START, END, freq=f) for f in ("3h", "1h", "1D"))
        self.kp = pd.Series(rng.uniform(0, 9, len(t3)), t3)
        self.f107 = pd.Series(rng.uniform(70, 250, len(td)), td)
        n = len(t1)
        self.wind = pd.DataFrame(dict(B=rng.uniform(2, 20, n), By_gsm=rng.normal(0, 5, n), Bz_gsm=rng.normal(0, 5, n),
                                      V=rng.uniform(300, 800, n), N=rng.uniform(1, 30, n), Pdyn=rng.uniform(1, 10, n),
                                      Dst=rng.normal(-20, 20, n)), index=t1)
        done = pd.date_range(START, END, freq="7h") + pd.Timedelta("11min")
        m = len(done)
        self.cme = pd.DataFrame(dict(completed=done, arrival=done + pd.to_timedelta(rng.uniform(10, 80, m), "h"),
                                     kp_90=rng.uniform(1, 9, m), kp_135=rng.uniform(1, 9, m), kp_180=rng.uniform(1, 9, m),
                                     speed=rng.uniform(300, 2500, m), glancing=rng.random(m) < 0.5))
        iss = pd.date_range(START + pd.Timedelta("30min"), END, freq="12h")
        self.noaa = pd.DataFrame([dict(issued=i, valid=i.floor("D") + k * H3, kp_pred=rng.uniform(0, 9))
                                  for i in iss for k in range(32)])

    def features(self, T, **over):
        g = {**self.__dict__, **over}
        X = kpml.build([T], g["kp"], g["f107"], kpml.omni_features(g["wind"]), g["cme"], g["noaa"])
        return X.drop(columns="y")                                             # y is the target, not a feature


@pytest.fixture(scope="module")
def data():
    return Data()


def same(a, b):
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def moved(a, b):
    return {c for c in a if not a[c].equals(b[c])}


def altered(x, mask, how):
    """x with the masked rows changed (numeric columns) or blanked."""
    x = x.copy()
    x[mask] = x[mask] * 3 + 1000 if how == "changed" else np.nan
    return x


hows = pytest.mark.parametrize("how", ["changed", "blank"])


def test_features_are_populated(data):
    """The leakage tests compare real numbers, not NaN with NaN."""
    for T in ISSUES:
        X = data.features(T)
        assert X[[c for c in kpml.feature_list(X, True) if not c.startswith("noaa")]].notna().all().all()
        assert X.noaa_kp.notna().all() and X.lead.tolist() == list(range(0, 72, 3))


def test_target_and_times_are_not_features(data):
    X = kpml.build([ISSUES[0]], data.kp, data.f107, kpml.omni_features(data.wind), data.cme, data.noaa)
    assert "y" in X and not {"y", "valid", "issue"} & set(kpml.feature_list(X, True))


# ------------------------------------------------------------------ Kp history

@at_issue
@hows
def test_kp_from_issue_time_on_is_not_used(data, T, how):
    same(data.features(T), data.features(T, kp=altered(data.kp, data.kp.index >= T, how)))


@at_issue
def test_kp_control(data, T):
    kp = altered(data.kp, data.kp.index == T - H3, "changed")
    assert moved(data.features(T), data.features(T, kp=kp)) == {"kp0", "kpmax24", "kpmean24"}


@at_issue
def test_kp_history_that_ends_before_issue_time_gives_the_same_features(data, T):
    """How a caller guarantees no leakage: hand over only what exists at T."""
    same(data.features(T), data.features(T, kp=data.kp[data.kp.index < T]))


# ------------------------------------------------------------------ 27-day recurrence

@pytest.mark.parametrize("lead", range(0, 72, 3))
def test_recurrence_is_kp_27_days_before_the_valid_time(data, lead):
    T = ISSUES[1]
    clock = pd.Series((data.kp.index - T) / H1, data.kp.index)                  # value = its own time, h from T
    X = data.features(T, kp=clock)
    src = X.rec27[X.lead == lead].item()
    assert src == lead - 27 * 24
    assert src <= -H3 / H1                                                     # interval over before T


@at_issue
def test_recurrence_does_not_move_with_kp_after_issue_time(data, T):
    a = data.features(T).rec27
    b = data.features(T, kp=altered(data.kp, data.kp.index >= T, "changed")).rec27
    assert len(a) == 24 and a.notna().all() and a.equals(b)


def test_recurrence_without_27_days_of_history_is_missing(data):
    T = START + 26 * D1                                                        # valid - 27 d reaches START at 24 h
    X = data.features(T)
    assert X.rec27[X.lead < 24].isna().all() and X.rec27[X.lead >= 24].notna().all()


# ------------------------------------------------------------------ solar wind

@at_issue
@hows
def test_wind_from_issue_time_on_is_not_used(data, T, how):
    same(data.features(T), data.features(T, wind=altered(data.wind, data.wind.index >= T, how)))


@at_issue
@pytest.mark.parametrize("col", WIND)
def test_each_wind_quantity_alone(data, T, col):
    w = data.wind.copy()
    w.loc[w.index >= T, col] = 1e4
    same(data.features(T), data.features(T, wind=w))


@at_issue
def test_wind_control(data, T):
    w = altered(data.wind, data.wind.index == T - H1, "changed")
    got = moved(data.features(T), data.features(T, wind=w))
    assert {"V_1", "V_3", "V_12", "Bz_gsm_1", "newell_1", "dst", "dst_d6", "vmax24"} <= got


@at_issue
@pytest.mark.parametrize("gap_h", [1, 3, 5])
def test_gap_before_issue_time_is_not_filled_from_the_future(data, T, gap_h):
    """The last gap_h hours before T are missing: what fills them must not come from T or later."""
    w = data.wind.copy()
    w[(w.index >= T - gap_h * H1) & (w.index < T)] = np.nan
    a, b = data.features(T, wind=w), data.features(T, wind=altered(w, w.index >= T, "changed"))
    assert moved(a, b) == set()


# ------------------------------------------------------------------ F10.7

@at_issue
@hows
def test_f107_from_the_issue_day_on_is_not_used(data, T, how):
    """The day's value is measured at 20 UT and labelled by its date: day(T) counts as after T."""
    same(data.features(T), data.features(T, f107=altered(data.f107, data.f107.index >= T.floor("D"), how)))


@at_issue
def test_f107_control(data, T):
    f = altered(data.f107, data.f107.index == T.floor("D") - D1, "changed")
    assert moved(data.features(T), data.features(T, f107=f)) == {"f107"}


# ------------------------------------------------------------------ CME simulations

def cme_at(done, T):
    """A simulation that would dominate every CME feature if it were used."""
    return pd.DataFrame(dict(completed=[done], arrival=[T + 30 * H1], kp_90=[9.0], kp_135=[9.0], kp_180=[9.0],
                             speed=[4000.0], glancing=[True]))


@at_issue
def test_cme_completed_after_issue_time_is_not_used(data, T):
    a, late = data.features(T), data.cme.completed > T
    assert late.any()
    d = data.cme.copy()
    d.loc[late, ["kp_90", "kp_135", "kp_180", "speed"]] = 9999.0
    d.loc[late, "arrival"] = T + 6 * H1
    same(a, data.features(T, cme=d))
    same(a, data.features(T, cme=data.cme[~late]))
    same(a, data.features(T, cme=pd.concat([cme_at(T + pd.Timedelta("1s"), T), data.cme])))


@at_issue
def test_cme_control(data, T):
    d = pd.concat([data.cme, cme_at(T - pd.Timedelta("1s"), T)])
    assert {"cme_kp", "cme_speed", "cme_n"} <= moved(data.features(T), data.features(T, cme=d))


@at_issue
def test_cme_completed_exactly_at_issue_time_is_not_used(data, T):
    """donki_features: 'simulations completed before the issue time'."""
    same(data.features(T), data.features(T, cme=pd.concat([data.cme, cme_at(T, T)])))


# ------------------------------------------------------------------ NOAA forecasts

def noaa_at(issued, T):
    return pd.DataFrame(dict(issued=issued, valid=T + np.arange(24) * H3, kp_pred=99.0))


@at_issue
def test_noaa_issued_after_issue_time_is_not_used(data, T):
    a, late = data.features(T), data.noaa.issued > T
    assert late.any()
    f = data.noaa.copy()
    f.loc[late, "kp_pred"] = 99.0
    same(a, data.features(T, noaa=f))
    same(a, data.features(T, noaa=data.noaa[~late]))
    same(a, data.features(T, noaa=pd.concat([data.noaa, noaa_at(T + pd.Timedelta("1s"), T)])))


@at_issue
def test_noaa_control_latest_earlier_issue_is_used(data, T):
    X = data.features(T, noaa=pd.concat([data.noaa, noaa_at(T - pd.Timedelta("1min"), T)]))
    assert (X.noaa_kp == 99).all() and np.allclose(X.noaa_age_h, 1 / 60)


@at_issue
def test_noaa_issued_exactly_at_issue_time_is_not_used(data, T):
    """Module docstring: 'issued before the forecast time' (noaa_features itself says 'at or before')."""
    same(data.features(T), data.features(T, noaa=pd.concat([data.noaa, noaa_at(T, T)])))


# ------------------------------------------------------------------ all at once

def test_batch_of_issue_times_equals_one_at_a_time(data):
    """Training builds every issue time together: later rows must not leak into earlier ones."""
    X = kpml.build(ISSUES, data.kp, data.f107, kpml.omni_features(data.wind), data.cme, data.noaa).drop(columns="y")
    for T in ISSUES:
        same(X[X.issue == T].reset_index(drop=True), data.features(T))
