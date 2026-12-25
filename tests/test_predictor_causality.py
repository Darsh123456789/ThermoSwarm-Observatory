"""What a prediction made at time T may know: nothing measured after T, and nothing silently stale (offline)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from observatory import config as C
from observatory import ingest
from observatory import predictor as P
from observatory.drivers import Drivers, parse_swpc_3day

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import density_dataset                                                        # noqa: E402

T3 = pd.date_range("2026-10-01", "2026-12-20 21:00", freq="3h")
TD = pd.date_range("2026-10-01", "2026-12-20")
H3 = pd.Timedelta("3h")
TIMES = ["2026-12-06 00:00", "2026-12-06 00:10", "2026-12-06 10:30", "2026-12-06 23:59"]


def jd(t):
    return pd.Timestamp(t).to_julian_date()


def series(seed=0):
    rng = np.random.default_rng(seed)
    kp = rng.integers(0, 28, len(T3)) / 3
    three = pd.DataFrame(dict(kp=kp, ap=P.kp_to_ap(kp)), index=T3)
    f = rng.uniform(100, 200, len(TD))
    return three, pd.DataFrame(dict(Ap=three.ap.resample("1D").mean(), f107=f, f107a=pd.Series(f).rolling(81, min_periods=1).mean().to_numpy()), index=TD)


def noaa(t):
    """NOAA's 3-day forecast issued at 00:30 UT, last issue before t."""
    t = pd.Timestamp(t)
    iss = t.floor("D") + pd.Timedelta("30min")
    iss = iss if iss <= t else iss - pd.Timedelta("1D")
    valid = pd.date_range(iss.floor("D"), periods=24, freq="3h")
    return pd.DataFrame(dict(issued=iss, valid=valid, kp_pred=np.arange(24) / 3))


MAKERS = {"persistence": lambda d, t: P.drivers_persistence(d, jd(t)), "forecast": lambda d, t: P.drivers_forecast(d, jd(t), noaa(t))}


@pytest.mark.parametrize("t", TIMES)
@pytest.mark.parametrize("make", MAKERS)
def test_drivers_ignore_every_interval_not_finished_at_t(make, t):
    """Kp is labelled by the start of its 3 h and exists only when they are over; F10.7 and Ap by the day."""
    three, daily = series()
    T = pd.Timestamp(t)
    three2, daily2 = three.copy(), daily.copy()
    three2.loc[three2.index + H3 > T] = 9.0, 400.0
    daily2.loc[daily2.index + pd.Timedelta("1D") > T] = 400.0, 300.0, 300.0
    a, b = MAKERS[make](Drivers(three, daily), t), MAKERS[make](Drivers(three2, daily2), t)
    u = np.arange((T - pd.Timestamp("1970-01-01")).total_seconds() - 3 * 86400, (T - pd.Timestamp("1970-01-01")).total_seconds() + 7 * 86400, 3600.0)
    for x, y in zip(a(u), b(u)):
        assert np.array_equal(x, y)


@pytest.mark.parametrize("t", TIMES)
def test_control_the_last_finished_interval_is_used(t):
    three, daily = series()
    T = pd.Timestamp(t)
    three2 = three.copy()
    three2.loc[T.floor("3h") - H3] = 9.0, 400.0
    u = np.array([(T - pd.Timestamp("1970-01-01")).total_seconds() + 3 * 86400])
    assert P.drivers_persistence(Drivers(three2, daily), jd(t))(u)[2][0, 1] == 400


def test_current_interval_takes_noaas_forecast_not_the_later_observation():
    three, daily = series()
    t = "2026-12-06 10:30"
    d = P.drivers_forecast(Drivers(three, daily), jd(t), noaa(t))
    assert d.three.kp[pd.Timestamp("2026-12-06 09:00")] == pytest.approx(1.0)      # 4th value of the forecast


def test_persistence_keeps_todays_storm_in_the_daily_ap():
    """A storm since midnight, prediction at 21:00: the daily Ap held constant must not be yesterday's quiet one."""
    ap = np.where(T3 >= pd.Timestamp("2026-12-06"), 207.0, 4.0)
    three = pd.DataFrame(dict(kp=np.where(ap > 100, 8.0, 1.0), ap=ap), index=T3)
    daily = pd.DataFrame(dict(Ap=three.ap.resample("1D").mean(), f107=150.0, f107a=150.0))
    d = P.drivers_persistence(Drivers(three, daily), jd("2026-12-06 21:00"))
    assert d.daily.Ap[pd.Timestamp("2026-12-07")] > 100


@pytest.mark.parametrize("make", MAKERS)
def test_drivers_that_stopped_days_ago_are_refused(make):
    """A frozen Kp file must not give a normal-looking prediction with week-old space weather."""
    three, daily = series()
    old = Drivers(three[three.index < "2026-12-01"], daily[daily.index < "2026-12-01"])
    with pytest.raises(ValueError):
        MAKERS[make](old, "2026-12-06 10:30")


# ------------------------------------------------------------------ F10.7 81-day mean

def test_live_f107a_is_an_81_day_mean(tmp_path, monkeypatch):
    """GFZ's nowcast file holds about 30 days; the older days must come from what is already stored."""
    days = pd.date_range("2026-08-01", "2026-12-20")
    f107 = pd.Series(np.linspace(200, 80, len(days)), days)
    three = pd.DataFrame(dict(kp=1.0, ap=4.0), index=pd.date_range(days[0], periods=8 * len(days), freq="3h"))
    old = pd.DataFrame(dict(Ap=4.0, f107=f107, f107a=f107.rolling(81, min_periods=27).mean()))
    old.iloc[:-1].to_csv(tmp_path / "drivers_daily.csv")
    three.iloc[:-8].to_csv(tmp_path / "drivers_3h.csv")
    text = "\n".join(f"{d.year} {d.month:02d} {d.day:02d} 1 1.5 1 1 " + "1.000 " * 8 + "4 " * 8 + f"4 50 {f107[d]:.3f} {f107[d]:.3f} 2"
                     for d in days[-30:])

    class Reply:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass
    monkeypatch.setattr(C, "STORE", tmp_path)
    monkeypatch.setattr(ingest.requests, "get", lambda url, **k: Reply(text if url == ingest.GFZ_NOWCAST else ""))
    _, daily, _ = ingest.fetch_drivers()
    assert daily.f107a.iloc[-1] == pytest.approx(f107.iloc[-81:].mean(), abs=0.5)


def test_density_training_uses_only_past_f107():
    """In operation F10.7A is the mean of the 81 days that are over; the model must be trained on the same."""
    three, daily = series()
    T = pd.Timestamp("2026-11-20 06:00")
    df = lambda: pd.DataFrame(dict(t=[T]))
    later = daily.copy()
    later.loc[later.index > T, "f107"] = 400.0
    a, b = density_dataset.add_drivers(df(), three, daily), density_dataset.add_drivers(df(), three, later)
    assert a.f107a.iloc[0] == b.f107a.iloc[0]


# ------------------------------------------------------------------ NOAA forecast that drives the daily storm level

def forecast_text(span, head):
    rows = "\n".join(f"{3 * k:02d}-{(3 * k + 3) % 24:02d}UT       2.00         6.00 (G2)    3.00" for k in range(8))
    return f":Issued: 2026 Dec 30 1230 UTC\nNOAA Kp index breakdown {span}\n\n             {head}\n{rows}\n"


@pytest.mark.parametrize("span, head, first", [("Dec 30-Jan 1 2027", "Dec 30       Dec 31       Jan 01", "2026-12-30"),
                                               ("Dec 31-Jan 2 2027", "Dec 31       Jan 01       Jan 02", "2026-12-31"),
                                               ("Dec 20-Dec 22 2026", "Dec 20       Dec 21       Dec 22", "2026-12-20")])
def test_swpc_forecast_over_new_year_keeps_its_year(span, head, first):
    kp = parse_swpc_3day(forecast_text(span, head))
    assert kp.index[0] == pd.Timestamp(first) and len(kp) == 24
    assert kp[pd.Timestamp(first) + pd.Timedelta("1D")] == 6.0
