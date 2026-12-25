"""Storm grading, live Kp forecast, catalogue and avoidance plans: failures that look like normal results (offline)."""
import numpy as np
import pandas as pd
import pytest

from observatory import catalog, kp_live, sentinel, stormwatch, swpc
from observatory import config as C
from observatory.stormrule import StormRule, storm_class, storms

STORE = C.STORE
RULE = STORE / "storm" / "storm_rule.json"


# ------------------------------------------------------------------ storm classes: GFZ writes Kp thirds with 3 decimals

@pytest.mark.parametrize("kp, cls", [(4.333, None), (4.667, "G1"), (4.67, "G1"), (5.333, "G1"), (5.667, "G2"), (6.333, "G2"), (6.667, "G3"),
                                     (7.333, "G3"), (7.667, "G4"), (8.333, "G4"), (8.667, "G5"), (9.0, "G5")])
def test_storm_class_uses_the_modules_own_lower_edges(kp, cls):
    """5- is written 4.67 by NOAA and 4.667 by GFZ; both are the lower edge of G1, and so on."""
    assert storm_class(kp) == cls


def test_kp_5_minus_is_a_storm():
    kp = pd.Series(1.0, pd.date_range("2026-01-01", periods=40, freq="3h"))
    kp.iloc[20] = 4.667
    assert len(storms(kp)) == 1
    assert stormwatch.level(4.667) == "WATCH" and stormwatch.level(6.667) == "WARNING"


def test_storm_factor_does_not_vanish_for_old_element_sets():
    """The catalogue keeps sets up to 10 days old and looks 3 days ahead: propagation times reach 13 days."""
    rule = StormRule.from_json(RULE.read_text())
    alts = (400, 500, 600)
    assert max(rule.factor(7.0, a, 7.5)[1] for a in alts) > 1.2
    for a in alts:
        assert rule.factor(7.0, a, 8.5)[1] >= rule.factor(7.0, a, 7.5)[1]


# ------------------------------------------------------------------ live Kp forecast

NOW = pd.Timestamp("2026-12-06 04:10")


@pytest.fixture
def live(tmp_path, monkeypatch):
    """Run kp_live.forecast on synthetic inputs that end `kp_h` and `wind_h` hours before now."""
    monkeypatch.setattr(C, "STORE", tmp_path)

    def run(now=NOW, kp_h=1.0, wind_h=0.5):
        t3 = pd.date_range("2026-10-01", now - pd.Timedelta(hours=3 + kp_h), freq="3h")
        pd.DataFrame(dict(kp=2.0, ap=7.0), index=t3).to_csv(tmp_path / "drivers_3h.csv")
        pd.DataFrame(dict(Ap=7.0, f107=150.0, f107a=150.0), index=pd.date_range("2026-10-01", now)).to_csv(tmp_path / "drivers_daily.csv")
        t1 = pd.date_range("2026-11-01", now - pd.Timedelta(hours=wind_h), freq="1h")
        wind = pd.DataFrame(dict(B=5.0, By_gsm=1.0, Bz_gsm=-1.0, V=400.0, N=5.0, T=1e5, Pdyn=2.0, Dst=-5.0), index=t1)
        monkeypatch.setattr(kp_live, "realtime_hourly", lambda: wind)
        iss = [d + pd.Timedelta(minutes=m) for d in pd.date_range("2026-12-01", now.floor("D")) for m in (30, 750)]
        monkeypatch.setattr(swpc, "forecasts", lambda: pd.DataFrame([dict(issued=i, valid=i.floor("D") + k * pd.Timedelta("3h"), kp_pred=2.0)
                                                                     for i in iss if i <= now for k in range(24)]))
        return kp_live.forecast(now)
    return run


def flagged(run, **k):
    """A missing input must stop the forecast or be named in it."""
    try:
        out = run(**k)
    except ValueError:
        return True
    return "missing_inputs" in out and out.missing_inputs.astype(str).str.len().gt(0).all()


def test_fresh_inputs_are_not_flagged(live):
    assert not flagged(live)


def test_frozen_kp_is_flagged(live):
    assert flagged(live, kp_h=72)


def test_frozen_solar_wind_is_flagged(live):
    assert flagged(live, wind_h=48)


@pytest.mark.parametrize("hour", range(0, 24, 3))
def test_the_noaa_informed_model_is_used_where_noaa_has_a_forecast(live, hour):
    """Model B was trained and scored on every lead that NOAA covers. NOAA never covers all 72 h."""
    out = live(now=pd.Timestamp("2026-12-06") + pd.Timedelta(hours=hour, minutes=40))
    cov = out.noaa_kp.notna()
    assert 16 <= cov.sum() <= 23
    assert (out.model[cov] == "B").all() and (out.model[~cov] == "A").all()


# ------------------------------------------------------------------ catalogue

def _rows(age_d):
    jd = pd.Timestamp.now("UTC").tz_localize(None).to_julian_date() - age_d
    return pd.DataFrame(dict(norad=np.arange(2000), jd=jd))


def test_stale_catalogue_falls_through_to_the_next_provider(monkeypatch):
    monkeypatch.setattr(catalog, "fetch_tracss", lambda: _rows(30))
    monkeypatch.setattr(catalog, "fetch_spacetrack_full", lambda: _rows(0.5))
    assert catalog.fetch_catalog()[0] == "spacetrack"
    assert "old" in " ".join(catalog.LAST_ERRORS)


# ------------------------------------------------------------------ avoidance plans in a storm

def test_avoidance_plan_uses_the_storm_widened_uncertainty(tmp_path, monkeypatch):
    """The plan's covariance must be the one its event was assessed with."""
    import observatory.benchmark
    import observatory.predict_daily as D
    now = pd.Timestamp("2026-12-06")
    ev = pd.DataFrame([dict(i=1, j=2, name_i="A", name_j="B", type_i="PAYLOAD", type_j="DEBRIS", rcs_i="LARGE", rcs_j="LARGE",
                            tca=now + pd.Timedelta("1D"), miss_km=0.02, vrel_kms=10.7, dR_km=0.0, dT_km=0.014, dN_km=0.014, alt_km=500.0,
                            epoch_i=now.to_julian_date() - 0.5, epoch_j=now.to_julian_date() - 0.5, r1=[6878.137, 0, 0], v1=[0, 7.6, 0],
                            r2=[6878.137, 0.014, 0.014], v2=[0, 0, 7.6])])
    ev.attrs["coorbiting"] = []
    monkeypatch.setattr(sentinel, "screen", lambda *a, **k: (ev, 2))
    assessed, used = [], []
    real_assess, real_conj = sentinel.assess, sentinel.Conjunction
    monkeypatch.setattr(sentinel, "assess", lambda *a, **k: assessed.append(real_assess(*a, **k)) or assessed[-1])
    monkeypatch.setattr(sentinel, "Conjunction", lambda *a, **k: used.append(a) or real_conj(*a, **k))
    (tmp_path / "storm").mkdir()
    for f in ("storm_rule.json", "standard_errmodel.json"):
        (tmp_path / "storm" / f).write_text((STORE / "storm" / f).read_text())
    for name, p in dict(OUT="sentinel.json", MAP="map.json", IDS="ids.txt", SUMMARY="s.csv").items():
        monkeypatch.setattr(sentinel, name, tmp_path / p)
    for name, p in dict(STORE="", DOCS="docs").items():
        monkeypatch.setattr(C, name, tmp_path / p)
    monkeypatch.setattr(D, "physics_layer", lambda ev, h, n: (ev, pd.DataFrame(), {}))
    monkeypatch.setattr(D, "deviation_monitor", lambda h, n: ([], {}))
    monkeypatch.setattr(D, "save_fits", lambda f, n: None)
    monkeypatch.setattr(observatory.benchmark, "daily", lambda *a, **k: {})
    from test_sentinel import random_catalog
    out = sentinel.run(now, cat=random_catalog(5, now), kp_storm=8.0)
    assert out["log"]["storm_rule_applied"] and assessed[0].storm_factor_T1[0] > 1.2
    assert np.sqrt(used[0][2][1, 1]) / 1e3 == pytest.approx(assessed[0].sigT1_km[0], rel=1e-6)
