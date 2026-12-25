"""The daily run (predict_daily) must compute what scripts/predictor_validation.py scored (offline)."""
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from observatory import config as C
from observatory import physcov
from observatory import predict_daily as D
from observatory import predictor as P
from observatory.drivers import Drivers
from test_sentinel import make_tle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import predictor_validation as V                                              # noqa: E402

LAST = pd.Timestamp("2026-12-06 08:00")
EPOCHS = [LAST - pd.Timedelta(hours=9 * k) for k in range(7)][::-1]
TLES = [make_tle(40000, t, C.RE_KM + 500, 0.001, 87.4, 40, 20, 0) for t in EPOCHS]
FCST = pd.DataFrame(dict(issued=pd.Timestamp("2026-12-06 00:30"), valid=pd.date_range("2026-12-06", periods=24, freq="3h"), kp_pred=2.0))


def drivers():
    t3, td = pd.date_range("2026-10-01", "2026-12-20", freq="3h"), pd.date_range("2026-10-01", "2026-12-20")
    return Drivers(pd.DataFrame(dict(kp=2.0, ap=7.0), index=t3), pd.DataFrame(dict(Ap=7.0, f107=150.0, f107a=150.0), index=td))


class Stop(Exception):
    pass


@pytest.fixture
def calls(monkeypatch):
    """Record the resolved arguments of fit_orbit and uncertainty in both programs."""
    seen, sig = {}, inspect.signature(P.fit_orbit)
    usig = inspect.signature(physcov.uncertainty)

    def fit(*a, **k):
        b = sig.bind(*a, **k)
        b.apply_defaults()
        seen.setdefault("fit", dict(b.arguments))
        grid = np.arange(0, 8 * 86400, 60.0)
        st = np.zeros((len(grid), 1, 6)) + [7000.0, 0, 0, 0, 7.5, 0]
        return SimpleNamespace(extra=(np.ones(5), np.zeros(5)), jd0=LAST.to_julian_date(), B=0.02, rms=1.0, n_obs=1, n_sets=7,
                               y0=np.zeros(6), cov=np.eye(7), env=None, predict=lambda t_end, mult=None: (grid, st))

    def unc(*a, **k):
        b = usig.bind(*a, **k)
        b.apply_defaults()
        seen["unc"] = dict(b.arguments)
        raise Stop
    monkeypatch.setattr(P, "fit_orbit", fit)
    monkeypatch.setattr(physcov, "uncertainty", unc)
    monkeypatch.setattr(D, "_drivers", drivers)
    monkeypatch.setattr(D, "_FCST", FCST)
    monkeypatch.setattr(V, "load_drivers", lambda data: drivers())
    for k, v in dict(ONLY_FCST=True, FCST=FCST, KPML=False, CAL=False, PHYSCOV=True).items():
        monkeypatch.setattr(V, k, v)
    return seen


def daily(seen):
    seen.clear()
    now = LAST.to_julian_date() + 0.2
    try:
        D.fit_object((40000, TLES, now, np.array([now + 1.0])))
    except Stop:
        pass
    return dict(seen)


def validation(seen):
    seen.clear()
    tl = pd.DataFrame(dict(epoch=EPOCHS, TLE_LINE1=[a for a, _ in TLES], TLE_LINE2=[b for _, b in TLES]))
    t = pd.date_range(LAST, LAST + pd.Timedelta("7D"), freq="10min")
    truth = pd.DataFrame(dict(t=t, rx=7000.0, ry=0.0, rz=0.0, vx=0.0, vy=7.5, vz=0.0))
    day = str(LAST.date())
    V.run_one((0, ("w", day, day, "quiet"), "Sat", tl, truth, "", str(ROOT / "models" / "density")))
    return dict(seen)


def test_same_fit_settings(calls):
    a, b = daily(calls)["fit"], validation(calls)["fit"]
    for k in ("tles", "span_days", "iters", "h", "cram", "obs", "sigT_per_day"):
        assert a[k] == b[k], k


def test_same_drag_prior(calls, monkeypatch):
    """With the ESA DISCOS table in place the daily fit gets a prior that was never validated."""
    monkeypatch.setattr(P, "b_prior", lambda norad: (0.02, 0.6))
    a, b = daily(calls)["fit"], validation(calls)["fit"]
    assert (a["B_prior"], a["B_prior_sig"]) == (b["B_prior"], b["B_prior_sig"])


def test_same_ensemble_size(calls):
    """The error floor was calibrated on the spread of the validation's ensemble."""
    assert daily(calls)["unc"]["n_ens"] == validation(calls)["unc"]["n_ens"]


def test_daily_fits_have_as_many_element_sets_as_the_validated_ones():
    """Stored results: the validation fitted every set of 3 days, the daily run one set per day."""
    fits = [f for f in sorted((C.CACHE / "predictor_fits").glob("*.parquet"))
            if pd.read_parquet(f).get("all_sets", pd.Series(False)).eq(True).any()]      # runs that had Space-Track access
    if not fits:
        pytest.skip("no daily fits stored")
    live = pd.read_parquet(max(fits, key=lambda f: f.stem), columns=["n_sets"]).n_sets.dropna()
    E = pd.read_parquet(ROOT / "store" / "predictor" / "predictor_errors_fcst.parquet", columns=["variant", "sat", "epoch_jd", "n_sets"])
    val = E[E.variant == "pred_fcst"].drop_duplicates(["sat", "epoch_jd"]).n_sets
    assert live.median() >= val.quantile(0.05), f"daily median {live.median():.0f}, validation median {val.median():.0f}"


def test_deviation_monitor_tests_the_prediction_that_was_issued(calls, tmp_path, monkeypatch):
    """The fit used the space weather known when it was made (jd_now), not at the element-set epoch."""
    asked = []
    real = P.drivers_forecast

    def record(full, jd0, fc):
        asked.append(jd0)
        return real(full, jd0, fc)
    monkeypatch.setattr(P, "drivers_forecast", record)
    monkeypatch.setattr(D, "FITS", tmp_path)
    now = LAST + pd.Timedelta("20h")
    rec, _ = D.fit_object((40000, TLES, now.to_julian_date(), np.array([])))
    D.save_fits(pd.DataFrame([rec]), now)
    later = LAST + pd.Timedelta("1D")
    new = make_tle(40000, later, C.RE_KM + 500, 0.001, 87.4, 35, 20, 0)
    hist = pd.DataFrame(dict(norad=40000, jd=[t.to_julian_date() for t in EPOCHS + [later]], l1=[a for a, _ in TLES + [new]],
                             l2=[b for _, b in TLES + [new]]))
    monkeypatch.setattr(P, "Environment", lambda *a, **k: (_ for _ in ()).throw(Stop()))
    with pytest.raises(Stop):
        D.deviation_monitor(hist, now + pd.Timedelta("1D"))
    assert asked[1] == pytest.approx(asked[0], abs=1e-6)


def test_fits_are_not_stored_in_the_public_repository():
    """A fit holds the state and drag coefficient at an element set's epoch: Space-Track data in another form."""
    assert not D.FITS.is_relative_to(C.STORE)
