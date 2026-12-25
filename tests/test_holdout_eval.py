"""scripts/holdout_eval.py: the interval of the primary result and the handling of missing data (offline)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import holdout_eval as H                                                      # noqa: E402
import predictor_validation as V                                              # noqa: E402
from truth_validation import HOLDOUT_WINDOWS, WINDOWS                         # noqa: E402

LABELS = [w[0] for w in WINDOWS + HOLDOUT_WINDOWS]


def test_new_period_rule_selects_exactly_the_planned_periods():
    w = pd.Series(LABELS)
    new = w.str.startswith("2026-0").to_numpy() & ~w.eq("2026-02 quiet").to_numpy() | w.str.startswith("2026-10").to_numpy()
    assert set(w[new]) == {x[0] for x in HOLDOUT_WINDOWS}


def simulate(rng, n_win=14, n_sat=8, per_bin=4, sd_window=0.3):
    """SGP4 and a predictor of equal accuracy on average, but better or worse in each period as a whole:
    all satellites of a period share its space weather. True mean ratio of medians: 1."""
    nb = len(H.EDGES) - 1
    win, sat, b = (x.ravel() for x in np.meshgrid(np.arange(n_win), np.arange(n_sat), np.repeat(np.arange(nb), per_bin), indexing="ij"))
    s = np.exp(rng.normal(0, 0.5, len(win)))
    p = np.exp(rng.normal(0, 0.5, len(win)) + rng.normal(0, sd_window, n_win)[win])
    return {"sgp4": s, "pred_fcst": p}, b, np.array([f"S{a}|W{c}" for a, c in zip(sat, win)])


def test_interval_covers_the_truth_when_periods_share_their_weather():
    """A 95% interval should contain the true value in about 95% of repeated experiments; 85% is asked here."""
    rng, hit, n = np.random.default_rng(0), 0, 60
    for k in range(n):
        E, b, g = simulate(rng)
        lo, hi = H.summary(E, b, ["pred_fcst"], g, n=150, seed=k)["methods"]["pred_fcst"]["ci95"]
        hit += lo <= 1 <= hi
    assert hit / n >= 0.85, f"the 95% interval contains the truth in {100 * hit / n:.0f}% of experiments"


def _part(path, window, variant):
    n = 30
    pd.DataFrame(dict(sat="Sentinel-2B", window=window, kind="storm", epoch_jd=2461000.5, lead_days=np.linspace(0.1, 6.9, n), variant=variant,
                      dR=0.1, dT=1.0, dN=0.1)).to_parquet(path / f"part_{abs(hash((window, variant)))}.parquet")


def test_merge_accepts_a_complete_set(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "STORE", tmp_path / "out")
    H.STORE.mkdir()
    for w in LABELS:
        for v in H.VARS:
            _part(tmp_path, w, v)
    H.merge(tmp_path)
    assert pd.read_parquet(H.STORE / "holdout_errors.parquet").window.nunique() == 14


def test_merge_refuses_a_missing_period(tmp_path, monkeypatch):
    """The workflow merges even if jobs fail (if: always()); a lost storm must not vanish from the result."""
    monkeypatch.setattr(H, "STORE", tmp_path / "out")
    H.STORE.mkdir()
    for w in LABELS[:-1]:
        for v in H.VARS:
            _part(tmp_path, w, v)
    with pytest.raises((ValueError, AssertionError, SystemExit)):
        H.merge(tmp_path)


def test_failed_fit_stays_visible(monkeypatch):
    """If the Predictor cannot fit an element set, SGP4's row must remain so that the loss can be counted."""
    from test_daily_vs_validation import EPOCHS, FCST, LAST, TLES, drivers
    monkeypatch.setattr(V, "load_drivers", lambda d: drivers())
    for k, v in dict(ONLY_FCST=True, FCST=FCST, KPML=False, CAL=False, PHYSCOV=False).items():
        monkeypatch.setattr(V, k, v)

    def fail(*a, **k):
        raise RuntimeError("no convergence")
    monkeypatch.setattr(V.P, "fit_orbit", fail)
    tl = pd.DataFrame(dict(epoch=EPOCHS, TLE_LINE1=[a for a, _ in TLES], TLE_LINE2=[b for _, b in TLES]))
    t = pd.date_range(LAST, LAST + pd.Timedelta("7D"), freq="10min")
    truth = pd.DataFrame(dict(t=t, rx=7000.0, ry=0.0, rz=0.0, vx=0.0, vy=7.5, vz=0.0))
    ml = str(Path(__file__).resolve().parents[1] / "models" / "density")
    out = V.run_one((0, ("w", str(LAST.date()), str(LAST.date()), "quiet"), "Sat", tl, truth, "", ml))
    assert len(out) and set(out.variant) == {"sgp4"}
