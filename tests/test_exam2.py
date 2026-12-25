"""Second held-out test: scoring rules on synthetic errors."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import exam2 as X                                                          # noqa: E402
import predictor_validation as V                                           # noqa: E402
from observatory import predict_daily as D                                 # noqa: E402
from observatory import predictor as P                                     # noqa: E402
from observatory.blend import Blend                                        # noqa: E402
from observatory.physcov import Floor                                      # noqa: E402
from truth_validation import HOLDOUT_WINDOWS, WINDOWS                      # noqa: E402

LEADS = np.array([0.1, 0.4, 0.8, 1.2, 1.8, 2.5, 3.5, 4.5, 6.0])


def errors(scale, windows, sats=5, epochs=5, seed=0, by_lead=None):
    """dR, dT, dN of one method: `scale` km per day of lead (by_lead multiplies single bins)."""
    rng, rows = np.random.default_rng(seed), []
    for w in windows:
        for s in range(sats):
            for e in range(epochs):
                f = scale * (0.3 + LEADS) * (1 if by_lead is None else by_lead)
                n = rng.normal(size=(3, len(LEADS)))
                rows.append(pd.DataFrame(dict(sat=f"S{s}", window=w[0], kind=w[3], epoch_jd=2461000.0 + e + 50 * windows.index(w),
                                              lead_days=LEADS, dR=0.1 * f * n[0], dT=f * n[1], dN=0.1 * f * n[2])))
    return pd.concat(rows, ignore_index=True)


def parts(tmp, improved=0.6, by_lead=None, drop=None, fail=None):
    allw = WINDOWS + HOLDOUT_WINDOWS
    for fit, sc, seed, bl in (("operational", 0.9, 1, None), ("improved", improved, 2, by_lead)):
        for k, w in enumerate(allw):
            if (fit, k) == drop:
                continue
            a = errors(1.0, [w], seed=100 + k).assign(variant="sgp4", epoch_jd=lambda d: d.epoch_jd + 50 * k)
            p = errors(sc, [w], seed=1000 * seed + k, by_lead=bl).assign(variant="pred_fcst", epoch_jd=lambda d: d.epoch_jd + 50 * k)
            if (fit, k) == fail:
                p = p[p.sat != "S0"]
            pd.concat([a, p]).to_parquet(tmp / f"part_{fit}_w{k}.parquet")
    for f in X.FITS:
        (tmp / P.fit_file("blend", f).name).write_text(Blend([1.0] * 9, "pred_fcst").to_json())
    return tmp


def test_a_better_fit_goes_live_and_a_worse_one_does_not(tmp_path):
    X.merge(parts(tmp_path), tmp_path)
    r = X.score(tmp_path, draws=100)
    assert r["goes_live"] and r["primary"]["improved_minus_operational"]["ci95"][1] < 0
    assert r["primary"]["periods"] == 14
    (tmp_path / "b").mkdir()
    X.merge(parts(tmp_path / "b", improved=0.9), tmp_path / "b")
    assert not X.score(tmp_path / "b", draws=100)["goes_live"]


def test_one_bad_lead_bin_is_enough_to_refuse(tmp_path):
    bad = np.ones(9)
    bad[4] = 2.0
    X.merge(parts(tmp_path, by_lead=bad), tmp_path)
    r = X.score(tmp_path, draws=100)
    assert r["primary"]["improved_minus_operational"]["ci95"][1] < 0
    assert r["lead_bins_worse_by_more_than_5pct"] == [4] and not r["goes_live"]


def test_a_missing_period_stops_the_merge(tmp_path):
    with pytest.raises(ValueError, match="no predictions"):
        X.merge(parts(tmp_path, drop=("improved", 13)), tmp_path)


def test_failed_fits_are_counted(tmp_path):
    X.merge(parts(tmp_path, fail=("improved", 3)), tmp_path)
    r = X.score(tmp_path, draws=20)
    assert r["failed_fits"]["operational"] == []
    assert r["failed_fits"]["improved"] == [dict(sat="S0", window=WINDOWS[3][0], n=5)]


def test_predictions_across_a_burn_are_reported_separately(tmp_path):
    W = X.merge(parts(tmp_path), tmp_path)
    t = pd.Timestamp(W[W.sat == "S1"].epoch_jd.iloc[0] + 1.0 - 2440587.5, unit="D")
    r = X.score(tmp_path, burns=pd.DataFrame(dict(sat=["S1"], start_utc=[t])), draws=20)
    n = r["predictions_spanning_a_burn"]
    x = W[(W.sat == "S1")]
    jd = t.to_julian_date()
    assert n == int(((x.epoch_jd - 3 <= jd) & (x.epoch_jd + x.lead_days > jd)).sum()) > 0
    assert r["secondary"]["without_recorded_burns"]["predictions"] == len(W) - n


def test_freeze_uses_original_periods_only(tmp_path):
    a = errors(1.0, WINDOWS, seed=1).assign(variant="sgp4")
    p = errors(0.5, WINDOWS, seed=2).assign(variant="pred_fcst")
    for c, s in (("R", 0.05), ("T", 0.5), ("N", 0.05)):
        p[f"s_od_{c}"], p[f"s_rho_{c}"] = s * 0.3, s * p.lead_days
    f = tmp_path / "predictor_errors_fcst_improved.parquet"
    pd.concat([a, p]).to_parquet(f)
    r = X.freeze("improved", tmp_path)
    assert r["mean_ratio_to_sgp4"]["blended"] < 0.75 and len(r["weights"]) == 9
    assert (tmp_path / "blend_improved.json").exists() and not (tmp_path / "blend.json").exists()
    Floor.from_json((tmp_path / "floor_improved.json").read_text())
    h = errors(1.0, [HOLDOUT_WINDOWS[0]]).assign(variant="sgp4")
    pd.concat([a, p, h, h.assign(variant="pred_fcst")]).to_parquet(f)
    with pytest.raises(ValueError, match="original periods"):
        X.freeze("improved", tmp_path)


def test_operational_fit_is_the_default_and_improved_is_the_chosen_experiment():
    assert P.FIT_SETTINGS["operational"] == {} and P.FIT_MODE == "operational"
    import fit_experiment as F
    best = dict(F.CONFIGS["b4_f2"])
    assert best.pop("span_days") == 3.0 == V.SPAN == D.SPAN_D
    assert P.FIT_SETTINGS["improved"] == best
    assert json.loads(P.fit_file("blend", "operational").read_text())["variants"] == ["pred_fcst"]
