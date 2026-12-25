"""export_prediction and the 6x6 physics covariance, on an invented satellite (no element sets)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sgp4.api import WGS72, Satrec

from observatory import frames as fr
from observatory import predictor as P
from observatory.ccsds_oem import read_oem, validate_oem
from observatory.export import export_prediction
from observatory.physcov import Floor, covariance, uncertainty

JD0 = 2461395.75  # 2026-12-21 06:00 UTC
FLOOR = Floor({"R": (0.04, 0.04), "T": (0.0, 0.9), "N": (0.09, 0.008)}, {"R": 2.2, "T": 2.2, "N": 0.97})


@pytest.fixture(scope="module")
def fit():
    sat = Satrec()
    sat.sgp4init(WGS72, "i", 99999, JD0 - 2433281.5, 1e-4, 0.0, 0.0, 0.001, 1.0, 0.9, 0.5,
                 15.3 * 2 * np.pi / 1440, 2.0)
    _, r, v = sat.sgp4(JD0, 0.0)
    drivers = lambda unix: (np.full(len(unix), 150.0), np.full(len(unix), 150.0), np.full((len(unix), 7), 7.0))  # noqa: E731
    env = P.Environment(JD0, -3600.0, 27 * 3600.0, sat, drivers)
    a = np.random.default_rng(5).normal(size=(7, 7)) * np.r_[[0.05] * 3, [5e-5] * 3, 0.1][:, None]
    f = P.OrbitFit(JD0, np.r_[r, v], 0.01, a @ a.T, 1.0, env, 0, 0, 0.0)
    f.mult, f.extra = None, None
    return f


def test_covariance_agrees_with_uncertainty(fit):
    tq = np.array([0.0, 3600.0, 43200.0, 86400.0])
    cov = covariance(fit, tq, FLOOR, n_ens=8)
    want = FLOOR.sigma(uncertainty(fit, tq, n_ens=8)["total_no_floor"], tq / 86400)
    np.testing.assert_allclose(np.sqrt(np.einsum("qii->qi", cov)[:, :3]), want, rtol=1e-9)
    s = np.sqrt(np.einsum("qii->qi", cov))
    assert np.linalg.eigvalsh(cov / s[:, :, None] / s[:, None]).min() > -1e-12
    assert np.all(np.diff(s[:, 1]) > 0)
    # after a day the along-track error dominates and is a timing error: dv_R = -w dT
    assert cov[-1, 1, 3] / s[-1, 1] / s[-1, 3] < -0.99


def test_floor_velocity_terms_do_not_change_orbital_energy(fit):
    quiet = SimpleNamespace(**{**vars(fit), "cov": np.zeros((7, 7))})
    cov = covariance(quiet, [0.0], FLOOR, sigma_ln=0.0, n_ens=2)[0]
    r, v = fit.y0[:3], fit.y0[3:]
    w = np.linalg.norm(np.cross(r, v)) / (r @ r)
    grad = np.array([w * np.linalg.norm(r) * w, 0, 0, 0, w * np.linalg.norm(r), 0])  # dE of a circular orbit
    size = np.sqrt((grad**2) @ np.diag(cov))
    assert np.sqrt(max(grad @ cov @ grad, 0)) < 1e-6 * size
    with pytest.raises(ValueError, match="multiples of 60"):
        covariance(fit, [30.0], FLOOR)


@pytest.mark.parametrize("name", ["p.oem", "p.xml"])
def test_export(fit, tmp_path, name):
    path = tmp_path / name
    meta, df, cov = export_prediction(fit, path, "INVENTED 1", "2026-999A", hours=24, floor=FLOOR, n_ens=8)
    assert validate_oem(path) == []
    assert (meta["REF_FRAME"], meta["COV_REF_FRAME"], meta["ORIGINATOR"]) == ("EME2000", "RTN", "THERMOSWARM")
    assert (meta["INTERPOLATION"], meta["INTERPOLATION_DEGREE"]) == ("HERMITE", 7)
    assert df.t.iloc[0] == pd.Timestamp("2026-12-21T06:00", tz="UTC")
    assert (len(df), len(cov), len(meta["COV_EPOCH"])) == (1441, 25, 25)

    times, states = fit.predict(86400.0)
    teme = fr.convert_states(df.iloc[:, 1:], "EME2000", "TEME", df.t, teme_epoch=df.t[0])
    np.testing.assert_allclose(teme, states[:, 0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(cov, covariance(fit, np.arange(25) * 3600.0, FLOOR, n_ens=8), rtol=1e-9)


def test_teme_on_request_is_of_date(fit, tmp_path):
    meta, df, _ = export_prediction(fit, tmp_path / "p.oem", "INVENTED 1", "2026-999A", hours=24,
                                    floor=FLOOR, n_ens=2, ref_frame="TEME")
    assert meta["REF_FRAME"] == "TEME"
    gap = np.linalg.norm(df[["x", "y", "z"]].to_numpy() - fit.predict(86400.0)[1][:, 0, :3], axis=1) * 1e3
    assert gap[0] < 1e-3 and 1 < gap[-1] < 12  # metres; of date against of epoch, one day


def test_uses_the_density_correction_of_the_fit(fit, tmp_path):
    n = len(fit.env.t)
    corrected = SimpleNamespace(**vars(fit), predict=fit.predict)
    corrected.extra = (np.full(n, 1.5), np.full(n, 0.1))
    a = export_prediction(corrected, tmp_path / "a.oem", "X", "UNKNOWN", hours=24, floor=FLOOR, n_ens=4)
    b = export_prediction(fit, tmp_path / "b.oem", "X", "UNKNOWN", hours=24, floor=FLOOR, n_ens=4,
                          mult=np.full(n, 1.5), sigma_ln=0.1)
    c = export_prediction(fit, tmp_path / "c.oem", "X", "UNKNOWN", hours=24, floor=FLOOR, n_ens=4)
    pd.testing.assert_frame_equal(a.df, b.df)
    np.testing.assert_array_equal(a.cov, b.cov)
    assert np.linalg.norm(a.df.iloc[-1, 1:4].to_numpy(float) - c.df.iloc[-1, 1:4].to_numpy(float)) > 0.01


def test_refusals(fit, tmp_path):
    def go(f=fit, name="p.oem", **kw):
        export_prediction(f, tmp_path / name, "X", "UNKNOWN", **{"hours": 1, "floor": FLOOR, "n_ens": 2, **kw})

    with pytest.raises(ValueError, match="horizon_days"):
        go(hours=48)
    with pytest.raises(ValueError, match="step_s"):
        go(step_s=30)
    with pytest.raises(ValueError, match="extensions"):
        go(name="p.csv")
    broken = SimpleNamespace(**{**vars(fit), "cov": np.full((7, 7), np.nan)}, predict=fit.predict)
    with pytest.raises(ValueError, match="no valid covariance"):
        go(broken)
    assert list(tmp_path.iterdir()) == []


def test_default_floor_is_the_calibrated_one(fit, tmp_path):
    out = export_prediction(fit, tmp_path / "p.oem", "X", "UNKNOWN", hours=1, n_ens=2)
    assert np.isfinite(out.cov).all() and read_oem(tmp_path / "p.oem").cov.shape == (2, 6, 6)
