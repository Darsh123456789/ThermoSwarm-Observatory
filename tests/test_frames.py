"""TEME <-> EME2000 / GCRF against published vectors, and covariance rotation."""

import numpy as np
import pandas as pd
import pytest

from observatory import frames as fr
from observatory import jsc_ephem as je

# The same Earth-fixed state, 2004-04-06 07:51:28.386009 UTC, in two publications:
# TEME: Vallado, Crawford, Hujsak & Kelso, AIAA 2006-6753 Rev 2, appendix C.
# GCRF: Vallado, Seago & Seidelmann, "Implementation Issues Surrounding the New IAU Reference
#       Systems for Astrodynamics", LEO case, IAU 2000 CIO series with dX = dY = 0.
T_2004 = "2004-04-06T07:51:28.386009"
TEME_2004 = [5094.18016210, 6127.64465050, 6380.34453270, -4.746131487, 0.785818041, 5.531931288]
GCRF_2004 = [5102.5089592, 6123.0114033, 6378.1369247, -4.743220156, 0.790536498, 5.533755728]

# AIAA 2006-6753 appendix C, satellite 00005, 3 days after its epoch: TEME -> J2000 (IAU 1976/1980
# models without corrections), with TEME of date and with TEME of epoch.
T_2000 = "2000-06-30T18:50:19.733568"
TEME_2000 = [-9060.47373569, 4658.70952502, 813.68673153, -2.232832783, -4.110453490, -3.157345433]
J2000_OF_DATE = [-9059.9415541, 4659.6971990, 813.9569402, -2.233347413, -4.110136158, -3.157394560]
J2000_OF_EPOCH = [-9059.9512027, 4659.6808799, 813.9429664, -2.233335635, -4.110141507, -3.157395929]


def test_published_teme_to_gcrf_within_2_cm():
    got = fr.convert_states([TEME_2004], "TEME", "GCRF", [T_2004])[0]
    np.testing.assert_allclose(got[:3], GCRF_2004[:3], rtol=0, atol=2e-5)
    np.testing.assert_allclose(got[3:], GCRF_2004[3:], rtol=0, atol=2e-9)
    back = fr.convert_states([GCRF_2004], "GCRF", "TEME", [T_2004])[0]
    np.testing.assert_allclose(back[:3], TEME_2004[:3], rtol=0, atol=2e-5)


@pytest.mark.parametrize("epoch, want", [(None, J2000_OF_DATE), ("2000-06-27T18:50:19.733568", J2000_OF_EPOCH)])
def test_published_teme_to_j2000_within_1_m(epoch, want):
    """1 m, not 1 cm: the paper's J2000 comes from the older IAU 1976/1980 models, uncorrected."""
    got = fr.convert_states([TEME_2000], "TEME", "EME2000", [T_2000], teme_epoch=epoch)[0]
    assert np.linalg.norm(got[:3] - want[:3]) < 1e-3
    np.testing.assert_allclose(got[3:], want[3:], rtol=0, atol=5e-7)


def test_of_date_and_of_epoch_differ_by_the_published_23_6_m():
    a = fr.convert_states([TEME_2000], "TEME", "EME2000", [T_2000])
    b = fr.convert_states([TEME_2000], "TEME", "EME2000", [T_2000], teme_epoch="2000-06-27T18:50:19.733568")
    assert np.linalg.norm((a - b)[0, :3]) * 1e3 == pytest.approx(23.6, abs=0.1)


@pytest.fixture
def sample():
    rng = np.random.default_rng(3)
    t = pd.Series(pd.date_range("2026-12-01", "2027-06-01", periods=40, tz="UTC"))
    r = rng.normal(size=(40, 3))
    r *= 7000 / np.linalg.norm(r, axis=1, keepdims=True)
    states = np.hstack([r, rng.normal(size=(40, 3)) * 4.3])
    a = rng.normal(size=(40, 6, 6)) * np.r_[[0.5] * 3, [5e-4] * 3][:, None]
    return t, states, a @ a.transpose(0, 2, 1)


@pytest.mark.parametrize("src", ["EME2000", "GCRF"])
def test_is_the_inverse_of_jsc_ephem(sample, src):
    t, states, _ = sample
    df = pd.DataFrame(states, columns=je.STATE_COLS)
    df.insert(0, "t", t)
    teme = je.to_teme(df, src)[je.STATE_COLS].to_numpy()
    back = fr.convert_states(teme, "TEME", src, t)
    np.testing.assert_allclose(back[:, :3], states[:, :3], rtol=0, atol=2e-6)  # 2 mm
    np.testing.assert_allclose(back[:, 3:], states[:, 3:], rtol=0, atol=3e-7)  # 0.3 mm/s


@pytest.mark.parametrize("src", fr.INERTIAL)
@pytest.mark.parametrize("dst", [*fr.INERTIAL, "RTN"])
def test_covariance_round_trip_and_invariants(sample, src, dst):
    t, states, cov = sample
    there = fr.convert_covariance(cov, src, dst, t, states)
    x = states if dst == "RTN" else fr.convert_states(states, src, dst, t)
    back = fr.convert_covariance(there, dst, src, t, states if dst == "RTN" else None)
    scale = np.sqrt(np.einsum("nii,njj->nij", cov, cov))
    assert np.abs((back - cov) / scale).max() < 1e-12
    np.testing.assert_allclose(np.trace(there[:, :3, :3], axis1=1, axis2=2), np.trace(cov[:, :3, :3], axis1=1, axis2=2))
    assert np.linalg.eigvalsh(there[:, :3, :3]).min() > 0
    # Physical content: RTN covariance does not depend on the inertial frame it is computed in.
    if dst != "RTN":
        a = fr.convert_covariance(cov, src, "RTN", t, states)
        b = fr.convert_covariance(there, dst, "RTN", t, x)
        assert np.abs((a - b) / np.sqrt(np.einsum("nii,njj->nij", a, a))).max() < 1e-12


def test_covariance_matches_rotated_samples():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 6))
    errors = rng.normal(size=(200, 6)) @ a.T
    cov = errors.T @ errors / 200
    t = pd.DatetimeIndex(["2026-12-22"])
    turned = fr.convert_states(errors, "TEME", "GCRF", t.repeat(200))
    np.testing.assert_allclose(fr.convert_covariance(cov[None], "TEME", "GCRF", t)[0], turned.T @ turned / 200, atol=1e-12)


def test_refuses_what_it_does_not_know(sample):
    t, states, cov = sample
    with pytest.raises(ValueError, match="ITRF"):
        fr.rotation("ITRF", "TEME", t)
    with pytest.raises(ValueError, match="needs the object's states"):
        fr.convert_covariance(cov, "RTN", "GCRF", t)
    with pytest.raises(ValueError, match="epochs"):
        fr.convert_covariance(cov, "TEME", "GCRF", t[:5])
