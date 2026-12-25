"""Rotations between TEME, EME2000, GCRF and RTN, for states and covariances.

GCRF -> TEME is the chain of Vallado et al., AIAA 2006-6753 (TEME -> Earth-fixed through
GMST82) joined to the IAU 2006/2000A Earth-fixed -> GCRF chain:

    r_TEME = R3(ERA - GMST82) Q(t) r_GCRF        Q = celestial-to-intermediate matrix

Polar motion cancels exactly. UT1 enters only through ERA - GMST82, which drifts by 0.13
arcsec per day, so UTC is used for UT1 (|UT1 - UTC| < 0.9 s is under 0.05 mm in LEO) and no
Earth-orientation file is needed. The IAU corrections dX, dY are left out (about 0.3 mas, 1 cm
in LEO). EME2000 is GCRF with the IAU 2000 frame bias, as in jsc_ephem.

jsc_ephem converts GCRF/EME2000 states to TEME only; this module supplies the inverse and
the covariances, and shares its frame names, frame bias and RTN definition.

TEME means "of date" (axes of each epoch t) unless ``teme_epoch`` fixes the axes at one
time. The two differ by about 24 m after 3 days in the published example.

Units: km, km/s. Covariances are ordered x, y, z, vx, vy, vz. All frames, RTN included, are
taken as non-rotating at each epoch: velocities are rotated, with no omega-cross-r term.
"""

import erfa
import numpy as np
import pandas as pd

from . import jsc_ephem as je

INERTIAL = ("TEME", "EME2000", "GCRF")


def _gcrf_to_teme(t) -> np.ndarray:
    time = je._astropy_time(pd.Series(pd.DatetimeIndex(t)))
    tt = time.tt
    angle = erfa.era00(time.jd1, time.jd2) - erfa.gmst82(time.jd1, time.jd2)
    q = erfa.c2i06a(tt.jd1, tt.jd2)
    c, s, o = np.cos(angle), np.sin(angle), np.zeros(len(angle))
    r3 = np.array([[c, s, o], [-s, c, o], [o, o, o + 1]]).transpose(2, 0, 1)
    return r3 @ q


def rotation(src: str, dst: str, t, teme_epoch=None) -> np.ndarray:
    """(n, 3, 3) matrices M with r_dst = M @ r_src at the UTC times t (naive = UTC)."""
    src, dst = je._frame_name(src), je._frame_name(dst)
    for name in (src, dst):
        if name not in INERTIAL:
            raise ValueError(f"unknown inertial frame {name!r}; use one of {INERTIAL}")
    t = pd.DatetimeIndex(pd.to_datetime(t, utc=True))

    def from_gcrf(name: str) -> np.ndarray:
        if name == "TEME":
            if teme_epoch is None:
                return _gcrf_to_teme(t)
            m = _gcrf_to_teme(pd.to_datetime([teme_epoch], utc=True))
        else:
            m = (je.frame_bias() if name == "EME2000" else np.eye(3))[None]
        return np.broadcast_to(m, (len(t), 3, 3))

    if src == dst:
        return np.broadcast_to(np.eye(3), (len(t), 3, 3))
    return from_gcrf(dst) @ from_gcrf(src).transpose(0, 2, 1)


def convert_states(states, src: str, dst: str, t, teme_epoch=None) -> np.ndarray:
    """Rotate (n, 3k) rows of 3-vectors: position, velocity, optionally acceleration."""
    states = np.asarray(states, float)
    vectors = states.reshape(len(states), -1, 3)
    m = rotation(src, dst, t, teme_epoch)
    return np.einsum("nij,nkj->nki", m, vectors).reshape(states.shape)


def convert_covariance(cov, src: str, dst: str, t, states=None, teme_epoch=None) -> np.ndarray:
    """Rotate (n, 6, 6) covariances between TEME, EME2000, GCRF and RTN.

    To or from RTN, ``states`` (n, 6) are the object's own states in the other, inertial
    frame of the pair.
    """
    cov = np.asarray(cov, float)
    rtn_src, rtn_dst = src.upper() == "RTN", dst.upper() == "RTN"
    if rtn_src and rtn_dst:
        return cov.copy()
    if rtn_src or rtn_dst:
        if states is None:
            raise ValueError("RTN needs the object's states in the inertial frame of the pair")
        if je._frame_name(dst if rtn_src else src) not in INERTIAL:
            raise ValueError(f"unknown inertial frame {dst if rtn_src else src!r}")
        m = je._rtn_basis(np.asarray(states, float)[:, :6])
        m = m.transpose(0, 2, 1) if rtn_src else m
    else:
        m = rotation(src, dst, t, teme_epoch)
    if len(m) != len(cov):
        raise ValueError(f"{len(cov)} covariances but {len(m)} epochs")
    block = np.zeros((len(cov), 6, 6))
    block[:, :3, :3] = block[:, 3:, 3:] = m
    out = block @ cov @ block.transpose(0, 2, 1)
    return (out + out.transpose(0, 2, 1)) / 2
