"""Vectorised collision probability, Mahalanobis distance and dilution for many conjunctions.

Same mathematics as collision.Conjunction / pc_2d (short-encounter 2-D Pc on the encounter plane),
written for arrays so a million conjunction records can be assessed in seconds. Verified against
the TraCSS / Aerospace CSieve answer key (Alfano 2004 Pc) in scripts/ivv_pc_check.py.

Inputs (arrays, km and km/s, covariances km^2 in each object's own UVW = RTN frame):
  r1, v1, r2, v2 : (n, 3)
  c1, c2         : (n, 3, 3)
  hbr_m          : (n,) combined hard-body radius in metres
"""
import numpy as np
from scipy.special import ndtr

SMALL_DISK = 0.05
_GL = np.polynomial.legendre.leggauss(16)
CLIP = 1e-4            # smallest sigma as a fraction of hbr (NASA CARA's eigenvalue clipping)


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def rtn_rows(r, v):
    R = _unit(r)
    N = _unit(np.cross(r, v))
    T = np.cross(N, R)
    return np.stack([R, T, N], axis=1)                  # (n, 3, 3), rows R,T,N


def upper_to_full(c11, c12, c13, c22, c23, c33):
    return np.stack([np.stack([c11, c12, c13], -1), np.stack([c12, c22, c23], -1),
                     np.stack([c13, c23, c33], -1)], -2)


def project(r1, v1, c1, r2, v2, c2, B1=None, B2=None):
    """Miss vector (2,) and 2x2 covariance on the encounter plane, metres. B1/B2: optional RTN frames
    (rows R,T,N) for the covariances; by default they are built from each object's own state."""
    dr, dv = (r2 - r1) * 1e3, (v2 - v1) * 1e3
    z = _unit(dv)
    x = dr - np.sum(dr * z, -1, keepdims=True) * z
    bad = np.linalg.norm(x, axis=-1) < 1e-9
    if bad.any():
        alt = np.where(np.abs(z[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
        x[bad] = np.cross(z[bad], alt[bad])
    x = _unit(x)
    y = np.cross(z, x)
    E = np.stack([x, y], axis=1)                        # (n, 2, 3)
    B1 = rtn_rows(r1, v1) if B1 is None else B1
    B2 = rtn_rows(r2, v2) if B2 is None else B2
    C = (np.einsum("nji,njk,nkl->nil", B1, c1, B1) + np.einsum("nji,njk,nkl->nil", B2, c2, B2)) * 1e6
    S = np.einsum("nij,njk,nlk->nil", E, C, E)
    m = np.einsum("nij,nj->ni", E, dr)
    return m, S


def _inv2(S):
    det = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] * S[:, 1, 0]
    Si = np.stack([np.stack([S[:, 1, 1], -S[:, 0, 1]], -1), np.stack([-S[:, 1, 0], S[:, 0, 0]], -1)], -2) / det[:, None, None]
    return Si, det


def mahalanobis(dr_km, C_km2):
    """3-D Mahalanobis distance of the relative position under the combined inertial covariance
    (CSieve's 'mdistance')."""
    return np.sqrt(np.einsum("ni,nij,nj->n", dr_km, np.linalg.inv(C_km2), dr_km))


def combined_inertial(r1, v1, c1, r2, v2, c2):
    B1, B2 = rtn_rows(r1, v1), rtn_rows(r2, v2)
    return np.einsum("nji,njk,nkl->nil", B1, c1, B1) + np.einsum("nji,njk,nkl->nil", B2, c2, B2)


def mahalanobis_2d(m, S):
    Si, det = _inv2(S)
    return np.sqrt(np.einsum("ni,nij,nj->n", m, Si, m))


def disk_integral(m, S, hbr):
    """Gaussian N(m, S) over the disk of radius hbr, for any S: in principal axes the thin axis is
    integrated exactly (normal distribution function) and the wide one by Gauss-Legendre in the angle
    asin(x / hbr), on panels that end where the integrand changes quickly."""
    w, Q = np.linalg.eigh(S)
    s = np.sqrt(np.maximum(w, (CLIP * hbr[:, None]) ** 2))
    mu = np.abs(np.einsum("nji,nj->ni", Q, m))
    k = np.array([-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0])
    a = np.arccos(np.clip((mu[:, :1] + k * s[:, :1]) / hbr[:, None], 0, 1))        # the disk's edge crosses the thin axis
    b = np.arcsin(np.clip((mu[:, 1:] + k * s[:, 1:]) / hbr[:, None], -1, 1))        # the peak along the wide axis
    e = np.full((len(m), 1), np.pi / 2)
    p = np.sort(np.concatenate([-e, -a, a, b, e], axis=1), axis=1)
    x, wt = _GL
    half = 0.5 * np.diff(p, axis=1)[:, :, None]
    th = 0.5 * (p[:, 1:] + p[:, :-1])[:, :, None] + half * x
    h, s1, s2 = hbr[:, None, None], s[:, 0][:, None, None], s[:, 1][:, None, None]
    m1, m2 = mu[:, 0][:, None, None], mu[:, 1][:, None, None]
    c = h * np.cos(th)
    f = np.exp(-0.5 * ((h * np.sin(th) - m2) / s2) ** 2) / (s2 * np.sqrt(2 * np.pi)) * (ndtr((c - m1) / s1) - ndtr((-c - m1) / s1)) * c
    return np.sum(f * wt * half, axis=(1, 2))


def pc(m, S, hbr, chunk=2000):
    """2-D Pc. Closed form where the disk is small compared with the uncertainty and the density is
    nearly flat across it; disk_integral elsewhere. NaN only for undefined input."""
    with np.errstate(divide="ignore", invalid="ignore"):
        Si, det = _inv2(S)
    ok = np.isfinite(m).all(1) & np.isfinite(S).all((1, 2)) & np.isfinite(hbr)
    out = np.full(len(m), np.nan)
    tr = S[:, 0, 0] + S[:, 1, 1]
    lam_min = 0.5 * tr - np.sqrt(np.maximum(0.25 * (S[:, 0, 0] - S[:, 1, 1]) ** 2 + S[:, 0, 1] ** 2, 0))
    g = np.einsum("nij,nj->ni", Si, m)
    q = np.einsum("ni,ni->n", m, g)
    small = ok & (det > 0) & (lam_min > 0) & (hbr < SMALL_DISK * np.sqrt(np.maximum(lam_min, 0))) & \
        (hbr * np.linalg.norm(g, axis=1) < 0.1)
    # pi r^2 f(c) with the second-order term of the disk average of the Gaussian:
    # mean over the disk of f = f(c) [1 + r^2/8 (|S^-1 m|^2 - tr S^-1)] + O(r^4)
    trSi = Si[:, 0, 0] + Si[:, 1, 1]
    g2 = np.einsum("ni,ni->n", g, g)
    out[small] = hbr[small] ** 2 / (2 * np.sqrt(det[small])) * np.exp(-0.5 * q[small]) * \
        (1 + hbr[small] ** 2 / 8 * (g2[small] - trSi[small]))
    idx = np.where(ok & ~small)[0]
    for a in range(0, len(idx), chunk):
        k = idx[a:a + chunk]
        out[k] = disk_integral(m[k], S[k], hbr[k])
    return out


def dilution(m, S):
    """1 if the covariance is 'diluted' in the Alfano (2005) maximum-probability sense used by CSieve:
    with the ellipse's aspect ratio kept and the miss placed along its major axis, Pc peaks when
    sigma_major = miss / sqrt(2); a larger sigma_major puts the conjunction on the falling (diluted)
    side, where a low Pc reflects too little knowledge rather than safety."""
    w = np.linalg.eigvalsh(S)
    return (np.sqrt(w[:, 1]) * np.sqrt(2) > np.linalg.norm(m, axis=1)).astype(float)


def dilution_isotropic(m, S, hbr):
    """Alternative: sign of dPc/dk at k = 1 when the whole covariance is scaled by k."""
    eps = 1e-3
    return ((pc(m, S * (1 + eps), hbr) - pc(m, S * (1 - eps), hbr)) < 0).astype(float)
