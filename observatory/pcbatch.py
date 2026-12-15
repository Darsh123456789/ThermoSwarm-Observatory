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

SMALL_DISK = 0.05
_GL_R = np.polynomial.legendre.leggauss(48)
_GL_T = np.polynomial.legendre.leggauss(96)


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


def pc(m, S, hbr, chunk=2000):
    """2-D Pc. Closed form where the disk is small compared with the uncertainty and the density is
    nearly flat across it; Gauss-Legendre polar quadrature elsewhere."""
    Si, det = _inv2(S)
    ok = det > 0
    out = np.full(len(m), np.nan)
    tr = S[:, 0, 0] + S[:, 1, 1]
    lam_min = 0.5 * tr - np.sqrt(np.maximum(0.25 * (S[:, 0, 0] - S[:, 1, 1]) ** 2 + S[:, 0, 1] ** 2, 0))
    g = np.einsum("nij,nj->ni", Si, m)
    q = np.einsum("ni,ni->n", m, g)
    small = ok & (lam_min > 0) & (hbr < SMALL_DISK * np.sqrt(np.maximum(lam_min, 0))) & \
        (hbr * np.linalg.norm(g, axis=1) < 0.1)
    # pi r^2 f(c) with the second-order term of the disk average of the Gaussian:
    # mean over the disk of f = f(c) [1 + r^2/8 (|S^-1 m|^2 - tr S^-1)] + O(r^4)
    trSi = Si[:, 0, 0] + Si[:, 1, 1]
    g2 = np.einsum("ni,ni->n", g, g)
    out[small] = hbr[small] ** 2 / (2 * np.sqrt(det[small])) * np.exp(-0.5 * q[small]) * \
        (1 + hbr[small] ** 2 / 8 * (g2[small] - trSi[small]))
    idx = np.where(ok & ~small)[0]
    xr, wr = _GL_R
    xt, wt = _GL_T
    th = np.pi * (xt + 1)
    ct, st = np.cos(th), np.sin(th)
    for a in range(0, len(idx), chunk):
        k = idx[a:a + chunk]
        h = hbr[k][:, None, None]
        rr = 0.5 * h * (xr[None, :, None] + 1)                       # (c, R, 1)
        px = rr * ct[None, None, :] - m[k, 0][:, None, None]
        py = rr * st[None, None, :] - m[k, 1][:, None, None]
        Sk = Si[k]
        qq = Sk[:, 0, 0, None, None] * px ** 2 + 2 * Sk[:, 0, 1, None, None] * px * py + Sk[:, 1, 1, None, None] * py ** 2
        dens = np.exp(-0.5 * qq) / (2 * np.pi * np.sqrt(det[k]))[:, None, None]
        W = (wr[None, :, None] * 0.5 * h) * (wt[None, None, :] * np.pi)
        out[k] = np.sum(W * dens * rr, axis=(1, 2))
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
