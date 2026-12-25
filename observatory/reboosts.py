"""Planned reboosts in an ephemeris: when, and how much velocity change.

Two independent signs are used:

* **step size**: a break in the regular time grid. NASA's public web file lists states every 2 s during
  a burn; the Space-Track files (240 s and 300 s grids, checked 2026-12-22) have single extra epochs
  instead. An extra epoch is only a candidate: it can mark something other than a burn;
* **semi-major axis**: its one-orbit average jumps at a burn. The axis is computed from the orbital
  energy including the J2 term, which removes most of the oscillation within an orbit; the average
  removes the rest, and the median trend (drag) is subtracted.

The velocity change is then measured from the states themselves: over each interval, the change in
velocity minus the integral of gravity (EGM96, degree and order 20) along the listed path. What is left
is thrust, plus drag and other small forces (a few mm/s over a burn). ``dv_sma_ms`` is the separate
estimate from the semi-major axis, which sees only the along-track part; the two should agree.

A jump without small steps is located only to within the listed step (typically 4 minutes), and is
missed in the first and last orbit of a file, where one of the two averages does not exist.
"""
import numpy as np
import pandas as pd
from sgp4.propagation import gstime

from . import jsc_ephem as je
from . import predictor as P

GRID_S = 60.0
MIN_DV_MS = 0.05              # smallest velocity change called a burn (about 90 m of semi-major axis for the ISS)
COLUMNS = ["start", "stop", "t", "dv_ms", "dv_radial_ms", "dv_along_ms", "dv_cross_ms", "dv_sma_ms", "da_m",
           "step_s", "evidence", "burn"]
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


def sma_km(states):
    """Semi-major axis (km) from the two-body plus J2 energy of TEME states (n, 6)."""
    r = np.linalg.norm(states[:, :3], axis=1)
    p2 = 1.5 * (states[:, 2] / r) ** 2 - 0.5
    energy = 0.5 * (states[:, 3:] ** 2).sum(1) - P.MU / r + P.MU * P.JN[2] * P.RE ** 2 * p2 / r ** 3
    return -P.MU / (2 * energy)


def _gravity(t, r):
    """EGM96 acceleration (km/s^2) in TEME at UTC times t (UT1 - UTC < 1 s is ignored)."""
    V, W = np.zeros((P.N_GRAV + 2,) * 2), np.zeros((P.N_GRAV + 2,) * 2)
    out = np.empty_like(r)
    jd = pd.DatetimeIndex(t).to_julian_date().to_numpy()
    for k, (x, y, z) in enumerate(r):
        th = gstime(jd[k])
        c, s = np.cos(th), np.sin(th)
        gx, gy, gz = P._grav_bf(c * x + s * y, -s * x + c * y, z, P.N_GRAV, V, W)
        out[k] = c * gx - s * gy, s * gx + c * gy, gz
    return out


class _Path:
    """TEME states with overlapping segment ends removed, times in seconds from the first state."""

    def __init__(self, eph):
        eph = eph if eph.meta["ref_frame"] == "TEME" else je.to_teme(eph)
        t, seg = eph.df["t"], eph.segment
        keep = np.ones(len(t), bool)
        for k in range(seg.max()):
            keep &= ~((seg == k) & (t > t[seg == k + 1].iloc[0]).to_numpy())
        self.eph, self.t0 = eph, t.iloc[0]
        self.s = (t[keep] - self.t0).dt.total_seconds().to_numpy()
        self.x = eph.df.loc[keep, je.STATE_COLS].to_numpy(float)

    def time(self, s):
        return self.t0 + pd.to_timedelta(s, unit="s")

    def at(self, s):
        q = pd.Series(self.time(np.asarray(s, float)))
        return je.interpolate(self.eph, q)[je.STATE_COLS].to_numpy()

    def thrust(self, i0, i1):
        """Non-gravitational velocity change (m/s) in R, T, N over each interval of nodes i0..i1."""
        s, x = self.s[i0:i1 + 1], self.x[i0:i1 + 1]
        dt = np.diff(s)
        q = (s[:-1, None] + 0.5 * dt[:, None] * (1 + _GL_X)).ravel()
        g = _gravity(self.time(q), self.at(q)[:, :3]).reshape(len(dt), -1, 3)
        dv = np.diff(x[:, 3:], axis=0) - 0.5 * dt[:, None] * np.einsum("q,nqc->nc", _GL_W, g)
        return 1e3 * np.einsum("nij,nj->ni", je._rtn_basis(0.5 * (x[1:] + x[:-1])), dv)


def _step_blocks(s):
    """Node index pairs around every break in the regular time grid (one regular interval added on each
    side), and the usual step: the one that covers most of the time."""
    dt = np.diff(s)
    size, inv = np.unique(np.round(dt), return_inverse=True)
    usual = float(size[np.argmax(np.bincount(inv, weights=dt))])
    blocks = []
    for k in np.flatnonzero(dt < 0.9 * usual):
        if blocks and s[k] - s[blocks[-1][1]] < 0.9 * usual:
            blocks[-1][1] = k + 1
        else:
            blocks.append([k, k + 1])
    return [(max(0, a - 1), min(len(s) - 1, b + 1)) for a, b in blocks], usual


def _peaks(jump, w, thr):
    """Local maxima of |jump| above thr, strongest first, at least one orbit (w samples) apart."""
    free, out = np.isfinite(jump), []
    size = np.where(free, np.abs(jump), 0.0)
    ends = np.flatnonzero(free)[[0, -1]] if free.any() else (0, 0)
    while (size * free).max(initial=0.0) > thr:
        k = int(np.argmax(size * free))
        # not the shoulder of a peak already taken, nor a rise cut off by the end of the file
        if size[k] >= size[max(0, k - 3):k + 4].max() and k not in ends:
            out.append(k)
        free[max(0, k - w):k + w + 1] = False
    return out


def detect(eph, min_dv_ms=MIN_DV_MS):
    """Burns in an Ephemeris, one row each (COLUMNS), sorted by time.

    ``t`` is the thrust-weighted centre. ``evidence`` is "step+sma", "step" or "sma". Rows with
    burn=False are breaks in the time grid without a velocity change of min_dv_ms. dv_sma_ms is NaN
    where another event or the end of the file lies within one orbit."""
    p = _Path(eph)
    if len(p.s) < 10:
        return pd.DataFrame(columns=COLUMNS)
    blocks, usual = _step_blocks(p.s)

    # one-orbit mean of the semi-major axis after minus before every grid time
    grid = np.arange(p.s[0], p.s[-1], GRID_S)
    a = sma_km(p.at(grid)) * 1e3
    a_med = np.nanmedian(a) / 1e3
    orbit = 2 * np.pi * np.sqrt(a_med ** 3 / P.MU)
    area = np.r_[0.0, np.cumsum(0.5 * (a[1:] + a[:-1]) * GRID_S)]

    def mean(start):                                            # mean over [start, start + orbit]
        ok = (start >= grid[0]) & (start + orbit <= grid[-1])
        return np.where(ok, (np.interp(start + orbit, grid, area) - np.interp(start, grid, area)) / orbit, np.nan)

    jump = mean(grid) - mean(grid - orbit)
    if np.isfinite(jump).any():
        trend = np.nanmedian(jump)
        noise = 1.4826 * np.nanmedian(np.abs(jump - trend))
    else:
        trend, noise = 0.0, np.inf
    to_dv = P.MU / (2 * (a_med * 1e3) ** 2 * np.sqrt(P.MU / a_med)) * 1e6          # m of axis -> m/s along track
    w = int(np.ceil(orbit / GRID_S))
    peaks = grid[_peaks(jump - trend, w, max(6 * noise, min_dv_ms / to_dv))]

    spans = [(i, j, True, bool(np.any((peaks > p.s[i] - orbit / 2) & (peaks < p.s[j] + orbit / 2)))) for i, j in blocks]
    for q in peaks:
        if any(p.s[i] - orbit / 2 < q < p.s[j] + orbit / 2 for i, j in blocks):
            continue
        i0 = max(0, np.searchsorted(p.s, q - orbit / 4) - 1)
        i1 = min(len(p.s) - 1, np.searchsorted(p.s, q + orbit / 4))
        size = np.linalg.norm(p.thrust(i0, i1), axis=1)
        k0 = k1 = int(np.argmax(size))
        while k0 > 0 and size[k0 - 1] > 0.1 * size.max():
            k0 -= 1
        while k1 < len(size) - 1 and size[k1 + 1] > 0.1 * size.max():
            k1 += 1
        if np.linalg.norm(p.thrust(i0 + k0, i0 + k1 + 1).sum(0)) < min_dv_ms:
            continue                                            # no velocity change to explain it
        spans.append((i0 + k0, i0 + k1 + 1, False, True))

    rows = []
    for i, j, step, sma in sorted(spans):
        dv = p.thrust(i, j)
        size = np.linalg.norm(dv, axis=1)
        dt = np.diff(p.s[i:j + 1])
        acc = size / np.maximum(dt, 1e-3)
        on = np.flatnonzero(acc > 0.2 * acc.max()) if step else np.arange(len(dt))   # intervals with thrust
        total = dv.sum(0)
        s0, s1 = p.s[i + on[0]], p.s[i + on[-1] + 1]
        alone = not any((o[0], o[1]) != (i, j) and p.s[o[0]] < s1 + orbit and p.s[o[1]] > s0 - orbit for o in spans)
        da = float(mean(s1) - mean(s0 - orbit) - trend * (1 + (s1 - s0) / orbit)) if alone else np.nan
        rows.append(dict(start=p.time(s0), stop=p.time(s1),
                         t=p.time(float((size * 0.5 * (p.s[i:j] + p.s[i + 1:j + 1])).sum() / size.sum())),
                         dv_ms=float(np.linalg.norm(total)), dv_radial_ms=float(total[0]), dv_along_ms=float(total[1]),
                         dv_cross_ms=float(total[2]), dv_sma_ms=da * to_dv, da_m=da,
                         step_s=float(dt[dt > 0].min()), evidence="step+sma" if step and sma else ("step" if step else "sma"),
                         burn=bool(np.linalg.norm(total) >= min_dv_ms)))
    return pd.DataFrame(rows, columns=COLUMNS)
