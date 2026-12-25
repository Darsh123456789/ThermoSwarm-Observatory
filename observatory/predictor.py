"""ThermoSwarm Predictor: storm-aware numerical trajectory prediction for catalogued objects.

Public element sets are propagated with SGP4, an analytic theory whose drag model is a fixed
atmosphere scaled by one fitted number (B*). During a storm that atmosphere is wrong, and SGP4 has no
way to learn it. The Predictor instead

1. **fits** each object's orbit and its own drag coefficient B = Cd A/m (m^2/kg) to its recent element
   sets (weighted least squares on SGP4 pseudo-observations near each element set's epoch, only data
   available at the prediction time), and
2. **propagates** that orbit numerically: Earth gravity (zonal harmonics J2-J6), atmospheric drag with
   NRLMSIS 2.1 driven by the day's space weather and optionally a density-correction path (the AI
   density model or a storm ensemble), luni-solar gravity and solar radiation pressure with a
   cylindrical Earth shadow.

The integrator is a fixed-step 4th-order Runge-Kutta compiled with numba that advances a *batch* of
states at once; each member can carry its own drag coefficient and its own density-multiplier path.
The same call therefore serves orbit determination (finite-difference Jacobians), prediction, and
the physics-based uncertainty of Phase 5 (an ensemble of plausible atmospheres).

Frames: TEME (the SGP4 frame), km and km/s; time in seconds from the prediction epoch t0.
Density along the path: NRLMSIS is evaluated once on a 60 s grid along a reference trajectory, with
a local scale height, and corrected inside the integrator for the propagated altitude:
rho = rho_ref(t) * exp(-(h - h_ref(t)) / H(t)) * multiplier(t).
"""
import os

import numpy as np
import numba as nb
import pymsis
from sgp4.api import Satrec
from sgp4.propagation import gstime

from . import config as C

MU = 398600.4418                      # km^3/s^2
RE = 6378.137                         # km
FLAT = 1 / 298.257223563
OMEGA = 7.292115e-5                   # rad/s
MU_SUN = 1.32712440018e11
MU_MOON = 4902.800066
P_SRP = 4.56e-6                       # N/m^2 at 1 AU
AU = 149597870.7
# EGM96 unnormalised zonal coefficients J2..J6 (index = degree)
JN = np.array([0.0, 0.0, 1.08262668355e-3, -2.53265648533e-6, -1.61962159137e-6,
               -2.27296082869e-7, 5.40681239107e-7])
BSTAR_TO_B = 12.741621
GM_EGM = 398600.4415
R_EGM = 6378.1363
N_GRAV = 20                           # degree and order of the EGM96 field used


def _load_gravity(nmax=N_GRAV):
    """Unnormalised EGM96 C_nm, S_nm to degree nmax (C00 = 1)."""
    from math import factorial
    from pathlib import Path
    Cn = np.zeros((nmax + 2, nmax + 2))
    Sn = np.zeros((nmax + 2, nmax + 2))
    Cn[0, 0] = 1.0
    f = Path(__file__).resolve().parents[1] / "data" / "gravity" / "egm96_n20.txt"
    for line in f.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        n, m, c, sv = line.split()
        n, m = int(n), int(m)
        if n > nmax:
            continue
        k = 1.0 if m == 0 else 2.0
        N = np.sqrt(k * (2 * n + 1) * factorial(n - m) / factorial(n + m))
        Cn[n, m], Sn[n, m] = float(c) * N, float(sv) * N
    return Cn, Sn


CNM, SNM = _load_gravity()                # Cd A/m [m^2/kg] = 12.741621 * B* [1/ER]
GRID_S = 60.0
STEP_S = 20.0                         # RK4 step: < 30 m difference from 5 s over 2 days (tested on precise orbits)
GRAVITY_DEGREE = 20                   # 0 = J2-J6 zonal only


# ------------------------------------------------------------------ ephemerides (low precision)

def sun_moon_teme(jd):
    """Sun and Moon geocentric positions (km), Vallado's low-precision algorithms (mean-of-date,
    within ~0.01 deg / 0.3 deg), adequate for perturbations of LEO orbits."""
    jd = np.asarray(jd, float)
    T = (jd - 2451545.0) / 36525.0
    lam_m = np.radians(280.460 + 36000.771 * T)
    M = np.radians(357.5291092 + 35999.05034 * T)
    lam = lam_m + np.radians(1.914666471) * np.sin(M) + np.radians(0.019994643) * np.sin(2 * M)
    rs = (1.000140612 - 0.016708617 * np.cos(M) - 0.000139589 * np.cos(2 * M)) * AU
    eps = np.radians(23.439291 - 0.0130042 * T)
    sun = np.c_[rs * np.cos(lam), rs * np.cos(eps) * np.sin(lam), rs * np.sin(eps) * np.sin(lam)]
    d = np.radians
    lm = d(218.32 + 481267.8813 * T + 6.29 * np.sin(d(134.9 + 477198.85 * T))
           - 1.27 * np.sin(d(259.2 - 413335.38 * T)) + 0.66 * np.sin(d(235.7 + 890534.23 * T))
           + 0.21 * np.sin(d(269.9 + 954397.70 * T)) - 0.19 * np.sin(d(357.5 + 35999.05 * T))
           - 0.11 * np.sin(d(186.6 + 966404.05 * T)))
    bm = d(5.13 * np.sin(d(93.3 + 483202.03 * T)) + 0.28 * np.sin(d(228.2 + 960400.87 * T))
           - 0.28 * np.sin(d(318.3 + 6003.18 * T)) - 0.17 * np.sin(d(217.6 - 407332.20 * T)))
    hp = d(0.9508 + 0.0518 * np.cos(d(134.9 + 477198.85 * T)) + 0.0095 * np.cos(d(259.2 - 413335.38 * T))
           + 0.0078 * np.cos(d(235.7 + 890534.23 * T)) + 0.0028 * np.cos(d(269.9 + 954397.70 * T)))
    rm = RE / np.sin(hp)
    moon = np.c_[rm * np.cos(bm) * np.cos(lm),
                 rm * (np.cos(eps) * np.cos(bm) * np.sin(lm) - np.sin(eps) * np.sin(bm)),
                 rm * (np.sin(eps) * np.cos(bm) * np.sin(lm) + np.cos(eps) * np.sin(bm))]
    return sun, moon


# ------------------------------------------------------------------ force model (numba)

@nb.njit(cache=True)
def _grav_bf(x, y, z, nmax, V, W):
    """Montenbruck & Gill (2000) eq. 3.33: acceleration (km/s^2) of the EGM96 field to degree and
    order nmax at the body-fixed position (x, y, z) km, central term included."""
    r2 = x * x + y * y + z * z
    rho = R_EGM * R_EGM / r2
    x0, y0, z0 = R_EGM * x / r2, R_EGM * y / r2, R_EGM * z / r2
    n1 = nmax + 2
    W[0, 0] = 0.0
    V[0, 0] = R_EGM / np.sqrt(r2)
    V[1, 0] = z0 * V[0, 0]
    for n in range(2, n1):
        V[n, 0] = ((2 * n - 1) * z0 * V[n - 1, 0] - (n - 1) * rho * V[n - 2, 0]) / n
    for m in range(1, n1):
        V[m, m] = (2 * m - 1) * (x0 * V[m - 1, m - 1] - y0 * W[m - 1, m - 1])
        W[m, m] = (2 * m - 1) * (x0 * W[m - 1, m - 1] + y0 * V[m - 1, m - 1])
        if m + 1 < n1:
            V[m + 1, m] = (2 * m + 1) * z0 * V[m, m]
            W[m + 1, m] = (2 * m + 1) * z0 * W[m, m]
        for n in range(m + 2, n1):
            V[n, m] = ((2 * n - 1) * z0 * V[n - 1, m] - (n + m - 1) * rho * V[n - 2, m]) / (n - m)
            W[n, m] = ((2 * n - 1) * z0 * W[n - 1, m] - (n + m - 1) * rho * W[n - 2, m]) / (n - m)
    ax = ay = az = 0.0
    for m in range(0, nmax + 1):
        for n in range(m, nmax + 1):
            C = CNM[n, m]
            S = SNM[n, m]
            if m == 0:
                ax -= C * V[n + 1, 1]
                ay -= C * W[n + 1, 1]
                az += (n + 1) * (-C * V[n + 1, 0])
            else:
                fac = 0.5 * (n - m + 1) * (n - m + 2)
                ax += 0.5 * (-C * V[n + 1, m + 1] - S * W[n + 1, m + 1]) + fac * (C * V[n + 1, m - 1] + S * W[n + 1, m - 1])
                ay += 0.5 * (-C * W[n + 1, m + 1] + S * V[n + 1, m + 1]) + fac * (-C * W[n + 1, m - 1] + S * V[n + 1, m - 1])
                az += (n - m + 1) * (-C * V[n + 1, m] - S * W[n + 1, m])
    k = GM_EGM / (R_EGM * R_EGM)
    return ax * k, ay * k, az * k


@nb.njit(cache=True, fastmath=False)
def _accel(t, r, v, B, cram, mult_row, env, tg0, out, theta0, nmax, V, W):
    """Acceleration (km/s^2) at time t (s from t0). env columns on the 60 s grid:
    0 rho_ref, 1 h_ref, 2 H, 3-5 sun, 6-8 moon. mult_row: density multiplier on the same grid."""
    x, y, z = r[0], r[1], r[2]
    rr2 = x * x + y * y + z * z
    rr = np.sqrt(rr2)
    s = z / rr
    if nmax > 0:
        # full field in the Earth-fixed frame (rotation about z by Greenwich sidereal angle)
        th = theta0 + OMEGA * t
        c_, s_ = np.cos(th), np.sin(th)
        gx, gy, gz = _grav_bf(c_ * x + s_ * y, -s_ * x + c_ * y, z, nmax, V, W)
        ax = c_ * gx - s_ * gy
        ay = s_ * gx + c_ * gy
        az = gz
        nz = 1                        # skip the zonal loop below
    else:
        ax = -MU * x / (rr2 * rr)
        ay = -MU * y / (rr2 * rr)
        az = -MU * z / (rr2 * rr)
        nz = 7
    p_nm2, p_nm1 = 1.0, s            # P0, P1
    d_nm2, d_nm1 = 0.0, 1.0          # P0', P1'
    ux, uy, uz = x / rr, y / rr, z / rr
    rn = RE / rr
    rpow = rn
    for n in range(2, nz):
        pn = ((2 * n - 1) * s * p_nm1 - (n - 1) * p_nm2) / n
        dn = d_nm2 + (2 * n - 1) * p_nm1
        rpow *= rn
        c = MU * JN_C[n] * rpow / rr2
        ax += c * ((n + 1) * pn * ux + dn * s * ux)
        ay += c * ((n + 1) * pn * uy + dn * s * uy)
        az += c * ((n + 1) * pn * uz + dn * s * uz - dn)
        p_nm2, p_nm1 = p_nm1, pn
        d_nm2, d_nm1 = d_nm1, dn
    # grid interpolation
    g = (t - tg0) / 60.0
    n_g = env.shape[0]
    k = int(np.floor(g))
    if k < 0:
        k = 0
    if k > n_g - 2:
        k = n_g - 2
    f = g - k
    if f < 0.0:
        f = 0.0
    if f > 1.0:
        f = 1.0
    rho_ref = env[k, 0] * (1 - f) + env[k + 1, 0] * f
    h_ref = env[k, 1] * (1 - f) + env[k + 1, 1] * f
    H = env[k, 2] * (1 - f) + env[k + 1, 2] * f
    m = mult_row[k] * (1 - f) + mult_row[k + 1] * f
    # drag (co-rotating atmosphere)
    h = rr - RE * (1.0 - FLAT * s * s)
    rho = rho_ref * np.exp(-(h - h_ref) / H) * m
    vrx = v[0] + OMEGA * y
    vry = v[1] - OMEGA * x
    vrz = v[2]
    vr = np.sqrt(vrx * vrx + vry * vry + vrz * vrz)
    cd = -0.5 * B * rho * vr * 1e3
    ax += cd * vrx
    ay += cd * vry
    az += cd * vrz
    # third bodies
    for b in range(2):
        c0 = 3 + 3 * b
        bx = env[k, c0] * (1 - f) + env[k + 1, c0] * f
        by = env[k, c0 + 1] * (1 - f) + env[k + 1, c0 + 1] * f
        bz = env[k, c0 + 2] * (1 - f) + env[k + 1, c0 + 2] * f
        mu_b = MU_SUN if b == 0 else MU_MOON
        dx, dy, dz = bx - x, by - y, bz - z
        d3 = (dx * dx + dy * dy + dz * dz) ** 1.5
        b3 = (bx * bx + by * by + bz * bz) ** 1.5
        ax += mu_b * (dx / d3 - bx / b3)
        ay += mu_b * (dy / d3 - by / b3)
        az += mu_b * (dz / d3 - bz / b3)
        if b == 0 and cram > 0:
            sn = np.sqrt(dx * dx + dy * dy + dz * dz)
            shx, shy, shz = dx / sn, dy / sn, dz / sn          # satellite -> sun
            proj = x * shx + y * shy + z * shz
            lit = True
            if proj < 0:
                px, py, pz = x - proj * shx, y - proj * shy, z - proj * shz
                if px * px + py * py + pz * pz < RE * RE:
                    lit = False
            if lit:
                a_s = P_SRP * cram * 1e-3 * (AU / sn) ** 2
                ax -= a_s * shx
                ay -= a_s * shy
                az -= a_s * shz
    out[0], out[1], out[2] = ax, ay, az


JN_C = JN.copy()


@nb.njit(cache=True)
def _rk4_batch(y0, B, cram, mult, env, tg0, h, nsteps, keep_every, theta0, nmax):
    """Advance every member of the batch y0 (n, 6) by nsteps steps of h seconds (h may be negative).
    Returns states every keep_every steps, shape (nkeep, n, 6), including the start."""
    n = y0.shape[0]
    nkeep = nsteps // keep_every + 1
    out = np.empty((nkeep, n, 6))
    a1 = np.empty(3)
    a2 = np.empty(3)
    a3 = np.empty(3)
    a4 = np.empty(3)
    rt = np.empty(3)
    vt = np.empty(3)
    Vs = np.zeros((nmax + 2, nmax + 2))
    Ws = np.zeros((nmax + 2, nmax + 2))
    for m in range(n):
        y = y0[m].copy()
        out[0, m] = y
        t = 0.0
        kk = 1
        for step in range(1, nsteps + 1):
            r = y[:3]
            v = y[3:]
            _accel(t, r, v, B[m], cram[m], mult[m], env, tg0, a1, theta0, nmax, Vs, Ws)
            for i in range(3):
                rt[i] = r[i] + 0.5 * h * v[i]
                vt[i] = v[i] + 0.5 * h * a1[i]
            k2r = vt.copy()
            _accel(t + 0.5 * h, rt, vt, B[m], cram[m], mult[m], env, tg0, a2, theta0, nmax, Vs, Ws)
            for i in range(3):
                rt[i] = r[i] + 0.5 * h * k2r[i]
                vt[i] = v[i] + 0.5 * h * a2[i]
            k3r = vt.copy()
            _accel(t + 0.5 * h, rt, vt, B[m], cram[m], mult[m], env, tg0, a3, theta0, nmax, Vs, Ws)
            for i in range(3):
                rt[i] = r[i] + h * k3r[i]
                vt[i] = v[i] + h * a3[i]
            k4r = vt.copy()
            _accel(t + h, rt, vt, B[m], cram[m], mult[m], env, tg0, a4, theta0, nmax, Vs, Ws)
            ynew = np.empty(6)
            for i in range(3):
                ynew[i] = r[i] + h / 6.0 * (v[i] + 2 * k2r[i] + 2 * k3r[i] + k4r[i])
                ynew[3 + i] = v[i] + h / 6.0 * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i])
            y = ynew
            t += h
            if step % keep_every == 0:
                out[kk, m] = y
                kk += 1
    return out


# ------------------------------------------------------------------ environment along a path

class Environment:
    """Density reference, scale height, Sun and Moon on a 60 s grid from t0 + t_lo to t0 + t_hi,
    computed along a reference trajectory (SGP4 of an element set)."""

    def __init__(self, jd0, t_lo, t_hi, ref_satrec, drivers):
        self.jd0 = jd0
        n = int(np.ceil((t_hi - t_lo) / GRID_S)) + 2
        self.tg0 = t_lo
        tg = t_lo + GRID_S * np.arange(n)
        jd = jd0 + tg / 86400.0
        e, r, v = ref_satrec.sgp4_array(np.floor(jd), jd - np.floor(jd))
        bad = e != 0
        if bad.any():          # past decay or failure: hold the last good point
            good = np.where(~bad)[0]
            if len(good) == 0:
                raise ValueError("reference trajectory failed")
            idx = np.maximum.accumulate(np.where(bad, 0, np.arange(n)))
            r = r[idx]
        rn = np.linalg.norm(r, axis=1)
        s = r[:, 2] / rn
        h = rn - RE * (1 - FLAT * s ** 2)
        gm = np.array([gstime(x) for x in jd])
        lon = (np.degrees(np.arctan2(r[:, 1], r[:, 0]) - gm) + 180) % 360 - 180
        lat = np.degrees(np.arctan(np.tan(np.arcsin(s)) / (1 - FLAT) ** 2))
        unix = (jd - 2440587.5) * 86400
        f107, f107a, aps = drivers(unix)
        dates = (unix * 1e6).astype("int64").astype("datetime64[us]")
        rho0 = pymsis.calculate(dates, lon, lat, h, f107s=f107, f107as=f107a, aps=aps, version=2.1,
                                geomagnetic_activity=C.MSIS_AP_MODE)[:, 0]
        rho1 = pymsis.calculate(dates, lon, lat, h + 10.0, f107s=f107, f107as=f107a, aps=aps, version=2.1,
                                geomagnetic_activity=C.MSIS_AP_MODE)[:, 0]
        H = 10.0 / np.log(np.maximum(rho0 / np.maximum(rho1, 1e-30), 1.0001))
        sun, moon = sun_moon_teme(jd)
        self.env = np.ascontiguousarray(np.c_[rho0, h, H, sun, moon])
        self.theta0 = float(gstime(jd0))
        self.t = tg
        self.alt = h
        self.lat, self.lon = lat, lon

    def multiplier(self, values=None):
        """Density-multiplier row(s) on this grid: None -> ones; scalar; array per grid point; or
        (members, grid) array."""
        n = len(self.t)
        if values is None:
            return np.ones((1, n))
        a = np.atleast_1d(np.asarray(values, float))
        if a.ndim == 1 and len(a) == 1:
            return np.full((1, n), a[0])
        return np.atleast_2d(a)


def propagate(env, y0, t_end, B, cram=0.0, mult=None, h=STEP_S, keep_s=60.0):
    """Propagate states y0 (n, 6) from 0 to t_end seconds. Returns (times (k,), states (k, n, 6)).
    B, cram: scalars or (n,). mult: (n, grid) or (1, grid) multiplier rows."""
    y0 = np.atleast_2d(np.asarray(y0, float))
    n = len(y0)
    B = np.broadcast_to(np.asarray(B, float), (n,)).copy()
    cram = np.broadcast_to(np.asarray(cram, float), (n,)).copy()
    M = env.multiplier() if mult is None else np.atleast_2d(mult)
    if len(M) == 1 and n > 1:
        M = np.repeat(M, n, axis=0)
    hs = h if t_end >= 0 else -h
    nsteps = int(np.ceil(abs(t_end) / h))
    keep_every = max(1, int(round(keep_s / h)))
    nsteps = int(np.ceil(nsteps / keep_every)) * keep_every
    out = _rk4_batch(y0, B, cram, np.ascontiguousarray(M), env.env, env.tg0, hs, nsteps, keep_every,
                     env.theta0, GRAVITY_DEGREE)
    times = np.arange(out.shape[0]) * hs * keep_every
    return times, out


def hermite(times, states, tq):
    """Cubic Hermite interpolation of positions at tq from stored (times, states (k, n, 6)).
    Returns (len(tq), n, 3). times monotonic (increasing or decreasing)."""
    tt = np.asarray(times, float)
    flip = tt[-1] < tt[0]
    if flip:
        tt, states = tt[::-1], states[::-1]
    tq = np.asarray(tq, float)
    j = np.clip(np.searchsorted(tt, tq) - 1, 0, len(tt) - 2)
    dt = (tt[j + 1] - tt[j])[:, None, None]
    u = ((tq - tt[j]) / (tt[j + 1] - tt[j]))[:, None, None]
    p0, p1 = states[j, :, :3], states[j + 1, :, :3]
    m0, m1 = states[j, :, 3:] * dt, states[j + 1, :, 3:] * dt
    h00 = 2 * u ** 3 - 3 * u ** 2 + 1
    h10 = u ** 3 - 2 * u ** 2 + u
    h01 = -2 * u ** 3 + 3 * u ** 2
    h11 = u ** 3 - u ** 2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def rtn(r, v):
    rh = r / np.linalg.norm(r, axis=-1, keepdims=True)
    nh = np.cross(r, v)
    nh /= np.linalg.norm(nh, axis=-1, keepdims=True)
    th = np.cross(nh, rh)
    return rh, th, nh


# ------------------------------------------------------------------ orbit determination

SIG_RTN_KM = np.array([0.11, 0.75, 0.18])     # element-set error near epoch (precise-orbit truth, 1.48 x MAD)


def pseudo_obs(tles, jd0, span_days=3.0, per_set=7, back_revs=0.5, fwd_revs=0.5, last_fwd_days=0.0):
    """back_revs, fwd_revs: arc of each set around its epoch, in orbits (per_set points per orbit);
    last_fwd_days: the newest set is also used this far AHEAD of jd0 (its own prediction, known at jd0).

    SGP4 positions of each element set around its own epoch (+-half an orbit), restricted to
    [jd0 - span, jd0]. Returns t (s from jd0), r (km), basis (n, 3, 3) RTN of the obs, set index."""
    T, R, BAS, IDX = [], [], [], []
    newest = max((lambda s: s.jdsatepoch + s.jdsatepochF)(Satrec.twoline2rv(a, b)) for a, b in tles)
    for k, (l1, l2) in enumerate(tles):
        s = Satrec.twoline2rv(l1, l2)
        ep = s.jdsatepoch + s.jdsatepochF
        if ep > jd0 + 1e-9 or ep < jd0 - span_days:
            continue
        P = 2 * np.pi / s.no_kozai / 1440.0           # days
        n = max(per_set, int(round(per_set * (back_revs + fwd_revs))))
        jd = ep + np.linspace(-back_revs * P, fwd_revs * P, n)
        jd = jd[(jd <= jd0 + 1e-9) & (jd >= jd0 - span_days)]
        if last_fwd_days > 0 and abs(ep - newest) < 1e-9:
            m = int(round(per_set * last_fwd_days / P))
            jd = np.r_[jd, ep + np.linspace(P / per_set, last_fwd_days, m)]
        if len(jd) == 0:
            continue
        e, r, v = s.sgp4_array(np.floor(jd), jd - np.floor(jd))
        ok = e == 0
        if not ok.any():
            continue
        rh, th, nh = rtn(r[ok], v[ok])
        T.append((jd[ok] - jd0) * 86400.0)
        R.append(r[ok])
        BAS.append(np.stack([rh, th, nh], axis=1))
        IDX.append(np.full(ok.sum(), k))
    if not T:
        raise ValueError("no pseudo-observations")
    return np.concatenate(T), np.concatenate(R), np.concatenate(BAS), np.concatenate(IDX)


class OrbitFit:
    """Result of fit_orbit: state at t0 (TEME), drag coefficient B, covariance of (state, lnB),
    residual RMS (normalised) and the environment used."""

    def __init__(self, jd0, y0, B, cov, rms, env, n_obs, n_sets, cram):
        self.jd0, self.y0, self.B, self.cov, self.rms = jd0, y0, B, cov, rms
        self.env, self.n_obs, self.n_sets, self.cram = env, n_obs, n_sets, cram

    def predict(self, t_end_s, mult=None, h=STEP_S, keep_s=60.0):
        return propagate(self.env, self.y0[None], t_end_s, self.B, self.cram, mult, h, keep_s)


# Settings of the orbit fit, shared by the validation, the daily run, the ISS study and the export so that
# what is scored is what is issued. "improved" was chosen on the original periods (fit_experiment2.parquet)
# and becomes operational only if it passes docs/predictor_holdout_plan_2.md.
FIT_SETTINGS = {
    "operational": dict(),
    "improved": dict(obs=dict(back_revs=4, fwd_revs=0.5, per_set=6, last_fwd_days=2.0), sigT_per_day=1.0),
}
FIT_MODE = os.environ.get("PREDICTOR_FIT", "").strip() or "operational"


def fit_settings():
    return {k: dict(v) if isinstance(v, dict) else v for k, v in FIT_SETTINGS[FIT_MODE].items()}


def fit_file(kind, mode=None):
    """Blend weights or error floor (kind "blend" or "floor") that belong to an orbit fit."""
    mode = mode or FIT_MODE
    return C.STORE / "predictor" / (f"{kind}.json" if mode == "operational" else f"{kind}_{mode}.json")


def fit_orbit(tles, drivers, span_days=3.0, horizon_days=7.0, cram=0.0, B_prior=None, B_prior_sig=1.0,
              mult_fit=None, iters=8, h=STEP_S, mult_fn=None, obs=None, sigT_per_day=0.0):
    """Fit state and drag coefficient at the epoch of the latest element set to all element sets in
    the previous span_days. tles: list of (line1, line2), any order. The environment covers the fit
    span and the prediction horizon. B_prior (m^2/kg) with log-sigma B_prior_sig regularises B
    (e.g. from DISCOS area and mass); default prior from the latest element set's B*."""
    sats = [Satrec.twoline2rv(a, b) for a, b in tles]
    eps = np.array([s.jdsatepoch + s.jdsatepochF for s in sats])
    last = int(np.argmax(eps))
    jd0 = eps[last]
    ref = sats[last]
    env = Environment(jd0, -span_days * 86400 - 3600, horizon_days * 86400 + 3600, ref, drivers)
    extra = None
    if mult_fn is not None:                 # density correction computed on this environment's grid
        extra = mult_fn(env)
        mult_fit = np.atleast_2d(extra[0])
    t_obs, r_obs, bas, idx = pseudo_obs(tles, jd0, span_days, **(obs or {}))
    sig = np.tile(SIG_RTN_KM, (len(t_obs), 1)).astype(float)
    if sigT_per_day:                       # a set's along-track error grows with the time from its epoch
        sig[:, 1] = np.hypot(sig[:, 1], sigT_per_day * np.abs(t_obs - (eps[idx] - jd0) * 86400.0) / 86400.0)
    w_set = np.bincount(idx)
    w = 1.0 / np.sqrt(np.maximum(w_set[idx] / 2.0, 1.0))           # correlated points of one set
    e, r0, v0 = ref.sgp4(np.floor(jd0), jd0 - np.floor(jd0))
    bstar = ref.bstar
    if B_prior is None:
        B_prior = BSTAR_TO_B * bstar if bstar > 1e-7 else 0.01
        B_prior_sig = 1.5
    p = np.r_[r0, v0, np.log(max(B_prior, 1e-5))]
    scale = np.r_[np.full(3, 0.1), np.full(3, 1e-4), 0.05]
    t_min, t_max = min(t_obs.min(), -1.0), t_obs.max()
    ahead = t_obs > 0

    def model(P):
        """positions at t_obs for each parameter row of P (m, 7)."""
        tt, st = propagate(env, P[:, :6], t_min, np.exp(P[:, 6]), cram, mult_fit, h, 60.0)
        out = hermite(tt, st, np.minimum(t_obs, 0.0))                     # (n_obs, m, 3)
        if ahead.any():
            tt, st = propagate(env, P[:, :6], t_max + 120.0, np.exp(P[:, 6]), cram, mult_fit, h, 60.0)
            out[ahead] = hermite(tt, st, t_obs[ahead])
        return out

    def resid(pos):
        d = pos - r_obs[:, None, :]
        q = np.einsum("nij,nmj->nmi", bas, d) / sig[:, None, :]          # (n_obs, m, 3)
        return (q * w[:, None, None]).transpose(1, 0, 2).reshape(pos.shape[1], -1)

    lam = 1e-3
    for it in range(iters):
        P = np.repeat(p[None], 8, axis=0)
        for j in range(7):
            P[j + 1, j] += scale[j]
        res = resid(model(P))
        r_nom = np.r_[res[0], (p[6] - np.log(B_prior)) / B_prior_sig]
        J = np.zeros((len(r_nom), 7))
        J[:-1] = ((res[1:] - res[0]) / scale[:, None]).T
        J[-1, 6] = 1.0 / B_prior_sig
        A = J.T @ J
        g = J.T @ r_nom
        cost0 = r_nom @ r_nom
        improved = False
        for _ in range(6):
            dp = -np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
            pt = p + dp
            rt_ = resid(model(pt[None]))[0]
            ct = rt_ @ rt_ + ((pt[6] - np.log(B_prior)) / B_prior_sig) ** 2
            if ct < cost0:
                p, lam, improved = pt, lam / 3, True
                break
            lam *= 10
        if not improved or np.abs(dp / scale).max() < 1e-3:
            break
    res = resid(model(p[None]))[0]
    dof = max(1, len(res) - 7)
    rms = float(np.sqrt(res @ res / dof))
    try:
        cov = np.linalg.inv(A) * max(1.0, rms ** 2)
    except np.linalg.LinAlgError:
        cov = np.full((7, 7), np.nan)
    fit = OrbitFit(jd0, p[:6], float(np.exp(p[6])), cov, rms, env, len(t_obs), int((w_set > 0).sum()), cram)
    fit.mult = None if mult_fit is None else np.atleast_2d(mult_fit)[0]
    fit.extra = extra
    return fit


def drivers_persistence(drivers_full, jd0):
    """Space-weather drivers as known at jd0, held constant afterwards (an honest no-forecast case)."""
    from .drivers import Drivers
    import pandas as pd
    t = pd.Timestamp((jd0 - 2440587.5) * 86400, unit="s")
    three = drivers_full.three[drivers_full.three.index + pd.Timedelta("3h") <= t].copy()          # finished intervals only
    daily = drivers_full.daily[drivers_full.daily.index < t.floor("D")].copy()  # daily values of past days
    if not len(three) or not len(daily) or t - three.index[-1] > pd.Timedelta("27h") or t - daily.index[-1] > pd.Timedelta("4D"):
        raise ValueError(f"space-weather data end too long before {t}: Kp {three.index.max()}, F10.7 {daily.index.max()}")
    fut3 = pd.date_range(three.index[-1] + pd.Timedelta("3h"), periods=8 * 12, freq="3h")
    three = pd.concat([three, pd.DataFrame({c: three[c].iloc[-1] for c in three.columns}, index=fut3)])
    futd = pd.date_range(daily.index[-1] + pd.Timedelta("1D"), periods=12, freq="1D")
    daily = pd.concat([daily, pd.DataFrame({c: daily[c].iloc[-1] for c in daily.columns}, index=futd)])
    daily.loc[futd, "Ap"] = three.ap.resample("1D").mean().reindex(futd).ffill().to_numpy()   # consistent with the 3-h ap
    return Drivers(three, daily)


_DISCOS = None


def b_prior(norad, cd=2.2, log_sigma=0.6):
    """Drag-coefficient prior B = Cd * A/m (m^2/kg) from ESA DISCOS mean cross-section and mass, or
    None if the object has no DISCOS entry. log_sigma covers attitude and Cd uncertainty."""
    global _DISCOS
    if _DISCOS is None:
        try:
            import pandas as pd
            from . import config as C
            d = pd.read_parquet(C.STORE / "discos" / "discos_objects.parquet", columns=["satno", "area_to_mass"])
            d = d.dropna().drop_duplicates("satno")
            _DISCOS = dict(zip(d.satno.astype(int), d.area_to_mass.astype(float)))
        except Exception:                                                # noqa: BLE001
            _DISCOS = {}
    am = _DISCOS.get(int(norad))
    if am is None or not (1e-5 < am < 5):
        return None, None
    return cd * am, log_sigma


_KP_AP = (np.array([0, 1/3, 2/3, 1, 4/3, 5/3, 2, 7/3, 8/3, 3, 10/3, 11/3, 4, 13/3, 14/3, 5, 16/3, 17/3, 6,
                    19/3, 20/3, 7, 22/3, 23/3, 8, 25/3, 26/3, 9]),
          np.array([0, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 22, 27, 32, 39, 48, 56, 67, 80, 94, 111, 132, 154,
                    179, 207, 236, 300, 400], float))


def kp_to_ap(kp):
    return np.interp(np.asarray(kp, float), *_KP_AP)


def drivers_forecast(drivers_full, jd0, forecasts):
    """Space-weather drivers as a forecaster had them at jd0: observed history up to jd0, then the
    latest NOAA SWPC 3-day Kp forecast issued before jd0 (3-hourly), its last value held beyond its
    end; F10.7 held at its last value. forecasts: DataFrame(issued, valid, kp_pred). Falls back to
    persistence when no forecast was issued in the previous 36 h."""
    import pandas as pd
    from .drivers import Drivers
    base = drivers_persistence(drivers_full, jd0)
    t = pd.Timestamp((jd0 - 2440587.5) * 86400, unit="s")
    f = forecasts[(forecasts.issued <= t) & (forecasts.issued > t - pd.Timedelta("36h"))]
    if f.empty:
        return base
    f = f[f.issued == f.issued.max()].sort_values("valid")
    f = f[f.valid + pd.Timedelta("3h") > t]
    if f.empty:
        return base
    three = base.three.copy()
    fut = three.index >= t.floor("3h")
    e0 = pd.Timestamp("2000-01-01")
    xq = (three.index[fut] - e0).total_seconds().to_numpy()
    xf = (pd.DatetimeIndex(f.valid) - e0).total_seconds().to_numpy()
    kp = f.kp_pred.to_numpy()[np.clip(np.searchsorted(xf, xq, side="right") - 1, 0, len(xf) - 1)]   # 3-h blocks
    three.loc[fut, "kp"] = kp
    three.loc[fut, "ap"] = kp_to_ap(kp)
    daily = base.daily.copy()
    dap = three.ap.resample("1D").mean()
    futd = daily.index >= t.floor("D")
    daily.loc[futd, "Ap"] = dap.reindex(daily.index[futd]).ffill().to_numpy()
    return Drivers(three, daily)


LEAD_EDGES_H = [-12, 24, 48, 96]
KP_EDGES = [-1, 3, 4, 5, 6, 10]


def kp_forecast_errors(forecasts, three_obs, exclude=None):
    """Error of the NOAA SWPC Kp forecast (observed - forecast) by lead time and forecast level:
    mean (bias) and standard deviation per cell. exclude=(t0, t1): leave out forecasts valid in that
    span (for honest scoring of a period). SWPC tends to over-forecast storms: at forecast Kp 5-6 the
    observed Kp was lower by about 2 on average (2024-2026 archive)."""
    import pandas as pd
    f = forecasts.copy()
    f["obs"] = three_obs.kp.reindex(pd.DatetimeIndex(f.valid)).to_numpy()
    f = f.dropna(subset=["obs"])
    if exclude is not None:
        f = f[(f.valid < exclude[0]) | (f.valid > exclude[1])]
    f["err"] = f.obs - f.kp_pred
    f["li"] = np.digitize((f.valid - f.issued).dt.total_seconds() / 3600, LEAD_EDGES_H[1:-1])
    f["ki"] = np.digitize(f.kp_pred, KP_EDGES[1:-1])
    g = f.groupby(["li", "ki"]).err
    t = pd.DataFrame(dict(n=g.size(), bias=g.mean(), sd=g.std())).reset_index()
    t.loc[t.n < 30, "bias"] = t.loc[t.n < 30, "bias"] * t.loc[t.n < 30, "n"] / 30     # shrink sparse cells
    t["sd"] = t.sd.fillna(2.0)
    return t


def _err_lookup(table, lead_h, kp):
    li = np.digitize(lead_h, LEAD_EDGES_H[1:-1])
    ki = np.digitize(kp, KP_EDGES[1:-1])
    m = {(a, b): (c, d) for a, b, c, d in zip(table.li, table.ki, table.bias, table.sd)}
    out = np.array([m.get((a, b), (0.0, 1.5)) for a, b in zip(np.atleast_1d(li), np.atleast_1d(ki))])
    return out[:, 0], out[:, 1]


def drivers_forecast_calibrated(drivers_full, jd0, forecasts, err_table):
    """drivers_forecast with the SWPC Kp forecast corrected for its measured bias, and the forecast's
    remaining uncertainty (sd of Kp) attached as .kp_sigma (pd.Series on the 3-h index; 0 for the past)."""
    import pandas as pd
    from .drivers import Drivers
    d = drivers_forecast(drivers_full, jd0, forecasts)
    t = pd.Timestamp((jd0 - 2440587.5) * 86400, unit="s")
    three = d.three.copy()
    fut = three.index >= t.floor("3h")
    lead_h = (three.index[fut] - t).total_seconds().to_numpy() / 3600
    bias, sd = _err_lookup(err_table, np.minimum(lead_h, 95), three.kp.to_numpy()[fut])
    kp = np.clip(three.kp.to_numpy()[fut] + bias, 0, 9)
    three.loc[fut, "kp"] = kp
    three.loc[fut, "ap"] = kp_to_ap(kp)
    daily = d.daily.copy()
    dap = three.ap.resample("1D").mean()
    futd = daily.index >= t.floor("D")
    daily.loc[futd, "Ap"] = dap.reindex(daily.index[futd]).ffill().to_numpy()
    out = Drivers(three, daily)
    sig = pd.Series(0.0, index=three.index)
    sig[fut] = sd
    out.kp_sigma = sig
    out.t_pred = t
    return out


def storm_sigma_ln(env, drivers, ref_satrec):
    """Log-density uncertainty along the environment grid that comes from the uncertainty of the Kp
    forecast: NRLMSIS with the future Kp raised by 1.645 forecast-error standard deviations (measured
    per lead time and forecast level), ln(rho_high / rho) / 1.645. Zero before the prediction time."""
    import pandas as pd
    from .drivers import Drivers
    if not hasattr(drivers, "kp_sigma"):
        return np.zeros(len(env.t))
    three = drivers.three.copy()
    fut = three.index >= drivers.t_pred.floor("3h")
    sd3 = drivers.kp_sigma.reindex(three.index).fillna(0).to_numpy()[fut]
    # the storm side of the forecast error, through the full non-linear model: Kp raised by its 90%
    # one-sided error (1.645 sd), converted back to a log-density standard deviation
    kp = np.clip(three.kp.to_numpy()[fut] + 1.645 * sd3, 0, 9)
    three.loc[fut, "kp"] = kp
    three.loc[fut, "ap"] = kp_to_ap(kp)
    daily = drivers.daily.copy()
    dap = three.ap.resample("1D").mean()
    futd = daily.index >= drivers.t_pred.floor("D")
    daily.loc[futd, "Ap"] = dap.reindex(daily.index[futd]).ffill().to_numpy()
    env_hi = Environment(env.jd0, env.t[0], env.t[-1] - GRID_S, ref_satrec, Drivers(three, daily))
    n = min(len(env.t), len(env_hi.t))
    sens = np.zeros(len(env.t))
    sens[:n] = np.log(np.maximum(env_hi.env[:n, 0], 1e-30) / np.maximum(env.env[:n, 0], 1e-30))
    return np.abs(sens) / 1.645 * (env.t > 0)
