"""Hazard of a breakup cloud to catalogued objects: expected collisions per object and day, and fragment density.

    frags = sbm_fragments("collision", 1000, projectile_mass_kg=10, impact_speed_kms=10, lc_min_m=0.01, rng=1)
    frags, weight = sample_cloud(frags, 5000, rng=2)        # 1 cm clouds are large: a weighted sample
    r, v = cloud_states(r0, v0, frags, rng=3)
    cloud = cloud_satrecs(epoch, r, v, frags["am_m2kg"])
    haz = cloud_hazard(cloud, frags["mass_kg"], satrecs, radii_m, epoch, days=30, weights=weight)
    den = density_table(cloud, frags["mass_kg"], epoch, days=30, weights=weight)

METHOD (cloud_hazard). Two orbits can only meet on the line where their planes cross. For each window of a day,
each object and each fragment, both SGP4 orbits are evaluated at the two ends of that line: radii r_o, r_f (km),
velocities (km/s), and passage times. With transverse speeds u_o, u_f, angle I between the planes and relative
speed w, an object passage collides with a fragment, on average,
        sigma * w * K_h(r_o - r_f) * K_tau(t_o - t_f) / (u_o u_f sin I)                                   (1)
times, sigma = pi (R + r)^2 being the collision cross-section. K_h (1/km) and K_tau (1/s) are densities of the
radial and timing offsets. If the offsets were known exactly these would be delta functions, and the answer 0 or
1; here they are Epanechnikov kernels of half-width h_km and tau_s, which stand for the uncertainty of the fragment
orbits. In its first hours a cloud is a short dense arc, narrower than K_tau, so during the first
24 h after the breakup (the epoch of the cloud's Satrecs) tau grows in proportion to the age of the cloud and the
orbits are renewed every hour. Replacing K_tau by 1/T_f (phases="random") gives the classical Opik-Wetherill rate for fixed planes.
The result is an expected NUMBER for the given cloud; the probability of at least one hit is 1 - exp(-N).

Frame: TEME of date. Units: km, km/s, kg, m (sizes), days. Times are UTC. Altitudes are above a sphere of
6378.135 km (WGS-72) and latitudes are geocentric.
"""
import warnings

import numba as nb
import numpy as np
import pandas as pd
from sgp4.api import SatrecArray

from .breakup import RE_WGS72, bstar_from_b

DEAD_PERIGEE_KM = 100.0             # a fragment whose mean perigee is lower has re-entered
MIN_SIN_I = 3e-3                    # planes closer than 0.17 deg: eq. (1) is singular, sin I is held here
SIZES_M = (0.01, 0.10)              # the two size limits reported, characteristic length in m
YOUNG_WINDOWS = 24                  # windows per day during the first 24 h after the breakup
MIN_TAU_S = 5.0                     # smallest timing kernel used for a young cloud
N_SAMPLE, N_GRID = 64, 128          # SGP4 points per orbit, and nodes of the interpolation table


# ---------------------------------------------------------------- fragments
def fragment_sizes(cloud, masses_kg, cd=2.2):
    """(characteristic length m, cross-section m^2) of fragments, from their Satrecs' B* and masses (kg).
    A/m = B / cd with B = 2 B* / rho0 (breakup.bstar_from_b), area = A/m x mass, and the length follows from
    Eqs. 8-9 of the breakup model. cd must be the value given to cloud_satrecs. None entries give NaN."""
    am = np.array([np.nan if s is None else s.bstar for s in cloud], float) / (bstar_from_b(1.0) * cd)
    area = am * np.asarray(masses_kg, float)
    lc = np.where(area < 0.540424 * 0.00167 ** 2, np.sqrt(area / 0.540424), (area / 0.556945) ** (1 / 2.0047077))
    return lc, area


def sample_cloud(fragments, n, rng=None, keep_above_m=0.10):
    """Weighted sample of at most n fragments: (rows of `fragments`, weights).

    Every fragment of keep_above_m (m) or larger is kept with weight 1; the smaller ones are drawn without
    replacement and each stands for weight = (number of small ones) / (number drawn). Counts are therefore
    preserved. rng: None, a seed or a numpy Generator."""
    rng = np.random.default_rng(rng)
    lc = fragments["lc_m"].to_numpy(float)
    big, small = np.flatnonzero(lc >= keep_above_m), np.flatnonzero(lc < keep_above_m)
    take = min(len(small), n - len(big))
    if take < 0 or (take == 0 and len(small)):
        raise ValueError(f"n = {n} leaves no room for small fragments: {len(big)} are {keep_above_m} m or larger")
    pick = np.sort(np.r_[big, rng.choice(small, take, replace=False)]).astype(int)
    return fragments.iloc[pick], np.where(lc[pick] >= keep_above_m, 1.0, len(small) / max(take, 1))


def _start(t_utc):
    """(Julian date at 0 h, day fraction) of t_utc (UTC if it has no zone)."""
    t = pd.Timestamp(t_utc)
    t = t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t
    return t.normalize().to_julian_date(), (t - t.normalize()) / pd.Timedelta(days=1)


def _cloud_arrays(cloud, masses_kg, weights, cd):
    """Usable fragments: (Satrecs, length m, radius m, weight). Warns when the cloud holds nothing near 1 cm."""
    masses = np.asarray(masses_kg, float)
    w = np.ones(len(masses)) if weights is None else np.asarray(weights, float)
    if not len(cloud) == len(masses) == len(w):
        raise ValueError("cloud, masses_kg and weights must have the same length")
    lc, area = fragment_sizes(cloud, masses, cd)
    ok = np.flatnonzero(np.isfinite(lc))
    if len(ok) and lc[ok].min() > 1.5 * SIZES_M[0]:
        warnings.warn(f"the smallest fragment is {100 * lc[ok].min():.1f} cm: the results for '> 1 cm' leave out "
                      f"everything smaller (use lc_min_m=0.01 in sbm_fragments)", RuntimeWarning, stacklevel=3)
    return [cloud[j] for j in ok], lc[ok] * (1 + 1e-9), np.sqrt(area[ok] / np.pi), w[ok]


# ---------------------------------------------------------------- orbits as tables
def _mean_elements(sats, jd, fr):
    """(n,4) mean elements at jd + fr: a (km), e, mean anomaly (rad), mean motion (rad/min); NaN if SGP4 fails."""
    out = np.full((len(sats), 4), np.nan)
    for j, s in enumerate(sats):
        if s is not None and s.sgp4(jd, fr)[0] == 0:
            out[j] = s.am * RE_WGS72, s.em, s.mm, s.nm
    return out


@nb.njit(cache=True)
def _resample(q, y, period, grid):
    """Values y (k,4) at increasing angles q in [0,4) to a uniform grid of `grid` nodes on [0,4);
    column 3 is time (min), which grows by `period` per turn. The angle is dimensionless, see _angle."""
    k = len(q)
    order = np.argsort(q)
    out = np.empty((grid, 4), np.float32)
    j = 0
    for g in range(grid):
        x = 4.0 * g / grid
        while j < k and q[order[j]] <= x:
            j += 1
        a, b = order[(j - 1) % k], order[j % k]
        qa, qb = q[a] - (4.0 if j == 0 else 0.0), q[b] + (4.0 if j == k else 0.0)
        f = (x - qa) / (qb - qa) if qb > qa else 0.0
        for c in range(3):
            out[g, c] = y[a, c] + f * (y[b, c] - y[a, c])
        dt = (y[b, 3] - y[a, 3]) % period
        out[g, 3] = y[a, 3] + f * dt
    return out


@nb.njit(cache=True)
def _angle(c, s):
    """Monotonic stand-in for atan2(s, c), in [0, 4): one division instead of an arctangent. Any scale."""
    q = s / (abs(c) + abs(s) + 1e-300)
    if c < 0:
        return 2.0 - q
    return q if q >= 0 else q + 4.0


@nb.njit(cache=True, parallel=True)
def _geometry(r, v, t, turn, basis, table, period):
    """Fills basis, table and period of _orbit_tables from SGP4 points r (km), v (km/s), TEME, at times t (min):
    arrays (n, N_SAMPLE + 1, ...), the last point being the first one `turn` (min) later."""
    m = r.shape[1] - 1
    for j in nb.prange(len(r)):
        nx = ny = nz = 0.0
        for k in range(m):
            x, y, z = r[j, k, 0], r[j, k, 1], r[j, k, 2]
            a, b, c = v[j, k, 0], v[j, k, 1], v[j, k, 2]
            nx, ny, nz = nx + y * c - z * b, ny + z * a - x * c, nz + x * b - y * a
        h = np.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / h, ny / h, nz / h
        ex, ey, ez = (-ny, nx, 0.0) if abs(nz) < 0.9 else (0.0, -nz, ny)            # z x n, or x x n
        h = np.sqrt(ex * ex + ey * ey + ez * ez)
        ex, ey, ez = ex / h, ey / h, ez / h
        gx, gy, gz = ny * ez - nz * ey, nz * ex - nx * ez, nx * ey - ny * ex        # n x e1
        basis[j, 0, 0], basis[j, 0, 1], basis[j, 0, 2] = ex, ey, ez
        basis[j, 1, 0], basis[j, 1, 1], basis[j, 1, 2] = gx, gy, gz
        basis[j, 2, 0], basis[j, 2, 1], basis[j, 2, 2] = nx, ny, nz
        q, p = np.empty(m), np.empty((m, 4))
        c0 = d0 = c1 = d1 = 0.0
        for k in range(m + 1):
            x, y, z = r[j, k, 0], r[j, k, 1], r[j, k, 2]
            a, b, c = v[j, k, 0], v[j, k, 1], v[j, k, 2]
            c1, d1 = x * ex + y * ey + z * ez, x * gx + y * gy + z * gz
            if k == m:
                break
            if k == 0:
                c0, d0 = c1, d1
            rr = np.sqrt(x * x + y * y + z * z)
            vr = (x * a + y * b + z * c) / rr
            q[k] = min(_angle(c1, d1), 4.0 - 1e-12)
            p[k, 0], p[k, 1], p[k, 3] = rr, vr, t[j, k]
            p[k, 2] = np.sqrt(max(a * a + b * b + c * c - vr * vr, 1e-12))
        late = np.arctan2(c0 * d1 - d0 * c1, c0 * c1 + d0 * d1)                     # angle gained after `turn`
        period[j] = turn[j] - late * p[0, 0] / p[0, 2] / 60.0
        table[j] = _resample(q, p, period[j], table.shape[1])


def _orbit_tables(sats, el, jd, fr):
    """One turn of every orbit around the time jd + fr, from SGP4 itself.

    el: _mean_elements at that time. Returns the plane basis (n,3,3) [e1, e2, normal] in TEME, a table
    (n, N_GRID, 4) over the in-plane angle of radius (km), radial speed, transverse speed (km/s) and passage
    time (min from jd + fr), and the time between passages of a fixed direction (min; NaN if SGP4 fails)."""
    n = len(sats)
    _, e, m0, mm = el.T
    nu = 2 * np.pi * np.arange(N_SAMPLE) / N_SAMPLE
    ea = 2 * np.arctan2(np.sqrt(1 - e)[:, None] * np.sin(nu / 2), np.sqrt(1 + e)[:, None] * np.cos(nu / 2))
    ma = ea - e[:, None] * np.sin(ea)
    turn = 2 * np.pi / mm
    t = ((ma - m0[:, None] + np.pi) % (2 * np.pi) - np.pi) / mm[:, None]            # min
    t = np.c_[t, t[:, 0] + turn]                                                    # the first point, one turn later
    r, v = np.zeros((n, N_SAMPLE + 1, 3)), np.zeros((n, N_SAMPLE + 1, 3))
    day, when, bad = np.full(N_SAMPLE + 1, jd), fr + t / 1440.0, np.zeros(n, bool)
    for j, s in enumerate(sats):
        err, r[j], v[j] = s.sgp4_array(day, when[j])
        bad[j] = err.any()
    r[bad], v[bad] = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)                               # placeholder, dropped by NaN period
    basis, table, period = np.empty((n, 3, 3)), np.empty((n, N_GRID, 4), np.float32), np.empty(n)
    _geometry(r, v, t, turn, basis, table, period)
    period[bad] = np.nan
    return basis, table, period


# ---------------------------------------------------------------- pair sum
@nb.njit(cache=True, parallel=True, fastmath=False)
def _pair_sum(bo, to, po, ro, bf, tf, pf, rf, wf, big, half_min, h, tau, random_phase, out):
    """Adds eq. (1), summed over fragments and passages in a window of +-half_min minutes, to out (n_objects, 2)
    [> 1 cm, > 10 cm]. b*: plane bases; t*: tables; p*: periods (min); ro, rf: radii (km); wf: weights;
    big: fragment >= 10 cm; h (km), tau (s): kernel half-widths."""
    n_f, g = len(pf), to.shape[1]
    rad_f = tf[:, :, 0].copy()
    lo_f, hi_f = np.empty(n_f), np.empty(n_f)
    for j in range(n_f):
        lo_f[j], hi_f[j] = rad_f[j].min() - h, rad_f[j].max() + h
    scale = g / 4.0
    for i in nb.prange(len(po)):
        a1, a2, an = bo[i, 0], bo[i, 1], bo[i, 2]
        rad_o = to[i, :, 0]
        lo, hi = rad_o.min(), rad_o.max()
        s_all = s_big = 0.0
        for j in range(n_f):
            if lo > hi_f[j] or hi < lo_f[j]:
                continue
            fn = bf[j, 2]
            dx = an[1] * fn[2] - an[2] * fn[1]                                      # line of the two planes
            dy = an[2] * fn[0] - an[0] * fn[2]
            dz = an[0] * fn[1] - an[1] * fn[0]
            qo = _angle(dx * a1[0] + dy * a1[1] + dz * a1[2], dx * a2[0] + dy * a2[1] + dz * a2[2]) * scale
            qf = _angle(dx * bf[j, 0, 0] + dy * bf[j, 0, 1] + dz * bf[j, 0, 2],
                        dx * bf[j, 1, 0] + dy * bf[j, 1, 1] + dz * bf[j, 1, 2]) * scale
            for end in range(2):
                xo, xf = qo + end * 2.0 * scale, qf + end * 2.0 * scale
                ko, kf = int(xo), int(xf)
                uo, uf = xo - ko, xf - kf
                ko, kf = ko % g, kf % g
                lo1, lf1 = (ko + 1) % g, (kf + 1) % g
                x = (rad_o[ko] + uo * (rad_o[lo1] - rad_o[ko]) - rad_f[j, kf] - uf * (rad_f[j, lf1] - rad_f[j, kf])) / h
                if x * x >= 1.0:
                    continue
                vro, vto = to[i, ko, 1] + uo * (to[i, lo1, 1] - to[i, ko, 1]), to[i, ko, 2] + uo * (to[i, lo1, 2] - to[i, ko, 2])
                vrf, vtf = tf[j, kf, 1] + uf * (tf[j, lf1, 1] - tf[j, kf, 1]), tf[j, kf, 2] + uf * (tf[j, lf1, 2] - tf[j, kf, 2])
                if random_phase:
                    timing = 2.0 * half_min / po[i] / (pf[j] * 60.0)
                else:
                    # tables run through one turn; between the last node and the first, time grows by one period
                    a, b = to[i, ko, 3], to[i, lo1, 3]
                    t_o = a + uo * ((b - a) % po[i])
                    a, b = tf[j, kf, 3], tf[j, lf1, 3]
                    t_f = a + uf * ((b - a) % pf[j])
                    t_o -= po[i] * np.floor((t_o + half_min) / po[i])               # first passage in the window
                    timing = 0.0
                    while t_o < half_min:
                        d = t_o - t_f
                        d = 60.0 * (d - pf[j] * np.round(d / pf[j])) / tau
                        if d * d < 1.0:
                            timing += 0.75 / tau * (1.0 - d * d)
                        t_o += po[i]
                    if timing == 0.0:
                        continue
                sin_i = max(np.sqrt(dx * dx + dy * dy + dz * dz), MIN_SIN_I)
                cos_i = an[0] * fn[0] + an[1] * fn[1] + an[2] * fn[2]
                w = np.sqrt(max((vro - vrf) ** 2 + vto * vto + vtf * vtf - 2.0 * vto * vtf * cos_i, 0.0))
                sigma = np.pi * (ro[i] + rf[j]) ** 2
                y = wf[j] * sigma * w * 0.75 / h * (1.0 - x * x) * timing / (vto * vtf * sin_i)
                s_all += y
                if big[j]:
                    s_big += y
        out[i, 0] += s_all
        out[i, 1] += s_big


def cloud_hazard(cloud, masses_kg, objects, radii_m, t0_utc, days=30, *, weights=None, cd=2.2, h_km=10.0,
                 tau_s=90.0, windows_per_day=2, phases="sgp4", workers=None):
    """Expected number of collisions of each catalogued object with the cloud, per day.

    cloud: Satrecs of the fragments (None entries are skipped); masses_kg: their masses (kg); weights: number of
    real fragments each one stands for (sample_cloud). objects: Satrecs; radii_m: their hard-body radii (m).
    t0_utc: start, normally the breakup epoch (UTC if it has no zone); days: number of 24 h days.
    cd: drag coefficient used in cloud_satrecs. h_km, tau_s: kernel half-widths (km, s), see the module text.
    windows_per_day: how often both sets of orbits are renewed (at least 24 in a day that starts within 24 h
    of the breakup, when tau is reduced as well). phases: "sgp4" uses where each fragment is on its
    orbit; "random" averages over that (right once the cloud has closed into a ring, smoother always).
    workers: threads (default: all).

    Returns a DataFrame with one row per object and day: object (position in `objects`), day (0 = the first 24 h),
    n_gt1cm, n_gt10cm (expected collisions with fragments of characteristic length >= 1 cm and >= 10 cm).
    attrs: n_fragments, n_dead (per day), smallest_lc_m, h_km, tau_s, phases.

    An object for which SGP4 fails counts NaN from that window's day; fragments with a mean perigee under
    100 km, or for which SGP4 fails, count as re-entered. Objects are treated as spheres of radius radii_m and
    fragments as spheres of radius sqrt(area / pi)."""
    if phases not in ("sgp4", "random"):
        raise ValueError("phases must be 'sgp4' or 'random'")
    radii = np.asarray(radii_m, float)
    if radii.shape != (len(objects),) or not (radii >= 0).all():
        raise ValueError("radii_m needs one non-negative radius per object")
    sats, lc, rad, w = _cloud_arrays(cloud, masses_kg, weights, cd)
    use = np.flatnonzero(lc >= SIZES_M[0])
    sats, lc, rad, w = [sats[j] for j in use], lc[use], rad[use], w[use]
    jd, fr0 = _start(t0_utc)
    birth = sats[0].jdsatepoch + sats[0].jdsatepochF - jd if sats else 0.0          # breakup, days from jd
    young = [-1e-6 <= fr0 + day - birth < 1 - 1e-6 for day in range(days)]
    split = [max(windows_per_day, YOUNG_WINDOWS) if y else windows_per_day for y in young]
    windows = [(day, m, split[day]) for day in range(days) for m in range(split[day])]
    n_o, out, dead = len(objects), np.zeros((days, len(objects), 2)), np.zeros(days, int)
    old = nb.get_num_threads()
    if workers:
        nb.set_num_threads(min(workers, nb.config.NUMBA_NUM_THREADS))
    try:
        for day, m, per_day in windows:
            fr = fr0 + day + (m + 0.5) / per_day
            tau = max(tau_s * np.clip(fr - birth, 0.0, 1.0), min(MIN_TAU_S, tau_s))
            ef, eo = _mean_elements(sats, jd, fr), _mean_elements(objects, jd, fr)
            per, apo = ef[:, 0] * (1 - ef[:, 1]), ef[:, 0] * (1 + ef[:, 1])
            live = np.flatnonzero(per > RE_WGS72 + DEAD_PERIGEE_KM)                 # False for NaN
            dead[day] = max(dead[day], len(sats) - len(live))
            out[day, np.isnan(eo[:, 0])] = np.nan
            if not len(live):
                continue
            # 40 km: periodic terms of both orbits
            near = np.flatnonzero((eo[:, 0] * (1 - eo[:, 1]) < apo[live].max() + h_km + 40.0)
                                  & (eo[:, 0] * (1 + eo[:, 1]) > per[live].min() - h_km - 40.0))
            bf, tf, pf = _orbit_tables([sats[j] for j in live], ef[live], jd, fr)
            bo, to, po = _orbit_tables([objects[j] for j in near], eo[near], jd, fr)
            okf, oko = np.isfinite(pf), np.isfinite(po)
            live, near = live[okf], near[oko]
            part = np.zeros((len(near), 2))
            if len(live) and len(near):
                _pair_sum(bo[oko], to[oko], po[oko], radii[near] / 1e3, bf[okf], tf[okf], pf[okf], rad[live] / 1e3,
                          w[live], lc[live] >= SIZES_M[1], 720.0 / per_day, h_km, tau, phases == "random", part)
            out[day, near] += part
    finally:
        nb.set_num_threads(old)
    df = pd.DataFrame(dict(object=np.tile(np.arange(n_o), days), day=np.repeat(np.arange(days), n_o),
                           n_gt1cm=out[:, :, 0].ravel(), n_gt10cm=out[:, :, 1].ravel()))
    df.attrs.update(n_fragments=len(sats), n_dead=dead.tolist(), smallest_lc_m=float(lc.min()) if len(lc) else None,
                    h_km=h_km, tau_s=tau_s, phases=phases)
    return df


# ---------------------------------------------------------------- density
def density_table(cloud, masses_kg, t0_utc, days=30, *, alt_edges_km=None, lat_edges_deg=None, weights=None,
                  cd=2.2, times_per_day=100, per_day=False, rng=0):
    """Mean fragment density by altitude and latitude over `days` days from t0_utc (UTC if it has no zone).

    alt_edges_km: band edges (km above 6378.135 km; default 200 to 2000 by 50). lat_edges_deg: geocentric latitude
    edges (default -90 to 90 by 10). cloud, masses_kg, weights, cd: as in cloud_hazard. The cloud is sampled at
    times_per_day random times in every day (stratified; rng: seed or Generator).

    Returns alt_lo_km, alt_hi_km, lat_lo_deg, lat_hi_deg, density_gt1cm_km3, density_gt10cm_km3 (fragments per
    km^3 with characteristic length >= 1 cm and >= 10 cm), averaged over longitude and time. With per_day=True
    there is a column `day` and one block of rows per day. attrs["outside_gt1cm"]: mean number of live fragments
    outside the altitude bands."""
    alt = np.arange(200.0, 2001.0, 50.0) if alt_edges_km is None else np.asarray(alt_edges_km, float)
    lat = np.arange(-90.0, 91.0, 10.0) if lat_edges_deg is None else np.asarray(lat_edges_deg, float)
    if (np.diff(alt) <= 0).any() or (np.diff(lat) <= 0).any():
        raise ValueError("band edges must increase")
    rng = np.random.default_rng(rng)
    sats, lc, _, w = _cloud_arrays(cloud, masses_kg, weights, cd)
    jd, fr0 = _start(t0_utc)
    count, outside = np.zeros((days, 2, len(alt) - 1, len(lat) - 1)), 0.0
    for day in range(days):
        el = _mean_elements(sats, jd, fr0 + day + 0.5)
        live = np.flatnonzero(el[:, 0] * (1 - el[:, 1]) > RE_WGS72 + DEAD_PERIGEE_KM)
        if not len(live):
            continue
        fr = fr0 + day + (np.arange(times_per_day) + rng.random(times_per_day)) / times_per_day
        err, r, _ = SatrecArray([sats[j] for j in live]).sgp4(np.full(times_per_day, jd), fr)
        rr = np.linalg.norm(r, axis=2)
        phi = np.degrees(np.arcsin(np.clip(r[:, :, 2] / rr, -1, 1)))
        for c, size in enumerate(SIZES_M):
            ww = np.where((err == 0) & (lc[live] >= size)[:, None], w[live][:, None], 0.0) / times_per_day
            count[day, c] = np.histogram2d((rr - RE_WGS72).ravel(), phi.ravel(), [alt, lat], weights=ww.ravel())[0]
            if c == 0:
                outside += (ww.sum() - count[day, 0].sum()) / days
    vol = (2 * np.pi / 3 * np.diff((RE_WGS72 + alt) ** 3))[:, None] * np.diff(np.sin(np.radians(lat)))
    a, b = np.meshgrid(np.arange(len(alt) - 1), np.arange(len(lat) - 1), indexing="ij")
    a, b = a.ravel(), b.ravel()

    def block(c):
        d = c / vol
        return pd.DataFrame(dict(alt_lo_km=alt[a], alt_hi_km=alt[a + 1], lat_lo_deg=lat[b], lat_hi_deg=lat[b + 1],
                                 density_gt1cm_km3=d[0].ravel(), density_gt10cm_km3=d[1].ravel()))

    if per_day:
        df = pd.concat([block(c).assign(day=k) for k, c in enumerate(count)], ignore_index=True)
    else:
        df = block(count.mean(axis=0))
    df.attrs["outside_gt1cm"] = float(outside)
    return df


# ---------------------------------------------------------------- direct count, for validation
@nb.njit(cache=True, parallel=True)
def _count(ro, vo, rf, vf, dt, d_km, day, wf, out):
    """Counts approaches closer than d_km (km) between steps dt (s): straight relative motion within +-dt/2."""
    reach = (d_km + 16.0 * dt / 2) ** 2
    for i in nb.prange(ro.shape[0]):
        for k in range(ro.shape[1]):
            for j in range(rf.shape[0]):
                x, y, z = rf[j, k, 0] - ro[i, k, 0], rf[j, k, 1] - ro[i, k, 1], rf[j, k, 2] - ro[i, k, 2]
                if x * x + y * y + z * z > reach:                                   # NaN passes, and fails below
                    continue
                a, b, c = vf[j, k, 0] - vo[i, k, 0], vf[j, k, 1] - vo[i, k, 1], vf[j, k, 2] - vo[i, k, 2]
                t = -(x * a + y * b + z * c) / (a * a + b * b + c * c)
                if -dt / 2 <= t < dt / 2 and (x + a * t) ** 2 + (y + b * t) ** 2 + (z + c * t) ** 2 < d_km * d_km:
                    out[i, day[k]] += wf[j]


def count_close_approaches(cloud, objects, t0_utc, days, d_km, dt_s=10.0, weights=None):
    """Direct count, by stepping SGP4: approaches of each object closer than d_km (km) to any live fragment, per
    day, as an (n_objects, days) array. The reference for cloud_hazard: a sphere of radius d_km in place of the
    hard-body radius must give the same expected number. dt_s: time step (s). Cost grows as objects x fragments x
    steps; meant for small cases. Fragments re-enter by the rule of cloud_hazard, judged at mid-day."""
    sats = [s for s in cloud if s is not None]
    w = np.ones(len(sats)) if weights is None else np.asarray(weights, float)[[s is not None for s in cloud]]
    jd, fr0 = _start(t0_utc)
    out, per_day = np.zeros((len(objects), days)), int(round(86400 / dt_s))
    objs = SatrecArray(list(objects))
    for day in range(days):
        el = _mean_elements(sats, jd, fr0 + day + 0.5)
        live = np.flatnonzero(el[:, 0] * (1 - el[:, 1]) > RE_WGS72 + DEAD_PERIGEE_KM)
        if not len(live):
            continue
        frag = SatrecArray([sats[j] for j in live])
        for a in range(0, per_day, 720):
            fr = fr0 + day + (np.arange(a, min(a + 720, per_day)) + 0.5) * dt_s / 86400
            _, ro, vo = objs.sgp4(np.full(len(fr), jd), fr)
            _, rf, vf = frag.sgp4(np.full(len(fr), jd), fr)
            _count(ro, vo, rf, vf, dt_s, d_km, np.full(len(fr), day), w[live], out)
    return out
