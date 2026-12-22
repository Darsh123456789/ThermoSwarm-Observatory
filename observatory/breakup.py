"""NASA Standard Breakup Model (SBM): fragments of an explosion or collision, their states and SGP4 sets.

    frags = sbm_fragments("explosion", 1000.0, rng=1)       # one row per fragment
    r, v  = cloud_states(r_teme_km, v_teme_kms, frags, rng=2)
    sats  = cloud_satrecs("2026-01-01T00:00:00Z", r, v, frags["am_m2kg"])
    gab   = gabbard(sats, "2026-01-01T00:00:00Z")

Sources
  [J01] Johnson, Krisko, Liou & Anz-Meador (2001), NASA's new breakup model of EVOLVE 4.0,
        Adv. Space Res. 28(9), 1377-1384. "Eq. n" below means Eq. n of this paper.
  [K11] Krisko (2011), Proper implementation of the 1998 NASA breakup model,
        Orbital Debris Quarterly News 15(4), 4-5.
  [V13] Vallado, Fundamentals of Astrodynamics and Applications (B* relation);
        Hoots & Roehrich (1980), Spacetrack Report No. 3 (SGP4 reference density).

Units: metres, kilograms, m^2/kg for fragments; km and km/s for states and delta-v.
Frame: TEME of date for every state. Times are UTC (UT1-UTC is neglected, as usual with SGP4).
"""
import warnings

import numpy as np
import pandas as pd
from sgp4.api import WGS72, Satrec, SatrecArray

# ---------------------------------------------------------------- constants
CATASTROPHIC_J_PER_G = 40.0         # [J01] specific energy (projectile KE / target mass) threshold, J/g
EXPLOSION_COEF, EXPLOSION_EXP = 6.0, 1.6        # Eq. 2, with scale factor S = 1
COLLISION_COEF, COLLISION_EXP = 0.1, 1.71       # Eq. 4
COLLISION_MASS_EXP = 0.75                       # Eq. 4
LC_LAW_MIN_M, LC_LAW_MAX_M = 1e-3, 1.0          # [K11] range over which the power laws are deposited, m
N_LARGE_EXPLOSION = (2, 8)                      # [K11] pieces larger than 1 m after an explosion
LC_SMALL_M, LC_LARGE_M = 0.08, 0.11             # [J01] A/m regimes: Eq. 7 below, Eqs. 5-6 above, bridge between
SIGMA_DV = 0.4                                  # Eqs. 11-12, standard deviation of log10(dv in m/s)

# WGS-72 values used inside SGP4 (km^3/s^2, km)
MU_WGS72, RE_WGS72 = 398600.8, 6378.135

# SGP4 reference density. rho0 = 2.461e-5 kg/m^2 per km (= 2.461e-8 kg/m^3, the density at 120 km);
# multiplied by the Earth radius in km it becomes 0.15697 kg/m^2 per Earth radius, so that
# B* = rho0 B / 2 is in 1/(Earth radii) when B = cd A/m is in m^2/kg. Then B = 12.741621 B*, [V13]'s constant.
RHO0_KG_M2_KM = 2.461e-5
RHO0_KG_M2_ER = RHO0_KG_M2_KM * RE_WGS72

FIRST_SATNUM, N_SATNUM = 270000, 69999          # provisional numbers for simulated objects (Alpha-5 T0000 up)
FIT_LIMIT_KM = 0.010                            # largest accepted position error of a fitted element set


# ---------------------------------------------------------------- size law
def cumulative_count(kind, lc_m, ejecta_mass_kg=None):
    """Expected number of fragments with characteristic length >= lc_m (metres).
    Explosion: 6 Lc^-1.6 (Eq. 2, S = 1). Collision: 0.1 M^0.75 Lc^-1.71 (Eq. 4), M = ejecta_mass_kg in kg
    (target + projectile if catastrophic, else projectile mass x (speed in km/s)^2; [K11] Eqs. 3-4).
    Dimensionless; no frame."""
    lc = np.asarray(lc_m, float)
    if kind == "explosion":
        return EXPLOSION_COEF * lc ** -EXPLOSION_EXP
    if kind == "collision":
        return COLLISION_COEF * ejecta_mass_kg ** COLLISION_MASS_EXP * lc ** -COLLISION_EXP
    raise ValueError(f"kind must be 'explosion' or 'collision', not {kind!r}")


def _sample_lc(n, lo, hi, exponent, rng):
    """n characteristic lengths (m) from N(>L) ~ L^-exponent truncated to [lo, hi] m (inverse CDF)."""
    a, b = lo ** -exponent, hi ** -exponent
    return (a - rng.random(n) * (a - b)) ** (-1 / exponent)


def _parent_length(mass_kg):
    """Diameter (m) of a sphere of mass_kg with the [J01] Eq. 1 density 92.937 d^-0.74 kg/m^3."""
    return (6 * mass_kg / (np.pi * 92.937)) ** (1 / 2.26)


def _area(lc):
    """Average cross-section (m^2) of a fragment of characteristic length lc (m): Eqs. 8 and 9."""
    lc = np.asarray(lc, float)
    return np.where(lc < 0.00167, 0.540424 * lc ** 2, 0.556945 * lc ** 2.0047077)


# ---------------------------------------------------------------- area-to-mass
def _am_large(lam, rocket_body):
    """(alpha, mu1, s1, mu2, s2) of the two-normal density of chi = log10(A/m in m^2/kg) for fragments
    larger than 11 cm; lam = log10(Lc in m). Eq. 5 (rocket body) or Eq. 6 (spacecraft).
    np.interp holds the end values constant outside each interval, as the equations do."""
    one = np.ones_like(lam)
    if rocket_body:
        return (np.interp(lam, [-1.4, 0.0], [1.0, 0.5]), np.interp(lam, [-0.5, 0.0], [-0.45, -0.9]),
                0.55 * one, -0.9 * one, np.interp(lam, [-1.0, 0.1], [0.28, 0.1]))
    return (np.interp(lam, [-1.95, 0.55], [0.0, 1.0]), np.interp(lam, [-1.1, 0.0], [-0.6, -0.95]),
            np.interp(lam, [-1.3, -0.3], [0.1, 0.3]), np.interp(lam, [-0.7, -0.1], [-1.2, -2.0]),
            np.interp(lam, [-0.5, -0.3], [0.5, 0.3]))


def _am_small(lam):
    """(mu, sigma) of chi = log10(A/m in m^2/kg) for fragments below 8 cm, lam = log10(Lc in m): Eq. 7."""
    return (np.interp(lam, [-1.75, -1.25], [-0.3, -1.0]),
            np.where(lam <= -3.5, 0.2, 0.2 + 0.1333 * (lam + 3.5)))


def _bridge(lc):
    """Weight of the large-fragment density: 0 below 8 cm, 1 above 11 cm, linear in Lc (m) between."""
    return np.clip((lc - LC_SMALL_M) / (LC_LARGE_M - LC_SMALL_M), 0.0, 1.0)


def _sample_am(lc, rocket_body, rng):
    """One area-to-mass ratio (m^2/kg) per characteristic length lc (m). A true mixture is drawn (each
    fragment comes from ONE of the normals), as the densities in Eqs. 5-6 require."""
    lam = np.log10(lc)
    alpha, m1, s1, m2, s2 = _am_large(lam, rocket_body)
    ms, ss = _am_small(lam)
    first = rng.random(len(lc)) < alpha
    large = rng.random(len(lc)) < _bridge(lc)
    mu = np.where(large, np.where(first, m1, m2), ms)
    sd = np.where(large, np.where(first, s1, s2), ss)
    return 10 ** rng.normal(mu, sd)


def _expected_mass(kind, lo, hi, ejecta, rocket_body):
    """Mass (kg) the size and A/m laws put, on average, in fragments with lo <= Lc <= hi (m).
    Uses E[10^-chi] = 10^(-mu + ln(10) sigma^2 / 2) for each normal."""
    if hi <= lo:
        return 0.0
    lc = np.geomspace(lo, hi, 2001)
    lam = np.log10(lc)
    alpha, m1, s1, m2, s2 = _am_large(lam, rocket_body)

    def inv(mu, s):
        return 10 ** (-mu + np.log(10) * s ** 2 / 2)

    w = _bridge(lc)
    per_area = w * (alpha * inv(m1, s1) + (1 - alpha) * inv(m2, s2)) + (1 - w) * inv(*_am_small(lam))
    return float(np.trapezoid(_area(lc) * per_area, -cumulative_count(kind, lc, ejecta)))


# ---------------------------------------------------------------- the model
def _positive(name, x):
    if x is None or not np.isfinite(x) or x <= 0:
        raise ValueError(f"{name} must be a positive number, got {x!r}")
    return float(x)


def sbm_fragments(kind, parent_mass_kg, *, projectile_mass_kg=None, impact_speed_kms=None,
                  parent_is_rocket_body=False, lc_min_m=0.1, rng=None):
    """Fragments larger than lc_min_m of one breakup: DataFrame, one row per fragment, largest first.

    Columns: lc_m characteristic length (m); am_m2kg area-to-mass ratio (m^2/kg); area_m2 average
    cross-section (m^2); mass_kg (kg); dv_kms magnitude of the ejection velocity relative to the parent
    (km/s, no direction, hence no frame). Always area_m2 = am_m2kg * mass_kg.

    kind: "explosion", or "collision" (needs projectile_mass_kg in kg and impact_speed_kms in km/s).
    lc_min_m: 0.001 <= lc_min_m < 1 (m). rng: None, a seed or a numpy Generator.

    Model: sizes Eq. 2 / Eq. 4; A/m Eq. 5 (rocket body), Eq. 6 (spacecraft), Eq. 7 (below 8 cm), linear
    bridge 8-11 cm; area Eqs. 8-9; mass Eq. 10 (m = A / (A/m)); delta-v Eq. 11 (explosion:
    mean log10 dv = 0.2 chi + 1.85) or Eq. 12 (collision: 0.9 chi + 2.9), sigma 0.4, dv in m/s.
    A collision is catastrophic when 0.5 m_p v^2 / m_t >= 40 J/g, the target m_t being the heavier body;
    then M = m_t + m_p in Eq. 4, otherwise M = m_p v^2 with v in km/s ([K11] Eq. 4).

    Mass conservation. The laws alone do not conserve mass. The available mass is B = parent mass
    (explosion) or M (collision). In order:
      1. The share of B that belongs to fragments smaller than lc_min_m (not listed) is set aside: its
         expected value under the laws, or its proportional share when the laws exceed B.
      2. Power-law fragments, lc_min_m to 1 m (or the parent's size if smaller), are drawn; if they
         weigh too much, the heaviest are removed, one at a time, until they fit.
      3. Explosions and catastrophic collisions: pieces above 1 m are drawn ([K11]: 2 to 8 for an
         explosion, "several" for a collision; here Poisson with the law's mean, limited to 2-8 for an
         explosion). The lightest that fit are kept and their masses are multiplied by one factor to
         use up B; their A/m becomes area / mass. If none fits, the rest stays unassigned.
      4. Non-catastrophic collision: one extra row, the cratered target, holds all mass not ejected.
         Its size comes from Eq. 1 and its delta-v is the inelastic m_p v / (m_t + m_p), not Eq. 12.
    The listed mass therefore never exceeds the parent mass (explosion) or target + projectile.

    df.attrs: kind, catastrophic, specific_energy_j_g, ejecta_mass_kg (M or parent mass),
    mass_below_lc_min_kg, mass_unassigned_kg, n_removed, n_large, remnant_index (None or row label)."""
    rng = np.random.default_rng(rng)
    parent = _positive("parent_mass_kg", parent_mass_kg)
    lc_min = _positive("lc_min_m", lc_min_m)
    if not LC_LAW_MIN_M <= lc_min < LC_LAW_MAX_M:
        raise ValueError("lc_min_m must be in [0.001, 1) m, the range of the size laws")
    energy, catastrophic, system = None, None, parent
    if kind == "explosion":
        if projectile_mass_kg is not None or impact_speed_kms is not None:
            raise ValueError("an explosion takes no projectile_mass_kg or impact_speed_kms")
        budget, exponent, dv_law = parent, EXPLOSION_EXP, (0.2, 1.85)
    elif kind == "collision":
        proj = _positive("projectile_mass_kg", projectile_mass_kg)
        speed = _positive("impact_speed_kms", impact_speed_kms)
        light, target = sorted((parent, proj))
        energy = 0.5 * light * (speed * 1e3) ** 2 / (target * 1e3)              # J per gram of target
        catastrophic = bool(energy >= CATASTROPHIC_J_PER_G)
        system = parent + proj
        budget = system if catastrophic else light * speed ** 2
        exponent, dv_law = COLLISION_EXP, (0.9, 2.9)
    else:
        raise ValueError(f"kind must be 'explosion' or 'collision', not {kind!r}")
    rb = bool(parent_is_rocket_body)

    # 1. mass below lc_min
    lc_max = _parent_length(max(parent, projectile_mass_kg or 0.0))
    top = min(LC_LAW_MAX_M, lc_max)
    below = _expected_mass(kind, LC_LAW_MIN_M, min(lc_min, top), budget, rb)
    listed = _expected_mass(kind, lc_min, top, budget, rb)
    reserve = budget * below / max(budget, below + listed)
    room = budget - reserve

    # 2. power-law fragments
    n = 0
    if top > lc_min:
        n = rng.poisson(cumulative_count(kind, lc_min, budget) - cumulative_count(kind, top, budget))
    lc = _sample_lc(n, lc_min, top, exponent, rng)
    am = _sample_am(lc, rb, rng)
    mass = _area(lc) / am                                                       # Eq. 10
    order = np.argsort(mass)
    keep = order[np.cumsum(mass[order]) <= room]
    n_removed = n - len(keep)
    lc, mass = lc[keep], mass[keep]

    # 3. pieces above 1 m
    n_large = 0
    if catastrophic is not False and lc_max > LC_LAW_MAX_M:
        k = rng.poisson(cumulative_count(kind, LC_LAW_MAX_M, budget))
        k = int(np.clip(k, *N_LARGE_EXPLOSION)) if kind == "explosion" else max(k, 2)
        big = _sample_lc(k, LC_LAW_MAX_M, lc_max, exponent, rng)
        m_big = _area(big) / _sample_am(big, rb, rng)
        o = np.argsort(m_big)
        left = room - mass.sum()
        fit = o[np.cumsum(m_big[o]) <= left]
        n_large = len(fit)
        if n_large:
            lc = np.r_[lc, big[fit]]
            mass = np.r_[mass, m_big[fit] * (left / m_big[fit].sum())]
            mass *= min(1.0, room / mass.sum())                                 # rounding only
    unassigned = max(room - mass.sum(), 0.0)

    area = _area(lc)
    chi = np.log10(area / mass)
    dv = 10 ** rng.normal(dv_law[0] * chi + dv_law[1], SIGMA_DV) / 1e3          # Eqs. 11-12, m/s -> km/s

    # 4. cratered target
    if catastrophic is False:
        m_rem = system - reserve - mass.sum()
        unassigned = 0.0
        l_rem = _parent_length(m_rem)
        lc, mass, area = np.r_[lc, l_rem], np.r_[mass, m_rem], np.r_[area, _area(l_rem)]
        dv = np.r_[dv, light * speed / system]

    s = np.argsort(-lc, kind="stable")
    remnant = int(np.flatnonzero(s == len(lc) - 1)[0]) if catastrophic is False else None
    df = pd.DataFrame(dict(lc_m=lc, am_m2kg=area / mass, area_m2=area, mass_kg=mass, dv_kms=dv))
    df = df.iloc[s].reset_index(drop=True)
    df.attrs.update(kind=kind, catastrophic=catastrophic, specific_energy_j_g=energy,
                    ejecta_mass_kg=float(budget), mass_below_lc_min_kg=float(reserve),
                    mass_unassigned_kg=float(unassigned), n_removed=int(n_removed), n_large=int(n_large),
                    remnant_index=remnant)
    return df


# ---------------------------------------------------------------- states
def cloud_states(r_teme_km, v_teme_kms, fragments, rng=None):
    """States just after the breakup: (n,3) positions (km) and (n,3) velocities (km/s), both TEME.

    Every fragment starts at the parent position r_teme_km (km, TEME); its velocity is v_teme_kms
    (km/s, TEME) plus fragments["dv_kms"] (km/s) in an independent direction uniform on the sphere.
    rng: None, a seed or a numpy Generator."""
    rng = np.random.default_rng(rng)
    r0, v0 = np.asarray(r_teme_km, float).reshape(3), np.asarray(v_teme_kms, float).reshape(3)
    dv = np.asarray(fragments["dv_kms"], float)
    u = rng.normal(size=(len(dv), 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return np.tile(r0, (len(dv), 1)), v0 + dv[:, None] * u


# ---------------------------------------------------------------- SGP4 element sets
def bstar_from_b(b_m2kg):
    """SGP4 B* (1/Earth radii) from the ballistic coefficient B = cd A/m (m^2/kg): B* = rho0 B / 2 with
    rho0 = 0.15697 kg/m^2 per Earth radius (2.461e-5 kg/m^2 per km x 6378.135 km); B = 12.741621 B*."""
    return RHO0_KG_M2_ER * np.asarray(b_m2kg, float) / 2


def _utc(t):
    """Timestamp in UTC without a zone; a time given without a zone is taken as UTC."""
    t = pd.Timestamp(t)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


def _epoch_days(t):
    """Days since 1949-12-31 00:00 UTC, the epoch argument of sgp4init."""
    return (_utc(t) - pd.Timestamp("1949-12-31")) / pd.Timedelta(days=1)


def _elements(r, v):
    """Osculating equinoctial elements (n,6) of TEME states r (km), v (km/s), WGS-72 mu:
    ln(mean motion in rad/min), e sin(w+O), e cos(w+O), tan(i/2) sin O, tan(i/2) cos O, mean longitude
    (rad). Regular for circular and equatorial orbits; singular only at i = 180 deg."""
    rn = np.linalg.norm(r, axis=1)
    a = 1 / (2 / rn - np.sum(v * v, axis=1) / MU_WGS72)
    hv = np.cross(r, v)
    w = hv / np.linalg.norm(hv, axis=1, keepdims=True)
    p, q = w[:, 0] / (1 + w[:, 2]), -w[:, 1] / (1 + w[:, 2])
    d = (1 + p * p + q * q)[:, None]
    f = np.c_[1 - p * p + q * q, 2 * p * q, -2 * p] / d
    g = np.c_[2 * p * q, 1 + p * p - q * q, 2 * q] / d
    ev = np.cross(v, hv) / MU_WGS72 - r / rn[:, None]
    h, k = np.sum(ev * g, axis=1), np.sum(ev * f, axis=1)
    x, y = np.sum(r * f, axis=1), np.sum(r * g, axis=1)
    root = np.sqrt(1 - h * h - k * k)
    beta = 1 / (1 + root)
    cf = k + ((1 - k * k * beta) * x - h * k * beta * y) / (a * root)
    sf = h + ((1 - h * h * beta) * y - h * k * beta * x) / (a * root)
    lam = np.arctan2(sf, cf) + h * cf - k * sf
    return np.c_[np.log(60 * np.sqrt(MU_WGS72 / a ** 3)), h, k, p, q, lam]


def _satrecs(x, epoch, bstar, satnum):
    """Satrecs from equinoctial mean elements x (n,6; units as in _elements), epoch in days since
    1949-12-31, bstar (1/Earth radii). An eccentricity of 1 or more gives None."""
    tp = 2 * np.pi
    ecc = np.hypot(x[:, 1], x[:, 2])
    lonp, node = np.arctan2(x[:, 1], x[:, 2]), np.arctan2(x[:, 3], x[:, 4])
    inc = 2 * np.arctan(np.hypot(x[:, 3], x[:, 4]))
    n0 = np.exp(np.minimum(x[:, 0], 50.0))                  # a wild trial step must not overflow
    cols = np.c_[bstar, ecc, (lonp - node) % tp, inc, (x[:, 5] - lonp) % tp, n0, node % tp]
    out = []
    for num, (bs, e, argp, i, m, n, o) in zip(satnum.tolist(), cols.tolist()):
        if not e < 1:                                       # also catches NaN
            out.append(None)
            continue
        s = Satrec()
        s.sgp4init(WGS72, "i", num, epoch, bs, 0.0, 0.0, e, argp, i, m, n, o)
        out.append(s)
    return out


def _residual(sats, r, v):
    """SGP4 state at epoch minus the target, (n,6): km and km/s, TEME. NaN where SGP4 fails."""
    out = np.full((len(sats), 6), np.nan)
    ok = [j for j, s in enumerate(sats) if s is not None]
    if ok:
        first = sats[ok[0]]
        e, rr, vv = SatrecArray([sats[j] for j in ok]).sgp4(np.array([first.jdsatepoch]),
                                                            np.array([first.jdsatepochF]))
        res = np.c_[rr[:, 0] - r[ok], vv[:, 0] - v[ok]]
        res[e[:, 0] != 0] = np.nan
        out[ok] = res
    return out


def _cost(res):
    """Size of a residual in km (velocity weighted by 1000 s); inf where SGP4 failed."""
    c = np.sqrt(np.sum(res[:, :3] ** 2, axis=1) + np.sum((1e3 * res[:, 3:]) ** 2, axis=1))
    return np.where(np.isfinite(c), c, np.inf)


def _newton(x, r, v, epoch, bstar, satnum):
    """Damped Newton iteration from elements x (n,6; units as in _elements) to the TEME states r (km),
    v (km/s). Returns the Satrecs and their position errors at epoch (km; inf where SGP4 failed)."""
    def evaluate(idx, xs):
        sats = _satrecs(xs, epoch, bstar[idx], satnum[idx])
        q = _residual(sats, r[idx], v[idx])
        return sats, q, _cost(q)

    x, step = x.copy(), 1e-6
    out, res, cost = evaluate(np.arange(len(x)), x)
    active = np.flatnonzero(np.isfinite(cost))
    for _ in range(25):
        active = active[cost[active] > 1e-7]                        # 0.1 mm and 0.1 um/s
        if not len(active):
            break
        jac = np.empty((len(active), 6, 6))
        for c in range(6):
            xp = x[active].copy()
            xp[:, c] += step
            jac[:, :, c] = (evaluate(active, xp)[1] - res[active]) / step
        good = np.isfinite(jac).all(axis=(1, 2))
        active, jac = active[good], jac[good]
        if not len(active):
            break
        dx = -np.einsum("nij,nj->ni", np.linalg.pinv(jac), res[active])
        todo, scale, improved = np.arange(len(active)), 1.0, np.zeros(len(active), bool)
        for _ in range(12):                                         # halve the step until it helps
            idx = active[todo]
            trial = x[idx] + scale * dx[todo]
            sats, q, c = evaluate(idx, trial)
            better = c < cost[idx]
            for j in np.flatnonzero(better):
                out[idx[j]] = sats[j]
            w = idx[better]
            x[w], res[w], cost[w] = trial[better], q[better], c[better]
            improved[todo[better]] = True
            todo, scale = todo[~better], scale / 2
            if not len(todo):
                break
        active = active[improved]
    return out, np.nan_to_num(np.linalg.norm(res[:, :3], axis=1), nan=np.inf)


def cloud_satrecs(epoch_utc, r, v, am_m2kg, cd=2.2):
    """SGP4 element sets whose state at epoch_utc equals the given TEME states: list of Satrec.

    epoch_utc: anything pandas.Timestamp accepts (UTC if it has no zone). r (n,3) km and v (n,3) km/s,
    both TEME. am_m2kg: area-to-mass ratio (m^2/kg), scalar or (n,). cd: drag coefficient (-).
    B* = rho0 cd (A/m) / 2 in 1/Earth radii, see bstar_from_b.

    Each set starts from the osculating elements (Satrec.sgp4init, WGS-72, improved mode) and is
    corrected by a damped Newton iteration on six equinoctial elements, with a finite-difference
    Jacobian, until SGP4 at epoch matches the target. The usual error is below 1 mm; fits that stall
    above 10 m are restarted from slightly shifted elements, and none worse than 10 m is returned.

    The list is aligned with the input. An entry is None, with a RuntimeWarning, when no element set
    exists: a hyperbolic fragment (SGP4 has none), or a fit that stayed above 10 m (a few nearly
    escaping or exactly equatorial deep-space orbits)."""
    r, v = np.asarray(r, float).reshape(-1, 3), np.asarray(v, float).reshape(-1, 3)
    if r.shape != v.shape:
        raise ValueError("r and v must have the same shape (n, 3)")
    n = len(r)
    bstar = bstar_from_b(cd * np.broadcast_to(np.asarray(am_m2kg, float), (n,)))
    if not (np.isfinite(r).all() and np.isfinite(v).all() and np.isfinite(bstar).all()):
        raise ValueError("states and area-to-mass ratios must be finite")
    epoch = _epoch_days(epoch_utc)
    satnum = FIRST_SATNUM + np.arange(n) % N_SATNUM
    out, err = [None] * n, np.full(n, np.inf)
    bound = np.flatnonzero(np.sum(v * v, axis=1) / 2 < MU_WGS72 / np.linalg.norm(r, axis=1))
    todo, jitter = bound, np.random.default_rng(0)                  # fixed seed: same input, same sets
    for spread in (0.0, 1e-4, 1e-3, 1e-2, 1e-4, 1e-3, 1e-2):
        if not len(todo):
            break
        x0 = _elements(r[todo], v[todo])
        x0 += spread * jitter.normal(size=x0.shape)
        sats, e = _newton(x0, r[todo], v[todo], epoch, bstar[todo], satnum[todo])
        for j, s, ej in zip(todo, sats, e):
            if ej < FIT_LIMIT_KM and ej < err[j]:
                out[j], err[j] = s, ej
        todo = todo[err[todo] >= FIT_LIMIT_KM]
    if len(bound) < n or len(todo):
        warnings.warn(f"cloud_satrecs: None returned for {n - len(bound)} hyperbolic fragment(s) and "
                      f"{len(todo)} fragment(s) whose element set could not be fitted within 10 m, of {n}",
                      RuntimeWarning, stacklevel=2)
    return out


# ---------------------------------------------------------------- Gabbard diagram
def gabbard(satrecs, t_utc):
    """Gabbard-diagram data at t_utc: DataFrame with period_min (minutes), apogee_km and perigee_km
    (heights in km above the WGS-72 equatorial radius, 6378.135 km), one row per entry of satrecs.

    They come from SGP4's mean elements at t_utc (secular gravity and drag applied, periodic terms
    left out), as catalogue Gabbard diagrams do; osculating values would differ by about 10 km in low
    orbit. t_utc: anything pandas.Timestamp accepts (UTC if it has no zone). Rows are NaN for None
    entries and for objects SGP4 cannot propagate to t_utc (for example decayed)."""
    days = _epoch_days(t_utc)
    whole = np.floor(days)
    jd, fr = whole + 2433281.5, days - whole
    out = np.full((len(satrecs), 3), np.nan)
    for j, s in enumerate(satrecs):
        if s is None or s.sgp4(jd, fr)[0] != 0:
            continue
        out[j] = (2 * np.pi / s.nm, (s.am * (1 + s.em) - 1) * RE_WGS72, (s.am * (1 - s.em) - 1) * RE_WGS72)
    return pd.DataFrame(out, columns=["period_min", "apogee_km", "perigee_km"])
