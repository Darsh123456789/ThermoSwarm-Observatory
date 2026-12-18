"""Unseen objects: inferring things nobody tracks from what they do to things we do track.

Gravity is useless for this (a 1-tonne object 1 km away pulls a satellite ~1e-13 m/s^2, eight orders
of magnitude below what public orbit data resolve). Collisions are not: a hit by debris too small to
be catalogued (millimetres to centimetres) gives the struck object a sudden velocity change that its
element sets record. Objects that cannot manoeuvre (debris, rocket bodies) have no other way to get one.

1. Impulse reconstruction. Before the event the object follows its old orbit, after it its new one; the
   position is continuous and the velocity jumps. The event time is where the two propagated
   trajectories meet, and dv = v_after - v_before there. (Same idea as the break-up time estimate.)
2. Impactor direction. In a hypervelocity impact the momentum given to the target points along the
   impactor's velocity relative to the target (ejecta add momentum in nearly the same direction, the
   'beta' factor), so u = dv/|dv| estimates that direction. The impactor was at the target's position at
   the event time; requiring it to be on an Earth orbit (speed between the circular speed and the
   chosen eccentricity limit) fixes its relative speed, giving a small family of candidate impactor
   orbits ('impactor fan'), sampled over the direction uncertainty.
3. Hidden populations. Fans from several events that share an orbital plane (inclination, and right
   ascension of the node carried to a common epoch by J2) and altitude point to one untracked source,
   such as fragments of a break-up that are too small to catalogue. Candidates are clustered and a
   population alert lists its plane, altitude range, events and the time window.
4. Regional disturbances. Unexplained changes in several unrelated objects in the same region within a
   few hours (debris cloud passage) are grouped separately.

Detection floor: with public element sets an impulse is resolved down to ~1-5 cm/s (lower for
well-tracked large objects). A 1 g fragment at 10 km/s gives a 100 kg object 10 cm/s; a 1 kg CubeSat
struck by a 0.1 g grain gets the same.
"""
import numpy as np
import pandas as pd

from . import config as C

MU = C.MU                     # km^3/s^2
J2 = 1.08262668e-3


def _sat(l1, l2):
    from sgp4.api import Satrec, WGS72
    return Satrec.twoline2rv(l1, l2, WGS72)


def _prop(sat, jd):
    jd = np.atleast_1d(np.asarray(jd, float))
    whole = np.floor(jd - 0.5) + 0.5
    e, r, v = sat.sgp4_array(whole, jd - whole)
    r, v = np.array(r), np.array(v)
    r[e != 0] = np.nan
    return r, v


def _nonsingular(r, v):
    """a, ex = e cos(w), ey = e sin(w), i, node, argument of latitude u (radians) from a state."""
    h = np.cross(r, v); hn = np.linalg.norm(h)
    i = np.arccos(np.clip(h[2] / hn, -1, 1))
    node = np.arctan2(h[0], -h[1])
    nvec = np.array([np.cos(node), np.sin(node), 0.0])
    m = np.cross(h / hn, nvec)                                   # in-plane, 90 deg from the node
    rn = np.linalg.norm(r)
    e_vec = ((v @ v - MU / rn) * r - (r @ v) * v) / MU
    a = 1 / (2 / rn - v @ v / MU)
    u = np.arctan2(r @ m, r @ nvec)
    return a, e_vec @ nvec, e_vec @ m, i, node, u


def gauss_dv(r0, v0, r1, v1):
    """Impulse (dvR, dvT, dvN in km/s) that turns the orbit through (r0, v0) into the one through
    (r1, v1), from the changes in a, the eccentricity vector, inclination and node (Gauss's
    equations for near-circular orbits, solved by weighted least squares). Unlike v1 - v0 these
    elements do not depend on where along the orbit the object is, so an along-track timing offset
    between the two element sets does not masquerade as a kick."""
    a0, ex0, ey0, i0, O0, u = _nonsingular(r0, v0)
    a1, ex1, ey1, i1, O1, _ = _nonsingular(r1, v1)
    vc = np.sqrt(MU / a0)
    dO = (O1 - O0 + np.pi) % (2 * np.pi) - np.pi
    y = np.array([(a1 - a0) / a0, ex1 - ex0, ey1 - ey0, i1 - i0, dO * np.sin(i0)])
    A = np.array([[0, 2, 0],
                  [np.sin(u), 2 * np.cos(u), 0],
                  [-np.cos(u), 2 * np.sin(u), 0],
                  [0, 0, np.cos(u)],
                  [0, 0, np.sin(u)]]) / vc
    # typical element-set noise per row (relative a, e, e, i, node*sin i)
    w = 1 / np.array([4e-6, 1e-5, 1e-5, 2e-6, 2e-6])
    sol, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    return sol


def gauss_fit(d_el, i0, a0):
    """Impulse and its location from element changes alone. d_el = (da/a, dex, dey, di, dnode*sin i).
    For every argument of latitude u on a 0.25 deg grid the impulse is solved by weighted least
    squares; the best u is where the residual is smallest. Returns (u, dv_rtn km/s, residual)."""
    vc = np.sqrt(MU / a0)
    w = 1 / np.array([4e-6, 1e-5, 1e-5, 2e-6, 2e-6])
    best = (None, None, np.inf)
    for u in np.radians(np.arange(0, 360, 0.25)):
        A = np.array([[0, 2, 0], [np.sin(u), 2 * np.cos(u), 0], [-np.cos(u), 2 * np.sin(u), 0],
                      [0, 0, np.cos(u)], [0, 0, np.sin(u)]]) / vc
        sol, *_ = np.linalg.lstsq(A * w[:, None], d_el * w, rcond=None)
        res = float(np.sum(((A @ sol - d_el) * w) ** 2))
        if res < best[2]:
            best = (u, sol, res)
    return best


def element_change(s0, s1, jd_ref, n=24):
    """Orbit-averaged change in (a, e-vector, i, node) between two element sets around jd_ref."""
    a0, *_ = _nonsingular(*[x[0] for x in _prop(s0, jd_ref)])
    per = 2 * np.pi * np.sqrt(a0 ** 3 / MU) / 86400
    jd = jd_ref + np.linspace(-per / 2, per / 2, n, endpoint=False)
    r0, v0 = _prop(s0, jd)
    r1, v1 = _prop(s1, jd)
    d, els = [], []
    for k in range(n):
        e0 = _nonsingular(r0[k], v0[k]); e1 = _nonsingular(r1[k], v1[k])
        dO = (e1[4] - e0[4] + np.pi) % (2 * np.pi) - np.pi
        d.append([(e1[0] - e0[0]) / e0[0], e1[1] - e0[1], e1[2] - e0[2], e1[3] - e0[3], dO * np.sin(e0[3])])
        els.append(e0)
    return np.median(np.array(d), axis=0), np.median(np.array(els), axis=0)


def _sig_default(dt_days):
    dt = np.abs(dt_days)
    return np.stack([np.hypot(0.05, 0.05 * dt), np.hypot(0.2, 1.0 * dt), np.hypot(0.05, 0.05 * dt)], -1)


def impulse(before, after, jd_lo=None, jd_hi=None, step_s=20.0, errmodel=None, alt_km=None):
    """Reconstruct an impulsive velocity change between two element sets of the same object.

    Each set is accurate near its own epoch and drifts away from it, so the event time is found by
    a likelihood profile: at each candidate time t the mismatch D(t) = r_after(t) - r_before(t),
    resolved in R/T/N, is compared with the uncertainty both sets are expected to have by then
    (sigma_before(t - epoch_before) and sigma_after(epoch_after - t), from the calibrated element-set
    error model):  chi2(t) = sum_c D_c(t)^2 / (sb_c^2 + sa_c^2).  The event is at the chi2 minimum;
    times with chi2 <= min + 4 form its ~95% interval. dv = v_after(t) - v_before(t).
    Returns None if the sets cannot be propagated."""
    s0, s1 = _sat(*before), _sat(*after)
    e0 = s0.jdsatepoch + s0.jdsatepochF
    e1 = s1.jdsatepoch + s1.jdsatepochF
    lo, hi = jd_lo if jd_lo is not None else e0, jd_hi if jd_hi is not None else e1
    if hi <= lo:
        return None
    jd = np.arange(lo, hi, step_s / 86400.0)
    r0, v0 = _prop(s0, jd)
    r1, v1 = _prop(s1, jd)
    ok = np.isfinite(r0[:, 0]) & np.isfinite(r1[:, 0])
    if not ok.any():
        return None
    R = r0 / np.linalg.norm(r0, axis=1, keepdims=True)
    N = np.cross(r0, v0); N /= np.linalg.norm(N, axis=1, keepdims=True)
    T = np.cross(N, R)
    D = r1 - r0
    Dc = np.stack([np.einsum("ij,ij->i", D, R), np.einsum("ij,ij->i", D, T), np.einsum("ij,ij->i", D, N)], 1)
    alt = alt_km if alt_km is not None else float(np.nanmedian(np.linalg.norm(r0, axis=1)) - C.RE_KM)
    if errmodel is not None:
        sb = np.array([errmodel.sigmas(alt, x) for x in (jd - e0)])
        sa = np.array([errmodel.sigmas(alt, x) for x in (e1 - jd)])
    else:
        sb, sa = _sig_default(jd - e0), _sig_default(e1 - jd)
    chi2 = np.sum(Dc ** 2 / (sb ** 2 + sa ** 2), axis=1)
    chi2[~ok] = np.inf
    # where along the orbit: from the element changes (independent of along-track timing errors)
    d_el, el0 = element_change(s0, s1, 0.5 * (e0 + e1))
    u_star, g_fit, g_res = gauss_fit(d_el, el0[3], el0[0])
    u_t = np.array([_nonsingular(r0[j], v0[j])[5] if ok[j] else np.nan for j in range(len(jd))])
    du = np.abs((u_t - u_star + np.pi) % (2 * np.pi) - np.pi)
    # the event is one of the passes through u_star; the chi2 profile picks the revolution
    near = du < np.radians(2.0)
    chi2_u = np.where(near, chi2, np.inf)
    k = int(np.argmin(chi2_u)) if np.isfinite(chi2_u).any() else int(np.argmin(chi2))
    inside = jd[chi2 <= chi2[k] + 4.0]
    r, v = r0[k], v0[k]
    g = g_fit
    dv = g[0] * R[k] + g[1] * T[k] + g[2] * N[k]
    # 1-sigma of the Gauss solution for typical element-set noise: ~2 cm/s radial, ~1 cm/s in-track/cross
    sv = np.array([2e-5, 1e-5, 1e-5])
    return dict(jd=float(jd[k]), jd_lo=float(inside.min()), jd_hi=float(inside.max()), chi2_min=float(chi2[k]),
                u_deg=float(np.degrees(u_star)), gauss_residual=g_res, passes=int(np.sum(np.diff(near.astype(int)) == 1)),
                dv_kms=dv, dv_rtn_ms=np.array([dv @ R[k], dv @ T[k], dv @ N[k]]) * 1e3,
                dv_ms=float(np.linalg.norm(dv) * 1e3), dv_sigma_ms=float(np.linalg.norm(sv) * 1e3),
                mismatch_km=float(np.linalg.norm(D[k])), r=r, v=v,
                t=pd.Timestamp(float(jd[k]) - 2440587.5, unit="D"),
                profile=(jd, chi2, r0, v0, r1, v1))


def impactor_fan_from(imp, n=200, seed=0, ecc_max=0.05):
    """Impactor fan carrying the event-time uncertainty: the candidate events are the passes through
    the fitted impact location, weighted by the chi2 profile; at each, the kick found from the element
    changes (fixed in the object's R/T/N frame) and the object's state there give candidate orbits."""
    rng = np.random.default_rng(seed)
    jd, chi2, r0, v0, r1, v1 = imp["profile"]
    u_t = np.array([_nonsingular(r0[j], v0[j])[5] if np.isfinite(r0[j, 0]) else np.nan for j in range(len(jd))])
    du = np.abs((u_t - np.radians(imp["u_deg"]) + np.pi) % (2 * np.pi) - np.pi)
    cand = np.where(du < np.radians(2.0))[0]
    if len(cand) == 0:
        cand = np.array([int(np.argmin(chi2))])
    w = np.exp(-0.5 * (chi2[cand] - chi2[cand].min()))
    w = np.where(np.isfinite(w), w, 0) + 1e-12
    w /= w.sum()
    picks = rng.choice(cand, size=max(n // 10, 1), p=w)
    g = imp["dv_rtn_ms"] / 1e3
    sig_dir = np.degrees(np.clip(imp["dv_sigma_ms"] / max(np.linalg.norm(g) * 1e3, 1e-9), 0.02, 1.0))
    parts = []
    for j, kk in enumerate(picks):
        Rk = r0[kk] / np.linalg.norm(r0[kk]); Nk = np.cross(r0[kk], v0[kk]); Nk /= np.linalg.norm(Nk); Tk = np.cross(Nk, Rk)
        dv = g[0] * Rk + g[1] * Tk + g[2] * Nk
        f = impactor_fan(r0[kk], v0[kk], dv, ecc_max=ecc_max, sigma_dir_deg=sig_dir, n=10, seed=seed + j)
        if len(f):
            f["jd"] = jd[kk]
            parts.append(f)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def impactor_fan(r, v, dv, ecc_max=0.05, sigma_dir_deg=10.0, n=200, seed=0, ecc_scale=0.007):
    """Candidate impactor velocities at the event: v_imp = v + s * u, with u near dv/|dv| (within
    sigma_dir_deg) and s chosen so the impactor is on an Earth orbit through r with eccentricity
    <= ecc_max (both roots kept). Returns an array of (r, v_imp) orbit candidates with their
    elements (a, e, i, raan) and the relative speed s."""
    rng = np.random.default_rng(seed)
    u0 = dv / np.linalg.norm(dv)
    rn = np.linalg.norm(r)
    out = []
    # orthonormal basis around u0 for direction sampling
    a1 = np.cross(u0, [0, 0, 1.0]) if abs(u0[2]) < 0.9 else np.cross(u0, [1.0, 0, 0])
    a1 /= np.linalg.norm(a1)
    a2 = np.cross(u0, a1)
    for _ in range(n):
        th = np.radians(abs(rng.normal(0, sigma_dir_deg)))
        ph = rng.uniform(0, 2 * np.pi)
        u = np.cos(th) * u0 + np.sin(th) * (np.cos(ph) * a1 + np.sin(ph) * a2)
        # |v_imp|^2 = mu/r (1 + e cos E) for an orbit through r; LEO debris is mostly near-circular,
        # so e is drawn from an exponential prior (median ~0.005), capped at ecc_max
        e = min(rng.exponential(ecc_scale), ecc_max)
        target = MU / rn * (1 + e * np.cos(rng.uniform(0, 2 * np.pi)))
        # |v + s u|^2 = target  ->  s^2 + 2 s (v.u) + |v|^2 - target = 0
        b = 2 * v @ u
        c = v @ v - target
        disc = b * b - 4 * c
        if disc < 0:
            continue
        for s in ((-b + np.sqrt(disc)) / 2, (-b - np.sqrt(disc)) / 2):
            if s <= 0.05:                       # the impactor must approach (relative speed > 50 m/s)
                continue
            vi = v + s * u
            el = elements(r, vi)
            if el is None:
                continue
            out.append(dict(s_kms=float(s), **el, r=r, v=vi))
    return pd.DataFrame(out)


def elements(r, v):
    r, v = np.asarray(r, float), np.asarray(v, float)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    if hn == 0:
        return None
    n = np.cross([0, 0, 1.0], h)
    e_vec = ((v @ v - MU / np.linalg.norm(r)) * r - (r @ v) * v) / MU
    e = float(np.linalg.norm(e_vec))
    energy = v @ v / 2 - MU / np.linalg.norm(r)
    if energy >= 0:
        return None
    a = -MU / (2 * energy)
    inc = float(np.degrees(np.arccos(np.clip(h[2] / hn, -1, 1))))
    raan = float(np.degrees(np.arctan2(n[1], n[0])) % 360) if np.linalg.norm(n) > 0 else 0.0
    return dict(a_km=float(a), ecc=e, inc_deg=inc, raan_deg=raan, perigee_km=float(a * (1 - e) - C.RE_KM),
                apogee_km=float(a * (1 + e) - C.RE_KM))


def raan_rate_deg_day(a_km, ecc, inc_deg):
    n = np.sqrt(MU / a_km ** 3)
    p = a_km * (1 - ecc ** 2)
    return float(np.degrees(-1.5 * n * J2 * (C.RE_KM / p) ** 2 * np.cos(np.radians(inc_deg))) * 86400)


def plane_at(raan_deg, a_km, ecc, inc_deg, jd, jd_ref):
    """Right ascension of the node carried from jd to a common reference epoch by J2 precession."""
    return float((raan_deg + raan_rate_deg_day(a_km, ecc, inc_deg) * (jd_ref - jd)) % 360)


def summarise_fan(fan, jd, jd_ref):
    """Central candidate orbit and spread of an impactor fan (plane carried to jd_ref)."""
    if fan is None or fan.empty:
        return None
    jds = fan.jd.to_numpy() if "jd" in fan else np.full(len(fan), jd)
    raans = np.array([plane_at(x.raan_deg, x.a_km, x.ecc, x.inc_deg, j, jd_ref) for x, j in zip(fan.itertuples(), jds)])
    # circular mean for the node
    ang = np.radians(raans)
    rm = np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360
    dr = (raans - rm + 180) % 360 - 180
    return dict(inc_deg=float(np.median(fan.inc_deg)), inc_spread=float(np.quantile(fan.inc_deg, 0.84) - np.quantile(fan.inc_deg, 0.16)) / 2,
                raan_ref_deg=float(rm), raan_spread=float(np.quantile(np.abs(dr), 0.68)),
                alt_km=float(np.median(fan.a_km) - C.RE_KM), rel_speed_kms=float(np.median(fan.s_kms)),
                n=int(len(fan)))


def cluster_impactors(cands, inc_tol=1.5, raan_tol=6.0, alt_tol=60.0, min_events=3):
    """Group impactor-fan summaries that share a plane and altitude -> possible hidden populations.
    cands: DataFrame with inc_deg, raan_ref_deg, alt_km, norad, t (one row per impact candidate)."""
    if cands is None or len(cands) < min_events:
        return []
    c = cands.reset_index(drop=True)
    used = np.zeros(len(c), bool)
    groups = []
    for k in range(len(c)):
        if used[k]:
            continue
        di = np.abs(c.inc_deg - c.inc_deg[k])
        dr = np.abs((c.raan_ref_deg - c.raan_ref_deg[k] + 180) % 360 - 180)
        da = np.abs(c.alt_km - c.alt_km[k])
        m = (di <= inc_tol) & (dr <= raan_tol) & (da <= alt_tol) & ~used
        if m.sum() >= min_events and c[m].norad.nunique() >= min_events:
            g = c[m]
            used |= m.to_numpy()
            groups.append(dict(events=int(len(g)), objects=sorted(int(x) for x in g.norad.unique()),
                               inc_deg=float(g.inc_deg.median()), raan_ref_deg=float(g.raan_ref_deg.median()),
                               alt_km=[float(g.alt_km.min()), float(g.alt_km.max())],
                               first=str(g.t.min())[:19], last=str(g.t.max())[:19]))
    return groups


def regional_disturbances(events, window_h=6.0, radius_km=500.0, min_objects=3):
    """Unexplained changes in >= min_objects different objects within window_h hours and radius_km of
    each other at the event times. events: DataFrame with norad, t, r (km, 3-vector)."""
    if events is None or len(events) < min_objects:
        return []
    e = events.sort_values("t").reset_index(drop=True)
    R = np.vstack(e.r.to_numpy())
    T = e.t.astype("int64").to_numpy() / 3.6e12
    out, used = [], np.zeros(len(e), bool)
    for k in range(len(e)):
        if used[k]:
            continue
        m = (np.abs(T - T[k]) <= window_h) & (np.linalg.norm(R - R[k], axis=1) <= radius_km) & ~used
        if e[m].norad.nunique() >= min_objects:
            used |= m
            g = e[m]
            out.append(dict(objects=sorted(int(x) for x in g.norad.unique()), start=str(g.t.min())[:19],
                            end=str(g.t.max())[:19], alt_km=float(np.median(np.linalg.norm(R[m], axis=1)) - C.RE_KM)))
    return out


def scan(hist, cat, detections, jd_ref, min_dv_ms=0.05, errmodel=None):
    """Run the unseen-object inference on manoeuvre-detector events of objects that cannot manoeuvre.
    hist: element history (norad, jd, l1, l2); cat: catalogue with type; detections: output of
    anomalies.detect_manoeuvres (norad, jd1, jd2, ...). Returns (impact_candidates, populations,
    disturbances)."""
    if detections is None or len(detections) == 0:
        return pd.DataFrame(), [], []
    types = cat.set_index("norad").type.to_dict() if "type" in cat else {}
    h = hist.sort_values(["norad", "jd"])
    by = {n: g for n, g in h.groupby("norad")}
    rows = []
    for d in detections.itertuples():
        if str(types.get(d.norad, "")).upper() not in ("DEBRIS", "ROCKET BODY"):
            continue
        g = by.get(d.norad)
        if g is None:
            continue
        pre = g[g.jd <= d.jd1 + 1e-6]
        post = g[g.jd >= d.jd2 - 1e-6]
        if pre.empty or post.empty:
            continue
        a, b = pre.iloc[-1], post.iloc[0]
        imp = impulse((a.l1, a.l2), (b.l1, b.l2), errmodel=errmodel)
        if imp is None or imp["dv_ms"] < max(min_dv_ms, 3 * imp["dv_sigma_ms"]) or imp["chi2_min"] > 25:
            continue
        fan = impactor_fan_from(imp)
        sm = summarise_fan(fan, imp["jd"], jd_ref)
        if sm is None:
            continue
        rows.append(dict(norad=int(d.norad), t=imp["t"], t_lo=pd.Timestamp(imp["jd_lo"] - 2440587.5, unit="D"),
                         t_hi=pd.Timestamp(imp["jd_hi"] - 2440587.5, unit="D"), dv_sigma_ms=imp["dv_sigma_ms"], dv_ms=imp["dv_ms"], dvR=imp["dv_rtn_ms"][0],
                         dvT=imp["dv_rtn_ms"][1], dvN=imp["dv_rtn_ms"][2], mismatch_km=imp["mismatch_km"],
                         r=imp["r"], **sm))
    c = pd.DataFrame(rows)
    pops = cluster_impactors(c) if len(c) else []
    dist = regional_disturbances(c) if len(c) else []
    return c, pops, dist


def fit_set_to_state(r, v, jd, norad=99999, bstar=0.0):
    """Element set (line1, line2) whose SGP4 state at jd reproduces (r km, v km/s) to < 1 m: mean
    elements solved by least squares, starting from the osculating two-body elements."""
    from scipy.optimize import least_squares
    from sgp4.api import Satrec, WGS72
    from sgp4 import exporter
    el = elements(r, v)
    h = np.cross(r, v); nvec = np.cross([0, 0, 1.0], h)
    e_vec = ((v @ v - MU / np.linalg.norm(r)) * r - (r @ v) * v) / MU
    ecc = max(np.linalg.norm(e_vec), 1e-6)
    argp = np.arccos(np.clip(nvec @ e_vec / (np.linalg.norm(nvec) * ecc), -1, 1))
    if e_vec[2] < 0:
        argp = 2 * np.pi - argp
    nu = np.arccos(np.clip(e_vec @ r / (ecc * np.linalg.norm(r)), -1, 1))
    if r @ v < 0:
        nu = 2 * np.pi - nu
    E = 2 * np.arctan(np.sqrt((1 - ecc) / (1 + ecc)) * np.tan(nu / 2))
    M = (E - ecc * np.sin(E)) % (2 * np.pi)
    if not (np.isfinite(argp) and np.isfinite(M)) or ecc < 1e-5:
        # (near-)circular: perigee undefined -> measure the argument of latitude from the node
        nh = nvec / np.linalg.norm(nvec)
        u = np.arctan2(np.cross(nh, r) @ (h / np.linalg.norm(h)), nh @ r)
        argp, M, ecc = 0.0, u % (2 * np.pi), max(ecc, 1e-5)
    # non-singular variables: n, ex = e cos w, ey = e sin w, i, node, mean longitude lambda = w + M
    x0 = np.array([np.sqrt(MU / el["a_km"] ** 3) * 60, ecc * np.cos(argp), ecc * np.sin(argp),
                   np.radians(el["inc_deg"]), np.radians(el["raan_deg"]), (argp + M) % (2 * np.pi)])
    epoch = jd - 2433281.5

    def make(x):
        s = Satrec()
        tp = 2 * np.pi
        e = min(max(np.hypot(x[1], x[2]), 1e-7), 0.9)
        w = np.arctan2(x[2], x[1]) % tp
        s.sgp4init(WGS72, "i", norad, epoch, bstar, 0.0, 0.0, e, w, min(max(x[3], 0.0), np.pi),
                   (x[5] - w) % tp, x[0], x[4] % tp)
        return s

    def res(x):
        s = make(x)
        e, rr, vv = s.sgp4(np.floor(jd - 0.5) + 0.5, jd - (np.floor(jd - 0.5) + 0.5))
        if e:
            return np.full(6, 1e3)
        return np.r_[np.array(rr) - r, (np.array(vv) - v) * 1e3]
    best = None
    rng = np.random.default_rng(norad)
    for attempt in range(6):
        xs = x0 if attempt == 0 else x0 + rng.normal(0, 1, 6) * np.array([1e-5, 2e-4, 2e-4, 1e-4, 1e-4, 1e-3])
        sol = least_squares(res, xs, x_scale=np.array([1e-3, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3]), xtol=1e-14, ftol=1e-14)
        err = np.abs(res(sol.x))
        if best is None or err.max() < best[1]:
            best = (sol.x, err.max())
        if err[:3].max() < 1e-3 and err[3:].max() < 1e-3:       # < 1 m and < 1 mm/s
            break
    if best[1] > 0.05:
        raise ValueError(f"element-set fit did not converge (residual {best[1]:.3g})")
    return exporter.export_tle(make(best[0]))


# ---------------------------------------------------------------- activity classification
def neighbours_at(cat, norads, times, radius_km=50.0):
    """For each (object, time): tracked objects within radius_km at that instant (catalogue SGP4)."""
    from sgp4.api import Satrec, SatrecArray, WGS72
    from scipy.spatial import cKDTree
    c = cat.reset_index(drop=True)
    sats = [Satrec.twoline2rv(a, b, WGS72) for a, b in zip(c.l1, c.l2)]
    sa = SatrecArray(sats)
    idx = {int(n): k for k, n in enumerate(c.norad)}
    out = []
    for norad, t in zip(norads, times):
        jd = pd.Timestamp(t).to_julian_date()
        w = np.floor(jd - 0.5) + 0.5
        e, r, v = sa.sgp4(np.array([w]), np.array([jd - w]))
        r = r[:, 0, :]
        ok = e[:, 0] == 0
        k = idx.get(int(norad))
        if k is None or not ok[k]:
            out.append([])
            continue
        tree = cKDTree(r[ok])
        ids = np.where(ok)[0][tree.query_ball_point(r[k], radius_km)]
        out.append([dict(norad=int(c.norad[j]), name=str(c.name[j]) if "name" in c else "", km=float(np.linalg.norm(r[j] - r[k])),
                         rel_ms=float(np.linalg.norm(v[j, 0] - v[k, 0]) * 1e3)) for j in ids if j != k])
    return out


def classify_activity(events, cat, radius_km=50.0):
    """Label unexplained orbit changes (manoeuvre-detector events with a time t) by what was nearby:
    'proximity operation' if another tracked object was within radius_km moving slowly relative to it
    (< 50 m/s: co-orbital, not a crossing), 'possible impact by an untracked object' if the object
    cannot manoeuvre and nothing tracked was close, else 'manoeuvre'."""
    if events is None or len(events) == 0:
        return events
    ev = events.copy()
    nb = neighbours_at(cat, ev.norad, ev.t, radius_km)
    types = cat.set_index("norad").type.to_dict() if "type" in cat else {}
    labels, partners = [], []
    for row, n in zip(ev.itertuples(), nb):
        slow = [x for x in n if x["rel_ms"] < 50.0]
        if slow:
            labels.append("proximity operation")
            partners.append(sorted(slow, key=lambda x: x["km"])[:3])
        elif str(types.get(row.norad, "")).upper() in ("DEBRIS", "ROCKET BODY"):
            labels.append("possible impact by an untracked object")
            partners.append([])
        else:
            labels.append("manoeuvre")
            partners.append([])
    ev["activity"] = labels
    ev["nearby"] = partners
    return ev


def release_candidates(cat, known_ids, now, min_launch_age_days=30, max_days=10.0,
                       max_sep_km=25.0, max_speed_ms=20.0):
    """New catalogue objects (from launches older than min_launch_age_days, so not a new launch being
    catalogued) traced back to the existing object they separated from: parents share the plane
    (inclination within 0.5 deg, node within 3 deg) and altitude (within 60 km); the release time
    is when they were closest over the past max_days. Slow separations (< max_speed_ms) from a
    payload suggest a deployed sub-satellite; from debris or rocket bodies, shedding."""
    from .anomalies import launch_of
    now = pd.Timestamp(now)
    known = set(int(x) for x in known_ids)
    c = cat.copy()
    new = c[~c.norad.isin(known)]
    if new.empty:
        return pd.DataFrame()
    out = []
    old = c[c.norad.isin(known)]
    old_launches = set(launch_of(x) for x in old.get("intl", pd.Series(dtype=str)))
    for row in new.itertuples():
        L = launch_of(getattr(row, "intl", ""))
        # objects of a launch that has no older catalogued member are a new launch, not a release
        if L and len(L) == 8 and L not in old_launches:
            continue
        s = _sat(row.l1, row.l2)
        el_i, el_n = np.degrees(s.inclo), np.degrees(s.nodeo)
        alt = (row.perigee_km + row.apogee_km) / 2
        cand = old[(np.abs(old.incl - el_i) < 0.5) & (np.abs((old.perigee_km + old.apogee_km) / 2 - alt) < 60)]
        if cand.empty:
            continue
        nodes = np.array([np.degrees(_sat(a, b).nodeo) for a, b in zip(cand.l1, cand.l2)])
        cand = cand[np.abs((nodes - el_n + 180) % 360 - 180) < 3.0]
        best = None
        for p in cand.itertuples():
            jd_end = now.to_julian_date()
            jd = jd_end - np.arange(0, max_days * 1440, 1.0) / 1440
            r0, v0 = _prop(_sat(p.l1, p.l2), jd)
            r1, v1 = _prop(s, jd)
            d = np.linalg.norm(r1 - r0, axis=1)
            if not np.isfinite(d).any():
                continue
            k = int(np.nanargmin(d))
            if best is None or d[k] < best[0]:
                best = (d[k], p, jd[k], float(np.linalg.norm(v1[k] - v0[k]) * 1e3))
        if best and best[0] <= max_sep_km and best[3] <= max_speed_ms:
            p = best[1]
            out.append(dict(norad=int(row.norad), name=getattr(row, "name", ""), parent=int(p.norad),
                            parent_name=getattr(p, "name", ""), parent_type=getattr(p, "type", ""),
                            t_release=str(pd.Timestamp(best[2] - 2440587.5, unit="D"))[:19],
                            closest_km=float(best[0]), separation_ms=best[3],
                            kind="possible sub-satellite release" if str(getattr(p, "type", "")).upper() == "PAYLOAD"
                            else "object shed by parent"))
    return pd.DataFrame(out)


def docking_candidates(coorbiting, gaps, max_km=1.0):
    """Co-orbiting pairs closer than max_km where one member has stopped being tracked: possible
    docking or capture (or a pair too close for radar to separate)."""
    if not coorbiting:
        return []
    gap_ids = set(int(x) for x in (gaps.norad if gaps is not None and len(gaps) else []))
    out = []
    for p in coorbiting:
        if p.get("min_km", 1e9) <= max_km and (p["i"] in gap_ids or p["j"] in gap_ids):
            out.append(dict(i=p["i"], j=p["j"], min_km=p["min_km"],
                            silent=[x for x in (p["i"], p["j"]) if x in gap_ids]))
    return out
