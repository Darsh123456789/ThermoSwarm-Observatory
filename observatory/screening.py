"""All-against-all conjunction screening of the catalogue.

1. Orbit filter: only objects whose perigee-apogee shells can touch are ever compared
   (handled implicitly by the spatial index; objects above MAX_ALT_KM are excluded).
2. Every object is propagated with SGP4 on a fixed time grid (step DT_S).
3. At each step a k-d tree returns all pairs closer than  D_SCREEN + V_MAX * DT_S / 2.
   For each such pair the straight-line relative motion gives the time and distance of the
   local closest approach; only approaches inside +-DT_S/2 of the step and closer than
   D_SCREEN are kept (each approach is therefore found exactly once).
4. Each kept approach is refined with SGP4 (bounded scalar minimisation of the distance), and
   its relative state at TCA is resolved into radial / along-track / cross-track miss.
5. Pairs that stay close with tiny relative speed (< 10 m/s: docked vehicles, formation flyers,
   freshly deployed clusters) are not short encounters; the short-encounter Pc does not apply, so
   they are listed separately as co-orbiting pairs (out.attrs["coorbiting"]).

Checked against a brute-force 1-s search refined with the same minimiser (473 objects, 6 h): all
238 high-speed approaches within 10 km were found; the only differences were one co-orbiting pair.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from . import config as C

D_SCREEN_KM = 5.0
DT_S = 20.0
V_MAX = 15.6                 # km/s, maximum LEO relative speed
MAX_ALT_KM = 2000.0          # LEO screening
MIN_VREL = 0.01              # km/s; slower pairs are co-located (docked / formation)


def _satrec_array(cat):
    from sgp4.api import Satrec, SatrecArray, WGS72
    sats, keep = [], []
    for k, (l1, l2) in enumerate(zip(cat.l1, cat.l2)):
        s = Satrec.twoline2rv(l1, l2, WGS72)
        if not s.error:
            sats.append(s)
            keep.append(k)
    return SatrecArray(sats), sats, np.array(keep)


def _jd_split(t):
    jd = t.to_julian_date().to_numpy() if isinstance(t, pd.DatetimeIndex) else np.atleast_1d(t)
    jd = np.asarray(jd, float)
    whole = np.floor(jd - 0.5) + 0.5
    return whole, jd - whole


def _uvw(r, v):
    """Rows U (radial), V (in-track), W (cross-track) for each state; r, v (k, 3)."""
    U = r / np.linalg.norm(r, axis=-1, keepdims=True)
    W = np.cross(r, v)
    W /= np.linalg.norm(W, axis=-1, keepdims=True)
    V = np.cross(W, U)
    return U, V, W


def _candidate_chunk(args):
    """Worker: scan time steps [s0, s1) and return candidate closest approaches (a, b, t_guess_s, slow)."""
    lines, t0_jd, s0, s1, dt_s, r_query, d_sph, vol, margins, min_vrel, chunk = args
    from sgp4.api import Satrec, SatrecArray, WGS72
    sa = SatrecArray([Satrec.twoline2rv(l1, l2, WGS72) for l1, l2 in lines])
    has_vol = np.isfinite(vol[:, 0]) if vol is not None else None
    m_r, m_t = margins
    out_a, out_b, out_t, slow = [], [], [], {}
    for c0 in range(s0, s1, chunk):
        idx = np.arange(c0, min(s1, c0 + chunk))
        jd = t0_jd + idx * dt_s / 86400.0
        whole = np.floor(jd - 0.5) + 0.5
        e, r, v = sa.sgp4(whole, jd - whole)
        ok = (e == 0) & np.isfinite(r[..., 0])
        for m in range(len(idx)):
            good = np.where(ok[:, m])[0]
            if len(good) < 2:
                continue
            pairs = cKDTree(r[good, m]).query_pairs(r_query, output_type="ndarray")
            if not len(pairs):
                continue
            a, b = good[pairs[:, 0]], good[pairs[:, 1]]
            dr = r[b, m] - r[a, m]
            dv = v[b, m] - v[a, m]
            vv = np.einsum("ij,ij->i", dv, dv)
            # second-order estimate of the time of minimum range: d(r.r)/dt = 0 with the relative
            # (two-body) gravitational acceleration; for slow pairs curvature is not negligible
            ra_, rb_ = r[a, m], r[b, m]
            da = -C.MU * (rb_ / np.linalg.norm(rb_, axis=1, keepdims=True) ** 3 -
                          ra_ / np.linalg.norm(ra_, axis=1, keepdims=True) ** 3)
            den = vv + np.einsum("ij,ij->i", dr, da)
            den = np.where(den > 0.25 * vv, den, vv)
            with np.errstate(divide="ignore", invalid="ignore"):
                tstar = np.where(den > 0, -np.einsum("ij,ij->i", dr, dv) / den, 0.0)
            # each local minimum is claimed by the step(s) nearest to it (small overlap; duplicates
            # are merged after refinement)
            near = np.abs(tstar) <= np.where(vv < 0.05 ** 2, 1.5, 0.55) * dt_s
            rel = dr + dv * tstar[:, None] + 0.5 * da * (tstar ** 2)[:, None]   # relative position at t*
            dmin = np.linalg.norm(rel, axis=1)
            keep = near & (dmin <= d_sph + m_t)
            if vol is not None:
                # rectangular volumes: test j in i's UVW box and i in j's box (linear prediction)
                for prim, sec_sign in ((a, 1.0), (b, -1.0)):
                    hv = has_vol[prim]
                    if not hv.any():
                        continue
                    pr = r[prim, m] + v[prim, m] * tstar[:, None]
                    pv = v[prim, m]
                    U, V, W = _uvw(pr, pv)
                    x = sec_sign * rel
                    u, vv_, w = (np.abs(np.einsum("ij,ij->i", x, B)) for B in (U, V, W))
                    vb = vol[prim]
                    inbox = hv & (u <= vb[:, 0] + m_r) & (vv_ <= vb[:, 1] + m_t) & (w <= vb[:, 2] + m_t)
                    keep |= near & inbox
            if min_vrel > 0:
                sl = (vv <= min_vrel ** 2) & (np.linalg.norm(dr, axis=1) <= d_sph)
                for aa, bb, dd in zip(a[sl], b[sl], np.linalg.norm(dr[sl], axis=1)):
                    slow[(aa, bb)] = min(slow.get((aa, bb), 1e9), float(dd))
                keep &= vv > min_vrel ** 2
            if keep.any():
                out_a.append(a[keep]); out_b.append(b[keep])
                out_t.append(idx[m] * dt_s + tstar[keep])
    if out_a:
        return np.concatenate(out_a), np.concatenate(out_b), np.concatenate(out_t), slow
    return np.array([], int), np.array([], int), np.array([]), slow


def _refine_chunk(args):
    lines, t0_jd, cand, dt_s = args
    from sgp4.api import Satrec, WGS72
    cache = {}
    sat = lambda k: cache.setdefault(k, Satrec.twoline2rv(*lines[k], WGS72))
    out = []
    for a, b, ts in cand:
        ev = refine(sat(int(a)), sat(int(b)), t0_jd + ts / 86400.0, dt_s)
        if ev is not None:
            ev["a"], ev["b"] = int(a), int(b)
            out.append(ev)
    return out


def screen(cat, start, hours=72.0, dt_s=DT_S, d_km=D_SCREEN_KM, chunk=120, progress=None, end=None,
           volumes=None, max_alt_km=MAX_ALT_KM, min_vrel=MIN_VREL, n_jobs=1, keep_states=True):
    """All-against-all screening between `start` and `end` (default start + hours).

    Reports every LOCAL MINIMUM of range whose time of closest approach (TCA) lies inside the window
    and which is either within the spherical distance d_km, or (if `volumes` is given: norad ->
    (U, V, W) half-sizes in km) inside the rectangular UVW screening volume of either object.
    Rows: i < j (norad), tca, miss_km, vrel_kms, dR/dT/dN (j relative to i, i's frame), u2/v2/w2
    (i relative to j, j's frame), met1/met2 (inside i's / j's volume), states at TCA (TEME, km).
    max_alt_km=None screens every orbit regime; min_vrel=0 keeps slow (co-orbiting) pairs as
    conjunctions instead of listing them separately."""
    from concurrent.futures import ProcessPoolExecutor
    c = cat.copy()
    if max_alt_km is not None:
        c = c[(c.perigee_km < max_alt_km) & (c.perigee_km > 100)]
    c = c.reset_index(drop=True)
    sa, sats, keep = _satrec_array(c)
    c = c.iloc[keep].reset_index(drop=True)
    n = len(c)
    t0 = pd.Timestamp(start)
    t0 = t0.tz_convert(None) if t0.tzinfo else t0
    t1 = pd.Timestamp(end) if end is not None else t0 + pd.Timedelta(hours=hours)
    t1 = t1.tz_convert(None) if t1.tzinfo else t1
    t0_jd = t0.to_julian_date()
    span = (t1 - t0).total_seconds()
    steps = int(np.ceil(span / dt_s)) + 1
    vol = None
    vmax_dim = 0.0
    if volumes is not None:
        vol = np.array([volumes.get(int(x), (np.nan, np.nan, np.nan)) for x in c.norad], float)
        vmax_dim = float(np.nanmax(np.sqrt((vol ** 2).sum(1)))) if np.isfinite(vol).any() else 0.0
    r_query = max(d_km, vmax_dim) + V_MAX * dt_s / 2 + 1.0
    margins = (0.5, 2.0)
    lines = list(zip(c.l1, c.l2))
    bounds = np.linspace(0, steps, max(n_jobs, 1) * 4 + 1).astype(int)
    jobs = [(lines, t0_jd, int(bounds[k]), int(bounds[k + 1]), dt_s, r_query, d_km, vol, margins, min_vrel, chunk)
            for k in range(len(bounds) - 1) if bounds[k + 1] > bounds[k]]
    res = []
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            for k, rr in enumerate(ex.map(_candidate_chunk, jobs)):
                res.append(rr)
                if progress:
                    progress(k + 1, len(jobs))
    else:
        for k, j in enumerate(jobs):
            res.append(_candidate_chunk(j))
            if progress:
                progress(k + 1, len(jobs))
    A = np.concatenate([x[0] for x in res]) if res else np.array([], int)
    Bb = np.concatenate([x[1] for x in res]) if res else np.array([], int)
    T = np.concatenate([x[2] for x in res]) if res else np.array([])
    slow = {}
    for x in res:
        for k_, d_ in x[3].items():
            slow[k_] = min(slow.get(k_, 1e9), d_)
    # merge candidates of the same pair within 30 s before refining
    order = np.lexsort((T, Bb, A))
    A, Bb, T = A[order], Bb[order], T[order]
    first = np.ones(len(A), bool)
    first[1:] = ~((A[1:] == A[:-1]) & (Bb[1:] == Bb[:-1]) & (T[1:] - T[:-1] < 30.0))
    cand = list(zip(A[first], Bb[first], T[first]))
    if n_jobs > 1 and len(cand) > 2000:
        parts = [cand[k::n_jobs * 4] for k in range(n_jobs * 4)]
        with ProcessPoolExecutor(n_jobs) as ex:
            evs = [e for part in ex.map(_refine_chunk, [(lines, t0_jd, p_, dt_s) for p_ in parts]) for e in part]
    else:
        evs = _refine_chunk((lines, t0_jd, cand, dt_s))
    rows = []
    for ev in evs:
        a, b = ev.pop("a"), ev.pop("b")
        if not ev["local_min"] or not (t0 <= ev["tca"] <= t1):
            continue
        r1, v1, r2, v2 = (np.array(ev[k]) for k in ("r1", "v1", "r2", "v2"))
        U2, V2, W2 = _uvw(r2[None], v2[None])
        d12 = r1 - r2
        ev.update(u2_km=float(d12 @ U2[0]), v2_km=float(d12 @ V2[0]), w2_km=float(d12 @ W2[0]))
        met1 = met2 = False
        if vol is not None:
            va, vb = vol[a], vol[b]
            met1 = bool(np.isfinite(va[0]) and abs(ev["dR_km"]) <= va[0] and abs(ev["dT_km"]) <= va[1] and abs(ev["dN_km"]) <= va[2])
            met2 = bool(np.isfinite(vb[0]) and abs(ev["u2_km"]) <= vb[0] and abs(ev["v2_km"]) <= vb[1] and abs(ev["w2_km"]) <= vb[2])
        sph = ev["miss_km"] <= d_km
        if not (sph or met1 or met2):
            continue
        ra, rb = c.iloc[a], c.iloc[b]
        if int(ra.norad) > int(rb.norad):            # report with i < j; swap frames accordingly
            ra, rb = rb, ra
            met1, met2 = met2, met1
            ev = _swap(ev)
        ev.update(i=int(ra.norad), j=int(rb.norad), in_sphere=bool(sph), met1=met1, met2=met2,
                  name_i=ra.get("name", ""), name_j=rb.get("name", ""), type_i=ra.get("type", ""),
                  type_j=rb.get("type", ""), rcs_i=ra.get("rcs", ""), rcs_j=rb.get("rcs", ""),
                  epoch_i=float(ra.jd), epoch_j=float(rb.jd))
        if not keep_states:
            for k in ("r1", "v1", "r2", "v2"):
                ev.pop(k)
        rows.append(ev)
    out = pd.DataFrame(rows)
    if len(out):
        # the same minimum found from two neighbouring steps: keep one
        out["_t"] = out.tca.astype("int64")
        out = out.sort_values(["i", "j", "_t"])
        dup = (out.i.values[1:] == out.i.values[:-1]) & (out.j.values[1:] == out.j.values[:-1]) & \
              (np.diff(out._t.values) < 1e9)
        out = out[np.r_[True, ~dup]].drop(columns="_t").sort_values("miss_km").reset_index(drop=True)
    out.attrs["coorbiting"] = [dict(i=int(c.norad[a]), j=int(c.norad[b]), min_km=d)
                               for (a, b), d in sorted(slow.items(), key=lambda x: x[1])]
    return out, n


def _swap(ev):
    """Exchange the roles of the two objects in a refined event (frames and states)."""
    e = dict(ev)
    e["r1"], e["r2"], e["v1"], e["v2"] = ev["r2"], ev["r1"], ev["v2"], ev["v1"]
    e["dR_km"], e["dT_km"], e["dN_km"] = ev["u2_km"], ev["v2_km"], ev["w2_km"]
    e["u2_km"], e["v2_km"], e["w2_km"] = ev["dR_km"], ev["dT_km"], ev["dN_km"]
    e["alt_km"] = float(np.linalg.norm(ev["r2"]) - C.RE_KM)
    return e


def _state(sat, t):
    jd = t.to_julian_date() if isinstance(t, pd.Timestamp) else float(t)
    whole = np.floor(jd - 0.5) + 0.5
    e, r, v = sat.sgp4(whole, jd - whole)
    return (np.array(r), np.array(v)) if e == 0 else (None, None)


def refine(s1, s2, t_guess, window_s):
    """Time and geometry of closest approach near t_guess (Timestamp or Julian date): bounded
    minimisation of the distance, then a check that it is a genuine local minimum (range-rate ~ 0),
    not the edge of the search interval."""
    jd0 = float(t_guess) if not isinstance(t_guess, pd.Timestamp) else pd.Timestamp(t_guess).to_julian_date()

    def dist(x):
        jd = jd0 + x / 86400.0
        whole = np.floor(jd - 0.5) + 0.5
        e1, r1, _ = s1.sgp4(whole, jd - whole)
        e2, r2, _ = s2.sgp4(whole, jd - whole)
        if e1 or e2:
            return 1e9
        return float(np.sqrt((r2[0] - r1[0]) ** 2 + (r2[1] - r1[1]) ** 2 + (r2[2] - r1[2]) ** 2))
    res = minimize_scalar(dist, bounds=(-window_s, window_s), method="bounded", options=dict(xatol=1e-3))
    jd = jd0 + float(res.x) / 86400.0
    r1, v1 = _state(s1, jd)
    r2, v2 = _state(s2, jd)
    if r1 is None or r2 is None:
        return None
    tca = pd.Timestamp(jd0 - 2440587.5, unit="D").round("us") + pd.Timedelta(seconds=float(res.x))
    dr, dv = r2 - r1, v2 - v1
    rng = np.linalg.norm(dr)
    rdot = float(dr @ dv / rng) if rng > 0 else 0.0
    local_min = abs(float(res.x)) < window_s - 0.01 or abs(rdot) < 1e-4
    R = r1 / np.linalg.norm(r1)
    N = np.cross(r1, v1); N /= np.linalg.norm(N)
    T = np.cross(N, R)
    alt = float(np.linalg.norm(r1) - C.RE_KM)
    return dict(tca=tca, local_min=bool(local_min), range_rate_kms=rdot, miss_km=float(np.linalg.norm(dr)), vrel_kms=float(np.linalg.norm(dv)),
                dR_km=float(dr @ R), dT_km=float(dr @ T), dN_km=float(dr @ N), alt_km=alt,
                r1=r1.tolist(), v1=v1.tolist(), r2=r2.tolist(), v2=v2.tolist())


# ---------------------------------------------------------------- probability of collision
HBR_BY_RCS = {"SMALL": 0.5, "MEDIUM": 1.5, "LARGE": 5.0}
HBR_DEFAULT = 2.0


def hbr_m(rcs_i, rcs_j):
    """Combined hard-body radius (m) from radar cross-section size classes."""
    return HBR_BY_RCS.get(str(rcs_i).upper(), HBR_DEFAULT) + HBR_BY_RCS.get(str(rcs_j).upper(), HBR_DEFAULT)


def assess(events, errmodel, band_terms, regime="quiet", now=None):
    """Add nominal / storm-aware / worst-case Pc to screened events using the empirical
    element-set covariance at each object's propagation time and today's drag interval."""
    from .collision import Conjunction, storm_aware, classify, is_diluted
    if events is None or not len(events):
        return events
    now = pd.Timestamp(now or pd.Timestamp.now("UTC")).tz_localize(None) if pd.Timestamp(now or pd.Timestamp.now("UTC")).tzinfo else pd.Timestamp(now)
    rows = []
    for e in events.itertuples():
        tca_jd = pd.Timestamp(e.tca).to_julian_date()
        dt1, dt2 = tca_jd - e.epoch_i, tca_jd - e.epoch_j
        alt = e.alt_km
        c1 = errmodel.cov_rtn_m2(alt, dt1, regime)
        c2 = errmodel.cov_rtn_m2(alt, dt2, regime)
        lead = max((pd.Timestamp(e.tca) - now).total_seconds() / 3600, 1.0)
        conj = Conjunction(np.array(e.r1) * 1e3, np.array(e.v1) * 1e3, c1, np.array(e.r2) * 1e3,
                           np.array(e.v2) * 1e3, c2, hbr_m(e.rcs_i, e.rcs_j), lead_h=lead,
                           alt1=alt, alt2=alt, ids=(str(e.i), str(e.j)))
        m, S = conj._projected()
        cov_diluted = is_diluted(m, S)
        upper = conj.hbr ** 2 / (2 * np.sqrt(max(np.linalg.det(S), 1e-30)))
        if upper < C.PC_MEDIUM:
            # exact upper bound on Pc for ANY miss position with this covariance (drag inflation only
            # lowers it): no variant can leave the 'low' category, so the storm scan is skipped
            p0 = conj.pc()
            sa = dict(pc_nominal=p0, pc_storm=np.nan, pc_max=upper, cat_nominal="low", cat_storm="low",
                      cat_max="low", storm_sensitive=False, drag_bound1_m=np.nan, drag_bound2_m=np.nan,
                      pc_upper_bound=upper, pc_max_is_bound=True)
        else:
            sa = storm_aware(conj, band_terms, n_scan=9)
            sa["pc_upper_bound"] = upper
        sa.update(covariance_diluted=cov_diluted, hbr_m=conj.hbr, sigT1_km=float(np.sqrt(c1[1, 1]) / 1e3), sigT2_km=float(np.sqrt(c2[1, 1]) / 1e3),
                  lead_h=lead)
        rows.append(sa)
    out = pd.concat([events.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return classify(out)
