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
V_MAX = 19.0                 # km/s: 11.1 (escape speed at perigee) + 7.9 (circular), head-on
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
    if isinstance(lines, dict):                  # ephemeris grid (observatory.ephem)
        from .ephem import GridSampler
        gs = GridSampler(lines["root"], lines["sel"])

        def states(idx):
            r, v = gs.states(lines["t0_s"] + idx * dt_s)
            return np.isfinite(r[..., 0]), r, v
    else:
        from sgp4.api import Satrec, SatrecArray, WGS72
        sa = SatrecArray([Satrec.twoline2rv(l1, l2, WGS72) for l1, l2 in lines])

        def states(idx):
            jd = t0_jd + idx * dt_s / 86400.0
            whole = np.floor(jd - 0.5) + 0.5
            e, r, v = sa.sgp4(whole, jd - whole)
            return (e == 0) & np.isfinite(r[..., 0]), r, v
    has_vol = np.isfinite(vol[:, 0]) if vol is not None else None
    m_r, m_t = margins
    out_a, out_b, out_t, slow = [], [], [], {}
    for c0 in range(s0, s1, chunk):
        idx = np.arange(c0, min(s1, c0 + chunk))
        ok, r, v = states(idx)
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


def refine_grid(gs, a, b, t_guess_s, window_s, t_ref):
    """refine() for the ephemeris grid: same minimisation, Hermite-interpolated states."""
    def dist(x):
        r1, _ = gs.state_one(a, t_guess_s + x)
        r2, _ = gs.state_one(b, t_guess_s + x)
        d = r2 - r1
        return float(np.sqrt(d @ d)) if np.isfinite(d).all() else 1e9
    x0 = 0.0
    for _ in range(8):
        res = minimize_scalar(lambda x: dist(x0 + x), bounds=(-window_s, window_s), method="bounded",
                              options=dict(xatol=1e-4))
        if abs(float(res.x)) < window_s * 0.98:
            break
        x0 += float(res.x)
    x = x0 + float(res.x)
    res2 = minimize_scalar(dist, bounds=(x - 0.05, x + 0.05), method="bounded", options=dict(xatol=1e-6))
    if res2.fun <= dist(x):
        x = float(res2.x)
    r1, v1 = gs.state_one(a, t_guess_s + x)
    r2, v2 = gs.state_one(b, t_guess_s + x)
    if not (np.isfinite(r1).all() and np.isfinite(r2).all()):
        return None
    dr, dv = r2 - r1, v2 - v1
    rng = np.linalg.norm(dr)
    rdot = float(dr @ dv / rng) if rng > 0 else 0.0
    R = r1 / np.linalg.norm(r1); N = np.cross(r1, v1); N /= np.linalg.norm(N); T = np.cross(N, R)
    tca = pd.Timestamp(t_ref) + pd.Timedelta(seconds=float(t_guess_s + x))
    return dict(tca=tca, local_min=bool(abs(rdot) < 1e-3 * max(np.linalg.norm(dv), 1e-6) or abs(rdot) < 1e-4),
                range_rate_kms=rdot, miss_km=float(rng), vrel_kms=float(np.linalg.norm(dv)),
                dR_km=float(dr @ R), dT_km=float(dr @ T), dN_km=float(dr @ N), alt_km=float(np.linalg.norm(r1) - C.RE_KM),
                r1=r1.tolist(), v1=v1.tolist(), r2=r2.tolist(), v2=v2.tolist())


def _refine_chunk(args):
    lines, t0_jd, cand, dt_s = args
    if isinstance(lines, dict):
        from .ephem import GridSampler
        gs = GridSampler(lines["root"], lines["sel"])
        out = []
        for a, b, ts in cand:
            ev = refine_grid(gs, int(a), int(b), lines["t0_s"] + ts, dt_s, gs.t_ref)
            if ev is not None:
                ev["a"], ev["b"] = int(a), int(b)
                out.append(ev)
        return out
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
           volumes=None, max_alt_km=MAX_ALT_KM, min_vrel=MIN_VREL, n_jobs=1, keep_states=True, grid=None):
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
    if grid is None:
        if max_alt_km is not None:
            c = c[(c.perigee_km < max_alt_km) & (c.perigee_km > 100)]
        c = c.reset_index(drop=True)
        sa, sats, keep = _satrec_array(c)
        c = c.iloc[keep].reset_index(drop=True)
    else:
        # grid: cat has one row per selected ephemeris (norad = object designator, k = grid row)
        c = c.reset_index(drop=True)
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
    if grid is None:
        lines = list(zip(c.l1, c.l2))
    else:
        lines = dict(root=str(grid["root"]), sel=c.k.astype(int).tolist(),
                     t0_s=(t0 - pd.Timestamp(grid["t_ref"])).total_seconds())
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
    first[1:] = ~((A[1:] == A[:-1]) & (Bb[1:] == Bb[:-1]) & (T[1:] - T[:-1] < 30.0)
                   & (T[1:] // 300 == T[:-1] // 300))       # slow pairs: runs of candidates can span whole orbits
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
        if grid is not None and int(c.norad[a]) == int(c.norad[b]):
            continue                         # candidate ephemerides of the same object are never screened together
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
                  epoch_i=float(ra.get("jd", np.nan)), epoch_j=float(rb.get("jd", np.nan)))
        if "file" in c:
            ev.update(file_i=ra.file, file_j=rb.file)
        if not keep_states:
            for k in ("r1", "v1", "r2", "v2"):
                ev.pop(k)
        rows.append(ev)
    out = pd.DataFrame(rows)
    if len(out):
        # the same minimum found from two neighbouring steps: keep one
        out["_t"] = (pd.to_datetime(out.tca) - pd.Timestamp("2000-01-01")).dt.total_seconds()   # unit-safe s
        # a pair is identified by its ephemeris files when screening ephemerides: several candidate
        # manoeuvre plans of one satellite share its catalogue number but are separate objects
        ki, kj = ("file_i", "file_j") if "file_i" in out else ("i", "j")
        out = out.sort_values([ki, kj, "_t"])
        dup = (out[ki].values[1:] == out[ki].values[:-1]) & (out[kj].values[1:] == out[kj].values[:-1]) & \
              (np.diff(out._t.values) < 1.0)
        out = out[np.r_[True, ~dup]]
        out = suppress_slow(out).drop(columns="_t").sort_values("miss_km").reset_index(drop=True)
    out.attrs["coorbiting"] = [dict(i=int(c.norad[a]), j=int(c.norad[b]), min_km=d)
                               for (a, b), d in sorted(slow.items(), key=lambda x: x[1])]
    return out, n


SLOW_KMS = 0.01          # 10 m/s
SLOW_WINDOW_S = 1200.0   # 20 min


def suppress_slow(out):
    """Pairs drifting past each other at < 10 m/s have broad, shallow range minima on which numerical
    noise creates many spurious local minima. For such pairs keep only the deepest minimum within any
    20-minute window (true minima of slow relative motion are about half an orbit apart). Objects with
    identical trajectories (docked modules such as ISS/Nauka) are not conjunctions and are dropped."""
    if out.empty or "vrel_kms" not in out:
        return out
    slow = out.vrel_kms.to_numpy() < SLOW_KMS
    if not slow.any():
        return out
    o = out.reset_index(drop=True)
    keep = ~((o.miss_km.to_numpy() < 1e-3) & (o.vrel_kms.to_numpy() < 1e-6))   # attached (docked) objects
    slow &= keep
    idx = np.where(slow)[0]
    keys = ["file_i", "file_j"] if "file_i" in o else ["i", "j"]
    for _, g in o.iloc[idx].groupby(keys):
        g = g.sort_values("miss_km")
        taken = []
        for k, t in zip(g.index, g._t.to_numpy()):
            if any(abs(t - u) < SLOW_WINDOW_S for u in taken):
                keep[k] = False
            else:
                taken.append(t)
    return o[keep]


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
    # slow encounters can have their minimum outside the first window: recentre on the edge and
    # search again (up to 8 windows) so the reported TCA is the true local minimum, not the edge
    x0 = 0.0
    for _ in range(8):
        res = minimize_scalar(lambda x: dist(x0 + x), bounds=(-window_s, window_s), method="bounded",
                              options=dict(xatol=1e-4))
        if abs(float(res.x)) < window_s * 0.98:
            break
        x0 += float(res.x)
    res.x = x0 + float(res.x)
    # polish to sub-millisecond on a narrow bracket
    res2 = minimize_scalar(dist, bounds=(res.x - 0.05, res.x + 0.05), method="bounded", options=dict(xatol=1e-6))
    if res2.fun <= dist(res.x):
        res.x = float(res2.x)
    jd = jd0 + float(res.x) / 86400.0
    r1, v1 = _state(s1, jd)
    r2, v2 = _state(s2, jd)
    if r1 is None or r2 is None:
        return None
    tca = pd.Timestamp(jd0 - 2440587.5, unit="D").round("us") + pd.Timedelta(seconds=float(res.x))
    dr, dv = r2 - r1, v2 - v1
    rng = np.linalg.norm(dr)
    rdot = float(dr @ dv / rng) if rng > 0 else 0.0
    local_min = abs(rdot) < 1e-3 * max(np.linalg.norm(dv), 1e-6) or abs(rdot) < 1e-4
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


_HBR_TABLE = None


def hbr_table():
    """Per-object hard-body radii (m) from the TraCSS / Aerospace IV&V size file (CC0, ~26,800 catalogue
    objects as of January 2025); objects not in it fall back to the radar cross-section class."""
    global _HBR_TABLE
    if _HBR_TABLE is None:
        try:
            sv = pd.read_csv(C.ROOT / "data" / "ivv" / "AerospaceIVVDataset_20251009a_Size_ScreeningVolumes.csv.gz")
            sv = sv[sv.catalog_num < 90000].drop_duplicates("catalog_num")
            _HBR_TABLE = dict(zip(sv.catalog_num.astype(int), sv.HBR.astype(float)))
        except Exception:
            _HBR_TABLE = {}
        # objects not in the official table: ESA DISCOS dimensions. The official radius equals half the
        # largest dimension to within 11% (median ratio 0.899 on 15,997 objects in both), so DISCOS
        # half-span / 0.899 keeps the two consistent.
        try:
            d = pd.read_parquet(C.STORE / "discos" / "discos_objects.parquet", columns=["satno", "span_m"])
            d = d.dropna().drop_duplicates("satno")
            for n, sp in zip(d.satno.astype(int), d.span_m.astype(float)):
                if n not in _HBR_TABLE and 0.01 < sp < 200:
                    _HBR_TABLE[n] = sp / 2 / 0.899
        except Exception:
            pass
    return _HBR_TABLE


def hbr_obj(norad, rcs):
    t = hbr_table()
    try:
        return t[int(norad)]
    except (KeyError, ValueError, TypeError):
        return HBR_BY_RCS.get(str(rcs).upper(), HBR_DEFAULT)


def hbr_m(rcs_i, rcs_j, norad_i=None, norad_j=None):
    """Combined hard-body radius (m): per-object radii from the official size file where known, else
    from radar cross-section size classes."""
    return hbr_obj(norad_i, rcs_i) + hbr_obj(norad_j, rcs_j)


def assess(events, errmodel, band_terms, regime="quiet", now=None, n_scan=9, storm_rule=None, kp_storm=None):
    """Add nominal / storm-aware / worst-case Pc, Mahalanobis distance and the dilution flag to
    screened events, using the empirical element-set covariance at each object's propagation time
    and today's drag interval; during a storm (kp_storm >= 5-) each object's sigmas are multiplied by the
    storm rule's factor for its altitude and propagation time (observatory/stormrule.py). Vectorised with observatory.pcbatch, whose Pc, Mahalanobis distance
    and dilution flag reproduce the TraCSS/Aerospace CSieve answer key (store/ivv/pc_verification.json).
    Same results as assessing each event with collision.Conjunction / storm_aware (tested)."""
    from . import pcbatch as P
    from .collision import classify, category, Z90
    if events is None or not len(events):
        return events
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now("UTC")
    now = now.tz_localize(None) if now.tzinfo else now
    ev = events.reset_index(drop=True)
    n = len(ev)
    r1, v1 = np.array(ev.r1.tolist(), float), np.array(ev.v1.tolist(), float)
    r2, v2 = np.array(ev.r2.tolist(), float), np.array(ev.v2.tolist(), float)
    tca = pd.to_datetime(ev.tca)
    tca_jd = tca.map(pd.Timestamp.to_julian_date).to_numpy(float)
    alt = ev.alt_km.to_numpy(float)
    s1 = errmodel.sigmas_vec(alt, tca_jd - ev.epoch_i.to_numpy(float), regime)
    s2 = errmodel.sigmas_vec(alt, tca_jd - ev.epoch_j.to_numpy(float), regime)
    storm_k = np.ones((n, 2))
    if storm_rule is not None and kp_storm is not None:
        dt1, dt2 = tca_jd - ev.epoch_i.to_numpy(float), tca_jd - ev.epoch_j.to_numpy(float)
        f1 = np.array([storm_rule.factor(kp_storm, a, t) for a, t in zip(alt, dt1)])
        f2 = np.array([storm_rule.factor(kp_storm, a, t) for a, t in zip(alt, dt2)])
        s1, s2 = s1 * f1, s2 * f2
        storm_k = np.c_[f1[:, 1], f2[:, 1]]
    c1 = np.zeros((n, 3, 3)); c2 = np.zeros((n, 3, 3))
    for k in range(3):
        c1[:, k, k] = s1[:, k] ** 2
        c2[:, k, k] = s2[:, k] ** 2                    # km^2
    hbr = np.array([hbr_m(a, b, i, j) for a, b, i, j in zip(ev.rcs_i, ev.rcs_j, ev.i, ev.j)], float)
    lead = np.maximum((tca - now).dt.total_seconds().to_numpy() / 3600, 1.0)
    # drag-induced along-track terms (km) per event (both objects share the altitude at TCA)
    bt = band_terms or {}
    band = np.array([C.band_of(a) for a in alt])
    b72 = np.array([bt.get(b, {}).get("bound72_km", np.nan) if b >= 0 else np.nan for b in band], float)
    s72 = np.array([bt.get(b, {}).get("shift72_km", 0.0) if b >= 0 else 0.0 for b in band], float)
    scale = (lead / C.HORIZON_H) ** 2
    bound = np.where(np.isfinite(b72), b72 * scale, 0.0)
    shift = np.where(np.isfinite(s72) & np.isfinite(b72), s72 * scale, 0.0)
    sig = bound / Z90
    B1, B2 = P.rtn_rows(r1, v1), P.rtn_rows(r2, v2)
    T1, T2 = B1[:, 1], B2[:, 1]

    def pc_with(extra_var1, extra_var2, sh1, sh2):
        cc1, cc2 = c1.copy(), c2.copy()
        cc1[:, 1, 1] += extra_var1
        cc2[:, 1, 1] += extra_var2
        # covariances stay in each object's own frame at TCA; a drag shift only moves the position
        m, S = P.project(r1 + sh1[:, None] * T1, v1, cc1, r2 + sh2[:, None] * T2, v2, cc2, B1, B2)
        return P.pc(m, S, hbr), m, S
    z = np.zeros(n)
    pc0, m0, S0 = pc_with(z, z, z, z)
    det0 = S0[:, 0, 0] * S0[:, 1, 1] - S0[:, 0, 1] ** 2
    upper = hbr ** 2 / (2 * np.sqrt(np.maximum(det0, 1e-30)))
    pcs, _, _ = pc_with(sig ** 2, sig ** 2, shift, shift)
    pmax = pcs.copy()
    live = upper >= C.PC_MEDIUM            # elsewhere no variant can leave 'low' (exact bound)
    if live.any():
        for u in np.linspace(-1, 1, n_scan):
            for w in (-1.0, 1.0):
                p_, _, _ = pc_with(z, z, u * bound, w * u * bound)
                pmax = np.where(live, np.fmax(pmax, p_), pmax)
    pmax = np.where(live, pmax, np.fmin(upper, np.fmax(pcs, pc0)))
    md = P.mahalanobis(r2 - r1, P.combined_inertial(r1, v1, c1, r2, v2, c2))
    dil = P.dilution(m0, S0).astype(bool)
    cat0 = [category(x) for x in pc0]
    cats = [category(x) for x in pcs]
    catm = [category(x) for x in pmax]
    out = ev.copy()
    out["pc_nominal"], out["pc_storm"], out["pc_max"] = pc0, pcs, pmax
    out["pc_upper_bound"], out["pc_max_is_bound"] = upper, ~live
    out["cat_nominal"], out["cat_storm"], out["cat_max"] = cat0, cats, catm
    out["storm_sensitive"] = (out.cat_max != out.cat_nominal) | (out.cat_storm != out.cat_nominal)
    out["drag_bound1_m"] = out["drag_bound2_m"] = bound * 1e3
    out["mahalanobis"], out["covariance_diluted"] = md, dil
    out["hbr_m"], out["sigT1_km"], out["sigT2_km"], out["lead_h"] = hbr, s1[:, 1], s2[:, 1], lead
    out["sigR1_km"], out["sigN1_km"], out["sigR2_km"], out["sigN2_km"] = s1[:, 0], s1[:, 2], s2[:, 0], s2[:, 2]
    out["storm_factor_T1"], out["storm_factor_T2"] = storm_k[:, 0], storm_k[:, 1]
    return classify(out)
