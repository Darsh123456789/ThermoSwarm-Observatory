"""Find a break-up from catalogue data alone: when, where, whose, what kind.

    new  = [Satrec, ...]                    first element set of every newly catalogued object
    hist = DataFrame[norad, l1, l2]         element sets of the possible parents (several per object is better)
    for d in detect(new, hist):  d.alarm, d.t_utc, d.t_lo, d.t_hi, d.parents, d.p_type, d.dv ...

Method
1. Pinch point. Fragments of one event were once at one place. At each trial time all objects are propagated
   back (SGP4) and tested for a common point c: object i belongs to it with probability 1 - EPS and then
   lies at c within its own element-set error (radial, along-track, normal; errmodel.py, growing with the
   propagation time), or is unrelated and lies anywhere along the orbit. L(t) is the log likelihood ratio
   against "all unrelated", with c integrated out. Along-track errors are large and the others small, so
   the crossing of the orbits themselves carries much of the information.
   A coarse scan (with a position tolerance that covers the time step) proposes times, a fine one decides.
2. Uncertainty. The objects are resampled with replacement N_BOOT times; from each resample one time is
   drawn from its likelihood. The spread holds both the sampling of the fragments and their element errors.
3. Parents. Each possible parent is propagated from its last element set before the event. Its miss
   distance (averaged over the bootstrap times) and its velocity relative to the mean fragment are compared
   with those of unrelated catalogue objects. "Not in the catalogue" is one more hypothesis. Two constants
   (PARENT_SLOPE, PARENT_NONE) turn the scores into calibrated probabilities; they were fitted on
   synthetic events by scripts/breakup_detect_study.py.
4. Type. Each fragment's delta-v (at its own closest approach to c, so that along-track error does not turn
   the velocity) and its A/m from B* are compared with the Standard Breakup Model (breakup.py) for an
   explosion and a collision, and with the gentle separations of a satellite deployment. Common offsets
   of both quantities are integrated out, because real events differ from the model by such factors.

Nothing here uses names, international designators or object types: these are assigned by analysts after
the parent is known, so using them would presuppose the answer.
Units km, km/s, days (Julian dates, UTC); frame TEME.
"""
import functools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from scipy.stats import gaussian_kde
from sgp4.api import Satrec, SatrecArray

from . import breakup
from . import config as C
from .errmodel import ErrorModel, err_band

MU, RE = breakup.MU_WGS72, breakup.RE_WGS72
OMEGA_E = 7.2921159e-5

MIN_MEMBERS = 4
EPS = 0.1                           # prior share of unrelated objects within a group of similar planes
TUBE_KM3 = 2 * np.pi * 7200 * 200 * 200     # volume over which an unrelated object of the group is spread
DEBRIS_FACTOR = 2.0                 # first sets of new debris against the catalogue-average error (assumed)
FLOOR_KM = 0.5                      # SGP4 model error left in every component
STEP_S, STEP_FLOOR_KM = 120.0, 6.0  # coarse scan; the floor covers the motion apart within half a step
FINE_S, FINE_HALF_S = 3.0, 180.0
TIME_SYS_S = 3.0                    # 1-sigma timing error that resampling cannot see (SGP4 itself, assumed)
N_CAND, N_BOOT, MAX_SCAN = 25, 300, 80
PLANE_EPS_DEG = (0.5, 1.5, 3.0)          # linking angle between orbit normals
MIN_LOG_LR = 10.0                   # evidence needed for a common origin (natural log)
P_BREAKUP_ALARM = 0.9
BUNCHED = 0.5                       # see separate_groups()
PARENT_SLOPE, PARENT_NONE = 0.556, 3.95    # see calibrate_parents(); 244 synthetic training events, 22 Dec 2026
LOG_T4 = np.log(0.0746038796)       # normalisation of the 3-D Student t density with 4 degrees of freedom
TYPES = ("explosion", "collision", "deployment")


# ---------------------------------------------------------------- helpers
def epoch_of(s):
    return s.jdsatepoch + s.jdsatepochF


def to_jd(t):
    return (breakup._utc(t) - pd.Timestamp("2000-01-01 12:00")) / pd.Timedelta(days=1) + 2451545.0


def to_time(jd):
    return pd.Timestamp("2000-01-01 12:00") + pd.Timedelta(seconds=round((jd - 2451545.0) * 86400, 2))


def states(sats, jd):
    """(r, v, ok) of n objects at T times: (n,T,3), (n,T,3), (n,T)"""
    jd = np.atleast_1d(np.asarray(jd, float))
    whole = np.floor(jd)
    e, r, v = SatrecArray(sats).sgp4(whole, jd - whole)
    return r, v, e == 0


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _axes(r, v):
    """(..., 3, 3): rows radial, along-track, normal"""
    R, N = _unit(r), _unit(np.cross(r, v))
    return np.stack([R, np.cross(N, R), N], axis=-2)


@functools.lru_cache(maxsize=1)
def _default_errmodel():
    """Below 700 km the catalogue-wide model is ruled by manoeuvring satellites, which debris do not do: use
    the one measured on the Observatory's passive network there, and the catalogue-wide one above."""
    em, passive = ErrorModel.load(), C.STORE / "errmodel.json"
    coef = dict(em.coef)
    if passive.exists():
        low = ErrorModel.from_json(passive.read_text()).coef
        coef.update({f"{b}|quiet": low[f"{b}|quiet"] for b in range(4) if f"{b}|quiet" in low})
    return ErrorModel(coef)


class SetErrors:
    """1-sigma R/T/N errors (km) of element sets as a function of the propagation time."""

    def __init__(self, sats, factor=1.0, errmodel=None):
        em = errmodel or _default_errmodel()
        self.epoch = np.array([epoch_of(s) for s in sats])
        coef = []
        for s in sats:
            alt = ((2 * np.pi / s.no_kozai * 60 / (2 * np.pi)) ** 2 * MU) ** (1 / 3) - RE
            key = f"{err_band(max(alt, 150))}|quiet"
            coef.append([em.coef[key][c] for c in "RTN"] if key in em.coef else [[.1, .1, 0], [1, 1, .5], [.1, .1, 0]])
        self.c2 = (np.array(coef, float) * np.reshape(np.broadcast_to(factor, len(sats)), (-1, 1, 1))) ** 2

    def variance(self, jd, floor_km=FLOOR_KM):
        """(n,T,3)"""
        d2 = (np.atleast_1d(jd)[None, :] - self.epoch[:, None]) ** 2
        return (self.c2[:, None, :, 0] + self.c2[:, None, :, 1] * d2[..., None]
                + self.c2[:, None, :, 2] * d2[..., None] ** 2 + floor_km ** 2)


# ---------------------------------------------------------------- 1. pinch point
class Pinch:
    """The common-point likelihood of a group of objects at an array of times."""

    def __init__(self, sats, err, jd, floor_km=FLOOR_KM, n_iter=6):
        self.jd = jd = np.atleast_1d(np.asarray(jd, float))
        self.r, self.v, ok = states(sats, jd)
        ok &= jd[None] <= err.epoch[:, None]              # an object catalogued before the event is not from it
        self.r = np.where(ok[..., None], self.r, 0.0)
        ax = np.where(ok[..., None, None], _axes(np.where(ok[..., None], self.r, 1.0),
                                                np.where(ok[..., None], self.v, [1.0, 0, 0])), 0.0)
        var = err.variance(jd, floor_km)
        self.W = np.einsum("ntki,ntk,ntkj->ntij", ax, 1 / var, ax)
        # log of (density at zero miss) / (density of an unrelated object)
        k0 = np.log(TUBE_KM3) - 1.5 * np.log(2 * np.pi) - 0.5 * np.log(var).sum(axis=-1)
        self.k0 = np.where(ok, k0 + np.log(1 - EPS), -1e6)         # finite: 0 x inf would poison the resampling
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # times before which nothing was catalogued
            c = np.nan_to_num(np.nanmedian(np.where(ok[..., None], self.r, np.nan), axis=0))
        self.b = np.einsum("ntij,ntj->nti", self.W, self.r)
        for k in range(n_iter):
            temper = 0.02 if k == 0 else 0.2 if k == 1 else 1.0       # let the centre move before it locks
            w = self._weights(c, temper)
            A = np.einsum("nt,ntij->tij", w, self.W) + 1e-12 * np.eye(3)
            c = np.linalg.solve(A, np.einsum("nt,nti->ti", w, self.b)[..., None])[..., 0]
        self.c, self.w = c, self._weights(c)
        A = np.einsum("nt,ntij->tij", self.w, self.W) + 1e-12 * np.eye(3)
        self.cov = np.linalg.inv(A)
        ell = np.logaddexp(self.k0 - 0.5 * self._d2(c), np.log(EPS))
        self.L = ell.sum(axis=0) + self._occam(A)

    @staticmethod
    def _occam(A):
        """log of the share of the tube the centre is known to: price of having fitted it"""
        return np.minimum(1.5 * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(A)[1] - np.log(TUBE_KM3), 0.0)

    def _d2(self, c):
        d = self.r - c[None]
        return np.einsum("nti,ntij,ntj->nt", d, self.W, d)

    def _weights(self, c, temper=1.0):
        z = self.k0 - 0.5 * temper * self._d2(c) - np.log(EPS)
        return 1 / (1 + np.exp(-np.clip(z, -700, 700)))

    def resampled(self, m):
        """L(t) for resampling counts m (B,n) -> (B,T). Membership weights are kept (a lower bound that is
        exact for m = 1), which makes the centre and the likelihood of every resample a matrix product."""
        w = self.w
        n, T = w.shape
        wW = (w[..., None, None] * self.W).reshape(n, -1)
        A = (m @ wW).reshape(len(m), T, 3, 3) + 1e-12 * np.eye(3)
        b = (m @ (w[..., None] * self.b).reshape(n, -1)).reshape(len(m), T, 3)
        with np.errstate(divide="ignore", invalid="ignore"):
            const = w * (self.k0 - 0.5 * np.einsum("nti,nti->nt", self.r, self.b)
                         - np.where(w > 0, np.log(w), 0)) \
                + (1 - w) * (np.log(EPS) - np.where(w < 1, np.log1p(-np.minimum(w, 1 - 1e-16)), 0))
        x = np.linalg.solve(A, b[..., None])[..., 0]
        return m @ const + 0.5 * np.einsum("bti,bti->bt", b, x) + self._occam(A)


def _link(x, eps):
    """DBSCAN labels with min_samples = 3 (-1: alone). Own version because scikit-learn's uses OpenMP, which
    hangs in worker processes forked after its first use."""
    n = len(x)
    pairs = cKDTree(x).query_pairs(eps, output_type="ndarray")
    core = np.bincount(pairs.ravel(), minlength=n) >= 2                   # two neighbours besides itself
    a, b = pairs.T
    both = core[a] & core[b]
    _, comp = connected_components(coo_matrix((np.ones(both.sum()), (a[both], b[both])), shape=(n, n)), directed=False)
    lab = np.where(core, comp, -1)
    for i, j in np.r_[pairs, pairs[:, ::-1]]:                             # an edge object joins a core neighbour
        if core[i] and not core[j]:
            lab[j] = comp[i]
    out = np.full(n, -1)
    for k, c in enumerate(dict.fromkeys(lab[lab >= 0].tolist())):
        out[lab == c] = k
    return out


def _groups(normals, ok):
    """Index arrays of objects whose orbit normals are linked within PLANE_EPS_DEG."""
    idx = np.flatnonzero(ok)
    seen = set()
    if len(idx) < MIN_MEMBERS:
        return
    for eps in PLANE_EPS_DEG:
        lab = _link(normals[idx], np.radians(eps))
        for k in range(lab.max() + 1):
            g = idx[lab == k]
            if len(g) >= MIN_MEMBERS and g.tobytes() not in seen:
                seen.add(g.tobytes())
                yield g


def _thin(g, rng):
    return g if len(g) <= MAX_SCAN else np.sort(rng.choice(g, MAX_SCAN, replace=False))


def find_pinch(sats, err, jd_start, jd_end, rng):
    """Best common point of any group: dict, or None. Searches jd_start..jd_end day by day; the groups are
    formed anew for each day because orbital planes drift apart."""
    cand = []
    step = STEP_S / 86400
    for day in np.arange(jd_end, jd_start, -1.0):
        lo = max(day - 1.0, jd_start)
        r, v, ok = states(sats, 0.5 * (lo + day))
        ok = ok[:, 0] & (err.epoch >= lo)
        for g in _groups(_unit(np.cross(r[:, 0], v[:, 0])), ok):
            s = _thin(g, rng)
            t = np.arange(lo, day, step)
            p = Pinch([sats[i] for i in s], _subset(err, s), t, STEP_FLOOR_KM, n_iter=4)
            L = np.r_[-np.inf, p.L, -np.inf]
            for k in np.flatnonzero((L[1:-1] >= L[:-2]) & (L[1:-1] > L[2:])):
                cand.append((p.L[k] * len(g) / len(s), t[k], g))
    if not cand:
        return None
    cand.sort(key=lambda x: -x[0])
    g = cand[0][2]
    # the other candidate times of (nearly) the same group
    keep = [c for c in cand if len(np.intersect1d(c[2], g)) >= 0.5 * min(len(g), len(c[2]))][:N_CAND]
    s = _thin(g, rng)
    half = np.arange(-FINE_HALF_S, FINE_HALF_S + 1e-6, FINE_S) / 86400
    t = np.unique(np.round(np.concatenate([c[1] + half for c in keep]), 9))
    t = t[(t > jd_start) & (t < jd_end)]
    if not len(t):
        return None
    p = Pinch([sats[i] for i in s], _subset(err, s), t)
    k = int(np.argmax(p.L))
    # evidence averaged over the searched span: the price of having tried many times
    log_lr = float(logsumexp(p.L) + np.log(FINE_S / 86400 / (jd_end - jd_start)))
    members = np.arange(len(sats))
    q = Pinch([sats[i] for i in members], err, p.jd[k:k + 1], n_iter=1)
    w = q._weights(p.c[k:k + 1])[:, 0]
    return dict(p=p, k=k, group=s, log_lr=log_lr, members=np.flatnonzero(w > 0.5), jd=float(p.jd[k]), c=p.c[k])


def _subset(err, idx):
    e = object.__new__(SetErrors)
    e.epoch, e.c2 = err.epoch[idx], err.c2[idx]
    return e


def bootstrap_times(p, rng, n_boot=N_BOOT):
    """Index into p.jd for each resample of the objects."""
    n = len(p.w)
    m = rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)
    out = []
    for q in np.array_split(m, max(n_boot // 50, 1)):
        L = p.resampled(q)
        out.append(np.argmax(L + rng.gumbel(size=L.shape), axis=1))      # one draw from exp(L)
    return np.concatenate(out)


# ---------------------------------------------------------------- 2. velocities at the pinch
def velocities_at(sats, jd, c):
    """Velocity of each object where its own orbit passes closest to c, near jd (n,3)."""
    r, v, _ = states(sats, jd)
    r, v = r[:, 0], v[:, 0]
    tau = np.zeros(len(r))
    for _ in range(3):                                          # move each object along its orbit to c
        rr = r + v * tau[:, None] - 0.5 * MU * r / np.linalg.norm(r, axis=1)[:, None] ** 3 * tau[:, None] ** 2
        vv = v - MU * r / np.linalg.norm(r, axis=1)[:, None] ** 3 * tau[:, None]
        tau = tau - np.einsum("ni,ni->n", rr - c, vv) / np.einsum("ni,ni->n", vv, vv)
    tau = np.clip(tau, -300, 300)
    out = np.empty_like(v)
    for i, s in enumerate(sats):                                # exact, instead of the short expansion
        e, _, vi = s.sgp4(np.floor(jd), jd - np.floor(jd) + tau[i] / 86400)
        out[i] = vi if e == 0 else np.nan
    return out


def centre_velocity(v):
    """Geometric median: robust against the few fragments thrown far."""
    x = np.median(v, axis=0)
    for _ in range(50):
        w = 1 / np.maximum(np.linalg.norm(v - x, axis=1), 1e-5)
        x = (w[:, None] * v).sum(axis=0) / w.sum()
    return x


def separate_groups(v, rng, noise_ms=1.5, n_perm=20, n_max=60):
    """Are the velocities bunched, as when a restarted upper stage drops satellites into two or three orbits?
    For every object thrown out by more than 10 m/s: the distance to its nearest neighbour, against the median
    of the same after shuffling the directions of all delta-v. In a break-up few are 4 times closer than that.
    Returns (share of the thrown-out objects that are, distance of each object to its nearest neighbour /
    sqrt 2 in km/s, the objects used). A large group is thinned to n_max: any dense cloud has near neighbours."""
    d = v - centre_velocity(v)
    pick = np.arange(len(d)) if len(d) <= n_max else np.sort(rng.choice(len(d), n_max, replace=False))
    x = d[pick]
    speed = np.linalg.norm(x, axis=1)
    near = cKDTree(x).query(x, k=2)[0][:, 1]
    ref = []
    for _ in range(n_perm):
        y = speed[:, None] * _unit(rng.normal(size=x.shape))
        ref.append(cKDTree(y).query(y, k=2)[0][:, 1])
    fast = speed > max(10.0, 4 * noise_ms) / 1e3
    share = float((near < np.median(ref, axis=0) / 4)[fast].mean()) if fast.sum() >= 2 else 0.0
    return share, near / np.sqrt(2), pick


# ---------------------------------------------------------------- 3. parents
def parent_scores(history, pinch, draws, v_frag):
    """Log likelihood ratio of each possible parent against 'unrelated catalogue object'.
    history: DataFrame norad, l1, l2 with any number of element sets per object. Returns a DataFrame
    (norad, score, miss_km, dv_to_mean_ms, set_age_days, post_event_change), best first."""
    jd_ev, p = pinch["jd"], pinch["p"]
    sats = [Satrec.twoline2rv(a, b) for a, b in zip(history.l1, history.l2)]
    ep = np.array([epoch_of(s) for s in sats])
    h = pd.DataFrame(dict(norad=history.norad.to_numpy(), ep=ep, k=np.arange(len(sats))))
    pre = h[h.ep < jd_ev].sort_values("ep").groupby("norad").k.last()
    cols = ["norad", "score", "miss_km", "dv_to_mean_ms", "set_age_days", "post_event_change"]
    if pre.empty:
        return pd.DataFrame(columns=cols), 0
    S = [sats[k] for k in pre]
    err = SetErrors(S)
    r, v, ok = states(S, jd_ev)
    # gate: same plane within 6 deg and an orbit that can reach the point within 150 km
    c = pinch["c"]
    n_ang = np.degrees(np.arccos(np.clip(_unit(np.cross(r[:, 0], v[:, 0])) @ _unit(np.cross(c, v_frag.mean(0))), -1, 1)))
    a = np.array([(60 * np.sqrt(MU) / s.no_kozai) ** (2 / 3) for s in S])
    e = np.array([s.ecco for s in S])
    rc = np.linalg.norm(c)
    gate = np.flatnonzero(ok[:, 0] & (n_ang < 6) & (a * (1 - e) - 150 < rc) & (a * (1 + e) + 150 > rc))
    if not len(gate):
        return pd.DataFrame(columns=cols), len(S)
    S, ids = [S[i] for i in gate], pre.index.to_numpy()[gate]
    err = SetErrors(S, [_own_error(sats, h[(h.norad == i) & (h.ep < jd_ev)]) for i in ids])
    # miss distance, averaged over the bootstrap times
    u, cnt = np.unique(draws, return_counts=True)
    r, v, ok = states(S, p.jd[u])
    d = r - p.c[u][None]
    ax = _axes(r, v)
    C = np.einsum("ntki,ntk,ntkj->ntij", ax, err.variance(p.jd[u]), ax) + p.cov[u][None]
    q = np.einsum("nti,nti->nt", d, np.linalg.solve(C, d[..., None])[..., 0])
    # Student-t with 4 degrees of freedom in 3 dimensions: element-set errors have heavy tails
    lp = LOG_T4 - 0.5 * np.linalg.slogdet(C)[1] - 3.5 * np.log1p(q / 4)
    lp = np.where(ok, lp, -np.inf)
    lpos = logsumexp(lp + np.log(cnt / cnt.sum())[None], axis=1)
    # velocity relative to the mean fragment
    vp = velocities_at(S, jd_ev, c)
    v0 = centre_velocity(v_frag)
    spread = np.sqrt(np.median(np.sum((v_frag - v0) ** 2, axis=1)) / 2.366)              # per axis, km/s
    sv = np.sqrt((1.5 * spread) ** 2 / len(v_frag) + 0.003 ** 2)
    dv = np.linalg.norm(vp - v0, axis=1)
    lvel = LOG_T4 - 3 * np.log(sv) - 3.5 * np.log1p((dv / sv) ** 2 / 4)
    # unrelated objects: one catalogue object per unit of (position x velocity) space at this height
    n_shell = max(int(((a * (1 - e) < rc + 50) & (a * (1 + e) > rc - 50)).sum()), 1)
    density = n_shell / (4 * np.pi * rc ** 2 * 100.0)                                     # objects per km^3
    vel_density = 1 / (4 * np.pi * 7.5 ** 2 * 0.4)                                        # per (km/s)^3
    score = lpos + lvel - np.log(density * vel_density)
    k = int(np.argmin(np.abs(p.jd[u] - jd_ev)))
    miss = np.sqrt(np.maximum((d[:, k] ** 2).sum(-1), 0))
    out = pd.DataFrame(dict(norad=ids, score=score, miss_km=miss, dv_to_mean_ms=dv * 1e3,
                            set_age_days=jd_ev - err.epoch))
    out = out.sort_values("score", ascending=False).reset_index(drop=True)
    out["post_event_change"] = [_change(sats, h[h.norad == i], jd_ev) if j < 5 else np.nan
                                for j, i in enumerate(out.norad)]
    return out, len(pre)


def _own_error(sats, h):
    """How much worse than average this object's element sets predict each other (1 to 10): earlier sets of
    the last ten days propagated to the newest one. Large for satellites that manoeuvre."""
    k = h.sort_values("ep").k.to_numpy()[-12:]
    if len(k) < 4:
        return 1.0
    last = epoch_of(sats[k[-1]])
    r, v, ok = states([sats[j] for j in k], last)
    miss = np.einsum("ni,i->n", r[:-1, 0] - r[-1, 0], _unit(v[-1, 0]))
    z = np.abs(miss) / np.sqrt(SetErrors([sats[j] for j in k[:-1]]).variance(last)[:, 0, 1])
    return float(np.clip(np.median(z[ok[:-1, 0]]) / 0.6745, 1, 10)) if ok[:-1].any() else 1.0


def _change(sats, h, jd_ev):
    """Jump of the semi-major axis (km) across the event, in units of the object's own set-to-set scatter.
    Diagnostic only: how often a parent keeps its number is not known well enough to weigh it."""
    h = h.sort_values("ep")
    a = np.array([(60 * np.sqrt(MU) / sats[k].no_kozai) ** (2 / 3) for k in h.k])
    before = (h.ep < jd_ev).to_numpy()
    if before.sum() < 4 or not (~before).any():
        return np.nan
    x, y = h.ep.to_numpy()[before], a[before]
    fit = np.polyfit(x - jd_ev, y, 1)
    sc = max(1.4826 * np.median(np.abs(y - np.polyval(fit, x - jd_ev))), 0.005)
    return float((a[~before][0] - np.polyval(fit, h.ep.to_numpy()[~before][0] - jd_ev)) / sc)


def parent_probabilities(score, slope=None, none=None):
    """(probability of each candidate, probability that the parent is not in the catalogue)"""
    slope, none = PARENT_SLOPE if slope is None else slope, PARENT_NONE if none is None else none
    z = np.r_[slope * np.asarray(score, float), none]
    p = np.exp(z - logsumexp(z))
    return p[:-1], float(p[-1])


def calibrate_parents(cases):
    """Fit PARENT_SLOPE and PARENT_NONE by maximum likelihood. cases: list of (scores, index of the true
    parent or None when it was not among the candidates)."""
    from scipy.optimize import minimize

    def nll(x):
        tot = 0.0
        for s, true in cases:
            p, p0 = parent_probabilities(s, np.exp(x[0]), x[1])
            tot -= np.log(max(p0 if true is None else p[true], 1e-9))
        return tot / len(cases) + 1e-3 * (x[0] ** 2 + (x[1] / 10) ** 2)
    r = minimize(nll, [np.log(0.5), 0.0], method="Nelder-Mead")
    return float(np.exp(r.x[0])), float(r.x[1])


# ---------------------------------------------------------------- 4. type
CHI_NOISE, CHI_OFFSET, DV_OFFSET = 0.35, 0.25, 0.15      # dex: B* error, and offsets common to one event
DV_NOISE_MS = (1.5, 3.0, 6.0, 12.0, 25.0, 50.0)          # per axis, error of one fragment's velocity: levels
OUTLIER = 2e-3                                           # density floor: one odd object must not decide the type
DEPLOY_DV = (np.log10(1.5), 0.4)                         # separation speeds, log10 m/s (assumed)
DEPLOY_CHI = (-2.0, 0.35)                                # log10 A/m of intact satellites (assumed)


@functools.lru_cache(maxsize=None)
def _type_densities(noise_ms):
    """{type: (KDE of (log dv, log A/m), KDE of log dv)} as seen through a velocity error of noise_ms"""
    rng = np.random.default_rng(20261222)
    out = {}
    for kind in TYPES:
        if kind == "deployment":
            dv, chi = 10 ** rng.normal(*DEPLOY_DV, 4000), rng.normal(*DEPLOY_CHI, 4000)
        else:
            f = []
            while sum(map(len, f)) < 4000:
                kw = dict(projectile_mass_kg=float(rng.uniform(20, 900)), impact_speed_kms=float(rng.uniform(6, 14))) \
                    if kind == "collision" else {}
                f.append(breakup.sbm_fragments(kind, float(rng.uniform(800, 6000)), rng=rng,
                                               parent_is_rocket_body=bool(rng.random() < 0.5), **kw))
            f = pd.concat(f).sample(4000, random_state=0)
            dv, chi = f.dv_kms.to_numpy() * 1e3, np.log10(f.am_m2kg.to_numpy())
        u = _unit(rng.normal(size=(len(dv), 3)))
        x = np.log10(np.linalg.norm(u * dv[:, None] + rng.normal(0, noise_ms, (len(dv), 3)), axis=1))
        y = chi + rng.normal(0, CHI_NOISE, len(dv))
        out[kind] = gaussian_kde(np.vstack([x, y])), gaussian_kde(x)
    return out


def velocity_noise_ms(err, idx, jd, r_km):
    """Typical 1-sigma velocity error per axis (m/s) once the along-track error is taken out: mean motion x
    radial and normal position error."""
    var = np.median(_subset(err, idx).variance(jd)[:, 0], axis=0)
    return float(np.sqrt(MU / r_km ** 3) * np.sqrt((2 * var[0] + var[2]) / 3) * 1e3)


def type_probabilities(dv_ms, bstar, noise_ms=1.5, cd=2.2):
    """{explosion, collision, deployment} with equal priors, from each fragment's delta-v and B*."""
    level = min(DV_NOISE_MS, key=lambda x: abs(np.log(x / max(noise_ms, 1e-3))))
    x = np.log10(np.maximum(dv_ms, 0.1))[:200]
    b = np.asarray(bstar, float)[:200]
    has = b > 1e-6                                       # zero or negative B* says nothing about A/m
    chi = np.log10(np.where(has, b, 1.0) * 2 / breakup.RHO0_KG_M2_ER / cd)
    g = np.linspace(-2, 2, 7)
    lw = -0.5 * g ** 2 - logsumexp(-0.5 * g ** 2)
    ll = {}
    for kind, (k2, k1) in _type_densities(level).items():
        rows = []
        for i, ox in enumerate(g * DV_OFFSET):
            base = np.log(k1(x[~has] - ox) + OUTLIER).sum() if (~has).any() else 0.0
            if has.any():
                pts = np.vstack([np.tile(x[has] - ox, len(g)), (chi[has][None] - (g * CHI_OFFSET)[:, None]).ravel()])
                two = np.log(k2(pts) + OUTLIER).reshape(len(g), -1).sum(axis=1)
                base = base + logsumexp(two + lw)
            rows.append(base + lw[i])
        ll[kind] = logsumexp(rows)
    z = logsumexp(list(ll.values()))
    return {k: float(np.exp(v - z)) for k, v in ll.items()}


@functools.lru_cache(maxsize=1)
def _sbm_median_dv():
    out = {}
    for kind in ("explosion", "collision"):
        kw = dict(projectile_mass_kg=100.0, impact_speed_kms=10.0) if kind == "collision" else {}
        out[kind] = float(np.median(np.concatenate([breakup.sbm_fragments(kind, 1500.0, rng=s, **kw).dv_kms
                                                    for s in range(20)])) * 1e3)
    return out


def dv_summary(dv_ms, rng):
    """Median, rms and their 90% bootstrap intervals (m/s), and the ratio of the median to the SBM's."""
    dv = np.asarray(dv_ms)
    b = dv[rng.integers(0, len(dv), (N_BOOT, len(dv)))]
    med, rms = np.median(b, axis=1), np.sqrt((b ** 2).mean(axis=1))
    return dict(median_ms=float(np.median(dv)), median_90=np.quantile(med, [.05, .95]).tolist(),
                rms_ms=float(np.sqrt((dv ** 2).mean())), rms_90=np.quantile(rms, [.05, .95]).tolist(),
                max_ms=float(dv.max()),
                ratio_to_sbm_median={k: float(np.median(dv) / m) for k, m in _sbm_median_dv().items()})


# ---------------------------------------------------------------- everything together
@dataclass
class Detection:
    alarm: bool                     # a break-up, not a deployment and not a chance grouping
    log_lr: float                   # evidence for a common origin (natural log)
    members: np.ndarray             # indices into the input list
    t_utc: pd.Timestamp
    t_lo: pd.Timestamp              # 90% bootstrap interval
    t_hi: pd.Timestamp
    windows: list                   # the separate stretches of time that hold the bootstrap times: (lo, hi, share)
    place: dict                     # lat_deg, lon_deg, alt_km, sigma_rtn_km (at the best time)
    p_type: dict
    bunching: float                 # from BUNCHED up: velocities in tight groups, the mark of a restarted stage
    dv: dict
    parents: pd.DataFrame = field(repr=False)       # norad, probability, score, miss_km, ...
    p_not_in_catalogue: float = np.nan
    jd: float = np.nan


def geodetic(r, jd):
    """Latitude and longitude (deg) and height (km) of a TEME position (WGS-84)."""
    t = (jd - 2451545.0) / 36525
    gmst = np.radians((67310.54841 + (876600 * 3600 + 8640184.812866) * t + 0.093104 * t * t) / 240 % 360)
    lon = (np.arctan2(r[1], r[0]) - gmst + np.pi) % (2 * np.pi) - np.pi
    a, f = 6378.137, 1 / 298.257223563
    e2, rho = f * (2 - f), np.hypot(r[0], r[1])
    lat = np.arctan2(r[2], rho * (1 - e2))
    for _ in range(6):
        N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        lat = np.arctan2(r[2] + e2 * N * np.sin(lat), rho)
    alt = rho * np.cos(lat) + r[2] * np.sin(lat) - a * np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return float(np.degrees(lat)), float(np.degrees(lon)), float(alt)


def _windows(jd):
    """Bootstrap times split where they are more than 20 minutes apart, largest share first."""
    s = np.sort(jd)
    cut = np.flatnonzero(np.diff(s) > 20 / 1440) + 1
    return sorted([(to_time(x[0]), to_time(x[-1]), len(x) / len(s)) for x in np.split(s, cut)], key=lambda w: -w[2])


def detect(sats, history=None, *, lookback_days=35.0, jd_end=None, max_events=5, factor=DEBRIS_FACTOR, seed=0):
    """All common origins found among newly catalogued objects, strongest first: list of Detection.

    sats: first element set (Satrec) of each new object. history: possible parents, DataFrame norad, l1, l2.
    lookback_days: how far before the newest epoch to search. Objects explained by one origin are taken out
    before the next is sought. A Detection with alarm False is a common origin that looks like a deployment."""
    rng = np.random.default_rng(seed)
    sats = list(sats)
    left = np.array([i for i, s in enumerate(sats) if s.sgp4(s.jdsatepoch, s.jdsatepochF)[0] == 0], int)
    out = []
    while len(left) >= MIN_MEMBERS and len(out) < max_events:
        S = [sats[i] for i in left]
        err = SetErrors(S, factor)
        end = err.epoch.max() if jd_end is None else min(jd_end, err.epoch.max())
        f = find_pinch(S, err, end - lookback_days, end, rng)
        if f is None or f["log_lr"] < MIN_LOG_LR or len(f["members"]) < MIN_MEMBERS:
            break
        out.append(_describe(f, S, err, left, history, rng))
        left = np.delete(left, f["members"])
    return out


def _describe(f, S, err, left, history, rng):
    p, mem = f["p"], f["members"]
    draws = bootstrap_times(p, rng)
    jds = p.jd[draws] + rng.normal(0, TIME_SYS_S, len(draws)) / 86400
    lo, hi = np.quantile(jds, [0.05, 0.95])
    M = [S[i] for i in mem]
    v = velocities_at(M, f["jd"], f["c"])
    good = np.isfinite(v).all(axis=1)
    v, bstar = v[good], np.array([s.bstar for s in M])[good]
    v0, p0, parents = centre_velocity(v), np.nan, pd.DataFrame(columns=["norad", "probability"])
    if history is not None and len(history):
        parents, _ = parent_scores(history, f, draws, v)
        prob, p0 = parent_probabilities(parents.score)
        parents.insert(1, "probability", prob)
        if len(parents) and prob[0] > 0.5:
            sat = _last_before(history[history.norad == parents.norad[0]], f["jd"])
            vp = velocities_at([sat], f["jd"], f["c"])[0]
            v0 = vp if np.isfinite(vp).all() else v0
    dv = np.linalg.norm(v - v0, axis=1) * 1e3
    noise = velocity_noise_ms(err, mem, f["jd"], np.linalg.norm(f["c"]))
    bunching, local, pick = separate_groups(v, rng, noise)
    pt = type_probabilities(local * 1e3, bstar[pick], noise) if bunching >= BUNCHED else type_probabilities(dv, bstar, noise)
    lat, lon, alt = geodetic(f["c"], f["jd"])
    ax = _axes(f["c"], v0)
    sig = np.sqrt(np.diag(ax @ p.cov[f["k"]] @ ax.T))
    return Detection(alarm=1 - pt["deployment"] >= P_BREAKUP_ALARM, log_lr=f["log_lr"], members=left[mem],
                     t_utc=to_time(f["jd"]), t_lo=to_time(lo), t_hi=to_time(hi), windows=_windows(jds),
                     place=dict(lat_deg=lat, lon_deg=lon, alt_km=alt, sigma_rtn_km=sig.tolist()), p_type=pt,
                     bunching=bunching, dv=dict(dv_summary(dv, rng), noise_ms=noise), parents=parents,
                     p_not_in_catalogue=p0, jd=f["jd"])


def _last_before(h, jd):
    sats = [Satrec.twoline2rv(a, b) for a, b in zip(h.l1, h.l2)]
    return max((s for s in sats if epoch_of(s) < jd), key=epoch_of)
