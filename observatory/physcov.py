"""Phase 5: physics-based, per-object position uncertainty.

The daily system so far widens every object's uncertainty by one empirical storm factor. Here the
uncertainty is built from its causes, for each object separately:

1. **Orbit-fit uncertainty.** The covariance of the fitted state and drag coefficient (Predictor
   orbit fit) is mapped forward with a finite-difference state-transition matrix.
2. **Atmosphere uncertainty.** An ensemble of plausible density histories is flown with the object's
   own drag coefficient. Each member multiplies density by exp(sigma(t) z(t)), where sigma(t) comes
   from the AI density model's conformal interval along the object's path (wide in storms, narrow in
   quiet time, different at each altitude and local time) and z(t) is a correlated random process
   (Ornstein-Uhlenbeck, correlation time tau). A high-drag object at low altitude in a storm gets a
   large along-track spread; a dense object at 800 km barely any.
3. **Model error floor.** Whatever the physics omits (tesseral gravity, attitude-dependent drag,
   element-set biases) is an additive variance per component and lead time, calibrated on precise
   orbits outside the period being tested.

Everything is returned in the radial / along-track / cross-track frame of the nominal prediction.
"""
import numpy as np

from . import predictor as P
from .predictor import STEP_S

Z90 = 1.6448536


def ou_paths(n_members, n_grid, dt_s, tau_s, rng):
    """Standard-normal Ornstein-Uhlenbeck paths (stationary), shape (n_members, n_grid)."""
    phi = np.exp(-dt_s / tau_s)
    z = np.empty((n_members, n_grid))
    z[:, 0] = rng.standard_normal(n_members)
    eps = rng.standard_normal((n_members, n_grid)) * np.sqrt(1 - phi ** 2)
    for k in range(1, n_grid):
        z[:, k] = phi * z[:, k - 1] + eps[:, k]
    return z


def _rtn_cov(dpos, basis):
    """dpos (m, q, 3) deviations; basis (q, 3, 3) -> (q, 3) variances in R, T, N."""
    d = np.einsum("qij,mqj->mqi", basis, dpos)
    return (d ** 2).mean(axis=0)


def _flights(fit, tq, sigma_ln, mult_nominal, n_ens, tau_h, seed, h):
    """The two batches behind every uncertainty: the nominal orbit with its 7 finite-difference
    neighbours, and the density ensemble. Returns (times, states, steps, times, ensemble states)."""
    env = fit.env
    t_end = tq[-1] + 120.0
    n_grid = len(env.t)
    nom = np.ones(n_grid) if mult_nominal is None else np.asarray(mult_nominal, float).ravel()
    # nominal and orbit-fit STM (finite differences in state and ln B)
    scale = np.r_[np.full(3, 0.05), np.full(3, 5e-5), 0.02]
    p = np.r_[fit.y0, np.log(fit.B)]
    Pm = np.repeat(p[None], 8, axis=0)
    for j in range(7):
        Pm[j + 1, j] += scale[j]
    tt, st = P.propagate(env, Pm[:, :6], t_end, np.exp(Pm[:, 6]), fit.cram, nom[None], h, 60.0)
    # atmosphere ensemble
    rng = np.random.default_rng(seed)
    sig = np.full(n_grid, 0.25) if sigma_ln is None else np.broadcast_to(np.asarray(sigma_ln, float), (n_grid,))
    z = ou_paths(n_ens, n_grid, P.GRID_S, tau_h * 3600.0, rng)
    future = (env.t >= 0).astype(float)                               # the fit has absorbed the past
    M = nom[None] * np.exp(sig[None] * z * future[None])
    ys = np.repeat(fit.y0[None], n_ens, axis=0)
    tt2, st2 = P.propagate(env, ys, t_end, fit.B, fit.cram, M, h, 60.0)
    return tt, st, scale, tt2, st2


def uncertainty(fit, t_query_s, sigma_ln=None, mult_nominal=None, n_ens=24, tau_h=8.0, seed=0, h=STEP_S):
    """Standard deviations (q, 3) in R, T, N (km) of the prediction at t_query_s (s from the fit
    epoch, increasing, >= 0), split by cause: returns dict(od=..., density=..., total_no_floor=...).

    sigma_ln: density log-uncertainty on the fit environment grid (array) or scalar; None -> 0.25.
    mult_nominal: the nominal density multiplier row used for the fit and prediction (or None)."""
    tq = np.asarray(t_query_s, float)
    tt, st, scale, tt2, st2 = _flights(fit, tq, sigma_ln, mult_nominal, n_ens, tau_h, seed, h)
    pos = P.hermite(tt, st, tq)                                       # (q, 8, 3)
    vel_i = np.clip(np.searchsorted(tt, tq), 0, len(tt) - 1)
    v_nom = st[vel_i, 0, 3:]
    rh, th, nh = P.rtn(pos[:, 0], v_nom)
    basis = np.stack([rh, th, nh], axis=1)                            # (q, 3, 3)
    Phi = (pos[:, 1:] - pos[:, :1]) / scale[None, :, None]            # (q, 7, 3)
    C = fit.cov if np.all(np.isfinite(fit.cov)) else np.diag(np.r_[np.full(3, 0.1), np.full(3, 1e-4), 0.3] ** 2)
    G = np.einsum("qij,qkj->qik", basis, Phi)                         # (q, 3, 7) in RTN
    cov_od = np.einsum("qik,kl,qjl->qij", G, C, G)
    var_od = np.maximum(np.einsum("qii->qi", cov_od), 0)
    pe = P.hermite(tt2, st2, tq)                                      # (q, m, 3)
    var_rho = _rtn_cov(np.transpose(pe - pos[:, :1], (1, 0, 2)), basis)
    return dict(od=np.sqrt(var_od), density=np.sqrt(var_rho), total_no_floor=np.sqrt(var_od + var_rho),
                nominal=pos[:, 0])


def covariance(fit, t_query_s, floor, sigma_ln=None, mult_nominal=None, n_ens=24, tau_h=8.0, seed=0, h=STEP_S):
    """Full (q, 6, 6) covariance in R, T, N (km, km/s) at t_query_s, which must be multiples of 60 s.

    Same flights as uncertainty(), keeping velocities and correlations. The position variances equal
    floor.sigma(uncertainty(...)["total_no_floor"], lead) ** 2.

    The Floor is calibrated on position errors only. It is carried to velocity with the relations of
    a near-circular orbit of angular rate w (inertial velocity error in the nominal RTN axes):
      along-track dT, a timing error              -> dv_R = -w dT
      radial dR, an eccentricity error            -> dv_T = -w dR   (no change of orbital energy)
      cross-track dN, a plane error of random phase -> dv_N with sigma w * sigma_N, uncorrelated
    and its scale k_c multiplies the velocity component tied to the same error (R with v_T, T with
    v_R, N with v_N). The velocity terms have not been tested against truth."""
    tq = np.asarray(t_query_s, float)
    k = np.rint(tq / 60.0).astype(int)
    if tq.ndim != 1 or not len(tq) or tq[0] < 0 or np.any(np.diff(tq) <= 0) or np.any(np.abs(tq - 60.0 * k) > 1e-6):
        raise ValueError("t_query_s must be increasing multiples of 60 s, >= 0")
    if not np.isfinite(fit.cov).all():
        raise ValueError("the orbit fit has no valid covariance")
    _, st, scale, _, st2 = _flights(fit, tq, sigma_ln, mult_nominal, n_ens, tau_h, seed, h)
    nom = st[k, 0]                                                    # (q, 6)
    basis = np.stack(P.rtn(nom[:, :3], nom[:, 3:]), axis=1)

    def to_rtn(d):                                                    # (q, m, 6) differences
        return np.concatenate([np.einsum("qij,qmj->qmi", basis, d[..., :3]),
                               np.einsum("qij,qmj->qmi", basis, d[..., 3:])], axis=2)

    G = to_rtn((st[k, 1:] - nom[:, None]) / scale[None, :, None])     # (q, 7, 6)
    E = to_rtn(st2[k] - nom[:, None])                                 # (q, m, 6)
    phys = np.einsum("qki,kl,qlj->qij", G, fit.cov, G) + np.einsum("qmi,qmj->qij", E, E) / n_ens
    kR, kT, kN = (floor.scale[c] for c in "RTN")
    D = np.array([kR, kT, kN, kT, kR, kN])
    lead = tq / 86400.0
    fR, fT, fN = ((a + b * lead) ** 2 for a, b in (floor.coef[c] for c in "RTN"))
    w = np.linalg.norm(np.cross(nom[:, :3], nom[:, 3:]), axis=1) / (nom[:, :3] ** 2).sum(axis=1)
    F = np.zeros((len(tq), 6, 6))
    for pos, vel, var in ((0, 4, fR), (1, 3, fT)):
        F[:, pos, pos], F[:, vel, vel] = var, w ** 2 * var
        F[:, pos, vel] = F[:, vel, pos] = -w * var
    F[:, 2, 2], F[:, 5, 5] = fN, w ** 2 * fN
    out = D[:, None] * phys * D + F
    return (out + out.transpose(0, 2, 1)) / 2


class Floor:
    """Calibration of the physics-based sigma per component c and lead time L (days):
    sigma_c = sqrt((k_c * sigma_phys_c)^2 + (a_c + b_c * L)^2): a scale k for what the physics
    represents but under- or over-states, plus an additive model-error term for what it omits.
    Fitted on precise-orbit errors so that the 90% bound holds in every lead bin with the smallest
    median width."""

    def __init__(self, coef=None, scale=None):
        self.coef = coef or {"R": (0.05, 0.02), "T": (0.2, 0.2), "N": (0.08, 0.01)}
        self.scale = scale or {"R": 1.0, "T": 1.0, "N": 1.0}

    def sigma(self, sig_phys, lead_days):
        out = np.empty_like(sig_phys)
        for c, comp in enumerate("RTN"):
            a, b = self.coef[comp]
            out[:, c] = np.sqrt((self.scale[comp] * sig_phys[:, c]) ** 2 + (a + b * lead_days) ** 2)
        return out

    @classmethod
    def fit(cls, err, sig_phys, lead_days, target=0.90):
        bins = np.digitize(lead_days, [0.5, 1, 2, 3, 5])
        ub = np.unique(bins)
        coef, scale = {}, {}
        for c, comp in enumerate("RTN"):
            e, s = np.abs(err[:, c]), sig_phys[:, c]
            best = None
            for k in np.r_[0.0, np.geomspace(0.5, 6.0, 16)]:
                ks2 = (k * s) ** 2
                for a in np.r_[0.0, np.geomspace(0.01, 5.0, 18)]:
                    for b in np.r_[0.0, np.geomspace(0.005, 8.0, 18)]:
                        sg = np.sqrt(ks2 + (a + b * lead_days) ** 2)
                        if not np.all(sg > 0):
                            continue
                        inside = e <= Z90 * sg
                        if all(inside[bins == q].mean() >= target for q in ub):
                            w = float(np.median(sg))
                            if best is None or w < best[0]:
                                best = (w, k, a, b)
                            break                      # larger b only widens
            if best is None:
                best = (None, 6.0, 5.0, 8.0)
            scale[comp] = float(best[1])
            coef[comp] = (float(best[2]), float(best[3]))
        return cls(coef, scale)

    def to_json(self):
        import json
        return json.dumps(dict(coef=self.coef, scale=self.scale), indent=1)

    @classmethod
    def from_json(cls, s):
        import json
        d = json.loads(s)
        return cls({k: tuple(v) for k, v in d["coef"].items()}, d["scale"])
