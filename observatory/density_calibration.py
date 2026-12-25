"""Scale factor between two density data sets, from places where their satellites fly close.

Densities from different processing can differ by a nearly constant factor (drag coefficient,
satellite geometry, accelerometer scale). For close pairs of samples i, k

    ln(rho_a / rho_b) - ln(model_a / model_b) = ln(scale) + noise

The model (NRLMSIS) only carries the density from one sample's place to the other's. Its own
bias cancels as far as it is the same at both ends.

    est = estimate_scale(a, b)      # a = scale * b
    b_on_a = apply_scale(b, est)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0


class TooFewConjunctions(ValueError):
    """Not enough independent close passes for a scale factor with a meaningful uncertainty."""


@dataclass(frozen=True)
class ScaleEstimate:
    """rho_a = scale * rho_b. Uncertainties are 1-sigma in ln(scale), about relative error."""

    scale: float
    low: float  # 95% interval, statistical and model error combined
    high: float
    sigma_stat: float  # scatter between blocks of time
    sigma_model: float  # error of the model's altitude and position correction
    scatter: float  # robust 1-sigma of a single pair
    n_pairs: int
    n_blocks: int
    model_step: float  # median ln(model_a / model_b): size of the correction
    dalt_km: float  # median alt_a - alt_b
    first_half: float  # scale in the earlier and later half of the blocks
    second_half: float
    drift_z: float  # their difference in sigmas; above about 3 the factor is not constant

    @property
    def sigma(self) -> float:
        return float(np.hypot(self.sigma_stat, self.sigma_model))


def find_conjunctions(
    a: pd.DataFrame,
    b: pd.DataFrame,
    *,
    max_minutes: float = 15.0,
    max_distance_km: float = 500.0,
    max_dalt_km: float = 50.0,
    model: str = "rho_msis",
) -> pd.DataFrame:
    """The closest row of b for each row of a, if it is close enough.

    Close means (distance / max_distance_km)^2 + (time / max_minutes)^2 <= 1, with the
    distance along the Earth's surface, and an altitude difference up to max_dalt_km. Both
    frames need t, lat, lon, alt_km, rho and the model density at the sample.
    Returns t, dt_min, dist_km, dalt_km, ln_model (a/b) and ln_ratio (a/b, model removed).
    """
    a, b = _usable(a, model), _usable(b, model)
    empty = pd.DataFrame(columns=["t", "dt_min", "dist_km", "dalt_km", "ln_model", "ln_ratio"])
    if a.empty or b.empty:
        return empty
    origin = min(a["t"].min(), b["t"].min())

    def position(d):
        lat, lon = np.radians(d["lat"].to_numpy(float)), np.radians(d["lon"].to_numpy(float))
        unit = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        return unit * EARTH_RADIUS_KM, (d["t"] - origin).dt.total_seconds().to_numpy() / 60.0

    (xa, ta), (xb, tb) = position(a), position(b)
    tree = cKDTree(np.c_[xb / max_distance_km, tb / max_minutes])
    near, k = tree.query(np.c_[xa / max_distance_km, ta / max_minutes], distance_upper_bound=1.0)
    i = np.flatnonzero(np.isfinite(near))
    k = k[i]
    a, b = a.iloc[i], b.iloc[k]
    ln_model = np.log(a[model].to_numpy(float) / b[model].to_numpy(float))
    pairs = pd.DataFrame(
        {
            "t": a["t"].to_numpy(),
            "dt_min": ta[i] - tb[k],
            "dist_km": np.linalg.norm(xa[i] - xb[k], axis=1),
            "dalt_km": a["alt_km"].to_numpy(float) - b["alt_km"].to_numpy(float),
            "ln_model": ln_model,
            "ln_ratio": np.log(a["rho"].to_numpy(float) / b["rho"].to_numpy(float)) - ln_model,
        }
    )
    return pairs[pairs["dalt_km"].abs() <= max_dalt_km].reset_index(drop=True)


def _usable(d: pd.DataFrame, model: str) -> pd.DataFrame:
    need = ["t", "lat", "lon", "alt_km", "rho", model]
    if absent := [c for c in need if c not in d]:
        raise ValueError(f"missing columns {absent}")
    d = d[need].assign(t=pd.to_datetime(d["t"], utc=True))
    good = np.isfinite(d[need[1:]].astype(float)).all(axis=1) & (d["rho"] > 0) & (d[model] > 0)
    return d[good]


def estimate_scale(
    a: pd.DataFrame,
    b: pd.DataFrame,
    *,
    block: str = "1D",
    min_blocks: int = 10,
    model_error: float = 0.1,
    n_boot: int = 2000,
    seed: int = 0,
    **criteria,
) -> ScaleEstimate:
    """Constant factor with rho_a = scale * rho_b, from close passes (see find_conjunctions).

    Pairs within one block of time share weather and geometry, so each block counts once, by
    its median. The estimate is the median over blocks. Its error is a bootstrap over blocks,
    widened for the correlation between successive blocks. model_error is the assumed relative
    error of the model's ln(density) step between the two samples; it matters when one
    satellite is always the higher one, and dominates for large altitude differences.
    With few blocks whose errors last for many days the interval is too narrow: in simulations
    a nominal 95% covers 84% (12 blocks, lag-1 correlation 0.5) or 70% (12 blocks, 0.8), and
    92% or better from 40 blocks at 0.5.
    """
    pairs = find_conjunctions(a, b, **criteria)
    if pairs.empty:
        raise TooFewConjunctions("the satellites never fly close enough")
    blocks = pairs.groupby(pairs["t"].dt.floor(block))["ln_ratio"].median().to_numpy()
    if len(blocks) < min_blocks:
        raise TooFewConjunctions(f"{len(blocks)} blocks of {block} with pairs, need {min_blocks}")

    rng = np.random.default_rng(seed)
    centre = float(np.median(blocks))
    stat = _median_error(blocks, rng, n_boot)
    step = float(pairs["ln_model"].median())
    sys = model_error * abs(step)
    total = np.hypot(stat, sys)
    halves = np.array_split(blocks, 2)
    first, second = (float(np.median(h)) for h in halves)
    spread = np.hypot(*(_median_error(h, rng, n_boot) for h in halves))
    residual = pairs["ln_ratio"] - pairs["ln_ratio"].median()
    return ScaleEstimate(
        scale=float(np.exp(centre)),
        low=float(np.exp(centre - 1.96 * total)),
        high=float(np.exp(centre + 1.96 * total)),
        sigma_stat=stat,
        sigma_model=sys,
        scatter=float(1.4826 * residual.abs().median()),
        n_pairs=len(pairs),
        n_blocks=len(blocks),
        model_step=step,
        dalt_km=float(pairs["dalt_km"].median()),
        first_half=float(np.exp(first)),
        second_half=float(np.exp(second)),
        drift_z=float(abs(second - first) / spread) if spread > 0 else 0.0,
    )


def _median_error(x: np.ndarray, rng: np.random.Generator, n_boot: int) -> float:
    """Bootstrap error of the median, widened for a lag-1 correlation of the series."""
    draws = x[rng.integers(0, len(x), size=(n_boot, len(x)))]
    error = float(np.median(draws, axis=1).std(ddof=1))
    d = x - x.mean()
    power = float(d @ d)
    r = float(d[:-1] @ d[1:]) / power if power > 0 else 0.0
    r = min(max(r, 0.0), 0.95)
    return error * float(np.sqrt((1 + r) / (1 - r)))


def apply_scale(b: pd.DataFrame, estimate: ScaleEstimate) -> pd.DataFrame:
    """Copy of b with its densities on the scale of a. The model density is left alone."""
    return b.assign(rho=b["rho"] * estimate.scale)
