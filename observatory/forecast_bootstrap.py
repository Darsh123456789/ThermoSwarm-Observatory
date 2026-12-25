"""Confidence intervals for forecast score differences on dependent data.

Method: circular moving-block bootstrap over valid time, studentised, symmetric.

* Blocks are cut in valid time, so every forecast verifying in the same storm is
  resampled together. The record is wrapped into a circle, which centres the
  bootstrap on the estimate (Politis & Romano 1992).
* Block length is automatic: twice the Politis & White (2004) rule, as corrected
  by Patton, Politis & White (2009), on daily sums of the score's influence
  values; at least 6 days and at most a tenth of the record. Their rule minimises
  the error of a variance estimate; an interval needs longer blocks, and the
  factor two was set by simulation (scripts/kp_verify_calibration.py).
* Each replicate is studentised by its own block-based standard error, so the
  uncertainty of the standard error widens the interval (Goetze & Kuensch 1996).

A score must be a smooth function of column sums that is unchanged when every sum
is multiplied by the same number (a mean, a ratio, a contingency score, ...).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

SLOT_H = 3
SLOTS_PER_DAY = 24 // SLOT_H
MIN_BLOCK_DAYS = 6
MIN_BLOCKS = 10
BLOCK_FACTOR = 2


def gradient(f: Callable, sums: np.ndarray) -> np.ndarray:
    """Central-difference gradient of f along the last axis of ``sums``."""
    h = 1e-5 * np.max(np.abs(sums), axis=-1)
    out = np.empty_like(sums)
    for k in range(sums.shape[-1]):
        up, down = sums.copy(), sums.copy()
        up[..., k] += h
        down[..., k] -= h
        with np.errstate(divide="ignore", invalid="ignore"):
            out[..., k] = (f(up) - f(down)) / (2 * h)
    return out


def influence(f: Callable, columns: np.ndarray) -> np.ndarray:
    """Contribution of each row to f(column sums), to first order. Sums to 0."""
    return columns @ gradient(f, columns.sum(axis=0))


def politis_white(x: np.ndarray) -> float:
    """Automatic block length of the circular block bootstrap for a mean."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    run = max(5, math.ceil(math.log10(n)))
    max_lag = min(math.ceil(math.sqrt(n)) + run, n // 3)
    acov = np.array([x[k:] @ x[:n - k] for k in range(2 * max_lag + 1)
                     if k < n]) / n
    if len(acov) < 2 or acov[0] <= 0:
        return 1.0
    small = np.abs(acov / acov[0]) < 2 * math.sqrt(math.log10(n) / n)
    # last lag before a run of negligible autocorrelations
    cut = next((k for k in range(1, max_lag + 1) if small[k:k + run].all()),
               max_lag)
    width = min(2 * cut, len(acov) - 1)
    k = np.arange(-width, width + 1)
    taper = np.minimum(1.0, 2 * (1 - np.abs(k) / width))
    a = taper * acov[np.abs(k)]
    if a.sum() <= 0:
        return 1.0
    return float((2 * (np.abs(k) @ a) ** 2 / (4 / 3 * a.sum() ** 2)) ** (1 / 3)
                 * n ** (1 / 3))


class BlockBootstrap:
    """Resampler shared by all scores computed on the same rows."""

    def __init__(self, valid, n_boot: int, seed: int):
        self.n_boot, self.seed = n_boot, seed
        self.reason: str | None = None
        t = pd.DatetimeIndex(valid)
        if len(t) == 0:
            self.reason = "no rows"
            return
        self.slot = np.rint((t - t.min()) / pd.Timedelta(hours=SLOT_H)).astype(int)
        self.n_slots = int(self.slot.max()) + 1
        self.n_days = self.n_slots // SLOTS_PER_DAY
        self._starts: dict[int, np.ndarray] = {}
        if n_boot < 1:
            self.reason = "bootstrap disabled"
        elif self.n_days < MIN_BLOCKS * MIN_BLOCK_DAYS:
            self.reason = f"record shorter than {MIN_BLOCKS * MIN_BLOCK_DAYS} days"

    def _per_slot(self, columns: np.ndarray) -> np.ndarray:
        return np.column_stack([
            np.bincount(self.slot, weights=c, minlength=self.n_slots)
            for c in columns.T])

    def block_days(self, psi: np.ndarray) -> int:
        per_slot = self._per_slot(psi[:, None])[:, 0]
        daily = per_slot[:self.n_days * SLOTS_PER_DAY].reshape(
            self.n_days, SLOTS_PER_DAY).sum(axis=1)
        wanted = math.ceil(BLOCK_FACTOR * politis_white(daily))
        return min(max(wanted, MIN_BLOCK_DAYS), self.n_days // MIN_BLOCKS)

    def starts(self, length: int) -> np.ndarray:
        """Block starts, shape (n_boot, blocks); the same for equal lengths."""
        if length not in self._starts:
            rng = np.random.default_rng([self.seed, length])
            self._starts[length] = rng.integers(
                0, self.n_slots, (self.n_boot, math.ceil(self.n_slots / length)))
        return self._starts[length]

    def interval(self, columns: np.ndarray, f: Callable, level: float = 0.95) -> dict:
        """Symmetric bootstrap-t interval for f(column sums).

        Replicates in which the score is undefined count as infinitely far out,
        so they can only widen the interval; if they reach 1 - level there is no
        interval.
        """
        out = {"ci95": None, "block_days": None, "valid_replicates": None,
               "reason": self.reason}
        if self.reason:
            return out
        total = columns.sum(axis=0)
        estimate = float(f(total))
        psi = influence(f, columns)
        if not (math.isfinite(estimate) and np.isfinite(psi).all()):
            return out | {"reason": "score undefined"}
        if np.allclose(psi, 0, atol=1e-14):
            if abs(estimate) < 1e-14:  # identical forecasts
                return out | {"ci95": [0.0, 0.0], "valid_replicates": 1.0}
            return out | {"reason": "score has no sampling variation"}
        days = self.block_days(psi)
        length = days * SLOTS_PER_DAY
        per_slot = self._per_slot(columns)
        prefix = np.vstack([np.zeros(columns.shape[1]),
                            np.cumsum(np.vstack([per_slot, per_slot[:length]]), axis=0)])
        block = prefix[length:length + self.n_slots] - prefix[:self.n_slots]
        se = math.sqrt(np.sum((block @ gradient(f, total)) ** 2) / length)
        drawn = block[self.starts(length)]
        sums = drawn.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rep_se = np.sqrt(np.sum(
                np.einsum("rbk,rk->rb", drawn, gradient(f, sums)) ** 2, axis=1))
            t = np.abs((f(sums) - estimate) / rep_se)
        good = np.isfinite(t)
        out |= {"block_days": days, "valid_replicates": float(good.mean())}
        q = float(np.quantile(np.where(good, t, np.inf), level, method="higher"))
        if not math.isfinite(q):
            return out | {"reason": "score undefined in too many replicates"}
        return out | {"ci95": [estimate - q * se, estimate + q * se]}
