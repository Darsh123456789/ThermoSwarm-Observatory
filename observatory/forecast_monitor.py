"""Anytime-valid monitoring of a growing live forecast record.

An ordinary p-value is valid for one look at a fixed record. ``monitor`` may be
run after every new observation, for ever, and acted on at any moment: the chance
that it *ever* makes a false claim is what is held at alpha.

Construction, per lead bin and reference
----------------------------------------
1. d = |our error| - |reference error| per row.
2. Overlap is removed by design. Issue times are cut into 15-day cycles counted
   from a fixed start; issues in the first 12 days form a block and those in the
   last 3 days are left out. A 72 h forecast issued at the very end of a block
   verifies before the next block starts, so two blocks share no verifying
   interval and no forecast horizon.
3. The block means x_1, x_2, ... feed a sequential t-test e-process: the
   likelihood ratio of the t statistic with a N(0, g) prior on the standardised
   mean against mean zero,
       e_n = (1 + n g)^(-1/2) * [(1 + t^2/v) / (1 + t^2/(v (1 + n g)))]^(n/2),
   with v = n - 1. For independent Gaussian block means of any unknown variance it
   is a nonnegative martingale with mean 1, so by Ville's inequality
       P(e_n >= 1/alpha for some n) <= alpha.
4. 1 / (largest e so far) is a p-value valid at all times at once. Holm's
   correction over all monitored series keeps the family-wise rate at alpha.

The guarantee is exact for independent Gaussian block means. Real block means are
only approximately so; scripts/kp_verify_calibration.py measures the error rate.
Climatology is left out by default because it fails that check: the distance from
a constant follows the solar cycle, a dependence no 15-day block removes.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .forecast_claims import ALPHA, holm
from .forecast_verify import CLIMATOLOGY_KP, LEAD_BINS, STEP_H, _prepare, _utc

BLOCK_DAYS = 12
GAP_DAYS = 3  # at least the longest horizon: lead 69 h plus the 3 h interval
CYCLE_DAYS = BLOCK_DAYS + GAP_DAYS
PRIOR_G = 0.5  # variance of the standardised block mean under the alternative
MIN_BLOCK_FILL = 0.5  # of the rows of the fullest block so far
MONITORED = ("noaa", "persistence")


def log_e_process(x) -> np.ndarray:
    """log e_n after each value of x; works along the last axis."""
    x = np.asarray(x, float)
    n = np.arange(1, x.shape[-1] + 1)
    mean = np.cumsum(x, axis=-1) / n
    ss = np.clip(np.cumsum(x * x, axis=-1) - n * mean**2, 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = n * mean**2 / ss  # t^2 / (n - 1)
        log_e = (-0.5 * np.log1p(n * PRIOR_G)
                 + n / 2 * (np.log1p(r) - np.log1p(r / (1 + n * PRIOR_G))))
    # no spread at all: the limit r -> infinity, or no evidence if the mean is 0
    limit = (n - 1) / 2 * np.log1p(n * PRIOR_G)
    log_e = np.where(np.isfinite(log_e), log_e, np.where(mean == 0, 0.0, limit))
    log_e[..., :1] = 0.0
    return log_e


def confidence_sequence(x, alpha: float = ALPHA) -> tuple[float, float] | None:
    """Interval for the mean after all of x, valid at every n simultaneously."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return None
    shrink = 1 + n * PRIOR_G
    k = (math.sqrt(shrink) / alpha) ** (2 / n)
    if k >= shrink:
        return None  # too few blocks to bound the mean at all
    half = math.sqrt((k - 1) / (1 - k / shrink) * x.var(ddof=0))
    return float(x.mean() - half), float(x.mean() + half)


def block_means(loss_diff, issue, start: pd.Timestamp, now: pd.Timestamp) -> pd.Series:
    """Mean loss difference of each finished block, indexed by cycle number.

    A block is finished once its last possible forecast has verified, so values
    never change as the record grows. Blocks with too few rows are skipped.
    """
    hours = ((pd.DatetimeIndex(issue) - start) / pd.Timedelta(hours=1)).to_numpy(float)
    cycle = np.floor(hours / (24 * CYCLE_DAYS)).astype(int)
    inside = hours - cycle * 24 * CYCLE_DAYS < 24 * BLOCK_DAYS
    finished = (cycle + 1) * pd.Timedelta(days=CYCLE_DAYS) + start <= now
    keep = inside & finished & (cycle >= 0)
    g = pd.Series(np.asarray(loss_diff, float)[keep]).groupby(cycle[keep])
    size = g.size()
    return g.mean()[size >= MIN_BLOCK_FILL * size.cummax()]


def monitor(forecasts: pd.DataFrame, kp_obs: pd.Series, *, start=None,
            references=MONITORED, climatology_kp: float = CLIMATOLOGY_KP,
            alpha: float = ALPHA) -> dict:
    """State of the live comparison, safe to recompute after every observation.

    start: first issue time of the monitored record (default: the earliest in the
        table). It fixes the block boundaries: choose it once and never move it.
    kp_obs must cover the whole record and end at the latest observation.

    Each series reports "claim": "better", "worse" or "not shown yet". A claim
    stands once made; "claimed_at" says when and "interval" where things are now.
    """
    df, counts, obs = _prepare(forecasts, kp_obs, climatology_kp)
    all_issues = _utc(forecasts["issue"], "issue")
    start = (all_issues.min() if start is None
             else _utc([start], "start")[0]) if len(all_issues) else None
    observed = obs.dropna().index
    if start is not None and len(observed) and observed.min() > start:
        raise ValueError(
            f"kp_obs starts at {observed.min()}, after the record's start {start}: "
            "finished blocks would silently disappear")
    now = observed.max() + pd.Timedelta(hours=STEP_H) if len(observed) else start
    n_cycles = 0 if start is None else max(
        0, math.floor((now - start) / pd.Timedelta(days=CYCLE_DAYS)))

    rows, log_max, signs = [], [], []
    for lo, hi in LEAD_BINS:
        g = df[df["paired"] & (df["lead"] >= lo) & (df["lead"] < hi)]
        for ref in references:
            d = (g["q50"] - g["obs"]).abs() - (g[ref] - g["obs"]).abs()
            x = (block_means(d, g["issue"], start, now) if n_cycles
                 else pd.Series(dtype=float))
            log_e = log_e_process(x) if len(x) else np.empty(0)
            steps = pd.Series(np.maximum.accumulate(log_e), index=x.index)
            # direction of the evidence at the moment it was strongest
            peak = np.maximum.accumulate(
                np.where(log_e >= steps, np.arange(len(x)), 0))
            running = pd.Series(np.sign(x.cumsum().to_numpy())[peak], index=x.index)
            log_max.append(steps.reindex(range(n_cycles)).ffill().fillna(0.0))
            signs.append(running.reindex(range(n_cycles)).ffill().fillna(0.0))
            rows.append({
                "name": f"mae {lo}-{hi}h vs {ref}", "lead_bin": f"{lo}-{hi}h",
                "reference": ref, "n_blocks": len(x),
                "mean_difference": float(x.mean()) if len(x) else None,
                "interval": (lambda ci: None if ci is None else list(ci))(
                    confidence_sequence(x, alpha)),
                "e_value": float(np.exp(min(log_e[-1], 700))) if len(x) else 1.0,
                "p_anytime": None, "p_anytime_holm": None,
                "claim": "not shown yet", "claimed_at": None})

    for cycle in range(n_cycles):  # replay the record; every claim ever made stands
        p = [math.exp(-s.iloc[cycle]) for s in log_max]
        for row, raw, adj, sign in zip(rows, p, holm(p), signs):
            row["p_anytime"], row["p_anytime_holm"] = raw, adj
            if adj <= alpha and row["claimed_at"] is None:
                row["claim"] = "better" if sign.iloc[cycle] < 0 else "worse"
                row["claimed_at"] = (
                    start + pd.Timedelta(days=CYCLE_DAYS) * (cycle + 1)).isoformat()
    return {
        "start": None if start is None else start.isoformat(),
        "now": None if start is None else now.isoformat(),
        "alpha": alpha, "family_size": len(rows), "correction": "Holm",
        "block_days": BLOCK_DAYS, "gap_days": GAP_DAYS,
        "n_finished_blocks": n_cycles,
        "next_update": None if start is None else (
            start + pd.Timedelta(days=CYCLE_DAYS) * (n_cycles + 1)).isoformat(),
        "n_paired_rows": counts["n_paired_rows"],
        "n_rows_without_observation": counts["n_dropped_no_observation"],
        "difference_sign": "ours minus reference; negative is better",
        "series": rows,
    }
