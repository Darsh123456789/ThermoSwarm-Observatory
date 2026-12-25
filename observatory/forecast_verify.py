"""Forecast verification for the ThermoSwarm geomagnetic Kp forecaster.

Entry point: ``verify(forecasts, kp_obs) -> dict`` (strict-JSON serialisable).

Conventions
-----------
* Errors are forecast minus observation; differences are ours minus reference.
* Our point forecast is q50.
* References: NOAA's issued forecast, persistence (the last complete Kp interval
  before the issue time) and climatology (one constant Kp).
* Comparisons use only rows where every forecaster and the observation exist. Our
  own probabilistic scores use every row of ours with an observation.
* One storm interval forecast from several issue times is one event, not many:
  the ``MIN_EVENTS`` gate counts distinct observed 3-hour storm intervals.
* A score that is undefined or rests on too few events is None, never a number.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .forecast_bootstrap import BlockBootstrap, influence
from .forecast_claims import (ALPHA, HEADLINE_SCORES, MIN_EPISODES, REFERENCES,
                              add_holm, headline_name)
from .forecast_leadtime import storm_lead_times

LEAD_BINS = ((0, 6), (6, 24), (24, 48), (48, 72))  # hours, [lo, hi)
QUANTILES = (0.1, 0.5, 0.9)
# Three-node interpolatory quadrature on [0, 1] at tau = 0.1, 0.5, 0.9; exact
# for cubics in tau. Used for CRPS = 2 * integral of pinball loss over tau.
CRPS_WEIGHTS = (25 / 96, 46 / 96, 25 / 96)
STORM_THRESHOLDS = (5, 6, 7)
MIN_EVENTS = 5
STEP_H = 3
CLIMATOLOGY_KP = 4 / 3  # median observed Kp 2010-2021, before NOAA's archive starts
PERSISTENCE_MAX_AGE = 3  # intervals: carry the last known Kp at most 6 h further
MIN_DM_ISSUES = 10
PERSISTENCE_H = 72  # extra lag in the DM sensitivity check
EPISODE_GAP_H = 24  # quiet gap that separates two storm episodes
EPS = 1e-6  # absorbs float noise in Kp thirds, e.g. 4.9999999

REQUIRED = ("issue", "valid", "lead", "q10", "q50", "q90", "p_storm",
            "storm_warning", "noaa_kp")
EVENT_SCORES = ("hit_rate", "false_alarm_ratio", "heidke", "peirce",
                "equitable_threat")
HIGHER_IS_BETTER = {"hit_rate", "heidke", "peirce", "equitable_threat"}


# --------------------------------------------------------------------------
# Elementary scores
# --------------------------------------------------------------------------

def pinball_loss(obs, forecast, tau: float) -> np.ndarray:
    """Quantile (pinball) loss per row."""
    u = np.asarray(obs, float) - np.asarray(forecast, float)
    return np.maximum(tau * u, (tau - 1.0) * u)


def crps_from_quantiles(obs, q10, q50, q90) -> np.ndarray:
    """Approximate CRPS per row from three quantiles (see CRPS_WEIGHTS)."""
    return 2.0 * sum(
        w * pinball_loss(obs, q, tau)
        for w, q, tau in zip(CRPS_WEIGHTS, (q10, q50, q90), QUANTILES)
    )


def pit_histogram(obs, q10, q50, q90) -> dict:
    """Four-bin PIT histogram: below q10, q10-q50, q50-q90, above q90.

    An observation equal to one or more quantiles has a PIT that is an interval,
    so its unit mass is spread uniformly over that interval (the non-randomised
    PIT of Czado et al. 2009). Counts can therefore be fractional.
    """
    y = np.asarray(obs, float)
    q = np.column_stack([q10, q50, q90]).astype(float)
    edges = np.array([0.0, *QUANTILES, 1.0])
    below = (q < y[:, None] - EPS).sum(axis=1)
    not_above = (q <= y[:, None] + EPS).sum(axis=1)
    lo, hi = edges[below], edges[not_above + 1]
    counts = [
        float((np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0, None)
               / (hi - lo)).sum())
        for a, b in zip(edges[:-1], edges[1:])
    ]
    n = len(y)
    expected = np.diff(edges)
    return {
        "bin_edges": edges.tolist(),
        "counts": counts,
        "observed_fraction": [c / n for c in counts] if n else None,
        "expected_fraction": expected.tolist(),
        "relative_density": (
            [c / n / e for c, e in zip(counts, expected)] if n else None
        ),
    }


def contingency_scores(a, b, c, d) -> dict[str, np.ndarray]:
    """Scores from hits a, false alarms b, misses c, correct negatives d.

    Accepts scalars or arrays; undefined entries are NaN.
    """
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d))
    n = a + b + c + d
    with np.errstate(divide="ignore", invalid="ignore"):
        pod = a / (a + c)
        a_random = (a + b) * (a + c) / n
        out = {
            "hit_rate": pod,
            "false_alarm_ratio": b / (a + b),
            "heidke": 2 * (a * d - b * c)
            / ((a + c) * (c + d) + (a + b) * (b + d)),
            "peirce": pod - b / (b + d),
            "equitable_threat": (a - a_random) / (a + b + c - a_random),
        }
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in out.items()}


def brier_score(p, event) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(event, float)) ** 2))


def roc_auc(p, event) -> float | None:
    """AUC as the Mann-Whitney probability, ties counted one half."""
    p, event = np.asarray(p, float), np.asarray(event, bool)
    n1, n0 = int(event.sum()), int((~event).sum())
    if n1 == 0 or n0 == 0:
        return None
    rank_sum = stats.rankdata(p)[event].sum()
    return float((rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_curve(p, event) -> list[dict] | None:
    """ROC points for the rule "warn if p >= threshold".

    Points interior to a straight segment are dropped; the curve is unchanged.
    The first point has threshold None (never warn).
    """
    p, event = np.asarray(p, float), np.asarray(event, bool)
    n1, n0 = int(event.sum()), int((~event).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(-p, kind="stable")
    ps, ev = p[order], event[order]
    last = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
    tp = np.r_[0, np.cumsum(ev)[last]]
    fp = np.r_[0, np.cumsum(~ev)[last]]
    thr = [None, *ps[last].tolist()]
    keep = np.ones(len(tp), bool)
    keep[1:-1] = (np.diff(tp)[:-1] * np.diff(fp)[1:]
                  != np.diff(tp)[1:] * np.diff(fp)[:-1])
    return [
        {"threshold": thr[i], "false_alarm_rate": float(fp[i] / n0),
         "hit_rate": float(tp[i] / n1)}
        for i in np.flatnonzero(keep)
    ]


def reliability_table(p, event, n_bins: int = 10,
                      show_frequency: bool = True) -> list[dict]:
    """Equal-width bins [lo, hi), the last closed. Counts are always given."""
    p, event = np.asarray(p, float), np.asarray(event, bool)
    idx = np.minimum((p * n_bins + 1e-9).astype(int), n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = idx == k
        n = int(m.sum())
        rows.append({
            "p_low": k / n_bins,
            "p_high": (k + 1) / n_bins,
            "n": n,
            "n_events": int(event[m].sum()),
            "mean_forecast": float(p[m].mean()) if n else None,
            "observed_frequency": (
                float(event[m].mean()) if n and show_frequency else None
            ),
        })
    return rows


# --------------------------------------------------------------------------
# Significance
# --------------------------------------------------------------------------

def _hac_t(z: np.ndarray, times: np.ndarray, step: float, lag: int, h: int,
           mean: float) -> tuple[float, float, float, float] | None:
    """(statistic, p-value, HLN factor, df) for one Newey-West lag, or None."""
    n = len(z)
    if n < 2 * (lag + 1):
        return None
    lrv = float(z @ z)
    for k in range(1, n):
        w = 1.0 - (times[k:] - times[:-k]) / ((lag + 1) * step)
        if w.max() <= 1e-12:
            break
        lrv += 2.0 * float(np.sum(np.clip(w, 0, None) * z[k:] * z[:-k]))
    lrv /= n
    if lrv <= 1e-15:
        return None
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = hln * mean / math.sqrt(lrv / n)
    df = min(n - 1.0, 1.5 * n / (lag + 1))
    return stat, float(2 * stats.t.sf(abs(stat), df)), hln, df


def dm_test(loss_diff, issue, horizon_h: float) -> dict:
    """Diebold-Mariano test of zero mean loss difference (two-sided).

    ``loss_diff`` is loss(ours) - loss(reference) per row and ``issue`` its issue
    time; see ``difference_test``.
    """
    d = np.asarray(loss_diff, float)
    mean = float(d.mean()) if len(d) else None
    out = difference_test(mean, (d - mean) / len(d) if len(d) else d, issue, horizon_h)
    return {"mean_loss_difference": out.pop("difference")} | out


def difference_test(estimate: float | None, psi, issue, horizon_h: float) -> dict:
    """HAC t-test that a score difference is zero (two-sided).

    ``psi`` is each row's influence on the difference (summing to zero); for the
    MAE difference that is (d - mean d)/N and this is the Diebold-Mariano test.
    Rows are clustered by issue, z_t = T * sum of psi over the rows of issue t,
    so same-issue correlation is absorbed.

    Forecasts reaching ``horizon_h`` hours ahead, issued every s hours, overlap
    for h = ceil(horizon_h / s) consecutive issues, making the optimal-forecast
    error MA(h-1). The Newey-West truncation lag is L = 3(h-1): Bartlett weights
    at L = h-1 would shrink the very autocovariances the overlap creates and
    leave the test clearly oversized. Weights are functions of elapsed time, so
    missing issues do not pull distant ones together.

    The Harvey-Leybourne-Newbold factor is applied. The reference is Student t
    with min(T-1, 1.5 T/(L+1)) degrees of freedom: their T-1 when nothing
    overlaps, otherwise the equivalent degrees of freedom of the Bartlett
    estimate, since a long lag leaves few independent pieces of information.

    ``p_value`` assumes dependence ends with the overlap. Kp errors can persist
    for days beyond it, so ``p_value_long_lag`` repeats the test with the lag
    extended by PERSISTENCE_H. If the two disagree, trust the larger.
    """
    psi = np.asarray(psi, float)
    out: dict[str, Any] = {
        "difference": estimate,
        "statistic": None, "p_value": None, "n_rows": len(psi), "n_issues": 0,
        "issue_step_h": None, "overlap_h_steps": None, "hac_lag": None,
        "hln_factor": None, "df": None,
        "long_lag": None, "p_value_long_lag": None, "reason": None,
    }
    if len(psi) == 0:
        return out | {"reason": "no paired rows"}
    if estimate is None or not np.isfinite(psi).all():
        return out | {"reason": "score unavailable (too few events or undefined)"}
    t_h = _hours(pd.DatetimeIndex(issue))
    times, cluster = np.unique(t_h, return_inverse=True)
    n_t = len(times)
    out["n_issues"] = n_t
    if n_t < MIN_DM_ISSUES:
        return out | {"reason": f"fewer than {MIN_DM_ISSUES} issue times"}
    step = float(np.median(np.diff(times)))
    h = max(1, math.ceil(horizon_h / step - 1e-9))
    lag = 3 * (h - 1)
    out |= {"issue_step_h": step, "overlap_h_steps": h, "hac_lag": lag}
    if abs(estimate) < 1e-12 and np.allclose(psi * len(psi), 0.0, atol=1e-12):
        return out | {"reason": "forecasts have identical losses"}
    z = np.bincount(cluster, weights=psi) * n_t
    main = _hac_t(z, times, step, lag, h, estimate)
    if main is None:
        return out | {"reason": "record too short for the overlap lag, "
                                "or zero variance"}
    long_lag = lag + math.ceil(PERSISTENCE_H / step)
    robust = _hac_t(z, times, step, long_lag, h, estimate)
    return out | {
        "statistic": main[0], "p_value": main[1], "hln_factor": main[2],
        "df": main[3], "long_lag": long_lag,
        "p_value_long_lag": robust[1] if robust else None,
    }


def _interval(estimate: float | None, boot: dict | None, higher_is_better: bool,
              other: str) -> dict:
    """Difference (ours minus other), its 95% CI, and whom the CI favours."""
    out = {"estimate": estimate, "ci95": None, "excludes_zero": None,
           "favours": None, "higher_is_better": higher_is_better,
           "block_days": None, "valid_replicates": None, "reason": None}
    if estimate is None:
        return out | {"reason": "score unavailable (too few events or undefined)"}
    out |= boot
    if out["ci95"] is None:
        return out
    lo, hi = out["ci95"]
    sig = lo > 0 or hi < 0
    favours = None
    if sig:
        favours = "ours" if (lo > 0) == higher_is_better else other
    return out | {"excludes_zero": sig, "favours": favours}


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def _hours(t: pd.DatetimeIndex) -> np.ndarray:
    return ((t - pd.Timestamp(0, tz=t.tz)) / pd.Timedelta(hours=1)).to_numpy(float)


def _utc(values, name: str) -> pd.DatetimeIndex:
    """UTC timestamps; naive input is taken as UTC."""
    t = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
    if t.hasnans:
        raise ValueError(f"{name} contains missing timestamps")
    return t


def _check_range(x: np.ndarray, lo: float, hi: float, name: str) -> None:
    bad = np.isfinite(x) & ((x < lo - EPS) | (x > hi + EPS)) | np.isinf(x)
    if bad.any():
        raise ValueError(f"{name} has {int(bad.sum())} values outside "
                         f"[{lo}, {hi}] (missing values must be NaN)")


def _persistence(issue: pd.Series, obs: pd.Series) -> np.ndarray:
    """Last observed Kp of an interval that had ended by the issue time."""
    last = pd.DatetimeIndex(issue).floor("3h") - pd.Timedelta(hours=STEP_H)
    out = np.full(len(issue), np.nan)
    for k in range(PERSISTENCE_MAX_AGE):
        older = obs.reindex(last - pd.Timedelta(hours=STEP_H * k)).to_numpy()
        out = np.where(np.isnan(out), older, out)
    return out


def _prepare(forecasts: pd.DataFrame, kp_obs: pd.Series,
             climatology_kp: float) -> tuple[pd.DataFrame, dict, pd.Series]:
    """Validate the inputs; attach observation and references to each row.

    Column ``paired`` marks the rows on which every forecaster is available.
    """
    if not 0 <= climatology_kp <= 9:
        raise ValueError("climatology_kp must lie in [0, 9]")
    missing = [c for c in REQUIRED if c not in forecasts.columns]
    if missing:
        raise ValueError(f"forecasts is missing columns {missing}")

    obs_t = _utc(kp_obs.index, "kp_obs index")
    if obs_t.has_duplicates:
        raise ValueError("kp_obs has duplicate times")
    obs_v = kp_obs.to_numpy(dtype=float, na_value=np.nan)
    _check_range(obs_v, 0, 9, "kp_obs")
    obs = pd.Series(obs_v, index=obs_t).sort_index()

    df = pd.DataFrame({
        c: forecasts[c].to_numpy(dtype=float, na_value=np.nan)
        for c in ("lead", "q10", "q50", "q90", "p_storm", "noaa_kp")})
    df["issue"] = _utc(forecasts["issue"], "issue")
    df["valid"] = _utc(forecasts["valid"], "valid")
    for name, t in (("kp_obs index", obs_t), ("valid", pd.DatetimeIndex(df["valid"]))):
        if np.any(np.abs(np.mod(_hours(t) + 1.5, STEP_H) - 1.5) > 1e-6):
            raise ValueError(f"{name} is not on the 3-hour UTC grid")
    if df.duplicated(["issue", "valid"]).any():
        raise ValueError("forecasts has duplicate (issue, valid) rows")
    if df["lead"].isna().any():
        raise ValueError("lead contains missing values")
    actual = (df["valid"] - df["issue"]) / pd.Timedelta(hours=1)
    if ((actual - df["lead"]).abs() > STEP_H + 1e-6).any():
        raise ValueError("lead disagrees with valid - issue by more than 3 h")
    _check_range(df["noaa_kp"].to_numpy(), 0, 9, "noaa_kp")
    _check_range(df["p_storm"].to_numpy(), 0, 1, "p_storm")
    if ((df["q10"] > df["q50"] + EPS) | (df["q50"] > df["q90"] + EPS)).any():
        raise ValueError("quantiles cross (need q10 <= q50 <= q90)")
    warn = forecasts["storm_warning"]
    if warn.isna().any() or not warn.isin([True, False]).all():
        raise ValueError("storm_warning must be boolean with no missing values")
    df["storm_warning"] = warn.to_numpy(dtype=bool)

    df["obs"] = obs.reindex(pd.DatetimeIndex(df["valid"])).to_numpy()
    df["noaa"] = df["noaa_kp"]
    df["persistence"] = _persistence(df["issue"], obs)
    df["climatology"] = float(climatology_kp)
    df["paired"] = df[list(REFERENCES)].notna().all(axis=1)
    in_range = df["lead"].between(LEAD_BINS[0][0], LEAD_BINS[-1][1], inclusive="left")
    has_obs = df["obs"].notna()
    has_q = df[["q10", "q50", "q90"]].notna().all(axis=1)
    counts = {
        "n_forecast_rows": len(df),
        "n_dropped_lead_out_of_range": int((~in_range).sum()),
        "n_dropped_no_observation": int((in_range & ~has_obs).sum()),
        "n_dropped_missing_quantile": int((in_range & has_obs & ~has_q).sum()),
    }
    df = df[in_range & has_obs & has_q].sort_values(["issue", "valid"])
    counts["n_scored_rows"] = len(df)
    counts["n_unpaired_no_noaa"] = int(df["noaa"].isna().sum())
    counts["n_unpaired_no_persistence"] = int(
        (df["noaa"].notna() & df["persistence"].isna()).sum())
    counts["n_paired_rows"] = int(df["paired"].sum())
    return df.reset_index(drop=True), counts, obs


def _event_counts(valid: pd.Series, event: np.ndarray) -> dict:
    """Row, distinct-interval and episode counts of observed events."""
    t = np.unique(_hours(pd.DatetimeIndex(valid[event])))
    return {
        "n_rows": int(np.sum(event)),
        "n_intervals": len(t),
        "n_episodes": int(len(t) > 0) + int(np.sum(np.diff(t) > EPISODE_GAP_H)),
    }


def _num(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


# --------------------------------------------------------------------------
# Per-bin sections
# --------------------------------------------------------------------------

def _point_from_sums(s: np.ndarray) -> dict[str, np.ndarray]:
    """Columns: n, |e|, e^2, e, storm, storm*|e|."""
    n, ae, se, e, ns, sae = s.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"mae": ae / n, "rmse": np.sqrt(se / n), "bias": e / n,
                "mae_storm": sae / ns}


def _point_columns(err: np.ndarray, storm: np.ndarray) -> np.ndarray:
    a = np.abs(err)
    return np.column_stack([np.ones_like(err), a, err**2, err, storm, storm * a])


def _table_columns(warn: np.ndarray, event: np.ndarray) -> np.ndarray:
    return np.column_stack([warn & event, warn & ~event, ~warn & event,
                            ~warn & ~event]).astype(float)


def _paired_section(g: pd.DataFrame, name: str, hi: int, margin: float,
                    n_boot: int, seed: int) -> tuple[dict, dict]:
    """Everything that compares ours with the references, on identical rows.

    Returns the report and, for the headline scores, {(score, reference): row}.
    """
    obs = g["obs"].to_numpy()
    fc = {"ours": g["q50"].to_numpy()} | {r: g[r].to_numpy() for r in REFERENCES}
    err = {k: v - obs for k, v in fc.items()}
    boot = BlockBootstrap(g["valid"], n_boot, seed)
    diffs: dict[str, dict] = {r: {} for r in REFERENCES}

    def compare(prefix, ref, ours, other, score_fn, keys, allowed):
        columns, k = np.hstack([ours, other]), ours.shape[1]
        for key in keys:
            def f(s, key=key):
                return score_fn(s[..., :k])[key] - score_fn(s[..., k:])[key]
            est = _num(f(columns.sum(axis=0))) if allowed(key) else None
            diffs[ref][prefix + key] = _interval(
                est, None if est is None else boot.interval(columns, f),
                key in HIGHER_IS_BETTER, ref)

    def values(columns, score_fn, allowed):
        return {k: _num(v) if allowed(k) else None
                for k, v in score_fn(columns.sum(axis=0)).items()}

    # Point scores
    storm = obs >= STORM_THRESHOLDS[0] - margin - EPS
    storm_n = _event_counts(g["valid"], storm)
    enough = storm_n["n_intervals"] >= MIN_EVENTS

    def point_scores(s):
        out = _point_from_sums(s)
        return out | {"abs_bias": np.abs(out["bias"])}

    def point_ok(key):
        return enough or key != "mae_storm"

    cols = {k: _point_columns(e, storm) for k, e in err.items()}
    point = {"n_rows": len(g), "storm_events": storm_n} | {
        k: values(c, _point_from_sums, point_ok) for k, c in cols.items()}
    for r in REFERENCES:
        compare("", r, cols["ours"], cols[r], point_scores,
                ("mae", "rmse", "abs_bias", "mae_storm"), point_ok)

    # Categorical storm scores. Climatology never warns, so it has none.
    def table_scores(s):
        return contingency_scores(*np.moveaxis(s, -1, 0))

    events, warning_columns = {}, {}
    for thr in STORM_THRESHOLDS:
        cut = thr - margin - EPS
        event = obs >= cut
        n_ev = _event_counts(g["valid"], event)
        ok = n_ev["n_intervals"] >= MIN_EVENTS
        rules = {"ours_q50": fc["ours"] >= cut}
        if thr == STORM_THRESHOLDS[0]:
            rules["ours_storm_warning"] = g["storm_warning"].to_numpy()
        rules |= {r: fc[r] >= cut for r in ("noaa", "persistence")}
        columns = {k: _table_columns(w, event) for k, w in rules.items()}
        if thr == STORM_THRESHOLDS[0]:
            warning_columns, warnings_ok = columns, ok
        events[str(thr)] = {"n_rows": len(g), "events": n_ev} | {
            k: {"table": dict(zip(("hits", "false_alarms", "misses",
                                   "correct_negatives"),
                                  (int(x) for x in c.sum(axis=0)))),
                "n_events": n_ev["n_intervals"],
                **values(c, table_scores, lambda _: ok)}
            for k, c in columns.items()}
        for rule in rules:
            if rule.startswith("ours"):
                for r in ("noaa", "persistence"):
                    compare(f"kp{thr}_{rule}_", r, columns[rule], columns[r],
                            table_scores, EVENT_SCORES, lambda _: ok)

    dm = {r: dm_test(np.abs(err["ours"]) - np.abs(err[r]), g["issue"], hi)
          for r in REFERENCES}

    # Headline rows: one test and one interval each
    def headline(score, ref):
        if score == "mae":
            test, key = dm[ref], "mae"
        else:
            key = "kp5_ours_storm_warning_heidke"
            est, psi = None, np.full(len(g), np.nan)
            if warnings_ok:
                both = np.hstack([warning_columns["ours_storm_warning"],
                                  warning_columns[ref]])

                def f(s):
                    return (table_scores(s[..., :4])["heidke"]
                            - table_scores(s[..., 4:])["heidke"])
                est, psi = _num(f(both.sum(axis=0))), influence(f, both)
            test = difference_test(est, psi, g["issue"], hi)
        d = diffs[ref][key]
        return {
            "name": headline_name(score, name, ref), "score": score,
            "lead_bin": name, "reference": ref, "estimate": d["estimate"],
            "higher_is_better": d["higher_is_better"], "ci95": d["ci95"],
            "p_value": test["p_value"], "p_value_long_lag": test["p_value_long_lag"],
            "n_issues": test["n_issues"], "n_episodes": storm_n["n_episodes"],
            "reason": test["reason"] or d["reason"]}

    heads = {(score, r): headline(score, r)
             for score, refs in (("mae", REFERENCES),
                                 ("heidke_kp5", ("noaa", "persistence")))
             for r in refs}
    return {
        "point": point,
        "storm_events": events,
        "significance": {
            "diebold_mariano": dm,
            "bootstrap": {"n_boot": n_boot,
                          **{f"ours_minus_{r}": diffs[r] for r in REFERENCES}},
        },
    }, heads


def _probabilistic_section(g: pd.DataFrame) -> dict:
    y = g["obs"].to_numpy()
    q = [g[c].to_numpy() for c in ("q10", "q50", "q90")]
    n = len(g)
    if n == 0:
        return {"n_rows": 0, "pinball": None, "crps_approx": None,
                "interval_80": None, "pit": None}
    return {
        "n_rows": n,
        "pinball": {name: float(pinball_loss(y, f, tau).mean())
                    for name, f, tau in zip(("q10", "q50", "q90"), q, QUANTILES)},
        "crps_approx": float(crps_from_quantiles(y, *q).mean()),
        "interval_80": {
            "nominal": 0.8,
            "coverage": float(np.mean((y >= q[0] - EPS) & (y <= q[2] + EPS))),
            "fraction_below_q10": float(np.mean(y < q[0] - EPS)),
            "fraction_above_q90": float(np.mean(y > q[2] + EPS)),
            "mean_width": float(np.mean(q[2] - q[0])),
        },
        "pit": pit_histogram(y, *q),
    }


def _p_storm_section(g: pd.DataFrame, margin: float, climatology: float | None,
                     n_boot: int, seed: int) -> dict:
    p = g["p_storm"].to_numpy()
    event = g["obs"].to_numpy() >= STORM_THRESHOLDS[0] - margin - EPS
    n_ev = _event_counts(g["valid"], event)
    ok = n_ev["n_intervals"] >= MIN_EVENTS and not event.all()
    out: dict[str, Any] = {
        "n_rows": len(g), "events": n_ev,
        "climatology": None, "brier": None, "brier_climatology": None,
        "brier_skill": None, "brier_minus_climatology": None,
        "reliability": reliability_table(p, event, show_frequency=ok),
        "auc": None, "roc": None,
    }
    if ok:
        c = 0.0 if climatology is None else climatology
        cols = np.column_stack([np.ones(len(g)), (p - event) ** 2, event,
                                (c - event) ** 2]).astype(float)

        def scores(s):
            n, sq, ev, clim_sq = np.moveaxis(s, -1, 0)
            ref = ev / n * (1 - ev / n) if climatology is None else clim_sq / n
            return sq / n, ref

        def difference(s):
            bs, ref = scores(s)
            return bs - ref

        bs, ref = (float(x) for x in scores(cols.sum(axis=0)))
        boot = BlockBootstrap(g["valid"], n_boot, seed)
        out |= {
            "climatology": float(event.mean()) if climatology is None else c,
            "brier": bs, "brier_climatology": ref,
            "brier_skill": 1 - bs / ref if ref > 0 else None,
            "brier_minus_climatology": _interval(
                bs - ref, boot.interval(cols, difference), False, "climatology"),
            "auc": roc_auc(p, event), "roc": roc_curve(p, event),
        }
    return out


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def verify(forecasts: pd.DataFrame, kp_obs: pd.Series, *,
           climatology: float | None = None, climatology_kp: float = CLIMATOLOGY_KP,
           threshold_margin: float = 0.0, headline=HEADLINE_SCORES,
           n_boot: int = 2000, seed: int = 20260101) -> dict:
    """Verify Kp forecasts against observations, per lead bin.

    climatology: reference P(storm) for the Brier skill score. Default: the
        observed base rate of the same rows (sample climatology).
    climatology_kp: the constant Kp of the climatology reference.
    threshold_margin: subtracted from every storm threshold, for forecasts and
        observations alike. 0 is the literal Kp >= 5, 6, 7; 0.34 makes 4.67,
        5.67, 6.67 count, as in NOAA's G1, G2, G3 labels.
    headline: (score, lead bin, reference) triples to correct together and judge
        with ``forecast_claims.claim``. Fix them before seeing the data.
    n_boot, seed: bootstrap replicates (0 disables) and random seed.
    """
    if climatology is not None and not 0 <= climatology <= 1:
        raise ValueError("climatology must lie in [0, 1]")
    if not 0 <= threshold_margin < 1:
        raise ValueError("threshold_margin must lie in [0, 1)")
    df, counts, obs = _prepare(forecasts, kp_obs, climatology_kp)
    bins, heads = {}, {}
    for i, (lo, hi) in enumerate(LEAD_BINS):
        g = df[(df["lead"] >= lo) & (df["lead"] < hi)]
        paired = g[g["paired"]]
        prob = g[g["p_storm"].notna()]
        name = f"{lo}-{hi}h"
        compared, rows = _paired_section(paired, name, hi, threshold_margin,
                                         n_boot, seed + i)
        heads |= {(score, name, ref): row for (score, ref), row in rows.items()}
        bins[name] = {
            "lead_h": [lo, hi],
            "n_rows": len(g),
            "n_paired_rows": len(paired),
            **compared,
            "probabilistic": _probabilistic_section(g),
            "p_storm": _p_storm_section(prob, threshold_margin, climatology,
                                        n_boot, seed + i),
        }
    unknown = [h for h in headline if tuple(h) not in heads]
    if unknown or len(set(map(tuple, headline))) != len(headline):
        raise ValueError(f"headline has unknown or repeated scores {unknown}")
    paired = df[df["paired"]]
    cut = STORM_THRESHOLDS[0] - threshold_margin - EPS
    lead_time = storm_lead_times(paired, obs, {
        "ours_storm_warning": paired["storm_warning"],
        "ours_q50": paired["q50"] >= cut,
        "noaa": paired["noaa"] >= cut,
        "persistence": paired["persistence"] >= cut}, cut)
    return {
        "meta": {
            **counts,
            "difference_sign": "ours minus reference",
            "references": {"noaa": "noaa_kp column",
                           "persistence": "last complete Kp interval before issue",
                           "climatology": climatology_kp},
            "min_events": MIN_EVENTS,
            "event_unit": "distinct observed 3-hour intervals",
            "storm_thresholds": [t - threshold_margin for t in STORM_THRESHOLDS],
            "crps_method": "2 * interpolatory quadrature of pinball loss at "
                           "tau 0.1, 0.5, 0.9 (weights 25/96, 46/96, 25/96)",
            "climatology_source": ("sample base rate per lead bin"
                                   if climatology is None else "supplied"),
            "seed": seed,
        },
        "headline": {
            "alpha": ALPHA, "min_episodes": MIN_EPISODES,
            "correction": "Holm", "family_size": len(headline),
            "is_default_list": tuple(map(tuple, headline)) == HEADLINE_SCORES,
            "scores": add_holm([heads[tuple(h)] for h in headline]),
        },
        "storm_lead_time": lead_time,
        "lead_bins": bins,
    }
