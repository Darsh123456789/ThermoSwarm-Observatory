"""Storm warning lead time: how early each forecaster warned, and kept warning.

For a storm episode with onset T (start of its first 3-hour interval at or above
the threshold) an issue "warns" if it forecasts a storm in any interval starting
within TOLERANCE_H of T. Walking back from the last issue before T, the lead time
is T minus the earliest issue of the unbroken run of warnings. A forecaster whose
last issue before T does not warn has no kept warning, however early it once
warned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TOLERANCE_H = 6
MAX_ISSUE_GAP_H = 12
EPISODE_GAP_H = 24
MIN_EPISODES_SUMMARY = 5


def episode_onsets(kp_obs: pd.Series, cut: float) -> pd.DatetimeIndex:
    """First interval of each episode; episodes are more than 24 h apart.

    An episode whose previous 24 h are not fully observed has no known onset.
    """
    kp = kp_obs.sort_index()
    storm = kp.index[kp >= cut]
    if len(storm) == 0:
        return storm
    first = np.r_[True, np.diff(storm) > pd.Timedelta(hours=EPISODE_GAP_H)]
    seen = kp.dropna().index
    before = [t - pd.Timedelta(hours=h) for t in storm[first]
              for h in range(3, EPISODE_GAP_H + 1, 3)]
    known = pd.DatetimeIndex(before).isin(seen).reshape(-1, EPISODE_GAP_H // 3)
    return storm[first][known.all(axis=1)]


def _kept(issues: pd.DatetimeIndex, warns: np.ndarray, onset) -> tuple[float | None, bool]:
    """(lead time in hours or None, whether the run may have started earlier)."""
    if not warns[-1]:
        return None, False
    gap = pd.Timedelta(hours=MAX_ISSUE_GAP_H)
    i = len(warns) - 1
    while i > 0 and warns[i - 1] and issues[i] - issues[i - 1] <= gap:
        i -= 1
    censored = i == 0 or issues[i] - issues[i - 1] > gap
    return float((onset - issues[i]) / pd.Timedelta(hours=1)), bool(censored)


def storm_lead_times(rows: pd.DataFrame, kp_obs: pd.Series, warnings: dict,
                     cut: float) -> dict:
    """Lead time per episode and forecaster, on identical rows.

    rows: issue, valid (UTC), one row per forecast that every forecaster made.
    warnings: forecaster name -> boolean array aligned with ``rows``.
    """
    onsets = episode_onsets(kp_obs, cut)
    if len(rows) == 0:
        onsets = onsets[:0]
    onsets = onsets[(onsets > rows["issue"].min()) & (onsets <= rows["valid"].max())]
    table = rows[["issue", "valid"]].reset_index(drop=True).assign(
        **{k: np.asarray(v, bool) for k, v in warnings.items()})
    table = table.sort_values("valid", kind="stable").reset_index(drop=True)
    valid = pd.DatetimeIndex(table["valid"])
    tol, gap = pd.Timedelta(hours=TOLERANCE_H), pd.Timedelta(hours=MAX_ISSUE_GAP_H)
    names = list(warnings)
    episodes, skipped = [], 0
    for onset in onsets:
        near = table.iloc[valid.searchsorted(onset - tol):
                          valid.searchsorted(onset + tol, side="right")]
        near = near[(near["issue"] < onset) & (near["valid"] >= near["issue"])]
        by_issue = near.groupby("issue")[names].any()
        if len(by_issue) == 0 or onset - by_issue.index[-1] > gap:
            skipped += 1  # nobody was forecasting just before this storm
            continue
        row = {"onset": onset.isoformat(),
               "first_issue_h": float((onset - by_issue.index[0])
                                      / pd.Timedelta(hours=1)),
               "lead_h": {}, "at_least": {}}
        for k in names:
            row["lead_h"][k], row["at_least"][k] = _kept(
                pd.DatetimeIndex(by_issue.index), by_issue[k].to_numpy(), onset)
        episodes.append(row)

    enough = len(episodes) >= MIN_EPISODES_SUMMARY
    summary = {}
    for k in names:
        lead = [e["lead_h"][k] for e in episodes]
        got = [x for x in lead if x is not None]
        ours = [e["lead_h"][names[0]] or 0.0 for e in episodes]
        diff = np.array(ours) - np.array([x or 0.0 for x in lead])
        summary[k] = {
            "n_warned": len(got),
            "fraction_warned": len(got) / len(lead) if enough else None,
            "median_lead_h_when_warned": (
                float(np.median(got)) if len(got) >= MIN_EPISODES_SUMMARY else None),
            "mean_lead_h_missed_as_0": (
                float(np.mean([x or 0.0 for x in lead])) if enough else None),
            f"{names[0]}_earlier": int(np.sum(diff > 0)),
            f"{names[0]}_later": int(np.sum(diff < 0)),
            "same": int(np.sum(diff == 0)),
        }
    return {"threshold": cut, "tolerance_h": TOLERANCE_H,
            "n_episodes": len(episodes), "n_episodes_without_forecasts": skipped,
            "summary": summary, "episodes": episodes}
