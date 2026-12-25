"""Headline scores, multiplicity correction and plain-language claims.

HEADLINE_SCORES is the list of comparisons that may be claimed. It is fixed here,
in version control, before the live record is scored: change it only by a commit
made before looking at the data it will be applied to.
"""

from __future__ import annotations

import numpy as np

ALPHA = 0.05
MIN_EPISODES = 10  # separate storm episodes needed before "better" is said
LEAD_BIN_NAMES = ("0-6h", "6-24h", "24-48h", "48-72h")
REFERENCES = ("noaa", "persistence", "climatology")

# (score, lead bin, reference). "mae": error of the median forecast, all rows.
# "heidke_kp5": Heidke skill of the issued storm warning at Kp >= 5; climatology
# never warns, so it is not a reference for it.
HEADLINE_SCORES = tuple(
    [("mae", b, r) for b in LEAD_BIN_NAMES for r in REFERENCES]
    + [("heidke_kp5", b, r) for b in LEAD_BIN_NAMES for r in ("noaa", "persistence")])


def headline_name(score: str, lead_bin: str, reference: str) -> str:
    return f"{score} {lead_bin} vs {reference}"


def holm(p_values) -> list[float]:
    """Holm (1979) step-down adjusted p-values, in the input order.

    None (no test possible) counts as p = 1 and stays in the family: a score that
    could not be tested must not make the others easier to claim.
    """
    p = np.array([1.0 if x is None else float(x) for x in p_values])
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    return adjusted.tolist()


def add_holm(rows: list[dict]) -> list[dict]:
    """Attach Holm-adjusted versions of both p-values to the headline rows."""
    main = holm([r["p_value"] for r in rows])
    long = holm([r["p_value_long_lag"] for r in rows])
    return [r | {"p_holm": a if r["p_value"] is not None else None,
                 "p_long_lag_holm": b if r["p_value_long_lag"] is not None else None}
            for r, a, b in zip(rows, main, long)]


def _judge(row: dict, alpha: float, min_episodes: int) -> tuple[str, list[str]]:
    failed = []
    for key, label in (("p_holm", "corrected p-value"),
                       ("p_long_lag_holm", "corrected long-lag p-value")):
        if row[key] is None:
            failed.append(f"{label} unavailable")
        elif row[key] >= alpha:
            failed.append(f"{label} {row[key]:.3g} is not below {alpha}")
    ci = row["ci95"]
    if ci is None:
        failed.append("interval unavailable")
    elif ci[0] <= 0 <= ci[1]:
        failed.append("interval includes zero")
    if failed:
        return "not shown", failed
    if (row["estimate"] > 0) != row["higher_is_better"]:
        return "worse", []
    if row["n_episodes"] < min_episodes:
        return "not shown", [f"only {row['n_episodes']} storm episodes "
                             f"(need {min_episodes})"]
    return "better", []


def claim(result: dict, *, reasons: bool = False) -> dict:
    """What may be said about each headline score of ``verify``'s result.

    "better"     both Holm-corrected p-values (overlap lag and long lag) are below
                 alpha, the 95% interval excludes zero, all in our favour, and the
                 lead bin holds at least MIN_EPISODES separate storm episodes.
    "worse"      the same three tests agree against us. Episodes are not required:
                 too few storms is a reason not to boast, not to stay silent.
    "not shown"  anything else. It does not mean "equal".

    With ``reasons`` each value is {"claim": ..., "why_not": [...]}.
    """
    head = result["headline"]
    out = {}
    for row in head["scores"]:
        verdict, why = _judge(row, head["alpha"], head["min_episodes"])
        out[row["name"]] = {"claim": verdict, "why_not": why} if reasons else verdict
    return out
