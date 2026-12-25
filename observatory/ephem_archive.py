"""Archive of NASA's daily ISS ephemerides, and how far NASA's own predictions drift.

Space-Track lists only the newest file of each NASA JSC series. ``update`` keeps every issue it sees in
store/jsc/cache/archive/, which is git-ignored: the files must never be committed or republished.

**Lead time** is counted from the issue time in the file name, the moment a user could first have it.

**Reference orbit** (``reference``): at each time, the newest issue that covers it, used for at most
REF_HOURS after that issue. An older prediction is scored only against *later* issues. The reference is
therefore NASA's own later knowledge, not an independent measurement. ``reference_quality`` measures how
much two consecutive issues disagree where one hands over to the next. That shows the prediction error
the reference has built up by the end of its use; errors common to all NASA issues stay invisible.
With one issue a day, each starting about 2.5 h before its issue time, the shortest lead time that a
later issue can score is about 0.9 days.

Differences are prediction minus reference in the reference's radial / along-track / cross-track axes.
"""
import json
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import jsc_ephem as je
from . import reboosts

ARCHIVE = je.DEFAULT_CACHE / "archive"
REPORT = je.DEFAULT_CACHE.parent / "nasa_drift.json"          # statistics only; may be committed
MAX_LEAD_D = 14.0
REF_HOURS = 24.0
STEP_MIN = 10
LEAD_EDGES = [0, 0.25, 0.5, *range(1, 15)]
RTN = ["radial", "along", "cross"]
SAME_BURN_MIN, SAME_BURN_MS = 10.0, 0.05                      # a burn "as planned": time and delta-v this close

_LINK = re.compile(r"NASAJSC_Ephemeris_(\d+)_\w+?_(\d{4}-\d\d-\d\d)UTC(\d\d:\d\d:\d\d)_(\d+)\.zip")
_FILE = re.compile(r"(\d+)_(\d{8}T\d{6})Z_(\d+)\.zip")


@dataclass(frozen=True, order=True)
class Issue:
    issued: pd.Timestamp
    revision: int
    series: int
    path: Path


# ---------------------------------------------------------------- keeping the files

def update(client=None, root=ARCHIVE, series=(je.FILE_15DAY, je.FILE_8WEEK)):
    """Download every listed issue that is not archived yet. Returns {new, known, failed, unrecognised}
    lists of names. A file is stored only if it unzips; one the parser cannot read yet is still kept."""
    client = client or je.SpaceTrackPublicFiles()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = dict(new=[], known=[], failed=[], unrecognised=[])
    for rec in client.list_files():
        link = str(rec.get("link", "")) if isinstance(rec, dict) else ""
        if not any(f"_{s}_" in link for s in series):
            continue
        m = _LINK.fullmatch(link.rsplit("/", 1)[-1])
        if not m:
            out["unrecognised"].append(link)
            continue
        stamp = pd.Timestamp(f"{m[2]}T{m[3]}")
        path = root / f"{m[1]}_{stamp:%Y%m%dT%H%M%S}Z_{m[4]}.zip"
        if path.exists():
            out["known"].append(path.name)
            continue
        try:
            raw = client.download(link)
            if raw[:4] != je.ZIP_MAGIC or not je.unzip_all(raw):
                raise je.FormatError("not a zip with files in it")
        except (je.JscEphemError, OSError) as exc:               # requests' errors are OSErrors
            out["failed"].append(f"{path.name}: {type(exc).__name__}: {str(exc)[:150]}")
            continue
        je._atomic_write(path, raw)
        out["new"].append(path.name)
    return out


def issues(root=ARCHIVE, series=je.FILE_15DAY):
    """Archived issues of one series, oldest first."""
    out = []
    for f in Path(root).glob("*.zip"):
        m = _FILE.fullmatch(f.name)
        if m and int(m[1]) == series:
            out.append(Issue(pd.Timestamp(m[2], tz="UTC"), int(m[3]), int(m[1]), f))
    return sorted(out)


@lru_cache(maxsize=None)              # about 0.5 MB per issue
def load(issue):
    """The issue as an Ephemeris in TEME."""
    return je.to_teme(je.parse_ephemeris(issue.path.read_bytes()))


@lru_cache(maxsize=None)
def burns(issue):
    """Burns contained in an issue (observatory.reboosts)."""
    d = reboosts.detect(load(issue))
    return d[d.burn.astype(bool)].reset_index(drop=True)


# ---------------------------------------------------------------- comparing issues

def difference(pred, ref):
    """RTN components (km) of pred - ref; both frames of TEME states with the same times."""
    basis = je._rtn_basis(ref[je.STATE_COLS].to_numpy(float))
    d = pred[["x", "y", "z"]].to_numpy(float) - ref[["x", "y", "z"]].to_numpy(float)
    return pd.DataFrame(np.einsum("nij,nj->ni", basis, d), columns=RTN)


def _grid(start, stop, step_min=STEP_MIN):
    return pd.Series(pd.date_range(start.ceil(f"{step_min}min"), stop.floor(f"{step_min}min"), freq=f"{step_min}min"))


def successive(iss, step_min=STEP_MIN):
    """Each issue against the next one over their whole overlap: how much one update changed the plan."""
    rows = []
    for a, b in zip(iss[:-1], iss[1:]):
        A, B = load(a), load(b)
        t = _grid(max(A.df.t.iloc[0], B.df.t.iloc[0], a.issued), min(A.df.t.iloc[-1], B.df.t.iloc[-1]), step_min)
        if not len(t):
            continue
        d = difference(je.interpolate(A, t), je.interpolate(B, t))
        rows.append(d.assign(t=t, issued=a.issued, next_issued=b.issued, lead_d=(t - a.issued) / pd.Timedelta("1D")))
    return pd.concat(rows, ignore_index=True).dropna(subset=RTN) if rows else pd.DataFrame()


def reference(iss, start, stop, step_min=STEP_MIN, hours=REF_HOURS):
    """Reference states on a regular grid: t, x..vz, ref (index into iss), ref_age_h (t minus issue time;
    negative where the file reaches back before its issue). Times no issue covers closely are left out."""
    t = _grid(start, stop, step_min)
    out = pd.DataFrame(np.nan, index=t.index, columns=je.STATE_COLS)
    ref = np.full(len(t), -1)
    for k, i in enumerate(iss):
        e = load(i)
        m = ((t >= e.df.t.iloc[0]) & (t <= min(e.df.t.iloc[-1], i.issued + pd.Timedelta(hours=hours)))).to_numpy()
        if not m.any():
            continue
        x = je.interpolate(e, t[m])[je.STATE_COLS].to_numpy()
        ok = np.isfinite(x[:, 0])
        rows = np.flatnonzero(m)[ok]
        out.loc[rows, je.STATE_COLS] = x[ok]
        ref[rows] = k
    out.insert(0, "t", t)
    out["ref"] = ref
    out = out[ref >= 0].reset_index(drop=True)
    issued = pd.DatetimeIndex([i.issued for i in iss])
    out["ref_age_h"] = (out.t - pd.Series(issued[out.ref])) / pd.Timedelta("1h")
    return out


def reference_burns(iss, ref):
    """Burns the reference orbit contains: each issue's burns that fall where that issue is the reference."""
    parts = []
    for k in np.unique(ref.ref):
        b, t = burns(iss[k]), ref.t[ref.ref == k]
        parts.append(b[(b.t >= t.iloc[0]) & (b.t <= t.iloc[-1])])
    b = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=reboosts.COLUMNS)
    return b.sort_values("t").reset_index(drop=True)


def burn_class(t, since, planned, flown):
    """For each time t: "none" (no burn since ``since`` in plan or reference), "as planned" (the same
    burns in both) or "changed" (added, dropped, moved or resized since the prediction was issued)."""
    a = planned[planned.t > since].sort_values("t")
    b = flown[flown.t > since].sort_values("t")
    na = np.searchsorted(a.t.to_numpy(), t.to_numpy(), side="right")
    nb = np.searchsorted(b.t.to_numpy(), t.to_numpy(), side="right")
    n = min(len(a), len(b))
    same = ((a.t.to_numpy()[:n] - b.t.to_numpy()[:n]) / pd.Timedelta("1min")).astype(float)
    dv = a[["dv_radial_ms", "dv_along_ms", "dv_cross_ms"]].to_numpy(float)[:n] - \
        b[["dv_radial_ms", "dv_along_ms", "dv_cross_ms"]].to_numpy(float)[:n]
    good = (np.abs(same) <= SAME_BURN_MIN) & (np.linalg.norm(dv, axis=1) <= SAME_BURN_MS)
    agree = np.r_[True, np.cumprod(good).astype(bool)]           # the first k burns all match
    return np.where((na == 0) & (nb == 0), "none",
                    np.where((na == nb) & agree[np.minimum(na, n)], "as planned", "changed"))


def drift(iss, step_min=STEP_MIN, max_lead_d=MAX_LEAD_D, hours=REF_HOURS):
    """Error of every issue against the reference from later issues: one row per issue and time."""
    if len(iss) < 2:
        return pd.DataFrame()
    ref = reference(iss, iss[0].issued, iss[-1].issued + pd.Timedelta(hours=hours), step_min, hours)
    flown, rows = reference_burns(iss, ref), []
    for k, i in enumerate(iss[:-1]):
        lead = (ref.t - i.issued) / pd.Timedelta("1D")
        R = ref[(ref.ref > k) & (lead >= 0) & (lead <= max_lead_d)].reset_index(drop=True)
        if not len(R):
            continue
        d = difference(je.interpolate(load(i), R.t), R)
        rows.append(d.assign(t=R.t, issued=i.issued, lead_d=(R.t - i.issued) / pd.Timedelta("1D"),
                             ref_age_h=R.ref_age_h, burns=burn_class(R.t, i.issued, burns(i), flown)))
    return pd.concat(rows, ignore_index=True).dropna(subset=RTN) if rows else pd.DataFrame()


def summarise(E, by=(), edges=LEAD_EDGES):
    """Statistics (km) per lead-time bin: signed median and RMS, median and 90th percentile of the size.
    ``issues`` is the number of independent-ish cases; ``n`` counts correlated samples along one orbit."""
    if not len(E):
        return []
    E = E.assign(lead_from_d=np.asarray(edges, float)[np.clip(np.digitize(E.lead_d, edges) - 1, 0, len(edges) - 2)])
    upper = dict(zip(map(float, edges[:-1]), map(float, edges[1:])))
    out = []
    for key, g in E.groupby([*by, "lead_from_d"], sort=True):
        r = dict(zip([*by, "lead_from_d"], key))
        r.update(lead_to_d=upper[r["lead_from_d"]], issues=int(g.issued.nunique()), n=int(len(g)))
        for c in RTN:
            v = g[c].to_numpy(float)
            r[c] = dict(median=round(float(np.median(v)), 4), rms=round(float(np.sqrt(np.mean(v ** 2))), 4),
                        median_abs=round(float(np.median(np.abs(v))), 4), p90_abs=round(float(np.quantile(np.abs(v), 0.9)), 4))
        d3 = np.linalg.norm(g[RTN].to_numpy(float), axis=1)
        r["distance"] = dict(median=round(float(np.median(d3)), 4), p90=round(float(np.quantile(d3, 0.9)), 4))
        out.append(r)
    return out


def reference_quality(iss, step_min=STEP_MIN, hours=REF_HOURS):
    """Disagreement (km) between the reference in use and the issue that replaces it, over the first
    hours/4 of the new issue. Handovers after a gap of more than 1.5 x hours are left out, and burns
    that the new issue changed are counted separately."""
    rows = []
    for a, b in zip(iss[:-1], iss[1:]):
        if b.issued - a.issued > pd.Timedelta(hours=1.5 * hours):
            continue
        A, B = load(a), load(b)
        t = _grid(max(b.issued, B.df.t.iloc[0]), min(b.issued + pd.Timedelta(hours=hours / 4), A.df.t.iloc[-1]), step_min)
        if not len(t):
            continue
        d = difference(je.interpolate(A, t), je.interpolate(B, t))
        rows.append(d.assign(issued=a.issued, age_h=(t - a.issued) / pd.Timedelta("1h"),
                             burns=burn_class(t, a.issued, burns(a), burns_between(a, b))))
    if not rows:
        return dict(handovers=0, note="no two consecutive issues close enough in time: reference quality unknown")
    E = pd.concat(rows, ignore_index=True).dropna(subset=RTN)
    keep = E[E.burns != "changed"]
    out = dict(handovers=int(E.issued.nunique()), handovers_with_changed_burns=int(E[E.burns == "changed"].issued.nunique()))
    if len(keep):
        d3 = np.linalg.norm(keep[RTN].to_numpy(float), axis=1)
        out.update(age_h=[round(float(keep.age_h.min()), 1), round(float(keep.age_h.max()), 1)],
                   distance_km=dict(median=round(float(np.median(d3)), 4), p90=round(float(np.quantile(d3, 0.9)), 4)),
                   **{f"{c}_km_median_abs": round(float(keep[c].abs().median()), 4) for c in RTN})
    out["note"] = ("Disagreement between consecutive NASA issues at the end of the reference window. It is the size of the "
                   "reference's own prediction error there (smaller earlier in the window). Errors shared by all NASA "
                   "issues (tracking, frame, models) are not visible: the absolute accuracy is not measured.")
    return out


def burns_between(a, b):
    """Burns between two issues as the later one lists them, or as the earlier one did where the later
    file starts after them (then they cannot be checked and count as unchanged)."""
    A, B = burns(a), burns(b)
    first = load(b).df.t.iloc[0]
    parts = [x for x in (A[A.t < first], B[B.t >= first]) if len(x)]
    return pd.concat(parts, ignore_index=True) if parts else A.iloc[:0]


def readable(iss):
    """Split issues into those the parser reads and {file name: error} for the rest."""
    good, bad = [], {}
    for i in iss:
        try:
            load(i)
            good.append(i)
        except (je.JscEphemError, ValueError) as exc:
            bad[i.path.name] = f"{type(exc).__name__}: {str(exc)[:150]}"
    return good, bad


def report(root=ARCHIVE):
    """Statistics of the 15-day series, without any states or burn times."""
    iss, bad = readable(issues(root))
    out = dict(series=je.FILE_15DAY, issues=len(iss), unreadable=len(bad), reference_hours=REF_HOURS,
               sign="prediction - reference; radial, along-track, cross-track; km")
    if iss:
        last = load(iss[-1]).df.t.diff().dt.total_seconds().round(3).value_counts()
        breaks = reboosts.detect(load(iss[-1]))
        out.update(first_issue=str(iss[0].issued), last_issue=str(iss[-1].issued),
                   file_start_minus_issue_h=round(float(np.median([(load(i).df.t.iloc[0] - i.issued) / pd.Timedelta("1h") for i in iss])), 2),
                   last_issue_steps_s={f"{k:g}": int(v) for k, v in last.items()},
                   last_issue_events={f"{e}, {'burn' if b else 'no velocity change'}": int(n)
                                      for (e, b), n in breaks.groupby(["evidence", "burn"]).size().items()})
    if len(iss) > 1:
        E, S = drift(iss), successive(iss)
        out.update(reference=reference_quality(iss), drift_all=summarise(E), drift_by_burns=summarise(E, by=("burns",)),
                   change_per_update=summarise(S))
    return out, bad


def main():
    if "update" in sys.argv[1:]:
        got = update()
        print(json.dumps({k: len(v) for k, v in got.items()}), got["failed"], got["unrecognised"])
    out, bad = report()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(out, indent=1, default=float) + "\n")
    iss, _ = readable(issues())
    if iss:                                                      # burn times stay in the ignored cache
        pd.concat([burns(i).assign(issued=i.issued) for i in iss], ignore_index=True).to_csv(je.DEFAULT_CACHE / "reboosts.csv", index=False)
    print("issues", out["issues"], "| unreadable", bad)
    return 1 if ("update" in sys.argv[1:] and (got["failed"] or got["unrecognised"])) or bad else 0


if __name__ == "__main__":
    sys.exit(main())
