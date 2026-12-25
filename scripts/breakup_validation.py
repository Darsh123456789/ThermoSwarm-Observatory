"""Does the predicted fragment cloud match the fragments that were catalogued later?

For every documented break-up in data/breakup_events.csv:
1. the parent's last element set before the event is propagated to the event time (SGP4, TEME);
2. N_CLOUDS Monte-Carlo clouds are drawn from the NASA standard break-up model (observatory/breakup.py);
3. every cloud is propagated (SGP4) to the epoch of each catalogued fragment's first element set;
4. each fragment is scored in (period, apogee, perigee, inclination, drift-corrected RAAN) against the
   simulated fragments that are still in orbit at that epoch.

Scores per fragment
  maha      Mahalanobis distance to the pooled cloud (mean and covariance at that epoch)
  inside95  maha <= the 95th percentile of the cloud members' own distances (an empirical envelope: the
            cloud is not Gaussian, so a chi-square limit would be wrong)
  covered   distance to the nearest simulated fragment is no larger than 95% of the simulated fragments
            have to their own nearest neighbour (stricter: sees holes inside the ellipsoid)
  nlpd      negative log density of the Gaussian with that mean and covariance. A wider cloud always
            contains more fragments, so variants must be ranked on this (or on the KS distance), not on
            coverage.
Compared variants: the model as it is (sbm), delta-v x 0.5, delta-v x 2, and the parent orbit without spread.

Mean elements are used throughout: the ones SGP4 itself holds at the requested time. Osculating elements
would add several km of J2 short-period oscillation to every apogee and perigee.

Raw element sets stay in store/breakup/cache/ (git-ignored). The outputs hold derived numbers only:
  store/breakup/breakup_validation.json, store/breakup/fragments_scored.parquet

env: SPACETRACK_USER, SPACETRACK_PASS (not needed when every reply is cached)
usage: python scripts/breakup_validation.py [--events NAME ...] [--clouds 50] [--print-queries]
"""
import argparse
import gzip
import hashlib
import importlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, kstest
from sgp4.api import Satrec, jday

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                       # noqa: E402

EVENTS_CSV = ROOT / "data" / "breakup_events.csv"
OUT = C.STORE / "breakup"
EVENT_COLUMNS = ["name", "parent_norad", "intl_designator_prefix", "event_utc", "kind", "parent_mass_kg",
                 "source_url"]
BASE_QUERY = "https://www.space-track.org/basicspacedata/query/"

N_CLOUDS = 50
LC_MIN_M = 0.10                     # about the smallest size the public catalogue holds in LEO
VARIANTS = {"sbm": 1.0, "dv_x0.5": 0.5, "dv_x2": 2.0}
PARENT_ONLY = "parent_only"
DIMS = ["period_min", "apogee_km", "perigee_km", "inc_deg", "raan_deg"]
NOISE = np.array([0.02, 1.0, 1.0, 0.01, 0.05])     # assumed 1-sigma error of a first element set, per DIMS
CHI2_95_5 = 11.0705                 # 95% point of chi-square with 5 degrees of freedom
MIN_CLOUD = 20                      # fewer simulated fragments left in orbit than this: no usable cloud
DECAY_PERIGEE_KM = 100.0
N_NODES = 192                       # time nodes at which SGP4 is evaluated for each simulated fragment
LAG_BINS = [("0-30 d", 0, 30), ("30-180 d", 30, 180), (">180 d", 180, np.inf)]
PARENT_BEFORE_D, PARENT_AFTER_D = 30, 10

# Colliding mass (kg) and speed (km/s); the events table has no column for them. The Iridium/Kosmos masses
# are from ODQN 13-2, which gives "more than 11 km/s". Kosmos 1408: 4.6 km/s is from Oltrogge et al. (AMOS
# 2022, Table 1); the interceptor's mass is not public, 50 kg is a placeholder (300 J/g, catastrophic > 40).
PROJECTILE = {24946: (900.0, 11.6), 22675: (560.0, 11.6), 13552: (50.0, 4.6)}

RE, MU, J2 = 6378.135, 398600.8, 0.001082616        # WGS-72, the constants SGP4 element sets are made with
TLE_RE = re.compile(r"[12] [0-9A-Z]\d{4}[UCS ] *\d")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- events
def load_events(path=EVENTS_CSV):
    ev = pd.read_csv(path)
    if list(ev.columns) != EVENT_COLUMNS:
        raise ValueError(f"{path}: columns must be {EVENT_COLUMNS}")
    ev["event_utc"] = pd.to_datetime(ev.event_utc, utc=True).dt.tz_localize(None)     # naive UTC, as elsewhere
    bad = ev[~ev.kind.isin(["explosion", "collision"])]
    if len(bad):
        raise ValueError(f"unknown kind: {sorted(set(bad.kind))}")
    if ev.parent_norad.duplicated().any() or ev.isna().any().any():
        raise ValueError("events table has duplicate parents or empty cells")
    return ev


# ---------------------------------------------------------------- Space-Track
class CachedSpaceTrack:
    """Disk cache in front of observatory.spacetrack.SpaceTrack (which paces to 18/min and 250/h, reads the
    credentials from the environment and never prints them). Logs in only when a reply is not cached. Request
    times are kept on disk so that a second run within the hour still respects the hourly limit."""

    def __init__(self, cache_dir, client_factory=None, refresh=False):
        self.dir, self.factory, self.refresh = Path(cache_dir), client_factory, refresh
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / ".gitignore").write_text("*\n")          # second lock besides the repository's .gitignore
        self.times_path = self.dir / "request_times.json"
        self.client = None

    def _connect(self):
        if self.client is None:
            if self.factory is None:
                from observatory.spacetrack import SpaceTrack
                self.factory = SpaceTrack
            try:
                self.client = self.factory()
            except KeyError as ex:
                raise SystemExit(f"environment variable {ex.args[0]} is not set") from None
            if self.times_path.exists():
                self.client.times = json.loads(self.times_path.read_text())
            self.client.times.append(time.time())            # the login counts too
        return self.client

    def query(self, path):
        f = self.dir / (hashlib.sha256(path.encode()).hexdigest()[:24] + ".json.gz")
        if f.exists() and not self.refresh:
            with gzip.open(f, "rt") as fh:
                return json.load(fh)["rows"]
        client, t0 = self._connect(), time.time()
        log("  query start:", path[:110])
        try:
            rows = client.query(path)
        finally:
            self.times_path.write_text(json.dumps(client.times))
            log(f"  query end:   {time.time() - t0:.0f} s")
        tmp = f.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as fh:
            json.dump({"path": path, "rows": rows}, fh)
        tmp.replace(f)
        return rows

    def close(self):
        if self.client is not None:
            self.client.close()


def parent_path(norad, event):
    a, b = event - pd.Timedelta(days=PARENT_BEFORE_D), event + pd.Timedelta(days=PARENT_AFTER_D)
    return (f"class/gp_history/NORAD_CAT_ID/{norad}/EPOCH/{a:%Y-%m-%d}--{b:%Y-%m-%d}/predicates/"
            "NORAD_CAT_ID,OBJECT_ID,OBJECT_TYPE,EPOCH,TLE_LINE1,TLE_LINE2/orderby/EPOCH%20asc/format/json")


def roster_path(prefix):
    """Every object ever catalogued under the launch, decayed ones included (%5E is ^, Space-Track's 'starts
    with'). From the satellite catalogue: the same question to gp_history has to read all element sets of all
    objects and never finished (22-23 December 2026, eight tries per event)."""
    return (f"class/satcat/INTLDES/%5E{prefix}/CURRENT/Y/predicates/NORAD_CAT_ID,INTLDES,OBJECT_TYPE/"
            "orderby/NORAD_CAT_ID%20asc/format/json")


def first_sets_path(ids, after=None, limit=5000):
    epoch = "" if after is None else f"/EPOCH/%3E{after:%Y-%m-%d}"
    return (f"class/gp_history/NORAD_CAT_ID/{','.join(map(str, ids))}{epoch}/predicates/"
            "NORAD_CAT_ID,OBJECT_ID,OBJECT_TYPE,EPOCH,TLE_LINE1,TLE_LINE2/orderby/EPOCH%20asc/"
            f"limit/{limit}/format/json")


def satrec_epoch(s):
    return s.jdsatepoch + s.jdsatepochF


def to_jd(t):
    a, b = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
    return a + b


def parent_set(st, norad, event):
    """Last element set before the event. Only if there is none (a stage that broke up hours after launch):
    the first one after it, flagged, because SGP4 then has to run backwards from the damaged object."""
    rows = st.query(parent_path(norad, event))
    if not rows:
        raise ValueError(f"no element set of parent {norad} around the event")
    sats = sorted(((Satrec.twoline2rv(r["TLE_LINE1"], r["TLE_LINE2"]), r) for r in rows),
                  key=lambda x: satrec_epoch(x[0]))
    jd = to_jd(event)
    before = [x for x in sats if satrec_epoch(x[0]) < jd]
    sat, row = before[-1] if before else sats[0]
    return dict(sat=sat, age_days=jd - satrec_epoch(sat), object_type=str(row.get("OBJECT_TYPE") or ""),
                source="last_before_event" if before else "first_after_event_backpropagated")


def first_element_sets(st, ids, chunk=200, limit=5000):
    """First element set ever published for each object.

    Space-Track has no 'first per object' query and the full histories are millions of rows. So: ask for the
    earliest `limit` sets of a group of objects, note which objects appear, drop those, move the start date
    to where the page ended, repeat. An object still missing has no set before that date, so nothing is
    skipped, and every full page removes at least one object, so it ends."""
    out = {}
    for k in range(0, len(ids), chunk):
        left, after = list(ids[k:k + chunk]), None
        while left:
            rows = st.query(first_sets_path(left, after, limit))
            for r in sorted(rows, key=lambda r: r["EPOCH"]):
                out.setdefault(int(r["NORAD_CAT_ID"]), r)
            still = [i for i in left if i not in out]
            if len(rows) < limit:
                break
            if len(still) == len(left):
                raise RuntimeError("Space-Track page held none of the requested objects")
            left = still
            after = pd.Timestamp(max(r["EPOCH"] for r in rows)).normalize() - pd.Timedelta(days=1)
    return out


def catalogued_fragments(st, prefix, parent_norad, event, chunk=200, limit=5000):
    """(DataFrame of fragments with Satrec and lag, bookkeeping). The launch prefix also matches the payloads
    and stages of the same launch and debris shed before the event; none of those are fragments."""
    roster = [r for r in st.query(roster_path(prefix)) if re.match(rf"{re.escape(prefix)}[A-Z]", r["INTLDES"] or "")]
    if not roster:
        raise ValueError(f"no object found under {prefix}")
    types = {int(r["NORAD_CAT_ID"]): (r.get("OBJECT_TYPE") or "").upper() for r in roster}
    types.pop(int(parent_norad), None)
    debris = sorted(i for i, t in types.items() if t == "DEBRIS")
    first = first_element_sets(st, debris, chunk, limit)
    jd, rows, early, unusable = to_jd(event), [], 0, 0
    for i, r in first.items():
        sat = Satrec.twoline2rv(r["TLE_LINE1"], r["TLE_LINE2"])
        lag = satrec_epoch(sat) - jd
        if lag <= 0:
            early += 1
            continue
        if not np.isfinite(mean_elements(sat)[0]):             # already re-entering, or a broken set
            unusable += 1
            continue
        rows.append(dict(norad=i, object_id=r["OBJECT_ID"], lag_days=lag, sat=sat))
    df = pd.DataFrame(rows, columns=["norad", "object_id", "lag_days", "sat"])
    return (df.sort_values(["lag_days", "norad"]).reset_index(drop=True),
            dict(n_other_objects_of_launch=len(types) - len(debris), n_debris_before_event=early,
                 n_debris_without_element_set=len(debris) - len(first), n_first_set_unusable=unusable))


# ---------------------------------------------------------------- mean elements and features
def mean_elements(sat, tsince_min=0.0):
    """(a km, e, i rad, RAAN rad) that SGP4 holds at that time, or NaN when it reports an error or decay."""
    err = sat.sgp4_tsince(tsince_min)[0]
    a = sat.am * RE
    if err or not a * (1 - sat.em) - RE >= DECAY_PERIGEE_KM:
        return (np.nan,) * 4
    return a, sat.em, sat.im, sat.Om


def j2_raan_rate(a, e, i):
    """rad/day"""
    n = np.sqrt(MU / a ** 3) * 86400
    return -1.5 * n * J2 * (RE / (a * (1 - e * e))) ** 2 * np.cos(i)


def features(a, e, i, raan, lag_days, raan_event):
    """(..., 5) array in the order of DIMS. RAAN: the J2 drift since the event, at the object's own orbit, is
    taken out and the parent's RAAN at the event subtracted, so an undisturbed fragment stays near 0. A
    catalogued fragment has a single element set, hence the drift uses the orbit at that epoch; the simulated
    fragments get the identical correction, so what drag does to it is the same on both sides."""
    a, e, i, raan = (np.asarray(x, float) for x in (a, e, i, raan))
    d = raan - j2_raan_rate(a, e, i) * lag_days - raan_event
    return np.stack([2 * np.pi * np.sqrt(a ** 3 / MU) / 60, a * (1 + e) - RE, a * (1 - e) - RE, np.degrees(i),
                     np.degrees((d + np.pi) % (2 * np.pi) - np.pi)], axis=-1)


class Cloud:
    """Mean elements of all simulated fragments at any lag up to the last one asked for. SGP4 is run at
    N_NODES times (quantiles of the wanted lags) and interpolated between them, which is what makes 50 clouds
    x 1000 fragments x 1000 epochs affordable."""

    def __init__(self, satrecs, member, jd_event, lags, raan_event):
        self.member, self.raan_event = np.asarray(member), raan_event
        lags = np.asarray(lags, float)
        nodes = np.unique(np.r_[lags.min(), np.quantile(lags, np.linspace(0, 1, N_NODES // 2)),
                                np.linspace(lags.min(), lags.max(), N_NODES // 2)])
        self.nodes = nodes
        n, k = len(satrecs), len(nodes)
        self.a, self.e, self.res = (np.full((n, k), np.nan) for _ in range(3))
        self.i, self.rate, self.t0 = np.empty(n), np.empty(n), np.empty(n)
        for j, s in enumerate(satrecs):
            off = jd_event - satrec_epoch(s)
            self.i[j], self.rate[j], self.t0[j] = s.inclo, s.nodedot * 1440, off
            last = np.inf
            for m, lag in enumerate(nodes):
                a, e, _, om = mean_elements(s, (lag + off) * 1440)
                if not a <= last + 1.0:       # decayed; SGP4's drag polynomial can 'rise again' afterwards
                    break
                last = a
                self.a[j, m], self.e[j, m] = a, e
                self.res[j, m] = om - s.nodedot * 1440 * (lag + off)      # smooth: linear drift removed
        self.res = np.unwrap(self.res, axis=1)

    def at(self, lag):
        """(features, cloud number) of the fragments still in orbit"""
        m = int(np.clip(np.searchsorted(self.nodes, lag), 1, max(len(self.nodes) - 1, 1)))
        if len(self.nodes) == 1:
            a, e, res = self.a[:, 0], self.e[:, 0], self.res[:, 0]
        else:
            w = (lag - self.nodes[m - 1]) / (self.nodes[m] - self.nodes[m - 1])
            a, e, res = ((1 - w) * x[:, m - 1] + w * x[:, m] if 0 < w < 1 else x[:, m if w >= 1 else m - 1]
                         for x in (self.a, self.e, self.res))
        ok = np.isfinite(a)
        x = features(a[ok], e[ok], self.i[ok], res[ok] + self.rate[ok] * (lag + self.t0[ok]), lag, self.raan_event)
        return x, self.member[ok]


# ---------------------------------------------------------------- simulation
def simulate(model, event, r, v, is_rb, n_clouds, lc_min, seed):
    """{variant: (satrecs, cloud number)}. All variants share fragments and directions; only |dv| differs.
    cloud_satrecs gives None for a fragment without an element set (hyperbolic, above all at dv x 2); it has
    left the Earth and is left out."""
    out = {k: ([], []) for k in VARIANTS}
    m_proj, speed = PROJECTILE.get(int(event.parent_norad), (None, None)) if event.kind == "collision" else (None, None)
    if event.kind == "collision" and m_proj is None:
        raise ValueError(f"{event.name}: a collision needs an entry in PROJECTILE")
    for c in range(n_clouds):
        ss = np.random.SeedSequence([seed, int(event.parent_norad), c])
        s_frag, s_dir = ss.spawn(2)
        frag = model.sbm_fragments(event.kind, float(event.parent_mass_kg), projectile_mass_kg=m_proj,
                                   impact_speed_kms=speed, parent_is_rocket_body=is_rb, lc_min_m=lc_min,
                                   rng=np.random.default_rng(s_frag))
        for name, scale in VARIANTS.items():
            f = frag.assign(dv_kms=frag.dv_kms * scale)
            rs, vs = model.cloud_states(r, v, f, np.random.default_rng(s_dir))
            sats = model.cloud_satrecs(event.event_utc, rs, vs, f.am_m2kg.to_numpy(), cd=2.2)
            if len(sats) != len(f):
                raise ValueError("cloud_satrecs must return one Satrec per fragment")
            sats = [s for s in sats if s is not None]
            out[name][0].extend(sats)
            out[name][1].extend([c] * len(sats))
    return out


# ---------------------------------------------------------------- scoring
def score_one(x, cloud, rng, n_tree=4000, n_ref=1000):
    """Scores of one fragment x (5,) against the cloud members (n, 5) at the same epoch."""
    if len(cloud) < MIN_CLOUD:               # the model has everything re-entered, yet x is in orbit: a miss
        return dict(maha=np.nan, inside95=False, covered=False, nlpd=np.nan, pit=np.nan)
    mean = cloud.mean(axis=0)
    cov = np.cov(cloud.T) + np.diag(NOISE ** 2)
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (cloud - mean).T).T
    zx = np.linalg.solve(L, x - mean)
    d2 = float(zx @ zx)
    sub = z if len(z) <= n_tree else z[rng.choice(len(z), n_tree, replace=False)]
    tree = cKDTree(sub)
    ref = tree.query(sub[:n_ref], k=2)[0][:, 1]
    p = cloud[:, 0]
    return dict(maha=np.sqrt(d2), inside95=bool(d2 <= np.quantile((z ** 2).sum(axis=1), 0.95)),
                covered=bool(tree.query(zx)[0] <= np.quantile(ref, 0.95)),
                nlpd=0.5 * (d2 + 5 * np.log(2 * np.pi)) + float(np.log(np.diag(L)).sum()),
                pit=float((p < x[0]).mean() + 0.5 * (p == x[0]).mean()))


def score_event(event, frags, parent, clouds, n_clouds, seed):
    """(scored fragments, {variant: periods (n_fragments, n_clouds), one random member of each cloud})"""
    sat, jd = parent["sat"], to_jd(event.event_utc)
    raan_ev = mean_elements(sat, (jd - satrec_epoch(sat)) * 1440)[3]
    if not np.isfinite(raan_ev):
        raise ValueError("parent orbit cannot be propagated to the event")
    lags = frags.lag_days.to_numpy()
    X = np.array([features(*mean_elements(s), lag, raan_ev) for s, lag in zip(frags.sat, lags)])
    P0 = np.array([features(*mean_elements(sat, (jd + lag - satrec_epoch(sat)) * 1440), lag, raan_ev) for lag in lags])
    p_ev = features(*mean_elements(sat, (jd - satrec_epoch(sat)) * 1440), 0.0, raan_ev)
    df = pd.DataFrame(dict(event=event.name, norad=frags.norad, object_id=frags.object_id, lag_days=lags.round(2)))
    for k, d in enumerate(DIMS):                               # offsets from the parent's orbit at the event
        df["d_" + d] = (X[:, k] - p_ev[k]).round(3)
    periods = {}
    for v_no, (name, (sats, member)) in enumerate(clouds.items()):
        rng = np.random.default_rng([seed, int(event.parent_norad), 1000 + v_no])
        cl = Cloud(sats, member, jd, lags, raan_ev)
        rows, per = [], np.full((len(lags), n_clouds), np.nan)
        for q, lag in enumerate(lags):
            x, mem = cl.at(lag)
            rows.append(score_one(X[q], x, rng))
            order = rng.permutation(len(mem))                  # last write wins: one random member per cloud
            per[q, mem[order]] = x[order, 0]
            if name == "sbm":                                  # the parent orbit measured with the cloud's ruler
                rows[-1]["ruler"] = (np.sqrt((X[q] - P0[q]) @ np.linalg.solve(np.cov(x.T) + np.diag(NOISE ** 2),
                                     X[q] - P0[q])) if len(x) >= MIN_CLOUD else np.nan)
        for col in rows[0]:
            df[f"{PARENT_ONLY}_maha" if col == "ruler" else f"{name}_{col}"] = [r[col] for r in rows]
        periods[name] = per
    z2 = (((X - P0) / NOISE) ** 2).sum(axis=1)
    df[f"{PARENT_ONLY}_inside95"] = np.nan_to_num(z2, nan=np.inf) <= CHI2_95_5
    df[f"{PARENT_ONLY}_covered"] = df[f"{PARENT_ONLY}_inside95"]           # a point has no interior: same test
    df[f"{PARENT_ONLY}_nlpd"] = 0.5 * (z2 + 5 * np.log(2 * np.pi)) + np.log(NOISE).sum()
    periods[PARENT_ONLY] = P0[:, :1]
    periods["catalogued"] = X[:, 0]
    return df, periods


# ---------------------------------------------------------------- metrics
def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(m - h), float(m + h)]


def coverage_metrics(df, name):
    n, inside = len(df), int(df[f"{name}_inside95"].sum())
    m, s = df[f"{name}_maha"].dropna(), df[f"{name}_nlpd"].dropna()
    return dict(n=n, n_scored=len(s), maha_median=m.median(), maha_p90=m.quantile(0.9),
                fraction_inside95=inside / n if n else None, fraction_inside95_ci95=wilson(inside, n),
                fraction_covered=float(df[f"{name}_covered"].mean()) if n else None,
                nlpd_mean=s.mean(), nlpd_median=s.median())


def pit_ks(df, name):
    u = df[f"{name}_pit"].dropna()
    if len(u) < 5:
        return dict(n=len(u), d=None, p=None)
    r = kstest(u, "uniform")
    return dict(n=len(u), d=float(r.statistic), p=float(r.pvalue))


def ks_metrics(df, periods, name):
    """Two KS tests. The cloud changes with time and every fragment is seen at another epoch, so
    ks_period compares the catalogued periods with cloud periods drawn at the same epochs (its p-value is
    only indicative: the draws share epochs and clouds); ks_pit tests the fragments' ranks within the cloud
    at their own epoch for uniformity, which is the clean version."""
    obs, sim = periods["catalogued"], periods[name]
    pool = sim[np.isfinite(sim)]
    if len(obs) < 5 or len(pool) < 5:
        return dict(ks_period=dict(d=None, p=None))
    r = ks_2samp(obs, pool, method="asymp")
    out = dict(ks_period=dict(d=float(r.statistic), p=float(r.pvalue)))
    if name != PARENT_ONLY:
        d = [ks_2samp(obs, s[np.isfinite(s)], method="asymp").statistic for s in sim.T if np.isfinite(s).sum() >= 5]
        out["ks_period_d_per_cloud_p05_p50_p95"] = [float(q) for q in np.quantile(d, [0.05, 0.5, 0.95])] if d else None
        out["ks_pit"] = pit_ks(df, name)
    return out


def summarise(df, periods=None):
    names = [*VARIANTS, PARENT_ONLY]
    out = {v: coverage_metrics(df, v) for v in names}
    for v in names:
        if periods is not None:
            out[v].update(ks_metrics(df, periods, v))
        elif v != PARENT_ONLY:
            out[v]["ks_pit"] = pit_ks(df, v)
    # ranked only on fragments that every variant could score
    both = df[[f"{v}_nlpd" for v in names]].dropna()
    out["best_by_nlpd"] = min(names, key=lambda v: both[f"{v}_nlpd"].mean()) if len(both) else None
    out["n_ranked"] = len(both)
    return out


def validate_event(event, st, model, n_clouds=N_CLOUDS, lc_min=LC_MIN_M, seed=20261221, chunk=200, limit=5000):
    parent = parent_set(st, int(event.parent_norad), event.event_utc)
    jd, sat = to_jd(event.event_utc), parent["sat"]
    err, r, v = sat.sgp4_tsince((jd - satrec_epoch(sat)) * 1440)
    if err:
        raise ValueError(f"SGP4 error {err} for the parent at the event")
    r, v = np.array(r), np.array(v)
    frags, book = catalogued_fragments(st, event.intl_designator_prefix, event.parent_norad, event.event_utc,
                                       chunk, limit)
    if frags.empty:
        raise ValueError("no fragment was catalogued after the event")
    is_rb = "ROCKET" in parent["object_type"].upper()
    clouds = simulate(model, event, r, v, is_rb, n_clouds, lc_min, seed)

    # self-check of the state -> element-set step: a fragment with no dv must reproduce the parent's orbit
    s0 = model.cloud_satrecs(event.event_utc, r[None], v[None], np.array([0.01]), cd=2.2)[0]
    p_ev = mean_elements(sat, (jd - satrec_epoch(sat)) * 1440)
    trip = features(*mean_elements(s0, (jd - satrec_epoch(s0)) * 1440), 0, p_ev[3]) - features(*p_ev, 0, p_ev[3])

    df, periods = score_event(event, frags, parent, clouds, n_clouds, seed)
    res = dict(event_utc=str(event.event_utc) + "Z", kind=event.kind, source_url=event.source_url,
               parent_norad=int(event.parent_norad), parent_is_rocket_body=is_rb, parent_set=parent["source"],
               parent_set_age_days=round(parent["age_days"], 2), altitude_at_event_km=round(float(np.linalg.norm(r)) - RE),
               zero_dv_roundtrip={d: float(t) for d, t in zip(DIMS, trip)}, **book,
               n_catalogued=len(df), lag_days_p05_p50_p95=[float(q) for q in np.quantile(df.lag_days, [.05, .5, .95])],
               n_simulated_per_cloud=len(clouds["sbm"][0]) / n_clouds, metrics=summarise(df, periods),
               by_lag={lab: summarise(df[(df.lag_days > a) & (df.lag_days <= b)]) for lab, a, b in LAG_BINS
                       if ((df.lag_days > a) & (df.lag_days <= b)).any()})
    return res, df


def check_derived_only(text, df):
    """Refuse to write anything that looks like an element-set line."""
    strings = [text] + [str(x) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) for x in df[c].unique()]
    if any(TLE_RE.search(s) for s in strings) or "TLE_LINE" in text or any("TLE" in c for c in df.columns):
        raise RuntimeError("output would contain raw element sets; nothing written")


def run(events, st, model, out_dir=OUT, **kw):
    results, frames, failed = {}, [], {}
    for event in events.itertuples(index=False):
        log("event", event.name)
        try:
            results[event.name], df = validate_event(event, st, model, **kw)
        except ValueError as ex:                               # this event cannot be scored; the others can
            log("  not scored:", ex)
            failed[event.name] = str(ex)
            continue
        frames.append(df)
        m = results[event.name]["metrics"]
        log(f"  {len(df)} fragments; inside 95%: " + ", ".join(
            f"{v} {m[v]['fraction_inside95']:.2f}" for v in [*VARIANTS, PARENT_ONLY]))
    if not frames:
        raise RuntimeError(f"no event could be scored: {failed}")
    allf = pd.concat(frames, ignore_index=True)
    strict = [k for k, r in results.items() if r["parent_set"] == "last_before_event"]

    def pooled(names):
        d = allf[allf.event.isin(names)]
        if d.empty:
            return None
        per_event = {v: float(np.mean([results[k]["metrics"][v]["fraction_inside95"] for k in names]))
                     for v in [*VARIANTS, PARENT_ONLY]}
        return dict(events=list(names), **summarise(d), mean_of_events_fraction_inside95=per_event)

    settings = dict(n_clouds=kw.get("n_clouds", N_CLOUDS), lc_min_m=kw.get("lc_min", LC_MIN_M), variants=VARIANTS,
                    dimensions=DIMS, element_noise_1sigma=NOISE.tolist(), seed=kw.get("seed", 20261221),
                    projectile_kg_kms={str(k): v for k, v in PROJECTILE.items()})
    doc = dict(source="Space-Track gp_history (element sets not included)", settings=settings, events=results,
               not_scored=failed, pooled=pooled(strict), pooled_including_backpropagated_parents=pooled(list(results)))
    text = json.dumps(C.clean_json(doc), indent=1, allow_nan=False)
    check_derived_only(text, allf)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    allf.to_parquet(out_dir / "fragments_scored.parquet", index=False)
    (out_dir / "breakup_validation.json").write_text(text + "\n")
    return doc, allf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", nargs="*", help="only events whose name contains one of these")
    ap.add_argument("--clouds", type=int, default=N_CLOUDS)
    ap.add_argument("--lc-min", type=float, default=LC_MIN_M, help="smallest simulated fragment (m)")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--refresh", action="store_true", help="ignore cached Space-Track replies")
    ap.add_argument("--print-queries", action="store_true", help="print the query URLs and stop (no network)")
    a = ap.parse_args(argv)
    ev = load_events()
    if a.events:
        ev = ev[[any(w.lower() in n.lower() for w in a.events) for n in ev.name]]
        if ev.empty:
            ap.error("no event matches")
    if a.print_queries:
        for e in ev.itertuples():
            print(f"# {e.name}", BASE_QUERY + parent_path(e.parent_norad, e.event_utc),
                  BASE_QUERY + roster_path(e.intl_designator_prefix), sep="\n")
        print("# first element sets, per group of up to 200 fragment numbers; later pages add the date",
              BASE_QUERY + first_sets_path(["{ids}"]),
              BASE_QUERY + first_sets_path(["{ids}"], pd.Timestamp("2000-01-01")).replace("2000-01-01", "{date}"), sep="\n")
        return
    try:
        model = importlib.import_module("observatory.breakup")
    except ModuleNotFoundError as ex:
        if ex.name != "observatory.breakup":
            raise
        raise SystemExit("observatory/breakup.py is missing; it provides the break-up model") from None
    st = CachedSpaceTrack(OUT / "cache", refresh=a.refresh)
    try:
        run(ev, st, model, n_clouds=a.clouds, lc_min=a.lc_min, seed=a.seed)
    finally:
        st.close()


if __name__ == "__main__":
    main()
