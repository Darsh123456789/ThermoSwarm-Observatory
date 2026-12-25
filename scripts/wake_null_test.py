"""Wake null test: does a close approach change a neighbour's orbital decay rate?

Implements docs/wake_null_test_plan.md. Section numbers below refer to that plan.

  python scripts/wake_null_test.py screen --tles tles.parquet --out approaches.parquet
  python scripts/wake_null_test.py test --tles tles.parquet --approaches approaches.parquet

Sign convention: a positive effect means faster decay than the matched controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm, rankdata, trim_mean
from sgp4.api import Satrec, SatrecArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory.errmodel import ErrorModel  # noqa: E402

# WGS-72, as used by SGP4 to interpret TLEs
MU = 398600.8  # km^3/s^2
RE72 = 6378.135  # km
J2 = 0.001082616
KE = 60.0 / math.sqrt(RE72**3 / MU)
RE_EQ = 6378.137  # km, reference radius for altitude
T0 = pd.Timestamp("2000-01-01", tz="UTC")
JD_T0 = 2451544.5
DAY_S = 86400.0


@dataclass(frozen=True)
class Config:
    alt_min_km: float = 300.0
    alt_max_km: float = 600.0
    band_km: float = 25.0
    max_ecc: float = 0.01
    window_d: float = 3.0
    min_side_d: float = 2.0
    max_gap_d: float = 3.0
    jump_m: float = 100.0
    jump_frac: float = 0.5
    max_rise_share: float = 0.05
    min_net_decay_m_d: float = 1.0
    min_band_objects: int = 10
    min_background_m_d: float = 0.5
    ladder_km: tuple[float, ...] = (20.0, 10.0, 5.0, 2.0, 1.0, 0.5)
    min_clean_share: float = 0.30
    n_controls: int = 3
    control_tries: int = 30
    self_gap_d: float = 6.0
    alt_match_km: float = 12.5
    min_cases: int = 30
    min_objects: int = 20
    alpha: float = 0.05
    power: float = 0.80
    draws: int = 10_000
    seed: int = 20261221
    predicted_dv_m_s: float = 1e-12
    miss_sigma_km: float = 1.0  # relative position error per axis across the line of approach
    miss_sigma_checks_km: tuple[float, ...] = (0.5, 1.0, 2.0)
    miss_draws: int = 400
    min_band_controls: int = 60  # fewer than this: the band takes its neighbour's weight
    fit_response: float = 0.90  # share of an effect left after TLE fitting (wake_power_study.py)


# --------------------------------------------------------------------- elements


def to_days(times) -> np.ndarray:
    """UTC times as float days since 2000-01-01."""
    delta = pd.to_datetime(pd.Series(times), utc=True) - T0
    return (delta / pd.Timedelta(days=1)).to_numpy(dtype=float)


def brouwer_sma(no_kozai, ecc, inc) -> np.ndarray:
    """Semi-major axis (km) from TLE mean motion (rad/min), as in SGP4 initialisation."""
    a1 = (KE / no_kozai) ** (2 / 3)
    d1 = 0.75 * J2 * (3 * np.cos(inc) ** 2 - 1) / (1 - ecc**2) ** 1.5
    del1 = d1 / a1**2
    a0 = a1 * (1 - del1 * (1 / 3 + del1 * (1 + 134 / 81 * del1)))
    n = no_kozai / (1 + d1 / a0**2)
    return (KE / n) ** (2 / 3) * RE72


def parse_elements(tles: pd.DataFrame) -> pd.DataFrame:
    """norad, t (days), a_km, ecc from TLE text. Unreadable or mis-dated rows are dropped."""

    def num(s):
        return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)

    l1, l2 = tles["TLE_LINE1"].astype("str"), tles["TLE_LINE2"].astype("str")
    no = num(l2.str.slice(52, 63)) * 2 * np.pi / 1440
    ecc = num("0." + l2.str.slice(26, 33).str.replace(" ", "0"))
    inc = np.radians(num(l2.str.slice(8, 16)))
    t = to_days(tles["epoch"])

    yy, doy = num(l1.str.slice(18, 20)), num(l1.str.slice(20, 32))
    year = np.nan_to_num(np.where(yy < 57, 2000, 1900) + yy, nan=1900).astype("int64")
    jan1 = (year - 1970).astype("datetime64[Y]").astype("datetime64[D]")
    line_t = (jan1 - np.datetime64("2000-01-01")) / np.timedelta64(1, "D") + doy - 1

    with np.errstate(all="ignore"):
        a = brouwer_sma(no, ecc, inc)
        keep = np.isfinite(a) & (np.abs(line_t - t) < 2 / DAY_S)
    out = pd.DataFrame({"norad": tles["norad"].to_numpy(), "t": t, "a_km": a, "ecc": ecc})
    out["row"] = np.arange(len(out))
    return out[keep].reset_index(drop=True)


# ----------------------------------------------------------- decay rates (plan 3)


@dataclass
class Tracks:
    ids: np.ndarray  # norad number of each object index
    obj: np.ndarray  # object index per element set
    t: np.ndarray
    a: np.ndarray
    key: np.ndarray  # sorted (object, time) search key
    key_step: float
    t_ref: float
    cum: dict[str, np.ndarray]  # prefix sums over consecutive pairs
    passive: np.ndarray
    first: np.ndarray
    last: np.ndarray
    daily: pd.DataFrame  # obj, day, rate (m/day), alt_km
    alt_day: np.ndarray  # altitude by (object, day index), passive objects only
    day0: int

    def make_key(self, obj, t):
        return obj * self.key_step + (t - self.t_ref)


def build_tracks(el: pd.DataFrame, cfg: Config) -> Tracks:
    el = el.sort_values(["norad", "t"], kind="stable").drop_duplicates(["norad", "t"], keep="last")
    ids, obj = np.unique(el["norad"].to_numpy(), return_inverse=True)
    t, a = el["t"].to_numpy(), el["a_km"].to_numpy()
    n_obj = len(ids)

    same = obj[1:] == obj[:-1]
    dt = np.where(same, np.diff(t), 1.0)
    da = np.where(same, np.diff(a) * 1000.0, 0.0)  # m
    alt_mid = 0.5 * (a[1:] + a[:-1]) - RE_EQ
    ok = same & (dt <= cfg.max_gap_d)

    # passive objects (plan 2)
    first_i = np.searchsorted(obj, np.arange(n_obj), side="left")
    last_i = np.searchsorted(obj, np.arange(n_obj), side="right") - 1
    span = t[last_i] - t[first_i]
    net = (a[last_i] - a[first_i]) * 1000 / np.where(span > 0, span, np.nan)
    n_pairs = np.bincount(obj[:-1][same], minlength=n_obj)
    rises = np.bincount(obj[:-1][same & (da > cfg.jump_m)], minlength=n_obj)
    ecc = el.groupby(obj)["ecc"].median().to_numpy()
    passive = (
        (net <= -cfg.min_net_decay_m_d)
        & (rises <= cfg.max_rise_share * np.maximum(n_pairs, 1))
        & (ecc <= cfg.max_ecc)
    )

    # split each pair over the UTC days it touches
    p = np.flatnonzero(ok)
    d_first = np.floor(t[p]).astype("int64")
    count = np.floor(t[p + 1]).astype("int64") - d_first + 1
    rep = np.repeat(np.arange(len(p)), count)
    offset = np.arange(len(rep)) - np.repeat(np.cumsum(count) - count, count)
    pair, day = p[rep], d_first[rep] + offset
    overlap = np.minimum(t[pair + 1], day + 1) - np.maximum(t[pair], day)
    rate = da / dt

    daily = (
        pd.DataFrame(
            {
                "obj": obj[pair],
                "day": day,
                "w": overlap,
                "wr": overlap * rate[pair],
                "wh": overlap * alt_mid[pair],
            }
        )
        .groupby(["obj", "day"], as_index=False)
        .sum()
    )
    daily = daily[daily["w"] > 0]
    daily["rate"] = daily["wr"] / daily["w"]
    daily["alt_km"] = daily["wh"] / daily["w"]
    daily = daily[["obj", "day", "rate", "alt_km"]].reset_index(drop=True)

    # band-day background: median over passive objects
    day0, n_days = int(day.min()), int(day.max() - day.min() + 1)
    n_bands = math.ceil((cfg.alt_max_km - cfg.alt_min_km) / cfg.band_km)

    def band_of(alt):
        b = np.floor((alt - cfg.alt_min_km) / cfg.band_km).astype("int64")
        return np.where((b >= 0) & (b < n_bands), b, n_bands)  # last row = outside

    ref = daily[passive[daily["obj"].to_numpy()]]
    grouped = ref.groupby([band_of(ref["alt_km"].to_numpy()), ref["day"].to_numpy() - day0])["rate"]
    stats = grouped.agg(["median", "size"])
    usable = stats[
        (stats["size"] >= cfg.min_band_objects) & (stats["median"] <= -cfg.min_background_m_d)
    ]
    grid = np.full((n_bands + 1, n_days), np.nan)
    if len(usable):
        grid[
            usable.index.get_level_values(0).to_numpy(), usable.index.get_level_values(1).to_numpy()
        ] = usable["median"].to_numpy()
    grid[n_bands] = np.nan

    m = len(dt)
    bg_part = np.where(overlap > 0, overlap * grid[band_of(alt_mid[pair]), day - day0], 0.0)
    bg = np.bincount(pair, weights=bg_part, minlength=m) / dt
    usable_pair = ok & np.isfinite(bg) & (bg < 0)
    x = np.zeros(m)
    x[usable_pair] = rate[usable_pair] / bg[usable_pair]

    # flag jumps relative to the object's usual share of the background (plan 2)
    share = np.full(n_obj, np.nan)
    if usable_pair.any():
        med = pd.Series(x[usable_pair]).groupby(obj[:-1][usable_pair]).median()
        share[med.index.to_numpy()] = med.to_numpy()
    expected = np.where(usable_pair, share[obj[:-1]] * bg * dt, 0.0)
    flagged = usable_pair & (
        np.abs(da - expected) > np.maximum(cfg.jump_m, cfg.jump_frac * np.abs(expected))
    )
    flagged |= same & (dt > cfg.max_gap_d)

    def prefix(v):
        return np.concatenate([[0.0], np.cumsum(v)])

    bg0 = np.where(usable_pair, bg, 0.0)
    cum = {
        "xdt": prefix(x * dt),
        "dt": prefix(np.where(same, dt, 0.0)),
        "bgdt": prefix(bg0 * dt),
        "unusable": prefix(same & ~usable_pair & ~flagged),
        "flagged": prefix(flagged),
    }

    t_ref = float(t.min())
    key_step = float(math.ceil(t.max() - t_ref) + 100)
    alt_day = np.full((n_obj, n_days), np.nan)
    alt_day[ref["obj"].to_numpy(), ref["day"].to_numpy() - day0] = ref["alt_km"].to_numpy()
    tracks = Tracks(
        ids, obj, t, a, np.empty(0), key_step, t_ref, cum, passive,
        t[first_i], t[last_i], daily, alt_day, day0,
    )  # fmt: skip
    tracks.key = tracks.make_key(obj, t)
    return tracks


def window_change(tr: Tracks, obj, t, cfg: Config) -> dict[str, np.ndarray]:
    """Primary metric d(o, t) of plan section 4, for arrays of objects and times."""
    obj, t = np.asarray(obj), np.asarray(t, dtype=float)
    q = tr.make_key(obj, t)
    k0 = np.searchsorted(tr.key, q, side="right") - 1  # last element set at or before t
    inside = (k0 >= 0) & (tr.obj[np.maximum(k0, 0)] == obj)
    k0 = np.maximum(k0, 0)
    ks = np.minimum(np.searchsorted(tr.key, q - cfg.window_d, side="left"), k0)
    ke = np.maximum(np.searchsorted(tr.key, q + cfg.window_d, side="right") - 1, k0)

    def total(name, lo, hi):
        return tr.cum[name][hi] - tr.cum[name][lo]

    before, after = total("dt", ks, k0), total("dt", k0, ke)
    alt = tr.a[k0] - RE_EQ
    in_scope = (
        inside
        & tr.passive[obj]
        & (alt >= cfg.alt_min_km)
        & (alt < cfg.alt_max_km)
        & (before >= cfg.min_side_d)
        & (after >= cfg.min_side_d)
        & (total("unusable", ks, ke) == 0)
    )
    flagged = in_scope & (total("flagged", ks, ke) > 0)
    valid = in_scope & ~flagged
    b, f = np.where(before > 0, before, 1.0), np.where(after > 0, after, 1.0)
    d = total("xdt", k0, ke) / f - total("xdt", ks, k0) / b
    return {
        "d": np.where(valid, d, np.nan),
        "valid": valid,
        "flagged": flagged,
        "alt": alt,
        "bg": -total("bgdt", k0, ke) / f,  # background decay, m/day, positive
        "after_d": after,
        "lag_d": t - tr.t[k0],  # age of the last element set at t
        "n_rad_s": np.sqrt(MU / tr.a[k0] ** 3),
    }


# ---------------------------------------------------- exposure and controls (5, 6)


class Exposure:
    """Counts approaches within a miss distance around any (object, time)."""

    def __init__(self, tr: Tracks, units: pd.DataFrame, dist_km: float, cfg: Config):
        near = units[units["miss_km"] <= dist_km]
        self.keys = np.sort(tr.make_key(near["obj"].to_numpy(), near["t"].to_numpy()))
        self.tr, self.w = tr, cfg.window_d

    def count(self, obj, t) -> np.ndarray:
        q = self.tr.make_key(np.asarray(obj), np.asarray(t, dtype=float))
        lo = np.searchsorted(self.keys, q - self.w, side="left")
        return np.searchsorted(self.keys, q + self.w, side="right") - lo


def approach_units(tr: Tracks, approaches: pd.DataFrame) -> pd.DataFrame:
    """Two rows per approach: each object in turn is the possibly disturbed one."""
    t = to_days(approaches["tca"])
    parts = []
    for me, other in (("norad_i", "norad_j"), ("norad_j", "norad_i")):
        parts.append(
            pd.DataFrame(
                {
                    "norad": approaches[me].to_numpy(),
                    "partner": approaches[other].to_numpy(),
                    "t": t,
                    "miss_km": approaches["miss_km"].to_numpy(dtype=float),
                    "speed": approaches["rel_speed_kms"].to_numpy(dtype=float),
                }
            )
        )
    u = pd.concat(parts, ignore_index=True)
    pos = np.minimum(np.searchsorted(tr.ids, u["norad"].to_numpy()), len(tr.ids) - 1)
    u["obj"] = pos
    in_time = (u["t"] >= tr.t_ref - 10) & (u["t"] <= tr.last.max() + 10)
    return u[(tr.ids[pos] == u["norad"]) & in_time].reset_index(drop=True)


def choose_distance(tr: Tracks, units: pd.DataFrame, cfg: Config):
    """Exposure distance from approach times only (plan 5). Returns (distance, shares)."""
    grid = np.arange(tr.t_ref + cfg.window_d, tr.last.max() - cfg.window_d, 0.25)
    objs = np.flatnonzero(tr.passive)
    obj, t = np.repeat(objs, len(grid)), np.tile(grid, len(objs))
    inside = (t >= tr.first[obj] + cfg.window_d) & (t <= tr.last[obj] - cfg.window_d)
    obj, t = obj[inside], t[inside]
    shares, chosen = {}, None
    for dist in sorted(cfg.ladder_km, reverse=True):
        clean = Exposure(tr, units, dist, cfg).count(obj, t) == 0
        shares[f"{dist:g}"] = float(clean.mean()) if len(clean) else 0.0
        if chosen is None and shares[f"{dist:g}"] >= cfg.min_clean_share:
            chosen = dist
    return chosen, shares


def _first_k(good: np.ndarray, d: np.ndarray, k: int) -> np.ndarray:
    """First k usable control values of each row, padded with NaN."""
    order = np.argsort(~good, axis=1, kind="stable")[:, :k]
    return np.where(
        np.take_along_axis(good, order, 1), np.take_along_axis(d, order, 1), np.nan
    )


def matched_sets(tr: Tracks, units: pd.DataFrame, dist: float, cfg: Config, rng):
    """Cases with their controls and the matched contrast D (plan 5 and 6)."""
    exposure = Exposure(tr, units, dist, cfg)
    c = units[units["miss_km"] <= dist]
    c = c[exposure.count(c["obj"], c["t"]) == 1].reset_index(drop=True)
    w = window_change(tr, c["obj"].to_numpy(), c["t"].to_numpy(), cfg)
    scope = w["valid"] | w["flagged"]
    info = {
        "isolated_exposures": int(len(c)),
        "case_flag_rate": float(w["flagged"].sum() / max(scope.sum(), 1)),
    }
    for name in ("d", "alt", "bg", "after_d", "lag_d", "n_rad_s"):
        c[name] = w[name]
    c = c[w["valid"]].reset_index(drop=True)
    n, m = len(c), cfg.control_tries
    if n == 0:
        return c, info
    obj, t = c["obj"].to_numpy(), c["t"].to_numpy()

    # self controls
    lo, hi = tr.first[obj] + cfg.min_side_d, tr.last[obj] - cfg.min_side_d
    ts = lo[:, None] + rng.random((n, m)) * np.maximum(hi - lo, 0)[:, None]
    os = np.broadcast_to(obj[:, None], ts.shape)
    ws = window_change(tr, os.ravel(), ts.ravel(), cfg)
    free = (exposure.count(os.ravel(), ts.ravel()) == 0).reshape(n, m)
    free &= np.abs(ts - t[:, None]) >= cfg.self_gap_d
    good_self = free & ws["valid"].reshape(n, m)
    flagged = (free & ws["flagged"].reshape(n, m)).sum()
    self_d = _first_k(good_self, ws["d"].reshape(n, m), cfg.n_controls)

    # altitude-matched controls at the same time
    pick = np.full((n, m), -1, dtype="int64")
    day = np.floor(t).astype("int64") - tr.day0
    for dd in np.unique(day):
        rows = np.flatnonzero(day == dd)
        if not 0 <= dd < tr.alt_day.shape[1]:
            continue
        alts = tr.alt_day[:, dd]
        order = np.argsort(alts)
        order = order[: np.isfinite(alts).sum()]
        alts = alts[order]
        left = np.searchsorted(alts, c["alt"].to_numpy()[rows] - cfg.alt_match_km)
        size = np.searchsorted(alts, c["alt"].to_numpy()[rows] + cfg.alt_match_km) - left
        j = left[:, None] + (rng.random((len(rows), m)) * size[:, None]).astype("int64")
        found = size > 0
        pick[rows[found]] = order[j[found]]
    usable = (pick >= 0) & (pick != obj[:, None])
    safe = np.maximum(pick, 0)
    usable &= tr.ids[safe] != c["partner"].to_numpy()[:, None]
    for k in range(1, m):  # an object serves at most once per case
        usable[:, k] &= ~(pick[:, :k] == pick[:, k : k + 1]).any(axis=1)
    tt = np.broadcast_to(t[:, None], pick.shape)
    wa = window_change(tr, safe.ravel(), tt.ravel(), cfg)
    usable &= (exposure.count(safe.ravel(), tt.ravel()) == 0).reshape(n, m)
    good_alt = usable & wa["valid"].reshape(n, m)
    flagged += (usable & wa["flagged"].reshape(n, m)).sum()
    alt_d = _first_k(good_alt, wa["d"].reshape(n, m), cfg.n_controls)

    info["control_flag_rate"] = float(
        flagged / max(flagged + good_self.sum() + good_alt.sum(), 1)
    )

    # precision weights of the primary test: control scatter per altitude band (amendment 1)
    pool = np.concatenate([self_d, alt_d], axis=1)
    band = np.floor(c["alt"].to_numpy() / cfg.band_km)
    scatter = pd.Series(pool.ravel()).groupby(np.repeat(band, pool.shape[1]))
    mad, size = scatter.agg(lambda v: (v - v.median()).abs().median()), scatter.count()
    sure = mad[size >= cfg.min_band_controls]  # a band with few controls borrows its neighbour's
    if len(sure):
        nearest = np.abs(band[:, None] - sure.index.to_numpy()).argmin(axis=1)
        c["weight"] = 1 / np.maximum(sure.to_numpy()[nearest], 1e-9) ** 2
    else:
        c["weight"] = 1.0

    keep = np.isfinite(self_d[:, 0]) & np.isfinite(alt_d[:, 0])
    info["cases_without_controls"] = int((~keep).sum())
    c, self_d, alt_d = c[keep].reset_index(drop=True), self_d[keep], alt_d[keep]
    if len(c) == 0:
        return c, info
    mean_alt = np.nanmean(alt_d, axis=1)
    mean_self = np.nanmean(self_d, axis=1)
    c["D_self"] = c["d"] - mean_self
    c["D_alt"] = c["d"] - mean_alt
    c["D"] = c["d"] - 0.5 * mean_self - 0.5 * mean_alt
    rest = self_d[:, 1:]
    n_rest = np.isfinite(rest).sum(axis=1)
    mean_rest = np.nansum(rest, axis=1) / np.maximum(n_rest, 1)
    c["D_placebo"] = np.where(n_rest > 0, self_d[:, 0] - 0.5 * mean_rest - 0.5 * mean_alt, np.nan)
    return c, info


# -------------------------------------------------------------- statistics (7, 8)


def sign_flip(sums: np.ndarray, draws: int, rng, widen: float = 1.0):
    """Two-sided p-value and null draws for the total, flipping one sign per object.

    `widen` stretches the null draws for noise that different objects share (amendment 3).
    """
    null = np.empty(draws)
    step = max(1, 4_000_000 // max(len(sums), 1))
    for s in range(0, draws, step):
        k = min(step, draws - s)
        signs = rng.integers(0, 2, (k, len(sums)), dtype=np.int8)
        null[s : s + k] = signs @ (2.0 * sums) - sums.sum()
    null *= widen
    observed = abs(sums.sum())
    p = (1 + np.count_nonzero(np.abs(null) >= observed * (1 - 1e-12))) / (draws + 1)
    return float(p), null


def cluster_bootstrap(sums: np.ndarray, sizes: np.ndarray, draws: int, rng) -> np.ndarray:
    """Bootstrap draws of the weighted mean, resampling whole objects."""
    out = np.empty(draws)
    g = len(sums)
    step = max(1, 4_000_000 // max(g, 1))
    for s in range(0, draws, step):
        idx = rng.integers(0, g, (min(step, draws - s), g))
        out[s : s + len(idx)] = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    return out


def cluster_se(values, weights, objects, blocks=None) -> float:
    """Standard error of the weighted mean (amendment 3).

    Leaves out one object at a time, which stays accurate when few objects carry much weight.
    `blocks` adds noise shared by different objects in the same altitude band and days.
    """
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    mean = w @ values
    _, code = np.unique(objects, return_inverse=True)
    s, k = np.bincount(code, weights=w * values), np.bincount(code, weights=w)
    g = len(s)
    if g < 2:
        return math.nan
    left_out = (mean - s) / (1 - k)
    variance = (g - 1) / g * np.sum((left_out - left_out.mean()) ** 2)
    if blocks is not None:
        resid = w * (values - mean)
        _, block = np.unique(blocks, return_inverse=True)
        cell = np.unique(np.stack([code, block]), axis=1, return_inverse=True)[1].ravel()
        shared = np.sum(np.bincount(block, resid) ** 2) - np.sum(np.bincount(cell, resid) ** 2)
        variance += max(shared, 0.0)
    return math.sqrt(variance)


def mean_test(values, objects, cfg: Config, rng, weights=None, blocks=None) -> dict:
    """Matched mean difference: permutation p, bootstrap CI and standard error."""
    values, objects = np.asarray(values, dtype=float), np.asarray(objects)
    w = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)
    keep = np.isfinite(values)
    if not keep.any():
        return {"estimate": math.nan, "p": math.nan, "n_cases": 0, "n_objects": 0}
    values, w = values[keep], w[keep]
    se = alone = cluster_se(values, w, objects[keep])
    if blocks is not None:
        se = cluster_se(values, w, objects[keep], np.asarray(blocks)[keep])
    widen = se / alone if alone > 0 else 1.0
    _, code = np.unique(objects[keep], return_inverse=True)
    sums, sizes = np.bincount(code, weights=w * values), np.bincount(code, weights=w)
    estimate = sums.sum() / sizes.sum()
    p, _ = sign_flip(sums, cfg.draws, rng, widen)
    boot = cluster_bootstrap(sums, sizes, cfg.draws, rng)
    boot = estimate + widen * (boot - estimate)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "estimate": float(estimate),
        "p": p,
        "ci95": [float(lo), float(hi)],
        "se": se,
        "shared_noise_factor": widen,
        "n_cases": int(len(values)),
        "n_objects": int(len(sums)),
        "effective_objects": float(sizes.sum() ** 2 / (sizes @ sizes)),
    }


def dose_test(dose, values, objects, weights, cfg: Config, rng) -> dict:
    """Weighted rank correlation of the contrast with a dose, tested by object-level sign flips."""
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    x, y = rankdata(dose), rankdata(values)
    x, y = x - w @ x, y - w @ y
    scale = math.sqrt((w @ x**2) * (w @ y**2))
    _, code = np.unique(np.asarray(objects), return_inverse=True)
    p, _ = sign_flip(np.bincount(code, weights=w * x * y), cfg.draws, rng)
    return {"rho": float(w @ (x * y) / scale) if scale > 0 else 0.0, "p": p}


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values."""
    out, running = {}, 0.0
    for i, name in enumerate(sorted(p_values, key=p_values.get)):
        running = max(running, min(1.0, (len(p_values) - i) * p_values[name]))
        out[name] = running
    return out


def true_exposure_share(miss, sigma_h, sigma_v, dist, draws, rng) -> np.ndarray:
    """P(true miss <= dist | listed miss), for each approach (amendment 2).

    The error is Gaussian in the plane across the line of approach. Before the listed miss is
    known, every true offset is equally likely, as for objects crossing at random.
    """
    miss = np.asarray(miss, dtype=float)[:, None]
    angle = rng.uniform(0, 2 * np.pi, (len(miss), draws))
    x = miss * np.cos(angle) + np.reshape(sigma_h, (-1, 1)) * rng.standard_normal(angle.shape)
    y = miss * np.sin(angle) + np.reshape(sigma_v, (-1, 1)) * rng.standard_normal(angle.shape)
    return (np.hypot(x, y) <= dist).mean(axis=1)


def model_miss_sigmas(tr: Tracks, cases: pd.DataFrame, model: ErrorModel):
    """Per-case miss error (horizontal, vertical; km) from the repository's TLE error model.

    Ages follow the screen: each day uses the element set nearest noon. Along-track error counts
    only by its part across the line of approach, which vanishes for head-on meetings.
    """
    t, own = cases["t"].to_numpy(), cases["obj"].to_numpy()
    pos = np.minimum(np.searchsorted(tr.ids, cases["partner"].to_numpy()), len(tr.ids) - 1)
    partner = np.where(tr.ids[pos] == cases["partner"].to_numpy(), pos, own)
    speed = np.sqrt(MU / (cases["alt"].to_numpy() + RE_EQ))
    along = np.clip(1 - (cases["speed"].to_numpy() / (2 * speed)) ** 2, 0, 1)
    horizontal, vertical = 0.0, 0.0
    for obj in (own, partner):
        noon = tr.make_key(obj, np.floor(t) + 0.5)
        k = np.searchsorted(tr.key, noon)
        near = np.stack([np.clip(k - 1, 0, len(tr.key) - 1), np.clip(k, 0, len(tr.key) - 1)])
        gap = np.where(tr.obj[near] == obj, np.abs(tr.key[near] - noon), np.inf)
        epoch = np.take_along_axis(tr.t[near], gap.argmin(axis=0)[None], 0)[0]
        sigma = np.asarray(model.sigmas_vec(cases["alt"].to_numpy(), np.abs(t - epoch)))
        horizontal = horizontal + sigma[:, 1] ** 2 * along + sigma[:, 2] ** 2 * (1 - along)
        vertical = vertical + sigma[:, 0] ** 2
    return np.sqrt(horizontal), np.sqrt(vertical)


def error_models() -> dict[str, ErrorModel]:
    """The repository's two TLE error models; they differ widely, so both are reported.

    whole_catalogue includes satellites that manoeuvre, earlier_sample mostly old objects.
    """
    store = ROOT / "store"
    return {
        "whole_catalogue": ErrorModel.load(store / "storm" / "standard_errmodel.json"),
        "earlier_sample": ErrorModel.load(store / "errmodel.json"),
    }


def miss_dilution(tr, cases, dist, cfg: Config, rng, models: dict | None = None) -> dict:
    """Share of an effect limited to true misses <= dist that survives miss-distance errors."""
    w = cases["weight"].to_numpy() / cases["weight"].sum()
    miss = cases["miss_km"].to_numpy()

    def share(h, v):
        n = len(miss)
        h, v = np.broadcast_to(h, n), np.broadcast_to(v, n)
        return float(w @ true_exposure_share(miss, h, v, dist, cfg.miss_draws, rng))

    by_sigma = {s: share(s, s) for s in sorted({cfg.miss_sigma_km, *cfg.miss_sigma_checks_km})}
    out = {
        "factor": by_sigma[cfg.miss_sigma_km],
        "sigma_km": cfg.miss_sigma_km,
        "factor_by_sigma_km": {f"{s:g}": f for s, f in by_sigma.items()},
    }
    for name, model in (models or {}).items():
        h, v = model_miss_sigmas(tr, cases, model)
        out.setdefault("error_models", {})[name] = {
            "factor": share(h, v),
            "median_horizontal_km": float(np.median(h)),
            "median_vertical_km": float(np.median(v)),
        }
    return out


def solve_mde(test: dict, share: float, eff_cases: float, cfg: Config) -> float:
    """Smallest mean contrast found with the wanted power (amendment 3).

    The effect itself adds scatter, which matters when few objects carry the weight: only a
    `share` of cases was truly exposed, and sign flips see the effect as noise.
    """
    z_alpha, z_power = norm.ppf(1 - cfg.alpha / 2), norm.ppf(cfg.power)
    mixed = (1 - share) / share / eff_cases
    mde = 0.0
    for _ in range(100):
        with_effect = test["se"] ** 2 + mixed * mde**2
        flipped = with_effect + mde**2 / test["effective_objects"]
        mde = z_alpha * math.sqrt(flipped) + z_power * math.sqrt(with_effect)
    return float(mde)


def detectable_effect(test: dict, cases: pd.DataFrame, miss: dict, cfg: Config) -> dict:
    """MDE of plan section 10, uncorrected and corrected for every known loss of signal."""
    w = cases["weight"].to_numpy() / cases["weight"].sum()
    mde = solve_mde(test, miss["factor"], 1 / float(w @ w), cfg)
    bg, after = cases["bg"].to_numpy(), cases["after_d"].to_numpy()
    straddle = float(w @ (1 - cases["lag_d"].to_numpy() / after))
    rate = float(w @ bg)
    # da accumulated over the window (m) times n/2 gives the velocity change (m/s)
    unit_dv = 0.5 * cases["n_rad_s"].to_numpy() * bg * after
    dv_per_unit = float(w @ unit_dv)

    def corrected(factor):
        true = solve_mde(test, factor, 1 / float(w @ w), cfg) / (factor * cfg.fit_response)
        dv = true * dv_per_unit
        return {
            "normalised": true / straddle,
            "dadt_m_per_day": true / straddle * rate,
            "along_track_dv_m_s": dv,
            "ratio_to_predicted_dv": dv / cfg.predicted_dv_m_s,
        }

    band = np.floor(cases["alt"].to_numpy() / cfg.band_km) * cfg.band_km
    by_altitude = {}
    for b in np.unique(band):
        m = band == b
        by_altitude[f"{b:g}"] = {
            "cases": int(m.sum()),
            "weight_share": float(w[m].sum()),
            "background_m_per_day": float(bg[m].mean()),
            "corrected_dadt_m_per_day": corrected(miss["factor"])["normalised"]
            * float(bg[m].mean()),
        }
    out = {
        "normalised": mde,
        "uncorrected": {
            "dadt_m_per_day": mde * rate / straddle,
            "along_track_dv_m_s": mde * dv_per_unit,
            "ratio_to_predicted_dv": mde * dv_per_unit / cfg.predicted_dv_m_s,
        },
        "corrected": corrected(miss["factor"]),
        "corrected_by_miss_sigma_km": {
            k: corrected(f) for k, f in miss["factor_by_sigma_km"].items()
        },
        "factors": {
            "straddling_pair": straddle,
            "miss_distance": miss["factor"],
            "tle_fit": cfg.fit_response,
            "total": straddle * miss["factor"] * cfg.fit_response,
        },
        "mean_background_m_per_day": rate,
        "dv_m_s_per_normalised_unit": dv_per_unit,
        "by_altitude_km": by_altitude,
    }
    if "error_models" in miss:
        out["corrected_by_error_model"] = {
            k: corrected(m["factor"]) for k, m in miss["error_models"].items()
        }
    return out


def decide(primary, secondary, placebo, cfg: Config) -> str:
    """Decision rule of plan section 9."""
    if primary["p"] >= cfg.alpha:
        return "no_detection"
    sign = np.sign(primary["estimate"])
    arms = all(
        secondary[k]["p_holm"] < cfg.alpha and np.sign(secondary[k]["estimate"]) == sign
        for k in ("self_controls_only", "altitude_controls_only")
    )
    miss = secondary["dose_miss_distance"]
    dose = miss["p_holm"] < cfg.alpha and np.sign(miss["rho"]) == -sign
    corroborated = arms and dose and placebo["p"] >= cfg.alpha
    return "detection_needs_replication" if corroborated else "significant_not_corroborated"


def run_test(
    elements: pd.DataFrame,
    approaches: pd.DataFrame,
    cfg: Config = Config(),
    models: dict[str, ErrorModel] | None = None,
) -> dict:
    """Full analysis from parsed elements (see parse_elements) and approaches."""
    rng = np.random.default_rng(cfg.seed)
    tr = build_tracks(elements, cfg)
    units = approach_units(tr, approaches)
    dist, shares = choose_distance(tr, units, cfg)
    result = {
        "config": asdict(cfg),
        "data": {
            "objects": int(len(tr.ids)),
            "passive_objects": int(tr.passive.sum()),
            "element_sets": int(len(tr.t)),
            "approaches": int(len(approaches)),
        },
        "exposure": {"distance_km": dist, "clean_share_by_distance_km": shares},
    }
    if dist is None:
        return result | {"status": "not_run", "reason": "no distance leaves enough clean times"}
    cases, info = matched_sets(tr, units, dist, cfg, rng)
    result["exposure"] |= info
    n_objects = cases["obj"].nunique()
    if len(cases) < cfg.min_cases or n_objects < cfg.min_objects:
        reason = f"too few matched cases ({len(cases)} on {n_objects} objects)"
        return result | {"status": "not_run", "reason": reason}

    obj, D, w = cases["obj"].to_numpy(), cases["D"].to_numpy(), cases["weight"].to_numpy()
    band = np.floor(cases["alt"].to_numpy() / cfg.band_km)
    blocks = 100_000 * band + np.floor((cases["t"].to_numpy() - tr.t_ref) / cfg.window_d)
    primary = mean_test(D, obj, cfg, rng, w, blocks)
    secondary = {
        "dose_miss_distance": dose_test(cases["miss_km"], D, obj, w, cfg, rng),
        "dose_relative_speed": dose_test(cases["speed"], D, obj, w, cfg, rng),
        "self_controls_only": mean_test(cases["D_self"], obj, cfg, rng, w, blocks),
        "altitude_controls_only": mean_test(cases["D_alt"], obj, cfg, rng, w, blocks),
    }
    adjusted = holm({k: v["p"] for k, v in secondary.items()})
    for name, value in adjusted.items():
        secondary[name]["p_holm"] = value
    placebo = mean_test(cases["D_placebo"], obj, cfg, rng, w, blocks)
    unweighted = mean_test(D, obj, cfg, rng, None, blocks)
    miss = miss_dilution(tr, cases, dist, cfg, rng, models)
    mde = detectable_effect(primary, cases, miss, cfg)

    factors = mde["factors"]
    unit_dv = mde["dv_m_s_per_normalised_unit"] * factors["straddling_pair"]
    unit_rate = mde["mean_background_m_per_day"]
    primary["corrected"] = {
        "estimate": primary["estimate"] / factors["total"],
        "ci95": [v / factors["total"] for v in primary["ci95"]],
    }
    for name, unit in (("dadt_m_per_day", unit_rate), ("along_track_dv_m_s", unit_dv)):
        primary["corrected"][name] = -primary["corrected"]["estimate"] * unit
        primary["corrected"]["ci95_" + name] = [
            -v * unit for v in reversed(primary["corrected"]["ci95"])
        ]

    result |= {
        "status": "ok",
        "verdict": decide(primary, secondary, placebo, cfg),
        "primary": primary,
        "minimum_detectable_effect": mde,
        "miss_distance_error": miss,
        "secondary": secondary,
        "diagnostics": {
            "placebo": placebo,
            "trimmed_mean_5pct": float(trim_mean(D, 0.05)),
            "unweighted_mean": unweighted,
        },
        "note": (
            "Non-detection bounds the effect at the stated sensitivity. It neither shows "
            "that the effect is zero nor confirms the predicted value."
        ),
    }
    return _public(result)


def _public(x):
    """Drop private arrays and make the result JSON-safe."""
    if isinstance(x, dict):
        return {k: _public(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_public(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


# -------------------------------------------------------------------- screening


@dataclass(frozen=True)
class ScreenConfig:
    miss_km: float = 20.0
    alt_min_km: float = 300.0
    alt_max_km: float = 600.0
    band_pad_km: float = 15.0  # short-period radial motion not in the mean elements
    step_s: float = 30.0
    batch_steps: int = 60
    max_rel_speed: float = 15.8  # km/s
    min_rel_speed: float = 0.05  # km/s
    max_age_d: float = 3.0


def _advance(r, v, t):
    """Two-body Taylor step (third order), used only for |t| <= 20 s."""
    t = t[:, None]
    r2 = np.einsum("ij,ij->i", r, r)[:, None]
    k = -MU / r2**1.5
    acc = k * r
    jerk = k * (v - 3 * np.einsum("ij,ij->i", r, v)[:, None] / r2 * r)
    return r + v * t + acc * t**2 / 2 + jerk * t**3 / 6, v + acc * t + jerk * t**2 / 2


def _screen_day(job):
    """All approaches within one UTC day. Objects arrive sorted by perigee altitude."""
    day, norad, line1, line2, perigee, apogee, sc = job
    sats = SatrecArray([Satrec.twoline2rv(a, b) for a, b in zip(line1, line2)])
    n_steps = round(DAY_S / sc.step_s)
    half = sc.step_s / 2
    reach = sc.miss_km + sc.max_rel_speed * half
    pad = sc.miss_km + sc.band_pad_km
    centres = (np.arange(n_steps) + 0.5) * sc.step_s
    found = []
    for s in range(0, n_steps, sc.batch_steps):
        tb = centres[s : s + sc.batch_steps]
        err, r, v = sats.sgp4(np.full(len(tb), JD_T0 + day), tb / DAY_S)
        ii, jj, kk = [], [], []
        for k in range(len(tb)):
            # coarse level: neighbours that could meet within half a step
            live = np.flatnonzero((err[:, k] == 0) & np.isfinite(r[:, k, 0]))
            if len(live) < 2:
                continue
            tree = cKDTree(r[live, k], balanced_tree=False, compact_nodes=False)
            pairs = live[tree.query_pairs(reach, output_type="ndarray")]
            if len(pairs) == 0:
                continue
            i, j = pairs[:, 0], pairs[:, 1]
            meet = (perigee[i] <= apogee[j] + pad) & (perigee[j] <= apogee[i] + pad)
            i, j = i[meet], j[meet]
            # middle level: straight-line closest approach
            dr, dv = r[i, k] - r[j, k], v[i, k] - v[j, k]
            v2 = np.maximum(np.einsum("ij,ij->i", dv, dv), 1e-12)
            rv = np.einsum("ij,ij->i", dr, dv)
            miss2 = np.einsum("ij,ij->i", dr, dr) - rv**2 / v2
            near = (np.abs(rv / v2) <= half + 2) & (miss2 <= (sc.miss_km + 2) ** 2)
            ii.append(i[near])
            jj.append(j[near])
            kk.append(np.full(near.sum(), k))
        if not ii:
            continue
        i, j, k = np.concatenate(ii), np.concatenate(jj), np.concatenate(kk)
        # fine level: Newton iterations on curved paths
        t = np.zeros(len(i))
        for _ in range(4):
            ri, vi = _advance(r[i, k], v[i, k], t)
            rj, vj = _advance(r[j, k], v[j, k], t)
            dr, dv = ri - rj, vi - vj
            v2 = np.maximum(np.einsum("ij,ij->i", dv, dv), 1e-12)
            step = -np.einsum("ij,ij->i", dr, dv) / v2
            t = np.clip(t + step, -half - 5, half + 5)
        miss = np.sqrt(np.einsum("ij,ij->i", dr, dr))
        speed = np.sqrt(v2)
        keep = (np.abs(t) <= half + 0.01) & (miss < sc.miss_km) & (speed >= sc.min_rel_speed)
        i, j, k = i[keep], j[keep], k[keep]
        found.append(
            np.column_stack(
                [norad[i], norad[j], day + (tb[k] + t[keep]) / DAY_S, miss[keep], speed[keep]]
            )
        )
    return np.concatenate(found) if found else np.empty((0, 5))


def _day_jobs(tles, sc: ScreenConfig, start_day, end_day):
    el = parse_elements(tles).sort_values(["norad", "t"], kind="stable")
    line1 = tles["TLE_LINE1"].to_numpy(dtype=object)
    line2 = tles["TLE_LINE2"].to_numpy(dtype=object)
    first = math.floor(el["t"].min()) if start_day is None else start_day
    end = math.ceil(el["t"].max()) if end_day is None else end_day
    pad = sc.miss_km + sc.band_pad_km
    for day in range(first, end):
        age = (el["t"] - (day + 0.5)).abs()
        now = el[age <= sc.max_age_d + 0.5].assign(age=age)
        now = now.sort_values("age", kind="stable").drop_duplicates("norad")
        now = now.assign(
            perigee=now["a_km"] * (1 - now["ecc"]) - RE_EQ,
            apogee=now["a_km"] * (1 + now["ecc"]) - RE_EQ,
        )
        now = now[
            (now["perigee"] <= sc.alt_max_km + pad) & (now["apogee"] >= sc.alt_min_km - pad)
        ].sort_values("perigee", kind="stable")
        if len(now) < 2:
            continue
        # sweep up in altitude; drop objects whose band overlaps no other object's band
        per, apo = now["perigee"].to_numpy(), now["apogee"].to_numpy()
        below = np.concatenate([[-np.inf], np.maximum.accumulate(apo)[:-1]])
        above = np.concatenate([per[1:], [np.inf]])
        use = (per <= below + pad) | (above <= apo + pad)
        now = now[use]
        if len(now) < 2:
            continue
        rows = now["row"].to_numpy()
        yield (day, now["norad"].to_numpy(), line1[rows], line2[rows], per[use], apo[use], sc)


def build_approaches(
    tles: pd.DataFrame,
    sc: ScreenConfig = ScreenConfig(),
    workers: int = 1,
    start_day: int | None = None,
    end_day: int | None = None,
) -> pd.DataFrame:
    """Screen all pairs with SGP4, each day using every object's nearest element set.

    start_day and end_day are whole days since 2000-01-01 (default: the TLE span).
    """
    jobs = _day_jobs(tles, sc, start_day, end_day)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_screen_day, jobs))
    else:
        parts = [_screen_day(j) for j in jobs]
    x = np.concatenate(parts) if parts else np.empty((0, 5))
    df = pd.DataFrame(
        {
            "norad_i": np.minimum(x[:, 0], x[:, 1]).astype("int64"),
            "norad_j": np.maximum(x[:, 0], x[:, 1]).astype("int64"),
            "t": x[:, 2],
            "miss_km": x[:, 3],
            "rel_speed_kms": x[:, 4],
        }
    ).sort_values(["norad_i", "norad_j", "t"], ignore_index=True)
    # one meeting can be found from two neighbouring steps or days: keep the closest
    new = (
        (df["norad_i"].diff() != 0) | (df["norad_j"].diff() != 0) | (df["t"].diff() > 60 / DAY_S)
    )
    df = df.sort_values("miss_km", kind="stable").groupby(new.cumsum()).head(1)
    df = df.sort_values("t", ignore_index=True)
    df["tca"] = T0 + pd.to_timedelta((df["t"] * DAY_S * 1000).round().astype("int64"), unit="ms")
    return df[["norad_i", "norad_j", "tca", "miss_km", "rel_speed_kms"]]


# -------------------------------------------------------------------------- CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("screen", help="build approaches.parquet from TLEs")
    s.add_argument("--tles", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--workers", type=int, default=1)
    r = sub.add_parser("test", help="run the pre-registered test")
    r.add_argument("--tles", type=Path, required=True)
    r.add_argument("--approaches", type=Path, required=True)
    r.add_argument("--out", type=Path, default=Path("store/wake/wake_null_test.json"))
    r.add_argument("--plan", type=Path, default=Path("docs/wake_null_test_plan.md"))
    r.add_argument("--data-info", type=Path, help="info.json of wake_data.py, copied to the result")
    args = ap.parse_args(argv)

    if args.command == "test" and not args.plan.is_file():
        ap.error(f"analysis plan not found: {args.plan}")
    tles = pd.read_parquet(args.tles)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "screen":
        found = build_approaches(tles, workers=args.workers)
        found.to_parquet(args.out, index=False)
        print(f"{len(found)} approaches written to {args.out}")
        return 0

    elements = parse_elements(tles)
    result = run_test(elements, pd.read_parquet(args.approaches), models=error_models())
    result["data"]["rejected_tle_rows"] = len(tles) - len(elements)
    if args.data_info:
        result["data"]["source_info"] = json.loads(args.data_info.read_text())
    result["plan_sha256"] = hashlib.sha256(args.plan.read_bytes()).hexdigest()
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['status']}: {result.get('verdict', result.get('reason'))} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
