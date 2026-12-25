"""Synthetic element sets with a known injected effect, for the wake null test."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import wake_null_test as wake  # noqa: E402

DAY0 = 9500  # days since 2000-01-01


def simulate(
    seed: int,
    effect: float = 0.0,
    n_obj: int = 300,
    days: int = 30,
    sets_per_day: float = 2.0,
    noise_m: float = 5.0,
    rate_20km: float = 4.0,
    effect_km: float = 2.0,
    alt=(330.0, 570.0),
    tracking: bool = False,
    miss_sigma_km: float = 0.0,
    effect_hours: int = 72,
):
    """Return (elements, approaches).

    tracking=False: independent errors of noise_m in every element set.
    tracking=True: errors as fitted element sets have them, see _tracking_fit.
    effect_hours: the same total change in altitude, delivered in this many hours.
    miss_sigma_km: error per axis of the listed miss vector; the effect follows the true miss.

    Decay follows an exponential atmosphere with day-to-day density changes, a fixed
    drag factor per object and 5% daily scatter. `effect` is added to the normalised
    decay rate of both objects for 3 days after every approach closer than effect_km.
    Approaches are Poisson in time, uniform in area out to 20 km (rate per object-day).
    """
    rng = np.random.default_rng(seed)
    steps = 24
    lead = 5 if tracking else 0  # days of tracking before the first element set
    n_t = (days + lead) * steps + 1
    h0 = rng.uniform(*alt, n_obj)
    drag = np.exp(rng.normal(0, 0.4, n_obj))
    density = np.exp(np.cumsum(rng.normal(0, 0.1, days + lead)))
    scatter = 1 + 0.05 * rng.standard_normal((n_obj, days + lead))

    # true misses out to `reach`, so that errors can also move approaches into the 20 km list
    reach = 20 + 5 * miss_sigma_km
    n_app = rng.poisson(n_obj * (days + lead) * rate_20km / 2 * (reach / 20) ** 2)
    i = rng.integers(0, n_obj, n_app)
    j = (i + rng.integers(1, n_obj, n_app)) % n_obj
    tca = rng.uniform(0, days + lead, n_app)
    miss = reach * np.sqrt(rng.random(n_app))
    speed = rng.uniform(1, 15, n_app)

    boost = np.zeros((n_obj, n_t + 1))
    close = miss <= effect_km
    for o in (i[close], j[close]):
        start = np.minimum(np.ceil(tca[close] * steps).astype(int), n_t)
        stop = np.minimum(start + effect_hours, n_t)
        np.add.at(boost, (o, start), effect * 72 / effect_hours)
        np.add.at(boost, (o, stop), -effect * 72 / effect_hours)
    boost = np.cumsum(boost, axis=1)

    h = np.empty((n_obj, n_t))
    h[:, 0] = h0
    for k in range(n_t - 1):
        d = k // steps
        density_height = np.maximum(h[:, k], 250)  # keeps re-entering objects finite
        background = 50.0 * density[d] * np.exp(-(density_height - 450) / 60)  # m/day
        rate = background * (drag * scatter[:, d] + boost[:, k])
        h[:, k + 1] = h[:, k] - rate / steps / 1000

    n_sets = int(days * sets_per_day)
    slots = (np.arange(n_sets) + rng.random((n_obj, n_sets))) / sets_per_day
    row = np.arange(n_obj)[:, None]

    def altitude(t):
        pos = (t + lead) * steps
        lo = np.minimum(pos.astype(int), n_t - 2)
        return h[row, lo] + (pos - lo) * (h[row, lo + 1] - h[row, lo])

    if tracking:
        again = rng.random(slots.shape) < 0.15  # some sets are re-issued within hours
        again[:, 0] = False
        earlier = np.roll(slots, 1, axis=1) + rng.uniform(0.02, 0.1, slots.shape)
        slots = np.sort(np.where(again, earlier, slots), axis=1)
        a = _tracking_fit(slots, altitude, days, noise_m, rng) + wake.RE_EQ
    else:
        a = altitude(slots) + wake.RE_EQ + rng.normal(0, noise_m / 1000, slots.shape)

    norad = 10000 + np.arange(n_obj)
    elements = pd.DataFrame(
        {
            "norad": np.repeat(norad, n_sets),
            "t": DAY0 + slots.ravel(),
            "a_km": a.ravel(),
            "ecc": 0.001,
        }
    )
    listed = np.hypot(*(np.array([miss, 0 * miss]) + miss_sigma_km * rng.standard_normal((2, n_app))))
    approaches = pd.DataFrame(
        {
            "norad_i": norad[np.minimum(i, j)],
            "norad_j": norad[np.maximum(i, j)],
            "tca": wake.T0 + pd.to_timedelta(DAY0 - lead + tca, unit="D"),
            "miss_km": listed,
            "rel_speed_kms": speed,
        }
    )
    return elements, approaches[listed < 20].reset_index(drop=True)


def _tracking_fit(epochs, altitude, days, noise_m, rng) -> np.ndarray:
    """Altitude (km) at each epoch as a fit to tracking data would give it.

    Every element set is the end point of a straight-line fit to the radar passes (6 a day) of
    the 2-5 days before its epoch, so consecutive sets share most of their data and a real change
    is smeared. Added to that is a slowly varying error (exponential memory of 2-5 days), as from
    drag that the fit gets wrong. The two parts have SDs of about 0.6 and 0.8 of noise_m.
    """
    n_obj, n_sets = epochs.shape
    memory = rng.uniform(2, 5, (n_obj, 1))
    passes = np.sort(rng.uniform(-5, days, (n_obj, 6 * (days + 5))), axis=1)
    seen = altitude(passes) + rng.normal(0, 1.4 * noise_m / 1000, passes.shape)
    fit = np.empty_like(epochs)
    slow = np.empty_like(epochs)
    slow[:, 0] = rng.standard_normal(n_obj)
    for k in range(n_sets):
        age = epochs[:, k : k + 1] - passes
        used = (age >= 0) & (age <= memory)
        n = np.maximum(used.sum(axis=1), 1)
        mean_age = (used * age).sum(axis=1) / n
        mean_h = (used * seen).sum(axis=1) / n
        d_age = used * (age - mean_age[:, None])
        slope = (d_age * seen).sum(axis=1) / np.maximum((d_age * d_age).sum(axis=1), 1e-9)
        fit[:, k] = mean_h - slope * mean_age
        if k:
            keep = np.exp(-(epochs[:, k] - epochs[:, k - 1]) / memory[:, 0])
            slow[:, k] = keep * slow[:, k - 1] + np.sqrt(1 - keep**2) * rng.standard_normal(n_obj)
    return fit + 0.8 * noise_m / 1000 * slow


def _checksum(line: str) -> str:
    return line + str(sum(int(c) if c.isdigit() else c == "-" for c in line) % 10)


def to_tles(elements: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Write elements as TLE text, with random orbit planes and phases per object."""
    rng = np.random.default_rng(seed)
    ids, obj = np.unique(elements["norad"], return_inverse=True)
    inc = np.round(rng.uniform(40, 100, len(ids)), 4)[obj]
    raan = rng.uniform(0, 360, len(ids))[obj]
    phase = rng.uniform(0, 360, len(ids))[obj]
    a, ecc = elements["a_km"].to_numpy(), elements["ecc"].to_numpy()

    n = wake.KE / (a / wake.RE72) ** 1.5  # rad/min, then invert the Kozai conversion
    for _ in range(4):
        n = n * (wake.brouwer_sma(n, ecc, np.radians(inc)) / a) ** 1.5
    rev_day = n * 1440 / (2 * np.pi)
    t = elements["t"].to_numpy()
    mean_anomaly = (phase + 360 * rev_day * (t - DAY0)) % 360

    # epoch to the 1e-8 day precision of the TLE format
    whole = np.floor(t).astype(int)
    frac = np.round((t - whole) * 1e8).astype(int)
    whole, frac = whole + frac // 10**8, frac % 10**8
    date = pd.Timestamp("2000-01-01") + pd.to_timedelta(whole, unit="D")
    epoch = (date + pd.to_timedelta(frac * 864, unit="us")).tz_localize("UTC")

    l1, l2 = [], []
    for k in range(len(t)):
        doy = f"{date[k].dayofyear:03d}.{frac[k]:08d}"
        l1.append(
            _checksum(
                f"1 {elements['norad'].iat[k]:05d}U 20001A   {date[k].year % 100:02d}{doy} "
                " .00000000  00000-0  10000-3 0  999"
            )
        )
        l2.append(
            _checksum(
                f"2 {elements['norad'].iat[k]:05d} {inc[k]:8.4f} {raan[k]:8.4f} "
                f"{round(ecc[k] * 1e7):07d}   0.0000 {min(mean_anomaly[k], 359.9999):8.4f} "
                f"{rev_day[k]:11.8f}    1"
            )
        )
    return pd.DataFrame(
        {
            "norad": elements["norad"].to_numpy(),
            "epoch": epoch,
            "TLE_LINE1": l1,
            "TLE_LINE2": l2,
        }
    )
