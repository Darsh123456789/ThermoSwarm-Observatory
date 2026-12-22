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
):
    """Return (elements, approaches).

    Decay follows an exponential atmosphere with day-to-day density changes, a fixed
    drag factor per object and 5% daily scatter. `effect` is added to the normalised
    decay rate of both objects for 3 days after every approach closer than effect_km.
    Approaches are Poisson in time, uniform in area out to 20 km (rate per object-day).
    """
    rng = np.random.default_rng(seed)
    steps = 24
    n_t = days * steps + 1
    h0 = rng.uniform(*alt, n_obj)
    drag = np.exp(rng.normal(0, 0.4, n_obj))
    density = np.exp(np.cumsum(rng.normal(0, 0.1, days)))
    scatter = 1 + 0.05 * rng.standard_normal((n_obj, days))

    n_app = rng.poisson(n_obj * days * rate_20km / 2)
    i = rng.integers(0, n_obj, n_app)
    j = (i + rng.integers(1, n_obj, n_app)) % n_obj
    tca = rng.uniform(0, days, n_app)
    miss = 20 * np.sqrt(rng.random(n_app))
    speed = rng.uniform(1, 15, n_app)

    boost = np.zeros((n_obj, n_t + 1))
    close = miss <= effect_km
    for o in (i[close], j[close]):
        start = np.minimum(np.ceil(tca[close] * steps).astype(int), n_t)
        stop = np.minimum(start + 3 * steps, n_t)
        np.add.at(boost, (o, start), effect)
        np.add.at(boost, (o, stop), -effect)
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
    pos = slots * steps
    lo = np.minimum(pos.astype(int), n_t - 2)
    row = np.arange(n_obj)[:, None]
    true_h = h[row, lo] + (pos - lo) * (h[row, lo + 1] - h[row, lo])
    a = true_h + wake.RE_EQ + rng.normal(0, noise_m / 1000, true_h.shape)

    norad = 10000 + np.arange(n_obj)
    elements = pd.DataFrame(
        {
            "norad": np.repeat(norad, n_sets),
            "t": DAY0 + slots.ravel(),
            "a_km": a.ravel(),
            "ecc": 0.001,
        }
    )
    approaches = pd.DataFrame(
        {
            "norad_i": norad[np.minimum(i, j)],
            "norad_j": norad[np.maximum(i, j)],
            "tca": wake.T0 + pd.to_timedelta(DAY0 + tca, unit="D"),
            "miss_km": miss,
            "rel_speed_kms": speed,
        }
    )
    return elements, approaches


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
