"""observatory.screening against a brute-force search on random and awkward orbits (offline)."""
import numpy as np
import pandas as pd
import pytest
from sgp4.api import Satrec, WGS72

from observatory import config as C
from observatory.screening import _satrec_array, refine, screen
from test_sentinel import make_tle, rv2coe

EPOCH = pd.Timestamp("2026-01-01")
JD0 = EPOCH.to_julian_date()


def catalogue(orbits):
    """orbits: (a km, e, i, raan, argp, M in deg)."""
    rows = []
    for k, (a, e, i, O, w, M) in enumerate(orbits):
        l1, l2 = make_tle(10000 + k, EPOCH, a, e, i, O % 360, w % 360, M % 360)
        rows.append(dict(norad=10000 + k, l1=l1, l2=l2, jd=JD0, perigee_km=a * (1 - e) - C.RE_KM, apogee_km=a * (1 + e) - C.RE_KM,
                         name=str(k), type="PAYLOAD", rcs="MEDIUM"))
    return pd.DataFrame(rows)


def brute(cat, hours, d_km, dt=2.0):
    """Every local minimum of range below d_km from a 2-s scan of all pairs."""
    sa, sats, _ = _satrec_array(cat)
    t = np.arange(-20, hours * 3600 + 20, dt)
    e, r, _ = sa.sgp4(np.full(len(t), JD0), t / 86400)
    r[e != 0] = np.nan
    out = []
    for a in range(len(cat)):
        d = np.sqrt(((r[a + 1:] - r[a]) ** 2).sum(2))
        for k in np.where(np.nanmin(d, axis=1) < d_km + 20)[0]:
            x = d[k]
            for q in np.where((x[1:-1] < x[:-2]) & (x[1:-1] <= x[2:]) & (x[1:-1] < d_km + 20))[0] + 1:
                z = refine(sats[a], sats[a + 1 + k], JD0 + t[q] / 86400, 2 * dt)
                s = (z["tca"] - EPOCH).total_seconds()
                if z["local_min"] and z["miss_km"] <= d_km and 0 <= s <= hours * 3600:
                    out.append((10000 + a, 10001 + a + k, s, z["miss_km"], z["vrel_kms"]))
    return pd.DataFrame(out, columns=["i", "j", "s", "miss", "vrel"])


def missed(truth, ev, tol_s):
    s = (ev.tca - EPOCH).dt.total_seconds() if len(ev) else pd.Series(dtype=float)
    return [t for t in truth.itertuples() if not (len(ev) and ((ev.i == t.i) & (ev.j == t.j) & ((s - t.s).abs() < tol_s)).any())]


def leo(rng, n):
    U = rng.uniform
    return [(C.RE_KM + U(300, 1200), U(0, 0.01), U(0, 140), U(0, 360), U(0, 360), U(0, 360)) for _ in range(n)]


def test_random_leo_set():
    cat = catalogue(leo(np.random.default_rng(1), 200))
    ev, _ = screen(cat, EPOCH, hours=4, d_km=25)
    truth = brute(cat, 4, 25)
    assert len(truth) >= 5 and not missed(truth, ev, 1.0)


def test_random_high_eccentricity_set():
    rng = np.random.default_rng(3)
    U = rng.uniform
    heo = [((C.RE_KM + U(150, 900)) / (1 - e), e, U(0, 120), U(0, 360), U(0, 360), U(-3, 3)) for e in U(0.3, 0.74, 90)]
    cat = catalogue(heo + leo(rng, 130))
    ev, _ = screen(cat, EPOCH, hours=4, d_km=50)
    truth = brute(cat, 4, 50)
    assert len(truth) >= 10 and not missed(truth, ev, 1.0)


def head_on(tca_s):
    """An object at the perigee of a transfer orbit meets a circular orbit head-on at tca_s: 17.8 km/s."""
    rp, e = C.RE_KM + 400, 0.72
    a = rp / (1 - e)
    n = np.degrees(np.sqrt(C.MU / a ** 3))
    l = make_tle(1, EPOCH, a, e, 30, 50, 80, (-n * tca_s) % 360)
    _, r, v = Satrec.twoline2rv(*l, WGS72).sgp4(JD0, tca_s / 86400)
    r, v = np.array(r), np.array(v)
    W = np.cross(r, v)
    a2, e2, i2, O2, w2, M2 = rv2coe(r + 0.5 * W / np.linalg.norm(W), -v / np.linalg.norm(v) * np.sqrt(C.MU / np.linalg.norm(r)))
    return catalogue([(a, e, 30, 50, 80, -n * tca_s), (a2, max(e2, 1e-6), i2, O2, w2, M2 - np.degrees(np.sqrt(C.MU / a2 ** 3)) * tca_s)])


@pytest.mark.parametrize("offset_s", [1, 5, 10, 11, 15])
def test_fastest_encounters_are_found_wherever_they_fall_between_steps(offset_s):
    """Steps are 20 s apart: at 10 s from both neighbours the pair is 178 km apart."""
    cat = head_on(1000.0 + offset_s)
    truth = brute(cat, 0.5, 10)
    assert len(truth) == 1 and truth.vrel[0] > 17
    ev, _ = screen(cat, EPOCH, hours=0.5, d_km=10)
    assert not missed(truth, ev, 1.0), f"missed an approach of {truth.miss[0]:.1f} km at {truth.vrel[0]:.1f} km/s"


def clusters(spread, seed=1):
    """12 orbits with 6 objects each on nearly the same path."""
    rng = np.random.default_rng(seed)
    U, g = rng.uniform, rng.normal
    base = [(C.RE_KM + U(450, 600), U(0.0001, 0.003), U(30, 98), U(0, 360), U(0, 360), U(0, 360)) for _ in range(12)]
    return catalogue([(a + g(0, 20 * spread), abs(e + g(0, 0.01 * spread)), i + g(0, spread), O + g(0, spread), w, M + g(0, 4 * spread))
                      for a, e, i, O, w, M in base for _ in range(6)])


@pytest.mark.parametrize("spread", [0.0005, 0.005, 0.05])
def test_nearly_co_orbital_pairs_are_reported_as_approach_or_as_co_orbiting(spread):
    cat = clusters(spread)
    ev, _ = screen(cat, EPOCH, hours=3, d_km=5)
    listed = {(min(q["i"], q["j"]), max(q["i"], q["j"])) for q in ev.attrs["coorbiting"]}
    lost = [t for t in missed(brute(cat, 3, 5), ev, 3.0) if (t.i, t.j) not in listed]
    assert not lost


def test_time_of_closest_approach_of_slow_pairs():
    """min_vrel=0 (the TraCSS test set): a run of candidates around one shallow minimum is merged into its first."""
    cat = clusters(0.005)
    truth = brute(cat, 3, 5)
    truth = truth[truth.vrel < 0.01]
    ev, _ = screen(cat, EPOCH, hours=3, d_km=5, min_vrel=0.0)
    lost = missed(truth, ev, 5.0)
    assert len(truth) > 50 and len(lost) <= 0.02 * len(truth), f"{len(lost)} of {len(truth)} more than 5 s off"
