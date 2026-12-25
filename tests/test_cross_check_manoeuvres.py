"""scripts/cross_check_manoeuvres.py on numerically integrated orbits with known burns (offline).

The simulated truth is deliberately not the model used in the analysis: it has drag with a day-night
variation, the Moon's tide, gravity terms of degree 15-20 altered by 20%, 1 mm rounding and centimetre
offsets between daily arcs, as in the published files."""
import json
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cross_check_manoeuvres as X                                        # noqa: E402

from observatory import predictor as P                                    # noqa: E402

T0 = pd.Timestamp("2026-10-01")
W = P.OMEGA


@nb.njit
def _acc(t, s, burns, drag, V, Q):
    r, v = s[:3], s[3:]
    a = np.array(P._grav_bf(r[0], r[1], r[2], 20, V, Q))
    b = np.array(P._grav_bf(r[0], r[1], r[2], 14, V, Q))
    a = a + 0.2 * (a - b)
    a[0] += 2 * W * v[1] + W * W * r[0]
    a[1] += -2 * W * v[0] + W * W * r[1]
    rn = np.sqrt((r**2).sum())
    a -= drag * (1 + 0.5 * r[0] / rn) * np.sqrt((v**2).sum()) * v
    ang = 1.0 + (2.66e-6 - W) * t
    m = 384400.0 * np.array([np.cos(ang) * 0.95, np.sin(ang) * 0.95, 0.3])
    d = m - r
    a += P.MU_MOON * (d / np.sqrt((d**2).sum())**3 - m / np.sqrt((m**2).sum())**3)
    for k in range(len(burns)):
        if burns[k, 0] <= t < burns[k, 1]:
            vi = np.array([v[0] - W * r[1], v[1] + W * r[0], v[2]])
            R = r / rn
            N = np.array([r[1] * vi[2] - r[2] * vi[1], r[2] * vi[0] - r[0] * vi[2], r[0] * vi[1] - r[1] * vi[0]])
            N /= np.sqrt((N**2).sum())
            T = np.array([N[1] * R[2] - N[2] * R[1], N[2] * R[0] - N[0] * R[2], N[0] * R[1] - N[1] * R[0]])
            a += (burns[k, 2] * R + burns[k, 3] * T + burns[k, 4] * N) / (burns[k, 1] - burns[k, 0]) * 1e-3
    return np.concatenate((v, a))


@nb.njit
def _run(s, n, h, burns, drag, every):
    V, Q = np.zeros((22, 22)), np.zeros((22, 22))
    out = np.zeros((n // every + 1, 3))
    out[0] = s[:3]
    for i in range(n):
        t = i * h
        k1 = _acc(t, s, burns, drag, V, Q)
        k2 = _acc(t + h / 2, s + h / 2 * k1, burns, drag, V, Q)
        k3 = _acc(t + h / 2, s + h / 2 * k2, burns, drag, V, Q)
        k4 = _acc(t + h - 1e-9, s + h * k3, burns, drag, V, Q)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (i + 1) % every == 0:
            out[(i + 1) // every] = s[:3]
    return out


def simulate(burns, days=4.0, a=7191.0, inc=98.65, drag=2e-13, step=60, seed=1):
    """Orbit t, x, y, z (m). burns: (start s, length s, dv_r, dv_t, dv_n in m/s); times multiples of 5 s."""
    v, i = np.sqrt(P.MU / a), np.radians(inc)
    r0 = np.array([a, 0.0, 0.0])
    s = np.r_[r0, v * np.array([0, np.cos(i), np.sin(i)]) - np.cross([0, 0, W], r0)]
    B = np.array([(b[0], b[0] + b[1], *b[2:]) for b in burns], float).reshape(-1, 5)
    r = _run(s, int(days * 86400 / 5), 5.0, B, drag, step // 5) * 1e3
    day = (np.arange(len(r)) * step // 86400).astype(int)
    r = r + np.random.default_rng(seed).normal(0, 0.01, (day.max() + 1, 3))[day]
    t = T0 + pd.to_timedelta(np.arange(len(r)) * step, unit="s")
    return pd.DataFrame({"t": t.as_unit("ns"), "x": r[:, 0].round(3), "y": r[:, 1].round(3), "z": r[:, 2].round(3)})


def records(burns):
    t = lambda s: T0 + pd.Timedelta(round(s), "s")                           # noqa: E731
    return pd.DataFrame([(t(b[0]), t(b[0] + b[1]), *b[2:], "test") for b in burns],
                        columns=["start_utc", "end_utc", "dv_r_ms", "dv_t_ms", "dv_n_ms", "source"])


D = 86400
SMALL = (0.9 * D, 15, 0.0001, 0.004, 0.001)                                # like a routine Sentinel-6 burn
INCL = (1.9 * D, 600, -0.001, 0.015, 1.5)                                  # like a Sentinel-3 inclination burn
PAIR = [(2.9 * D, 20, 0.0, -0.030, 0.0), (2.9 * D + 8000, 90, 0.0, 0.041, 0.001)]


@pytest.fixture(scope="module")
def orbit():
    return simulate([SMALL, INCL, *PAIR])


def test_potential_is_the_integral_of_the_predictor_acceleration():
    V, Q, h = np.zeros((22, 22)), np.zeros((22, 22)), 1e-2
    for r in np.array([[7000.0, 1200, -800], [-3000, 2000, 6300]]):
        grad = [np.diff(X.potential(np.array([r - h * e, r + h * e])))[0] / (2 * h) for e in np.eye(3)]
        np.testing.assert_allclose(grad, P._grav_bf(*r, 20, V, Q), atol=2e-11)


def test_true_records_agree(orbit):
    E, s = X.compare(orbit, records([SMALL, INCL, *PAIR]))
    assert E.status.tolist() == ["agree"] * 3
    assert E.burns.tolist() == [1, 1, 2]
    assert s["limit_m"] < 3 and s["disagreements"] == 0
    # 4 mm/s along-track is 2 a dv / v = 7.7 m at this altitude
    assert E.orbit_da_m[0] == pytest.approx(7.7, abs=1.5)
    assert s["cross_track_sign"] == dict(tested=1, as_assumed=1)


def test_wrong_records_are_reported(orbit):
    flipped = (*INCL[:4], -INCL[4])
    late = (PAIR[0][0] + 1800, *PAIR[0][1:])
    ghost = (1.4 * D, 15, 0.0, 0.01, 0.0)
    E, s = X.compare(orbit, records([ghost, flipped, late, PAIR[1]]))
    got = dict(zip(((E.start_utc - T0) / pd.Timedelta("1D")).round(3), E.status, strict=True))
    assert got[1.4] == "not_seen" and got[1.9] == "size_differs"
    assert s["cross_track_sign"] == dict(tested=1, as_assumed=0)
    # SMALL has no record now
    extra = E[E.status == "unrecorded"]
    assert ((extra.start_utc - T0).dt.total_seconds() - SMALL[0]).abs().min() < 300
    assert extra.orbit_da_m.iloc[0] == pytest.approx(7.7, abs=1.5)


def test_time_shift_and_missing_size():
    burn = (2.0 * D, 60, 0.0, 0.05, 0.0)
    o = simulate([burn], days=3)
    good, _ = X.compare(o, records([burn]))
    assert good.status.tolist() == ["agree"] and abs(good.time_error_s[0]) < 30
    late, _ = X.compare(o, records([(burn[0] + 240, *burn[1:])]))
    assert late.status.tolist() == ["time_differs"]
    assert late.time_error_s[0] == pytest.approx(-240, abs=30)
    blind, _ = X.compare(o, records([(*burn[:2], np.nan, np.nan, np.nan)]))
    assert blind.status.tolist() == ["time_only_seen"]


def test_quiet_orbit_and_gap():
    o = simulate([], days=3)
    E, s = X.compare(o, records([]))
    assert E.empty and s["disagreements"] == 0
    ghost = (1.5 * D, 15, 0.0, 0.01, 0.0)
    hole = o[~o.t.between(T0 + pd.Timedelta(days=1.45), T0 + pd.Timedelta(days=1.6))].reset_index(drop=True)
    E, s = X.compare(hole, records([ghost]))
    assert E.status.tolist() == ["no_orbit"]
    assert s["orbit_coverage"] < 0.97


def test_main_writes_results_and_survives_a_failing_source(orbit, monkeypatch, tmp_path):
    def recs(norad, a, b):
        if norad == 43437:
            raise X.te.DownloadError("server down")
        df = records([SMALL, INCL, *PAIR])
        df.attrs = dict(last_record_utc=df.end_utc.max(), skipped=0)
        return df

    monkeypatch.setattr(X.M, "get_manoeuvres", recs)
    monkeypatch.setattr(X.te, "get_truth", lambda *a: orbit)
    out = tmp_path / "check"
    code = X.main(["--start", "2026-10-01T08:00", "--end", "2026-10-04T12:00", "--sats", "41335,43437",
                   "--out", str(out)])
    assert code == 1                                                      # one satellite failed
    res = json.loads(out.with_suffix(".json").read_text())
    assert res["satellites"]["Sentinel-3A"]["status"] == {"agree": 3}
    assert "server down" in res["satellites"]["Sentinel-3B"]["error"]
    assert pd.read_csv(out.with_suffix(".csv")).status.tolist() == ["agree"] * 3
