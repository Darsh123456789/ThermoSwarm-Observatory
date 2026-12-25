"""Cross-check published manoeuvre records against semi-major-axis steps in the precise orbits.

    python scripts/cross_check_manoeuvres.py [--start 2026-10-01] [--end 2026-12-01] [--sats 41335,46984]
                                             [--source auto|cdse|cddis] [--strict]

Default: all satellites with both records and orbits, from 80 to 25 days ago (final orbits are late).

Method. The osculating semi-major axis swings by kilometres every orbit, while a routine burn changes it by
metres. In the rotating Earth frame, however, J = v^2/2 - (omega x r)^2/2 - U(r) is constant for any static
gravity field U (EGM96 to degree 20 here), so what remains is drag, tides and burns. Around every recorded
burn, or group of burns less than two revolutions apart, a trend, a step and two harmonics of the orbit are
fitted to three revolutions of J on each side. The step is expressed in metres of semi-major axis: the change
that an along-track burn with the same step in J would make. The recorded delta-v (all three components) is
turned into the same quantity with the orbit's own position and velocity, so the two compare directly.
Burns of one group are compared by their sum; timing is checked only for single burns.
The same fit slides over burn-free time: its scatter sets the detection limit of each satellite, and its
outliers are steps without a record.

Status of each event
    agree            step and record match
    size_differs     both exist, the size does not match
    time_differs     the step is there, but not at the recorded time
    not_seen         the record predicts a step above the limit and the orbit shows none
    unrecorded       a step in the orbit without a record
    too_small        the record predicts less than the limit: cannot be tested
    time_only_seen   the record has no delta-v and the orbit shows a step at that time
    time_only_unseen the record has no delta-v and the orbit shows no step (it may be small or cross-track)
    no_orbit         the precise orbit does not cover the event
Disagreements are size_differs, time_differs, not_seen and unrecorded.

Writes store/truth/manoeuvre_crosscheck.csv and .json: derived numbers only, no element sets. Exit code 1 if a
satellite could not be processed, or with --strict if there is a disagreement."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                        # noqa: E402
from observatory import manoeuvre_truth as M                               # noqa: E402
from observatory import predictor as P                                     # noqa: E402
from observatory import truth_extra as te                                  # noqa: E402

MU, OMEGA = P.MU, P.OMEGA
SPIN = np.array([0.0, 0.0, OMEGA])
D1 = np.array([1 / 280, -4 / 105, 1 / 5, -4 / 5, 0.0, 4 / 5, -1 / 5, 4 / 105, -1 / 280])  # 8th-order d/dt
HALF_REVS = 3.0                       # fit window on each side, revolutions
MIN_REVS = 1.0                        # shortest usable side
GROUP_REVS = 2.0                      # burns closer than this are compared as one event
SCAN_S = 600.0                        # spacing of the search for unrecorded steps
FLOOR_M = 0.5                         # never claim a step smaller than this
K_SIGMA = 6.0                         # detection limit in units of the burn-free scatter
REL_TOL = 0.10                        # relative size tolerance
DISAGREE = ("size_differs", "time_differs", "not_seen", "unrecorded")


def potential(r, nmax=P.GRAVITY_DEGREE):
    """EGM96 potential (km^2/s^2, positive) at Earth-fixed positions r (N x 3, km)."""
    r = np.asarray(r, float)
    if len(r) > 20000:
        return np.concatenate([potential(c, nmax) for c in np.array_split(r, len(r) // 20000 + 1)])
    R = P.R_EGM
    r2 = (r**2).sum(1)
    x, y, z = (R * r / r2[:, None]).T
    rho = R * R / r2
    U = np.zeros(len(r))
    Vmm, Wmm = R / np.sqrt(r2), np.zeros(len(r))
    for m in range(nmax + 1):
        if m:
            Vmm, Wmm = (2 * m - 1) * (x * Vmm - y * Wmm), (2 * m - 1) * (x * Wmm + y * Vmm)
        V1, W1, V0, W0 = Vmm, Wmm, 0.0, 0.0
        for n in range(m, nmax + 1):
            if n > m:
                a, b = (2 * n - 1) * z / (n - m), (n + m - 1) * rho / (n - m)
                V1, W1, V0, W0 = a * V1 - b * V0, a * W1 - b * W0, V1, W1
            U += P.CNM[n, m] * V1 + P.SNM[n, m] * W1
    return P.GM_EGM / R * U


def orbit_states(orbit):
    """Earth-fixed states and J from a t, x, y, z orbit in metres.

    Returns t (s from the first epoch), r (km), v (km/s), J (km^2/s^2) and the sampling step (s). Orbits
    sampled faster than 30 s are thinned; points within four steps of a gap are lost."""
    t = (orbit["t"] - orbit["t"].iloc[0]).dt.total_seconds().to_numpy()
    r = orbit[["x", "y", "z"]].to_numpy(float) / 1e3
    step = float(np.median(np.diff(t)))
    every = max(1, int(round(30.0 / step)))
    out = []
    for run in np.split(np.arange(len(t)), np.flatnonzero(np.abs(np.diff(t) - step) > 1e-3) + 1):
        run = run[::every]
        if len(run) < len(D1):
            continue
        v = np.stack([np.convolve(r[run, k], D1[::-1], "valid") for k in range(3)], 1) / (step * every)
        out.append((t[run][4:-4], r[run][4:-4], v))
    if not out:
        raise te.TruthError("the orbit has no uninterrupted stretch long enough to differentiate")
    t, r, v = (np.concatenate(x) for x in zip(*out, strict=True))
    J = 0.5 * (v**2).sum(1) - 0.5 * OMEGA**2 * (r[:, 0]**2 + r[:, 1]**2) - potential(r)
    return t, r, v, J, step * every


def rtn_effect(r, v):
    """dJ per unit delta-v along R, T, N, and metres of semi-major axis per unit of J.

    An impulse dv changes J by v_rel . dv, v_rel being the Earth-fixed velocity."""
    vi = v + np.cross(SPIN, r)
    R = r / np.linalg.norm(r, axis=1)[:, None]
    N = np.cross(r, vi)
    N /= np.linalg.norm(N, axis=1)[:, None]
    T = np.cross(N, R)
    w = np.stack([(v * e).sum(1) for e in (R, T, N)], 1)
    speed2 = (vi**2).sum(1)
    a = 1 / (2 / np.linalg.norm(r, axis=1) - speed2 / MU)
    return w, 2e3 * a**2 / MU * (vi * T).sum(1) / w[:, 1]


class StepFinder:
    """Fits steps in J(t); all results in metres of semi-major axis."""

    def __init__(self, orbit):
        self.t, self.r, self.v, J, self.step = orbit_states(orbit)
        self.w, scale = rtn_effect(self.r, self.v)
        self.scale = float(np.median(scale))
        self.y = (J - np.median(J)) * self.scale
        a = float(np.median(np.linalg.norm(self.r, axis=1)))
        self.period = 2 * np.pi * np.sqrt(a**3 / MU)
        self.guard = 5 * self.step

    def _design(self, t, tc):
        ph = 2 * np.pi * (t - tc) / self.period
        return np.c_[np.ones(len(t)), ph, np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)]

    def fit(self, a, b, walls=()):
        """Step across [a, b] (s). walls: other event intervals that the fit window must not reach.

        Returns None without MIN_REVS of nearly complete data on both sides, else a dict: step (m),
        revs (length of the shorter side), t, resid (data minus everything but the step), kink_ratio
        (rss of the step model / rss of a change of slope at the same place)."""
        lo, hi = a - self.guard - HALF_REVS * self.period, b + self.guard + HALF_REVS * self.period
        for wa, wb in walls:
            if wb <= a:
                lo = max(lo, wb + self.guard)
            if wa >= b:
                hi = min(hi, wa - self.guard)
        i0, i1, i2, i3 = np.searchsorted(self.t, [lo, a - self.guard, b + self.guard, hi])
        need = MIN_REVS * self.period / self.step
        for n, length in ((i1 - i0, a - self.guard - lo), (i3 - i2, hi - b - self.guard)):
            if n < 0.95 * need or n < 0.7 * length / self.step:
                return None
        k = np.r_[i0:i1, i2:i3]
        t, y, tc = self.t[k], self.y[k], (a + b) / 2
        base, side = self._design(t, tc), (t > tc).astype(float)
        keep = np.ones(len(t), bool)
        for _ in range(4):
            X = np.c_[base, side]
            c = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
            res = y - X @ c
            s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-9
            keep = np.abs(res) < 4 * s
        Xk = np.c_[base, np.maximum(t - tc, 0) / self.period]
        rk = (y - Xk @ np.linalg.lstsq(Xk[keep], y[keep], rcond=None)[0])[keep]
        j = np.arange(i0, i3)
        return dict(step=float(c[-1]), revs=min(a - lo, hi - b) / self.period, t=self.t[j],
                    resid=self.y[j] - self._design(self.t[j], tc) @ c[:-1],
                    kink_ratio=float((res[keep]**2).sum() / max((rk**2).sum(), 1e-12)))

    def expected(self, burns):
        """Predicted step (m) of recorded burns, and the part due to their cross-track component."""
        total = cross = 0.0
        for b in burns:
            tq = np.linspace(b["a"], b["b"], 11)
            w = np.stack([np.interp(tq, self.t, self.w[:, k]) for k in range(3)], 1).mean(0)
            part = w * np.array(b["dv"]) * 1e-3 * self.scale
            total, cross = total + part.sum(), cross + part[2]
        return float(total), float(cross)

    def scan(self, walls):
        """Steps fitted on a regular grid, clear of all walls: arrays t, step, revs, kink_ratio."""
        rows = []
        for tq in np.arange(self.t[0], self.t[-1], SCAN_S):
            if any(wa - self.guard <= tq <= wb + self.guard for wa, wb in walls):
                continue
            f = self.fit(tq, tq, walls)
            if f:
                rows.append((tq, f["step"], f["revs"], f["kink_ratio"]))
        return np.array(rows, float).reshape(-1, 4)


def step_time(f, step):
    """Time at which the fitted step is half complete (s), or None if it is not crossed."""
    y = f["resid"] / step - 0.5
    k = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if not len(k):
        return None
    mid = np.argmin([np.abs(np.r_[y[:i + 1] > 0, y[i + 1:] < 0]).sum() for i in k])
    i = k[mid]
    return float(f["t"][i] - y[i] * (f["t"][i + 1] - f["t"][i]) / (y[i + 1] - y[i]))


def compare(orbit, records, start=None, end=None):
    """Compare burn records with one satellite's orbit. Returns (events DataFrame, summary dict)."""
    S = StepFinder(orbit)
    epoch = orbit["t"].iloc[0]
    start, end = (pd.Timestamp(x) if x is not None else d
                  for x, d in ((start, epoch), (end, orbit["t"].iloc[-1])))
    sec = lambda x: (x - epoch).total_seconds()                            # noqa: E731
    burns = [dict(a=sec(b.start_utc), b=sec(b.end_utc), dv=(b.dv_r_ms, b.dv_t_ms, b.dv_n_ms), source=b.source)
             for b in records.sort_values("start_utc").itertuples()]
    groups = []
    for b in burns:
        if groups and b["a"] - max(q["b"] for q in groups[-1]) < GROUP_REVS * S.period:
            groups[-1].append(b)
        else:
            groups.append([b])
    walls = [(g[0]["a"], max(b["b"] for b in g)) for g in groups]

    # Unrecorded steps: strongest first; each becomes a wall and the rest is searched again.
    grid = S.scan(walls)
    clear = grid[grid[:, 2] > HALF_REVS - 0.1] if len(grid) else grid
    sample = clear if len(clear) >= 20 else grid
    med = np.median(sample[:, 1]) if len(sample) else 0.0
    sigma = 1.4826 * float(np.median(np.abs(sample[:, 1] - med))) if len(sample) else np.nan
    limit = max(FLOOR_M, K_SIGMA * sigma) if np.isfinite(sigma) else np.nan
    found = []
    while len(grid) and np.isfinite(limit) and len(found) < 50:
        ok = (np.abs(grid[:, 1]) > limit * np.maximum(1, HALF_REVS / grid[:, 2])**1.5) & (grid[:, 3] < 0.7)
        if not ok.any():
            break
        tq = grid[np.argmax(np.where(ok, np.abs(grid[:, 1]), 0)), 0]
        near = np.abs(grid[:, 0] - tq) < (HALF_REVS + 0.2) * S.period
        f = S.fit(tq, tq, walls + found)
        t_step = step_time(f, f["step"]) if f else None
        found.append((t_step if t_step is not None and abs(t_step - tq) < S.period else tq,) * 2)
        grid = grid[~near]

    rows = []
    row = lambda **k: rows.append(k)                                       # noqa: E731
    stamp = lambda x: epoch + pd.Timedelta(round(x, 3), "s")               # noqa: E731
    for g, (a, b) in zip(groups, walls, strict=True):
        f = S.fit(a, b, [w for w in walls + found if w != (a, b)])
        known = np.isfinite([q["dv"] for q in g]).all()
        rec = dict(start_utc=stamp(a), end_utc=stamp(b), burns=len(g), source=g[0]["source"],
                   dv_t_ms=float(sum(q["dv"][1] for q in g)), dv_n_ms=float(sum(q["dv"][2] for q in g)),
                   recorded_da_m=np.nan, cross_track_da_m=np.nan, orbit_da_m=np.nan, time_error_s=np.nan,
                   limit_m=limit)
        if known:
            rec["recorded_da_m"], rec["cross_track_da_m"] = S.expected(g)
        if f is None or not np.isfinite(limit):
            row(**rec, status="no_orbit")
            continue
        rec["orbit_da_m"] = obs = f["step"]
        rec["limit_m"] = lim = limit * max(1.0, HALF_REVS / f["revs"])**1.5
        want = rec["recorded_da_m"]
        if not known:
            row(**rec, status="time_only_seen" if abs(obs) > lim else "time_only_unseen")
            continue
        if len(g) == 1 and abs(obs) > 10 * lim:
            ts = step_time(f, obs)
            rec["time_error_s"] = np.nan if ts is None else ts - (a + b) / 2
        if abs(want) < lim and abs(obs) < lim:
            status = "too_small"
        elif abs(obs - want) > max(lim, REL_TOL * abs(want)):
            status = "not_seen" if abs(obs) < lim else "size_differs"
        elif abs(rec["time_error_s"]) > 1.5 * S.step + 0.1 * (b - a):
            status = "time_differs"
        else:
            status = "agree"
        row(**rec, status=status)
    for w in found:
        f = S.fit(*w, [x for x in walls + found if x != w])
        if f and abs(f["step"]) > limit:
            row(start_utc=stamp(w[0]), end_utc=stamp(w[1]), burns=0, source="", dv_t_ms=np.nan, dv_n_ms=np.nan,
                recorded_da_m=np.nan, cross_track_da_m=np.nan, orbit_da_m=f["step"], time_error_s=np.nan,
                limit_m=limit, status="unrecorded")
    cols = ["start_utc", "end_utc", "burns", "dv_t_ms", "dv_n_ms", "recorded_da_m", "cross_track_da_m", "orbit_da_m",
            "time_error_s", "limit_m", "status", "source"]
    E = pd.DataFrame(rows, columns=cols)
    E = E[(E.end_utc >= start) & (E.start_utc <= end)].sort_values("start_utc").reset_index(drop=True)

    # A cross-track burn off the poles changes J in proportion to its sign, which tests the N convention.
    q = E[(E.cross_track_da_m.abs() > 5 * E.limit_m) & E.orbit_da_m.notna()]
    plus = (q.orbit_da_m - q.recorded_da_m).abs()
    minus = (q.orbit_da_m - (q.recorded_da_m - 2 * q.cross_track_da_m)).abs()
    span = (orbit["t"].iloc[-1] - epoch).total_seconds()
    summary = dict(orbit_first=str(epoch), orbit_last=str(orbit["t"].iloc[-1]), sampling_s=S.step,
                   orbit_coverage=round(min(1.0, len(S.t) * S.step / max(span, 1)), 3),
                   scatter_m=sigma, limit_m=limit, status=E.status.value_counts().to_dict(),
                   disagreements=int(E.status.isin(DISAGREE).sum()),
                   cross_track_sign=dict(tested=len(q), as_assumed=int((plus < minus).sum())))
    return E, summary


def load_orbit(norad, a, b, source):
    if source == "auto":
        return te.get_truth(norad, a, b)
    want = source.upper()
    for src, product in (te.EXTRA_TRUTH_SATS[norad][1:], te._FALLBACK_SOURCES.get(norad, ("", ""))):
        if src == want:
            d = te._LOADERS[src](product, norad, a, b)
            return d[d["t"].between(a, b)].reset_index(drop=True)
    raise te.TruthUnavailableError(f"{norad} has no {want} orbits")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    today = pd.Timestamp.now("UTC").tz_localize(None).floor("D")
    ap.add_argument("--start", default=today - pd.Timedelta(days=80), type=pd.Timestamp)
    ap.add_argument("--end", default=today - pd.Timedelta(days=25), type=pd.Timestamp)
    ap.add_argument("--sats", default="", help="comma-separated NORAD IDs (default: all)")
    ap.add_argument("--source", default="auto", choices=("auto", "cdse", "cddis"))
    ap.add_argument("--strict", action="store_true", help="exit code 1 if anything disagrees")
    ap.add_argument("--out", default=C.STORE / "truth" / "manoeuvre_crosscheck", type=Path)
    o = ap.parse_args(argv)
    if o.end <= o.start:
        ap.error("--end must be after --start")
    sats = [int(x) for x in o.sats.split(",") if x] or [n for n in M.MANOEUVRE_SATS if n in te.EXTRA_TRUTH_SATS]
    pad = pd.Timedelta(hours=8)
    events, summary, failed = [], {}, 0
    for n in sats:
        name = M.MANOEUVRE_SATS.get(n, (str(n),))[0]
        try:
            rec = M.get_manoeuvres(n, o.start - pad, o.end + pad)
            orbit = load_orbit(n, o.start - pad, o.end + pad, o.source)
            if orbit.empty:
                summary[name] = dict(norad=n, error="no precise orbit published for this period",
                                     records=len(rec))
                print(f"{name}: no precise orbit for this period ({len(rec)} burns recorded)", flush=True)
                continue
            E, s = compare(orbit, rec, o.start, o.end)
            last = rec.attrs["last_record_utc"]
            E["note"] = np.where((E.status == "unrecorded") & (E.start_utc > last), "after the file's last record", "")
            summary[name] = dict(norad=n, records_file_ends=str(last), records_skipped=rec.attrs["skipped"], **s)
            events.append(E.assign(norad=n, name=name))
            print(f"{name}: {s['status']}, limit {s['limit_m']:.2f} m, orbit coverage {s['orbit_coverage']:.0%}")
            bad = E[E.status.isin(DISAGREE)]
            if len(bad):
                print(bad[["start_utc", "recorded_da_m", "orbit_da_m", "time_error_s", "status", "note"]]
                      .to_string(index=False, float_format="%.2f"), flush=True)
        except (te.TruthError, OSError, ValueError, KeyError) as ex:
            failed += 1
            summary[name] = dict(norad=n, error=f"{type(ex).__name__}: {str(ex)[:300]}")
            print(f"{name}: {summary[name]['error']}", flush=True)
    E = pd.concat(events, ignore_index=True) if events else pd.DataFrame(columns=["norad", "name", "status"])
    lead = ["norad", "name"]
    E = E[lead + [c for c in E if c not in lead]]
    o.out.parent.mkdir(parents=True, exist_ok=True)
    E.to_csv(o.out.with_suffix(".csv"), index=False, float_format="%.5f")
    res = dict(period=[str(o.start), str(o.end)], source=o.source, disagreements=int(E.status.isin(DISAGREE).sum()),
               failed=failed, satellites=summary)
    res = json.loads(json.dumps(res, default=float), parse_constant=lambda _: None)
    o.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(f"{len(E)} events, {res['disagreements']} disagreements, {failed} satellites failed")
    return int(failed > 0 or (o.strict and res["disagreements"] > 0))


if __name__ == "__main__":
    sys.exit(main())
