"""How well does observatory/breakup_detect.py work? Synthetic break-ups, synthetic launches, real launches.

Truth and noise are not generated with the detector's own assumptions:
- fragments come from the Standard Breakup Model (size, A/m, delta-v), and only those still in orbit are used;
- the first element sets are the true mean elements plus errors in each element that reproduce the measured
  growth of catalogue errors (store/storm/standard_errmodel.json), with Student-t tails (4 degrees of
  freedom) and a quality that differs from object to object (log-normal around twice the catalogue average),
  then rounded by writing and reading a real element-set line;
- unrelated new objects are mixed in, and the real parent is missing from the catalogue in 1 event of 5.
The possible parents are the whole population: a real public catalogue (--catalog, the file the daily run
publishes on the map-data branch) or, without it, a parametric one.

usage: python scripts/breakup_detect_study.py [--catalog map/catalog.json] [--trials 40] [--jobs 2]
writes store/breakup/detect_study.json (derived numbers only)
"""
import argparse
import json
import multiprocessing
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sgp4 import exporter
from sgp4.api import WGS72, Satrec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import breakup as B                                      # noqa: E402
from observatory import breakup_detect as D                               # noqa: E402
from observatory import config as C                                       # noqa: E402

OUT = C.STORE / "breakup" / "detect_study.json"
NS, DELAYS = (5, 10, 20, 50), (1, 3, 10, 30)
N_DECOYS = 12
JD0 = D.to_jd("2026-12-22")
LAUNCHES = ("springs", "rideshare", "batch", "multi_orbit", "raising", "unrelated")
RE, MU = B.RE_WGS72, B.MU_WGS72
SPAWN = multiprocessing.get_context("spawn")          # forking a process that already runs threads can hang


# ---------------------------------------------------------------- element sets
def make_sat(jd, a, e, i, raan, argp, ma, bstar, norad=99999):
    """Satrec with SGP4 mean elements (km, rad); a is the un-Kozai'd (Brouwer) semi-major axis."""
    want = n = np.sqrt(MU / a ** 3) * 60
    tp = 2 * np.pi
    for _ in range(3):
        s = Satrec()
        s.sgp4init(WGS72, "i", int(norad), jd - 2433281.5, bstar, 0.0, 0.0, min(max(e, 1e-7), 0.9), argp % tp,
                   min(max(i, 0.0), np.pi), ma % tp, n, raan % tp)
        s.sgp4_tsince(0.0)
        n *= want / s.nm
    return s


def at_epoch(sat, jd, norad=99999):
    """The same object's element set at another epoch; None when it has decayed."""
    if sat.sgp4_tsince((jd - D.epoch_of(sat)) * 1440)[0] or sat.am * (1 - sat.em) * RE - RE < 150:
        return None
    return make_sat(jd, sat.am * RE, sat.em, sat.im, sat.Om, sat.om, sat.mm, sat.bstar, norad)


def noisy(sat, rng, factor=1.0, horizon=1.0):
    """The element set a tracking network would publish instead of the true one, as (line 1, line 2). Radial and
    normal errors are given the size measured after `horizon` days of propagation, because a change of the
    elements at epoch does not make them grow as the measured ones do."""
    a, e, i = sat.am * RE, sat.em, sat.im
    c = np.sqrt(D.SetErrors([sat]).c2[0]) * factor                          # (R,T,N) x (const, per day, per day^2)
    rad, nor = (np.sqrt(c[k, 0] ** 2 + (c[k, 1] * horizon) ** 2 + (c[k, 2] * horizon ** 2) ** 2) / a for k in (0, 2))
    t = rng.standard_t(4, size=8) / np.sqrt(2) * 1.09                       # 90% point as that of a normal
    dm = c[1, 0] / a * t[0]
    dn = c[1, 1] / a / 1440 * t[1]                                          # rad/min
    da = -2 / 3 * a * dn / (np.sqrt(MU / a ** 3) * 60)
    ex, ey = e * np.cos(sat.om) + rad * t[2], e * np.sin(sat.om) + rad * t[3]
    di, dr = nor * t[4], nor * t[5] / max(np.sin(i), 0.05)
    # drag: the B* error whose along-track effect five days back equals the measured quadratic growth
    jd = D.epoch_of(sat)
    pair = [make_sat(jd, a, e, i, sat.Om, sat.om, sat.mm, sat.bstar + d) for d in (0.0, 1e-4)]
    r, v, ok = D.states(pair, jd - 5.0)
    per = float((r[1, 0] - r[0, 0]) @ D._unit(v[0, 0])) if ok.all() else 0.0
    db = np.clip(c[1, 2] * 25 / per * 1e-4 * t[6], -0.02, 0.02) if abs(per) > 1e-3 else 0.0
    w = np.arctan2(ey, ex)
    s = make_sat(jd, a + da, np.hypot(ex, ey), i + di, sat.Om + dr, w, sat.mm + sat.om - w - dr * np.cos(i) + dm,
                 sat.bstar + db, sat.satnum)
    return exporter.export_tle(s)


def as_sat(lines):
    return Satrec.twoline2rv(*lines)


# ---------------------------------------------------------------- population of possible parents
def parametric_population(rng, n=8000):
    shells = [(500, 60, 97.5, .3, .22), (780, 90, 98.6, .4, .18), (550, 8, 53.05, .05, .22), (950, 60, 82.9, .05, .12),
              (780, 40, 74.03, .1, .08), (775, 10, 86.4, .1, .05), (1200, 10, 87.9, .05, .05), (850, 90, 71, .1, .08)]
    k = rng.choice(len(shells), n, p=[s[4] for s in shells])
    p = np.array(shells)[k]
    rows = []
    for j in range(n):
        s = make_sat(JD0 - rng.uniform(0, 1), RE + max(rng.normal(p[j, 0], p[j, 1]), 400), abs(rng.normal(0, .004)),
                     np.radians(rng.normal(p[j, 2], p[j, 3])), *rng.uniform(0, 2 * np.pi, 3), 10 ** rng.normal(-4, .4),
                     1000 + j)
        rows.append((1000 + j, *exporter.export_tle(s)))
    return pd.DataFrame(rows, columns=["norad", "l1", "l2"])


def load_catalogue(path):
    d = json.loads(Path(path).read_text())
    o = pd.DataFrame([x[:5] for x in d["objects"]], columns=["norad", "name", "type", "l1", "l2"])
    return o, d.get("source"), d.get("generated")


# ---------------------------------------------------------------- synthetic events
def parent_history(sat, t0, rng, norad, survives):
    """Noisy element sets of the parent every 0.4 to 1 day; after the event its orbit is changed."""
    rows, t = [], t0 - rng.uniform(0.05, 0.9)
    while t > t0 - 10:
        s = at_epoch(sat, t, norad)
        if s is not None:
            rows.append((norad, *noisy(s, rng)))
        t -= rng.uniform(0.4, 1.0)
    if survives:
        s = at_epoch(sat, t0 + rng.uniform(1, 3), norad)
        if s is not None:
            s = make_sat(D.epoch_of(s), s.a * RE + rng.normal(0, 3), s.ecco, s.inclo, s.nodeo, s.argpo, s.mo, s.bstar, norad)
            rows.append((norad, *noisy(s, rng)))
    return pd.DataFrame(rows, columns=["norad", "l1", "l2"])


def decoys(pop, rng, t0, delay, n):
    """Unrelated newly catalogued objects, from anywhere in the population."""
    out = []
    while len(out) < n:
        q = pop.iloc[int(rng.integers(len(pop)))]
        s = at_epoch(Satrec.twoline2rv(q.l1, q.l2), t0 + delay * rng.uniform(0.6, 1.0))
        if s is not None:
            out.append(as_sat(noisy(s, rng, 2 * np.exp(rng.normal(0, .4)), D.epoch_of(s) - t0)))
    return out


def breakup_event(pop, n, delay, rng, kind=None, absent=None, dv_scale=None, n_decoys=N_DECOYS, noise=2.0):
    """(new element sets, history, truth) of one synthetic break-up; n catalogued fragments."""
    kind = kind or ("explosion", "collision")[int(rng.random() < 0.5)]
    absent = rng.random() < 0.2 if absent is None else absent
    dv_scale = np.exp(rng.normal(0, 0.35)) if dv_scale is None else dv_scale      # real events scatter about the SBM
    while True:
        q = pop.iloc[int(rng.integers(len(pop)))]
        sat = Satrec.twoline2rv(q.l1, q.l2)
        t0 = JD0 + rng.uniform(0, 1)
        r, v, ok = D.states([sat], t0)
        if not ok.all() or not 400 < np.linalg.norm(r) - RE < 1500 or sat.ecco > 0.03:
            continue
        kw = dict(projectile_mass_kg=float(rng.uniform(20, 900)), impact_speed_kms=float(rng.uniform(6, 14))) \
            if kind == "collision" else {}
        f = B.sbm_fragments(kind, float(rng.uniform(800, 6000)), rng=rng, parent_is_rocket_body=bool(rng.random() < .5), **kw)
        if f.attrs["remnant_index"] is not None:
            f = f.drop(index=f.attrs["remnant_index"])
        f = f.sample(min(len(f), 3 * n + 10), random_state=int(rng.integers(2 ** 31))).reset_index(drop=True)
        f["dv_kms"] *= dv_scale
        rs, vs = B.cloud_states(r[0, 0], v[0, 0], f, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sats = B.cloud_satrecs(D.to_time(t0), rs, vs, f.am_m2kg.to_numpy())
        new, dv = [], []
        for s, x in zip(sats, f.dv_kms):
            s = None if s is None or len(new) == n else at_epoch(s, t0 + delay * rng.uniform(0.6, 1.0))
            if s is not None and s.am * RE < 9500:
                new.append(as_sat(noisy(s, rng, noise * np.exp(rng.normal(0, .4)), D.epoch_of(s) - t0)))
                dv.append(x * 1e3)
        if len(new) == n:
            break
    hist = pop[pop.norad != q.norad]
    if not absent:
        hist = pd.concat([hist, parent_history(sat, t0, rng, int(q.norad), rng.random() < .5)], ignore_index=True)
    truth = dict(jd=t0, r=r[0, 0], v=v[0, 0], parent=None if absent else int(q.norad), kind=kind, dv_median=float(np.median(dv)),
                 dv_rms=float(np.sqrt(np.mean(np.square(dv)))), n=n, delay=delay, alt=float(np.linalg.norm(r) - RE))
    return new + decoys(pop, rng, t0, delay, n_decoys), hist, truth


def launch_event(kind, n, delay, rng, n_decoys=N_DECOYS, pop=None):
    """New element sets of one ordinary launch.
    springs: all within minutes, 0.3-3 m/s; rideshare: one by one over 1.5 h; batch: a stack released at once,
    0.05-0.5 m/s; multi_orbit: the stage changes its orbit twice by 20-150 m/s; raising: a batch that has
    begun to raise its orbit by thrusters, each satellite at its own pace; unrelated: no common origin at all."""
    if kind == "unrelated":
        return decoys(pop, rng, JD0 + rng.uniform(0, 1), delay, n)
    a, i, raan = RE + rng.uniform(350, 900), np.radians(rng.choice([97.5, 53.0, 70.0, 45.0, 86.4])), rng.uniform(0, 2 * np.pi)
    t0 = JD0 + rng.uniform(0, 1)
    host = make_sat(t0, a, rng.uniform(1e-4, 2e-3), i, raan, *rng.uniform(0, 2 * np.pi, 2), 1e-4)
    span, dv = dict(springs=(5, (.3, 3)), rideshare=(90, (.3, 3)), batch=(.01, (.05, .5)), multi_orbit=(20, (.3, 3)),
                    raising=(.01, (.05, .5)))[kind]
    when = np.sort(rng.uniform(0, span, n)) / 1440
    stage = np.sort(rng.integers(0, 3, n)) if kind == "multi_orbit" else np.zeros(n, int)
    hosts = [host]
    for _ in range(2 if kind == "multi_orbit" else 0):
        tb = D.epoch_of(hosts[-1]) + rng.uniform(.5, 2) / 24 * len(hosts)
        r, v, ok = D.states([hosts[-1]], tb)
        if not ok.all():                                         # the burn sent the stage into the atmosphere
            return launch_event(kind, n, delay, rng, n_decoys, pop)
        dvv = D._unit(rng.normal(size=3)) * rng.uniform(.02, .15)
        hosts.append(B.cloud_satrecs(D.to_time(tb), r[:, 0], v[:, 0] + dvv, 0.01)[0])
    new = []
    for k in range(n):
        h = hosts[stage[k]]
        t = max(t0, D.epoch_of(h)) + when[k]
        r, v, ok = D.states([h], t)
        if not ok.all():
            return launch_event(kind, n, delay, rng, n_decoys, pop)
        u = D._unit(rng.normal(size=3)) * rng.uniform(*dv) / 1e3
        s = B.cloud_satrecs(D.to_time(t), r[:, 0], v[:, 0] + u, 10 ** rng.normal(-2, .3))[0]
        s = at_epoch(s, t0 + delay * rng.uniform(.6, 1.0) + .3)
        if s is None:
            continue
        if kind == "raising":                                    # 0 to 8 km higher per day since day 1
            up = rng.uniform(0, 8) * max(D.epoch_of(s) - t0 - 1, 0)
            s = make_sat(D.epoch_of(s), s.a * RE + up, s.ecco, s.inclo, s.nodeo, s.argpo, s.mo + rng.uniform(0, up / 20), s.bstar)
        new.append(as_sat(noisy(s, rng, 1.5 * np.exp(rng.normal(0, .4)), D.epoch_of(s) - t0)))
    return new + (decoys(pop, rng, t0, delay, n_decoys) if pop is not None else [])


# ---------------------------------------------------------------- one trial
_POP = None


def _init(pop):
    global _POP
    _POP = pop


def _worker(job):
    what, args, seed = job
    rng = np.random.default_rng(seed)
    t = time.time()
    if what == "launch":
        kind, n, delay = args
        found = D.detect(launch_event(kind, n, delay, rng, pop=_POP), seed=seed)
        return dict(what=what, kind=kind, n=n, delay=delay, alarm=any(d.alarm for d in found), origin=bool(found),
                    log_lr=max([d.log_lr for d in found if d.alarm], default=0.0), bunching=max([d.bunching for d in found], default=None),
                    p_break=max([1 - d.p_type["deployment"] for d in found], default=0.0), sec=time.time() - t)
    n, delay, noise = args
    new, hist, tr = breakup_event(_POP, n, delay, rng, noise=noise)
    found = D.detect(new, hist, seed=seed)
    row = dict(what=what, **{k: v for k, v in tr.items() if k not in "rv"}, found=False, alarm=False, log_lr=0.0, sec=time.time() - t)
    best = max(found, key=lambda d: (d.members < n).sum(), default=None)
    if best is None or (best.members < n).sum() < 3:
        row["false_alarm"] = any(d.alarm for d in found)
        return row
    s = best.parents.score.to_numpy()
    ids = best.parents.norad.to_numpy()
    hit = np.flatnonzero(ids == tr["parent"]) if tr["parent"] is not None else []
    r, v, _ = D.states([D._last_before(hist[hist.norad == tr["parent"]], best.jd)], best.jd) if tr["parent"] is not None \
        else (None, None, None)
    dt = (best.jd - tr["jd"]) * 1440
    row.update(found=True, alarm=best.alarm, log_lr=best.log_lr, dt_min=dt, alt_err=best.place["alt_km"] - D.geodetic(tr["r"], tr["jd"])[2],
               covered=bool(best.t_lo <= D.to_time(tr["jd"]) <= best.t_hi), width_min=(best.t_hi - best.t_lo).total_seconds() / 60,
               covered_windows=any(a - pd.Timedelta(seconds=5) <= D.to_time(tr["jd"]) <= b + pd.Timedelta(seconds=5)
                                   for a, b, _ in best.windows), n_windows=len(best.windows),
               scores=s[:50].tolist(), true_index=int(hit[0]) if len(hit) else None, in_catalogue=tr["parent"] is not None,
               p_top=float(best.parents.probability.iloc[0]) if len(s) else 0.0, p_none=best.p_not_in_catalogue,
               p_expl=best.p_type["explosion"], p_coll=best.p_type["collision"], bunching=best.bunching, dv_est=best.dv["median_ms"],
               dv_covered=bool(best.dv["median_90"][0] <= tr["dv_median"] <= best.dv["median_90"][1]),
               members_right=int((best.members < n).sum()), members_wrong=int((best.members >= n).sum()),
               false_alarm=any(d.alarm for d in found if d is not best))
    return row


# ---------------------------------------------------------------- summaries
def quant(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if len(x) else None


def rate(x):
    """Share and 95% Wilson interval"""
    n, k = len(x), int(np.sum(x))
    if not n:
        return None
    z, p = 1.96, k / n
    m, h = (p + z * z / 2 / n) / (1 + z * z / n), z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return dict(share=p, lo=max(m - h, 0.0), hi=min(m + h, 1.0), n=n)


def summarise(rows):
    d = pd.DataFrame(rows)
    f = d[d.found]
    a = f[f.in_catalogue.astype(bool)] if len(f) else f
    out = dict(trials=len(d), altitude_median_km=quant(d.alt, .5), alarm=rate(d.alarm), second_false_alarm=rate(d.false_alarm))
    if not len(f):
        return out
    e = f.dt_min.abs()
    out.update(time_error_min_p50=quant(e, .5), time_error_min_p90=quant(e, .9), within_1_min=rate(e < 1), within_10_min=rate(e < 10),
               interval_width_min_p50=quant(f.width_min, .5), interval_covers=rate(f.covered), windows_cover=rate(f.covered_windows),
               altitude_error_km_p50=quant(f.alt_err.abs(), .5), altitude_error_km_p90=quant(f.alt_err.abs(), .9),
               members_found=float((f.members_right / f.n).mean()), members_wrong_mean=float(f.members_wrong.mean()),
               parent_first=rate(a.true_index == 0), parent_p_over_half=rate((a.true_index == 0) & (a.p_top > .5)),
               absent_recognised=rate(f[~f.in_catalogue.astype(bool)].p_none > .5),
               type_right=rate((f.p_expl > f.p_coll) == (f.kind == "explosion")), dv_ratio_p10_p50_p90=[quant(f.dv_est / f.dv_median, q) for q in (.1, .5, .9)],
               dv_interval_covers=rate(f.dv_covered))
    return out


def reliability(rows, slope, none):
    """Every candidate, and 'none of them', is one forecast: stated probability against how often it was true."""
    p, y, loss = [], [], []
    for r in rows:
        if not r["found"]:
            continue
        q, q0 = D.parent_probabilities(r["scores"], slope, none)
        true = np.zeros(len(q) + 1)
        k = r["true_index"] if r["true_index"] is not None and r["true_index"] < len(q) else -1
        true[k] = 1
        q = np.r_[q, q0]
        p.append(q), y.append(true), loss.append(-np.log(max(q[k], 1e-12)))
    p, y = np.concatenate(p), np.concatenate(y)
    bins = []
    for a, b in ((0, .01), (.01, .1), (.1, .5), (.5, .9), (.9, .99), (.99, 1.01)):
        k = (p >= a) & (p < b)
        bins.append(dict(stated_from=a, stated_to=min(b, 1.0), n=int(k.sum()), stated_mean=float(p[k].mean()) if k.any() else None,
                         true_share=float(y[k].mean()) if k.any() else None))
    return dict(events=len(loss), log_loss=float(np.mean(loss)), brier=float(((p - y) ** 2).sum() / len(loss)), bins=bins)


def type_reliability(rows):
    p = np.array([max(r["p_expl"], r["p_coll"]) for r in rows if r["found"]])
    y = np.array([(r["p_expl"] > r["p_coll"]) == (r["kind"] == "explosion") for r in rows if r["found"]])
    return [dict(stated_from=a, stated_to=min(b, 1.0), n=int(((p >= a) & (p < b)).sum()), true_share=float(y[(p >= a) & (p < b)].mean())
                 if ((p >= a) & (p < b)).any() else None) for a, b in ((0, .7), (.7, .9), (.9, .99), (.99, 1.01))]


def _launch_worker(job):
    name, l1, l2 = job
    found = D.detect([Satrec.twoline2rv(a, b) for a, b in zip(l1, l2)])
    return dict(launch=name, n=len(l1), origin=bool(found), alarm=any(d.alarm for d in found),
                log_lr=max([d.log_lr for d in found if d.alarm] or [d.log_lr for d in found], default=None),
                dv_median_ms=[d.dv["median_ms"] for d in found])


def real_launches(cat, jobs=1, min_objects=5, years=("26",)):
    """The detector on every real launch of the public catalogue with at least min_objects objects still listed.
    These are current element sets, not first ones, so most of the satellites have manoeuvred since."""
    launch = cat.l1.str[9:14]
    todo = [(f"20{L[:2]}-{L[2:]}", g.l1.tolist(), g.l2.tolist())
            for L, g in cat[launch.str[:2].isin(years)].groupby(launch) if len(g) >= min_objects]
    with ProcessPoolExecutor(jobs, SPAWN) as ex:
        return list(ex.map(_launch_worker, todo, chunksize=4))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--catalog", help="public catalogue file (map-data branch); default: parametric population")
    ap.add_argument("--trials", type=int, default=40, help="synthetic break-ups per cell")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    cat = None
    if a.catalog:
        cat, src, when = load_catalogue(a.catalog)
        pop = cat[["norad", "l1", "l2"]]
        population = dict(source=src, generated=when, objects=len(pop))
    else:
        pop = parametric_population(np.random.default_rng(0))
        population = dict(source="parametric", objects=len(pop))
    seeds = iter(range(a.seed * 1_000_000, (a.seed + 1) * 1_000_000))
    jobs = [("breakup", (n, d, x), next(seeds)) for x, k in ((2.0, a.trials), (5.0, max(a.trials // 2, 1)))
            for n in NS for d in DELAYS for _ in range(k)]
    train = [("breakup", (n, d, 2.0), next(seeds)) for n in NS for d in (1, 3, 10, 30) for _ in range(max(a.trials // 2, 1))]
    neg = [("launch", (k, n, d), next(seeds)) for k in LAUNCHES for n in (8, 25, 60) for d in (3, 10)
           for _ in range(max(a.trials // 4, 1))]
    todo = jobs + train + neg
    order = np.random.default_rng(0).permutation(len(todo))
    t, res = time.time(), [None] * len(todo)
    part = a.out.with_suffix(".partial.jsonl")               # an interrupted study goes on where it stopped
    a.out.parent.mkdir(parents=True, exist_ok=True)
    head = json.dumps([population, a.trials, a.seed])
    old = part.read_text().splitlines() if part.exists() else []
    if old and old[0] == head:
        for line in old[1:]:
            i, r = json.loads(line)
            res[i] = r
    else:
        part.write_text(head + "\n")
    order = [int(i) for i in order if res[i] is None]
    with ProcessPoolExecutor(a.jobs, SPAWN, initializer=_init, initargs=(pop,)) as ex, part.open("a") as fh:
        for c, (i, r) in enumerate(zip(order, ex.map(_worker, [todo[i] for i in order], chunksize=4))):
            res[i] = r
            fh.write(json.dumps([i, r]) + "\n")
            if c % 100 == 99:
                fh.flush()
                print(f"{c + 1}/{len(order)} trials, {time.time() - t:.0f} s", flush=True)
    test, train_r, neg_r = res[:len(jobs)], res[len(jobs):len(jobs) + len(train)], res[len(jobs) + len(train):]
    noise = [j[1][2] for j in jobs]
    slope, none = D.calibrate_parents([(r["scores"], r["true_index"] if r["true_index"] is not None and r["true_index"] < 50 else None)
                                       for r in train_r if r["found"]])
    print(f"fitted on {sum(r['found'] for r in train_r)} training events: PARENT_SLOPE = {slope:.3f}, PARENT_NONE = {none:.2f}")
    for r in test:                                       # judge the test events with the constants fitted on others
        if r["found"]:
            q, r["p_none"] = D.parent_probabilities(r["scores"], slope, none)
            r["p_top"] = float(q[0]) if len(q) else 0.0
    doc = dict(population=population, trials=a.trials, seed=a.seed, fitted=dict(PARENT_SLOPE=slope, PARENT_NONE=none),
               in_module=dict(PARENT_SLOPE=D.PARENT_SLOPE, PARENT_NONE=D.PARENT_NONE), cells=[], launches=[])
    for x in (2.0, 5.0):
        rows = [r for r, q in zip(test, noise) if q == x]
        doc[f"parents_noise_x{x:.0f}"] = reliability(rows, slope, none)
        doc[f"types_noise_x{x:.0f}"] = type_reliability(rows)
        doc[f"by_altitude_noise_x{x:.0f}"] = {f"{lo}-{hi} km, {d} d": summarise(s) for lo, hi in ((400, 600), (600, 1500)) for d in DELAYS
                                              if (s := [r for r in rows if lo <= r["alt"] < hi and r["delay"] == d])}
        for n in NS:
            for d in DELAYS:
                doc["cells"].append(dict(noise=x, n=n, delay_days=d, **summarise([r for r in rows if r["n"] == n and r["delay"] == d])))
    for k in LAUNCHES:
        doc["launches"].append(dict(kind=k, false_alarm=rate([r["alarm"] for r in neg_r if r["kind"] == k]),
                                    common_origin_found=rate([r["origin"] for r in neg_r if r["kind"] == k])))
    doc["launches_all"] = rate([r["alarm"] for r in neg_r])
    real = real_launches(cat, a.jobs) if cat is not None else []
    doc["evidence_threshold"] = [dict(min_log_lr=x, break_ups_alarmed=rate([r["alarm"] and r["log_lr"] >= x for r, q in zip(test, noise) if q == 2]),
                                      synthetic_launches_alarmed=rate([r["alarm"] and r["log_lr"] >= x for r in neg_r]),
                                      real_launches_alarmed=rate([r["alarm"] and r["log_lr"] >= x for r in real])) for x in (10, 12, 15, 20, 30)]
    if cat is not None:
        doc["real_launches"] = dict(false_alarm=rate([r["alarm"] for r in real]),
                                    common_origin_found=rate([r["origin"] for r in real]), launches=real)
    a.out.write_text(json.dumps(C.clean_json(doc), indent=1, allow_nan=False) + "\n")
    part.unlink()
    print("wrote", a.out)
    return doc


if __name__ == "__main__":
    main()
