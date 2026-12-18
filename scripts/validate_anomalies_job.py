"""Re-validate the anomaly detectors on real public element sets (Space-Track), on GitHub runners.

1. Manoeuvre detection, false alarms: debris and rocket bodies cannot manoeuvre, so every alarm on
   them is a false alarm. Rates per 1,000 checks in storm and quiet conditions, storm-aware vs naive.
2. Manoeuvre detection, recall: steps in semi-major axis injected into the same real histories.
3. Unseen objects, real-data detection floor: the apparent 'kick' reconstructed between ordinary
   consecutive element sets of debris (no impact) -> the distribution any real detection must exceed.
4. Re-entry windows: every object that re-entered in the period (Space-Track SATCAT decay dates),
   predictions 1-14 days before decay, conformal 90% windows tested on held-out objects.

usage: python scripts/validate_anomalies_job.py [start] [end]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                                     # noqa: E402
from observatory.anomalies import (ReentryWindows, _object_baselines, decay_rates, detect_manoeuvres,  # noqa: E402
                                   reentry_state, remaining_days)
from observatory.errmodel import ErrorModel                                               # noqa: E402
from observatory.spacetrack import SpaceTrack, log                                        # noqa: E402
from observatory.unseen import impulse                                                    # noqa: E402

WORK = Path(os.environ.get("VAL_WORK", "/tmp/val"))
WORK.mkdir(parents=True, exist_ok=True)


def elements(df):
    from sgp4.api import Satrec, WGS72
    a, inc, ecc, n = [], [], [], []
    for l1, l2 in zip(df.TLE_LINE1, df.TLE_LINE2):
        s = Satrec.twoline2rv(l1, l2, WGS72)
        nn = s.no_kozai * 1440 / (2 * np.pi)
        n.append(nn)
        a.append((C.MU / (nn * 2 * np.pi / 86400) ** 2) ** (1 / 3))
        inc.append(np.degrees(s.inclo)); ecc.append(s.ecco)
    out = df.assign(a_km=a, incl=inc, ecc=ecc, n=n)
    out["jd"] = out.epoch.map(pd.Timestamp.to_julian_date)
    return out.rename(columns={"TLE_LINE1": "l1", "TLE_LINE2": "l2"})


def stormy_days(day, storms):
    m = np.zeros(len(day), bool)
    for a, b in zip(storms.start, storms.end):
        m |= (day >= a.floor("D")) & (day <= (b + pd.Timedelta("1D")).floor("D"))
    return m


def main():
    start = sys.argv[1] if len(sys.argv) > 1 else "2025-10-01"
    end = sys.argv[2] if len(sys.argv) > 2 else "2026-12-01"
    st = SpaceTrack()
    storms = pd.read_csv(ROOT / "store/storm/storms.csv", parse_dates=["start", "end"])
    res = dict(period=[start, end], source="Space-Track gp_history (element sets never committed)")

    # ---- sample: non-manoeuvrable objects (debris, rocket bodies) at 200-900 km, near-circular
    path = WORK / "sample.parquet"
    if path.exists():
        h = pd.read_parquet(path)
    else:
        cat = pd.DataFrame(st.query("class/gp/decay_date/null-val/epoch/>now-10/PERIAPSIS/200--900/ECCENTRICITY/<0.01/"
                                    "predicates/NORAD_CAT_ID,OBJECT_TYPE,PERIAPSIS/format/json"))
        cat = cat[cat.OBJECT_TYPE.isin(["DEBRIS", "ROCKET BODY"])]
        rng = np.random.default_rng(0)
        ids = sorted(rng.choice(cat.NORAD_CAT_ID.astype(int).to_numpy(), min(1500, len(cat)), replace=False).tolist())
        hist = st.gp_history(ids, start, end, chunk=100)
        h = elements(hist)
        h.to_parquet(path)
    log(f"sample: {h.norad.nunique()} debris/rocket-body objects, {len(h)} element sets")
    res["sample"] = dict(objects=int(h.norad.nunique()), element_sets=int(len(h)), types="DEBRIS, ROCKET BODY")

    # ---- 1-2: manoeuvre detector
    def rates(df):
        r = _object_baselines(decay_rates(df)); r.index = pd.RangeIndex(len(r)); return r
    r = rates(h)
    fa = {}
    for name, sw in (("swarm-aware", True), ("naive", False)):
        ev, sc = detect_manoeuvres(None, use_swarm=sw, rates=r)
        sc = sc[np.isfinite(sc.expected)]
        ss = stormy_days(sc.day, storms)
        evs = stormy_days(pd.to_datetime(0.5 * (ev.jd1 + ev.jd2) - 2440587.5, unit="D").dt.floor("D"), storms) if len(ev) else np.array([], bool)
        fa[name] = dict(total=int(len(ev)), storm=int(evs.sum()), quiet=int((~evs).sum()),
                        per_1000_checks_storm=round(1000 * evs.sum() / max(ss.sum(), 1), 2),
                        per_1000_checks_quiet=round(1000 * (~evs).sum() / max((~ss).sum(), 1), 2))
        log(name, fa[name])
    res["manoeuvre_false_alarms"] = fa
    rng = np.random.default_rng(5)
    objs = rng.choice(r.norad.unique(), min(300, r.norad.nunique()), replace=False)
    rec = {}
    for size in (0.2, 0.5, 1.0, -0.5):
        tt = h.copy(); truth = {}
        for o in objs:
            g = tt[tt.norad == o]
            if len(g) < 40:
                continue
            jb = rng.uniform(g.jd.quantile(0.3), g.jd.quantile(0.9)); truth[o] = jb
            tt.loc[(tt.norad == o) & (tt.jd > jb), "a_km"] += size
        rr = rates(tt)
        for name, sw in (("swarm-aware", True), ("naive", False)):
            ev, _ = detect_manoeuvres(None, use_swarm=sw, rates=rr)
            hit = sum(((ev.norad == o) & (ev.jd1 <= jb + 0.01) & (ev.jd2 >= jb - 0.01)).any() for o, jb in truth.items())
            rec.setdefault(f"{size:+.1f} km", {})[name] = round(hit / max(len(truth), 1), 3)
        log("recall", size, rec[f"{size:+.1f} km"])
    res["manoeuvre_recall_injected"] = rec

    # ---- 3: unseen-object real-data detection floor (no-impact pairs of debris element sets)
    em = ErrorModel.load()
    pairs = []
    for norad, g in h.groupby("norad"):
        g = g.sort_values("jd")
        js = g.jd.to_numpy()
        for k in rng.choice(np.arange(len(g) - 1), size=min(3, len(g) - 1), replace=False) if len(g) > 2 else []:
            j = int(np.searchsorted(js, js[k] + 0.7))
            if j < len(g) and js[j] - js[k] < 2.5:
                pairs.append((g.l1.iloc[k], g.l2.iloc[k], g.l1.iloc[j], g.l2.iloc[j], float(g.a_km.iloc[k] - C.RE_KM)))
    rng.shuffle(pairs)
    dvs = []
    for l1a, l2a, l1b, l2b, alt in pairs[:2500]:
        try:
            imp = impulse((l1a, l2a), (l1b, l2b), errmodel=em, alt_km=alt)
        except Exception:
            imp = None
        if imp:
            dvs.append((alt, imp["dv_ms"]))
    d = pd.DataFrame(dvs, columns=["alt", "dv"])
    res["unseen_real_null"] = dict(pairs=int(len(d)), median_ms=round(float(d.dv.median()), 4),
                                   p90_ms=round(float(d.dv.quantile(0.9)), 4), p99_ms=round(float(d.dv.quantile(0.99)), 4),
                                   by_altitude={f"{lo}-{lo + 100} km": round(float(g.dv.quantile(0.99)), 4)
                                                for lo, g in d.groupby((d.alt // 100 * 100).astype(int)) if len(g) >= 30})
    log("unseen null", res["unseen_real_null"])

    # ---- 4: re-entries in the period
    path = WORK / "reentry.parquet"
    if path.exists():
        rh = pd.read_parquet(path)
        dec = pd.read_parquet(WORK / "decays.parquet")
    else:
        dec = pd.DataFrame(st.query(f"class/satcat/DECAY/{start}--{end}/predicates/NORAD_CAT_ID,DECAY,OBJECT_TYPE/format/json"))
        dec["norad"] = dec.NORAD_CAT_ID.astype(int)
        dec["decay"] = pd.to_datetime(dec.DECAY)
        dec = dec.sample(min(400, len(dec)), random_state=0)
        hist = st.gp_history(sorted(dec.norad.tolist()), (pd.Timestamp(start) - pd.Timedelta("30D")).date(), end, chunk=100)
        rh = elements(hist)
        rh.to_parquet(path); dec[["norad", "decay", "OBJECT_TYPE"]].to_parquet(WORK / "decays.parquet")
    truth = dec.set_index("norad").decay.map(lambda x: pd.Timestamp(x).to_julian_date() + 0.5)   # decay date: mid-day
    rows = []
    for norad, g in rh[rh.ecc < 0.02].groupby("norad"):
        if norad not in truth.index:
            continue
        jd_dec = truth[norad]
        for lead in (1, 2, 3, 5, 7, 10, 14):
            hh = g[g.jd <= jd_dec - lead]
            if len(hh) < 3 or jd_dec - hh.jd.max() > lead + 1.0:
                continue
            s = reentry_state(hh)
            if s is None:
                continue
            dd = remaining_days(s["alt"], s["rate"])
            if np.isfinite(dd) and dd > 0:
                rows.append(dict(norad=int(norad), lead=lead, pred=dd, true=jd_dec - s["jd"], lr=np.log((jd_dec - s["jd"]) / dd)))
    v = pd.DataFrame(rows)
    ids = np.array(sorted(v.norad.unique()))
    cover = []
    for rep in range(100):
        fit = set(rng.choice(ids, len(ids) // 2, replace=False))
        w = ReentryWindows.fit(v[v.norad.isin(fit)].lr)
        te = v[~v.norad.isin(fit)]
        cover.append(((te.lr >= w.q_lo) & (te.lr <= w.q_hi)).mean())
    w = ReentryWindows.fit(v.lr)
    (C.STORE / "reentry_windows.json").write_text(w.to_json())
    by = [dict(lead=int(l), n=int(len(g)), median_abs_err_days=round(float(np.median(np.abs(g.pred - g.true))), 3),
               median_abs_err_pct=round(float(100 * np.median(np.abs(g.pred - g.true) / g.true)), 1)) for l, g in v.groupby("lead")]
    rv = dict(objects=int(v.norad.nunique()), predictions=int(len(v)), truth="Space-Track SATCAT decay dates (day precision, taken at mid-day)",
              window90_factor=[float(np.exp(w.q_lo)), float(np.exp(w.q_hi))],
              out_of_sample_coverage_mean=float(np.mean(cover)), out_of_sample_coverage_range=[float(np.min(cover)), float(np.max(cover))],
              by_lead=by)
    (C.STORE / "reentry_validation.json").write_text(json.dumps(rv, indent=1))
    log("reentry", {k: rv[k] for k in ("objects", "predictions", "out_of_sample_coverage_mean")})

    st.close()
    man = dict(data=dict(objects=res["sample"]["objects"], element_sets=res["sample"]["element_sets"], period=[start, end],
                         note="debris and rocket bodies (cannot manoeuvre), Space-Track"),
               false_alarms=res["manoeuvre_false_alarms"], recall=res["manoeuvre_recall_injected"])
    (C.STORE / "validation_manoeuvres.json").write_text(json.dumps(man, indent=1))
    (C.STORE / "validation_unseen_real.json").write_text(json.dumps(res["unseen_real_null"], indent=1))
    (C.STORE / "validation_anomalies_job.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
