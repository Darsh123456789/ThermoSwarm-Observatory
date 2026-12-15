"""Phase B: every geomagnetic storm in a year of public element sets.

For each storm (Kp >= 5-) between START and END it measures
  * how much a standard uncertainty method underestimated the real position errors of element-set
    predictions that crossed the storm, by altitude band and lead time, and
  * how many close approaches would have changed risk category had the error been known,
and turns them into a general rule (observatory/stormrule.py): storm strength x altitude x lead time ->
factor on the standard uncertainty. The rule is tested by leaving each storm out in turn.

"Standard uncertainty method": an element-set error model of the same form as ours, calibrated on
quiet-time predictions only, as public-data covariance methods are calibrated on typical conditions.
(Phase B also checks the official COVGEN covariances of the TraCSS test week where available.)

Runs in GitHub Actions (SPACETRACK_USER / SPACETRACK_PASS). Element sets stay on the runner; only
derived results are written to store/storm/.

usage: python scripts/storm_study.py [--start 2025-10-01] [--end 2026-12-01] [--objects 6000]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                    # noqa: E402
from observatory.drivers import parse_gfz                                # noqa: E402
from observatory.errmodel import ErrorModel, measure                     # noqa: E402
from observatory.stormrule import (StormRule, storms, underestimation, leave_one_storm_out,   # noqa: E402
                                   coverage, alt_band, ALT_BANDS)

OUT = C.STORE / "storm"            # follows OBSERVATORY_ROOT, so test runs never touch the repo
WORK = Path(os.environ.get("STORM_WORK", "/tmp/storm"))
GFZ_ALL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
UA = {"User-Agent": "ThermoSwarm-Observatory storm study (+https://github.com/Darsh123456789/ThermoSwarm-Observatory)"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class SpaceTrack:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update(UA)
        self.s.post("https://www.space-track.org/ajaxauth/login",
                    data={"identity": os.environ["SPACETRACK_USER"], "password": os.environ["SPACETRACK_PASS"]},
                    timeout=60).raise_for_status()
        self.last = 0.0

    def get(self, path):
        for attempt in range(6):
            wait = 2.5 - (time.time() - self.last)            # < 30 requests per minute
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            r = self.s.get("https://www.space-track.org/basicspacedata/query/" + path, timeout=900)
            if r.status_code == 200:
                return r.json()
            log("retry", r.status_code)
            time.sleep(30 * (attempt + 1))
        r.raise_for_status()


def sample_objects(st, n, seed=0):
    """Stratified sample of LEO objects (near-circular, perigee 150-2000 km) from today's catalogue,
    equal numbers per altitude band where available."""
    cat = pd.DataFrame(st.get("class/gp/decay_date/null-val/epoch/>now-10/PERIAPSIS/<2000/ECCENTRICITY/<0.05/"
                              "predicates/NORAD_CAT_ID,PERIAPSIS,APOAPSIS,OBJECT_TYPE/format/json"))
    cat["norad"] = cat.NORAD_CAT_ID.astype(int)
    cat["alt"] = (cat.PERIAPSIS.astype(float) + cat.APOAPSIS.astype(float)) / 2
    cat["band"] = [alt_band(a) for a in cat.alt]
    cat = cat[cat.band >= 0]
    per = n // len(ALT_BANDS)
    rng = np.random.default_rng(seed)
    pick = []
    for b, g in cat.groupby("band"):
        pick.extend(rng.choice(g.norad.to_numpy(), min(per, len(g)), replace=False).tolist())
    log(f"catalogue LEO {len(cat)}; sampled {len(pick)}:", cat[cat.norad.isin(pick)].band.value_counts().sort_index().to_dict())
    return sorted(pick), cat


def fetch_history(st, ids, start, end, chunk=100):
    path = WORK / "history.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rows = []
    for k in range(0, len(ids), chunk):
        part = ",".join(map(str, ids[k:k + chunk]))
        rows.extend(st.get(f"class/gp_history/NORAD_CAT_ID/{part}/EPOCH/{start}--{end}/"
                           "predicates/NORAD_CAT_ID,EPOCH,TLE_LINE1,TLE_LINE2/orderby/NORAD_CAT_ID,EPOCH/format/json"))
        log(f"history {min(k + chunk, len(ids))}/{len(ids)} objects, {len(rows)} sets")
    h = pd.DataFrame(rows)
    h["norad"] = h.NORAD_CAT_ID.astype(int)
    h["jd"] = pd.to_datetime(h.EPOCH).map(pd.Timestamp.to_julian_date)
    h = h.rename(columns={"TLE_LINE1": "l1", "TLE_LINE2": "l2"})[["norad", "jd", "l1", "l2"]]
    h = h.drop_duplicates(["norad", "l1"]).sort_values(["norad", "jd"]).reset_index(drop=True)
    h.to_parquet(path)
    return h


def kp_series(start, end):
    r = requests.get(GFZ_ALL, headers=UA, timeout=300)
    r.raise_for_status()
    three, daily = parse_gfz(r.text)
    kp = three.kp
    return kp[(kp.index >= pd.Timestamp(start) - pd.Timedelta("10D")) & (kp.index <= pd.Timestamp(end))]


def risk_changes(hist, st_list, d, std, hours=48.0, d_km=10.0, hbr_m=1.0, jobs=4, min_objects=100):
    """For each storm: screen the sample from its onset with the element sets available then, and
    compute every close approach's Pc twice - with the standard uncertainty and with the storm rule
    fitted WITHOUT this storm (so the count is what the rule would have done for an unseen storm).
    Counts category changes (high >= 1e-4, medium >= 1e-6) and dilution-flag changes."""
    from observatory import pcbatch as P
    from observatory.catalog import parse_omm
    from observatory.screening import screen
    rows = []
    for srow in st_list.itertuples():
        onset = pd.Timestamp(srow.start)
        jd_on = onset.to_julian_date()
        snap = hist[(hist.jd <= jd_on) & (hist.jd > jd_on - 3)].sort_values("jd").groupby("norad").tail(1)
        if len(snap) < min_objects:
            continue
        cat = parse_omm([dict(NORAD_CAT_ID=r.norad, TLE_LINE1=r.l1, TLE_LINE2=r.l2) for r in snap.itertuples()], "spacetrack")
        for c in ("name", "type", "rcs"):
            cat[c] = ""
        ev, n = screen(cat, onset, hours=hours, d_km=d_km, n_jobs=jobs)
        if not len(ev):
            continue
        rule = StormRule.fit(d[d.storm != srow.storm], n_boot=0)
        r1, v1 = np.array(ev.r1.tolist()), np.array(ev.v1.tolist())
        r2, v2 = np.array(ev.r2.tolist()), np.array(ev.v2.tolist())
        tj = pd.to_datetime(ev.tca).map(pd.Timestamp.to_julian_date).to_numpy(float)
        alt = ev.alt_km.to_numpy(float)
        dt1, dt2 = tj - ev.epoch_i.to_numpy(float), tj - ev.epoch_j.to_numpy(float)
        s1, s2 = std.sigmas_vec(alt, dt1, "quiet"), std.sigmas_vec(alt, dt2, "quiet")
        f1 = np.array([rule.factor(srow.kp_max, a, t) for a, t in zip(alt, dt1)])
        f2 = np.array([rule.factor(srow.kp_max, a, t) for a, t in zip(alt, dt2)])
        res = {}
        for name, k1, k2 in (("standard", 1.0, 1.0), ("storm_rule", f1, f2)):
            c1 = np.zeros((len(ev), 3, 3)); c2 = np.zeros((len(ev), 3, 3))
            for k in range(3):
                c1[:, k, k] = (s1[:, k] * (k1[:, k] if np.ndim(k1) else k1)) ** 2
                c2[:, k, k] = (s2[:, k] * (k2[:, k] if np.ndim(k2) else k2)) ** 2
            m, S = P.project(r1, v1, c1, r2, v2, c2)
            res[name] = (P.pc(m, S, np.full(len(ev), hbr_m)), P.dilution(m, S).astype(bool))
        cat_of = lambda p: np.digitize(np.nan_to_num(p), [1e-6, 1e-4])
        a0, a1 = cat_of(res["standard"][0]), cat_of(res["storm_rule"][0])
        rows.append(dict(storm=srow.storm, start=str(onset), kp_max=srow.kp_max, cls=srow.cls, objects=int(n),
                         approaches=int(len(ev)), medium_or_high_standard=int((a0 >= 1).sum()),
                         medium_or_high_storm_rule=int((a1 >= 1).sum()), changed=int((a0 != a1).sum()),
                         changed_up=int((a1 > a0).sum()), changed_down=int((a1 < a0).sum()),
                         diluted_standard=int(res["standard"][1].sum()), diluted_storm_rule=int(res["storm_rule"][1].sum()),
                         newly_diluted=int((res["storm_rule"][1] & ~res["standard"][1]).sum())))
        log("risk changes", rows[-1])
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-10-01")
    ap.add_argument("--end", default="2026-12-01")
    ap.add_argument("--objects", type=int, default=6000)
    ap.add_argument("--every", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    kp = kp_series(a.start, a.end)
    st_list = storms(kp[kp.index >= pd.Timestamp(a.start)])
    st_list.to_csv(OUT / "storms.csv", index=False)
    log(f"{len(st_list)} storms:", st_list.cls.value_counts().to_dict())
    stk = SpaceTrack()
    ids, cat = sample_objects(stk, a.objects)
    hist = fetch_history(stk, ids, a.start, a.end)
    log(f"history: {len(hist)} element sets, {hist.norad.nunique()} objects")

    t = time.time()
    m = measure(hist, None, every=a.every, max_pairs=50_000_000)
    log(f"measured {len(m)} prediction errors in {time.time() - t:.0f} s")
    d = underestimation(m, lambda alt, dt: np.ones((len(alt), 3)), st_list)   # tag storms first
    # the "standard", quiet-calibrated model (fit on measure()'s own error-model bands)
    std = ErrorModel.fit(m[(d.cls == "quiet").to_numpy()].assign(regime="quiet"))
    (OUT / "standard_errmodel.json").write_text(std.to_json())
    sig_fn = lambda alt, dt: std.sigmas_vec(alt, dt, "quiet")
    d = underestimation(m, sig_fn, st_list)
    d[["norad", "jd0", "jd1", "alt", "dt", "storm", "kp_max", "cls", "band", "lead", "U_R", "U_T", "U_N"]] \
        .to_parquet(WORK / "ratios.parquet")

    rule = StormRule.fit(d)
    rule.meta.update(period=[a.start, a.end], objects=int(hist.norad.nunique()), element_sets=int(len(hist)),
                     standard="element-set error model calibrated on quiet-time predictions of the same objects")
    (OUT / "storm_rule.json").write_text(rule.to_json())
    log("rule fitted:", rule.meta)

    # per-storm underestimation (along-track, 1-3 day leads) by band
    rows = []
    for (s, b), g in d[d.storm.notna() & d.lead.isin([1, 2])].groupby(["storm", "band"]):
        if len(g) < 30:
            continue
        rows.append(dict(storm=s, band=b, alt_range=f"{ALT_BANDS[b][0]}-{ALT_BANDS[b][1]}", n=len(g),
                         kp_max=float(g.kp_max.iloc[0]), cls=g.cls.iloc[0],
                         k90_T=float(np.quantile(g.U_T, 0.9) / 1.6448536),
                         inside_standard_T=float(np.mean(g.U_T <= 1.6448536))))
    pd.DataFrame(rows).to_csv(OUT / "per_storm_underestimation.csv", index=False)

    rc = risk_changes(hist, st_list, d, std)
    rc.to_csv(OUT / "risk_changes.csv", index=False)

    lo = leave_one_storm_out(d)
    lo.to_csv(OUT / "leave_one_storm_out.csv", index=False)
    sd = d[d.storm.notna()]
    summary = dict(storms=int(len(st_list)), storm_classes=st_list.cls.value_counts().to_dict(),
                   objects=int(hist.norad.nunique()), element_sets=int(len(hist)), predictions=int(len(d)),
                   predictions_crossing_storms=int(len(sd)),
                   coverage_storm_predictions=coverage(sd, rule),
                   coverage_quiet_predictions=coverage(d[d.storm.isna()], rule),
                   risk_changes=dict(storms=int(len(rc)), approaches=int(rc.approaches.sum()) if len(rc) else 0,
                                     changed=int(rc.changed.sum()) if len(rc) else 0,
                                     changed_up=int(rc.changed_up.sum()) if len(rc) else 0,
                                     changed_down=int(rc.changed_down.sum()) if len(rc) else 0,
                                     newly_diluted=int(rc.newly_diluted.sum()) if len(rc) else 0,
                                     note="sample-vs-sample screening (stratified sample, not the full catalogue); "
                                          "rule fitted without the storm being counted"),
                   leave_one_storm_out=dict(storms=int(len(lo)),
                                            T_standard_mean=float(lo.T_standard.mean()) if len(lo) else None,
                                            T_corrected_mean=float(lo["T"].mean()) if len(lo) else None,
                                            R_standard_mean=float(lo.R_standard.mean()) if len(lo) else None,
                                            R_corrected_mean=float(lo["R"].mean()) if len(lo) else None))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
