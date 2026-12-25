"""Sentinel: the daily whole-catalogue layer of the Observatory.

  catalogue -> 72-h all-vs-all screening -> storm-aware Pc (empirical element-set covariance +
  today's drag interval) -> avoidance options -> anomaly alerts -> map data and feed.

Everything published is derived (event summaries, alerts) except the map catalogue, which is
published only when it came from a CC0 / public source (TraCSS Open Data, CelesTrak).
"""
import json
import os
import time

import numpy as np
import pandas as pd

from . import config as C
from .anomalies import (ReentryWindows, detect_fragmentation, detect_manoeuvres, drag_signature_changes,
                        predict_reentries, track_gaps, breakup_time, launch_of)
from .avoid import plan
from .catalog import HIST, export_for_map, fetch_catalog, update_history
from .collision import Conjunction, drag_terms
from .errmodel import ErrorModel
from .screening import assess, hbr_m, screen

OUT = C.DOCS / "feed" / "sentinel.json"
MAP = C.ROOT / "map" / "catalog.json"     # published to the map-data branch, not committed to main
IDS = C.STORE / "catalog_ids.txt"
SUMMARY = C.STORE / "sentinel_daily.csv"
HOURS = 72.0
MAX_PLANS = 40


def _ts(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) or pd.isna(x) else str(pd.Timestamp(x))[:19]


def run(now, drivers=None, band_terms=None, iv_cal=None, bandmap=None, regime="quiet", cat=None,
        source=None, hours=HOURS, hist=None, kp_storm=None):
    t_start = time.time()
    now = pd.Timestamp(now)
    log = {}
    if cat is None:
        source, cat = fetch_catalog()
    from .catalog import LAST_ERRORS
    log.update(source=source, objects=len(cat), provider_errors=list(LAST_ERRORS))
    if hist is None:
        hist = update_history(cat, keep_days=45) if source else cat
    published_map = export_for_map(cat, source, MAP)
    if not published_map and source is not None:
        # screening used a source that may not be republished (Space-Track): build the public map
        # from CelesTrak's public catalogue instead
        try:
            from .catalog import fetch_celestrak
            published_map = export_for_map(fetch_celestrak(), "celestrak", MAP)
        except Exception as ex:
            log["map_error"] = str(ex)[:200]
    log["map_published"] = bool(published_map)

    # ---- screening
    t0 = time.time()
    ev, n_screened = screen(cat, now, hours=hours, n_jobs=max(1, min(4, os.cpu_count() or 1)))
    log.update(screened=n_screened, screen_seconds=round(time.time() - t0, 1), approaches_5km=len(ev),
               coorbiting=len(ev.attrs.get("coorbiting", [])))
    em = ErrorModel.load()
    rule = None
    rpath = C.STORE / "storm" / "storm_rule.json"
    if rpath.exists() and kp_storm is not None:
        from .stormrule import StormRule, KP_STORM
        if kp_storm >= KP_STORM - 1e-6:
            rule = StormRule.from_json(rpath.read_text())
    log.update(kp_storm=kp_storm, storm_rule_applied=rule is not None)
    ev_raw = ev
    ev = assess(ev, em, band_terms or {}, regime=regime, now=now, storm_rule=rule,
                kp_storm=kp_storm) if len(ev) else ev

    # ---- Storm Watch: advisory before a storm (or a G2 what-if when none is forecast)
    storm_watch = None
    try:
        from .stormrule import StormRule
        from .stormwatch import build as storm_watch_build
        srule = StormRule.from_json(rpath.read_text()) if rpath.exists() else None
        storm_watch = storm_watch_build(ev, em, srule, kp_storm, band_terms, now, assess)
        log["storm_watch"] = dict(level=storm_watch["level"], scenario=storm_watch["scenario"], **storm_watch["counts"])
    except Exception as ex:
        log["storm_watch_error"] = f"{type(ex).__name__}: {ex}"[:300]

    # ---- avoidance options for the riskiest encounters involving a payload
    plans = []
    if len(ev):
        risky = ev[(ev.cat_nominal != "low") | (ev.cat_max != "low") | (ev.cat_storm != "low")].copy()
        risky = risky[risky.pc_max.notna()].sort_values("pc_max", ascending=False).head(MAX_PLANS)
        log["pc_unknown"] = int((ev.cat_max == "unknown").sum())
        for e in risky.itertuples():
            movable = [k for k, t in ((1, e.type_i), (2, e.type_j)) if str(t).upper() == "PAYLOAD"]
            if not movable:
                plans.append(dict(i=e.i, j=e.j, tca=_ts(e.tca), note="no manoeuvrable object (debris / rocket body)"))
                continue
            # the covariances of the assessment, storm rule included
            c1 = np.diag((np.array([e.sigR1_km, e.sigT1_km, e.sigN1_km]) * 1e3) ** 2)
            c2 = np.diag((np.array([e.sigR2_km, e.sigT2_km, e.sigN2_km]) * 1e3) ** 2)
            r1, v1, r2, v2 = (np.array(x) * 1e3 for x in (e.r1, e.v1, e.r2, e.v2))
            if movable[0] == 2:                         # manoeuvring object goes first
                r1, v1, r2, v2, c1, c2 = r2, v2, r1, v1, c2, c1
            conj = Conjunction(r1, v1, c1, r2, v2, c2, hbr_m(e.rcs_i, e.rcs_j, e.i, e.j), lead_h=e.lead_h,
                               alt1=e.alt_km, alt2=e.alt_km)
            s1, sh1, _ = drag_terms(e.alt_km, e.lead_h, band_terms or {})
            p = plan(conj, (s1 ** 2, sh1), (s1 ** 2, sh1))
            rec = p["recommended"]
            plans.append(dict(i=e.i, j=e.j, tca=_ts(e.tca), manoeuvring=int(e.i if movable[0] == 1 else e.j),
                              pc_before=p["pc_before"], target=p["target"],
                              recommended=rec, options=p["options"][:6]))
    log["plans"] = len(plans)

    # ---- anomalies
    alerts = dict(manoeuvres=[], fragmentations=[], reentries=[], drag_changes=[], track_gaps=[],
                  unseen=dict(impacts=[], populations=[], disturbances=[], releases=[], docking=[]))
    known = set(int(x) for x in IDS.read_text().split()) if IDS.exists() else set()
    man_all = None
    try:
        recent = hist[hist.jd >= now.to_julian_date() - 45]
        man_all, _ = detect_manoeuvres(recent)
        if len(man_all):
            man = man_all[man_all.t >= now - pd.Timedelta("3D")].merge(cat[["norad", "name", "type"]], on="norad", how="left")
            try:                                       # what was nearby: proximity operation / impact / manoeuvre
                from .unseen import classify_activity
                man = classify_activity(man.sort_values("t", ascending=False).head(200), cat)
            except Exception as ex:
                log["activity_error"] = str(ex)[:200]
            alerts["manoeuvres"] = man.sort_values("t", ascending=False).head(200).assign(
                t=lambda d: d.t.astype(str).str[:19]).to_dict("records")
    except Exception as ex:
        log["manoeuvre_error"] = str(ex)[:200]
    # ---- unseen objects: impacts by untracked debris, hidden populations, releases, dockings
    try:
        from .unseen import scan as unseen_scan, release_candidates
        if man_all is not None and len(man_all):
            m30 = man_all[man_all.t >= now - pd.Timedelta("30D")].copy()
            m30["mag"] = (m30.da_km - m30.expected_km).abs() + 50 * m30.di_deg.abs()
            imp, pops, dist = unseen_scan(hist, cat, m30.sort_values("mag", ascending=False).head(150),
                                          now.to_julian_date(), errmodel=ErrorModel.load())
            if len(imp):
                imp = imp.drop(columns=["r"]).merge(cat[["norad", "name", "type"]], on="norad", how="left")
                for c_ in ("t", "t_lo", "t_hi"):
                    imp[c_] = imp[c_].map(_ts)
                alerts["unseen"]["impacts"] = imp.sort_values("t", ascending=False).head(100).to_dict("records")
            alerts["unseen"]["populations"], alerts["unseen"]["disturbances"] = pops, dist
        if known:
            rel = release_candidates(cat, known, now)
            if len(rel):
                alerts["unseen"]["releases"] = rel.head(50).to_dict("records")
    except Exception as ex:
        log["unseen_error"] = f"{type(ex).__name__}: {ex}"[:300]
    try:
        if known:
            fr = detect_fragmentation(cat, known, now)
            for f in fr.to_dict("records") if len(fr) else []:
                par = cat[cat.norad == f["parent"]]
                pcs = cat[cat.norad.isin(f["piece_ids"][:40])]
                if len(par) and len(pcs):
                    bt = breakup_time((par.l1.iloc[0], par.l2.iloc[0]), list(zip(pcs.l1, pcs.l2)), now, days=10)
                    f.update(t_breakup=_ts(bt["t_breakup"]), median_sep_km=bt["median_sep_km"],
                             ejection_ms=bt["ejection_ms"])
                alerts["fragmentations"].append(f)
        IDS.write_text("\n".join(str(x) for x in sorted(set(cat.norad.astype(int)) | known)))
    except Exception as ex:
        log["fragmentation_error"] = str(ex)[:200]
    try:
        wpath = C.STORE / "reentry_windows.json"
        w = ReentryWindows.from_json(wpath.read_text()) if wpath.exists() else ReentryWindows()
        re_ = predict_reentries(hist, now, w)
        if len(re_):
            re_ = re_.merge(cat[["norad", "name", "type"]], on="norad", how="left")
            for c in ("predicted", "window_lo", "window_hi"):
                re_[c] = re_[c].map(_ts)
            alerts["reentries"] = re_.head(100).to_dict("records")
    except Exception as ex:
        log["reentry_error"] = str(ex)[:200]
    try:
        dc = drag_signature_changes(iv_cal, bandmap)
        if len(dc):
            alerts["drag_changes"] = dc.assign(since=dc.since.astype(str).str[:19]).to_dict("records")
    except Exception as ex:
        log["drag_change_error"] = str(ex)[:200]
    gaps = track_gaps(cat, now)
    alerts["track_gaps"] = gaps.head(100).to_dict("records")
    try:
        from .unseen import docking_candidates
        alerts["unseen"]["docking"] = docking_candidates(ev.attrs.get("coorbiting", []) if len(ev) else [], gaps)
    except Exception as ex:
        log["docking_error"] = str(ex)[:200]
    log["alerts"] = {k: (len(v) if not isinstance(v, dict) else {kk: len(vv) for kk, vv in v.items()})
                     for k, v in alerts.items()}

    # ---- physics layer: Predictor fits, physics-based Pc, course-deviation monitor
    try:
        from .predict_daily import deviation_monitor, physics_layer, save_fits
        t1 = time.time()
        alerts["deviations"], log["deviation_monitor"] = deviation_monitor(hist, now)
        ev, fits, log["physics"] = physics_layer(ev, hist, now)
        save_fits(fits, now)
        log["physics_seconds"] = round(time.time() - t1, 1)
    except Exception as ex:
        log["physics_error"] = f"{type(ex).__name__}: {ex}"[:300]

    # ---- publish
    keep = ["i", "j", "name_i", "name_j", "type_i", "type_j", "tca", "miss_km", "vrel_kms", "dR_km", "dT_km",
            "dN_km", "alt_km", "hbr_m", "sigT1_km", "sigT2_km", "pc_nominal", "pc_storm", "pc_max",
            "cat_nominal", "cat_storm", "cat_max", "escalated", "diluted", "covariance_diluted", "lead_h", "mahalanobis",
            "pc_phys", "sigT_phys_i_km", "sigT_phys_j_km", "miss_predictor_km"]
    events = []
    if len(ev):
        top = ev.sort_values(["pc_max", "miss_km"], ascending=[False, True]).head(500)
        for e in top.to_dict("records"):
            rec = {k: e.get(k) for k in keep}
            rec["tca"] = _ts(rec["tca"])
            if source in ("tracss", "celestrak", None):     # states only from republishable sources
                rec["r1"], rec["r2"] = [round(x, 3) for x in e["r1"]], [round(x, 3) for x in e["r2"]]
            events.append(rec)
    # ---- standard conjunction messages (CCSDS CDM) for the riskiest approaches
    cdm_dir = C.DOCS / "cdm"
    n_cdm = 0
    try:
        import shutil
        if cdm_dir.exists():
            shutil.rmtree(cdm_dir)
        if len(ev) and source in ("tracss", "celestrak", None):
            from .cdm import write_cdm
            cdm_dir.mkdir(parents=True, exist_ok=True)
            index = []
            intl = dict(zip(cat.norad, cat.intl)) if "intl" in cat else {}
            for e in ev.sort_values(["pc_max", "miss_km"], ascending=[False, True]).head(50).to_dict("records"):
                e.update(intl_i=intl.get(e["i"]), intl_j=intl.get(e["j"]))
                try:
                    txt = write_cdm(e, created=now)
                except ValueError as ex:             # one bad event must not stop the others
                    log.setdefault("cdm_skipped", []).append(f"{e['i']}-{e['j']}: {ex}"[:200])
                    continue
                mid = txt.split("MESSAGE_ID = ")[1].split("\n")[0].strip()
                (cdm_dir / f"{mid}.cdm").write_text(txt)
                index.append(dict(file=f"{mid}.cdm", i=int(e["i"]), j=int(e["j"]), tca=_ts(e["tca"]),
                                  pc=e["pc_nominal"], pc_max=e["pc_max"]))
            (cdm_dir / "index.json").write_text(json.dumps(C.clean_json(index), default=str))
            n_cdm = len(index)
    except Exception as ex:
        log["cdm_error"] = str(ex)[:200]
    log["cdm_published"] = n_cdm
    counts = dict(screened=n_screened, approaches_5km=int(len(ev)),
                  approaches_1km=int((ev.miss_km < 1).sum()) if len(ev) else 0,
                  high=int((ev.cat_max == "high").sum()) if len(ev) else 0,
                  medium=int((ev.cat_max == "medium").sum()) if len(ev) else 0,
                  riskier=int(ev.escalated.sum()) if len(ev) else 0,
                  diluted=int(ev.diluted.sum()) if len(ev) else 0,
                  covariance_diluted=int(ev.covariance_diluted.sum()) if len(ev) and "covariance_diluted" in ev else 0)
    # ---- independent check against CelesTrak SOCRATES and Space Force cdm_public (derived statistics only)
    try:
        from .benchmark import daily as bench_daily
        benchmark = bench_daily(ev, now, hours, C.STORE / "sentinel_benchmark.csv")
    except Exception as ex:
        benchmark = dict(error=str(ex)[:200])
    log["benchmark"] = {k: (v.get("recall") if isinstance(v, dict) else None) for k, v in benchmark.items()}
    out = dict(generated=str(now)[:19], horizon_h=hours, source=source, regime=regime, counts=counts,
               storm_watch=storm_watch, benchmark=benchmark,
               events=events, coorbiting=ev.attrs.get("coorbiting", [])[:100] if len(ev) else [],
               plans=plans, alerts=alerts, log=log,
               notes=["Pc uses an empirical element-set error model calibrated on a year of public element sets "
                      "plus today's measured storm-drag interval; it is not an operational CDM.",
                      "Risk categories: high >= 1e-4, medium >= 1e-6 (illustrative thresholds).",
                      "Avoidance options assume an impulsive burn and linearised (Hill) relative motion; they are "
                      "decision aids, not commands, and ignore secondary conjunctions created by the burn.",
                      "With public element-set uncertainty (often several km along-track after a day), the burn needed "
                      "to reach the target Pc can be large; operationally this is the point at which an operator "
                      "requests better tracking or its own ephemeris before deciding."])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(C.clean_json(out), default=str, allow_nan=False, separators=(",", ":")))
    flat = {}
    for k, v in log["alerts"].items():
        if isinstance(v, dict):
            flat.update({f"alerts_{k}_{kk}": vv for kk, vv in v.items()})
        else:
            flat[f"alerts_{k}"] = v
    row = dict(day=str(now.date()), **counts, **flat,
               source=source, seconds=round(time.time() - t_start))
    old = pd.read_csv(SUMMARY) if SUMMARY.exists() else pd.DataFrame()
    pd.concat([old[old.day != row["day"]] if len(old) else old, pd.DataFrame([row])]).to_csv(SUMMARY, index=False)
    log["seconds"] = round(time.time() - t_start)
    return out
