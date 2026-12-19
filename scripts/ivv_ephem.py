"""Phase D: screen the TraCSS / Aerospace IV&V ephemerides exactly as the user's guide prescribes and
compare with the CSieve answer keys.

  convert  <grid_dir>                  read the uncompressed tar stream on stdin; every OCM -> grid
  screen   <grid_dir> <spherical_key> <sfsh_key>
                                       all-vs-all screening of every ephemeris, spherical 10 km and
                                       Spaceflight Safety Handbook rectangular volumes, then matching

Rules applied (user's guide): screening window 2025-01-01T12:00 to 2025-01-08T12:00 UTC; TCA inside the
window; useable start/stop respected; ephemerides whose OD epoch is 14 days or more before the window
start are excluded; ephemerides with the same object designator (candidate OCMs) are never screened
against each other; SFSH: an object without a volume is screened only as a secondary; a conjunction is
reported for the object whose volume contains the other at the local minimum of range.
Only derived results are committed (store/ivv/ephem_*).
"""
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import screening                                    # noqa: E402
from observatory.ephem import GridStore, parse_ocm_segments           # noqa: E402

WIN0 = pd.Timestamp("2025-01-01T12:00:00")
WIN1 = pd.Timestamp("2025-01-08T12:00:00")
PAD = pd.Timedelta("15min")
DT = 60.0
OUT = ROOT / "store" / "ivv"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cls_of(designator, path):
    try:
        d = int(designator)
    except ValueError:
        d = -1
    if "ManeuveringEphems" in path or 90000 <= d < 95000:
        return "maneuver"
    if "/CDM/" in path or 95000 <= d < 99000:
        return "historical_cdm"
    if "orex" in path or d >= 99996:
        return "osiris_rex"
    if "/fict/" in path or 99000 <= d < 99996:
        return "fictitious"
    return "tle"


def convert(grid_dir, n_max=27500):
    t_ref = WIN0 - PAD
    n_steps = int(((WIN1 + PAD) - t_ref).total_seconds() / DT) + 2
    store = GridStore(grid_dir, t_ref, DT, n_steps, n_max)
    skipped = dict(od_epoch_too_old=0, empty=0, no_overlap=0)
    t_start, n = time.time(), 0
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".ocm"):
                continue
            text = tf.extractfile(m).read().decode("utf-8", "replace")
            meta, segs = parse_ocm_segments(text)
            n += 1
            if not any(len(t) >= 2 for _, t, _ in segs):
                skipped["empty"] += 1
                continue
            od = meta.get("OD_EPOCH")
            if od and pd.Timestamp(od) <= WIN0 - pd.Timedelta("14D"):
                skipped["od_epoch_too_old"] += 1
                continue
            k = store.add_segments(meta, segs, m.name)
            if len(segs) > 1:
                skipped.setdefault("multi_segment_files", 0)
                skipped["multi_segment_files"] += 1
            store.objects[k]["cls"] = cls_of(meta.get("OBJECT_DESIGNATOR", ""), m.name)
            if store.objects[k]["valid_steps"] == 0:
                skipped["no_overlap"] += 1
            if n % 1000 == 0:
                log(f"{n} files, {len(store.objects)} kept, {time.time() - t_start:.0f} s")
    store.close()
    (Path(grid_dir) / "convert_log.json").write_text(json.dumps(dict(files=n, kept=len(store.objects), skipped=skipped,
                                                                    seconds=round(time.time() - t_start))))
    log(f"done: {n} files, {len(store.objects)} kept, skipped {skipped}")


def compare(ours, key, cfg, classes, tol_s=60.0):
    """Match our events to answer-key events (all object classes), by unordered pair + file names."""
    k = key.copy()
    T0 = pd.Timestamp("2025-01-01")                     # unit-safe seconds (keys parse as us, ours as ns)
    k["t"] = (pd.to_datetime(k.epoch) - T0).dt.total_seconds()
    o = ours.copy()
    o = o[o.in_sphere] if cfg == "spherical" else o[o.met1 | o.met2]
    o["t"] = (pd.to_datetime(o.tca) - T0).dt.total_seconds()
    # the spherical key lists both orderings; compare unordered pairs of files
    for df, a, b in ((k, "obj1_filename", "obj2_filename"), (o, "file_i", "file_j")):
        fa = df[a].astype(str).str.split("/").str[-1]
        fb = df[b].astype(str).str.split("/").str[-1]
        df["fa"], df["fb"] = np.where(fa < fb, fa, fb), np.where(fa < fb, fb, fa)
    k = k.drop_duplicates(["fa", "fb", "epoch"]) if cfg == "spherical" else k
    k["kidx"] = np.arange(len(k)); o["oidx"] = np.arange(len(o))
    j = k[["fa", "fb", "t", "kidx", "min_range", "obj1", "obj2"]].merge(o[["fa", "fb", "t", "oidx", "miss_km"]], on=["fa", "fb"],
                                                                        suffixes=("_k", "_o"))
    j["dt"] = (j.t_o - j.t_k).abs()
    j = j[j.dt <= tol_s].sort_values("dt").drop_duplicates("kidx").drop_duplicates("oidx")
    fk = np.zeros(len(k), bool); fk[j.kidx.values] = True
    fo = np.zeros(len(o), bool); fo[j.oidx.values] = True
    q = [0.5, 0.9, 0.99, 0.999]
    res = dict(config=cfg, key_events=int(len(k)), our_events=int(len(o)), matched=int(len(j)),
               recall=float(fk.mean()) if len(k) else None, precision=float(fo.mean()) if len(o) else None,
               abs_dTCA_ms_quantiles=dict(zip(map(str, q), (np.quantile(j.dt, q) * 1e3).round(3).tolist())) if len(j) else {},
               abs_dmiss_m_quantiles=dict(zip(map(str, q), np.quantile(np.abs(j.miss_km - j.min_range) * 1e3, q).round(3).tolist())) if len(j) else {})
    # by object class of the pair (the less common class wins)
    order = ["osiris_rex", "maneuver", "historical_cdm", "fictitious", "tle"]
    pair_cls = lambda a, b: min((classes.get(a, "tle"), classes.get(b, "tle")), key=order.index)
    k["cls"] = [pair_cls(a, b) for a, b in zip(k.fa, k.fb)]
    o["cls"] = [pair_cls(a, b) for a, b in zip(o.fa, o.fb)]
    res["by_class"] = {}
    for c in order:
        mk, mo = k.cls == c, o.cls == c
        if mk.any() or mo.any():
            res["by_class"][c] = dict(key_events=int(mk.sum()), our_events=int(mo.sum()),
                                      recall=float(fk[mk.to_numpy()].mean()) if mk.any() else None,
                                      precision=float(fo[mo.to_numpy()].mean()) if mo.any() else None)
    return res, k[~fk], o[~fo]


def screen_and_compare(grid_dir, sph_key, sfsh_key, jobs=4):
    idx = json.loads((Path(grid_dir) / "index.json").read_text())
    objs = pd.DataFrame(idx["objects"])
    objs = objs[objs.valid_steps > 0]
    objs["norad"] = pd.to_numeric(objs.designator, errors="coerce").fillna(-1).astype(int)
    objs["file"] = objs.file.str.split("/").str[-1]
    for c in ("name", "type", "rcs"):
        objs[c] = objs.get(c, "")
    objs["type"], objs["rcs"] = "", ""
    classes = dict(zip(objs.file, objs.cls))
    sv = pd.read_csv(ROOT / "data/ivv/AerospaceIVVDataset_20251009a_Size_ScreeningVolumes.csv.gz").drop_duplicates("catalog_num")
    volumes = {int(r.catalog_num): (r._4, r._5, r._6) for r in sv.itertuples()}
    screening.V_MAX = 21.0                 # the hyperbolic re-entry capsule approaches LEO objects at up to ~20 km/s
    keys = {"spherical": pd.read_csv(sph_key, low_memory=False), "sfsh": pd.read_csv(sfsh_key, low_memory=False)}
    log(f"screening {len(objs)} ephemerides ({objs.norad.nunique()} objects)")
    t0 = time.time()
    ev, n = screening.screen(objs, WIN0, end=WIN1, d_km=10.0, volumes=volumes, max_alt_km=None, min_vrel=0.0,
                             n_jobs=jobs, keep_states=False, grid=dict(root=grid_dir, t_ref=WIN0 - PAD), dt_s=10.0)
    secs = time.time() - t0
    log(f"{len(ev)} events in {secs:.0f} s")
    out = dict(window=[str(WIN0), str(WIN1)], ephemerides=int(len(objs)), objects=int(objs.norad.nunique()),
               convert=json.loads((Path(grid_dir) / "convert_log.json").read_text()), screen_seconds=round(secs),
               events=int(len(ev)), grid_dt_s=DT, step_s=10.0)
    for cfg in ("spherical", "sfsh"):
        r, mk, mo = compare(ev, keys[cfg], cfg, classes)
        out[cfg] = r
        cols_k = [c for c in ("obj1", "obj2", "fa", "fb", "epoch", "min_range", "cls") if c in mk]
        mk[cols_k].to_csv(OUT / f"ephem_{cfg}_missed.csv.gz", index=False, compression="gzip")
        cols_o = [c for c in ("i", "j", "fa", "fb", "tca", "miss_km", "vrel_kms", "met1", "met2", "cls") if c in mo]
        mo[cols_o].to_csv(OUT / f"ephem_{cfg}_extra.csv.gz", index=False, compression="gzip")
        log(cfg, json.dumps({x: r[x] for x in ("recall", "precision", "matched", "key_events", "our_events")}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ephem_screening_verification.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "convert":
        convert(sys.argv[2])
    else:
        screen_and_compare(sys.argv[2], sys.argv[3], sys.argv[4], jobs=int(os.environ.get("JOBS", "4")))
