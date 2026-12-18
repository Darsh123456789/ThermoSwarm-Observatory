"""Storm re-analysis of the official TraCSS / Aerospace IV&V answer keys (1-8 January 2025, which opens
with the G4 storm of 1 January 2025).

Every answer-key conjunction is assessed twice from the key's own states and covariances:
  official : the key's covariances (COVGEN for catalogue objects), as CSieve did (reproduced to 0.001%)
  storm    : catalogue objects' radial / in-track / cross-track standard deviations multiplied by the
             storm rule's factors for the storm's peak Kp, the object's altitude and its propagation time
The storm rule was fitted on 41 OTHER storms (October 2025 - December 2026), so this week is out of
sample. Special test objects (manoeuvring, reconstructed CDMs, fictitious, OSIRIS-REx) carry their own
covariances and are left unchanged.

Propagation time is taken as time since the window start plus 0.5 day (catalogue element sets were
fitted on or shortly before 1 January); the storm's peak Kp comes from the COVGEN check (GFZ Kp) when
available, else Kp 8- (the lower edge of G4).

usage: python scripts/storm_week_reanalysis.py <spherical_key> <sfsh_key>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                     # noqa: E402
from observatory import pcbatch as P                     # noqa: E402
from observatory.stormrule import StormRule, storm_class  # noqa: E402

WIN0 = pd.Timestamp("2025-01-01T12:00")
OUT = ROOT / "store" / "ivv" / "storm_week_reanalysis.json"
REPLAY = ROOT / "docs" / "replay" / "jan2025.json"


def category(p):
    p = np.nan_to_num(p, nan=0.0)
    return np.where(p >= C.PC_HIGH, 2, np.where(p >= C.PC_MEDIUM, 1, 0))


def load(path):
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path, low_memory=False)
    df["epoch"] = pd.to_datetime(df.epoch)
    return df[np.isfinite(df.prob) & np.isfinite(df.c1_22) & np.isfinite(df.c2_22)].reset_index(drop=True)


def factors(rule, kp, alt, lead):
    """Vectorised rule.factor over (altitude band, lead bin) combinations."""
    from observatory.stormrule import alt_band, lead_bin, ALT_BANDS, LEAD_BINS
    b = np.array([alt_band(a) for a in alt]); l = np.array([lead_bin(x) for x in lead])
    out = np.ones((len(alt), 3))
    for bb in np.unique(b):
        for ll in np.unique(l):
            m = (b == bb) & (l == ll)
            if bb < 0 or ll < 0 or not m.any():
                continue
            a_mid = 0.5 * sum(ALT_BANDS[bb]); l_mid = 0.5 * sum(LEAD_BINS[ll])
            out[m] = rule.factor(kp, a_mid, l_mid)
    return out


def assess(df, hbr, rule, kp):
    r1 = df[["x1", "y1", "z1"]].to_numpy(float); v1 = df[["vx1", "vy1", "vz1"]].to_numpy(float)
    r2 = df[["x2", "y2", "z2"]].to_numpy(float); v2 = df[["vx2", "vy2", "vz2"]].to_numpy(float)
    c1 = P.upper_to_full(*[df[f"c1_{k}"].to_numpy(float) for k in ("11", "12", "13", "22", "23", "33")])
    c2 = P.upper_to_full(*[df[f"c2_{k}"].to_numpy(float) for k in ("11", "12", "13", "22", "23", "33")])
    lead = (df.epoch - WIN0).dt.total_seconds().to_numpy() / 86400 + 0.5
    alt1 = np.linalg.norm(r1, axis=1) - C.RE_KM
    alt2 = np.linalg.norm(r2, axis=1) - C.RE_KM
    k1 = factors(rule, kp, alt1, lead); k2 = factors(rule, kp, alt2, lead)
    k1[df.obj1.to_numpy() >= 90000] = 1.0
    k2[df.obj2.to_numpy() >= 90000] = 1.0
    D1 = np.einsum("ni,ij->nij", k1, np.eye(3)); D2 = np.einsum("ni,ij->nij", k2, np.eye(3))
    s1 = D1 @ c1 @ D1; s2 = D2 @ c2 @ D2
    m0, S0 = P.project(r1, v1, c1, r2, v2, c2)
    m1, S1 = P.project(r1, v1, s1, r2, v2, s2)
    pc0, pc1 = P.pc(m0, S0, hbr), P.pc(m1, S1, hbr)
    dil0, dil1 = P.dilution(m0, S0).astype(bool), P.dilution(m1, S1).astype(bool)
    return dict(pc0=pc0, pc1=pc1, dil0=dil0, dil1=dil1, alt=alt1, lead=lead, kT=np.maximum(k1[:, 1], k2[:, 1]))


def summarise(df, a, label):
    c0, c1 = category(a["pc0"]), category(a["pc1"])
    k = df.prob.to_numpy()
    floor = k <= 1.000001e-10                          # the key stores Pc below 1e-10 as 1e-10
    ok = np.where(floor, a["pc0"] <= 1.000001e-10, np.abs(a["pc0"] - k) <= 0.01 * k)
    agree = float(np.mean(ok))
    out = dict(key=label, conjunctions=int(len(df)), official_pc_reproduced_within_1pct=round(agree, 6),
               high_official=int((c0 == 2).sum()), high_storm=int((c1 == 2).sum()),
               medium_official=int((c0 == 1).sum()), medium_storm=int((c1 == 1).sum()),
               riskier=int((c1 > c0).sum()), less_certain=int((c1 < c0).sum()),
               newly_diluted=int((a["dil1"] & ~a["dil0"]).sum()), diluted_official=int(a["dil0"].sum()),
               diluted_storm=int(a["dil1"].sum()),
               median_storm_factor_T=round(float(np.median(a["kT"])), 3))
    bands = []
    for lo, hi in ((150, 450), (450, 550), (550, 700), (700, 1000), (1000, 2000)):
        m = (a["alt"] >= lo) & (a["alt"] < hi)
        if m.sum() >= 100:
            bands.append(dict(band=f"{lo}-{hi} km", conjunctions=int(m.sum()), riskier=int((c1 > c0)[m].sum()),
                              less_certain=int((c1 < c0)[m].sum()), newly_diluted=int((a["dil1"] & ~a["dil0"])[m].sum())))
    out["by_altitude"] = bands
    days = []
    for d in range(7):
        m = (a["lead"] - 0.5 >= d) & (a["lead"] - 0.5 < d + 1)
        days.append(dict(day=d + 1, conjunctions=int(m.sum()), riskier=int((c1 > c0)[m].sum()),
                         less_certain=int((c1 < c0)[m].sum())))
    out["by_day"] = days
    return out, c0, c1


def main():
    sph, sfsh = load(sys.argv[1]), load(sys.argv[2])
    rule = StormRule.from_json((ROOT / "store/storm/storm_rule.json").read_text())
    kp, kp_src = 7.67, "lower edge of G4 (NOAA reported a G4 storm on 1 January 2025)"
    cg = ROOT / "store/ivv/covgen_storm_check.json"
    if cg.exists():
        v = json.loads(cg.read_text()).get("kp_max_week")
        if v is not None and np.isfinite(v):
            kp, kp_src = float(v), "GFZ Kp, peak of 30 Dec 2024 - 8 Jan 2025"
    sv = pd.read_csv(ROOT / "data/ivv/AerospaceIVVDataset_20251009a_Size_ScreeningVolumes.csv.gz").drop_duplicates("catalog_num")
    hbr_of = dict(zip(sv.catalog_num.astype(int), sv.HBR.astype(float)))
    res = dict(storm=dict(kp_max=kp, cls=storm_class(kp), source=kp_src),
               rule=dict(storms=rule.meta.get("storms"), note="fitted on storms of Oct 2025 - Dec 2026; this week is out of sample"))
    a_s = assess(sph, np.full(len(sph), 1.0), rule, kp)
    res["spherical"], c0s, c1s = summarise(sph, a_s, "10-km spherical, HBR 0.5 m per object")
    hbr = np.array([hbr_of.get(int(a), 0.5) + hbr_of.get(int(b), 0.5) for a, b in zip(sfsh.obj1, sfsh.obj2)])
    a_f = assess(sfsh, hbr, rule, kp)
    res["sfsh"], c0f, c1f = summarise(sfsh, a_f, "Spaceflight Safety Handbook volumes, per-object HBR")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: (v if k in ("storm",) else {x: v[x] for x in v if x not in ("by_altitude", "by_day")} if isinstance(v, dict) else v)
                      for k, v in res.items()}, indent=1, default=float))
    # replay data for the globe: every Handbook-key conjunction whose risk changes, plus the riskiest others
    f = sfsh.assign(pc0=a_f["pc0"], pc1=a_f["pc1"], c0=c0f, c1=c1f, dil0=a_f["dil0"], dil1=a_f["dil1"])
    up = f[f.c1 > f.c0].sort_values("pc1", ascending=False).head(3000)
    down = f[f.c1 < f.c0].sort_values("pc0", ascending=False).head(1500)
    same = f[f.c0 == f.c1].sort_values("pc1", ascending=False).head(500)
    ch = pd.concat([up, down])
    sel = pd.concat([ch, same]).sort_values("epoch")
    REPLAY.parent.mkdir(parents=True, exist_ok=True)
    REPLAY.write_text(json.dumps(dict(
        title="TraCSS IV&V week, 1-8 January 2025 (G4 storm on 1 January)", source="Aerospace CSieve answer key (CC0)",
        storm=res["storm"], counts=dict(shown=int(len(sel)), riskier_total=int((f.c1 > f.c0).sum()),
                                        less_certain_total=int((f.c1 < f.c0).sum())),
        events=[[str(e.epoch)[:19], int(e.obj1), int(e.obj2), round(e.x1, 2), round(e.y1, 2), round(e.z1, 2),
                 round(float(e.min_range), 3), float(f"{e.pc0:.3g}"), float(f"{e.pc1:.3g}"), int(e.c0), int(e.c1), int(e.dil1)]
                for e in sel.itertuples()]), separators=(",", ":")))


if __name__ == "__main__":
    main()
