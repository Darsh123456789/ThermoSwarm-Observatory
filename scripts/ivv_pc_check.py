"""Phase A1: reproduce the CSieve answer key's Pc, Mahalanobis distance and dilution flag for every
conjunction, from the key's own states and covariances.
usage: python scripts/ivv_pc_check.py <spherical.parquet> <sfsh.parquet> <size_volumes.csv.gz>"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observatory import pcbatch as P

def arrays(df):
    g = lambda *c: df[list(c)].to_numpy(float)
    c1 = P.upper_to_full(*[df[f"c1_{k}"].to_numpy(float) for k in ("11", "12", "13", "22", "23", "33")])
    c2 = P.upper_to_full(*[df[f"c2_{k}"].to_numpy(float) for k in ("11", "12", "13", "22", "23", "33")])
    return g("x1", "y1", "z1"), g("vx1", "vy1", "vz1"), c1, g("x2", "y2", "z2"), g("vx2", "vy2", "vz2"), c2

def compare(df, hbr, label):
    t = time.time()
    r1, v1, c1, r2, v2, c2 = arrays(df)
    m, S = P.project(r1, v1, c1, r2, v2, c2)
    md = P.mahalanobis(r2 - r1, P.combined_inertial(r1, v1, c1, r2, v2, c2))
    pc = P.pc(m, S, hbr)
    dil = P.dilution(m, S)
    ref = df.prob.to_numpy(float)
    floor = ref <= 1.0000001e-10                         # CSieve writes 1e-10 for anything smaller
    valid = np.isfinite(ref) & np.isfinite(pc)
    cmp_ = valid & ~floor
    rat = pc[cmp_] / ref[cmp_]
    lrat = np.abs(np.log10(rat))
    mdr = np.abs(md - df.mdistance.to_numpy(float))
    dref = df.dilution.to_numpy(float)
    dv = np.isfinite(dref) & np.isfinite(dil)
    res = dict(events=int(len(df)), seconds=round(time.time() - t, 1),
               pc_compared=int(cmp_.sum()), pc_at_floor_in_key=int((valid & floor).sum()),
               pc_floor_ours_below_1e10=float(np.mean(pc[valid & floor] <= 1.05e-10)) if (valid & floor).any() else None,
               pc_within_0p1pct=float(np.mean(np.abs(rat - 1) < 1e-3)), pc_within_1pct=float(np.mean(np.abs(rat - 1) < 1e-2)),
               pc_within_5pct=float(np.mean(np.abs(rat - 1) < 5e-2)),
               pc_ratio_p001=float(np.quantile(rat, 0.001)), pc_ratio_p999=float(np.quantile(rat, 0.999)),
               pc_ratio_median=float(np.median(rat)),
               pc_category_agreement=float(np.mean((ref[cmp_] >= 1e-4) == (pc[cmp_] >= 1e-4)) * 0 + np.mean(
                   np.digitize(ref[cmp_], [1e-6, 1e-4]) == np.digitize(pc[cmp_], [1e-6, 1e-4]))),
               mahalanobis_within_1e3_abs=float(np.mean(mdr[np.isfinite(mdr)] < 1e-3)),
               mahalanobis_within_1pct=float(np.mean((mdr / df.mdistance.to_numpy(float))[np.isfinite(mdr)] < 1e-2)),
               dilution_agreement=float(np.mean(dil[dv] == dref[dv])), dilution_compared=int(dv.sum()))
    print(label, json.dumps(res, indent=1))
    out = df[["conj_id", "obj1", "obj2", "prob", "mdistance", "dilution", "min_range"]].copy()
    out["pc_ours"], out["md_ours"], out["dil_ours"] = pc, md, dil
    return res, out

sph = pd.read_parquet(sys.argv[1]); sf = pd.read_parquet(sys.argv[2])
sv = pd.read_csv(sys.argv[3])
print("mapping rows", len(sv), "duplicate ids", int(sv.catalog_num.duplicated().sum()))
print(sv[sv.catalog_num.duplicated(keep=False)].head(6))
sv = sv.drop_duplicates("catalog_num").set_index("catalog_num")
results = {}
results["spherical"], o1 = compare(sph, np.full(len(sph), 1.0), "spherical (HBR 0.5 m + 0.5 m)")
h1 = sf.obj1.map(sv.HBR); h2 = sf.obj2.map(sv.HBR)
print("SFSH objects lacking HBR:", int(h1.isna().sum()), int(h2.isna().sum()))
best = None
for name, h in (("sum", (h1.fillna(0.5) + h2.fillna(0.5)) * 1.0), ("max", np.maximum(h1.fillna(0.5), h2.fillna(0.5))),
                ("obj1x2", 2 * h1.fillna(0.5))):
    s = sf.sample(20000, random_state=0)
    hh = h.loc[s.index].to_numpy(float)
    r, _ = compare(s, hh, f"SFSH sample, HBR rule '{name}'")
    if best is None or r["pc_within_1pct"] > best[1]:
        best = (name, r["pc_within_1pct"], h)
print("best SFSH HBR rule:", best[0])
results["sfsh"], o2 = compare(sf, best[2].to_numpy(float), f"SFSH all ({best[0]})")
results["sfsh"]["hbr_rule"] = best[0]
out = Path(__file__).resolve().parents[1] / "store" / "ivv"
out.mkdir(parents=True, exist_ok=True)
(out / "pc_verification.json").write_text(json.dumps(results, indent=1))
o1.to_parquet(Path(sys.argv[1]).with_name("pc_ours_spherical.parquet")); o2.to_parquet(Path(sys.argv[2]).with_name("pc_ours_sfsh.parquet"))
