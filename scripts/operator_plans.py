"""Phase 7: operators' own orbit solutions as 'intended course'.

CelesTrak publishes supplemental element sets (SupGP) fitted to ephemerides that operators such as
SpaceX (Starlink), OneWeb and others publish, including their planned manoeuvres. For every such
satellite this compares the operator-based orbit with the independent radar-tracked element set from
Space-Track at the latter's epoch, in radial / along-track / cross-track components:

* a large offset means the satellite is not where its operator says (a departure from plan, an
  unannounced manoeuvre, or a stale operator file), or that radar tracking lags a planned manoeuvre;
* the distribution of offsets across thousands of satellites measures the real accuracy of public
  radar-tracked element sets for active satellites.

Writes store/operators/plan_offsets.parquet and store/operators/summary.json.
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sgp4.api import Satrec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C                                       # noqa: E402
from observatory import predictor as P                                    # noqa: E402
from observatory.spacetrack import SpaceTrack                             # noqa: E402

UA = {"User-Agent": "ThermoSwarm-Observatory (research)"}
FILES = ["starlink", "oneweb", "planet", "iridium", "orbcomm", "ses", "intelsat", "telesat", "kuiper"]
URL = "https://celestrak.org/NORAD/elements/supplemental/sup-gp.php?FILE={f}&FORMAT=tle"
DEPART_KM = 2.0


def fetch_supgp():
    out = []
    for f in FILES:
        try:
            r = requests.get(URL.format(f=f), headers=UA, timeout=300)
            r.raise_for_status()
            L = [l.rstrip() for l in r.text.splitlines() if l.strip()]
            for k in range(0, len(L) - 2, 3):
                if L[k + 1].startswith("1 ") and L[k + 2].startswith("2 "):
                    out.append(dict(file=f, name=L[k].strip(), l1=L[k + 1], l2=L[k + 2], norad=int(L[k + 1][2:7])))
        except Exception as ex:                                          # noqa: BLE001
            print("SupGP", f, "failed:", ex)
        time.sleep(2)
    return pd.DataFrame(out)


def main():
    sup = fetch_supgp()
    if sup.empty:
        print("no SupGP data")
        return 1
    st = SpaceTrack()
    ids = sorted(sup.norad.unique())
    rows = []
    for k in range(0, len(ids), 500):
        part = st.query("class/gp/NORAD_CAT_ID/" + ",".join(map(str, ids[k:k + 500])) +
                        "/predicates/NORAD_CAT_ID,EPOCH,TLE_LINE1,TLE_LINE2/format/json")
        rows += part
    st.close()
    gp = pd.DataFrame(rows)
    gp["norad"] = gp.NORAD_CAT_ID.astype(int)
    gp = gp.drop_duplicates("norad").set_index("norad")
    res = []
    for _, s in sup.iterrows():
        if s.norad not in gp.index:
            continue
        g = gp.loc[s.norad]
        a = Satrec.twoline2rv(s.l1, s.l2)
        b = Satrec.twoline2rv(g.TLE_LINE1, g.TLE_LINE2)
        jd_b = b.jdsatepoch + b.jdsatepochF
        jd = max(a.jdsatepoch + a.jdsatepochF, jd_b)   # where the freshest information is
        ea, ra, va = a.sgp4(np.floor(jd), jd - np.floor(jd))
        eb, rb, vb = b.sgp4(np.floor(jd), jd - np.floor(jd))
        if ea or eb:
            continue
        rh, th, nh = P.rtn(np.array([ra]), np.array([va]))
        d = np.array(rb) - np.array(ra)
        res.append(dict(file=s.file, norad=int(s.norad), name=s.name,
                        sup_epoch_jd=a.jdsatepoch + a.jdsatepochF, st_epoch_jd=jd_b, compare_jd=jd,
                        dR_km=float(d @ rh[0]), dT_km=float(d @ th[0]), dN_km=float(d @ nh[0]),
                        alt_km=float(np.linalg.norm(ra) - P.RE)))
    R = pd.DataFrame(res)
    out = C.STORE / "operators"
    # operator orbit history (mean motion etc. of each day's operator-based set): true manoeuvres
    el = []
    for _, s in sup.iterrows():
        a = Satrec.twoline2rv(s.l1, s.l2)
        el.append(dict(file=s.file, norad=int(s.norad), epoch_jd=a.jdsatepoch + a.jdsatepochF,
                       n_rev_day=a.no_kozai * 1440 / (2 * np.pi), ecc=a.ecco, inc_deg=np.degrees(a.inclo),
                       bstar=a.bstar))
    E = pd.DataFrame(el)
    hf = out / "supgp_history.parquet"
    out.mkdir(parents=True, exist_ok=True)
    if hf.exists():
        E = pd.concat([pd.read_parquet(hf), E]).drop_duplicates(["norad", "epoch_jd"])
    E = E[E.epoch_jd > E.epoch_jd.max() - 90]
    E.to_parquet(hf, index=False)
    out.mkdir(parents=True, exist_ok=True)
    R["age_gap_d"] = R.st_epoch_jd - R.sup_epoch_jd
    R["d3_km"] = np.sqrt(R.dR_km ** 2 + R.dT_km ** 2 + R.dN_km ** 2)
    # expected disagreement: the radar-tracked set propagated over the epoch gap (precise-orbit-
    # calibrated element-set error model); a departure is far outside it
    from observatory.errmodel import ErrorModel
    em = ErrorModel.load()
    sg = em.sigmas_vec(R.alt_km.to_numpy(), R.age_gap_d.abs().to_numpy(), "quiet")
    R["z_T"] = R.dT_km.abs() / np.hypot(sg[:, 1], 0.2)
    R["z_R"] = R.dR_km.abs() / np.hypot(sg[:, 0], 0.05)
    R["departed"] = ((R.z_T > 4) | (R.z_R > 4)) & (R.d3_km > DEPART_KM) & (R.age_gap_d.abs() < 2)
    hist = out / "plan_offsets.parquet"
    R["day"] = str(pd.Timestamp.now("UTC").date())
    old = pd.read_parquet(hist) if hist.exists() else pd.DataFrame()
    if len(old):
        old = old[old.day != R.day.iloc[0]]
    pd.concat([old, R]).to_parquet(hist, index=False)
    summ = dict(day=R.day.iloc[0], satellites=int(len(R)),
                by_file={f: dict(n=int(len(g)), median_3d_km=round(float(g.d3_km.median()), 3),
                                 p90_3d_km=round(float(g.d3_km.quantile(0.9)), 3),
                                 median_abs_T_km=round(float(g.dT_km.abs().median()), 3),
                                 departed=int(g.departed.sum()))
                         for f, g in R.groupby("file")},
                departures=R[R.departed].sort_values("d3_km", ascending=False).head(50)[
                    ["file", "norad", "name", "dR_km", "dT_km", "dN_km", "d3_km", "z_T", "z_R", "age_gap_d"]].round(3).to_dict("records"))
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: v for k, v in summ.items() if k != "departures"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
