"""Validate unseen-object inference by planting impacts in synthetic element-set histories.

Trial: a target on a random LEO orbit is struck at a random time by an impactor on a random crossing
orbit; the momentum it receives points along the impactor's relative velocity. 'Before' and 'after'
element sets are fitted to the true trajectory (in the element-set text format, which itself limits
precision to ~10 m / ~10 mm/s) with orbit-determination noise added at their epochs. We then recover
the impact time, the velocity change and the impactor's orbital plane, and report errors and the
detection floor by noise level. A second test hides a debris cloud in one orbital plane, lets it hit
six unrelated objects over three weeks, and checks that the clustering finds the cloud's plane.

usage: python scripts/validate_unseen.py [trials]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observatory import config as C                                   # noqa: E402
from observatory.errmodel import ErrorModel                            # noqa: E402
from observatory.unseen import (MU, _prop, _sat, cluster_impactors, elements, fit_set_to_state,  # noqa: E402
                                impactor_fan_from, impulse, plane_at, summarise_fan)
EM = ErrorModel.load()

OUT = C.STORE / "validation_unseen.json"
JD0 = 2461000.5
NOISE = {"good tracking (50 m, 1 cm/s)": (0.05, 1e-5), "typical public element set (200 m, 4 cm/s)": (0.2, 4e-5)}


def rtn(r, v):
    R = r / np.linalg.norm(r); N = np.cross(r, v); N /= np.linalg.norm(N)
    return R, np.cross(N, R), N


def circ_state(rng, alt=None, inc=None, raan=None):
    alt = alt if alt is not None else rng.uniform(450, 950)
    inc = np.radians(inc if inc is not None else rng.uniform(20, 100))
    raan = np.radians(raan if raan is not None else rng.uniform(0, 360))
    u = rng.uniform(0, 2 * np.pi)
    a = C.RE_KM + alt
    node = np.array([np.cos(raan), np.sin(raan), 0])
    h = np.array([np.sin(raan) * np.sin(inc), -np.cos(raan) * np.sin(inc), np.cos(inc)])
    perp = np.cross(h, node)
    r = a * (np.cos(u) * node + np.sin(u) * perp)
    v = np.sqrt(MU / a) * (-np.sin(u) * node + np.cos(u) * perp)
    return r, v


def state_at(lines, jd):
    r, v = _prop(_sat(*lines), jd)
    return r[0], v[0]


def noisy_set(r, v, jd, sig_r, sig_v, rng, norad):
    R, T, N = rtn(r, v)
    dr = rng.normal(0, sig_r, 3) * np.array([0.2, 1.0, 0.3])
    dvv = rng.normal(0, sig_v, 3) * np.array([1.0, 0.3, 0.3])
    return fit_set_to_state(r + dr[0] * R + dr[1] * T + dr[2] * N, v + dvv[0] * R + dvv[1] * T + dvv[2] * N, jd, norad)


def plant(rng, dv_ms, sig, imp_vel=None, target=None, te_offset=None):
    """One impact. Returns before/after sets, truth (t, dv vector, impactor r, v)."""
    r0, v0 = target if target is not None else circ_state(rng)
    exact0 = fit_set_to_state(r0, v0, JD0, 11111)
    te = JD0 + (te_offset if te_offset is not None else rng.uniform(0.4, 1.4))
    r, v = state_at(exact0, te)
    if imp_vel is None:
        R, T, N = rtn(r, v)
        phi = np.radians(rng.uniform(15, 175)) * rng.choice([-1, 1])
        vi = np.linalg.norm(v) * (np.cos(phi) * T + np.sin(phi) * N) + R * rng.normal(0, 0.05)
    else:
        vi = imp_vel(r)
    vrel = vi - v
    dv = vrel / np.linalg.norm(vrel) * dv_ms / 1e3
    after_exact = fit_set_to_state(r, v + dv, te, 11111)
    t1 = te + rng.uniform(0.3, 1.0)
    r1, v1 = state_at(after_exact, t1)
    rb, vb = state_at(exact0, JD0)
    before = noisy_set(rb, vb, JD0, sig[0], sig[1], rng, 11111)
    after = noisy_set(r1, v1, t1, sig[0], sig[1], rng, 11111)
    return before, after, dict(jd=te, dv=dv, r=r, v=v, vi=vi)


def trial_metrics(before, after, truth):
    imp = impulse(before, after, errmodel=EM)
    if imp is None:
        return None
    ang = np.degrees(np.arccos(np.clip(imp["dv_kms"] @ truth["dv"] / (np.linalg.norm(imp["dv_kms"]) * np.linalg.norm(truth["dv"])), -1, 1)))
    fan = impactor_fan_from(imp, n=200)
    sm = summarise_fan(fan, imp["jd"], truth["jd"])
    tru = elements(truth["r"], truth["vi"])
    out = dict(dt_s=abs(imp["jd"] - truth["jd"]) * 86400, t_in_interval=bool(imp["jd_lo"] <= truth["jd"] <= imp["jd_hi"]),
               detected=bool(imp["dv_ms"] >= 3 * imp["dv_sigma_ms"]), dv_rec_ms=imp["dv_ms"],
               dv_true_ms=float(np.linalg.norm(truth["dv"]) * 1e3), dir_err_deg=float(ang))
    if sm and tru:
        out.update(inc_err_deg=abs(sm["inc_deg"] - tru["inc_deg"]),
                   raan_err_deg=abs((sm["raan_ref_deg"] - tru["raan_deg"] + 180) % 360 - 180),
                   rel_speed_err_kms=abs(sm["rel_speed_kms"] - np.linalg.norm(truth["vi"] - truth["v"])))
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = np.random.default_rng(7)
    res = dict(method="synthetic impacts in element-set histories fitted in the TLE text format", trials_per_cell=n,
               single_events={}, hidden_cloud={})
    res["null_trials"] = {}
    for nl, sig in NOISE.items():
        nulls = []
        for _ in range(max(n, 20)):
            r0, v0 = circ_state(rng)
            ex = fit_set_to_state(r0, v0, JD0, 11111)
            t1 = JD0 + rng.uniform(0.7, 2.4)
            r1, v1 = state_at(ex, t1)
            try:
                b = noisy_set(r0, v0, JD0, sig[0], sig[1], rng, 11111)
                a = noisy_set(r1, v1, t1, sig[0], sig[1], rng, 11111)
            except ValueError:
                continue
            imp = impulse(b, a, errmodel=EM)
            if imp:
                nulls.append(imp["dv_ms"])
        nulls = np.array(nulls)
        res["null_trials"][nl] = dict(n=len(nulls), median_ms=round(float(np.median(nulls)), 4),
                                      p99_ms=round(float(np.quantile(nulls, 0.99)), 4),
                                      detection_floor_ms=round(float(np.quantile(nulls, 0.99)), 4))
        print("null", nl, res["null_trials"][nl], flush=True)
    for nl, sig in NOISE.items():
        floor = res["null_trials"][nl]["detection_floor_ms"]
        res["single_events"][nl] = {}
        for dv in (0.05, 0.1, 0.3, 1.0, 3.0):
            rows = []
            for _ in range(n):
                try:
                    b, a, tr = plant(rng, dv, sig)
                except ValueError:
                    continue
                m = trial_metrics(b, a, tr)
                if m:
                    rows.append(m)
            d = pd.DataFrame(rows)
            d["detected"] = d.dv_rec_ms > floor
            q = lambda c, p=0.5: round(float(d[c].quantile(p)), 3) if c in d and len(d) else None
            res["single_events"][nl][f"{dv} m/s"] = dict(
                n=len(d), median_time_err_s=q("dt_s"), median_dv_err_ms=round(float((d.dv_rec_ms - d.dv_true_ms).abs().median()), 4),
                detected=round(float(d.detected.mean()), 3), time_inside_interval=round(float(d.t_in_interval.mean()), 3),
                median_direction_err_deg=q("dir_err_deg"), p90_direction_err_deg=q("dir_err_deg", 0.9),
                median_impactor_inclination_err_deg=q("inc_err_deg"), median_impactor_node_err_deg=q("raan_err_deg"),
                share_plane_within_5deg=round(float(((d.inc_err_deg < 5) & (d.raan_err_deg < 5)).mean()), 3) if "inc_err_deg" in d else None)
            print(nl, dv, res["single_events"][nl][f"{dv} m/s"], flush=True)
    # hidden cloud: impactors are fragments on one plane (inc 98.6, node 140 deg at JD0, 760-800 km)
    inc_c, raan_c = np.radians(98.6), np.radians(140.0)
    hc = np.array([np.sin(raan_c) * np.sin(inc_c), -np.cos(raan_c) * np.sin(inc_c), np.cos(inc_c)])

    def cloud_vel(r):
        rp = r - (r @ hc) * hc                       # project onto the cloud plane (crossing point)
        return np.sqrt(MU / np.linalg.norm(rp)) * np.cross(hc, rp / np.linalg.norm(rp))
    rows, truths = [], []
    for k in range(8):
        # target on another plane at similar altitude, struck where it crosses the cloud's plane
        r0, v0 = circ_state(rng, alt=rng.uniform(765, 795), inc=rng.uniform(50, 90), raan=rng.uniform(0, 360))
        ex = fit_set_to_state(r0, v0, JD0, 20000 + k)
        jd = np.arange(JD0 + 0.3, JD0 + 1.5, 10 / 86400)
        rr, _ = _prop(_sat(*ex), jd)
        kk = int(np.argmin(np.abs(rr @ hc)))         # crossing the cloud plane
        b, a, tr = plant(rng, 2.0, NOISE["typical public element set (200 m, 4 cm/s)"], imp_vel=cloud_vel,
                         target=(r0, v0), te_offset=float(jd[kk] - JD0))
        imp = impulse(b, a, errmodel=EM)
        fan = impactor_fan_from(imp, n=200)
        sm = summarise_fan(fan, imp["jd"], JD0)
        rows.append(dict(norad=20000 + k, t=pd.Timestamp(imp["jd"] - 2440587.5, unit="D"), **sm))
    cand = pd.DataFrame(rows)
    groups = cluster_impactors(cand, inc_tol=3.0, raan_tol=10.0, alt_tol=80.0)
    # decoys: 8 more impacts from random directions must not join the group
    for k in range(8):
        r0, v0 = circ_state(rng, alt=rng.uniform(765, 795))
        b, a, tr = plant(rng, 2.0, NOISE["typical public element set (200 m, 4 cm/s)"], target=(r0, v0))
        imp = impulse(b, a, errmodel=EM)
        sm = summarise_fan(impactor_fan_from(imp, n=200), imp["jd"], JD0)
        rows.append(dict(norad=30000 + k, t=pd.Timestamp(imp["jd"] - 2440587.5, unit="D"), decoy=True, **sm))
    allc = pd.DataFrame(rows)
    groups_mixed = cluster_impactors(allc, inc_tol=3.0, raan_tol=10.0, alt_tol=80.0)
    res["hidden_cloud"] = dict(truth=dict(inc_deg=98.6, raan_deg_at_ref=140.0, alt_km=[760, 800]),
                               cloud_events=8, decoy_events=8,
                               per_event_plane=[dict(inc=round(x.inc_deg, 2), node=round(x.raan_ref_deg, 2)) for x in cand.itertuples()],
                               groups_cloud_only=groups, groups_with_decoys=groups_mixed)
    print(json.dumps(res["hidden_cloud"], indent=1, default=str))
    OUT.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
