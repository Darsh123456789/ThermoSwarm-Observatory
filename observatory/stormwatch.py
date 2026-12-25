"""Storm Watch: an advisory issued before a geomagnetic storm, not after it.

Inputs: NOAA SWPC's 3-day Kp forecast, the storm rule (Phase B: extra position error by storm
strength, altitude and lead time, fitted on every storm in a year and tested storm-by-storm), the
element-set error model and today's screened close approaches.

Output:
  level       NONE / WATCH (G1-G2 forecast) / WARNING (G3 or stronger)
  scenario    the forecast peak Kp, or, when no storm is forecast, a G2 'what if' so operators always
              know their exposure
  error table expected 1-sigma along-track error of a public element set by altitude band at 1, 2
              and 3 days, quiet vs storm, and the factor between them
  sensitive   close approaches whose risk category or Pc changes most when the storm's extra error is
              applied (quiet assessment vs storm-conditioned assessment of the same encounter), with
              the manoeuvrable object that should prepare a contingency burn
"""
import numpy as np
import pandas as pd

from .stormrule import ALT_BANDS, KP_STORM, storm_class

WHATIF_KP = 6.0          # G2


def level(kp):
    if kp is None or not np.isfinite(kp) or kp < KP_STORM - 1e-6:
        return "NONE"
    return "WARNING" if kp >= KP_STORM + 2 - 1e-6 else "WATCH"


def error_table(em, rule, kp):
    rows = []
    for lo, hi in ALT_BANDS:
        alt = 0.5 * (lo + hi)
        for lead in (1.0, 2.0, 3.0):
            sq = float(em.sigmas(alt, lead, "quiet")[1])
            k = rule.factor(kp, alt, lead) if rule is not None else np.ones(3)
            rows.append(dict(band=f"{lo}-{hi} km", lead_days=lead, sigma_T_quiet_km=sq,
                             sigma_T_storm_km=sq * float(k[1]), factor_T=float(k[1]), factor_R=float(k[0])))
    return rows


def build(ev, em, rule, kp_forecast, band_terms, now, assess_fn, peak_time=None, max_events=20000, near_km=2.0):
    """ev: screened (unassessed or assessed) events; assess_fn: screening.assess."""
    kp_sc = kp_forecast if (kp_forecast is not None and np.isfinite(kp_forecast) and kp_forecast >= KP_STORM - 1e-6) \
        else WHATIF_KP
    whatif = kp_sc == WHATIF_KP and level(kp_forecast) == "NONE"
    out = dict(level=level(kp_forecast), kp_forecast_72h=None if kp_forecast is None else float(kp_forecast),
               peak_time=None if peak_time is None else str(peak_time)[:19],
               scenario=dict(kp=float(kp_sc), cls=storm_class(kp_sc), what_if=bool(whatif)),
               error_table=error_table(em, rule, kp_sc) if rule is not None else [],
               sensitive=[], counts={})
    if ev is None or not len(ev) or rule is None:
        return out
    base_cols = [c for c in ev.columns if c in ("i", "j", "name_i", "name_j", "type_i", "type_j", "rcs_i", "rcs_j",
                                                 "tca", "miss_km", "vrel_kms", "dR_km", "dT_km", "dN_km", "alt_km",
                                                 "r1", "v1", "r2", "v2", "epoch_i", "epoch_j")]
    e = ev[base_cols]
    # encounters that can matter: close, or already at measurable Pc
    if "pc_nominal" in ev:
        keep = (ev.miss_km < near_km) | (ev.pc_nominal > 1e-8)
        e = e[keep.to_numpy()]
    e = e.sort_values("miss_km").head(max_events)
    if e.empty:
        return out
    q = assess_fn(e, em, band_terms or {}, regime="quiet", now=now)
    s = assess_fn(e, em, band_terms or {}, regime="storm", now=now, storm_rule=rule, kp_storm=kp_sc)
    rank = {"low": 0, "medium": 1, "high": 2}
    cq = q.cat_max.map(rank).to_numpy()
    cs = s.cat_max.map(rank).to_numpy()
    ratio = (s.pc_nominal.to_numpy() + 1e-30) / (q.pc_nominal.to_numpy() + 1e-30)
    up, down = cs > cq, cs < cq
    big = (np.abs(np.log10(ratio)) >= np.log10(3)) & (np.maximum(s.pc_nominal, q.pc_nominal) >= 1e-7)
    out["counts"] = dict(assessed=int(len(e)), riskier=int(up.sum()), less_certain=int(down.sum()),
                         pc_changes_3x=int(big.sum()),
                         newly_diluted=int((s.covariance_diluted & ~q.covariance_diluted).sum())
                         if "covariance_diluted" in s else 0)
    sel = np.where(up | down | big)[0]
    order = sel[np.argsort(-np.abs(np.log10(ratio[sel])))] if len(sel) else sel
    for k in order[:100]:
        a, b = q.iloc[k], s.iloc[k]
        movable = [int(x) for x, t in ((a.i, a.get("type_i", "")), (a.j, a.get("type_j", ""))) if str(t).upper() == "PAYLOAD"]
        out["sensitive"].append(dict(i=int(a.i), j=int(a.j), name_i=a.get("name_i", ""), name_j=a.get("name_j", ""),
                                     tca=str(a.tca)[:19], miss_km=float(a.miss_km), alt_km=float(a.alt_km),
                                     pc_quiet=float(a.pc_nominal), pc_storm=float(b.pc_nominal),
                                     pc_max_quiet=float(a.pc_max), pc_max_storm=float(b.pc_max),
                                     cat_quiet=a.cat_max, cat_storm=b.cat_max,
                                     change="riskier" if cs[k] > cq[k] else ("less certain" if cs[k] < cq[k] else
                                                                            ("Pc up" if ratio[k] > 1 else "Pc down")),
                                     prepare_burn=movable))
    return out
