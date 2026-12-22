"""Course-Deviation Monitor: did an object leave the path the Predictor expected, and why?

Every day the Predictor issues, for each object, a predicted trajectory with a physics-based
uncertainty (orbit fit + storm-time atmosphere + calibrated model error). When new tracking arrives,
the object's new element sets are compared with what was predicted for their epochs:

    z_c = (observed_c - predicted_c) / sqrt(sigma_pred_c^2 + sigma_obs_c^2)     c in R, T, N

An object whose new positions fall outside the predicted uncertainty (chi-square test over its new
element sets) has *deviated*. The monitor then asks which explanation fits best:

* **atmosphere**: the along-track offset matches the common offset of other objects at the same
  altitude (a density error that hit the whole band, not this object);
* **impulse**: an instantaneous velocity change between the last expected-consistent element set and
  the first deviating one explains the data (unseen.impulse); a payload able to manoeuvre ->
  *manoeuvre*; debris or a rocket body -> *impact or fragmentation*;
* **drag change**: refitting the drag coefficient on the new sets removes the deviation and the
  coefficient changed significantly (attitude change, tumbling, deployed panels or sails, loss of
  control);
* **plan departure**: for satellites whose operators publish their planned orbits (supplemental
  element sets), the tracked path departs from the operator's own plan;
* **unexplained**: none of the above - kept for an analyst.
"""
import numpy as np

from . import predictor as P

SIG_OBS = P.SIG_RTN_KM
CHI2_99_3 = 11.345            # chi-square, 3 dof, 99%


def residuals(fit, tles_new, unc_fn=None, per_set=3):
    """Normalised residuals of new element sets (epochs after the fit epoch) against the fit's
    prediction. unc_fn(t_s) -> (q, 3) predicted sigmas in R, T, N (km); default: orbit-fit only.
    Returns list of dicts per new element set (epoch_jd, lead_d, d_rtn_km, z_rtn, chi2)."""
    from sgp4.api import Satrec
    out = []
    for l1, l2 in tles_new:
        s = Satrec.twoline2rv(l1, l2)
        ep = s.jdsatepoch + s.jdsatepochF
        if ep <= fit.jd0:
            continue
        Pd = 2 * np.pi / s.no_kozai / 1440.0
        jd = ep + np.linspace(-Pd / 4, Pd / 4, per_set)
        e, r, v = s.sgp4_array(np.floor(jd), jd - np.floor(jd))
        ok = (e == 0) & (jd >= fit.jd0)              # the prediction starts at the fit epoch
        if not ok.any():
            continue
        tq = (jd[ok] - fit.jd0) * 86400.0
        if tq.max() > (fit.env.t[-1] - 120):
            continue
        tt, st = fit.predict(tq.max() + 120)
        pr = P.hermite(tt, st, tq)[:, 0]
        rh, th, nh = P.rtn(r[ok], v[ok])
        d = r[ok] - pr
        dq = np.c_[np.einsum("ij,ij->i", d, rh), np.einsum("ij,ij->i", d, th), np.einsum("ij,ij->i", d, nh)]
        drtn = dq.mean(axis=0)
        sp = unc_fn(np.array([tq.mean()]))[0] if unc_fn is not None else np.zeros(3)
        # rms over the samples: a plane change oscillates over the orbit and its mean can vanish
        z = np.copysign(np.sqrt((dq ** 2).mean(axis=0)), drtn) / np.sqrt(sp ** 2 + SIG_OBS ** 2)
        out.append(dict(epoch_jd=ep, lead_d=(ep - fit.jd0), d_rtn_km=drtn, sigma_pred_km=sp, z_rtn=z,
                        chi2=float(z @ z)))
    return out


def deviation_test(res, alpha_chi2=CHI2_99_3):
    """Deviation verdict from the residual list: the first element set whose chi2 exceeds the
    threshold, the largest |z|, and the along-track offset at that set."""
    if not res:
        return dict(deviated=False, n_sets=0)
    chi = np.array([r["chi2"] for r in res])
    bad = np.where(chi > alpha_chi2)[0]
    zmax = max(float(np.abs(r["z_rtn"]).max()) for r in res)
    if len(bad) == 0:
        return dict(deviated=False, n_sets=len(res), z_max=zmax)
    f = res[bad[0]]
    return dict(deviated=True, n_sets=len(res), first_epoch_jd=f["epoch_jd"], lead_d=f["lead_d"],
                z_max=zmax, chi2=f["chi2"], d_rtn_km=[float(x) for x in f["d_rtn_km"]],
                share_deviating=float(len(bad) / len(res)))


def band_offsets(dev_rows, alt_edges=(150, 300, 350, 400, 450, 500, 550, 600, 700, 850, 1000, 1500, 2000)):
    """Median along-track offset per altitude band and day among all objects (robust to the few that
    manoeuvred): the atmosphere's common signature. dev_rows: iterable of dict(alt_km, day, dT_km)."""
    import pandas as pd
    d = pd.DataFrame(list(dev_rows))
    if d.empty:
        return d
    d["band"] = pd.cut(d.alt_km, list(alt_edges))
    g = d.groupby(["band", "day"], observed=True).dT_km
    return pd.DataFrame(dict(median_dT_km=g.median(), mad_dT_km=g.apply(lambda x: float(np.median(np.abs(x - x.median())))),
                             n=g.size())).reset_index()


def band_offset_at(rows, alt_km, lead_d, norad=None, half_km=25.0, max_dlead_d=0.35, min_objects=5):
    """Common along-track offset (median, MAD in km) of the objects within half_km of alt_km, each taken
    at its element set nearest in lead time to lead_d: drag offsets grow with lead time, so sets of
    different age must not be mixed. rows: dicts norad, alt_km, lead_d, dT_km. The object itself is left
    out. (None, None) with fewer than min_objects."""
    best = {}
    for x in rows:
        gap = abs(x["lead_d"] - lead_d)
        if x["norad"] == norad or abs(x["alt_km"] - alt_km) > half_km or gap > max_dlead_d:
            continue
        if x["norad"] not in best or gap < best[x["norad"]][0]:
            best[x["norad"]] = (gap, x["dT_km"])
    if len(best) < min_objects:
        return None, None
    d = np.array([b[1] for b in best.values()])
    return float(np.median(d)), float(np.median(np.abs(d - np.median(d))))


def attribute(dev, sigma_T_km, band_dT_km=None, band_mad_km=None, impulse=None, dv_floor_ms=1.0,
              lnB_change=None, lnB_sigma=None, can_manoeuvre=None, plan_dev_km=None, plan_sigma_km=None):
    """Most likely cause of a deviation and the evidence for each. Inputs that are unknown are None.

    dev: deviation_test output (deviated=True); sigma_T_km: predicted along-track sigma at that set;
    band_*: common along-track offset of the object's altitude band that day; impulse: dict from
    unseen.impulse (dv_ms, dv_sigma_ms, chi2_min); lnB_*: change of fitted ln B on the new sets and its
    sigma; can_manoeuvre: active payload with propulsion; plan_*: offset from the operator's plan."""
    ev = {}
    dT = dev["d_rtn_km"][1]
    # density only acts along-track: without a significant dT there is nothing for it to explain
    if band_dT_km is not None and np.isfinite(band_dT_km) and abs(dT) > 2 * sigma_T_km:
        spread = np.hypot(sigma_T_km, 1.4826 * (band_mad_km or 0.0))
        ev["atmosphere"] = float(abs(dT - band_dT_km) / max(spread, 1e-3))   # small = consistent with band
    if impulse is not None and impulse.get("dv_ms") is not None:
        snr = impulse["dv_ms"] / max(impulse.get("dv_sigma_ms") or dv_floor_ms, dv_floor_ms)
        ev["impulse_snr"] = float(snr)
        ev["dv_ms"] = float(impulse["dv_ms"])
    if lnB_change is not None and lnB_sigma:
        ev["drag_change_z"] = float(lnB_change / lnB_sigma)
    if plan_dev_km is not None and plan_sigma_km:
        ev["plan_z"] = float(abs(plan_dev_km) / plan_sigma_km)

    cause, conf = "unexplained", 0.0
    if "plan_z" in ev and ev["plan_z"] > 3:
        cause, conf = "departed from operator plan", min(1.0, ev["plan_z"] / 6)
    if ev.get("impulse_snr", 0) > 3 and ev.get("atmosphere", 99) > 2:
        cause = "manoeuvre" if can_manoeuvre else ("impact or fragmentation" if can_manoeuvre is False else "impulse (manoeuvre or impact)")
        conf = min(1.0, ev["impulse_snr"] / 8)
    elif ev.get("atmosphere", 99) <= 2:
        cause, conf = "atmosphere (whole altitude band)", float(np.exp(-0.5 * ev["atmosphere"] ** 2))
    elif abs(ev.get("drag_change_z", 0)) > 3:
        cause = "drag change (attitude, configuration or loss of control)"
        conf = min(1.0, abs(ev["drag_change_z"]) / 8)
    return dict(cause=cause, confidence=round(conf, 3), evidence=ev)


def manoeuvres_in_truth(t_jd, r, v, min_da_m=100.0, n_orb=3):
    """Ground-truth manoeuvres from a precise orbit: steps in the semi-major axis, averaged over whole
    orbits (which removes the short-period gravity terms), larger than min_da_m between the n_orb
    orbits before and after a time. Drag changes a by metres per orbit, so a 100 m step corresponds to
    a velocity change of roughly 0.05 m/s or more. Returns list of (jd, da_m), one per event."""
    s = (np.asarray(t_jd) - t_jd[0]) * 86400.0
    rr = np.linalg.norm(r, axis=1)
    vv = np.linalg.norm(v, axis=1)
    a = 1.0 / (2.0 / rr - vv ** 2 / P.MU) * 1e3
    ok = np.isfinite(a)
    s, a = s[ok], a[ok]
    Pd = 2 * np.pi * np.sqrt((np.median(a) / 1e3) ** 3 / P.MU)
    grid = np.arange(s[0], s[-1], 10.0)
    # no interpolation across data gaps longer than 10 minutes
    gap = np.interp(grid, s[1:], np.diff(s)) > 600
    ag = np.interp(grid, s, a)
    w = int(round(Pd / 10.0))
    c = np.cumsum(np.r_[0.0, ag])
    am = (c[w:] - c[:-w]) / w                                      # one-orbit mean starting at each grid point
    bad = np.convolve(gap.astype(float), np.ones(w), mode="valid")[:len(am)] > 0
    am[bad] = np.nan
    out, j, W = [], n_orb * w, n_orb * w
    while j + W < len(am):
        before = np.nanmean(am[j - W:j:w]) if np.isfinite(am[j - W:j:w]).any() else np.nan
        after = np.nanmean(am[j + w:j + w + W:w]) if np.isfinite(am[j + w:j + w + W:w]).any() else np.nan
        da = after - before
        if np.isfinite(da) and abs(da) > min_da_m:
            # refine: the step's centre is where the one-orbit mean changes fastest
            seg = am[j - w:j + 2 * w]
            k = int(np.nanargmax(np.abs(np.diff(seg)))) if np.isfinite(seg).sum() > 2 else w
            out.append((float(t_jd[0] + grid[j - w + k + w // 2] / 86400.0), float(da)))
            j += 2 * W
        else:
            j += w // 4
    return out
