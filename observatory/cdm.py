"""CCSDS Conjunction Data Message (CCSDS 508.0-B-1, KVN) writer.

Sentinel publishes its riskiest close approaches as CDMs so operators' own tools can read them.
States are converted from SGP4's TEME frame to GCRF (astropy). Each object's covariance is its
radial / in-track / cross-track covariance at TCA (m^2) from the calibrated element-set error model,
with the storm rule's factor applied during storms. The headline COLLISION_PROBABILITY is the standard
2-D Pc from those covariances; the storm-aware values (Pc with today's measured drag interval, and
the worst case inside it), the dilution flag and the hard-body radius are carried as COMMENT lines,
which any CDM reader ignores, so the messages stay standard.
"""
import numpy as np
import pandas as pd

ORIGINATOR = "THERMOSWARM-OBSERVATORY"


def teme_to_gcrf(r_km, v_kms, t):
    from astropy import units as u
    from astropy.coordinates import TEME, GCRS, CartesianRepresentation, CartesianDifferential
    from astropy.time import Time
    tt = Time(pd.Timestamp(t).isoformat(), scale="utc")
    rep = CartesianRepresentation(np.asarray(r_km) * u.km,
                                  differentials=CartesianDifferential(np.asarray(v_kms) * u.km / u.s))
    g = TEME(rep, obstime=tt).transform_to(GCRS(obstime=tt))
    return g.cartesian.xyz.to_value(u.km), g.velocity.d_xyz.to_value(u.km / u.s)


def _f(x, nd=6):
    return f"{float(x):.{nd}f}" if np.isfinite(float(x)) else "0"


def _e(x):
    return f"{float(x):.6e}" if x is not None and np.isfinite(float(x)) else "0"


def write_cdm(e, created=None, message_id=None):
    """KVN text for one assessed event (a Sentinel event dict with r1, v1, r2, v2 in TEME km)."""
    created = pd.Timestamp(created or pd.Timestamp.now("UTC")).tz_localize(None) \
        if pd.Timestamp(created or pd.Timestamp.now("UTC")).tzinfo else pd.Timestamp(created)
    tca = pd.Timestamp(e["tca"])
    r1, v1 = teme_to_gcrf(e["r1"], e["v1"], tca)
    r2, v2 = teme_to_gcrf(e["r2"], e["v2"], tca)
    # relative position of object 2 in object 1's RTN frame at TCA
    R = r1 / np.linalg.norm(r1); N = np.cross(r1, v1); N /= np.linalg.norm(N); T = np.cross(N, R)
    d = (r2 - r1) * 1e3
    dv = (v2 - v1) * 1e3
    mid = message_id or f"TSO_{tca:%Y%m%dT%H%M%S}_{int(e['i'])}_{int(e['j'])}"
    L = [
        "CCSDS_CDM_VERS = 1.0",
        f"CREATION_DATE = {created:%Y-%m-%dT%H:%M:%S.%f}"[:-3],
        f"ORIGINATOR = {ORIGINATOR}",
        f"MESSAGE_FOR = {e.get('name_i') or e['i']}",
        f"MESSAGE_ID = {mid}",
        "COMMENT Research prototype, not an operational conjunction service. Element-set based; covariance from "
        "a calibrated empirical error model.",
        f"COMMENT HBR = {_f(e.get('hbr_m', 1.0), 6)} [m]",
        f"COMMENT STORM_AWARE_PC = {_e(e.get('pc_storm'))}",
        f"COMMENT WORST_CASE_PC_IN_DRAG_INTERVAL = {_e(e.get('pc_max'))}",
        f"COMMENT COVARIANCE_DILUTED = {'YES' if e.get('covariance_diluted') else 'NO'}",
        f"COMMENT MAHALANOBIS_DISTANCE = {_f(e.get('mahalanobis', np.nan), 3)}",
        f"TCA = {tca:%Y-%m-%dT%H:%M:%S.%f}"[:-3],
        f"MISS_DISTANCE = {_f(np.linalg.norm(d), 3)} [m]",
        f"RELATIVE_SPEED = {_f(np.linalg.norm(dv), 3)} [m/s]",
        f"RELATIVE_POSITION_R = {_f(d @ R, 3)} [m]",
        f"RELATIVE_POSITION_T = {_f(d @ T, 3)} [m]",
        f"RELATIVE_POSITION_N = {_f(d @ N, 3)} [m]",
        f"RELATIVE_VELOCITY_R = {_f(dv @ R, 4)} [m/s]",
        f"RELATIVE_VELOCITY_T = {_f(dv @ T, 4)} [m/s]",
        f"RELATIVE_VELOCITY_N = {_f(dv @ N, 4)} [m/s]",
        f"COLLISION_PROBABILITY = {_e(e.get('pc_nominal'))}",
        "COLLISION_PROBABILITY_METHOD = FOSTER-1992",
    ]
    for k, (r, v) in ((1, (r1, v1)), (2, (r2, v2))):
        oid = int(e["i"] if k == 1 else e["j"])
        sR, sT, sN = (float(e.get(f"sig{c}{k}_km", np.nan)) * 1e3 for c in "RTN")
        typ = str(e.get(f"type_{'i' if k == 1 else 'j'}", "") or "UNKNOWN").upper()
        L += [
            f"OBJECT = OBJECT{k}",
            f"OBJECT_DESIGNATOR = {oid:05d}",
            "CATALOG_NAME = SATCAT",
            f"OBJECT_NAME = {(e.get('name_' + ('i' if k == 1 else 'j')) or oid)}",
            "INTERNATIONAL_DESIGNATOR = UNKNOWN",
            f"OBJECT_TYPE = {typ if typ in ('PAYLOAD', 'ROCKET BODY', 'DEBRIS') else 'UNKNOWN'}",
            "EPHEMERIS_NAME = NONE",
            "COVARIANCE_METHOD = CALCULATED",
            f"MANEUVERABLE = {'N/A' if typ == 'PAYLOAD' else 'NO'}",
            "REF_FRAME = GCRF",
            f"X = {_f(r[0])} [km]", f"Y = {_f(r[1])} [km]", f"Z = {_f(r[2])} [km]",
            f"X_DOT = {_f(v[0], 9)} [km/s]", f"Y_DOT = {_f(v[1], 9)} [km/s]", f"Z_DOT = {_f(v[2], 9)} [km/s]",
            f"CR_R = {_e(sR ** 2)} [m**2]", "CT_R = 0.000000e+00 [m**2]", f"CT_T = {_e(sT ** 2)} [m**2]",
            "CN_R = 0.000000e+00 [m**2]", "CN_T = 0.000000e+00 [m**2]", f"CN_N = {_e(sN ** 2)} [m**2]",
        ]
    return "\n".join(L) + "\n"
