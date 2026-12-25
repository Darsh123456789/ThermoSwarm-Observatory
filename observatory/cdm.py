"""CCSDS Conjunction Data Message (CCSDS 508.0-B-1, KVN) writer.

Sentinel publishes its riskiest close approaches as CDMs so operators' own tools can read them.
States are converted from SGP4's TEME frame to EME2000 (frames.py). Each object's covariance is its
radial / in-track / cross-track covariance at TCA (m^2) from the calibrated element-set error model,
with the storm rule's factor applied during storms. That model has no velocity part, so the velocity
terms, which the standard obliges us to give, are zero: 5.2.8 tells readers to discount such rows. The headline COLLISION_PROBABILITY is the standard
2-D Pc from those covariances; the storm-aware values (Pc with today's measured drag interval, and
the worst case inside it), the dilution flag and the hard-body radius are carried as COMMENT lines,
which any CDM reader ignores, so the messages stay standard. Check a message with cdm_check.validate_cdm.
"""
import re

import numpy as np
import pandas as pd

from .ccsds_oem import EXCHANGE_FRAME, ORIGINATOR_PLACEHOLDER as ORIGINATOR, PLACEHOLDER_NOTE
from .cdm_check import OBJECT
from .frames import convert_states

VELOCITY_TERMS = [k for k, spec in OBJECT.items() if spec.block == "covariance" and spec.needed and "DOT" in k]


def _f(x, nd=6):
    """Fixed point. A missing value is an error: a 0 in its place would be read as a measurement."""
    if x is None or not np.isfinite(float(x)):
        raise ValueError("missing or infinite value in a conjunction event")
    return f"{float(x):.{nd}f}"


def _e(x):
    _f(x)
    return f"{float(x):.6e}"


def _known(x):
    return x is not None and np.isfinite(float(x))


def _utc(t):
    t = pd.Timestamp(t)
    return t if t.tzinfo is None else t.tz_convert("UTC").tz_localize(None)


def _text(x, default):
    """Upper case and printable ASCII, as 6.2.2.2 and 6.2.3.3 require."""
    x = "" if x is None or x != x else re.sub(r"[^ -~]", "?", str(x)).strip().upper()
    return x or str(default)


def write_cdm(e, created=None, message_id=None, ref_frame=EXCHANGE_FRAME):
    """KVN text for one assessed event (a Sentinel event dict with r1, v1, r2, v2 in TEME km)."""
    created = _utc(pd.Timestamp.now("UTC") if created is None else created)
    tca = _utc(e["tca"]).round("us")
    both = convert_states([[*e["r1"], *e["v1"]], [*e["r2"], *e["v2"]]], "TEME", ref_frame, [tca, tca])
    (r1, v1), (r2, v2) = both.reshape(2, 2, 3)
    # relative position of object 2 in object 1's RTN frame at TCA
    R = r1 / np.linalg.norm(r1); N = np.cross(r1, v1); N /= np.linalg.norm(N); T = np.cross(N, R)
    d = (r2 - r1) * 1e3
    dv = (v2 - v1) * 1e3
    mid = message_id or f"TSO_{created:%Y%m%dT%H%M%S}_{tca:%Y%m%dT%H%M%S}_{int(e['i'])}_{int(e['j'])}"
    L = [
        "CCSDS_CDM_VERS = 1.0",
        f"COMMENT {PLACEHOLDER_NOTE}",
        f"CREATION_DATE = {created:%Y-%m-%dT%H:%M:%S.%f}"[:-3],
        f"ORIGINATOR = {ORIGINATOR}",
        f"MESSAGE_FOR = {_text(e.get('name_i'), e['i'])}",
        f"MESSAGE_ID = {mid}",
        "COMMENT Research prototype, not an operational conjunction service. Element-set based; covariance from "
        "a calibrated empirical error model.",
    ]
    if _known(e.get("hbr_m")):
        L.append(f"COMMENT HBR = {_f(e['hbr_m'])} [m]")
    if _known(e.get("pc_storm")):
        L.append(f"COMMENT STORM_AWARE_PC = {_e(e['pc_storm'])}")
    if _known(e.get("pc_max")):
        L.append(f"COMMENT WORST_CASE_PC_IN_DRAG_INTERVAL = {_e(e['pc_max'])}")
    if e.get("covariance_diluted") is not None:
        L.append(f"COMMENT COVARIANCE_DILUTED = {'YES' if e['covariance_diluted'] else 'NO'}")
    if _known(e.get("mahalanobis")):
        L.append(f"COMMENT MAHALANOBIS_DISTANCE = {_f(e['mahalanobis'], 3)}")
    L += [
        f"TCA = {tca:%Y-%m-%dT%H:%M:%S.%f}",
        f"MISS_DISTANCE = {_f(np.linalg.norm(d), 3)} [m]",
        f"RELATIVE_SPEED = {_f(np.linalg.norm(dv), 3)} [m/s]",
        f"RELATIVE_POSITION_R = {_f(d @ R, 3)} [m]",
        f"RELATIVE_POSITION_T = {_f(d @ T, 3)} [m]",
        f"RELATIVE_POSITION_N = {_f(d @ N, 3)} [m]",
        f"RELATIVE_VELOCITY_R = {_f(dv @ R, 4)} [m/s]",
        f"RELATIVE_VELOCITY_T = {_f(dv @ T, 4)} [m/s]",
        f"RELATIVE_VELOCITY_N = {_f(dv @ N, 4)} [m/s]",
    ]
    if _known(e.get("pc_nominal")):
        L += [f"COLLISION_PROBABILITY = {_e(e['pc_nominal'])}", "COLLISION_PROBABILITY_METHOD = FOSTER-1992"]
    for k, (r, v) in ((1, (r1, v1)), (2, (r2, v2))):
        oid = int(e["i"] if k == 1 else e["j"])
        sR, sT, sN = (float(e.get(f"sig{c}{k}_km", np.nan)) * 1e3 for c in "RTN")
        ij = "i" if k == 1 else "j"
        typ = _text(e.get(f"type_{ij}"), "UNKNOWN")
        intl = _text(e.get(f"intl_{ij}"), "UNKNOWN")
        L += [
            f"OBJECT = OBJECT{k}",
            f"OBJECT_DESIGNATOR = {oid:05d}",
            "CATALOG_NAME = SATCAT",
            f"OBJECT_NAME = {_text(e.get(f'name_{ij}'), oid)}",
            f"INTERNATIONAL_DESIGNATOR = {intl if re.fullmatch(r'[0-9]{4}-[0-9]{3}[A-Z]{1,3}', intl) else 'UNKNOWN'}",
            f"OBJECT_TYPE = {typ if typ in ('PAYLOAD', 'ROCKET BODY', 'DEBRIS') else 'UNKNOWN'}",
            "EPHEMERIS_NAME = NONE",
            "COVARIANCE_METHOD = DEFAULT",
            f"MANEUVERABLE = {'NO' if typ in ('DEBRIS', 'ROCKET BODY') else 'N/A'}",
            f"REF_FRAME = {ref_frame}",
            f"X = {_f(r[0])} [km]", f"Y = {_f(r[1])} [km]", f"Z = {_f(r[2])} [km]",
            f"X_DOT = {_f(v[0], 9)} [km/s]", f"Y_DOT = {_f(v[1], 9)} [km/s]", f"Z_DOT = {_f(v[2], 9)} [km/s]",
            "COMMENT Position covariance from an empirical error model, not from an orbit determination.",
            "COMMENT Velocity covariance is not available: its terms are 0, to be discounted (508.0-B-1 5.2.8).",
            f"CR_R = {_e(sR ** 2)} [m**2]", "CT_R = 0.000000e+00 [m**2]", f"CT_T = {_e(sT ** 2)} [m**2]",
            "CN_R = 0.000000e+00 [m**2]", "CN_T = 0.000000e+00 [m**2]", f"CN_N = {_e(sN ** 2)} [m**2]",
        ]
        L += [f"{key} = 0.000000e+00 [{OBJECT[key].unit}]" for key in VELOCITY_TERMS]
    return "\n".join(L) + "\n"
