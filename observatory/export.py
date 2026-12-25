"""Export a Predictor orbit with its physics-based covariance as a CCSDS OEM.

    from observatory.export import export_prediction
    export_prediction(fit, "iss.oem", "ISS (ZARYA)", "1998-067A", hours=72)

A fit made from Space-Track element sets gives states derived from them. Do not commit such an
OEM or publish it: Sentinel, too, publishes states only from republishable sources.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import predictor as P
from .ccsds_oem import EXCHANGE_FRAME, OEM, read_oem, write_oem_kvn, write_oem_xml
from .frames import convert_states
from .physcov import Floor, covariance

WRITERS = {".oem": write_oem_kvn, ".kvn": write_oem_kvn, ".txt": write_oem_kvn, ".xml": write_oem_xml}


def export_prediction(fit, path, object_name, object_id, *, hours=72.0, step_s=60.0, cov_step_s=3600.0,
                      ref_frame=EXCHANGE_FRAME, mult=None, sigma_ln=None, floor=None, n_ens=24, seed=0,
                      meta=None) -> OEM:
    """Write the prediction of ``fit`` (predictor.OrbitFit) from its epoch to ``hours`` later.

    path        .xml writes XML; .oem, .kvn or .txt writes KVN
    object_id   international designator, e.g. 1998-067A
    step_s      state spacing, a multiple of the 20 s integration step
    cov_step_s  covariance spacing, a multiple of 60 s; covariances are in RTN
    mult        density multiplier on fit.env's grid. Default: the one the fit was made with
    sigma_ln    density log-uncertainty. Default: the AI model's if the fit has it, else 0.25
    floor       physcov.Floor. Default: store/predictor/floor.json, which must exist
    meta        extra OEM metadata, e.g. MESSAGE_ID or ORIGINATOR

    Returns what read_oem finds in the written file.

    The Predictor integrates in axes that do not rotate, equal to TEME at the fit epoch. Every state
    is therefore converted with the TEME axes of that one epoch, not of its own date (24 m apart
    after 3 days).
    """
    path = Path(path)
    if path.suffix.lower() not in WRITERS:
        raise ValueError(f"{path.name}: use one of the extensions {sorted(WRITERS)}")
    t_end = hours * 3600.0
    for name, value, unit in (("step_s", step_s, P.STEP_S), ("cov_step_s", cov_step_s, 60.0)):
        if value < unit or value % unit:
            raise ValueError(f"{name} must be a positive multiple of {unit:g} s")
    if t_end < step_s or t_end % step_s:
        raise ValueError("hours must be a whole number of steps")
    if t_end + 120.0 > fit.env.t[-1]:       # beyond it the density would be silently frozen
        raise ValueError(f"the fit's environment ends {fit.env.t[-1] / 3600:.1f} h after its epoch; "
                         "use a longer horizon_days in fit_orbit")
    if not np.isfinite(fit.cov).all():
        raise ValueError("the orbit fit has no valid covariance")
    extra = getattr(fit, "extra", None)
    if mult is None:
        mult = extra[0] if extra is not None else getattr(fit, "mult", None)
    if sigma_ln is None and extra is not None:
        sigma_ln = extra[1]
    if floor is None:
        floor = Floor.from_json(P.fit_file("floor").read_text())

    t0 = pd.Timestamp("1970-01-01", tz="UTC") + pd.Timedelta(round((fit.jd0 - 2440587.5) * 86400e6), "us")
    times, states = fit.predict(t_end, None if mult is None else np.atleast_2d(mult), keep_s=step_s)
    keep = times <= t_end + 1e-6
    epochs = t0 + pd.to_timedelta(times[keep], unit="s")
    xyz = convert_states(states[keep, 0], "TEME", "EME2000", epochs, teme_epoch=t0)
    df = pd.DataFrame(xyz, columns=["x", "y", "z", "vx", "vy", "vz"])
    df.insert(0, "t", epochs)

    tq = np.arange(0.0, t_end + 1e-6, cov_step_s)
    cov = covariance(fit, tq, floor, sigma_ln, mult, n_ens=n_ens, seed=seed)

    WRITERS[path.suffix.lower()](path, {
        "OBJECT_NAME": object_name, "OBJECT_ID": object_id, "CENTER_NAME": "EARTH",
        "REF_FRAME": "EME2000", "TIME_SYSTEM": "UTC",
        "COV_REF_FRAME": "RTN", "COV_EPOCH": t0 + pd.to_timedelta(tq, unit="s"),
        "COMMENT_DATA": ["Research prototype, not an operational product.",
                         "ThermoSwarm Predictor: numerical propagation of an orbit fitted to public element sets."],
        "COMMENT_COV": ["Orbit fit + density ensemble + model-error floor calibrated on position errors.",
                        "Velocity terms of the floor are derived from the position terms and are not calibrated."],
        **(meta or {}),
    }, df, cov, ref_frame=ref_frame)
    return read_oem(path)
