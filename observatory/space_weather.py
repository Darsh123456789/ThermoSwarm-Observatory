"""Space-weather window: every 3 hours, the ThermoSwarm Kp forecast for the next 72 h (median,
10-90% range, storm probability) beside NOAA's, logged for live scoring.
Run as  python -m observatory.space_weather. Writes docs/feed/space_weather.json."""
import json
import sys

import numpy as np
import pandas as pd

from . import config as C
from . import kp_live
from .ingest import fetch_drivers


def main():
    fetch_drivers()
    if not (C.ROOT / "models" / "kp" / "A" / "meta.json").exists():
        print("no trained Kp forecaster yet")
        return 0
    fc = kp_live.forecast()
    kp_live.log_forecast(fc)
    fc = fc.sort_values("valid")
    peak = fc.loc[fc.q50.idxmax()]
    out = dict(issued=str(fc.issue.iloc[0]), model="+".join(sorted(fc.model.unique())),
               missing_inputs=str(fc.missing_inputs.iloc[0]),
               peak=dict(valid=str(peak.valid), q50=float(peak.q50), q90=float(peak.q90)),
               storm_probability_max=float(fc.p_storm.max()) if "p_storm" in fc else None,
               storm_warning=bool(fc.storm_warning.any()) if "storm_warning" in fc else None,
               forecast=[dict(valid=str(r.valid), lead_h=int(r.lead), q10=float(r.q10), q50=float(r.q50), q90=float(r.q90),
                              p_storm=None if "p_storm" not in fc else round(float(r.p_storm), 3),
                              noaa=None if pd.isna(r.noaa_kp) else float(r.noaa_kp)) for r in fc.itertuples()],
               live_record=kp_live.live_scores())
    f = C.ROOT / "docs" / "feed" / "space_weather.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1, default=float))
    err = f.parent / "space_weather_error.txt"
    if err.exists():
        err.unlink()
    print(json.dumps({k: v for k, v in out.items() if k != "forecast"}, default=float))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:                                                    # keep the failure visible in the feed
        import traceback
        f = C.ROOT / "docs" / "feed" / "space_weather_error.txt"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(traceback.format_exc())
        print(traceback.format_exc())
        sys.exit(0)
