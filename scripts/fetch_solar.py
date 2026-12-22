"""Fill store/drivers/solar for observatory/solar_features.py; one failing source does not stop the others.
Writes store/drivers/solar/fetch_report.json (rows, failures, publication lag per year)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import solar_features as sf                               # noqa: E402

rep = {}
for ep in sf.DONKI_FILES:
    try:
        r = sf.update_donki(ep)
        rep[ep] = dict(rows=len(r) if hasattr(r, "__len__") else str(r))
    except Exception as ex:                                              # noqa: BLE001
        rep[ep] = dict(error=type(ex).__name__ + ": " + str(ex).split("api_key")[0][:300])
    print(ep, rep[ep], flush=True)
for f in (sf.update_outlook, sf.backfill_outlook):
    try:
        r = f()
        rep[f.__name__] = dict(rows=len(r[0]), failures=[f"{k}: {v}"[-220:] for k, v in list(r[1].items())[:25]], n_failures=len(r[1])) if isinstance(r, tuple) else dict(rows=len(r))
    except Exception as ex:                                              # noqa: BLE001
        rep[f.__name__] = dict(error=type(ex).__name__ + ": " + str(ex)[:300])
    print(f.__name__, rep[f.__name__], flush=True)
try:
    rep["availability"] = json.loads(sf.availability_report(sf.load_tables()).to_json(orient="records"))
except Exception as ex:                                                  # noqa: BLE001
    rep["availability"] = type(ex).__name__ + ": " + str(ex)[:300]
(ROOT / "store" / "drivers" / "solar" / "fetch_report.json").write_text(json.dumps(rep, indent=1, default=str))
