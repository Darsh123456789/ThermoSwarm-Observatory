"""NASA CCMC DONKI: WSA-Enlil CME simulations as they were issued (public, no key needed).
https://kauai.ccmc.gsfc.nasa.gov/DONKI/WS/get/WSAEnlilSimulations?startDate=YYYY-MM-DD&endDate=YYYY-MM-DD
For every simulation: when it was completed (so a forecaster could have used it), the predicted
Earth shock-arrival time, glancing-blow flag, Kp estimates for assumed IMF clock angles
(kp_18/90/135/180) and the CME speed. Writes store/drivers/donki_enlil.csv."""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
import os

URLS = ["https://api.nasa.gov/DONKI/WSAEnlilSimulations",                     # needs api_key (DEMO_KEY: 30/h)
        "https://kauai.ccmc.gsfc.nasa.gov/DONKI/WS/get/WSAEnlilSimulations"]
KEY = os.environ.get("NASA_API_KEY") or "DEMO_KEY"


def fetch_range(a, b):
    for url in URLS:
        params = dict(startDate=a, endDate=b)
        if "api.nasa.gov" in url:
            params["api_key"] = KEY
        for k in range(2):
            try:
                r = requests.get(url, params=params, timeout=90)
                if r.status_code == 429:
                    print("rate limited", url, flush=True)
                    break
                r.raise_for_status()
                return r.json() if r.text.strip() else []
            except Exception as ex:                                      # noqa: BLE001
                print("retry", url, a, str(ex)[:120], flush=True)
                time.sleep(5)
    return None


def main():
    """Monthly requests. With no argument: the last 60 days, merged into the existing file."""
    out = ROOT / "store" / "drivers" / "donki_enlil.csv"
    full = len(sys.argv) > 1
    start = pd.Timestamp(f"{sys.argv[1]}-01-01") if full else pd.Timestamp.now().normalize() - pd.Timedelta("60D")
    step = os.environ.get("DONKI_STEP", "QS")          # quarterly requests keep within the key's hourly limit
    months = pd.date_range(start.to_period("Q").to_timestamp(), pd.Timestamp.now(), freq=step)
    rows, failed = [], []
    for m0 in months:
        end = m0 + (pd.offsets.QuarterEnd(0) if os.environ.get("DONKI_STEP", "QS") == "QS" else pd.offsets.MonthEnd(0))
        a, b = m0.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        sims = fetch_range(a, b)
        if sims is None:
            failed.append(a)
            continue
        for s in sims:
            speed = max([c.get("speed") or 0 for c in (s.get("cmeInputs") or [])] or [0])
            rows.append(dict(sim_id=s.get("simulationID"), completed=s.get("modelCompletionTime"),
                             arrival=s.get("estimatedShockArrivalTime"), duration_h=s.get("estimatedDuration"),
                             kp_18=s.get("kp_18"), kp_90=s.get("kp_90"), kp_135=s.get("kp_135"), kp_180=s.get("kp_180"),
                             glancing=s.get("isEarthGB"), speed=speed))
        print(a, len(sims), flush=True)
        time.sleep(1)
    d = pd.DataFrame(rows)
    if len(d):
        d = d[d.arrival.notna() & d.completed.notna()]
    if out.exists():
        d = pd.concat([pd.read_csv(out), d]).drop_duplicates("sim_id", keep="last")
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print("simulations with an Earth arrival", len(d), "failed months", failed)


if __name__ == "__main__":
    sys.exit(main())
