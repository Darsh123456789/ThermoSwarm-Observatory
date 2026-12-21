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
URL = "https://kauai.ccmc.gsfc.nasa.gov/DONKI/WS/get/WSAEnlilSimulations"


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 2013
    rows = []
    for y in range(start, pd.Timestamp.now().year + 1):
        for a, b in ((f"{y}-01-01", f"{y}-06-30"), (f"{y}-07-01", f"{y}-12-31")):
            for k in range(4):
                try:
                    r = requests.get(URL, params=dict(startDate=a, endDate=b), timeout=300)
                    r.raise_for_status()
                    sims = r.json() if r.text.strip() else []
                    break
                except Exception as ex:                                  # noqa: BLE001
                    print("retry", a, ex)
                    time.sleep(10)
                    sims = []
            for s in sims:
                speed = max([c.get("speed") or 0 for c in (s.get("cmeInputs") or [])] or [0])
                base = dict(sim_id=s.get("simulationID"), completed=s.get("modelCompletionTime"),
                            arrival=s.get("estimatedShockArrivalTime"), duration_h=s.get("estimatedDuration"),
                            kp_18=s.get("kp_18"), kp_90=s.get("kp_90"), kp_135=s.get("kp_135"), kp_180=s.get("kp_180"),
                            glancing=s.get("isEarthGB"), speed=speed)
                rows.append(base)
            print(a, len(sims), flush=True)
            time.sleep(2)
    d = pd.DataFrame(rows)
    d = d[d.arrival.notna() & d.completed.notna()]
    out = ROOT / "store" / "drivers"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "donki_enlil.csv", index=False)
    print("simulations with an Earth arrival", len(d))


if __name__ == "__main__":
    sys.exit(main())
