"""NASA CCMC DONKI: WSA-Enlil CME simulations as they were issued (public, no key needed).
https://kauai.ccmc.gsfc.nasa.gov/DONKI/WS/get/WSAEnlilSimulations?startDate=YYYY-MM-DD&endDate=YYYY-MM-DD
For every simulation: when it was completed (so a forecaster could have used it), the predicted
Earth shock-arrival time, glancing-blow flag, Kp estimates for assumed IMF clock angles
(kp_18/90/135/180) and the CME speed. Writes store/drivers/donki_enlil.csv."""
import json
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
                r = requests.get(url, params=params, timeout=60)
                if r.status_code == 429:
                    print("rate limited", url, flush=True)
                    break
                r.raise_for_status()
                return r.json() if r.text.strip() else []
            except Exception as ex:                                      # noqa: BLE001
                print("retry", url, a, type(ex).__name__, flush=True)
                time.sleep(5)
    return None


COLS = ["sim_id", "completed", "arrival", "duration_h", "kp_18", "kp_90", "kp_135", "kp_180", "glancing", "speed"]


def to_rows(sims):
    rows = []
    for s in sims:
        speed = max([c.get("speed") or 0 for c in (s.get("cmeInputs") or [])] or [0])
        rows.append(dict(sim_id=s.get("simulationID"), completed=s.get("modelCompletionTime"),
                         arrival=s.get("estimatedShockArrivalTime"), duration_h=s.get("estimatedDuration"),
                         kp_18=s.get("kp_18"), kp_90=s.get("kp_90"), kp_135=s.get("kp_135"), kp_180=s.get("kp_180"),
                         glancing=s.get("isEarthGB"), speed=speed))
    d = pd.DataFrame(rows, columns=COLS)
    return d[d.arrival.notna() & d.completed.notna()]


def merge(out, d):
    if out.exists():
        d = pd.concat([pd.read_csv(out), d]) if len(d) else pd.read_csv(out)
    d = d.drop_duplicates("sim_id", keep="last").sort_values("completed")
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    return len(d)


def main():
    """With no argument: the last 60 days. With a year: every month since then, newest first, saved
    after each request and resumable (finished months are listed in donki_done.json)."""
    out = ROOT / "store" / "drivers" / "donki_enlil.csv"
    donef = out.with_name("donki_done.json")
    done = set(json.loads(donef.read_text())) if donef.exists() else set()
    t0, budget = time.time(), float(os.environ.get("DONKI_BUDGET_MIN", "45")) * 60
    now = pd.Timestamp.now().normalize()
    if len(sys.argv) > 1:
        months = pd.date_range(f"{sys.argv[1]}-01-01", now, freq="MS")[::-1]
        spans = [(m, m + pd.offsets.MonthEnd(0)) for m in months if m.strftime("%Y-%m") not in done]
    else:
        spans = [(now - pd.Timedelta("60D"), now)]
    n, failed = 0, []
    for m0, m1 in spans:
        if time.time() - t0 > budget:
            print("time budget reached; run again to resume", flush=True)
            break
        tag = m0.strftime("%Y-%m")
        sims = fetch_range(m0.strftime("%Y-%m-%d"), m1.strftime("%Y-%m-%d"))
        if sims is None:
            failed.append(tag)
            continue
        n = merge(out, to_rows(sims))
        if len(sys.argv) > 1 and m1 < now - pd.Timedelta("10D"):         # late simulations: keep recent months open
            done.add(tag)
            donef.write_text(json.dumps(sorted(done)))
        print(tag, len(sims), f"{time.time() - t0:.0f}s", flush=True)
        time.sleep(0.5)
    print("simulations with an Earth arrival", n, "failed", failed)


if __name__ == "__main__":
    sys.exit(main())
