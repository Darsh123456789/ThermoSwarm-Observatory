"""Archive of NOAA SWPC 3-day forecasts (deterministic 3-hourly Kp for the next three days), as
issued, from NCEI (https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/3day_forecast/,
files yyyymmdd0030three_day_forecast.txt and yyyymmdd1230three_day_forecast.txt, 03/2022 to present).
These let the Predictor be scored with the forecast that was actually available at the time,
instead of a perfect forecast or none. Public data; written to store/drivers/swpc_kp_forecasts.csv
(issue time, valid 3-h interval start, predicted Kp)."""
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observatory.swpc import MON, parse                                    # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/3day_forecast/"
UA = {"User-Agent": "ThermoSwarm-Observatory (research)"}
START = pd.Timestamp("2024-04-01")


def listing(url):
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    return sorted(set(re.findall(r'href="([^"?#]+)"', r.text)))


def crawl(url, depth=0):
    """All three_day_forecast files under url (handles flat or year/month layouts)."""
    out = []
    for h in listing(url):
        if h.startswith("/") or h.startswith("http") or h.startswith(".."):
            continue
        if h.endswith("three_day_forecast.txt"):
            out.append(url + h)
        elif h.endswith("/") and depth < 3 and re.fullmatch(r"\d{2,6}/", h):
            if re.fullmatch(r"\d{4}/", h) and int(h[:4]) < START.year:
                continue
            out += crawl(url + h, depth + 1)
    return out


def main():
    files = crawl(BASE)
    print("files", len(files), flush=True)
    rows = []
    for u in files:
        name = u.rsplit("/", 1)[-1]
        mm = re.match(r"(\d{8})(\d{4})three_day_forecast", name)
        if not mm:
            continue
        issued = pd.Timestamp(mm.group(1) + "T" + mm.group(2))
        if issued < START:
            continue
        for k in range(3):
            try:
                r = requests.get(u, headers=UA, timeout=60)
                r.raise_for_status()
                rows += parse(r.text, issued)
                break
            except Exception as ex:                                      # noqa: BLE001
                time.sleep(3)
                if k == 2:
                    print("failed", u, ex)
    d = pd.DataFrame(rows).sort_values(["issued", "valid"])
    out = ROOT / "store" / "drivers"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "swpc_kp_forecasts.csv", index=False)
    print("forecast rows", len(d), "issues", d.issued.nunique(), d.issued.min(), d.issued.max())


if __name__ == "__main__":
    sys.exit(main())
