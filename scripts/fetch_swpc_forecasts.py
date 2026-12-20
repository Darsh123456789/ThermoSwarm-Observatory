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

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/3day_forecast/"
UA = {"User-Agent": "ThermoSwarm-Observatory (research)"}
START = pd.Timestamp("2024-04-01")
MON = {m: i + 1 for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}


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


def parse(text, issued):
    """Kp table: 'NOAA Kp index breakdown Dec 21-Dec 23 2026', rows '00-03UT  2.67  3.00  2.33'."""
    m = re.search(r"Kp index breakdown\s+([A-Z][a-z]{2})\s+(\d{1,2})-([A-Z][a-z]{2})\s+(\d{1,2})\s+(\d{4})", text)
    if not m:
        return []
    y = int(m.group(5))
    d0 = pd.Timestamp(year=y, month=MON[m.group(1)], day=int(m.group(2)))
    if d0 < issued.normalize() - pd.Timedelta("2D"):           # year rollover (Dec 31 - Jan 2)
        d0 = pd.Timestamp(year=y - 1, month=MON[m.group(1)], day=int(m.group(2)))
    rows = []
    for line in text[m.end():].splitlines():
        r = re.match(r"\s*(\d{2})-(\d{2})UT\s+(.*)", line)
        if not r:
            if rows and line.strip() == "":
                break
            continue
        vals = re.findall(r"(\d+(?:\.\d+)?)", re.sub(r"\(G\d\)", "", r.group(3)))
        for k, v in enumerate(vals[:3]):
            rows.append(dict(issued=issued, valid=d0 + pd.Timedelta(days=k, hours=int(r.group(1))), kp_pred=float(v)))
    return rows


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
