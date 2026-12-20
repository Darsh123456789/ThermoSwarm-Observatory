"""NOAA SWPC 3-day Kp forecast: parsing of the text product and the live forecast."""
import re

import pandas as pd

LIVE = "https://services.swpc.noaa.gov/text/3-day-forecast.txt"
MON = {m: i + 1 for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}


def parse(text, issued):
    """Kp table: 'NOAA Kp index breakdown Dec 21-Dec 23 2026', rows '00-03UT  2.67  3.00  2.33'."""
    m = re.search(r"Kp index breakdown\s+([A-Z][a-z]{2})\s+(\d{1,2})-([A-Z][a-z]{2})\s+(\d{1,2})\s+(\d{4})", text)
    if not m:
        return []
    y = int(m.group(5))                                        # the year belongs to the last day
    d0 = pd.Timestamp(year=y, month=MON[m.group(3)], day=int(m.group(4))) - pd.Timedelta("2D")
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



def issued_from_text(text):
    m = re.search(r":Issued:\s+(\d{4}) ([A-Z][a-z]{2}) (\d{1,2}) (\d{2})(\d{2}) UTC", text)
    if not m:
        return None
    return pd.Timestamp(year=int(m.group(1)), month=MON[m.group(2)], day=int(m.group(3)),
                        hour=int(m.group(4)), minute=int(m.group(5)))


def live():
    """The current 3-day forecast as DataFrame(issued, valid, kp_pred), or an empty frame."""
    import requests
    try:
        r = requests.get(LIVE, timeout=60, headers={"User-Agent": "ThermoSwarm-Observatory (research)"})
        r.raise_for_status()
        iss = issued_from_text(r.text) or pd.Timestamp.now("UTC").tz_localize(None)
        return pd.DataFrame(parse(r.text, iss))
    except Exception:                                                    # noqa: BLE001
        return pd.DataFrame(columns=["issued", "valid", "kp_pred"])


def forecasts():
    """Archive (store/drivers/swpc_kp_forecasts.csv) plus the live forecast."""
    from . import config as C
    f = C.STORE / "drivers" / "swpc_kp_forecasts.csv"
    parts = [pd.read_csv(f, parse_dates=["issued", "valid"])] if f.exists() else []
    lv = live()
    if len(lv):
        parts.append(lv)
    if not parts:
        return pd.DataFrame(columns=["issued", "valid", "kp_pred"])
    return pd.concat(parts, ignore_index=True).drop_duplicates(["issued", "valid"])
