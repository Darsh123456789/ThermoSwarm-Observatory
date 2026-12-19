"""Polite Space-Track client shared by the one-off verification jobs.

Space-Track allows < 30 requests per minute and < 300 per hour per account, and when a limit is hit
it answers with a short error object instead of data (HTTP 200). This client paces requests,
recognises error replies (anything that is not a list of records with NORAD_CAT_ID), backs off and
retries, and fails loudly rather than returning partial data silently.
"""
import os
import time

import pandas as pd
import requests

BASE = "https://www.space-track.org"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class SpaceTrack:
    def __init__(self, user=None, password=None, per_minute=18, per_hour=250):
        self.user = user or os.environ["SPACETRACK_USER"]
        self.password = password or os.environ["SPACETRACK_PASS"]
        self.per_minute, self.per_hour = per_minute, per_hour
        self.times = []
        self.s = requests.Session()
        self._login()

    def _login(self):
        self.s.post(f"{BASE}/ajaxauth/login", data={"identity": self.user, "password": self.password},
                    timeout=60).raise_for_status()

    def _pace(self):
        now = time.time()
        self.times = [t for t in self.times if now - t < 3600]
        last_min = [t for t in self.times if now - t < 60]
        if len(last_min) >= self.per_minute:
            time.sleep(60 - (now - last_min[0]) + 1)
        if len(self.times) >= self.per_hour:
            wait = 3600 - (now - self.times[0]) + 5
            log(f"hourly request budget reached; waiting {wait:.0f} s")
            time.sleep(wait)
        self.times.append(time.time())

    def query(self, path, max_tries=8, key="NORAD_CAT_ID"):
        """GET a basicspacedata path; returns a list of records (possibly empty). `key` is a field every
        genuine record carries (error replies from Space-Track do not)."""
        for attempt in range(max_tries):
            self._pace()
            try:
                r = self.s.get(f"{BASE}/basicspacedata/query/{path}", timeout=600)
            except requests.RequestException as ex:
                log("network error", ex)
                time.sleep(30 * (attempt + 1))
                continue
            if r.status_code == 401:
                self._login()
                continue
            if r.status_code != 200:
                log("HTTP", r.status_code, r.text[:200])
                time.sleep(60 * (attempt + 1))
                continue
            try:
                data = r.json()
            except ValueError:
                data = None
            if isinstance(data, list) and all(isinstance(x, dict) and key in x for x in data):
                return data
            log("error reply from Space-Track:", str(data)[:200] if data is not None else r.text[:200])
            time.sleep(min(120 * (attempt + 1), 900))
        raise RuntimeError(f"Space-Track query failed after {max_tries} tries: {path[:120]}")

    def gp_history(self, ids, start, end, chunk=200,
                   predicates="NORAD_CAT_ID,EPOCH,TLE_LINE1,TLE_LINE2"):
        rows = []
        for k in range(0, len(ids), chunk):
            part = ",".join(str(i) for i in ids[k:k + chunk])
            rows.extend(self.query(f"class/gp_history/NORAD_CAT_ID/{part}/EPOCH/{start}--{end}/predicates/"
                                   f"{predicates}/orderby/NORAD_CAT_ID,EPOCH/format/json"))
            if (k // chunk) % 10 == 0:
                log(f"element sets: {min(k + chunk, len(ids))}/{len(ids)} objects, {len(rows)} sets")
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["norad"] = df.NORAD_CAT_ID.astype(int)
        df["epoch"] = pd.to_datetime(df.EPOCH)
        if "CREATION_DATE" in df:
            df["created"] = pd.to_datetime(df.CREATION_DATE)
        return df.drop(columns=[c for c in ("NORAD_CAT_ID", "EPOCH", "CREATION_DATE") if c in df]) \
                 .drop_duplicates(["norad", "TLE_LINE1"]).reset_index(drop=True)

    def close(self):
        try:
            self.s.get(f"{BASE}/ajaxauth/logout", timeout=30)
        except requests.RequestException:
            pass
