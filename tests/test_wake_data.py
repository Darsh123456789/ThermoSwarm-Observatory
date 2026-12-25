"""Offline tests of the wake test's Space-Track fetcher: the real client on a fake web session."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import wake_data  # noqa: E402
from observatory import spacetrack  # noqa: E402
from wake_synth import DAY0, simulate, to_tles, wake  # noqa: E402

START = str((wake.T0 + pd.Timedelta(days=DAY0 + 1)).date())


class FakeSite:
    """Answers like Space-Track; counts requests and can fail on a chosen one."""

    def __init__(self, tles, catalogue):
        self.tles, self.catalogue = tles, catalogue
        self.queries, self.logins, self.fail_at = [], 0, None

    def post(self, url, data, timeout):
        assert data == {"identity": "someone", "password": "secret"}
        self.logins += 1
        return self

    def raise_for_status(self):
        pass

    def get(self, url, timeout):
        if url.endswith("logout"):
            return self
        if self.fail_at == len(self.queries):
            raise SystemExit("connection lost")
        self.queries.append(url)
        self.status_code = 200
        if "/class/gp/" in url:
            self.data = self.catalogue
            return self
        ids, start, end = re.search(r"NORAD_CAT_ID/([\d,]+)/EPOCH/(\S+?)--(\S+?)/", url).groups()
        t = self.tles
        t = t[t.norad.isin([int(i) for i in ids.split(",")])]
        t = t[(t.epoch >= pd.Timestamp(start, tz="UTC")) & (t.epoch <= pd.Timestamp(end, tz="UTC"))]
        self.data = [
            {
                "NORAD_CAT_ID": str(r.norad),
                "EPOCH": r.epoch.strftime("%Y-%m-%dT%H:%M:%S.%f"),
                "CREATION_DATE": (r.epoch + pd.Timedelta("5h")).strftime("%Y-%m-%dT%H:%M:%S"),
                "TLE_LINE1": r.TLE_LINE1,
                "TLE_LINE2": r.TLE_LINE2,
            }
            for r in t.itertuples()
        ]
        return self

    def json(self):
        return self.data


@pytest.fixture
def site(monkeypatch, tmp_path):
    tles = to_tles(simulate(1, n_obj=700, days=4, sets_per_day=1.0)[0])
    ids = np.unique(tles.norad)
    catalogue = [
        {"NORAD_CAT_ID": str(i), "OBJECT_TYPE": "DEBRIS" if i % 3 else "ROCKET BODY",
         "PERIAPSIS": "440", "APOAPSIS": "460", "ECCENTRICITY": "0.0015"}
        for i in ids
    ]  # fmt: skip
    catalogue += [dict(catalogue[0], NORAD_CAT_ID="1", OBJECT_TYPE="PAYLOAD")]
    fake = FakeSite(tles, catalogue)
    monkeypatch.setattr(spacetrack.requests, "Session", lambda: fake)
    monkeypatch.setenv("SPACETRACK_USER", "someone")
    monkeypatch.setenv("SPACETRACK_PASS", "secret")
    monkeypatch.setattr(wake_data, "OUT", tmp_path / "wake")
    monkeypatch.setattr(wake_data, "wait_for_free_minute", lambda: None)
    return fake


def test_fetch_uses_few_queries_and_feeds_the_wake_test(site):
    wake_data.main(["--start", START, "--days", "3"])
    assert site.logins == 1
    assert len(site.queries) == 3  # one catalogue query, 700 objects in two parts
    out = wake_data.OUT
    tles = pd.read_parquet(out / "tles.parquet")
    assert tles.norad.nunique() == 700 and 1 not in set(tles.norad)
    assert tles.epoch.min() >= pd.Timestamp(START)
    assert tles.epoch.max() < pd.Timestamp(START) + pd.Timedelta(days=3)
    assert len(wake.parse_elements(tles)) == len(tles)
    info = (out / "info.json").read_text()
    assert json.loads(info)["objects_with_element_sets"] == 700
    assert not re.search(r"[12] \d{5}[U ]", info)


def test_finished_parts_are_never_requested_again(site):
    site.fail_at = 2
    with pytest.raises(SystemExit, match="connection lost"):
        wake_data.main(["--start", START, "--days", "3"])
    site.fail_at = None
    wake_data.main(["--start", START, "--days", "3"])
    assert len(site.queries) == len(set(site.queries)) == 3
    wake_data.main(["--start", START, "--days", "3"])
    assert len(site.queries) == 3 and site.logins == 2
    with pytest.raises(SystemExit, match="another request"):
        wake_data.main(["--start", START, "--days", "2"])


def test_selection_keeps_passive_objects_in_range():
    def row(i, kind="DEBRIS", low=440, high=460, ecc=0.001):
        return dict(NORAD_CAT_ID=i, OBJECT_TYPE=kind, PERIAPSIS=low, APOAPSIS=high, ECCENTRICITY=ecc)

    rows = [row(1), row(2, "PAYLOAD"), row(3, "UNKNOWN"), row(4, low=600, high=640)]
    rows += [row(5, ecc=0.02), row(6, "ROCKET BODY"), row(1)]
    assert wake_data.select_objects(pd.DataFrame(rows), 10).norad.tolist() == [1, 6]
    many = pd.DataFrame([row(i) for i in range(100)])
    first = wake_data.select_objects(many, 30)
    assert first.norad.nunique() == 30
    assert first.equals(wake_data.select_objects(many.iloc[::-1], 30))


def test_quietest_window():
    index = pd.date_range("2026-01-01", periods=8 * 60, freq="3h")
    ap = pd.Series(4.0, index=index)
    ap.iloc[8 * 5] = 80.0  # one storm slot on 6 January
    ap.iloc[8 * 30 :: 8] = 5.0
    best = wake_data.quietest_window(ap, days=10, lookback=60)
    assert best["start"] == "2026-01-07" and best["quiet_share"] == 1.0


@pytest.mark.parametrize("minute, expected", [(0, 240), (2, 120), (10, 0), (28, 360), (45, 0)])
def test_busy_minutes_are_avoided(minute, expected):
    slept = []
    wake_data.wait_for_free_minute(minute, slept.append)
    assert sum(slept) == expected


def test_cache_folder_is_ignored_by_git():
    folder = wake_data.C.CACHE / "wake"
    assert wake_data.OUT == folder
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    inside = str(folder.relative_to(ROOT) / "tles.parquet")
    assert subprocess.run(["git", "check-ignore", "-q", inside], cwd=ROOT).returncode == 0
