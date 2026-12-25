"""scripts/verify_truth_sources.py (offline)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_truth_sources as S                                           # noqa: E402

DAY = pd.Timestamp("2026-08-08")


def orbit(offset, step, shift=0.0, bias=0.0):
    """A circular orbit seen from the rotating Earth, sampled from `offset` s, its clock wrong by `shift` s."""
    t = offset + np.arange(0, 86400, step, dtype=float)
    u, th, inc, r = 1.03e-3 * (t + shift), 7.292e-5 * (t + shift), 1.72, 7.18e6 + bias
    x, y, z = np.cos(u), np.sin(u) * np.cos(inc), np.sin(u) * np.sin(inc)
    xyz = r * np.c_[np.cos(th) * x + np.sin(th) * y, -np.sin(th) * x + np.cos(th) * y, z]
    t = (DAY + pd.to_timedelta(t, unit="s")).as_unit("ns")
    return pd.DataFrame({"t": t, **dict(zip("xyz", xyz.T, strict=True))})


def test_difference_finds_bias_and_time_offset():
    ref = orbit(2, 10)
    good = S.difference(orbit(23, 60, bias=0.03), ref)
    assert good["epochs"] > 1400
    assert good["median_3d_m"] == pytest.approx(0.03, abs=1e-3) and abs(good["time_offset_s"]) < 1e-6
    wrong = S.difference(orbit(23, 60, shift=19.0), ref)
    assert wrong["time_offset_s"] == pytest.approx(19.0, rel=0.01)
    assert wrong["median_3d_m"] > 1.3e5
    coarse = S.difference(orbit(2, 10), orbit(23, 60))                     # interpolating the 60 s orbit
    assert coarse["max_3d_m"] < 0.01


def test_main_keeps_going_and_reports_failures(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "OUT", tmp_path / "source_check.json")
    monkeypatch.setattr(S.te, "_cddis_sessions", lambda: [])
    monkeypatch.setattr(S.te, "_find_cddis", lambda *a: [(30, "https://cddis.nasa.gov/x/a.sp3.001.Z")])
    monkeypatch.setattr(S.te, "_load_cddis", lambda *a: orbit(23, 60))
    monkeypatch.setattr(S.te, "_load_cdse", lambda p, norad, *a: orbit(2, 10, shift=0 if norad == 41335 else 19))

    def down(*a):
        raise S.te.DownloadError("down")

    monkeypatch.setattr(S.M, "get_manoeuvres", down)
    assert S.main([]) == 1
    res = json.loads(S.OUT.read_text())
    assert "AuthError" in res["files"]["Jason-3 2024-05-11"]["a.sp3.001.Z"]
    assert res["compare"]["Sentinel-3A 2026-08-08"]["ok"] is True
    assert res["compare"]["Sentinel-3B 2026-08-08"]["ok"] is False
    assert res["records"]["Jason-3"]["error"] == "DownloadError: down"
