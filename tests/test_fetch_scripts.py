"""The two driver downloads, offline: what is stored, what is refused, and the refetch after a layout change."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def cme(i, speed):
    return dict(CMEID=i, cmeStartTime=i[:16] + "Z", latitude=-6.0, longitude=19.0, speed=speed, halfAngle=45.0, featureCode="LE",
                ipsList=[dict(location="Earth", eventTime="2024-05-10T16:36Z")])


def sim(k, *cmes, arrival="2024-05-10T13:03Z"):
    return dict(simulationID=f"WSA-ENLIL/{k}/1", modelCompletionTime="2024-05-09T20:28Z", au=2.0, cmeInputs=list(cmes),
                estimatedShockArrivalTime=arrival, isEarthGB=False, isEarthMinorImpact=False, rmin_re=4.1, kp_18=None,
                kp_90=8, kp_135=9, kp_180=9, estimatedDuration=22.4)


A, B = cme("2024-05-08T05:36:00-CME-001", 870.0), cme("2024-05-09T09:24:00-CME-001", 1330.0)


def test_simulation_row_keeps_cme_ids_and_fastest_cme():
    r = script("fetch_donki").to_rows([sim(1, A, B)]).iloc[0]
    assert r.cme_ids == "2024-05-08T05:36:00-CME-001;2024-05-09T09:24:00-CME-001" and r.n_cmes == 2
    assert r.speed == 1330.0 and r.cme_start == "2024-05-09T09:24Z" and r.au == 2.0 and r.rmin_re == 4.1


def test_observed_shocks_are_never_stored():
    d = script("fetch_donki").to_rows([sim(1, A)])
    assert "2024-05-10T16:36" not in d.to_csv() and not any("ips" in c.lower() for c in d.columns)


def test_no_cme_inputs_and_no_arrival():
    d = script("fetch_donki").to_rows([sim(1), sim(2, A, arrival=None)])
    assert len(d) == 1 and d.speed.iloc[0] == 0 and d.cme_ids.iloc[0] == ""


def test_old_layout_is_fetched_again_and_new_layout_is_not(tmp_path, monkeypatch):
    m = script("fetch_donki")
    d = tmp_path / "store" / "drivers"
    d.mkdir(parents=True)
    year = pd.Timestamp.now().year - 1
    months = [f"{year}-{k:02d}" for k in range(1, 13)]
    (d / "donki_done.json").write_text(json.dumps(months))
    pd.DataFrame([dict(sim_id="WSA-ENLIL/1/1", completed="2024-05-09T20:28Z", arrival="2024-05-10T13:03Z", speed=870.0)]).to_csv(d / "donki_enlil.csv", index=False)
    asked = []
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    monkeypatch.setattr(m, "fetch_range", lambda a, b: asked.append((a, b)) or [sim(1, A)])
    monkeypatch.setattr(sys, "argv", ["fetch_donki.py", str(year)])
    m.main()
    assert {a[:7] for a, b in asked} >= set(months)
    assert all(pd.Timestamp(b) - pd.Timestamp(a) <= pd.Timedelta("60D") for a, b in asked)
    out = pd.read_csv(d / "donki_enlil.csv")
    assert len(out) == 1 and out.cme_ids.iloc[0] == A["CMEID"]
    asked.clear()
    m.main()
    assert not {a[:7] for a, b in asked} & set(months)


def test_omni_missing_kp_is_not_a_storm(tmp_path, monkeypatch):
    m = script("fetch_omni")
    row = np.zeros((2, 55))
    row[:, 0], row[:, 1], row[:, 2], row[:, 38] = pd.Timestamp.now().year, 1, [0, 3], [90, 99]
    text = "\n".join(" ".join(str(v) if v % 1 else str(int(v)) for v in r) for r in row)
    monkeypatch.setattr(m.requests, "get", lambda *a, **k: type("R", (), dict(status_code=200, text=text))())
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["fetch_omni.py", str(pd.Timestamp.now().year)])
    m.main()
    kp = pd.read_parquet(tmp_path / "store" / "drivers" / "omni_hourly.parquet").Kp
    assert kp.iloc[0] == 9.0 and np.isnan(kp.iloc[1])
