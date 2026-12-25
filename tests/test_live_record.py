"""The live record must not be improved afterwards, and the daily fits download each element set once."""
import numpy as np
import pandas as pd
import pytest

from observatory import kp_live
from observatory import predict_daily as D
from observatory import spacetrack
from observatory.drivers import without_flares


def table(issue, q):
    i = pd.Timestamp(issue)
    return pd.DataFrame(dict(issue=i, valid=[i + pd.Timedelta(hours=3 * k) for k in range(3)], lead=[0, 3, 6], q50=q))


def test_the_first_forecast_of_an_issue_stands(tmp_path, monkeypatch):
    monkeypatch.setattr(kp_live, "LOG", tmp_path / "log.csv")
    assert kp_live.log_forecast(table("2026-12-25", 2.0))
    assert not kp_live.log_forecast(table("2026-12-25", 5.0))
    assert kp_live.log_forecast(table("2026-12-25 03:00", 3.0))
    d = pd.read_csv(tmp_path / "log.csv")
    assert len(d) == 6 and sorted(d.q50.unique()) == [2.0, 3.0]


def test_model_id_changes_with_the_model(tmp_path):
    (tmp_path / "a.json").write_text("1")
    a = kp_live.model_id(tmp_path)
    (tmp_path / "a.json").write_text("2")
    assert kp_live.model_id(tmp_path) != a


class Server:
    asked = []
    fail = False

    def query(self, path):
        Server.asked.append(path)
        if Server.fail:
            raise RuntimeError("down")
        ids = path.split("NORAD_CAT_ID/")[1].split("/")[0].split(",")
        a = path.split("CREATION_DATE/")[1].split("--")[0]
        return [dict(NORAD_CAT_ID=i, EPOCH=a, TLE_LINE1="1 " + i, TLE_LINE2="2 " + i) for i in ids]

    def close(self):
        pass


@pytest.fixture
def server(tmp_path, monkeypatch):
    Server.asked, Server.fail = [], False
    monkeypatch.setattr(D, "SETS", tmp_path / "sets.parquet")
    monkeypatch.setattr(spacetrack, "SpaceTrack", Server)
    monkeypatch.setenv("SPACETRACK_USER", "x")
    monkeypatch.setenv("SPACETRACK_PASS", "x")


def test_every_element_set_is_requested_once(server):
    hist = pd.DataFrame(dict(norad=[1], jd=[2461000.0], l1=["a"], l2=["b"]))
    t = pd.Timestamp("2026-12-25 02:30")
    assert len(D.recent_sets(hist, [1, 2], t)) == 3
    D.recent_sets(hist, [1, 2, 3], t + pd.Timedelta("1D"))
    span = {p.split("NORAD_CAT_ID/")[1].split("/")[0]: p.split("CREATION_DATE/")[1].split("/")[0] for p in Server.asked[1:]}
    assert span["1,2"] == "2026-12-25T02:30:00--2026-12-26T02:30:00"          # continues where the last request ended
    assert span["3"].startswith("2026-12-22T02:30:00--")                      # new object: the whole fit span


def test_a_failed_request_is_asked_again(server):
    hist = pd.DataFrame(dict(norad=[1], jd=[2461000.0], l1=["a"], l2=["b"]))
    t = pd.Timestamp("2026-12-25 02:30")
    Server.fail = True
    with pytest.raises(RuntimeError):
        D.recent_sets(hist, [1], t)
    Server.fail = False
    D.recent_sets(hist, [1], t)
    assert Server.asked[0] == Server.asked[1]


def test_flares_are_removed_with_past_values_only_and_real_rises_kept():
    day = pd.date_range("2024-07-28", periods=8)
    f = without_flares(pd.Series([210, 215, 400.7, 235, 240, np.nan, 250, 255.0], day))
    assert f.tolist() == [210, 215, 215, 235, 240, 240, 250, 255]
    g = pd.Series([100, 150, 152, 155, 156.0], pd.date_range("2024-01-01", periods=5))
    assert without_flares(g).tolist() == [100, 100, 100, 155, 156]             # a level that stays is accepted
