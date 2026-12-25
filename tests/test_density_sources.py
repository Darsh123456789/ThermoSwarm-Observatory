"""Offline tests of the ESA density sources. The VirES rows are verbatim, and the header is
trimmed, from real replies (CHAMP, 2010-08-10 and 2010-08-20; data ESA / TU Delft). The CDF
files are built here from the variable names in ESA's product catalogue, not copied from the
server."""

import gzip
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import requests

from observatory import density_sources as ds
from observatory import density_tudelft as td


def parameter(name, units, kind="double"):
    return {"name": name, "units": units, "type": kind, "fill": None}


HEADER = {
    "HAPI": "3.0",
    "status": {"code": 1200, "message": "OK"},
    "x_dataset": "CH_OPER_DNS_ACC_2_",
    "startDate": "2000-07-29T00:00:00Z",
    "stopDate": "2010-09-04T23:59:50Z",
    "parameters": [
        parameter("Timestamp", "UTC", "isotime"),
        parameter("Latitude_GD", "deg"),
        parameter("Longitude_GD", "deg"),
        parameter("Height_GD", "m"),
        parameter("local_solar_time", "h"),
        parameter("density", "kg/m3"),
        parameter("validity_flag", None, "integer"),
    ],
}
ROWS = """\
2010-08-10T06:00:00.000Z,67.891283300209,99.46159137465557,267057.61659879144,12.540172821957498,2.514100560605911e-11,0
2010-08-10T06:00:10.000Z,68.55297260717946,99.65426496919511,267143.37435792387,12.555795792755006,2.4676435287295908e-11,0
2010-08-10T06:00:20.000Z,69.21425739464046,99.86111809962473,267226.9094485603,12.572364066002672,2.431035221461249e-11,0
2010-08-10T06:00:30.000Z,69.87510506234884,100.0835411958638,267308.152972742,12.589970337001631,2.4137395570591063e-11,0
2010-08-10T06:00:40.000Z,70.53547843512372,100.32311086455296,267387.0377828833,12.608719712834624,2.387716849066375e-11,0
2010-08-10T06:00:50.000Z,71.19533496846609,100.58162187070987,267463.4992188839,12.628731844565172,2.355639057609349e-11,0
2010-08-20T00:00:00.000Z,-78.73997742787068,2.955386468708078,285022.19877833594,0.13779670571566172,9.99e+32,1
2010-08-20T00:00:10.000Z,-79.3811483169838,3.803513469056322,285123.68684777524,0.19711674146468283,9.99e+32,1
"""


def hapi_csv(rows=ROWS, header=HEADER):
    return "".join(f"#{line}\n" for line in json.dumps(header, indent=2).splitlines()) + rows


class FakeSession:
    """Answers each URL through a function; it takes no verify argument on purpose."""

    def __init__(self, answer):
        self.answer, self.urls = answer, []

    def get(self, url, headers, timeout):
        assert url.startswith("https://") and headers["User-Agent"] == td.USER_AGENT and timeout
        self.urls.append(url)
        reply = requests.Response()
        reply.status_code, reply._content = self.answer(url)
        return reply


@pytest.fixture(autouse=True)
def no_network_no_sleep(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("test tried to use the network")

    monkeypatch.setattr(requests.sessions.Session, "request", refuse)
    monkeypatch.setattr(td.time, "sleep", lambda seconds: None)


# ----- VirES


def test_vires_rows_units_and_fill():
    df = ds.parse_hapi_csv(hapi_csv(), "CHAMP")
    assert list(df.columns) == td.COLUMNS
    assert len(df) == 6  # the two flagged 9.99e32 rows are gone
    row = df.iloc[0]
    assert row.t == pd.Timestamp("2010-08-10 06:00:00", tz="UTC")
    assert row.sat == "champ"
    assert row.alt_km == pytest.approx(267.05761659879144)
    assert row.rho == pytest.approx(2.514100560605911e-11, rel=1e-12)
    assert 0.10 < row.lat_gd - row.lat < 0.14


def test_vires_fill_is_dropped_even_without_a_flag():
    assert len(ds.parse_hapi_csv(hapi_csv(ROWS.replace("9.99e+32,1", "9.99e+32,0")), "champ")) == 6


def test_flagged_row_with_an_ordinary_value_is_dropped():
    # Time, height, density and flag are a real CHAMP record; position and local time are made up.
    row = "2001-06-13T01:35:00.000Z,0.0,0.0,478154.46869877074,12.0,6.5771257012447014e-12,1\n"
    assert ds.parse_hapi_csv(hapi_csv(rows=row), "champ").empty


def test_vires_changed_units_or_layout_are_errors():
    header = json.loads(json.dumps(HEADER))
    header["parameters"][3]["units"] = "km"
    with pytest.raises(td.FormatError, match="Height_GD"):
        ds.parse_hapi_csv(hapi_csv(header=header), "champ")
    with pytest.raises(td.FormatError):
        ds.parse_hapi_csv(ROWS, "champ")
    header = json.loads(json.dumps(HEADER))
    header["parameters"].append(parameter("extra", None))
    with pytest.raises(td.FormatError):
        ds.parse_hapi_csv(hapi_csv(header=header), "champ")
    assert ds.parse_hapi_csv(hapi_csv(rows=""), "champ").empty


def vires_answer(url):
    if "/info?" in url:
        return 200, json.dumps(HEADER).encode()
    return 200, hapi_csv().encode()


def test_vires_load_resamples_caches_whole_months_only(tmp_path):
    http = FakeSession(vires_answer)
    df = ds.load("champ", "2010-08-01", "2010-10-15", tmp_path, session=http)
    # August is complete; September stops with the data set on the 4th; October has no data.
    data = [u for u in http.urls if "/data?" in u]
    assert len(data) == 2 and len(http.urls) == 3
    assert "start=2010-08-01T00%3A00%3A00Z&stop=2010-09-01T00%3A00%3A00Z" in data[0]
    assert "start=2010-09-01T00%3A00%3A00Z&stop=2010-09-04T23%3A59%3A51Z" in data[1]
    names = [p.name for p in tmp_path.rglob("*.gz")]
    assert names == ["CH_OPER_DNS_ACC_2_201008.csv.gz"]
    assert df.t[0] == pd.Timestamp("2010-08-10 06:02:30", tz="UTC")
    assert df.rho[0] == pytest.approx(2.4283061e-11, rel=1e-6)

    again = FakeSession(vires_answer)
    ds.load("champ", "2010-08-01", "2010-09-01", tmp_path, session=again)
    assert again.urls == []


def test_vires_load_clips_to_the_requested_times(tmp_path):
    df = ds.load("champ", "2010-08-10 06:00:10", "2010-08-10 06:00:30", tmp_path,
                 freq=None, session=FakeSession(vires_answer))
    assert list(df.t.dt.second) == [10, 20]


def test_vires_cut_reply_is_retried_then_fails(tmp_path):
    def cut(url):
        return vires_answer(url) if "/info?" in url else (200, hapi_csv().encode()[:-20])

    http = FakeSession(cut)
    with pytest.raises(td.DownloadError):
        ds.load("champ", "2010-08-01", "2010-09-01", tmp_path, session=http)
    assert len(http.urls) == 1 + td.RETRIES
    assert not list(tmp_path.rglob("*.gz*"))


def test_goce_is_not_on_vires(tmp_path):
    assert ds.BEST_SOURCE["goce"] == "esa" and ds.BEST_SOURCE["champ"] == "vires"
    with pytest.raises(ValueError, match="VirES has no goce"):
        ds.load("goce", "2010-01-01", "2010-01-02", tmp_path, source="vires")


# ----- ESA dissemination server


def make_cdf(path, day="2010-08-10", n=60, time_type=31, **changes):
    cdflib = pytest.importorskip("cdflib")
    ms = pd.date_range(day, periods=n, freq="10s").to_numpy().astype("datetime64[ms]").astype(float)
    data = {
        "time": ms + 62_167_219_200_000,
        "altitude": np.full(n, 262_000.0),
        "latitude": np.linspace(10, 40, n),
        "longitude": np.full(n, -20.0),
        "local_solar_time": np.full(n, 18.2),
        "density": np.r_[np.full(n - 1, 4e-11), 9.99e32],
        "validity_flag": np.r_[np.zeros(n - 1), 1.0],
    }
    data.update(changes)
    out = cdflib.cdfwrite.CDF(str(path), delete=True)
    for name, values in data.items():
        if values is not None:
            kind = time_type if name == "time" else 45
            spec = {"Variable": name, "Data_Type": kind, "Num_Elements": 1, "Rec_Vary": True,
                    "Dim_Sizes": []}
            out.write_var(spec, var_data=np.asarray(values, float))
    out.close()
    return path.read_bytes()


def test_cdf_reader(tmp_path):
    make_cdf(tmp_path / "a.cdf")
    df = ds.read_esa_cdf(tmp_path / "a.cdf", "GOCE")
    assert list(df.columns) == td.COLUMNS and len(df) == 59
    assert df.t[0] == pd.Timestamp("2010-08-10", tz="UTC")
    assert df.t[1] - df.t[0] == pd.Timedelta("10s")
    assert df.alt_km[0] == pytest.approx(262.0) and df.rho[0] == pytest.approx(4e-11)
    assert df.sat[0] == "goce"


@pytest.mark.parametrize("change", [{"density": None}, {"altitude": np.full(60, 262.0)}, {"time_type": 45}])
def test_cdf_with_another_layout_is_an_error(tmp_path, change):
    make_cdf(tmp_path / "a.cdf", **change)
    with pytest.raises(td.FormatError):
        ds.read_esa_cdf(tmp_path / "a.cdf", "goce")


def esa_server(files):
    """Imitates the server's paged listing and its downloads."""

    def answer(url):
        query = requests.utils.urlparse(url).query
        args = dict(p.split("=", 1) for p in query.split("&"))
        target = requests.utils.unquote(args["file"])
        if args["do"] == "list":
            names = sorted(n for n in files if n.rsplit("/", 1)[0] == target)
            page = names[int(args["pos"]) : int(args["pos"]) + min(int(args["maxfiles"]), 2)]
            results = [{"name": n.rsplit("/", 1)[1], "path": n, "size": len(files[n])} for n in page]
            return 200, json.dumps({"success": True, "results": results}).encode()
        return 200, files[target]

    return answer


def test_goce_from_the_esa_server(tmp_path):
    folder = "swarm/Multimission/GOCE/DNS/GO_OPER_DNS_ACC_2__"
    old = make_cdf(tmp_path / "old.cdf", density=np.full(60, 1e-11))
    files = {
        f"{folder}20100810T000000_20100810T235959_0002.cdf": old,
        f"{folder}20100810T000000_20100810T235959_0003.cdf": make_cdf(tmp_path / "1.cdf"),
        f"{folder}20100812T000000_20100812T235959_0003.cdf": make_cdf(tmp_path / "2.cdf", "2010-08-12"),
        f"{folder}20100813T000000_20100813T235959_0003.cdf": b"not wanted",
    }
    http = FakeSession(esa_server(files))
    cache = tmp_path / "cache"
    df = ds.load("goce", "2010-08-10", "2010-08-13", cache, session=http)
    assert sorted(set(df.t.dt.day)) == [10, 12]  # the 11th has no file
    assert df.rho.to_numpy() == pytest.approx(4e-11)  # version 0003, not 0002
    assert sum("do=download" in u for u in http.urls) == 2
    assert "file=swarm%2FMultimission%2FGOCE%2FDNS%2FGO_OPER_DNS_ACC_2__20100810" in http.urls[3]

    again = FakeSession(esa_server({}))
    assert len(ds.load("goce", "2010-08-10", "2010-08-11", cache, session=again)) == 2
    assert again.urls == []


def test_esa_file_of_the_wrong_size_is_not_cached(tmp_path):
    name = "swarm/Multimission/GOCE/DNS/GO_OPER_DNS_ACC_2__20100810T000000_20100810T235959_0003.cdf"
    files = {name: make_cdf(tmp_path / "1.cdf")}
    good = esa_server(files)

    def cut(url):
        code, body = good(url)
        return code, body if "do=list" in url else body[:-1]

    with pytest.raises(td.DownloadError):
        ds.load("goce", "2010-08-10", "2010-08-11", tmp_path / "c", session=FakeSession(cut))
    assert not (tmp_path / "c").exists()


def test_swarm_zip_from_the_esa_server(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("SW.cdf", make_cdf(tmp_path / "s.cdf"))
        archive.writestr("SW.HDR", "header")
    (tmp_path / "s.zip").write_bytes(buffer.getvalue())
    assert len(ds.read_esa_cdf(tmp_path / "s.zip", "swarm_a")) == 59


def test_yearly_folders():
    http = FakeSession(esa_server({}))
    assert ds.list_esa_files("grace_a", 2005, http) == {}
    assert "GRACE%2FDNS%2FSat_1%2F2005" in http.urls[0]


def test_cached_month_is_plain_gzip(tmp_path):
    ds.load("champ", "2010-08-01", "2010-09-01", tmp_path, session=FakeSession(vires_answer))
    path = next(tmp_path.rglob("*.gz"))
    assert gzip.decompress(path.read_bytes()).decode() == hapi_csv()
