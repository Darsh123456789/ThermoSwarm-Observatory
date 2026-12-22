"""Offline tests. All data rows and column headers are verbatim from TU Delft version 02 files
SB_DNS_POD_2024_05, GC_DNS_ACC_2024_05 (v02c) and CH_DNS_ACC_2000-07, except where a test edits
them. Data (c) Delft University of Technology, CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/"""

import importlib.util
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from observatory import density_tudelft as td  # noqa: E402

PREAMBLE = """\
############################################################################
#
# Thermosphere neutral density and crosswind data (c) by
#
#   Delft University of Technology
#   Delft, The Netherlands
#
#   Contact: Christian Siemes
#   Email: c.siemes@tudelft.nl
#
# Thermosphere neutral density and crosswind data are licensed under
# the Creative Commons Attribution 4.0 International (CC BY 4.0) License.
#
# A copy of the license is provided in the same directory as
# the data files. The license text can also be found here:
#   https://creativecommons.org/licenses/by/4.0/
#   https://creativecommons.org/licenses/by/4.0/legalcode
#
# More information on the data is provided on the webpage:
#   http://thermosphere.tudelft.nl
#
############################################################################
#
"""

SWARM_HEADER = PREAMBLE + """\
# Column  1:         Date (yyyy-mm-dd)
# Column  2:         Time (hh:mm:ss.sss)
# Column  3:         Time system: UTC or GPS (differs per mission)
# Column  4:  f10.3  Altitude (m), GRS80
# Column  5:  f13.8  Geodetic longitude (deg), GRS80
# Column  6:  f13.8  Geodetic latitude (deg), GRS80
# Column  7:   f6.3  Local solar time (h)
# Column  8:  f13.8  Argument of latitude (deg)
# Column  9:  e15.8  Density derived from GPS accelerations (kg/m3)
# Fortran style format string: (a27,1x,f10.3,1X,f13.8,1X,f13.8,1X,f6.3,1X,f13.8,1X,e15.8)
# Date/time                 alt        lon           lat           lst    arglat        dens_x         
#                           m          deg           deg           h      deg           kg/m3          
"""

SWARM_MIDNIGHT = """\
2024-05-01 01:00:00.000 UTC 509942.194  -16.37550391   34.07353178 23.957   34.04804796  0.55761427E-12
2024-05-01 01:00:30.000 UTC 510253.230  -16.39026646   35.97701435 23.964   35.94963960  0.57022609E-12
2024-05-01 01:01:00.000 UTC 510582.516  -16.39959598   37.87975613 23.972   37.85134371  0.58272622E-12
2024-05-01 01:01:30.000 UTC 510927.763  -16.40280777   39.78172577 23.980   39.75315642  0.59506172E-12
2024-05-01 01:02:00.000 UTC 511286.632  -16.39911471   41.68289327 23.988   41.65507388  0.60719919E-12
2024-05-01 01:02:30.000 UTC 511656.743  -16.38760609   43.58322964 23.997   43.55709219  0.61909985E-12
2024-05-01 01:03:00.000 UTC 512035.689  -16.36722104   45.48270638  0.007   45.45920745  0.63072093E-12
2024-05-01 01:03:30.000 UTC 512421.052  -16.33671501   47.38129483  0.017   47.36141570  0.64214885E-12
2024-05-01 01:04:00.000 UTC 512810.418  -16.29461693   49.27896539  0.029   49.26371302  0.65336414E-12
2024-05-01 01:04:30.000 UTC 513201.375  -16.23917391   51.17568639  0.041   51.16609548  0.66443311E-12
"""

SWARM_DATELINE = """\
2024-05-01 23:30:00.000 UTC 514822.590  179.56128740   59.86120003 11.521  120.32872571  0.82855142E-12
2024-05-01 23:30:30.000 UTC 514443.686  179.71324192   57.96934011 11.539  122.23150572  0.84173562E-12
2024-05-01 23:31:00.000 UTC 514056.005  179.83744945   56.07629811 11.556  124.13422407  0.85437007E-12
2024-05-01 23:31:30.000 UTC 513661.782  179.93834137   54.18214310 11.571  126.03687675  0.86638444E-12
2024-05-01 23:32:00.000 UTC 513263.310 -179.98052328   52.28693009 11.585  127.93945970  0.87789398E-12
2024-05-01 23:32:30.000 UTC 512862.937 -179.91628798   50.39070419 11.597  129.84196883  0.88891247E-12
2024-05-01 23:33:00.000 UTC 512463.047 -179.86658572   48.49350358 11.609  131.74440008  0.89959549E-12
2024-05-01 23:33:30.000 UTC 512066.051 -179.82946606   46.59536189 11.620  133.64674940  0.91003136E-12
2024-05-01 23:34:00.000 UTC 511674.374 -179.80330020   44.69630993 11.630  135.54901270  0.92023551E-12
2024-05-01 23:34:30.000 UTC 511290.454 -179.78671656   42.79637686 11.639  137.45118595  0.93043818E-12
"""

# The real GRACE-FO header does omit the "Column  1" line.
GRACEFO_HEADER = PREAMBLE + """\
# Column  2:         Time (hh:mm:ss.sss)
# Column  3:         Time system: UTC or GPS (differs per mission)
# Column  4:  f10.3  Altitude (m), GRS80
# Column  5:   f8.3  Geodetic longitude (deg), GRS80
# Column  6:   f7.3  Geodetic latitude (deg), GRS80
# Column  7:   f6.3  Local solar time (h)
# Column  8:   f7.3  Argument of latitude (deg)
# Column  9:  e15.8  Density derived from accelerometer measurements (kg/m3)
# Column 10:  e15.8  Running orbit average of density (kg/m3)
# Column 11:   f4.1  Flag for density: 0 = nominal data, 1 = anomalous data (-)
# Column 12:   f4.1  Flag for running orbit average density: 0 = nominal data, 1 = anomalous data (-)
# Fortran style format string: (a27,1x,f10.3,1X,f8.3,1X,f7.3,1X,f6.3,1X,f7.3,1X,e15.8,1X,e15.8,1X,f4.1,1X,f4.1)
# Date/time                 alt        lon      lat     lst    arglat  dens_x          dens_mean       flag flag
#                           m          deg      deg     h      deg     kg/m3           kg/m3           -    -   
"""

GRACEFO_ROWS = """\
2024-05-01 00:00:00.000 GPS 499936.602   83.693 -68.358  5.623 291.665  0.43725453E-12  0.85135775E-12  0.0  0.0
2024-05-01 00:00:10.000 GPS 499824.727   83.732 -67.726  5.628 292.301  0.41643210E-12  0.85154455E-12  0.0  0.0
2024-05-01 00:00:20.000 GPS 499709.421   83.767 -67.093  5.633 292.937  0.39391307E-12  0.85173134E-12  0.0  0.0
2024-05-01 00:00:30.000 GPS 499590.750   83.798 -66.460  5.638 293.573  0.37236396E-12  0.85191813E-12  0.0  0.0
2024-05-01 00:00:40.000 GPS 499468.784   83.825 -65.828  5.643 294.209  0.35564222E-12  0.85210492E-12  0.0  0.0
2024-05-01 00:00:50.000 GPS 499343.592   83.849 -65.195  5.647 294.845  0.34548613E-12  0.85229172E-12  0.0  0.0
2024-05-01 00:01:00.000 GPS 499215.244   83.870 -64.562  5.651 295.482  0.34244194E-12  0.85247851E-12  0.0  0.0
2024-05-01 00:01:10.000 GPS 499083.814   83.888 -63.928  5.655 296.118  0.35257263E-12  0.85266530E-12  0.0  0.0
"""

CHAMP = PREAMBLE + """\
# Column  1:         Date (yyyy-mm-dd)
# Column  2:         Time (hh:mm:ss.sss)
# Column  3:         Time system
# Column  4:  f10.3  CH_TOLEOS_V1/Orbit_Geo - Altitude (m)
# Column  5:  f13.8  CH_TOLEOS_V1/Orbit_Geo - Geodetic longitude (deg)
# Column  6:  f13.8  CH_TOLEOS_V1/Orbit_Geo - Geodetic latitude (deg)
# Column  7:   f6.3  CH_TOLEOS_V1/Orbit_Geo - Local solar time (h)
# Column  8:  f13.8  CH_TOLEOS_V1/Orbit_Geo - Argument of latitude (deg)
# Column  9:  e15.8  CH_TOLEOS_V1/Density_Direct_Ray_Tracing - Density from the X-component of the acceleration (kg/m3)
# Column 10:  e15.8  CH_TOLEOS_V1/Density_Direct_Ray_Tracing_Orbit_Mean - Running orbit average of density (kg/m3)
# Column 11:   f4.1  CH_TOLEOS_V1/DensityDataFlagsFinal - Flag: 0 = nominal data, 1 = anomalous data (-)
# Column 12:   f4.1  CH_TOLEOS_V1/DensityOrbitMeanDataFlagsFinal - Flag: 0 = nominal data, 1 = anomalous data (-)
# Format string: (a27,1x,f10.3,1X,f13.8,1X,f13.8,1X,f6.3,1X,f13.8,1X,e15.8,1X,e15.8,1X,f4.1,1X,f4.1)
# Date/time                 alt        lon           lat           lst    arglat        rho_x           rho_mean        Colu Colu
#                           m          deg           deg           h      deg           kg/m3           kg/m3           -    -   
2000-07-29 01:00:00.000 GPS 471231.023    1.10893222   39.87860857  0.963  140.24567955  0.11632377E-11  0.19451640E-11  0.0  0.0
2000-07-29 01:00:10.000 GPS 470866.299    1.11794712   39.24039856  0.966  140.88434303  0.11856633E-11  0.19452465E-11  0.0  0.0
"""

GRACEFO = GRACEFO_HEADER + GRACEFO_ROWS


def as_zip(name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name.replace(".zip", ".txt"), text)
    return buffer.getvalue()


class FakeSession:
    """Answers from {file name: [replies]}; a reply is (status, body) or an exception."""

    def __init__(self, replies):
        self.replies = {name: list(answers) for name, answers in replies.items()}
        self.calls = []

    def get(self, url, headers, timeout):
        self.calls.append((url, headers, timeout))
        answers = self.replies.get(url.rsplit("/", 1)[1])
        answer = answers.pop(0) if answers else (404, b"")
        if isinstance(answer, Exception):
            raise answer
        reply = requests.Response()
        reply.status_code, reply._content = answer
        return reply


@pytest.fixture(autouse=True)
def no_network_no_sleep(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("test tried to use the network")

    monkeypatch.setattr(requests.sessions.Session, "request", refuse)
    monkeypatch.setattr(td.time, "sleep", lambda seconds: None)


# ----- parsing


def test_swarm_units_and_layout():
    df = td.parse(SWARM_HEADER + SWARM_MIDNIGHT, "Swarm B")
    assert list(df.columns) == td.COLUMNS
    assert len(df) == 10
    row = df.iloc[0]
    assert row.t == pd.Timestamp("2024-05-01 01:00:00", tz="UTC")  # already UTC
    assert row.sat == "swarm_b"
    assert row.alt_km == pytest.approx(509.942194)  # m -> km
    assert row.lat_gd == pytest.approx(34.07353178)
    assert row.lon == pytest.approx(-16.37550391)
    assert row.lst_h == pytest.approx(23.957)
    assert row.rho == pytest.approx(0.55761427e-12, rel=1e-12)  # kg/m3 unchanged


def test_gracefo_uses_direct_density_and_utc():
    df = td.parse(GRACEFO, "GRACE-FO")
    assert df.rho[0] == pytest.approx(0.43725453e-12)  # column 9, not the orbit mean
    assert df.t[0] == pd.Timestamp("2024-04-30 23:59:42", tz="UTC")  # GPS - 18 s


def test_champ_header_variant_and_leap_seconds():
    df = td.parse(CHAMP, "CHAMP")
    assert df.t[0] == pd.Timestamp("2000-07-29 00:59:47", tz="UTC")  # GPS - 13 s
    assert df.alt_km[0] == pytest.approx(471.231023)
    assert df.rho[0] == pytest.approx(0.11632377e-11)


def test_gps_offset_changes_at_the_leap_second():
    gps = pd.Series(pd.to_datetime(["2017-01-01 00:00:16", "2017-01-01 00:00:18"]))
    assert list(td.gps_to_utc(gps)) == list(
        pd.to_datetime(["2016-12-31 23:59:59", "2017-01-01 00:00:00"])
    )


def test_anomalous_and_fill_rows_are_dropped_but_orbit_mean_flag_is_ignored():
    rows = GRACEFO_ROWS.splitlines()
    rows[1] = rows[1].replace("  0.0  0.0", "  1.0  0.0")
    rows[2] = rows[2].replace("  0.0  0.0", "  0.0  1.0")
    rows[3] = rows[3].replace("0.37236396E-12", "0.99999000E+33")
    df = td.parse(GRACEFO_HEADER + "\n".join(rows) + "\n", "grace_fo")
    assert len(df) == 6
    assert df.rho[1] == pytest.approx(0.39391307e-12)


@pytest.mark.parametrize(
    "old, new",
    [
        ("Geodetic latitude", "Geocentric latitude"),
        ("Altitude (m)", "Altitude (km)"),
        ("(kg/m3)", "(g/cm3)"),
        (" UTC ", " TAI "),
        ("# Column", "# Field"),
        ("2024-05-01 01:01:00.000", "           01:01:00.000"),
    ],
)
def test_changed_conventions_are_errors(old, new):
    text = (SWARM_HEADER + SWARM_MIDNIGHT).replace(old, new)
    with pytest.raises(td.FormatError):
        td.parse(text, "swarm_b")


def test_header_only_file_is_empty():
    df = td.parse(SWARM_HEADER, "swarm_a")
    assert df.empty and list(df.columns) == td.COLUMNS
    assert td.resample_mean(df).empty


# ----- geodesy


def test_geocentric_latitude():
    # On the ellipsoid tan(geocentric) = (1 - e2) tan(geodetic).
    surface = np.degrees(np.arctan(1.0 - td.WGS84_E2))
    assert td.geodetic_to_geocentric(45.0, 0.0) == pytest.approx(surface, abs=1e-12)
    assert td.geodetic_to_geocentric([0.0, 90.0, -90.0], 500.0) == pytest.approx([0, 90, -90])
    df = td.parse(SWARM_HEADER + SWARM_MIDNIGHT, "swarm_b")
    assert ((df.lat_gd - df.lat) > 0.15).all() and ((df.lat_gd - df.lat) < 0.19).all()


def test_geocentric_to_geodetic():
    polar_radius = td.WGS84_A_KM * (1.0 - td.WGS84_F)
    lat, alt = td.geocentric_to_geodetic([0.0, 90.0], [td.WGS84_A_KM + 400, polar_radius + 400])
    assert lat == pytest.approx([0.0, 90.0], abs=1e-10)
    assert alt == pytest.approx([400.0, 400.0], abs=1e-8)

    lat_gd = np.linspace(-90, 90, 181)
    phi, h = np.radians(lat_gd), 480.0
    n = td.WGS84_A_KM / np.sqrt(1 - td.WGS84_E2 * np.sin(phi) ** 2)
    radius = np.hypot((n + h) * np.cos(phi), (n * (1 - td.WGS84_E2) + h) * np.sin(phi))
    lat, alt = td.geocentric_to_geodetic(td.geodetic_to_geocentric(lat_gd, h), radius)
    assert lat == pytest.approx(lat_gd, abs=1e-9)
    assert alt == pytest.approx(np.full(181, h), abs=1e-6)


# ----- resampling


def test_local_time_mean_across_midnight():
    df = td.parse(SWARM_HEADER + SWARM_MIDNIGHT, "swarm_b")
    out = td.resample_mean(df)
    assert len(out) == 1
    assert out.lst_h[0] == pytest.approx(23.9952, abs=1e-5)  # a plain mean gives 14.4
    assert out.rho[0] == pytest.approx(df.rho.mean())
    assert out.alt_km[0] == pytest.approx(df.alt_km.mean())
    assert out.t[0] == pd.Timestamp("2024-05-01 01:02:30", tz="UTC")
    left = td.resample_mean(df, label="left")
    assert left.t[0] == pd.Timestamp("2024-05-01 01:00:00", tz="UTC")


def test_longitude_mean_across_the_date_line():
    df = td.parse(SWARM_HEADER + SWARM_DATELINE, "swarm_b")
    out = td.resample_mean(df)
    assert df.lon.min() < -179 and df.lon.max() > 179  # a plain mean gives -36.0
    assert out.lon[0] == pytest.approx((df.lon % 360).mean(), abs=1e-4)  # 179.98674


def test_sparse_and_non_positive_bins_are_dropped():
    df = td.parse(SWARM_HEADER + SWARM_MIDNIGHT, "swarm_b")
    assert td.resample_mean(df.head(4)).empty
    assert len(td.resample_mean(df.head(5))) == 1
    assert td.resample_mean(df.assign(rho=-1e-14)).empty


# ----- download


def test_urls_follow_the_server_layout():
    assert td.candidate_names("GRACE-FO", 2024, 5)[0] == "GC_DNS_ACC_2024_05_v02c.zip"
    assert td.candidate_names("CHAMP", 2004, 10)[-1] == "CH_DNS_ACC_2004-10_v02.zip"
    assert td.candidate_names("SwarmA", 2024, 5)[-1] == "SA_DNS_POD_2024_05_v02.zip"
    with pytest.raises(ValueError):
        td.normalise_sat("GRACE")  # A or B must be named


def test_download_falls_back_to_older_version_then_uses_cache(tmp_path):
    name = "SB_DNS_POD_2024_05_v02.zip"
    text = SWARM_HEADER + SWARM_MIDNIGHT
    http = FakeSession({name: [(200, as_zip(name, text))]})
    path = td.download("swarm_b", 2024, 5, tmp_path, session=http)
    assert path.name == name and td.read_text(path) == text
    url, headers, timeout = http.calls[-1]
    assert url == f"https://thermosphere.tudelft.nl/data/data/version_02/Swarm_data/{name}"
    assert headers["User-Agent"] == "ThermoSwarm-Observatory/1.0 (research)"
    assert timeout == td.TIMEOUT
    assert len(http.calls) == 3
    assert td.download("swarm_b", 2024, 5, tmp_path, session=http) == path
    assert len(http.calls) == 3
    assert [p.name for p in path.parent.iterdir()] == [name]


def test_download_retries_transient_failures(tmp_path):
    name = "GC_DNS_ACC_2024_05_v02c.zip"
    good = as_zip(name, GRACEFO)
    http = FakeSession(
        {name: [requests.ConnectionError("down"), (503, b""), (200, good[:-40]), (200, good)]}
    )
    assert td.download("grace_fo", 2024, 5, tmp_path, session=http).read_bytes() == good
    assert len(http.calls) == 4


def test_download_separates_missing_from_unreachable(tmp_path):
    with pytest.raises(td.NotAvailable):
        td.download("goce", 2010, 1, tmp_path, session=FakeSession({}))
    name = "GO_DNS_ACC_2010_01_v02c.zip"
    down = FakeSession({name: [requests.Timeout("slow")] * td.RETRIES})
    with pytest.raises(td.DownloadError):
        td.download("goce", 2010, 1, tmp_path, session=down)
    assert len(down.calls) == td.RETRIES
    forbidden = FakeSession({name: [(403, b"")]})
    with pytest.raises(td.DownloadError):
        td.download("goce", 2010, 1, tmp_path, session=forbidden)
    assert len(forbidden.calls) == 1
    assert not list(tmp_path.rglob("*.*"))


# ----- command-line tool


@pytest.fixture
def cli():
    spec = importlib.util.spec_from_file_location(
        "tudelft_dataset", ROOT / "scripts" / "tudelft_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def put(cache: Path, sat: str, name: str, text: str) -> None:
    (cache / sat).mkdir(parents=True, exist_ok=True)
    (cache / sat / name).write_bytes(as_zip(name, text))


def test_cli_writes_float32_parquet_and_counts(cli, tmp_path, capsys):
    pytest.importorskip("pyarrow")
    cache, store = tmp_path / "cache", tmp_path / "store"
    put(cache, "swarm_b", "SB_DNS_POD_2024_05_v02.zip", SWARM_HEADER + SWARM_MIDNIGHT + SWARM_DATELINE)
    argv = ["--sats", "Swarm-B", "--start", "2024-05-01", "--end", "2024-06-30"]
    argv += ["--cache", str(cache), "--store", str(store), "--offline"]
    assert cli.main(argv) == 0
    captured = capsys.readouterr()
    assert "swarm_b: 2 rows" in captured.out
    assert "no file for 2024-06" in captured.err
    df = pd.read_parquet(store / "tudelft_swarm_b.parquet")
    assert list(df.columns) == td.COLUMNS
    assert all(df[c].dtype == np.float32 for c in td.FLOAT_COLUMNS)
    assert str(df.t.dt.tz) == "UTC"
    assert df.rho[0] == pytest.approx(6.1123837e-13, rel=1e-6)


def test_bin_at_a_month_boundary_is_not_split(cli, tmp_path):
    # Four rows at the end of April (edited dates) and the first two May rows share one UTC bin.
    april = "\n".join(
        line.replace("2024-05-01 00:0", "2024-04-30 23:5").replace(" 23:50:", " 23:59:")
        for line in GRACEFO_ROWS.splitlines()[:4]
    )
    put(tmp_path, "grace_fo", "GC_DNS_ACC_2024_04_v02c.zip", GRACEFO_HEADER + april + "\n")
    put(tmp_path, "grace_fo", "GC_DNS_ACC_2024_05_v02c.zip", GRACEFO)
    day = cli.dt.date
    df, missing = cli.build(
        "grace_fo", day(2024, 4, 1), day(2024, 5, 31), tmp_path, offline=True, label="left"
    )
    assert missing == []
    # 4 + 2 rows fall before 00:00 UTC and 6 after it; either file alone would give fewer than 5.
    assert list(df.t) == list(
        pd.to_datetime(["2024-04-30 23:55:00", "2024-05-01 00:00:00"], utc=True)
    )


def test_cli_reports_an_unreachable_server(cli, tmp_path, monkeypatch, capsys):
    def down(*args, **kwargs):
        raise td.DownloadError("server down")

    monkeypatch.setattr(td, "download", down)
    argv = ["--sats", "champ", "--start", "2004-10-01", "--end", "2004-10-31"]
    argv += ["--cache", str(tmp_path / "c"), "--store", str(tmp_path / "s")]
    assert cli.main(argv) == 1
    assert "FAILED" in capsys.readouterr().err
    assert not (tmp_path / "s").exists()
