"""observatory.manoeuvre_truth: IDS and Copernicus POD manoeuvre files (offline).

The IDS lines are copied from s6aman.txt, s6bman.txt, s3cman.txt and the example in man.readme; the
Copernicus lines are the examples in the file specification (GMV-CPOD3-TN-0025)."""
import os

import numpy as np
import pandas as pd
import pytest

from observatory import manoeuvre_truth as M
from observatory import truth_extra as te

Z = " 00.0000000000000e+00"
IDS = "\n".join([
    "SEN6A 2021 117 07 42 2021 117 07 50     006 2 2021 117 07 42 50.500 02.7000000000000e+01"
    + Z + " 08.1810685800000e-02" + Z * 2 + " 03.0300254000000e+03" + Z * 4
    + " 2021 117 07 50 45.000 01.6000000000000e+01" + Z + " 02.6695179200000e-02" + Z * 2
    + " 01.6684487000000e+03" + Z * 4,
    "SEN6A 2025 168 10 06 2025 168 10 06     006 1 2025 168 10 06 40.400 05.8800000000000e-01 -1.0620187284000e-04"
    " 03.9556666296000e-03 01.7432426004000e-03 -1.8061543000000e+02 06.7273242000000e+03 02.9646983000000e+03" + Z * 3,
    "SEN6B 2026 344 07 58 2026 344 07 58     006 1 2026 344 07 58 23.000 04.9000000000000e-01" + Z
    + " 03.8057124980000e-03" + Z * 2 + " 07.7667602000000e+03" + Z * 4,
    "SEN3C 2026 272 09 18 2026 272 09 21     006 1 2026 272 09 20 02.989 02.2270100000000e+02 02.9554128589660e-17"
    " 03.1044501583920e-17 07.0000035287950e-01 01.3270766000000e-13 01.3939992000000e-13 03.1432295000000e+03" + Z * 3,
    "jaso1 2004 115 23 54 2004 116 00 45     007 1 2004 115 23 57 30.500 04.5020000000000e+00 01.6890000000000e-02"
    + Z * 3 + " 03.7516659262550e+03" + Z * 4,
]) + "\n"
# The readme prints delta-v and acceleration of its Jason-1 example on different axes; real lines agree.

MAN = """2018/04/11-10:00:03.026 265
2016/04/29-07:25:31.282 -0.62906997D-08 0.89614348D-10-0.50554106D-06 1
2016/04/29-07:27:12.407 -0.62906997D-08 0.89614348D-10-0.50554106D-06 0
2016/04/29-15:39:26.552 -0.63265823D-08-0.21231811D-08-0.50738033D-06 1
2016/04/29-15:41:07.552 -0.63265823D-08-0.21231811D-08-0.50738033D-06 0
"""
OUT = """2018/04/18-03:10:06.000 OUTAGES FILE 265
2000/01/01-00:00:00.000 2016/04/27-04:43:04.000 GAP
2016/04/29-15:39:26.000 2016/04/29-15:41:07.000 MAN
2016/05/05-15:03:47.000 2016/05/06-07:55:35.000 GAP
2016/05/09-14:36:29.000 2016/05/09-23:59:59.000 MIX
"""
PAGE = ('<a href="/__attachments/a_1/s1a.mhf?cb=1">S1A manoeuvres</a><a href="https://evil.example/s1c.man">x</a>'
        '<a href="/__attachments/a_2/s1c.man?cb=2&amp;inst-v=3">S1C</a>'
        '<a href="/__attachments/a_3/s1a.out?cb=4">out</a>')


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def refuse(url):
        raise AssertionError(f"test tried to open {url}")

    monkeypatch.setattr(M, "_get", refuse)
    monkeypatch.setattr(te, "_request", lambda *a, **k: refuse(a[2]))
    monkeypatch.setenv("THERMOSWARM_TRUTH_CACHE", str(tmp_path))


def test_ids_burns_times_and_axes(caplog):
    df = M.parse_ids(IDS, "IDS test")
    assert list(df.columns) == M.COLUMNS and len(df) == 6
    assert df.start_utc.dtype == "datetime64[ns]"
    two = df[df.start_utc.dt.year == 2021]
    # 27 s burn centred on 07:42:50.5 TAI = 07:42:13.5 UTC
    assert two.start_utc.iloc[0] == pd.Timestamp("2021-04-27 07:42:00")
    assert two.end_utc.iloc[0] == pd.Timestamp("2021-04-27 07:42:27")
    assert two.dv_t_ms.tolist() == [0.0818106858, 0.0266951792]
    one = df[df.start_utc.dt.year == 2025].iloc[0]
    assert (one.dv_r_ms, one.dv_t_ms, one.dv_n_ms) == (-1.0620187284e-4, 3.9556666296e-3, 1.7432426004e-3)
    assert one.start_utc + (one.end_utc - one.start_utc) / 2 == pd.Timestamp("2025-06-17 10:06:03.4")
    assert df[df.dv_n_ms > 0.5].dv_n_ms.tolist() == [0.70000035287950]    # Sentinel-3C inclination burn
    assert df.start_utc[0] == pd.Timestamp("2004-04-24 23:56:56.249")     # 32 s of leap seconds in 2004


def test_ids_units_are_consistent_in_the_real_lines():
    """delta-v = acceleration (1e-6 m/s^2) x duration, in every Sentinel line."""
    for line in IDS.splitlines()[:4]:
        tail = line.split()[11:]
        for k in range(0, len(tail), 15):
            f = np.array(tail[k + 5:k + 12], float)
            np.testing.assert_allclose(f[1:4], f[4:7] * 1e-6 * f[0], rtol=1e-6, atol=1e-12)


def test_ids_bad_lines(caplog):
    good = IDS.splitlines()[1]
    text = "\n".join([good] * 30 + [good[:200]])
    df = M.parse_ids(text)
    assert len(df) == 30 and df.attrs["skipped"] == 1 and "skipped line 31" in caplog.text
    for bad in ("<!DOCTYPE html><html></html>", good[:200], good.replace(" 006 1", " 005 1"), ""):
        with pytest.raises(M.ManoeuvreFormatError):
            M.parse_ids(bad)


def test_cpod_man():
    df = M.parse_cpod_man(MAN)
    assert df.start_utc[1] == pd.Timestamp("2016-04-29 15:39:26.552")
    assert df.end_utc[1] == pd.Timestamp("2016-04-29 15:41:07.552")
    np.testing.assert_allclose(df.dv_n_ms[1], -0.50738033e-6 * 1e3 * 101)  # about -5 cm/s
    assert df.attrs["updated_utc"] == np.datetime64("2018-04-11T10:00:03.026")


def test_cpod_man_inertial_components_and_step_change():
    lines = MAN.splitlines()
    df = M.parse_cpod_man("\n".join([lines[0], lines[1][:-1] + "2", *lines[2:]]))
    assert np.isnan(df.dv_t_ms[0]) and np.isfinite(df.dv_t_ms[1])
    middle = "2016/04/29-15:40:00.552 -0.63265823D-08-0.21231811D-08-0.25000000D-06 1"
    df = M.parse_cpod_man("\n".join([*lines[:4], middle, lines[4]]))
    assert len(df) == 3 and df.start_utc[2] == df.end_utc[1]
    np.testing.assert_allclose(df.dv_n_ms[2], -0.25e-3 * 67)


@pytest.mark.parametrize("text", ["", "<html></html>", "\x00\x01", MAN.splitlines()[0]])
def test_cpod_man_refuses_other_content(text):
    with pytest.raises(M.ManoeuvreFormatError):
        M.parse_cpod_man(text)


def test_cpod_out_has_times_only():
    df = M.parse_cpod_out(OUT, "x")
    assert df.source.tolist() == ["x MAN", "x MIX"] and df.dv_t_ms.isna().all()


def test_get_manoeuvres_ids_cache_and_stale_copy(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(M, "_get", lambda url: seen.append(url) or IDS.encode())
    df = M.get_manoeuvres(46984, "2025-01-01", "2026-01-01T00:00Z")
    assert seen == ["https://ids-doris.org/documents/BC/satellites/s6aman.txt"]
    assert len(df) == 1 and df.source[0] == "IDS s6aman.txt"
    assert df.attrs["last_record_utc"] == pd.Timestamp("2026-12-10 07:57:46.245")
    assert M.get_manoeuvres(46984, "2025-07-01", "2025-08-01").empty and len(seen) == 1

    def down(url):
        raise te.DownloadError("down")

    monkeypatch.setattr(M, "_get", down)
    os.utime(tmp_path / "manoeuvres" / "s6aman.txt", (0, 0))
    assert len(M.get_manoeuvres(46984, "2025-01-01", "2026-01-01")) == 1    # old copy, with a warning
    with pytest.raises(te.DownloadError):
        M.get_manoeuvres(41335, "2025-01-01", "2026-01-01")                # nothing cached


def test_get_manoeuvres_cpod_follows_the_page(monkeypatch):
    seen = []

    def get(url):
        seen.append(url)
        return {"web": PAGE, "man": MAN, "out": OUT}["web" if "/web/" in url else url.split("?")[0][-3:]].encode()

    monkeypatch.setattr(M, "_get", get)
    df = M.get_manoeuvres(62261, "2016-04-29T12:00", "2016-04-30")
    assert len(df) == 1 and df.source[0] == "CPOD s1c.man"
    assert seen == ["https://sentiwiki.copernicus.eu/web/s1-processing",
                    "https://sentiwiki.copernicus.eu/__attachments/a_2/s1c.man?cb=2&inst-v=3"]
    # The page links no s1a.man, so the outage file gives the times.
    df = M.get_manoeuvres(39634, "2016-04-29", "2016-04-30")
    assert df.source.tolist() == ["CPOD s1a.out MAN"] and df.dv_t_ms.isna().all()


def test_arguments():
    with pytest.raises(te.TruthUnavailableError):
        M.get_manoeuvres(25544, "2026-01-01", "2026-01-02")
    with pytest.raises(ValueError, match="after"):
        M.get_manoeuvres(41335, "2026-01-02", "2026-01-01")
