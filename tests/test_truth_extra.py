"""Offline tests for observatory.truth_extra. Any real network access fails the test."""

import base64
import gzip
import io
import json
import logging
import socket
import tarfile

import numpy as np
import pandas as pd
import pytest
import requests

from observatory import truth_extra as te

# Synthetic: circular orbits with Jason-3-like (L39) and Sentinel-3A-like (L74) geometry.
# L74 has no valid position at the second epoch.
SP3 = """\
#cV2026 10 22  0  0  0.00000000       3 DORIS ITR20 FIT CNES
## 2441 345600.00000000    60.00000000 61335 0.0000000000000
+    2   L39L74  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
+          0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c L  cc TAI ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* SYNTHETIC TEST FILE: circular orbits, not a real product
/*
/*
/*
*  2026 10 22  0  0  0.00000000
PL39   2135.637133   6885.432125   2745.118300 999999.999999
VL39 -31638.729737 -14308.640623  60503.775007 999999.999999
PL74   2722.247875  -1573.454886   6452.696353 999999.999999
VL74  40521.500991 -55621.539799 -30658.122253 999999.999999
*  2026 10 22  0  1  0.00000000
PL39   1942.182063   6789.772132   3103.662228 999999.999999
VL39 -32834.349099 -17568.022190  58979.727188 999999.999999
PL74 999999.999999 999999.999999 999999.999999 999999.999999
VL74 999999.999999 999999.999999 999999.999999 999999.999999
*  2026 10 22  0  2  0.00000000
PL39   1741.772444   6674.745284   3452.506358 999999.999999
VL39 -33956.218066 -20762.694939  57271.351504 999999.999999
PL74   3180.483091  -2231.150514   6035.741768 999999.999999
VL74  35757.919598 -53839.384071 -38744.405787 999999.999999
EOF
"""

# The same file (plus trailing blanks in comments) compressed by ncompress, i.e. the
# original compress(1) algorithm, so the decoder is not tested against itself.
SP3_Z = base64.b64decode(
    "H52QI8ZYkQFDhg0QMWCAkCEDBAiFDx3CcAGjosWKDjM6nAGCyBMpSaaASEJFCkEQRkiCGOKkyBQFI0YspEEjBogZ"
    "NGrYqEjxokWNO3v6VGgjxowZNR4KHXpRwQqNDR0ymZGDyQ0aErNG3Aqxq1avXL9KdKqxbNizYNOKRbsWBlmzGdWy"
    "nSu37tincNvqpbu37tu8dvkKDux2BV64hPsqpuv0sNnEgxenbZw3smXIXSkDlsz5smbEnTFLVlBiDAgmDseYphIk"
    "CQjVpmHHhv2atuzatm/Lng2b9OzauIPrzq0aN+/iu40fH0PajMSlP5UyxSh9OvWJ1oc2f86U+3Tv1sFnr0g6jUaI"
    "WtNvPf+4fVn0j8uzjztfvf319N9XdvtCBYgpWThBBRJFUJHEECBQ4RIVKCXBRBE6vJaGHGPUwUYYcoDwhhxipEHH"
    "HCyA4MYbdIAQBghylBEGGyDAIccbZNQxRokgKNBfZTjmqOOOGdnoH49ABqmjj0IWaaRGCvxIkEEIKcRQW9BZpAAU"
    "U+WQkQxG1eCCDTPcYBRHDtmAAw5a0jADljIk5ZAMV2kZQww4zIBRDnTW6UKddSpgRZUgtDBDDFzi4MINMuRwQ5d9"
    "xmAmDILaQAMMNsgA5k41wDDDoDdUCsMNIOBJ552eTmkVVmsSKoMLMtBwAw6ZOtRCDDUc6kJONIx5UJg5nWpDDlzW"
    "wJGnOYCKp56jOvRoDVi6oCmdNrVQg07J+moonX3KaUMNgsbAUJq/eipsnkoWdFBCC0UFkU3VaUclVRnFkAMNp8JJ"
    "EJcZ2bBqsDcQalRUNyV0qQ2RMoRDp94CSyy7fsoQJw0u4JQDDNS+mqmYFDHkLkTYTjsom3AODOy3dIp6FcF4gmzl"
    "x8CSbGfKKIe658gt46nypywX7OnMwRocLpPkPrmVuVGSt66VDsVwVQyYpkpTvfYy3KbCpN6Uq7KQIuWxzcPuifBR"
    "OeiEKpyQHtQCQTdEuuW7ObALQqwcN1wDrDBgFXOeVI68EdizxgkxumNLijTcb0e9E1KD1lT21SUb/DKpSGV6w53u"
    "1pDDwM7OEGewlj/qZbWs0jQrDLGyirPJChTxhBEKAA=="
)

EOF_XML = """<?xml version="1.0"?>
<Earth_Explorer_File xmlns="http://eop-cfi.esa.int/CFI">
<Earth_Explorer_Header><Variable_Header><Ref_Frame>EARTH_FIXED</Ref_Frame>
<Time_Reference>UTC</Time_Reference></Variable_Header></Earth_Explorer_Header>
<Data_Block type="xml"><List_of_OSVs count="3">
<OSV><TAI>TAI=2026-10-22T00:00:37.000000</TAI><UTC>UTC=2026-10-22T00:00:00.000000</UTC>
<X unit="m">2722247.875</X><Y unit="m">-1573454.886</Y><Z unit="m">6452696.353</Z>
<Quality>NOMINAL</Quality></OSV>
<OSV><TAI>TAI=2026-10-22T00:00:47.000000</TAI><UTC>UTC=2026-10-22T00:00:10.000000</UTC>
<X unit="m">2722247.875</X><Y unit="m">-1573454.886</Y><Z unit="m">6452696.353</Z>
<Quality>DEGRADED-OBSRESIDUALS</Quality></OSV>
<OSV><TAI>TAI=2026-10-22T00:00:57.000000</TAI><UTC>UTC=2026-10-22T00:00:20.000000</UTC>
<X unit="m">2800000.0</X><Y unit="m">-1600000.0</Y><Z unit="m">6400000.0</Z>
<Quality>NOMINAL</Quality></OSV>
</List_of_OSVs></Data_Block></Earth_Explorer_File>"""

DAY = pd.Timestamp("2026-10-22")


def with_time_system(system, text=SP3):
    return text.replace("%c L  cc TAI", f"%c L  cc {system}").encode()


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(te.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("THERMOSWARM_TRUTH_CACHE", str(tmp_path / "cache"))
    for name in ("EARTHDATA_TOKEN", "EARTHDATA_USER", "EARTHDATA_PASS", "CDSE_USER", "CDSE_PASS"):
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------- SP3 parser


def test_sp3_units_columns_and_satellites():
    sp3 = te.parse_sp3(SP3.encode())
    assert (sp3.version, sp3.time_system, sp3.frame, sp3.agency) == ("c", "TAI", "ITR20", "CNES")
    assert sp3.satellites == ["L39", "L74"]
    assert sp3.complete
    orbit = sp3.truth("L39")
    assert list(orbit.columns) == ["t", "x", "y", "z"]
    assert orbit["t"].dtype == "datetime64[ns]"
    np.testing.assert_allclose(
        orbit.loc[0, ["x", "y", "z"]].astype(float), [2135637.133, 6885432.125, 2745118.3]
    )


def test_missing_positions_dropped_but_bad_clock_kept():
    sp3 = te.parse_sp3(SP3.encode())
    assert sp3.n_missing == 1
    assert len(sp3.truth("L39")) == 3  # every clock in the file is 999999.999999
    assert len(sp3.truth("L74")) == 2
    zeros = "PL39" + f"{0:14.6f}" * 3
    changed = "\n".join(zeros if s.startswith("PL39   1942") else s for s in SP3.splitlines())
    assert len(te.parse_sp3(changed.encode()).truth("L39")) == 2


def test_multi_satellite_file_needs_a_choice():
    sp3 = te.parse_sp3(SP3.encode())
    with pytest.raises(ValueError, match="name one satellite"):
        sp3.truth()
    with pytest.raises(KeyError):
        sp3.truth("L99")


def test_sp3d_header_and_wider_precision():
    # POE-G files use f14.7 in the same 14 columns.
    line = "PL39" + "".join(f"{v:14.7f}" for v in (2135.6371334, 6885.4321254, 2745.1183004))
    text = "\n".join(line if s.startswith("PL39   2135") else s for s in SP3.splitlines())
    sp3 = te.parse_sp3(text.replace("#cV", "#dV").encode())
    assert sp3.version == "d"
    assert sp3.truth("L39")["x"][0] == pytest.approx(2135637.1334, abs=1e-6)


def test_predicted_positions_excluded_by_default():
    text = "\n".join(
        s.ljust(79) + "P" if s.startswith("PL39   1741") else s for s in SP3.splitlines()
    )
    sp3 = te.parse_sp3(text.encode())
    assert len(sp3.truth("L39")) == 2
    assert len(sp3.truth("L39", include_predicted=True)) == 3


def test_truncated_file_is_flagged(caplog):
    with caplog.at_level(logging.WARNING):
        sp3 = te.parse_sp3(SP3[: SP3.rindex("*  2026")].encode())
    assert not sp3.complete
    assert "truncated" in caplog.text


@pytest.mark.parametrize("data", [b"", b"<!DOCTYPE html><html>login</html>"])
def test_not_sp3(data):
    with pytest.raises(te.Sp3FormatError):
        te.parse_sp3(data)


def test_inertial_frame_rejected():
    with pytest.raises(te.Sp3FormatError, match="Earth-fixed"):
        te.parse_sp3(SP3.replace("ITR20", "J2000").encode())


# --------------------------------------------------------------- time systems


@pytest.mark.parametrize(
    ("system", "seconds"),
    [("GPS", 18), ("TAI", 37), ("UTC", 0), ("GLO", 0), ("GAL", 18), ("QZS", 18), ("BDT", 4)],
)
def test_header_time_system_sets_the_offset(system, seconds):
    first = te.parse_sp3(with_time_system(system)).truth("L39")["t"][0]
    assert first == DAY - pd.Timedelta(seconds=seconds)


def test_blank_or_unknown_time_system_is_an_error():
    with pytest.raises(te.TimeSystemError, match="does not state"):
        te.parse_sp3(with_time_system("ccc"))
    sp3 = te.parse_sp3(with_time_system("ccc"), default_time_system="GPS")
    assert sp3.truth("L39")["t"][0] == DAY - pd.Timedelta(seconds=18)
    with pytest.raises(te.TimeSystemError, match="unknown"):
        te.parse_sp3(with_time_system("XYZ"))


def test_leap_second_boundary():
    # 2017-01-01T00:00:00 UTC is 00:00:18 GPS; before it the offset was 17 s.
    gps = ["2016-12-31T23:59:59", "2017-01-01T00:00:16", "2017-01-01T00:00:18"]
    expected = ["2016-12-31T23:59:42", "2016-12-31T23:59:59", "2017-01-01T00:00:00"]
    assert te.to_utc(gps, "GPS").tolist() == np.array(expected, "datetime64[ns]").tolist()


def test_leap_table_matches_erfa():
    erfa = pytest.importorskip("erfa")
    table = [(r["year"], r["month"], r["tai_utc"]) for r in erfa.leap_seconds.get()]
    mine = [(int(d[:4]), int(d[5:7]), float(s)) for d, s in te._LEAP_SECONDS]
    assert mine == [row for row in table if row[0] >= 1972]


# --------------------------------------------------------------- compression


def test_gzip_and_z(tmp_path):
    plain = te.parse_sp3(SP3.encode()).records
    path = tmp_path / "orbit.sp3.001.Z"
    path.write_bytes(SP3_Z)
    pd.testing.assert_frame_equal(te.parse_sp3(path).records, plain)
    pd.testing.assert_frame_equal(te.parse_sp3(gzip.compress(SP3.encode())).records, plain)


def test_bad_z_rejected():
    with pytest.raises(ValueError, match="corrupt"):
        te.unlzw(b"\x1f\x9d\x90" + b"\xff" * 8)


# ----------------------------------------------------------------------- EOF


def test_eof_parser():
    orbit = te.parse_eof(EOF_XML.encode())
    assert list(orbit.columns) == ["t", "x", "y", "z"]
    assert orbit["t"].tolist() == [DAY, DAY + pd.Timedelta(seconds=20)]
    assert orbit["x"][0] == 2722247.875
    assert len(te.parse_eof(EOF_XML.encode(), drop_degraded=False)) == 3
    with pytest.raises(te.TruthError, match="EARTH_FIXED"):
        te.parse_eof(EOF_XML.replace("EARTH_FIXED", "GCRF").encode())


# --------------------------------------------------- downloads, served locally


class FakeWeb(requests.adapters.BaseAdapter):
    """Answers requests from a function and records what was sent."""

    def __init__(self, handler):
        super().__init__()
        self.handler, self.sent = handler, []

    def send(self, request, **kwargs):
        assert kwargs["timeout"], "every request needs a timeout"
        assert request.headers["User-Agent"] == "ThermoSwarm-Observatory/1.0 (research)"
        self.sent.append(request)
        status, headers, body = self.handler(request)
        response = requests.Response()
        response.status_code, response.url, response.request = status, request.url, request
        response.headers.update(headers)
        response.raw = io.BytesIO(body)
        return response

    def close(self):
        pass


@pytest.fixture
def web(monkeypatch):
    def install(handler):
        fake = FakeWeb(handler)
        monkeypatch.setattr(te._Session, "get_adapter", lambda self, url: fake)
        return fake

    return install


BASE = "https://cddis.nasa.gov/archive/doris/products/orbits/ssa/ja3/"


def cmr_reply(*hrefs):
    entries = [{"links": [{"href": h}]} for h in hrefs]
    return 200, {}, json.dumps({"feed": {"entry": entries}}).encode()


def test_cddis_end_to_end(web, monkeypatch, tmp_path):
    monkeypatch.setenv("EARTHDATA_USER", "someone")
    monkeypatch.setenv("EARTHDATA_PASS", "secret")
    granules = cmr_reply(
        BASE + "ssaja330.b26295.e26305.DG_.sp3.001.Z",
        BASE + "ssaja330.b26295.e26305.DG_.sp3.002.Z",  # replaces 001
        BASE + "EXTRAPOLATED/extja330.b26295.e26298.D__.sp3.001.Z",
        "https://evil.example/ssaja330.b26295.e26305.DG_.sp3.003.Z",
    )

    def handler(request):
        if "cmr.earthdata" in request.url:
            return granules
        if "urs.earthdata" in request.url:
            return 302, {"Location": BASE + "ssaja330.b26295.e26305.DG_.sp3.002.Z?ok"}, b""
        if request.url.endswith("?ok"):
            return 200, {"Content-Length": str(len(SP3_Z))}, SP3_Z
        return 302, {"Location": "https://urs.earthdata.nasa.gov/oauth/authorize?x=1"}, b""

    fake = web(handler)
    orbit = te.get_truth(41240, "2026-10-21T23:59:00Z", "2026-10-22T00:01:00")
    assert orbit["t"].tolist() == [DAY + pd.Timedelta(seconds=s) for s in (-37, 23)]
    assert orbit["x"][0] == pytest.approx(2135637.133)
    # The password goes to Earthdata Login and nowhere else.
    for request in fake.sent:
        assert ("Authorization" in request.headers) == ("urs.earthdata" in request.url)
    assert not any("evil" in r.url or "EXTRAPOLATED" in r.url for r in fake.sent)

    before = len(fake.sent)
    te.get_truth(41240, "2026-10-21T23:59:00", "2026-10-22T00:01:00")
    assert len(fake.sent) == before + 1  # catalogue only; the orbit came from the cache

    cached = next((tmp_path / "cache").rglob("*.Z"))
    cached.write_bytes(b"damaged")
    te.get_truth(41240, "2026-10-21T23:59:00", "2026-10-22T00:01:00")
    assert cached.read_bytes() == SP3_Z  # a damaged cache file is replaced


def test_token_stays_on_cddis_and_login_page_is_detected(web, monkeypatch, tmp_path):
    monkeypatch.setenv("EARTHDATA_TOKEN", "tok")

    def handler(request):
        if "cmr.earthdata" in request.url:
            return cmr_reply(BASE + "ssaja330.b26295.e26305.DG_.sp3.001.Z")
        if "cddis" in request.url:
            return 302, {"Location": "https://urs.earthdata.nasa.gov/oauth/authorize"}, b""
        return 200, {}, b"<!DOCTYPE html><title>Earthdata Login</title>"

    fake = web(handler)
    with pytest.raises(te.AuthError, match="authorise CDDIS"):
        te.get_truth(41240, "2026-10-22", "2026-10-23")
    sent = {r.url.split("/")[2]: r.headers.get("Authorization") for r in fake.sent}
    assert sent["cddis.nasa.gov"] == "Bearer tok"
    assert sent["urs.earthdata.nasa.gov"] is None
    assert not list((tmp_path / "cache").rglob("*.Z"))


def test_cdse_fallback_when_cddis_has_no_login(web, monkeypatch):
    monkeypatch.setenv("CDSE_USER", "someone")
    monkeypatch.setenv("CDSE_PASS", "secret")
    item = {
        "Id": "a441290b-0392-4db2-974c-f391de2ea8d1",
        "Name": "S3A_OPER_AUX_POEORB_POD__20261116T074937_V20261021T215942_20261022T235942.EOF",
        "ContentDate": {
            "Start": "2026-10-21T21:59:42.000000Z",
            "End": "2026-10-22T23:59:42.000000Z",
        },
        "PublicationDate": "2026-11-16T07:51:40Z",
    }

    def handler(request):
        if "cmr.earthdata" in request.url:
            return cmr_reply(BASE.replace("ja3", "s3a") + "ssas3a30.b26295.e26305.DG_.sp3.001.Z")
        if "identity" in request.url:
            assert "client_id=cdse-public" in request.body
            return 200, {}, b'{"access_token": "abc", "expires_in": 600}'
        if "catalogue" in request.url:
            return 200, {}, json.dumps({"value": [item]}).encode()
        assert request.headers["Authorization"] == "Bearer abc"
        return 200, {}, EOF_XML.encode()

    web(handler)
    orbit = te.get_truth(41335, DAY, DAY + pd.Timedelta(minutes=1))
    assert len(orbit) == 2


def test_retry_then_give_up(web):
    replies = [(503, {}, b""), (429, {"Retry-After": "1"}, b""), (200, {}, b"ok")]
    fake = web(lambda request: replies.pop(0))
    assert te._request(te._Session(), "GET", "https://cddis.nasa.gov/x").content == b"ok"
    assert len(fake.sent) == 3
    fake = web(lambda request: (500, {}, b""))
    with pytest.raises(te.DownloadError, match="gave up"):
        te._request(te._Session(), "GET", "https://cddis.nasa.gov/x")
    assert len(fake.sent) == te.MAX_ATTEMPTS


def test_no_product_yet_gives_empty_frame(web):
    web(lambda request: cmr_reply())
    orbit = te.get_truth(41240, "2026-12-20", "2026-12-21")
    assert orbit.empty
    assert list(orbit.columns) == ["t", "x", "y", "z"]
    assert orbit["t"].dtype == "datetime64[ns]"


# --------------------------------------------------------- packages, registry


def test_orbit_found_inside_tar():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, body in (("manifest.xml", b"<x/>"), ("orbit.sp3", SP3.encode())):
            info = tarfile.TarInfo("S6A.SEN6/" + name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    for data in (buffer.getvalue(), gzip.compress(buffer.getvalue())):
        assert len(te._read_product(data, "S6A.SEN6.tar", "L39")) == 3


def test_merge_prefers_newer_version_then_arc_interior():
    def arc(start, value):
        t = pd.date_range(start, periods=5, freq="60s", unit="ns")
        return pd.DataFrame({"t": t, "x": value, "y": 0.0, "z": 0.0})

    first, second = arc("2026-01-01T00:00", 1.0), arc("2026-01-01T00:02", 2.0)
    merged = te._merge_arcs([(30, first), (30, second)])
    assert merged["t"].is_monotonic_increasing and merged["t"].is_unique
    assert merged["x"].iloc[[0, 1, 5, 6]].tolist() == [1.0, 1.0, 2.0, 2.0]
    assert merged["x"][4] == 2.0  # end of the first arc, interior of the second
    assert te._merge_arcs([(20, first), (30, first.assign(x=9.0))])["x"].eq(9.0).all()


def test_registry_and_argument_checks():
    for norad, (name, source, product) in te.EXTRA_TRUTH_SATS.items():
        assert isinstance(norad, int) and name and product
        assert source in te._LOADERS
    with pytest.raises(te.TruthUnavailableError, match="ICESat-2"):
        te.get_truth(43613, "2026-10-22", "2026-10-23")
    with pytest.raises(te.TruthUnavailableError):
        te.get_truth(25544, "2026-10-22", "2026-10-23")
    with pytest.raises(ValueError, match="after"):
        te.get_truth(41240, "2026-10-23", "2026-10-22")


# ------------------------------------------- Sentinel-6 package, reprocessed files


def cnes_tar(quality="3_ADJUST_NOMI"):
    """A Sentinel-6 product: an uncompressed tar with one EOF file and CNES quality flags."""
    xml = (
        '<?xml version="1.0"?>\n<Earth_Explorer_File><Data_Block type="xml"><List_of_OSVs count="2">'
        + "".join(
            f"<OSV><TAI>TAI=2026-11-15T00:0{k + 1}:00.000000</TAI>"
            f"<UTC>UTC=2026-11-15T00:0{k}:23.000000</UTC>"
            '<X unit="m">-1905564.684</X><Y unit="m">+3436798.968</Y><Z unit="m">-6640837.433</Z>'
            f"<Quality>{quality}</Quality></OSV>"
            for k in range(2)
        )
        + "</List_of_OSVs></Data_Block></Earth_Explorer_File>"
    ).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        info = tarfile.TarInfo("S6A_AX____POE__AX.EOF")
        info.size = len(xml)
        archive.addfile(info, io.BytesIO(xml))
    return buffer.getvalue()


def cdse_item(name, start, end):
    return {
        "Id": "ada04f61-ee1a-4b21-8ffc-e01b1681b20a",
        "Name": name,
        "ContentDate": {"Start": start, "End": end},
        "PublicationDate": "2026-12-07T00:00:00Z",
    }


def cdse_server(items, body):
    def handler(request):
        if "cmr.earthdata" in request.url:
            return cmr_reply()
        if "identity" in request.url:
            return 200, {}, b'{"access_token": "abc", "expires_in": 600}'
        if "catalogue" in request.url:
            hits = [i for i in items if i["Name"][:17] in request.url]
            return 200, {}, json.dumps({"value": hits}).encode()
        return 200, {}, body

    return handler


S6A = cdse_item(
    "S6A_AX____POE__AX_20261114T215923_20261116T015923_20261207T152157_SALP_OPE_NT_003.SEN6",
    "2026-11-14T21:59:23Z",
    "2026-11-16T01:59:23Z",
)


def test_sentinel6_from_cdse(web, monkeypatch):
    """Live result of 2026-12-22: 0 rows, because the tar was read as XML and the error was hidden."""
    monkeypatch.setenv("CDSE_USER", "someone")
    monkeypatch.setenv("CDSE_PASS", "secret")
    web(cdse_server([S6A], cnes_tar()))
    orbit = te.get_truth(46984, "2026-11-15", "2026-11-16")
    assert orbit["t"].tolist() == [
        pd.Timestamp("2026-11-15 00:00:23"),
        pd.Timestamp("2026-11-15 00:01:23"),
    ]


def test_failure_of_the_second_source_is_not_an_empty_result(web, monkeypatch):
    monkeypatch.setenv("CDSE_USER", "someone")
    monkeypatch.setenv("CDSE_PASS", "secret")
    web(cdse_server([S6A], cnes_tar(quality="SOMETHING_NEW")))
    with pytest.raises(te.DownloadError, match="unknown Quality flags"):
        te.get_truth(46984, "2026-11-15", "2026-11-16")


def test_degraded_only_file_is_empty_not_an_error():
    xml = EOF_XML.replace("<Quality>NOMINAL", "<Quality>DEGRADED-SATCLOCK").encode()
    assert te.parse_eof(xml).empty


def test_reprocessed_sentinel3a_names(web):
    rep = cdse_item(
        "S3A_REP1_AUX_POEORB_POD__20161216T152136_V20160331T215943_20160401T235943_DGNS.EOF",
        "2016-03-31T21:59:43Z",
        "2016-04-01T23:59:43Z",
    )
    oper = cdse_item(
        "S3A_OPER_AUX_POEORB_POD__20160427T072204_V20160401T225943_20160403T005943_DGNS.EOF",
        "2016-04-01T22:59:43Z",
        "2016-04-03T00:59:43Z",
    )
    fake = web(cdse_server([rep, oper], b""))
    names = [
        name
        for _, name in te._find_cdse(
            "S3A_OPER_AUX_POEORB", pd.Timestamp("2016-04-01"), pd.Timestamp("2016-04-02T12:00")
        )
    ]
    assert names == [rep["Name"], oper["Name"]]
    fake.sent.clear()
    te._find_cdse("S3B_OPER_AUX_POEORB", pd.Timestamp("2018-06-01"), pd.Timestamp("2018-06-02"))
    assert len(fake.sent) == 1  # no extra search where no reprocessed files exist


def test_superseded_cddis_files_that_are_gone(web, monkeypatch):
    """Live result of 2026-12-22: CMR lists ssas6a20 and ssas6a30 for one arc; the old one is a 404."""
    monkeypatch.setenv("EARTHDATA_TOKEN", "tok")
    arc = "b26295.e26305.DG_.sp3.001.Z"
    listed = [BASE + "ssaja320." + arc, BASE + "ssaja330." + arc, BASE + "ssaja320.b26290.e26295.DG_.sp3.001.Z"]

    def handler(request):
        if "cmr.earthdata" in request.url:
            return cmr_reply(*listed)
        return (200, {}, SP3_Z) if "ssaja330" in request.url else (404, {}, b"")

    fake = web(handler)
    assert len(te.get_truth(41240, "2026-10-21T23:59", "2026-10-22T00:01")) == 2
    assert not any("ssaja320." + arc in r.url for r in fake.sent)  # superseded: not even requested
    del listed[1]
    with pytest.raises(te.DownloadError, match="404"):
        te.get_truth(41240, "2026-10-21T23:59", "2026-10-22T00:01")
