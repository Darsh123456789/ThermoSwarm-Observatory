"""Tests for observatory.ccsds_oem. Run from the repository root: python -m pytest

The official-schema test runs only if xmlschema is installed and CCSDS_NDM_SCHEMA names
the master schema downloaded from SANA.
"""

import os
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from observatory import frames
from observatory.ccsds_oem import (
    COV_TAGS,
    PLACEHOLDER_NOTE,
    SCHEMA_LOCATION,
    OEMError,
    read_oem,
    validate_oem,
    write_oem_kvn,
    write_oem_xml,
)

SCHEMA = os.environ.get("CCSDS_NDM_SCHEMA")
WRITERS = {"kvn": write_oem_kvn, "xml": write_oem_xml}
STATE = ["x", "y", "z", "vx", "vy", "vz"]

pytestmark = pytest.mark.filterwarnings("ignore:NDM/XML schema check skipped")


@pytest.fixture(autouse=True)
def schema_only_on_request(monkeypatch):
    monkeypatch.delenv("CCSDS_NDM_SCHEMA", raising=False)


def codes(problems):
    return {p.split(":")[0] for p in problems}


@pytest.fixture(params=["kvn", "xml"])
def kind(request):
    return request.param


@pytest.fixture
def orbit():
    """100 points of an inclined circular LEO with a full, strongly correlated covariance."""
    n, r, inc = 100, 6878.137, np.radians(51.6)
    w = np.sqrt(398600.4418 / r**3)
    s = np.arange(n) * 60.0
    c, d = np.cos(w * s), np.sin(w * s)
    pos = r * np.column_stack([c, d * np.cos(inc), d * np.sin(inc)])
    vel = r * w * np.column_stack([-d, c * np.cos(inc), c * np.sin(inc)])
    df = pd.DataFrame(np.hstack([pos, vel]), columns=STATE)
    df.insert(0, "t", pd.Timestamp("2026-12-21T00:00:00.123456", tz="UTC") + pd.to_timedelta(s, unit="s"))
    a = np.random.default_rng(7).normal(size=(n, 6, 6)) * np.array([0.1] * 3 + [1e-4] * 3)[:, None]
    meta = {
        "OBJECT_NAME": "THERMOSWARM 1",
        "OBJECT_ID": "2026-001A",
        "CENTER_NAME": "EARTH",
        "REF_FRAME": "EME2000",
        "TIME_SYSTEM": "UTC",
        "ORIGINATOR": "THERMOSWARM",
        "INTERPOLATION": "HERMITE",
        "INTERPOLATION_DEGREE": 7,
        "COV_REF_FRAME": "RTN",
        "USEABLE_START_TIME": df.t[3],
        "USEABLE_STOP_TIME": df.t[96],
    }
    return meta, df, a @ a.transpose(0, 2, 1)


@pytest.fixture
def good(orbit, kind, tmp_path):
    path = tmp_path / f"good.{kind}"
    WRITERS[kind](path, *orbit)
    return path


# ------------------------------------------------------------------ round trip


@pytest.mark.parametrize("frame, cov_frame", [("EME2000", "EME2000"), ("EME2000", "RTN"), ("TEME", "TEME"), ("TEME", "RTN")])
def test_round_trip_100_points_with_covariance(orbit, kind, tmp_path, frame, cov_frame):
    meta, df, cov = orbit
    meta |= {"REF_FRAME": frame, "COV_REF_FRAME": cov_frame}
    path = tmp_path / "oem"
    WRITERS[kind](path, meta, df, cov, ref_frame=frame)
    assert validate_oem(path) == []

    meta2, df2, cov2 = read_oem(path)
    assert {k: meta2[k] for k in meta} == meta
    assert (df2.t == df.t).all()
    assert list(df2.columns) == list(df.columns)
    np.testing.assert_allclose(df2[STATE], df[STATE], rtol=1e-9, atol=0)
    assert cov2.shape == (100, 6, 6)
    np.testing.assert_allclose(cov2, cov, rtol=1e-9, atol=0)


def test_second_round_trip_is_byte_identical(good, kind, tmp_path):
    again = tmp_path / "again"
    WRITERS[kind](again, *read_oem(good))
    assert again.read_bytes() == good.read_bytes()


def test_no_covariance_nanoseconds_accelerations_and_comments(orbit, kind, tmp_path):
    meta, df, _ = orbit
    del meta["COV_REF_FRAME"]
    meta |= {"MESSAGE_ID": "TS-1", "CLASSIFICATION": "Public", "COMMENT_DATA": ["Accuracy <1 km & falling"]}
    df = df.assign(t=df.t.dt.as_unit("ns") + pd.Timedelta(7, "ns"), ax=1e-3, ay=0.0, az=-2e-3)
    path = tmp_path / "oem"
    WRITERS[kind](path, meta, df)
    meta2, df2, cov2 = read_oem(path)
    assert cov2 is None
    assert {k: meta2[k] for k in meta} == meta
    pd.testing.assert_frame_equal(df2, df, rtol=1e-14)


def test_covariance_at_its_own_epochs_and_frames(orbit, kind, tmp_path):
    meta, df, cov = orbit
    meta |= {"COV_EPOCH": df.t[[0, 50]], "COV_REF_FRAME": ["EME2000", "RTN"]}
    path = tmp_path / "oem"
    WRITERS[kind](path, meta, df, cov[:2])
    meta2, _, cov2 = read_oem(path)
    assert list(meta2["COV_EPOCH"]) == [df.t[0], df.t[50]]
    assert meta2["COV_REF_FRAME"] == ["EME2000", "RTN"]
    np.testing.assert_allclose(cov2, cov[:2], rtol=1e-9)


# ------------------------------------------------------------------ frames and defaults


@pytest.mark.parametrize("target", ["EME2000", "GCRF"])
def test_teme_input_is_converted_on_writing(orbit, kind, tmp_path, target):
    meta, df, cov = orbit
    meta |= {"REF_FRAME": "TEME", "COV_REF_FRAME": ["TEME"] * 50 + ["RTN"] * 50}
    df = df.assign(ax=1e-3, ay=2e-3, az=-1e-3)
    path = tmp_path / "oem"
    WRITERS[kind](path, meta, df, cov, **({} if target == "EME2000" else {"ref_frame": target}))
    assert validate_oem(path) == []
    meta2, df2, cov2 = read_oem(path)
    assert meta2["REF_FRAME"] == target
    assert meta2["COV_REF_FRAME"] == [target] * 50 + ["RTN"] * 50
    assert np.linalg.norm(df2[["x", "y", "z"]].to_numpy() - df[["x", "y", "z"]].to_numpy(), axis=1).min() > 1
    columns = [*STATE, "ax", "ay", "az"]
    back = frames.convert_states(df2[columns], target, "TEME", df.t)
    np.testing.assert_allclose(back, df[columns], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(cov2[50:], (cov[50:] + cov[50:].transpose(0, 2, 1)) / 2) if kind == "xml" else None
    turned = frames.convert_covariance(cov2[:50], target, "TEME", df.t[:50])
    np.testing.assert_allclose(turned, cov[:50], rtol=0, atol=1e-14)


def test_teme_of_epoch_is_honoured_and_not_carried_over(orbit, tmp_path):
    meta, df, _ = orbit
    del meta["COV_REF_FRAME"]
    epoch = df.t[0] - pd.Timedelta("3D")
    write_oem_kvn(tmp_path / "oem", meta | {"REF_FRAME": "TEME", "REF_FRAME_EPOCH": epoch}, df)
    meta2, df2, _ = read_oem(tmp_path / "oem")
    assert "REF_FRAME_EPOCH" not in meta2
    want = frames.convert_states(df[STATE], "TEME", "EME2000", df.t, teme_epoch=epoch)
    np.testing.assert_allclose(df2[STATE], want, rtol=0, atol=1e-11)


def test_defaults_originator_interpolation_and_schema(orbit, kind, tmp_path):
    meta, df, _ = orbit
    for key in ("ORIGINATOR", "INTERPOLATION", "INTERPOLATION_DEGREE", "COV_REF_FRAME"):
        del meta[key]
    path = tmp_path / "oem"
    WRITERS[kind](path, meta, df)
    meta2 = read_oem(path).meta
    assert (meta2["ORIGINATOR"], meta2["COMMENT_HEADER"]) == ("THERMOSWARM", [PLACEHOLDER_NOTE])
    assert (meta2["INTERPOLATION"], meta2["INTERPOLATION_DEGREE"]) == ("HERMITE", 7)
    if kind == "xml":
        assert SCHEMA_LOCATION.endswith("/ndmxml-4.0.0-master-4.0.xsd")
        assert f'xsi:noNamespaceSchemaLocation="{SCHEMA_LOCATION}"' in path.read_text()
    del meta["USEABLE_START_TIME"], meta["USEABLE_STOP_TIME"]
    WRITERS[kind](path, meta | {"ORIGINATOR": "NASA"}, df.head(3))  # too few states for degree 7
    assert not {"COMMENT_HEADER", "INTERPOLATION"} & set(read_oem(path).meta)


# ------------------------------------------------------------------ layout required by the standard


def test_kvn_layout(orbit, tmp_path):
    meta, df, cov = orbit
    meta |= {"CREATION_DATE": "2026-12-20T00:00:00", "COMMENT_HEADER": "h", "COMMENT_META": "m"}
    meta |= {"COV_EPOCH": df.t[:1], "COMMENT_COV": "c", "COMMENT_DATA": "d", "MESSAGE_ID": "ID1"}
    path = tmp_path / "oem"
    write_oem_kvn(path, meta, df, cov[:1])
    lines = [x for x in path.read_text().splitlines() if x]
    keys = [x.split(" = ")[0] for x in lines if not x.startswith((" ", "-", "2026"))]
    assert keys == [
        "CCSDS_OEM_VERS", f"COMMENT {PLACEHOLDER_NOTE}", "COMMENT h", "CREATION_DATE", "ORIGINATOR", "MESSAGE_ID",
        "META_START", "COMMENT m", "OBJECT_NAME", "OBJECT_ID", "CENTER_NAME", "REF_FRAME",
        "TIME_SYSTEM", "START_TIME", "USEABLE_START_TIME", "USEABLE_STOP_TIME", "STOP_TIME",
        "INTERPOLATION", "INTERPOLATION_DEGREE", "META_STOP", "COMMENT d",
        "COVARIANCE_START", "COMMENT c", "EPOCH", "COV_REF_FRAME", "COVARIANCE_STOP",
    ]  # fmt: skip
    assert lines[0] == "CCSDS_OEM_VERS = 3.0"
    rows = [[float(v) for v in x.split()] for x in lines[-7:-1]]
    assert [len(r) for r in rows] == [1, 2, 3, 4, 5, 6]
    np.testing.assert_allclose(np.concatenate(rows), cov[0][np.tril_indices(6)], rtol=1e-15)
    assert max(map(len, lines)) <= 254


def test_xml_layout(orbit, tmp_path):
    good = tmp_path / "oem.xml"
    write_oem_xml(good, *orbit)
    assert good.read_text().startswith('<?xml version="1.0" encoding="UTF-8"?>\n<oem xmlns:xsi=')
    root = ET.parse(good).getroot()
    assert list(root.attrib)[-2:] == ["id", "version"]
    matrix = root.find("body/segment/data/covarianceMatrix")
    assert [e.tag for e in matrix] == ["EPOCH", "COV_REF_FRAME", *COV_TAGS]
    assert COV_TAGS[:4] == ["CX_X", "CY_X", "CY_Y", "CZ_X"]
    assert COV_TAGS[-1] == "CZ_DOT_Z_DOT"
    assert matrix.find("CX_DOT_X").get("units") == "km**2/s"


# ------------------------------------------------------------------ six deliberately broken files


def sub(text, pattern, replacement):
    out, n = re.subn(pattern, replacement, text, count=1, flags=re.S)
    assert n == 1, pattern
    return out


def swap_states(text, kind):
    if kind == "kvn":
        return sub(text, r"(2026-12-21T00:05\S+ [^\n]*\n)(2026-12-21T00:06\S+ [^\n]*\n)", r"\2\1")
    state = r"(<stateVector>\s*<EPOCH>2026-12-21T00:0%d:(?:(?!</stateVector>).)*</stateVector>)"
    return sub(text, state % 5 + r"(\s*)" + state % 6, r"\3\2\1")


def asymmetric(text, kind):
    if kind == "xml":  # an upper-triangle element that contradicts CY_X
        return sub(text, r"(<CY_X )", r'<CX_Y units="km**2">0.5</CX_Y>\1')
    full = np.diag([1.0] * 6)
    full[0, 1] = 0.5
    rows = "\n".join(" ".join(map(str, r)) for r in full)
    return sub(text, r"(COV_REF_FRAME = RTN\n)(?:[^\n]*\n){6}", rf"\g<1>{rows}\n")


BREAK = {
    "missing keyword": (
        lambda t, k: sub(t, *((r"OBJECT_ID = [^\n]*\n", "") if k == "kvn" else (r"<OBJECT_ID>.*?</OBJECT_ID>", ""))),
        {"MISSING_KEYWORD"},
    ),
    "time order": (swap_states, {"TIME_ORDER"}),
    "useable stop after data": (
        lambda t, k: sub(t, r"(USEABLE_STOP_TIME(?: = |>))2026", r"\g<1>2027"),
        {"USEABLE_SPAN"},
    ),
    "covariance not symmetric": (asymmetric, {"COV_SYMMETRY", "COV_LAYOUT"}),
    "covariance not PSD": (
        lambda t, k: sub(t, r"(COV_REF_FRAME = RTN\n +|<CX_X units=\"km\*\*2\">)[\d.E+-]+", r"\g<1>1.0E-12"),
        {"COV_NOT_PSD"},
    ),
    "wrong units": (
        lambda t, k: sub(t, *((r"(\n2026\S+ +\S+)", r"\1 [km]") if k == "kvn" else ('<X units="km">', '<X units="m">'))),
        {"UNITS"},
    ),
}


@pytest.mark.parametrize("name", BREAK)
def test_validator_catches_broken_file(good, kind, tmp_path, name):
    assert validate_oem(good) == []
    damage, expected = BREAK[name]
    bad = tmp_path / "bad"
    bad.write_text(damage(good.read_text(), kind))
    problems = validate_oem(bad)
    assert codes(problems) == expected, problems


# ------------------------------------------------------------------ other checks


@pytest.mark.parametrize(
    "columns, factor", [(STATE[:3], 1000), (STATE[3:], 1000), (STATE, 1000), (STATE[:3], 0.001)]
)
def test_metres_are_noticed(orbit, kind, tmp_path, columns, factor):
    meta, df, _ = orbit
    df[columns] *= factor
    with pytest.warns(UserWarning, match="UNITS"):
        WRITERS[kind](tmp_path / "oem", meta, df)
    assert codes(validate_oem(tmp_path / "oem")) == {"UNITS"}


@pytest.mark.parametrize(
    "change, match",
    [
        ({"OBJECT_ID": "26001A"}, "international designator"),
        ({"REF_FRAME": "ITRF"}, "REF_FRAME"),
        ({"REF_FRAME": None}, "REF_FRAME"),
        ({"TIME_SYSTEM": "GPS"}, "TIME_SYSTEM"),
        ({"OBJECT_NAME": None}, "OBJECT_NAME"),
        ({"USABLE_START_TIME": "2026-12-21"}, "unknown meta"),
        ({"INTERPOLATION_DEGREE": None, "INTERPOLATION": "LAGRANGE"}, "INTERPOLATION_DEGREE"),
        ({"USEABLE_STOP_TIME": "2030-01-01"}, "USEABLE_SPAN"),
        ({"COV_REF_FRAME": "TNW"}, "COV_REF_FRAME"),
        ({"COV_REF_FRAME": None}, "without COV_REF_FRAME"),
        ({"COMMENT_META": "x" * 300}, "254"),
    ],
)
def test_writer_refuses_bad_metadata_and_leaves_no_file(orbit, tmp_path, change, match):
    meta, df, cov = orbit
    with pytest.raises(OEMError, match=match):
        write_oem_kvn(tmp_path / "oem", meta | change, df, cov)
    assert list(tmp_path.iterdir()) == []


def test_writer_refuses_bad_data(orbit, kind, tmp_path):
    meta, df, cov = orbit
    write = WRITERS[kind]
    with pytest.raises(OEMError, match="TIME_ORDER"):
        write(tmp_path / "a", meta, df.iloc[::-1], cov[::-1])
    skewed = cov.copy()
    skewed[4, 0, 5] *= 1.5
    with pytest.raises(OEMError, match=r"cov\[4\]"):
        write(tmp_path / "a", meta, df, skewed)
    with pytest.raises(OEMError, match="COV_NOT_PSD"):
        write(tmp_path / "a", meta, df, -cov)
    with pytest.raises(OEMError, match="COV_EPOCH"):
        write(tmp_path / "a", meta, df, cov[:5])
    with pytest.raises(OEMError, match="missing or infinite"):
        write(tmp_path / "a", meta, df.assign(x=np.nan))


def test_frame_mark_on_df_must_agree_with_meta(orbit, tmp_path):
    meta, df, cov = orbit
    df.attrs["ref_frame"] = "TEME"
    with pytest.raises(OEMError, match="marked TEME"):
        write_oem_kvn(tmp_path / "oem", meta, df, cov)


def test_reading_a_file_without_covariance_frame_follows_the_standard(orbit, tmp_path):
    meta, df, cov = orbit
    path = tmp_path / "oem"
    write_oem_kvn(path, meta, df, cov)
    path.write_text(path.read_text().replace("COV_REF_FRAME = RTN\n", ""))
    assert read_oem(path).meta["COV_REF_FRAME"] == "EME2000"  # ODM 5.2.5.4: defaults to REF_FRAME


HEAD = "CCSDS_OEM_VERS = 3.0\nCREATION_DATE = 2026-001T00:00:00Z\nORIGINATOR = X\n"
SEGMENT = """META_START
OBJECT_NAME = A
OBJECT_ID = 2026-001A
CENTER_NAME = EARTH
REF_FRAME = TEME
TIME_SYSTEM = {ts}
START_TIME = {a}
STOP_TIME = {b}
META_STOP
{a} 7000.0 0.0 0.0 0.0 7.5 0.0
{b} 6999.0 75.0 0.0 -0.1 7.5 0.0
"""


def test_foreign_file_with_two_segments_and_day_of_year(tmp_path):
    path = tmp_path / "oem"
    first = SEGMENT.format(ts="UTC", a="2026-032T00:00:00", b="2026-02-01T00:00:10.0Z")
    second = SEGMENT.format(ts="UTC", a="2026-02-01T00:01:00", b="2026-02-01T00:01:10")
    path.write_bytes((HEAD + first + second).replace("\n", "\r\n").encode())
    assert validate_oem(path) == []
    with pytest.raises(OEMError, match="2 segments"):
        read_oem(path)
    assert read_oem(path, segment=0).df.t[0] == pd.Timestamp("2026-02-01", tz="UTC")
    assert read_oem(path, segment=1).df.t[1] == pd.Timestamp("2026-02-01T00:01:10", tz="UTC")


@pytest.mark.parametrize(
    "segment",
    [
        SEGMENT.format(ts="GPS", a="2026-02-01T00:00:00", b="2026-02-01T00:00:10"),
        SEGMENT.format(ts="UTC", a="2016-12-31T23:59:50", b="2016-12-31T23:59:60"),
    ],
)
def test_reader_refuses_what_it_cannot_represent(tmp_path, segment):
    path = tmp_path / "oem"
    path.write_text(HEAD + segment)
    assert codes(validate_oem(path)) == {"UNSUPPORTED"}
    with pytest.raises(OEMError, match="UNSUPPORTED"):
        read_oem(path)


@pytest.mark.parametrize("text", ["", "hello", "<oem>", "<ndm/>", HEAD, HEAD + "META_START\n"])
def test_garbage_is_reported_not_raised(tmp_path, text):
    path = tmp_path / "oem"
    path.write_text(text)
    assert validate_oem(path)
    with pytest.raises(OEMError):
        read_oem(path)


@pytest.mark.skipif(not SCHEMA, reason="CCSDS_NDM_SCHEMA is not set")
def test_official_schema(orbit, tmp_path):
    pytest.importorskip("xmlschema")
    path = tmp_path / "oem.xml"
    write_oem_xml(path, *orbit)
    assert validate_oem(path, schema=SCHEMA) == []
    path.write_text(path.read_text().replace('<X units="km">', '<X units="m">', 1))
    assert "SCHEMA" in codes(validate_oem(path, schema=SCHEMA))
