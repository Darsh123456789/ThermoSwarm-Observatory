"""Write, read and validate CCSDS Orbit Ephemeris Messages (OEM), version 3.0.

References (cited below as "ODM" and "XML"):
    ODM  CCSDS 502.0-B-3, Orbit Data Messages, section 5 (OEM), 7 (KVN syntax),
         8.3-8.7, 8.10 and 8.13 (XML form)
    XML  CCSDS 505.0-B-3, XML Specification for Navigation Data Messages, section 4

Structures shared by the writers and the reader:
    df    t (UTC), x, y, z [km], vx, vy, vz [km/s]; optionally ax, ay, az [km/s**2]
    cov   (n, 6, 6) array, state order x y z vx vy vz, units km and km/s; or None
    meta  dict keyed by CCSDS keyword. Helper keys that are not CCSDS keywords:
            COV_REF_FRAME    RTN, TEME, EME2000 or GCRF; one value, or one per matrix.
                             Required whenever cov is given.
            COV_EPOCH        epochs of the matrices, needed only if they are not df.t
            COMMENT_HEADER, COMMENT_META, COMMENT_DATA, COMMENT_COV   str or list of str
          The writers always derive CCSDS_OEM_VERS, START_TIME and STOP_TIME, so values
          for these left in meta by read_oem are ignored. CREATION_DATE defaults to now.

Frames: meta["REF_FRAME"] always names the frame that df is IN. The writers convert to
``ref_frame``, by default EME2000, the observatory's frame for exchanged files. Pass
ref_frame="TEME" for a TEME file.
"""

import importlib.util
import os
import re
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from . import frames as fr

__all__ = ["OEM", "OEMError", "read_oem", "validate_oem", "write_oem_kvn", "write_oem_xml"]

VERSION = "3.0"
# Current schema set. ODM 8.3.3 still prints the 3.0.0 address. Never fetched here.
SCHEMA_LOCATION = (
    "https://sanaregistry.org/r/ndmxml_unqualified/ndmxml-4.0.0-master-4.0.xsd"
)
SCHEMA_ENV = "CCSDS_NDM_SCHEMA"  # path of a locally downloaded NDM/XML master schema

# Keyword tables in their fixed order (ODM 7.4.8). M = mandatory, O = optional or conditional.
HEADER = {  # ODM table 5-2
    "CCSDS_OEM_VERS": "M",
    "CLASSIFICATION": "O",
    "CREATION_DATE": "M",
    "ORIGINATOR": "M",
    "MESSAGE_ID": "O",
}
METADATA = {  # ODM table 5-3
    "OBJECT_NAME": "M",
    "OBJECT_ID": "M",
    "CENTER_NAME": "M",
    "REF_FRAME": "M",
    "REF_FRAME_EPOCH": "O",
    "TIME_SYSTEM": "M",
    "START_TIME": "M",
    "USEABLE_START_TIME": "O",
    "USEABLE_STOP_TIME": "O",
    "STOP_TIME": "M",
    "INTERPOLATION": "O",
    "INTERPOLATION_DEGREE": "O",
}
EPOCH_KEYS = {
    "CREATION_DATE", "REF_FRAME_EPOCH", "START_TIME", "USEABLE_START_TIME",
    "USEABLE_STOP_TIME", "STOP_TIME",
}  # fmt: skip
NORMATIVE_TEXT = ("CENTER_NAME", "REF_FRAME", "TIME_SYSTEM", "INTERPOLATION")
DERIVED = {"CCSDS_OEM_VERS", "START_TIME", "STOP_TIME"}
COMMENT_KEYS = ("COMMENT_HEADER", "COMMENT_META", "COMMENT_DATA", "COMMENT_COV")
FIXED = {"CENTER_NAME": "EARTH", "TIME_SYSTEM": "UTC"}
EXCHANGE_FRAME = "EME2000"
COV_FRAMES = (*fr.INERTIAL, "RTN")
DEFAULT_DEGREE = 7  # Hermite; needs 4 states

# PLACEHOLDER: the observatory is not in the SANA organizations registry, which ODM table
# 5-2 asks for. Replace it once registered; until then every file says so in a comment.
ORIGINATOR_PLACEHOLDER = "THERMOSWARM"
PLACEHOLDER_NOTE = (
    f"ORIGINATOR {ORIGINATOR_PLACEHOLDER} is a placeholder, not a SANA-registered organization"
)

STATE = ["x", "y", "z", "vx", "vy", "vz"]
ACCEL = ["ax", "ay", "az"]
AXES = ["X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT"]
STATE_TAGS = AXES + ["X_DDOT", "Y_DDOT", "Z_DDOT"]  # ODM 5.2.4.1
STATE_UNITS = ["km"] * 3 + ["km/s"] * 3 + ["km/s**2"] * 3
LOWER = [(i, j) for i in range(6) for j in range(i + 1)]  # ODM 5.2.5.4: row by row
COV_TAGS = [f"C{AXES[i]}_{AXES[j]}" for i, j in LOWER]
UPPER_TAGS = {f"C{AXES[j]}_{AXES[i]}": (i, j) for i, j in LOWER if i != j}
COV_UNITS = [("km**2", "km**2/s", "km**2/s**2")[(i > 2) + (j > 2)] for i, j in LOWER]

SYMMETRY_TOL = 1e-9  # on the matrix scaled to unit variances
PSD_TOL = 1e-9  # smallest eigenvalue allowed on the same scaled matrix is -PSD_TOL


class OEMError(ValueError):
    """The input cannot be written as, or the file cannot be read as, an OEM."""


class OEM(NamedTuple):
    """Result of read_oem; unpacks as ``meta, df, cov``."""

    meta: dict[str, Any]
    df: pd.DataFrame
    cov: np.ndarray | None


# ---------------------------------------------------------------- parsed message model


class Problem(NamedTuple):
    code: str
    text: str
    fatal: bool  # True: read_oem cannot return trustworthy data


@dataclass
class Covariance:
    where: str
    epoch: tuple[int, int] | None = None
    frame: str | None = None
    matrix: np.ndarray | None = None


@dataclass
class Segment:
    where: str
    items: list[tuple[str, str]] = field(default_factory=list)
    comments: dict[str, list[str]] = field(
        default_factory=lambda: {k: [] for k in COMMENT_KEYS[1:]}
    )
    epochs: list[tuple[int, int] | None] = field(default_factory=list)
    states: list[list[float]] = field(default_factory=list)
    covs: list[Covariance] = field(default_factory=list)

    @property
    def meta(self) -> dict[str, str]:
        return {k: v for k, v in self.items if v}


class Message:
    """What a parser found, plus every problem met on the way."""

    def __init__(self) -> None:
        self.header: list[tuple[str, str]] = []
        self.header_comments: list[str] = []
        self.segments: list[Segment] = []
        self.problems: list[Problem] = []

    def add(self, code: str, text: str, fatal: bool = False) -> None:
        self.problems.append(Problem(code, text, fatal))

    @property
    def fatal(self) -> list[Problem]:
        return [p for p in self.problems if p.fatal]


# ---------------------------------------------------------------- values

_EPOCH = re.compile(
    r"(\d{4})-(?:(\d\d)-(\d\d)|(\d{3}))T(\d\d):(\d\d):(\d\d)(?:\.(\d{1,16}))?Z?", re.ASCII
)
_FIXED_POINT = re.compile(r"[+-]?\d+(?:\.\d+)?", re.ASCII)
_FLOATING = re.compile(r"[+-]?\d\.\d+(?:[Ee][+-]?\d+)?", re.ASCII)
_DOUBLE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?", re.ASCII)
_ASCII = re.compile(r"[ -~]*")


def _parse_epoch(msg: Message, text: str, where: str) -> tuple[int, int] | None:
    """Return (minutes since 1970, nanoseconds in the minute); ODM 7.5.10.

    Leap seconds (ss = 60) sort correctly in this form.
    """
    m = _EPOCH.fullmatch(text)
    try:
        if not m:
            raise ValueError
        year, month, day, doy, hh, mm, ss = (int(g) if g else None for g in m.groups()[:7])
        if doy is None:
            d = date(year, month, day)
        else:
            d = date(year, 1, 1) + timedelta(days=doy - 1)
        if d.year != year or hh > 23 or mm > 59 or ss > 60:
            raise ValueError
    except (ValueError, OverflowError):
        msg.add("EPOCH_FORMAT", f"{where}: {text!r} is not a CCSDS epoch (ODM 7.5.10)", True)
        return None
    if ss == 60:
        msg.add(
            "UNSUPPORTED",
            f"{where}: leap second {text} is legal (ODM 7.5.10) but pandas cannot hold it",
            True,
        )
    minutes = ((d - date(1970, 1, 1)).days * 24 + hh) * 60 + mm
    return minutes, ss * 10**9 + int(((m[8] or "") + "0" * 9)[:9])


def _timestamps(epochs: list[tuple[int, int]]) -> pd.DatetimeIndex:
    try:
        ns = np.array([m * 60 * 10**9 + n for m, n in epochs], dtype="int64")
    except OverflowError as exc:
        raise OEMError("epoch outside the nanosecond range of pandas (1677-2262)") from exc
    out = pd.DatetimeIndex(ns.view("M8[ns]")).tz_localize("UTC")
    # Same choice as pandas 3: microseconds unless nanoseconds are really present.
    return out if (ns % 1000).any() else out.as_unit("us")


def _format_epochs(values: Any, name: str) -> list[str]:
    try:
        t = pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns")
    except (ValueError, TypeError) as exc:
        raise OEMError(f"{name}: cannot interpret as UTC times: {exc}") from exc
    if t.hasnans:
        raise OEMError(f"{name}: contains missing times")
    text = np.datetime_as_string(t.tz_localize(None).to_numpy(), unit="ns").tolist()
    return text if (t.asi8 % 1000).any() else [s[:-3] for s in text]


def _parse_number(msg: Message, text: str, where: str, kvn: bool) -> float:
    value = float(text) if _DOUBLE.fullmatch(text) else np.nan
    if not np.isfinite(value):
        msg.add("NUMBER_FORMAT", f"{where}: {text!r} is not a finite number", True)
    elif kvn:  # XML numbers are plain xsd:double (ODM 8.13.4)
        if not (_FIXED_POINT.fullmatch(text) or _FLOATING.fullmatch(text)):
            msg.add("NUMBER_FORMAT", f"{where}: {text!r} is not in ODM 7.5.5-7.5.7 notation")
        elif sum(c.isdigit() for c in re.split("[Ee]", text)[0]) > 16:
            msg.add("NUMBER_FORMAT", f"{where}: {text!r} has over 16 digits (ODM 7.5.6-7.5.7)")
    return value


def _check_keywords(
    msg: Message, table: dict[str, str], items: list[tuple[str, str]], where: str, ref: str
) -> None:
    """Mandatory, unknown, repeated and misplaced keywords of one header or metadata block."""
    keys = [k for k, _ in items]
    values = dict(items)
    for key, need in table.items():
        if need == "M" and not values.get(key):
            state = "is empty" if key in values else "is missing"
            msg.add(
                "MISSING_KEYWORD",
                f"{where}: mandatory {key} {state} ({ref})",
                fatal=table is METADATA,
            )
    for key, n in Counter(keys).items():
        if key not in table:
            msg.add("UNKNOWN_KEYWORD", f"{where}: {key} is not allowed here ({ref})")
        elif n > 1:
            msg.add("DUPLICATE_KEYWORD", f"{where}: {key} appears {n} times ({ref})", True)
    known = list(dict.fromkeys(k for k in keys if k in table))
    if known != [k for k in table if k in known]:
        msg.add("KEYWORD_ORDER", f"{where}: keywords are not in the order of {ref} (ODM 7.4.8)")


# ---------------------------------------------------------------- KVN parser

_ASSIGNMENT = re.compile(r"([A-Z][A-Z0-9_]*)\s*=\s*(.*)")


def _parse_kvn(data: bytes) -> Message:
    msg = Message()
    if data.startswith(b"\xef\xbb\xbf"):
        msg.add("KVN_SYNTAX", "file starts with a byte-order mark; only ASCII is allowed (ODM 7.3.4)")
        data = data[3:]
    lines = re.split(r"\r\n|\n\r|\r|\n", data.decode("utf-8", errors="replace"))
    block = "header"  # header, meta, data, cov, after
    seg: Segment | None = None
    rows: list[list[float]] = []

    def numbers(tokens: list[str], where: str) -> list[float]:
        shown = [t for t in tokens if re.fullmatch(r"\[.*\]", t)]
        if shown:
            msg.add("UNITS", f"{where}: units {shown[0]} must not be displayed (ODM 7.7.2)")
        return [_parse_number(msg, t, where, True) for t in tokens if t not in shown]

    def close_matrix() -> None:
        if seg and seg.covs and seg.covs[-1].matrix is None:
            _matrix_from_rows(msg, seg.covs[-1], rows)
        rows.clear()

    for number, raw in enumerate(lines, 1):
        where = f"line {number}"
        if not _ASCII.fullmatch(raw):
            msg.add("KVN_SYNTAX", f"{where}: control or non-ASCII character (ODM 7.3.4)")
        if len(raw) > 254:
            msg.add("KVN_SYNTAX", f"{where}: {len(raw)} characters, limit is 254 (ODM 7.3.2)")
        line = raw.strip()
        if not line:
            continue

        if line == "COMMENT" or line.startswith("COMMENT "):
            text = line[8:]
            if block == "header":
                msg.header_comments.append(text)
                early = [k for k, _ in msg.header] == ["CCSDS_OEM_VERS"]
            elif block == "meta":
                seg.comments["COMMENT_META"].append(text)
                early = not seg.items
            elif block == "data":
                seg.comments["COMMENT_DATA"].append(text)
                early = not seg.states
            else:
                seg.comments["COMMENT_COV"].append(text)
                early = block == "cov" and not seg.covs
            if not early:
                msg.add("COMMENT_PLACEMENT", f"{where}: COMMENT not at the start of a block (ODM 7.8.9)")
        elif line == "META_START":
            if block in ("meta", "cov"):
                msg.add("KVN_SYNTAX", f"{where}: META_START inside an open {block} block", True)
            close_matrix()
            seg = Segment(f"segment {len(msg.segments) + 1}")
            msg.segments.append(seg)
            block = "meta"
        elif line == "META_STOP" and block == "meta":
            block = "data"
        elif line == "COVARIANCE_START" and block == "data":
            block = "cov"
        elif line == "COVARIANCE_STOP" and block == "cov":
            close_matrix()
            block = "after"
        elif m := _ASSIGNMENT.fullmatch(line):
            key, value = m[1], m[2]
            if block == "header":
                msg.header.append((key, value))
                if len(msg.header) == 1 and key != "CCSDS_OEM_VERS":
                    msg.add("KVN_SYNTAX", f"{where}: first line must be CCSDS_OEM_VERS (ODM 7.3.6)")
            elif block == "meta":
                seg.items.append((key, value))
            elif block == "cov" and key == "EPOCH":
                close_matrix()
                name = f"covariance {len(seg.covs) + 1} ({where})"
                seg.covs.append(Covariance(name, _parse_epoch(msg, value, where)))
            elif block == "cov" and key == "COV_REF_FRAME" and seg.covs and not rows:
                seg.covs[-1].frame = value or None
            else:
                msg.add("KVN_SYNTAX", f"{where}: unexpected {key} in the {block} block", True)
        elif block == "data":
            epoch, *tokens = line.split()
            values = numbers(tokens, where)
            if len(values) not in (6, 9):
                msg.add(
                    "STATE_LAYOUT",
                    f"{where}: {len(values)} values after the epoch, expected 6 or 9 (ODM 5.2.4)",
                    True,
                )
                continue
            seg.epochs.append(_parse_epoch(msg, epoch, where))
            seg.states.append(values + [np.nan] * (9 - len(values)))
        elif block == "cov" and seg.covs:
            rows.append(numbers(line.split(), where))
        else:
            msg.add("KVN_SYNTAX", f"{where}: unexpected {line[:40]!r} in the {block} block", True)

    if block in ("meta", "cov"):
        stop = {"meta": "META_STOP", "cov": "COVARIANCE_STOP"}[block]
        msg.add("KVN_SYNTAX", f"end of file: {stop} is missing (ODM 5.2.3.3, 5.2.5.2)", True)
        close_matrix()
    return msg


def _matrix_from_rows(msg: Message, cov: Covariance, rows: list[list[float]]) -> None:
    sizes = [len(r) for r in rows]
    if sizes == [6] * 6:  # not legal, but common enough to diagnose properly
        cov.matrix = np.array(rows)
        _check_symmetry(msg, cov.matrix, cov.where)
    if sizes != [1, 2, 3, 4, 5, 6]:
        msg.add(
            "COV_LAYOUT",
            f"{cov.where}: rows have {sizes} values, expected lower-triangular "
            "[1, 2, 3, 4, 5, 6] (ODM 5.2.5.4)",
            True,
        )
        return
    cov.matrix = _fill_symmetric([v for row in rows for v in row])


def _fill_symmetric(lower: list[float]) -> np.ndarray:
    out = np.empty((6, 6))
    for (i, j), value in zip(LOWER, lower, strict=True):
        out[i, j] = out[j, i] = value
    return out


# ---------------------------------------------------------------- XML parser


def _local(tag: Any) -> str:
    return tag.rpartition("}")[2] if isinstance(tag, str) else ""


def _text(el: ET.Element) -> str:
    return (el.text or "").strip()


def _parse_xml(data: bytes) -> Message:
    msg = Message()
    if not data.startswith(b'<?xml version="1.0" encoding="UTF-8"?>'):
        msg.add("XML_STRUCTURE", "first line is not the required XML declaration (ODM 8.2)")
    if b"<!DOCTYPE" in data:  # never needed in an NDM; refuses entity tricks
        msg.add("XML_STRUCTURE", "document type declarations are not accepted", True)
        return msg
    try:
        root = ET.fromstring(data)
    except (ET.ParseError, ValueError, LookupError) as exc:
        msg.add("XML_STRUCTURE", f"not well-formed XML: {exc}", True)
        return msg
    if _local(root.tag) != "oem":
        msg.add("XML_STRUCTURE", f"root element is <{_local(root.tag)}>, expected <oem> (ODM 8.10.1)", True)
        return msg
    if b'"http://www.w3.org/2001/XMLSchema-instance"' not in data:
        msg.add("XML_STRUCTURE", "root lacks the xmlns:xsi declaration (ODM 8.3.3)")
    if root.get("id") != "CCSDS_OEM_VERS":
        msg.add("XML_STRUCTURE", 'root attribute id must be "CCSDS_OEM_VERS" (ODM 8.10.3)')

    msg.header = [("CCSDS_OEM_VERS", root.get("version", ""))]
    parts = {_local(el.tag): el for el in root}
    if [_local(el.tag) for el in root] != ["header", "body"]:
        msg.add("XML_STRUCTURE", "<oem> must contain <header> then <body> (ODM 8.4, 8.5)", True)
    if "header" in parts:
        _take_block(msg, parts["header"], msg.header, msg.header_comments, "header")
    for n, el in enumerate(parts.get("body", ()), 1):
        seg = Segment(f"segment {n}")
        if [_local(el.tag)] + [_local(c.tag) for c in el] != ["segment", "metadata", "data"]:
            msg.add("XML_STRUCTURE", f"{seg.where}: expected <segment> with <metadata>, <data> (ODM 8.10.7)", True)
            continue
        msg.segments.append(seg)
        _take_block(msg, el[0], seg.items, seg.comments["COMMENT_META"], f"{seg.where} metadata")
        stage = 0  # COMMENT*, stateVector+, covarianceMatrix*
        for child in el[1]:
            tag = _local(child.tag)
            rank = {"COMMENT": 0, "stateVector": 1, "covarianceMatrix": 2}.get(tag, -1)
            if rank < stage:
                msg.add("XML_STRUCTURE", f"{seg.where}: <{tag}> misplaced in <data> (ODM 5.2, 8.10)", True)
            stage = max(stage, rank)
            if tag == "COMMENT":
                seg.comments["COMMENT_DATA"].append(_text(child))
            elif tag == "stateVector":
                _take_state(msg, seg, child)
            elif tag == "covarianceMatrix":
                _take_covariance(msg, seg, child)
    return msg


def _take_block(
    msg: Message, el: ET.Element, items: list[tuple[str, str]], comments: list[str], where: str
) -> None:
    seen = False
    for child in el:
        if _local(child.tag) == "COMMENT":
            comments.append(_text(child))
            if seen:
                msg.add("COMMENT_PLACEMENT", f"{where}: COMMENT not at the start of the block (ODM 7.8.9)")
        else:
            seen = True
            items.append((_local(child.tag), _text(child)))


def _take_number(msg: Message, el: ET.Element, unit: str, where: str) -> float:
    shown = el.get("units")
    if shown is not None and shown != unit:
        msg.add("UNITS", f"{where}: {_local(el.tag)} has units={shown!r}, must be {unit!r} (ODM 7.7.2, 8.10.11)", True)
    return _parse_number(msg, _text(el), f"{where} {_local(el.tag)}", False)


def _take_state(msg: Message, seg: Segment, el: ET.Element) -> None:
    where = f"{seg.where} state {len(seg.states) + 1}"
    tags = [_local(c.tag) for c in el]
    if tags not in (["EPOCH", *STATE_TAGS[:6]], ["EPOCH", *STATE_TAGS]):
        msg.add("STATE_LAYOUT", f"{where}: elements {tags} do not follow ODM 5.2.4.1", True)
        return
    seg.epochs.append(_parse_epoch(msg, _text(el[0]), where))
    values = [_take_number(msg, c, u, where) for c, u in zip(el[1:], STATE_UNITS)]
    seg.states.append(values + [np.nan] * (9 - len(values)))


def _take_covariance(msg: Message, seg: Segment, el: ET.Element) -> None:
    cov = Covariance(f"{seg.where} covariance {len(seg.covs) + 1}")
    seg.covs.append(cov)
    seg.comments["COMMENT_COV"] += [_text(c) for c in el if _local(c.tag) == "COMMENT"]
    kids = {_local(c.tag): c for c in el}
    tags = [_local(c.tag) for c in el if _local(c.tag) != "COMMENT"]
    if "EPOCH" in kids:
        cov.epoch = _parse_epoch(msg, _text(kids["EPOCH"]), cov.where)
    if "COV_REF_FRAME" in kids:
        cov.frame = _text(kids["COV_REF_FRAME"]) or None
    if all(t in kids for t in COV_TAGS):
        lower = [_take_number(msg, kids[t], u, cov.where) for t, u in zip(COV_TAGS, COV_UNITS)]
        cov.matrix = _fill_symmetric(lower)
        full = cov.matrix.copy()
        for tag, (i, j) in UPPER_TAGS.items():
            if tag in kids:
                full[j, i] = _parse_number(msg, _text(kids[tag]), f"{cov.where} {tag}", False)
        _check_symmetry(msg, full, cov.where)
    frame = ["COV_REF_FRAME"] if "COV_REF_FRAME" in kids else []
    if tags != ["EPOCH", *frame, *COV_TAGS]:
        extra = sorted(set(tags) - {"EPOCH", "COV_REF_FRAME", *COV_TAGS})
        missing = [t for t in ["EPOCH", *COV_TAGS] if t not in kids]
        msg.add(
            "COV_LAYOUT",
            f"{cov.where}: missing {missing}, not allowed {extra}, or wrong order (ODM 5.2.5.4, 8.10.23)",
            True,
        )


# ---------------------------------------------------------------- semantic checks


def _scaled(matrix: np.ndarray) -> np.ndarray:
    """Scale to unit variances so km**2 and km**2/s**2 terms are comparable."""
    sigma = np.sqrt(np.abs(np.diag(matrix)))
    sigma[sigma == 0] = 1.0
    return matrix / sigma[:, None] / sigma


def _check_symmetry(msg: Message, matrix: np.ndarray, where: str) -> None:
    gap = np.abs(_scaled(matrix) - _scaled(matrix).T)
    if gap.max() > SYMMETRY_TOL:
        i, j = np.unravel_index(gap.argmax(), gap.shape)
        msg.add("COV_SYMMETRY", f"{where}: C[{i + 1},{j + 1}] differs from C[{j + 1},{i + 1}]", True)


def _psd_failure(matrix: np.ndarray) -> str | None:
    if (np.diag(matrix) < 0).any():
        return "negative variance on the diagonal"
    lowest = np.linalg.eigvalsh(_scaled(matrix))[0]
    if lowest < -PSD_TOL:
        return f"smallest eigenvalue of the correlation matrix is {lowest:.3g}"
    return None


def _check(msg: Message) -> None:
    """Checks shared by both encodings, run on the parsed message."""
    _check_keywords(msg, HEADER, msg.header, "header", "ODM table 5-2")
    header = dict(msg.header)
    if header.get("CCSDS_OEM_VERS") not in (None, "", VERSION):
        msg.add("VERSION", f"header: version is {header['CCSDS_OEM_VERS']}, expected {VERSION} (ODM 7.9.1)")
    if header.get("CREATION_DATE"):
        _parse_epoch(msg, header["CREATION_DATE"], "header CREATION_DATE")
    if not msg.segments and not msg.fatal:
        msg.add("MISSING_KEYWORD", "no metadata block: META_START / <segment> (ODM 5.2.3.3)", True)

    spans = []
    for seg in msg.segments:
        spans.append(_check_segment(msg, seg))
    for a, b in zip(msg.segments, msg.segments[1:]):
        for key, ref in (("OBJECT_NAME", "5.1.3"), ("OBJECT_ID", "5.1.3"), ("TIME_SYSTEM", "5.2.4.5")):
            if a.meta.get(key) != b.meta.get(key):
                msg.add("SEGMENTS", f"{b.where}: {key} differs from {a.where} (ODM {ref})")
    for (a, sa), (b, sb) in zip(zip(msg.segments, spans), list(zip(msg.segments, spans))[1:]):
        if None not in (*sa, *sb) and max(sa[0], sb[0]) < min(sa[1], sb[1]):
            msg.add("SEGMENTS", f"{b.where}: useable span overlaps {a.where} (ODM 5.2.4.4)")


def _check_segment(msg: Message, seg: Segment) -> tuple[Any, Any]:
    where, meta = seg.where, seg.meta
    _check_keywords(msg, METADATA, seg.items, f"{where} metadata", "ODM table 5-3")
    for key in NORMATIVE_TEXT:
        value = meta.get(key, "")
        if value not in (value.upper(), value.lower()):
            msg.add("VALUE_CASE", f"{where}: {key} = {value} mixes upper and lower case (ODM 7.5.3)")
    if meta.get("TIME_SYSTEM", "UTC").upper() != "UTC":
        msg.add(
            "UNSUPPORTED",
            f"{where}: TIME_SYSTEM {meta['TIME_SYSTEM']} is not a standards error, "
            "but this module only handles UTC",
            True,
        )
    times = {
        k: _parse_epoch(msg, meta[k], f"{where} {k}") for k in METADATA if k in EPOCH_KEYS and k in meta
    }
    span = times.get("USEABLE_START_TIME"), times.get("USEABLE_STOP_TIME")
    _check_interpolation(msg, seg)
    if not seg.states:
        msg.add("STATE_LAYOUT", f"{where}: no ephemeris data lines (ODM 5.2.1.2)", True)
        return span

    epochs = [e for e in seg.epochs if e is not None]
    for n, (a, b) in enumerate(zip(epochs, epochs[1:]), 2):
        if b <= a:
            what = "repeats" if a == b else "is earlier than"
            msg.add("TIME_ORDER", f"{where}: epoch of state {n} {what} the previous one (ODM 5.2.4)")

    # The total span covers ephemeris and covariance; the useable span only ephemeris.
    everything = epochs + [c.epoch for c in seg.covs if c.epoch is not None]
    if everything:
        for key, actual in (("START_TIME", min(everything)), ("STOP_TIME", max(everything))):
            if times.get(key) not in (None, actual):
                msg.add(
                    "TIME_SPAN",
                    f"{where}: {key} {meta[key]} is not the {'first' if key == 'START_TIME' else 'last'} "
                    "epoch of the ephemeris and covariance data (ODM table 5-3)",
                )
        for key in ("USEABLE_START_TIME", "USEABLE_STOP_TIME"):
            if times.get(key) and epochs and not min(epochs) <= times[key] <= max(epochs):
                msg.add("USEABLE_SPAN", f"{where}: {key} {meta[key]} is outside the ephemeris data (ODM table 5-3)")
        if None not in span and span[0] > span[1]:
            msg.add("USEABLE_SPAN", f"{where}: USEABLE_START_TIME is after USEABLE_STOP_TIME")

    previous = None
    for cov in seg.covs:
        if cov.epoch is None:
            msg.add("COV_LAYOUT", f"{cov.where}: EPOCH is missing or invalid (ODM 5.2.5.3)", True)
        frame = cov.frame or meta.get("REF_FRAME")
        if cov.frame and cov.frame not in (cov.frame.upper(), cov.frame.lower()):
            msg.add("VALUE_CASE", f"{cov.where}: COV_REF_FRAME mixes upper and lower case (ODM 7.5.3)")
        if previous and cov.epoch and (
            cov.epoch < previous[0] or (cov.epoch, frame) == previous
        ):
            msg.add("TIME_ORDER", f"{cov.where}: not in increasing time order (ODM 5.2.5.7)")
        if cov.epoch:
            previous = (cov.epoch, frame)
        if cov.matrix is not None and np.isfinite(cov.matrix).all():
            if reason := _psd_failure(cov.matrix):
                msg.add("COV_NOT_PSD", f"{cov.where}: not positive semi-definite: {reason}")
    _check_plausible_units(msg, seg)
    return span


def _check_interpolation(msg: Message, seg: Segment) -> None:
    method, degree = seg.meta.get("INTERPOLATION"), seg.meta.get("INTERPOLATION_DEGREE")
    if method and not degree:
        msg.add(
            "MISSING_KEYWORD",
            f"{seg.where} metadata: INTERPOLATION_DEGREE is mandatory with INTERPOLATION (ODM table 5-3)",
        )
    if not degree:
        return
    if not re.fullmatch(r"\+?0*[1-9]\d{0,8}", degree, re.ASCII):
        msg.add("INTERPOLATION", f"{seg.where}: INTERPOLATION_DEGREE {degree!r} is not a positive integer", True)
        return
    d = int(degree)
    # Hermite uses position and velocity, so each node gives two conditions.
    need = {"HERMITE": (d + 2) // 2, "LAGRANGE": d + 1, "LINEAR": 2}.get((method or "").upper(), 0)
    if len(seg.states) < need:
        msg.add(
            "INTERPOLATION",
            f"{seg.where}: {method} degree {d} needs {need} states, found {len(seg.states)} (ODM 5.2.4.7)",
        )


def _check_plausible_units(msg: Message, seg: Segment) -> None:
    """KVN shows no units, so look for values that cannot be km and km/s."""
    s = np.array(seg.states)[:, :6]
    if not np.isfinite(s).all() or None in seg.epochs:
        return
    r, speed = np.linalg.norm(s[:, :3], axis=1), np.linalg.norm(s[:, 3:], axis=1)
    if seg.meta.get("CENTER_NAME", "").upper() == "EARTH":
        if r.min() < 6000:
            msg.add("UNITS", f"{seg.where}: geocentric distance {r.min():.6g} km is inside the Earth; positions in km?")
        if speed.max() > 100:
            msg.add("UNITS", f"{seg.where}: speed {speed.max():.6g} km/s is not plausible; velocities in km/s?")
    t = np.array([m * 60 + n * 1e-9 for m, n in seg.epochs])
    path = (speed[1:] + speed[:-1]) / 2 * np.diff(t)
    if len(path) and (path > 0).all():
        ratio = np.linalg.norm(np.diff(s[:, :3], axis=0), axis=1) / path
        if np.median(ratio) > 30 or ratio.max() < 1 / 30:
            msg.add(
                "UNITS",
                f"{seg.where}: position steps are {np.median(ratio):.3g} times velocity x time; "
                "positions in km and velocities in km/s?",
            )


# ---------------------------------------------------------------- public: read and validate


def _load(data: bytes) -> Message:
    is_xml = data.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"<")
    msg = _parse_xml(data) if is_xml else _parse_kvn(data)
    _check(msg)
    return msg


def _describe(problems: list[Problem], per_code: int = 5) -> list[str]:
    """Format problems, keeping the first few of each code so one mistake cannot flood."""
    out, seen = [], Counter()
    for p in problems:
        seen[p.code] += 1
        if seen[p.code] <= per_code:
            out.append(f"{p.code}: {p.text}")
    out += [f"{c}: ... and {n - per_code} more" for c, n in seen.items() if n > per_code]
    return out


def read_oem(path: str | os.PathLike, segment: int | None = None) -> OEM:
    """Read a KVN or XML OEM and return ``(meta, df, cov)``.

    Raises OEMError if the content cannot be interpreted safely. Other departures from
    the standard give a warning; validate_oem lists them. A file with several segments
    needs ``segment`` (0-based), because interpolating across a segment boundary is
    forbidden (ODM 5.2.4.6) and joining the segments would hide it.
    """
    msg = _load(Path(path).read_bytes())
    if msg.fatal:
        raise OEMError(f"{path}: " + "; ".join(_describe(msg.fatal)))
    if msg.problems:
        found = _describe(msg.problems)
        warnings.warn(f"{path}: {len(msg.problems)} problem(s), first: {found[0]}", stacklevel=2)
    if segment is None:
        if len(msg.segments) > 1:
            raise OEMError(f"{path}: has {len(msg.segments)} segments; pass segment=0, 1, ...")
        segment = 0
    if not 0 <= segment < len(msg.segments):
        raise OEMError(f"{path}: no segment {segment}; the file has {len(msg.segments)}")
    seg = msg.segments[segment]

    meta: dict[str, Any] = {}
    for key, text in [*msg.header, *seg.items]:
        if not text:
            continue
        if key in EPOCH_KEYS:
            meta[key] = _timestamps([_parse_epoch(msg, text, key)])[0]
        elif key == "INTERPOLATION_DEGREE":
            meta[key] = int(text)
        else:
            meta[key] = text
    for key, lines in {"COMMENT_HEADER": msg.header_comments, **seg.comments}.items():
        if lines:
            meta[key] = lines

    t = _timestamps(seg.epochs)
    values = np.array(seg.states)
    df = pd.DataFrame(values[:, :6], columns=STATE)
    df.insert(0, "t", t)
    if not np.isnan(values[:, 6:]).all():
        df[ACCEL] = values[:, 6:]

    if not seg.covs:
        return OEM(meta, df, None)
    frames = [c.frame or meta["REF_FRAME"] for c in seg.covs]  # ODM 5.2.5.4
    meta["COV_REF_FRAME"] = frames[0] if len(set(frames)) == 1 else frames
    cov_t = _timestamps([c.epoch for c in seg.covs])
    if not cov_t.equals(t):
        meta["COV_EPOCH"] = cov_t
    return OEM(meta, df, np.array([c.matrix for c in seg.covs]))


def validate_oem(path: str | os.PathLike, schema: str | os.PathLike | None = None) -> list[str]:
    """Return the problems found in a KVN or XML OEM, as "CODE: text"; [] if none.

    XML files are also checked against the official NDM/XML schema when ``xmlschema`` is
    installed and ``schema`` (or the environment variable CCSDS_NDM_SCHEMA) names the
    local master schema, e.g. ``ndmxml-4.0.0-master-4.0.xsd``. If only one of the two is
    there, a warning says that the schema check was skipped.
    """
    data = Path(path).read_bytes()
    msg = _load(data)
    if data.lstrip().startswith(b"<"):
        _check_schema(msg, data, schema or os.environ.get(SCHEMA_ENV))
    return _describe(msg.problems)


def _check_schema(msg: Message, data: bytes, schema: str | os.PathLike | None) -> None:
    installed = importlib.util.find_spec("xmlschema") is not None
    if not (installed and schema):
        if installed or schema:
            lacking = f"{SCHEMA_ENV} or schema= is not set" if installed else "xmlschema is not installed"
            warnings.warn(f"NDM/XML schema check skipped: {lacking}", stacklevel=3)
        return
    if any(p.code == "XML_STRUCTURE" and "well-formed" in p.text for p in msg.problems):
        return
    for error in _schema(str(Path(schema).resolve())).iter_errors(data):
        msg.add("SCHEMA", f"{error.path}: {error.reason}")


@lru_cache(maxsize=2)
def _schema(path: str) -> Any:
    import xmlschema

    return xmlschema.XMLSchema(path, allow="local")  # never go to the network


# ---------------------------------------------------------------- public: write


def write_oem_kvn(
    path: str | os.PathLike,
    meta: Mapping[str, Any],
    df: pd.DataFrame,
    cov: np.ndarray | None = None,
    *,
    ref_frame: str = EXCHANGE_FRAME,
) -> None:
    """Write one ephemeris as OEM 3.0 in KVN (ODM sections 5 and 7), in ``ref_frame``."""
    p = _prepare(meta, df, cov, ref_frame)

    def num(row: Any) -> str:  # 16 significant digits, the KVN maximum (ODM 7.5.7)
        return " ".join(f"{v: .15E}" for v in row)

    def block(items: dict[str, str], comments: list[str]) -> list[str]:
        return [f"COMMENT {c}" for c in comments] + [f"{k} = {v}" for k, v in items.items()]

    out = [f"CCSDS_OEM_VERS = {VERSION}", *block(p.header, p.comments["COMMENT_HEADER"]), ""]
    out += ["META_START", *block(p.metadata, p.comments["COMMENT_META"]), "META_STOP", ""]
    out += block({}, p.comments["COMMENT_DATA"])
    out += [f"{t} {num(row)}" for t, row in zip(p.epochs, p.states)]
    if p.cov is not None:
        out += ["", "COVARIANCE_START", *block({}, p.comments["COMMENT_COV"])]
        for t, frame, matrix in zip(p.cov_epochs, p.cov_frames, p.cov):
            out += [f"EPOCH = {t}", f"COV_REF_FRAME = {frame}"]
            out += [num(matrix[i, : i + 1]) for i in range(6)]
        out.append("COVARIANCE_STOP")
    _save(path, "\n".join(out) + "\n")


def write_oem_xml(
    path: str | os.PathLike,
    meta: Mapping[str, Any],
    df: pd.DataFrame,
    cov: np.ndarray | None = None,
    *,
    ref_frame: str = EXCHANGE_FRAME,
) -> None:
    """Write one ephemeris as OEM 3.0 in NDM/XML (ODM section 8, XML section 4), in ``ref_frame``."""
    p = _prepare(meta, df, cov, ref_frame)

    def put(parent: ET.Element, tag: str, text: str = "", **attributes: str) -> ET.Element:
        el = ET.SubElement(parent, tag, attributes)
        el.text = text or None
        return el

    def block(parent: ET.Element, tag: str, items: dict[str, str], comments: list[str]) -> ET.Element:
        el = put(parent, tag)
        for c in comments:
            put(el, "COMMENT", c)
        for k, v in items.items():
            put(el, k, v)
        return el

    root = ET.Element(
        "oem",
        {  # order as in ODM 8.3.3-8.3.6 and XML 4.3.3-4.3.6; id and version come last
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xmlns:ndm": "urn:ccsds:schema:ndmxml",
            "xsi:noNamespaceSchemaLocation": SCHEMA_LOCATION,
            "id": "CCSDS_OEM_VERS",
            "version": VERSION,
        },
    )
    block(root, "header", p.header, p.comments["COMMENT_HEADER"])
    segment = put(put(root, "body"), "segment")
    block(segment, "metadata", p.metadata, p.comments["COMMENT_META"])
    data = block(segment, "data", {}, p.comments["COMMENT_DATA"])
    for t, row in zip(p.epochs, p.states.tolist()):
        el = block(data, "stateVector", {"EPOCH": t}, [])
        for tag, unit, v in zip(STATE_TAGS, STATE_UNITS, row):  # 6 or 9 values
            put(el, tag, repr(v), units=unit)
    if p.cov is not None:
        comments = p.comments["COMMENT_COV"]
        for t, frame, matrix in zip(p.cov_epochs, p.cov_frames, p.cov.tolist()):
            el = block(data, "covarianceMatrix", {"EPOCH": t, "COV_REF_FRAME": frame}, comments)
            comments = []
            for tag, unit, (i, j) in zip(COV_TAGS, COV_UNITS, LOWER):
                put(el, tag, repr(matrix[i][j]), units=unit)
    ET.indent(root)
    # ODM 8.2 fixes the declaration to the letter, so it is not left to ElementTree.
    text = ET.tostring(root, encoding="unicode")
    _save(path, f'<?xml version="1.0" encoding="UTF-8"?>\n{text}\n')


@dataclass
class _Prepared:
    header: dict[str, str]
    metadata: dict[str, str]
    comments: dict[str, list[str]]
    epochs: list[str]
    states: np.ndarray
    cov: np.ndarray | None
    cov_epochs: list[str]
    cov_frames: list[str]


def _clean(name: str, value: Any) -> str:
    text = str(value)
    if not text.strip() or not _ASCII.fullmatch(text):
        raise OEMError(f"{name}: {text!r} must be non-empty printable ASCII (ODM 7.3.4, 7.5.1)")
    return text.strip()


def _prepare(
    meta: Mapping[str, Any], df: pd.DataFrame, cov: np.ndarray | None, ref_frame: str
) -> _Prepared:
    meta = {k: v for k, v in meta.items() if v is not None}
    meta.setdefault("ORIGINATOR", ORIGINATOR_PLACEHOLDER)
    known = {*HEADER, *METADATA, *COMMENT_KEYS, "COV_REF_FRAME", "COV_EPOCH"}
    if unknown := sorted(set(meta) - known):
        raise OEMError(f"unknown meta keys {unknown}")
    if missing := [k for k in ("OBJECT_NAME", "OBJECT_ID", "REF_FRAME", *FIXED) if k not in meta]:
        raise OEMError(f"meta lacks {missing}")
    for key, value in FIXED.items():
        if meta[key] != value:
            raise OEMError(f"{key} must be {value} for this writer, got {meta[key]!r}")
    for name in (meta["REF_FRAME"], ref_frame):
        if name not in fr.INERTIAL:
            raise OEMError(f"REF_FRAME must be one of {fr.INERTIAL}, got {name!r}")
    if df.attrs.get("ref_frame", meta["REF_FRAME"]) != meta["REF_FRAME"]:
        raise OEMError(f"df is marked {df.attrs['ref_frame']} but meta says {meta['REF_FRAME']}")
    if not re.fullmatch(r"\d{4}-\d{3}[A-Z]{1,3}|UNKNOWN", str(meta["OBJECT_ID"]), re.ASCII):
        raise OEMError(
            f"OBJECT_ID {meta['OBJECT_ID']!r} is not an international designator such as "
            "1998-067A, nor UNKNOWN (ODM table 5-3)"
        )
    if "INTERPOLATION" not in meta and "INTERPOLATION_DEGREE" not in meta and len(df) >= 4:
        meta["INTERPOLATION"] = "HERMITE"
    if meta.get("INTERPOLATION") == "HERMITE":
        meta.setdefault("INTERPOLATION_DEGREE", DEFAULT_DEGREE)
    if ("INTERPOLATION" in meta) != ("INTERPOLATION_DEGREE" in meta):
        raise OEMError("give INTERPOLATION and INTERPOLATION_DEGREE together (ODM table 5-3)")

    if lacking := [c for c in ["t", *STATE] if c not in df.columns]:
        raise OEMError(f"df lacks columns {lacking}")
    accel = [c for c in ACCEL if c in df.columns]
    if accel not in ([], ACCEL):
        raise OEMError(f"df needs all of {ACCEL} or none, found {accel}")
    if df.empty:
        raise OEMError("df has no rows")
    states = df[STATE + accel].to_numpy(dtype=float)
    if not np.isfinite(states).all():
        raise OEMError("df has missing or infinite state values")
    epochs = _format_epochs(df["t"], "df.t")

    cov_epochs: list[str] = []
    cov_frames: list[str] = []
    if cov is not None:
        cov, cov_epochs, cov_frames = _prepare_cov(meta, cov, epochs)

    source, teme_epoch = meta["REF_FRAME"], None
    if source == "TEME" and ref_frame != "TEME":  # REF_FRAME_EPOCH makes it "TEME of epoch"
        teme_epoch = meta.pop("REF_FRAME_EPOCH", None)
    if source != ref_frame:
        states = fr.convert_states(states, source, ref_frame, epochs, teme_epoch)
        meta["REF_FRAME"] = ref_frame
    for i, frame in enumerate(cov_frames):
        if frame not in ("RTN", ref_frame):
            cov[i] = fr.convert_covariance(
                cov[i : i + 1], frame, ref_frame, cov_epochs[i : i + 1], teme_epoch=teme_epoch
            )[0]
            cov_frames[i] = ref_frame

    # All strings share one fixed-width layout per column, so text order is time order.
    span = epochs + [e.ljust(len(epochs[0]), "0") for e in cov_epochs]
    meta |= {"START_TIME": min(span), "STOP_TIME": max(span)}
    meta.setdefault("CREATION_DATE", pd.Timestamp.now("UTC").floor("s"))

    def fill(table: dict[str, str]) -> dict[str, str]:
        out = {}
        for key in table:
            if key not in meta or key == "CCSDS_OEM_VERS":
                continue
            if key in EPOCH_KEYS and key not in DERIVED:
                out[key] = _format_epochs([meta[key]], key)[0]
            else:
                out[key] = _clean(key, meta[key])
        return out

    comments = {}
    for key in COMMENT_KEYS:
        lines = meta.get(key, [])
        comments[key] = [_clean(key, c) for c in ([lines] if isinstance(lines, str) else lines)]
    if meta["ORIGINATOR"] == ORIGINATOR_PLACEHOLDER and PLACEHOLDER_NOTE not in comments["COMMENT_HEADER"]:
        comments["COMMENT_HEADER"].insert(0, PLACEHOLDER_NOTE)
    return _Prepared(fill(HEADER), fill(METADATA), comments, epochs, states, cov, cov_epochs, cov_frames)


def _prepare_cov(
    meta: dict[str, Any], cov: np.ndarray, epochs: list[str]
) -> tuple[np.ndarray, list[str], list[str]]:
    cov = np.asarray(cov, dtype=float)
    n = len(cov) if cov.ndim else 0
    if cov.shape != (n, 6, 6) or n == 0:
        raise OEMError(f"cov must have shape (n, 6, 6), got {cov.shape}")
    if not np.isfinite(cov).all():
        raise OEMError("cov has missing or infinite values")
    if "COV_EPOCH" in meta:
        cov_epochs = _format_epochs(meta["COV_EPOCH"], "COV_EPOCH")
    else:
        cov_epochs = epochs
    if len(cov_epochs) != n:
        raise OEMError(f"{n} matrices but {len(cov_epochs)} epochs; set meta['COV_EPOCH']")

    if "COV_REF_FRAME" not in meta:
        raise OEMError(f"cov given without COV_REF_FRAME; say which of {COV_FRAMES} it is in")
    frame = meta["COV_REF_FRAME"]
    frames = [frame] * n if isinstance(frame, str) else list(frame)
    if len(frames) != n or not set(frames) <= set(COV_FRAMES):
        raise OEMError(f"COV_REF_FRAME must be one of {COV_FRAMES}, one value or one per matrix")

    # Only the lower triangle is written, so an asymmetric input would be altered silently.
    check = Message()
    for i, matrix in enumerate(cov):
        _check_symmetry(check, matrix, f"cov[{i}]")
    if check.problems:
        raise OEMError("; ".join(_describe(check.problems)))
    return (cov + cov.transpose(0, 2, 1)) / 2, cov_epochs, frames


def _save(path: str | os.PathLike, text: str) -> None:
    """Validate the exact bytes, then replace the file in one step."""
    data = text.encode("ascii")
    problems = _load(data).problems
    if errors := [p for p in problems if p.code != "UNITS"]:
        raise OEMError("refusing to write an invalid OEM: " + "; ".join(_describe(errors)))
    for line in _describe(problems):  # plausibility only: suspicious, not forbidden
        warnings.warn(line, stacklevel=3)
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
