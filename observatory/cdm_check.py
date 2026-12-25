"""Check a KVN Conjunction Data Message against CCSDS 508.0-B-1.

    from observatory.cdm_check import validate_cdm
    problems = validate_cdm("docs/cdm/TSO_....cdm")      # [] if none were found

Checked: obligatory keywords, unknown, repeated and misplaced keywords, units, number, time and
text formats, normative values, the 6x6 (up to 9x9) covariance with its order and positive
semi-definiteness, and whether the message agrees with itself: miss distance, relative speed and
RTN components against the two state vectors, and the states against TCA.

Not checked, because the file cannot show it: whether ORIGINATOR and CATALOG_NAME are in the SANA
registries, whether MESSAGE_ID is unique, and whether TCA itself was shortened after the states
were computed. XML messages are not supported.
"""

import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .ccsds_oem import Message, _describe, _scaled
from .jsc_ephem import FormatError, _parse_epoch


class Key(NamedTuple):
    block: str
    kind: str            # text, id, num, int, time or enum
    needed: bool
    unit: str | None


COV = ["R", "T", "N", "RDOT", "TDOT", "NDOT", "DRG", "SRP", "THR"]


def _cov_unit(row, col):
    if row < 6:
        return ("m**2", "m**2/s", "m**2/s**2")[(row > 2) + (col > 2)]
    if row < 8:                                                        # DRG and SRP: m**2/kg each
        return ("m**3/kg", "m**3/(kg*s)", "m**4/kg**2")[(col > 2) + (col > 5)]
    return ("m**2/s**2", "m**2/s**3", "m**3/(kg*s**2)", "m**2/s**4")[(col > 2) + (col > 5) + (col > 7)]


def _table(text):
    """'KEYWORD kind [*] [unit]' lines, * = obligatory; '# name' starts a block."""
    out, block = {}, ""
    for line in text.strip().splitlines():
        word = line.split()
        if word[0] == "#":
            block = word[1]
            continue
        unit = [w for w in word[2:] if w != "*"]
        out[word[0]] = Key(block, word[1], "*" in word, unit[0] if unit else None)
    return out


TOP = _table("""
# header
CCSDS_CDM_VERS text *
CREATION_DATE time *
ORIGINATOR id *
MESSAGE_FOR text
MESSAGE_ID id *
# relative
TCA time *
MISS_DISTANCE num * m
RELATIVE_SPEED num m/s
RELATIVE_POSITION_R num m
RELATIVE_POSITION_T num m
RELATIVE_POSITION_N num m
RELATIVE_VELOCITY_R num m/s
RELATIVE_VELOCITY_T num m/s
RELATIVE_VELOCITY_N num m/s
START_SCREEN_PERIOD time
STOP_SCREEN_PERIOD time
SCREEN_VOLUME_FRAME enum
SCREEN_VOLUME_SHAPE enum
SCREEN_VOLUME_X num m
SCREEN_VOLUME_Y num m
SCREEN_VOLUME_Z num m
SCREEN_ENTRY_TIME time
SCREEN_EXIT_TIME time
COLLISION_PROBABILITY num
COLLISION_PROBABILITY_METHOD text
""")                                                                   # tables 3-1 and 3-2
OBJECT = _table("""
# metadata
OBJECT enum *
OBJECT_DESIGNATOR id *
CATALOG_NAME id *
OBJECT_NAME text *
INTERNATIONAL_DESIGNATOR id *
OBJECT_TYPE enum
OPERATOR_CONTACT_POSITION text
OPERATOR_ORGANIZATION text
OPERATOR_PHONE text
OPERATOR_EMAIL text
EPHEMERIS_NAME text *
COVARIANCE_METHOD enum *
MANEUVERABLE enum *
ORBIT_CENTER text
REF_FRAME enum *
GRAVITY_MODEL text
ATMOSPHERIC_MODEL text
N_BODY_PERTURBATIONS text
SOLAR_RAD_PRESSURE enum
EARTH_TIDES enum
INTRACK_THRUST enum
# od
TIME_LASTOB_START time
TIME_LASTOB_END time
RECOMMENDED_OD_SPAN num d
ACTUAL_OD_SPAN num d
OBS_AVAILABLE int
OBS_USED int
TRACKS_AVAILABLE int
TRACKS_USED int
RESIDUALS_ACCEPTED num %
WEIGHTED_RMS num
# additional
AREA_PC num m**2
AREA_DRG num m**2
AREA_SRP num m**2
MASS num kg
CD_AREA_OVER_MASS num m**2/kg
CR_AREA_OVER_MASS num m**2/kg
THRUST_ACCELERATION num m/s**2
SEDR num W/kg
# state
X num * km
Y num * km
Z num * km
X_DOT num * km/s
Y_DOT num * km/s
Z_DOT num * km/s
""")                                                                   # tables 3-3 and 3-4
OBJECT |= {f"C{COV[i]}_{COV[j]}": Key("covariance", "num", i < 6, _cov_unit(i, j))
           for i in range(9) for j in range(i + 1)}                    # row by row, 5.2.7
_YES_NO = {"YES", "NO"}
VALUES = {
    "OBJECT": {"OBJECT1", "OBJECT2"},
    "OBJECT_TYPE": {"PAYLOAD", "ROCKET BODY", "DEBRIS", "UNKNOWN", "OTHER"},
    "COVARIANCE_METHOD": {"CALCULATED", "DEFAULT"},
    "MANEUVERABLE": {"YES", "NO", "N/A"},
    "REF_FRAME": {"GCRF", "EME2000", "ITRF"},
    "SCREEN_VOLUME_FRAME": {"RTN", "TVN"},
    "SCREEN_VOLUME_SHAPE": {"ELLIPSOID", "BOX"},
    "SOLAR_RAD_PRESSURE": _YES_NO, "EARTH_TIDES": _YES_NO, "INTRACK_THRUST": _YES_NO,
}

_LINE = re.compile(r"([A-Z][A-Z0-9_]*)\s*=\s*(.*?)(\s*)(?:\[([^\[\]]*)\])?")
_TIME = re.compile(r"\d{4}-(\d\d-\d\d|\d{3})T\d\d:\d\d:\d\d(\.\d{1,16})?Z?", re.ASCII)
_NUMBER = re.compile(r"[+-]?(\d+(\.\d+)?|\d\.\d*[Ee][+-]?\d+)", re.ASCII)
_INTEGER = re.compile(r"[+-]?\d+", re.ASCII)
_IDENTIFIER = re.compile(r"[A-Za-z0-9_\- ]+", re.ASCII)                # blank = underscore, 6.3.2.5
_DESIGNATOR = re.compile(r"\d{4}-\d{3}[A-Z]{1,3}|UNKNOWN", re.ASCII)


class Entry(NamedTuple):
    line: int
    key: str
    value: str
    unit: str | None


def validate_cdm(path):
    """Problems found in a KVN CDM, as "CODE: text (section)"; [] if none."""
    msg = Message()
    data = Path(path).read_bytes()
    if data.lstrip().startswith(b"<"):
        msg.add("UNSUPPORTED", "XML CDMs are not checked by this module")
        return _describe(msg.problems)
    entries = _parse(msg, data)
    starts = [k for k, e in enumerate(entries) if e.key == "OBJECT"]
    top = _section(msg, "header", TOP, entries[: starts[0]] if starts else entries)
    objects = [_section(msg, f"object {n}", OBJECT, entries[a:b])
               for n, (a, b) in enumerate(zip(starts, [*starts[1:], None]), 1)]
    _check_top(msg, top)
    if [o.get("OBJECT") for o in objects] != ["OBJECT1", "OBJECT2"]:
        msg.add("STRUCTURE", "there must be one OBJECT1 section, then one OBJECT2 section (table 3-3)")
    for n, o in enumerate(objects, 1):
        _check_object(msg, f"object {n}", o)
    if len(objects) == 2:
        _check_consistency(msg, top, *objects)
    return _describe(msg.problems)


def _parse(msg, data):
    lines = re.split(r"\r\n|\n\r|\r|\n", data.decode("utf-8", errors="replace"))
    entries, comments = [], []                                         # comments: entry count so far
    for n, raw in enumerate(lines, 1):
        if not re.fullmatch(r"[ -~]*", raw):
            msg.add("SYNTAX", f"line {n}: control or non-ASCII character (6.2.2.2)")
        if len(raw) > 254:
            msg.add("SYNTAX", f"line {n}: {len(raw)} characters, limit is 254 (6.2.2.1)")
        line = raw.strip()
        if not line:
            continue
        if line.split()[0] == "COMMENT":
            comments.append((n, len(entries)))
            continue
        m = _LINE.fullmatch(line)
        if not m:
            msg.add("SYNTAX", f"line {n}: {line[:40]!r} is not 'KEYWORD = value' (6.3.1.3)")
            continue
        if m[4] is not None and not m[3]:
            msg.add("SYNTAX", f"line {n}: no blank between value and units (6.3.3)")
        entries.append(Entry(n, m[1], m[2], m[4]))
    if not entries or entries[0].key != "CCSDS_CDM_VERS" or (comments and comments[0][1] == 0):
        msg.add("SYNTAX", "the first line must be CCSDS_CDM_VERS (6.3.1.2)")

    def block(k):
        key = (TOP | OBJECT).get(entries[k].key)
        return key.block if key else None

    for n, k in comments:                                              # only where a block starts
        if k >= 2 and (k == len(entries) or (block(k) == block(k - 1) and block(k))):
            msg.add("COMMENT_PLACEMENT", f"line {n}: COMMENT is not at the start of a block (6.2.5.2)")
    return entries


def _section(msg, where, table, entries):
    """Check keywords, order, units and formats of one section; return {keyword: value text}."""
    keys = [e.key for e in entries]
    for key, count in Counter(keys).items():
        if key not in table:
            msg.add("UNKNOWN_KEYWORD", f"{where}: {key} is not allowed here (6.3.1.3)")
        elif count > 1:
            msg.add("DUPLICATE_KEYWORD", f"{where}: {key} appears {count} times")
    known = list(dict.fromkeys(k for k in keys if k in table))
    if known != [k for k in table if k in known]:
        late = next(a for a, b in zip(known, (k for k in table if k in known)) if a != b)
        msg.add("KEYWORD_ORDER", f"{where}: order differs from the tables of section 3, first at {late} (6.3.1.9)")
    out = {}
    for e in entries:
        if e.key in table:
            out[e.key] = e.value
            _check_value(msg, f"line {e.line}: {e.key}", table[e.key], e)
    missing = [k for k, spec in table.items() if spec.needed and k not in out and spec.block != "covariance"]
    for key in missing:
        msg.add("MISSING_KEYWORD", f"{where}: obligatory {key} is missing (section 3)")
    gone = [k for k, spec in table.items() if spec.needed and k not in out and spec.block == "covariance"]
    if gone:
        msg.add("MISSING_COVARIANCE", f"{where}: {len(gone)} of the 21 obligatory covariance terms are missing: "
                                      f"{', '.join(gone[:4])}{', ...' if len(gone) > 4 else ''} (5.2.8, table 3-4)")
    return out


def _check_value(msg, where, spec, e):
    if e.unit != spec.unit:
        want = f"[{spec.unit}]" if spec.unit else "no units"
        msg.add("UNITS", f"{where} has {f'[{e.unit}]' if e.unit is not None else 'no units'}, must have {want} (6.2.4.1)")
    if not e.value:
        msg.add("EMPTY_VALUE", f"{where} is empty (6.2.3.1)")
        return
    if spec.kind in ("num", "int"):
        if not (_INTEGER if spec.kind == "int" else _NUMBER).fullmatch(e.value):
            msg.add("NUMBER_FORMAT", f"{where} = {e.value!r} is not a valid number (6.3.2.1-6.3.2.3)")
        elif sum(c.isdigit() for c in re.split("[Ee]", e.value)[0]) > 16:
            msg.add("NUMBER_FORMAT", f"{where} = {e.value} has over 16 digits (6.3.2.2, 6.3.2.3)")
        return
    if spec.kind == "time":
        if _time(e.value) is None:
            msg.add("TIME_FORMAT", f"{where} = {e.value!r} is not a CCSDS time (6.3.2.6)")
        elif e.value.endswith("Z"):
            msg.add("TIME_FORMAT", f"{where}: the Z should be omitted (6.3.2.6)")
        return
    if e.value != e.value.upper():
        msg.add("TEXT_CASE", f"{where} = {e.value!r} must be all upper case (6.2.3.3)")
    if e.key in VALUES and e.value.upper().replace("_", " ") not in VALUES[e.key]:
        msg.add("BAD_VALUE", f"{where} = {e.value!r}, allowed: {', '.join(sorted(VALUES[e.key]))} (section 3)")
    if spec.kind == "id" and not _IDENTIFIER.fullmatch(e.value):
        msg.add("BAD_VALUE", f"{where} = {e.value!r}: only letters, digits, _ and - are allowed (5.2.9)")
    if e.key == "INTERNATIONAL_DESIGNATOR" and not _DESIGNATOR.fullmatch(e.value.upper()):
        msg.add("BAD_VALUE", f"{where} = {e.value!r} is not YYYY-NNNP{{PP}} or UNKNOWN (table 3-3)")


def _time(text):
    """numpy datetime64[ns] of a CCSDS time, or None."""
    if not _TIME.fullmatch(text or ""):
        return None
    try:
        return _parse_epoch(text)
    except (FormatError, ValueError):
        return None


def _num(section, key):
    text = section.get(key, "")
    return float(text) if _NUMBER.fullmatch(text) else np.nan


def _nums(section, *keys):
    return np.array([_num(section, k) for k in keys])


def _half_unit(section, *keys):
    """Largest rounding error of the printed values: half a unit of the last digit."""
    out = 0.0
    for text in (section.get(k, "") for k in keys):
        if _NUMBER.fullmatch(text):
            mantissa, _, exponent = text.upper().partition("E")
            out = max(out, 0.5 * 10.0 ** (int(exponent or 0) - len(mantissa.partition(".")[2])))
    return out


def _check_top(msg, top):
    if top.get("CCSDS_CDM_VERS") not in (None, "", "1.0"):
        msg.add("VERSION", f"CCSDS_CDM_VERS = {top['CCSDS_CDM_VERS']}, expected 1.0")
    if not 0 <= np.nan_to_num(_num(top, "COLLISION_PROBABILITY")) <= 1:
        msg.add("BAD_VALUE", "COLLISION_PROBABILITY is outside 0 to 1 (table 3-2)")
    tca = _time(top.get("TCA"))
    for first, last in (("START_SCREEN_PERIOD", "STOP_SCREEN_PERIOD"), ("SCREEN_ENTRY_TIME", "SCREEN_EXIT_TIME")):
        a, b = _time(top.get(first)), _time(top.get(last))
        if a is not None and b is not None and a > b:
            msg.add("TCA_CONSISTENCY", f"{first} is after {last}")
        elif tca is not None and ((a is not None and tca < a) or (b is not None and tca > b)):
            msg.add("TCA_CONSISTENCY", f"TCA is outside {first} to {last}")


def _check_object(msg, where, o):
    a, b = _time(o.get("TIME_LASTOB_START")), _time(o.get("TIME_LASTOB_END"))
    if a is not None and b is not None and a > b:
        msg.add("BAD_VALUE", f"{where}: TIME_LASTOB_START is after TIME_LASTOB_END")
    if o.get("ORBIT_CENTER", "EARTH") == "EARTH":
        r, v = np.linalg.norm(_nums(o, "X", "Y", "Z")), np.linalg.norm(_nums(o, "X_DOT", "Y_DOT", "Z_DOT"))
        if r < 6000 or r > 2e6:
            msg.add("UNITS", f"{where}: {r:.6g} km from the Earth's centre is not plausible; is the position in km?")
        if v > 100:
            msg.add("UNITS", f"{where}: a speed of {v:.6g} km/s is not plausible; is the velocity in km/s?")

    have = [[f"C{COV[i]}_{COV[j]}" in o for j in range(i + 1)] for i in range(9)]
    size = max([i + 1 for i in range(9) if any(have[i])], default=0)
    if size > 6 and not all(all(row) for row in have[6:size]):
        msg.add("MISSING_COVARIANCE", f"{where}: rows 7 to 9 must be complete, with all rows before them (5.2.8)")
    c = np.zeros((9, 9))
    digits = 16
    for i in range(9):
        for j in range(i + 1):
            key = f"C{COV[i]}_{COV[j]}"
            if key in o:
                c[i, j] = c[j, i] = _num(o, key)
                if c[i, j]:
                    digits = min(digits, sum(ch.isdigit() for ch in re.split("[Ee]", o[key])[0].lstrip("+-0.")))
    if not np.isfinite(c).all():
        return
    if (np.diag(c) < 0).any():
        msg.add("COV_NOT_PSD", f"{where}: a variance is negative")
        return
    use = np.diag(c) > 0                                               # zero diagonal: discounted, 5.2.8
    if use.any():
        lowest = np.linalg.eigvalsh(_scaled(c[np.ix_(use, use)]))[0]
        if lowest < -3 * 10.0 ** (1 - max(digits, 4)):                 # allows for the printed digits
            msg.add("COV_NOT_PSD", f"{where}: covariance is not positive semi-definite "
                                   f"(smallest eigenvalue of the correlation matrix {lowest:.3g})")


def _check_consistency(msg, top, o1, o2):
    """The message against itself. Tolerances follow from the printed digits; the checked value may
    be cut instead of rounded, as in the standard's own example (715 m for 715.7 m)."""
    if o1.get("REF_FRAME") != o2.get("REF_FRAME"):
        msg.add("BAD_VALUE", "REF_FRAME differs between the objects (table 3-3)")
        return
    pos, vel = ("X", "Y", "Z"), ("X_DOT", "Y_DOT", "Z_DOT")
    r1, r2 = _nums(o1, *pos) * 1e3, _nums(o2, *pos) * 1e3
    v1, v2 = _nums(o1, *vel) * 1e3, _nums(o2, *vel) * 1e3
    d, dv = r2 - r1, v2 - v1
    if not np.isfinite(np.r_[d, dv]).all():
        return
    tol_r = np.sqrt(3) * 1e3 * (_half_unit(o1, *pos) + _half_unit(o2, *pos))
    tol_v = np.sqrt(3) * 1e3 * (_half_unit(o1, *vel) + _half_unit(o2, *vel))
    checks = [("MISS_DISTANCE", np.linalg.norm(d), tol_r), ("RELATIVE_SPEED", np.linalg.norm(dv), tol_v)]
    if o1.get("REF_FRAME") != "ITRF":                                  # RTN needs inertial velocity
        radial = r1 / np.linalg.norm(r1)
        normal = np.cross(r1, v1) / np.linalg.norm(np.cross(r1, v1))
        for axis, unit in (("R", radial), ("T", np.cross(normal, radial)), ("N", normal)):
            checks += [(f"RELATIVE_POSITION_{axis}", d @ unit, tol_r), (f"RELATIVE_VELOCITY_{axis}", dv @ unit, tol_v)]
    for key, want, tol in checks:
        got = _num(top, key)
        if np.isfinite(got) and abs(got - want) > 1.01 * (tol + 2 * _half_unit(top, key)) + 1e-6:
            msg.add("STATE_CONSISTENCY", f"{key} = {got:.10g}, but the state vectors give {want:.10g} (5.2.2)")
    speed2 = dv @ dv
    if speed2 > 0 and o1.get("REF_FRAME") != "ITRF":
        # At closest approach the relative position is perpendicular to the relative velocity.
        off = -(d @ dv) / speed2
        slack = 1e-3 + tol_r / np.sqrt(speed2) + np.linalg.norm(d) * tol_v / speed2
        if abs(off) > slack:
            msg.add("TCA_CONSISTENCY", f"the state vectors are {off:+.4f} s from closest approach, "
                                       "but must be given at TCA (5.2.2)")
