"""validate_cdm on a message built here (invented objects) and on copies broken one way each."""

import re

import numpy as np
import pytest

from observatory.cdm_check import COV, OBJECT, TOP, validate_cdm

R1, V1 = np.array([7000.0, 0.0, 0.0]), np.array([0.0, 5.0, 5.6])
R2, V2 = np.array([7000.3, 0.2, 0.0]), np.array([0.1, -0.15, 7.5])


def message(size=6):
    """A complete, consistent message; the states are moved to closest approach first."""
    d, dv = R2 - R1, V2 - V1
    shift = -(d @ dv) / (dv @ dv)
    r1, r2 = R1 + shift * V1, R2 + shift * V2
    d = (r2 - r1) * 1e3
    dv = dv * 1e3
    radial = r1 / np.linalg.norm(r1)
    normal = np.cross(r1, V1) / np.linalg.norm(np.cross(r1, V1))
    axes = (radial, np.cross(normal, radial), normal)
    out = ["CCSDS_CDM_VERS = 1.0", "COMMENT a header comment", "CREATION_DATE = 2026-12-20T00:00:00",
           "ORIGINATOR = TEST", "MESSAGE_FOR = INVENTED 1", "MESSAGE_ID = TEST_1-2", "COMMENT relative data",
           "TCA = 2026-12-22T01:02:03.456789", f"MISS_DISTANCE = {np.linalg.norm(d):.3f} [m]",
           f"RELATIVE_SPEED = {np.linalg.norm(dv):.4f} [m/s]"]
    out += [f"RELATIVE_POSITION_{a} = {d @ u:.3f} [m]" for a, u in zip("RTN", axes)]
    out += [f"RELATIVE_VELOCITY_{a} = {dv @ u:.4f} [m/s]" for a, u in zip("RTN", axes)]
    out += ["START_SCREEN_PERIOD = 2026-12-21T00:00:00", "STOP_SCREEN_PERIOD = 2026-360T00:00:00",
            "COLLISION_PROBABILITY = 1.0E-05", "COLLISION_PROBABILITY_METHOD = FOSTER-1992"]
    a = np.random.default_rng(1).normal(size=(9, 9)) * np.r_[[90.0] * 3, [0.1] * 3, [1e-3] * 2, 1e-7][:, None]
    c = a @ a.T
    for n, (r, v) in enumerate(((r1, V1), (r2, V2)), 1):
        out += [f"OBJECT = OBJECT{n}", f"OBJECT_DESIGNATOR = 9000{n}", "CATALOG_NAME = SATCAT",
                f"OBJECT_NAME = INVENTED {n}", f"INTERNATIONAL_DESIGNATOR = 2026-99{n}A", "OBJECT_TYPE = ROCKET BODY",
                "EPHEMERIS_NAME = NONE", "COVARIANCE_METHOD = CALCULATED", "MANEUVERABLE = N/A", "REF_FRAME = EME2000",
                "COMMENT additional parameters", "MASS = 100.0 [kg]", "COMMENT state"]
        out += [f"{k} = {x:.6f} [km]" for k, x in zip("XYZ", r)]
        out += [f"{k}_DOT = {x:.9f} [km/s]" for k, x in zip("XYZ", v)]
        for i in range(size):
            for j in range(i + 1):
                key = f"C{COV[i]}_{COV[j]}"
                out.append(f"{key} = {c[i, j]:.9E} [{OBJECT[key].unit}]")
    return "\n".join(out) + "\n"


def check(tmp_path, text):
    path = tmp_path / "m.cdm"
    path.write_text(text)
    return validate_cdm(path)


@pytest.mark.parametrize("size", [6, 7, 8, 9])
def test_good_message_is_clean(tmp_path, size):
    assert check(tmp_path, message(size)) == []
    assert check(tmp_path, message(size).replace("\n", "\r\n")) == []


def test_covariance_order_and_units_follow_table_3_4():
    keys = [k for k, spec in OBJECT.items() if spec.block == "covariance"]
    assert len(keys) == 45 and sum(OBJECT[k].needed for k in keys) == 21
    assert keys[:4] == ["CR_R", "CT_R", "CT_T", "CN_R"] and keys[20] == "CNDOT_NDOT"
    assert {k: OBJECT[k].unit for k in ("CN_N", "CRDOT_N", "CNDOT_RDOT", "CDRG_R", "CSRP_RDOT", "CSRP_DRG", "CTHR_N",
                                        "CTHR_TDOT", "CTHR_SRP", "CTHR_THR")} == {
        "CN_N": "m**2", "CRDOT_N": "m**2/s", "CNDOT_RDOT": "m**2/s**2", "CDRG_R": "m**3/kg",
        "CSRP_RDOT": "m**3/(kg*s)", "CSRP_DRG": "m**4/kg**2", "CTHR_N": "m**2/s**2", "CTHR_TDOT": "m**2/s**3",
        "CTHR_SRP": "m**3/(kg*s**2)", "CTHR_THR": "m**2/s**4"}
    assert TOP["MISS_DISTANCE"].unit == "m" and OBJECT["X"].unit == "km"


BREAK = {  # name: (pattern, replacement, expected codes)
    "missing TCA": (r"TCA = .*?\n", "", {"MISSING_KEYWORD"}),
    "missing object keyword": (r"MANEUVERABLE = N/A\n", "", {"MISSING_KEYWORD"}),
    "position-only covariance": (r"(CN_N = .*?\n)CRDOT_R.*?(OBJECT = OBJECT2)", r"\1\2", {"MISSING_COVARIANCE"}),
    "covariance order": (r"(CT_R = .*?\n)(CT_T = .*?\n)", r"\2\1", {"KEYWORD_ORDER"}),
    "missing units": (r"(MISS_DISTANCE = \S+) \[m\]", r"\1", {"UNITS"}),
    "covariance in km**2": (r"(CR_R = \S+) \[m\*\*2\]", r"\1 [km**2]", {"UNITS"}),
    "units on a unitless item": (r"(COLLISION_PROBABILITY = \S+)", r"\1 [n/a]", {"UNITS"}),
    "no blank before units": (r"(MISS_DISTANCE = \S+) \[m\]", r"\1[m]", {"SYNTAX"}),
    "not PSD": (r"CR_R = \S+", "CR_R = 1.0E-03", {"COV_NOT_PSD"}),
    "negative variance": (r"CN_N = ", "CN_N = -", {"COV_NOT_PSD"}),
    "miss distance in km": (r"MISS_DISTANCE = \S+", "MISS_DISTANCE = 0.360", {"STATE_CONSISTENCY"}),
    "relative position sign": (r"RELATIVE_POSITION_R = ", "RELATIVE_POSITION_R = -", {"STATE_CONSISTENCY"}),
    "TCA outside the screening": (r"TCA = 2026-12-22", "TCA = 2026-12-29", {"TCA_CONSISTENCY"}),
    "lower-case name": (r"OBJECT_NAME = INVENTED 1", "OBJECT_NAME = Invented 1", {"TEXT_CASE"}),
    "bad frame": (r"REF_FRAME = EME2000", "REF_FRAME = TEME", {"BAD_VALUE"}),
    "bad designator": (r"2026-991A", "26991A", {"BAD_VALUE"}),
    "probability above 1": (r"1\.0E-05", "1.5", {"BAD_VALUE"}),
    "NaN": (r"MASS = 100\.0", "MASS = nan", {"NUMBER_FORMAT"}),
    "empty": (r"ORIGINATOR = TEST", "ORIGINATOR =", {"EMPTY_VALUE"}),
    "time": (r"T01:02:03", "T25:02:03", {"TIME_FORMAT"}),
    "unknown keyword": (r"(OBJECT = OBJECT1\n)", r"\1HBR = 5.0\n", {"UNKNOWN_KEYWORD"}),
    "repeated keyword": (r"(CATALOG_NAME = SATCAT\n)", r"\1\1", {"DUPLICATE_KEYWORD"}),
    "comment inside a block": (r"\nY = ", "\nCOMMENT here\nY = ", {"COMMENT_PLACEMENT"}),
    "one object": (r"OBJECT = OBJECT2.*", "", {"STRUCTURE"}),
    "version": (r"VERS = 1\.0", "VERS = 7.0", {"VERSION"}),
}


@pytest.mark.parametrize("name", BREAK)
def test_each_fault_gives_its_own_code(tmp_path, name):
    pattern, replacement, expected = BREAK[name]
    text, n = re.subn(pattern, replacement, message(), count=1, flags=re.S)
    assert n == 1
    problems = check(tmp_path, text)
    assert {p.split(":")[0] for p in problems} == expected, problems


def test_states_not_at_tca(tmp_path):
    """Both objects moved 0.1 s along their orbits, relative data recomputed: only TCA is wrong."""
    text = message()

    def move(section):
        for axis in "XYZ":
            v = float(re.search(rf"^{axis}_DOT = (\S+)", section, re.M)[1])
            section = re.sub(rf"^{axis} = (\S+)", lambda m: f"{axis} = {float(m[1]) + 0.1 * v:.6f}", section, flags=re.M)
        return section

    head, one, two = re.split(r"(?=^OBJECT = )", text, flags=re.M)
    head = re.sub(r"(RELATIVE|MISS)\S+ = .*\n", "", head)
    problems = check(tmp_path, head + move(one) + move(two))
    assert {p.split(":")[0] for p in problems} == {"MISSING_KEYWORD", "TCA_CONSISTENCY"}
    assert "-0.1000 s" in " ".join(problems)


def test_zero_velocity_variances_are_discounted(tmp_path):
    """5.2.8: rows with a zero diagonal are to be ignored, so they do not spoil the matrix."""
    text = re.sub(r"(C[RTN]DOT_\w+ = )\S+", r"\g<1>0.0", message())
    assert check(tmp_path, text) == []


@pytest.mark.parametrize("data", [b"", b"hello\n", b"<cdm/>", b"\xff\xfe\n", b"OBJECT = OBJECT1\nOBJECT = OBJECT2\n"])
def test_garbage_is_reported_not_raised(tmp_path, data):
    path = tmp_path / "m.cdm"
    path.write_bytes(data)
    assert validate_cdm(path)
