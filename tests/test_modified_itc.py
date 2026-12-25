"""The "modified ITC" layout SpaceX uses for Starlink, and the order of its 21 covariance values.

Space-Track's Spaceflight Safety Handbook for Operators (v1.7, pp. 16-20) gives: four header lines, the
fourth naming the covariance frame; then per epoch a state line and three lines with the 21 values of
the 6x6 LOWER TRIANGULAR position/velocity covariance; UVW = RTN. Its text does not say in which order
the 21 values run. Reading them row by row is confirmed by the numbers instead: a covariance must be
positive definite, and only one order gives that (test_order_on_starlinks_example).
"""
import numpy as np
import pandas as pd
import pytest

from observatory import jsc_ephem as je

HEADER = ("created:2026-12-21 01:55:52 UTC\n"
          "ephemeris_start:2026-12-21 00:00:42 UTC ephemeris_stop:2026-12-21 00:01:42 UTC step_size:60\n"
          "ephemeris_source:blend\n"
          "UVW\n")

# Example block of SpaceX's own format documentation,
# https://space-safety.starlink.com/docs/tutorial-basics/trajectories/ (read 2026-12-22)
STARLINK_DOC = """\
2024050151742.000 -2717.6470601984 -4974.3191485700 -4003.8489578142 6.8863163410 -1.5414737334 -2.7602780986
4.8636600485e-07 -3.9604629126e-07 7.8226290555e-07 4.2441083688e-11 2.6517660097e-10 1.2714198064e-06 8.3869086144e-10
-9.1266964668e-10 -1.1434249337e-12 1.9517000894e-12 -4.7079913171e-10 4.1138462966e-10 1.5765230207e-12 -8.2452740364e-13
5.0047937509e-13 1.4246847775e-13 -4.1273571730e-14 1.7106743443e-09 -5.6529845602e-16 1.9599736772e-15 5.4193431704e-12
"""

# position in the 21 values -> element, row by row, written out so that the parser is not tested against itself
ORDER = ["RR",
         "TR", "TT",
         "NR", "NT", "NN",
         "rR", "rT", "rN", "rr",
         "tR", "tT", "tN", "tr", "tt",
         "nR", "nT", "nN", "nr", "nt", "nn"]
AXIS = {c: k for k, c in enumerate("RTNrtn")}                    # capital: position, small: velocity


def block(epoch, state, values):
    lines = [" ".join([epoch, *(f"{x:.10f}" for x in state)])]
    lines += [" ".join(f"{x:.10e}" for x in values[k:k + 7]) for k in (0, 7, 14)]
    return "\n".join(lines) + "\n"


def positive_definite(p):
    d = np.diagonal(p)
    if (d <= 0).any():
        return False
    return np.linalg.eigvalsh(p / np.sqrt(np.outer(d, d))).min() > 0     # scaled: km and km/s differ by 1e3


def by_columns(p):
    """The matrix that the same 21 values give when read down the columns."""
    q = np.zeros((6, 6))
    q.T[np.triu_indices(6)] = p[np.tril_indices(6)]
    return q + np.tril(q, -1).T


def test_layout_and_every_element():
    values = [float(k) for k in range(1, 22)]                    # 21 different numbers
    text = HEADER + block("2026355000042.000", (6900.0, 0, 0, 0, 4.5, 6.1), values) \
        + block("2026355000142.250", (6884.0, 270.0, 366.0, -0.5, 4.49, 6.09), values[::-1])
    e = je.parse_ephemeris(text.encode())
    assert e.meta["format"] == "ITC-MODIFIED" and e.meta["ref_frame"] == "EME2000" and e.meta["center"] == "EARTH"
    assert list(e.df.t) == [pd.Timestamp("2026-12-21T00:00:42Z"), pd.Timestamp("2026-12-21T00:01:42.25Z")]
    assert list(e.cov_frame) == ["UVW", "UVW"] and e.meta["comments"][2] == "ephemeris_source:blend"
    for k, (a, b) in enumerate(ORDER):
        assert e.cov[0][AXIS[a], AXIS[b]] == e.cov[0][AXIS[b], AXIS[a]] == values[k], (k, a, b)
        assert e.cov[1][AXIS[a], AXIS[b]] == values[20 - k]
    np.testing.assert_array_equal(je.covariance_rtn(e), e.cov)   # UVW is RTN: nothing to rotate


def test_order_on_starlinks_example():
    e = je.parse_ephemeris(HEADER + STARLINK_DOC)
    p = e.cov[0]
    assert e.df.t[0] == pd.Timestamp("2024-02-19T15:17:42Z")
    assert positive_definite(p)
    assert not positive_definite(by_columns(p))                  # the other reading is impossible
    sigma_m = np.sqrt(np.diagonal(p)) * 1e3
    np.testing.assert_allclose(sigma_m, [0.697, 0.884, 1.128, 0.00140, 0.00071, 0.00233], rtol=0.01)       # m, m/s


def test_covariance_reaches_the_comparison():
    """1 km along-track off, with an along-track sigma of 0.5 km in third place of the 21 values."""
    diag = dict(RR=0.01, TT=0.25, NN=0.04, rr=1e-8, tt=1e-8, nn=1e-8)
    values = [diag.get(name, 0.0) for name in ORDER]
    s = 7.6 / 6900.0
    states = [(6900 * np.cos(s * t), 6900 * np.sin(s * t), 0, -7.6 * np.sin(s * t), 7.6 * np.cos(s * t), 0) for t in range(0, 300, 60)]
    e = je.parse_ephemeris(HEADER + "".join(block(f"202635500{k:02d}00.000", x, values) for k, x in enumerate(states)))
    ref = je.to_teme(e)
    pred = ref.df.copy()
    pred[["x", "y", "z"]] += je._rtn_basis(ref.df[je.STATE_COLS].to_numpy())[:, 1]
    out = je.compare(e, pred)
    np.testing.assert_allclose(out.along, 1.0, atol=1e-9)
    np.testing.assert_allclose(out.mahalanobis, 2.0, rtol=1e-6)


@pytest.mark.parametrize("damage", [
    lambda t: t.replace(" 5.4193431704e-12", ""),                # 20 values
    lambda t: t + "2024050151842.000 1 2 3 4 5 6\n",             # state without covariance
    lambda t: t.replace("2024050151742", "2024400151742"),       # day 400
])
def test_damaged_blocks_are_rejected(damage):
    with pytest.raises(je.FormatError):
        je.parse_ephemeris(HEADER + damage(STARLINK_DOC))
