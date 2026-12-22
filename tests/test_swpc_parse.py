"""observatory.swpc: parsing of the NOAA 3-day Kp forecast text (offline, synthetic products)."""
import pandas as pd
import pytest

from observatory.swpc import issued_from_text, parse

ISSUED = pd.Timestamp("2026-12-30 12:30")
HOURS = ["00-03UT", "03-06UT", "06-09UT", "09-12UT", "12-15UT", "15-18UT", "18-21UT", "21-00UT"]


def product(span="Dec 30-Jan 1 2027", head=("Dec 30", "Dec 31", "Jan 01"), rows=None, issued="2026 Dec 30 1230 UTC"):
    """A 3-day forecast in NOAA's layout. Default Kp = row + column/10, so each cell is unique."""
    if rows is None:
        rows = [f"{h}       {r + 0.0:.2f}         {r + 0.1:.2f}         {r + 0.2:.2f}     " for r, h in enumerate(HOURS)]
    return "\n".join([
        ":Product: 3-Day Forecast", f":Issued: {issued}",
        "# Prepared by the U.S. Dept. of Commerce, NOAA, Space Weather Prediction Center", "#",
        "A. NOAA Geomagnetic Activity Observation and Forecast", "",
        "The greatest expected 3 hr Kp for this period is 4.67.", "",
        f"NOAA Kp index breakdown {span}", "",
        "             " + "       ".join(head), *rows, "",
        "Rationale: No G1 or greater storms are expected.", "",
        "B. NOAA Solar Radiation Activity Observation and Forecast", "",
        "              Dec 30  Dec 31  Jan 01", "S1 or greater   10%     10%     10%", ""])


def table(text):
    return {r["valid"]: r["kp_pred"] for r in parse(text, ISSUED)}


# ------------------------------------------------------------------ dates

@pytest.mark.parametrize("span, first", [
    ("Dec 30-Jan 1 2027", "2026-12-30"),             # Dec 31 -> Jan 1 between days 2 and 3
    ("Dec 30-Jan 01 2027", "2026-12-30"),            # zero-padded day
    ("Dec 31-Jan 2 2027", "2026-12-31"),             # Dec 31 -> Jan 1 between days 1 and 2
    ("Jan 1-Jan 3 2027", "2027-01-01"),
    ("Dec 29-Dec 31 2026", "2026-12-29"),
    ("Feb 28-Mar 1 2028", "2028-02-28"),             # leap year
    ("Feb 27-Mar 1 2027", "2027-02-27"),
])
def test_year_belongs_to_last_day(span, first):
    got = sorted(table(product(span)))
    assert got == list(pd.date_range(first, periods=24, freq="3h"))


def test_every_cell_has_its_own_day_and_hour_across_new_year():
    t = table(product())
    for r in range(8):
        for c, day in enumerate(["2026-12-30", "2026-12-31", "2027-01-01"]):
            assert t[pd.Timestamp(day) + pd.Timedelta(hours=3 * r)] == pytest.approx(r + c / 10)


def test_issue_time_is_carried_on_every_row():
    rows = parse(product(), ISSUED)
    assert len(rows) == 24 and all(r["issued"] == ISSUED for r in rows)


# ------------------------------------------------------------------ values

def test_storm_scale_labels_are_not_values():
    t = table(product(rows=["00-03UT       5.33 (G1)     8.00 (G4)     2.33     ", "03-06UT       2         3         4     "]))
    assert list(t.values()) == [5.33, 8.0, 2.33, 2.0, 3.0, 4.0]


def test_rows_after_the_table_are_ignored():
    text = product() + "\n00-03UT       9.00         9.00         9.00\n"
    assert len(parse(text, ISSUED)) == 24
    assert max(table(text).values()) < 9


# ------------------------------------------------------------------ issued time

@pytest.mark.parametrize("stamp, want", [
    ("2026 Dec 31 0030 UTC", "2026-12-31 00:30"),
    ("2027 Jan 01 1230 UTC", "2027-01-01 12:30"),
    ("2027 Jan 1 2205 UTC", "2027-01-01 22:05"),
])
def test_issued_from_text(stamp, want):
    assert issued_from_text(product(issued=stamp)) == pd.Timestamp(want)


@pytest.mark.parametrize("text", ["", "no header here", ":Issued: yesterday", ":Issued: 2026 Dec 31"])
def test_issued_missing_returns_none(text):
    assert issued_from_text(text) is None


# ------------------------------------------------------------------ malformed tables

@pytest.mark.parametrize("text", ["", "<html>503</html>", "NOAA Kp index breakdown", "NOAA Kp index breakdown Dec 30-Jan 1"])
def test_no_table_returns_empty(text):
    assert parse(text, ISSUED) == []


def test_header_without_rows_returns_empty():
    assert parse(product(rows=[]), ISSUED) == []


def test_truncated_table_keeps_only_correct_rows():
    full = table(product())
    text = product()
    cut = table(text[:text.index("12-15UT")])
    assert len(cut) == 12
    assert all(full[k] == v for k, v in cut.items())


@pytest.mark.parametrize("row", [
    "00-03UT       1.00                      3.00     ",     # blank middle cell
    "00-03UT       1.00         N/A          3.00     ",
    "00-03UT       1.00         --           3.00     ",
], ids=["blank", "NA", "dashes"])
def test_missing_middle_value_does_not_move_day3_to_day2(row):
    t = table(product(rows=[row]))
    # dropping the row or the cell is fine; giving Dec 31 the value forecast for Jan 1 is not
    assert t.get(pd.Timestamp("2026-12-31")) != 3.0


@pytest.mark.parametrize("bad", ["-1.00", "99.00"])
def test_values_outside_the_kp_scale_are_not_returned(bad):
    t = table(product(rows=[f"00-03UT       {bad}         2.00         3.00     "]))
    assert pd.Timestamp("2026-12-30") not in t


@pytest.mark.parametrize("span, stated_first", [
    ("Dec 31-Jan 1 2027", "2026-12-31"),              # two days stated
    ("Dec 29-Jan 1 2027", "2026-12-29"),              # four days stated
])
def test_header_that_does_not_span_three_days_is_not_silently_misdated(span, stated_first):
    got = table(product(span))
    assert not got or min(got) == pd.Timestamp(stated_first)


@pytest.mark.parametrize("span", ["Dec 30-Foo 1 2027", "Feb 28-Feb 30 2027"])
def test_impossible_date_in_header_returns_empty(span):
    assert parse(product(span), ISSUED) == []


@pytest.mark.parametrize("stamp", ["2026 Foo 30 1230 UTC", "2026 Dec 32 1230 UTC", "2026 Dec 30 2530 UTC"])
def test_impossible_issue_time_returns_none(stamp):
    assert issued_from_text(product(issued=stamp)) is None
