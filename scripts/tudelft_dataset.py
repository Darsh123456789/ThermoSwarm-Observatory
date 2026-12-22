#!/usr/bin/env python3
"""Build store/density/tudelft_<sat>.parquet from TU Delft densities (5-minute means).

    python scripts/tudelft_dataset.py --sats champ swarm_a --start 2003-10-01 --end 2003-11-30

Dates are UTC and inclusive. Each run replaces the parquet of the satellites it names.
Writing parquet needs pyarrow.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from observatory import density_tudelft as td  # noqa: E402

BIN = "5min"


def months(start: dt.date, end: dt.date) -> Iterator[tuple[int, int]]:
    for index in range(start.year * 12 + start.month - 1, end.year * 12 + end.month):
        yield index // 12, index % 12 + 1


def build(
    sat: str, start: dt.date, end: dt.date, cache: Path, *, offline: bool, label: str
) -> tuple[pd.DataFrame, list[str]]:
    """5-minute means for one satellite, and the months that have no file."""
    spec = td.SATELLITES[sat]
    lower = pd.Timestamp(start, tz="UTC")
    upper = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    parts: list[pd.DataFrame] = []
    missing: list[str] = []
    # GPS-timed months start a few seconds before midnight UTC, so the bin at a month boundary
    # draws on two files: its rows are carried over instead of being averaged twice.
    carry: pd.DataFrame | None = None
    for year, month in months(start, end):
        if year < spec.first_year or (spec.last_year and year > spec.last_year):
            continue
        if offline:
            path = td.find_cached(sat, year, month, cache)
        else:
            try:
                path = td.download(sat, year, month, cache)
            except td.NotAvailable:
                path = None
        if path is None:
            missing.append(f"{year:04d}-{month:02d}")
            continue
        rows = td.parse(td.read_text(path), sat)
        rows = rows[(rows["t"] >= lower) & (rows["t"] < upper)]
        if carry is not None:
            rows = pd.concat([carry, rows], ignore_index=True)
        if rows.empty:
            continue
        edge = rows["t"].max().floor(BIN)
        parts.append(td.resample_mean(rows[rows["t"] < edge], BIN, label=label))
        carry = rows[rows["t"] >= edge]
    if carry is not None:
        parts.append(td.resample_mean(carry, BIN, label=label))
    parts = [p for p in parts if not p.empty]
    data = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=td.COLUMNS)
    return data.astype({c: "float32" for c in td.FLOAT_COLUMNS}), missing


def write(data: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".parquet.part")
    data.to_parquet(partial, index=False)
    os.replace(partial, target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sats", nargs="+", required=True, metavar="SAT", help=" ".join(["all", *td.SATELLITES])
    )
    parser.add_argument("--start", type=dt.date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", type=dt.date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache" / "tudelft")
    parser.add_argument("--store", type=Path, default=ROOT / "store" / "density")
    parser.add_argument("--offline", action="store_true", help="use only zips already in --cache")
    parser.add_argument(
        "--label", choices=("center", "left"), default="center", help="time stamp of each bin"
    )
    args = parser.parse_args(argv)
    if args.end < args.start:
        parser.error("--end is before --start")
    try:
        names = td.SATELLITES if "all" in args.sats else map(td.normalise_sat, args.sats)
        sats = list(dict.fromkeys(names))
    except ValueError as exc:
        parser.error(str(exc))

    failed = False
    for sat in sats:
        try:
            data, missing = build(
                sat, args.start, args.end, args.cache, offline=args.offline, label=args.label
            )
        except (td.DownloadError, td.FormatError) as exc:
            print(f"{sat}: FAILED, nothing written: {exc}", file=sys.stderr)
            failed = True
            continue
        if missing:
            print(f"{sat}: no file for {', '.join(missing)}", file=sys.stderr)
        if data.empty:
            print(f"{sat}: 0 rows, nothing written")
            continue
        target = args.store / f"tudelft_{sat}.parquet"
        write(data, target)
        print(f"{sat}: {len(data)} rows -> {target}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
