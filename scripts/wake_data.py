"""Input for the wake null test: element sets of passive objects over 30 quiet days (Space-Track).

  python scripts/wake_data.py                  # fetch into .cache/wake/ (git-ignored)
  python scripts/wake_data.py --suggest        # quietest recent window from committed Kp; no network

Needs SPACETRACK_USER and SPACETRACK_PASS. Makes one catalogue query and one gp_history query per
500 objects: 7 queries for 3,000 objects, against limits of 30 a minute and 300 an hour. Space-Track
asks for an object's history to be downloaded once, so finished parts are kept and never requested
again. Element sets must not be redistributed: nothing is written outside .cache/wake/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from observatory import config as C  # noqa: E402
from observatory.drivers import kp_to_ap  # noqa: E402
from observatory.spacetrack import SpaceTrack, log  # noqa: E402

OUT = C.CACHE / "wake"
WINDOW_START = "2026-11-11"  # fixed in amendment 4 of docs/wake_null_test_plan.md
DAYS = 30
ALT_KM = (300.0, 600.0)
MAX_ECC = 0.01
PASSIVE = ("DEBRIS", "ROCKET BODY")  # cannot manoeuvre
CHUNK = 500
MIN_OBJECTS = 500
SEED = 20261222
CATALOGUE = (
    "class/gp/decay_date/null-val/epoch/>now-10/PERIAPSIS/230--610/APOAPSIS/290--680/"
    "predicates/NORAD_CAT_ID,OBJECT_TYPE,PERIAPSIS,APOAPSIS,ECCENTRICITY/format/json"
)
PREDICATES = "NORAD_CAT_ID,EPOCH,CREATION_DATE,TLE_LINE1,TLE_LINE2"


def observed_ap(store: Path = C.STORE) -> pd.Series:
    """3-hourly ap from the committed Kp records: OMNI, then GFZ for the latest days."""
    omni = pd.read_parquet(store / "drivers" / "omni_hourly.parquet", columns=["t", "Kp"])
    kp = omni.set_index("t")["Kp"]
    kp = kp[(kp < 9.5) & (kp.index.hour % 3 == 0)]  # 9.9 marks missing hours
    recent = pd.read_csv(store / "drivers_3h.csv", index_col=0, parse_dates=True)["kp"]
    kp = pd.concat([kp, recent[recent.index > kp.index[-1]]])
    return pd.Series(kp_to_ap(kp.to_numpy()), index=kp.index)


def quiet_summary(ap: pd.Series, start: str, days: int = DAYS) -> dict:
    """How quiet a window is; quiet means ap <= QUIET_AP, as elsewhere in the Observatory."""
    t0 = pd.Timestamp(start)
    x = ap[(ap.index >= t0) & (ap.index < t0 + pd.Timedelta(days=days))]
    return {
        "start": f"{t0:%Y-%m-%d}",
        "days": days,
        "slots_observed": len(x),
        "slots_expected": 8 * days,
        "quiet_share": float((x <= C.QUIET_AP).mean()),
        "mean_ap": float(x.mean()),
        "max_ap": float(x.max()),
    }


def quietest_window(ap: pd.Series, days: int = DAYS, lookback: int = 365) -> dict:
    """Window with the fewest disturbed 3-hour slots, then the lowest mean ap."""
    last = ap.index[-1].floor("D") - pd.Timedelta(days=days)
    starts = pd.date_range(last - pd.Timedelta(days=lookback - days), last, freq="D")
    windows = [quiet_summary(ap, s, days) for s in starts]
    complete = [w for w in windows if w["slots_observed"] == w["slots_expected"]]
    return min(complete, key=lambda w: (-w["quiet_share"], w["mean_ap"]))


def select_objects(catalogue: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Up to n near-circular debris and rocket bodies whose mean altitude is in range."""
    c = catalogue.copy()
    for col in ("NORAD_CAT_ID", "PERIAPSIS", "APOAPSIS", "ECCENTRICITY"):
        c[col] = pd.to_numeric(c[col])
    altitude = (c["PERIAPSIS"] + c["APOAPSIS"]) / 2
    c = c[
        c["OBJECT_TYPE"].isin(PASSIVE)
        & altitude.between(*ALT_KM)
        & (c["ECCENTRICITY"] <= MAX_ECC)
    ].drop_duplicates("NORAD_CAT_ID")
    c = c.sort_values("NORAD_CAT_ID", ignore_index=True)
    if len(c) > n:
        c = c.iloc[np.sort(np.random.default_rng(seed).choice(len(c), n, replace=False))]
    return pd.DataFrame(
        {"norad": c["NORAD_CAT_ID"].astype("int64"), "type": c["OBJECT_TYPE"]}
    ).reset_index(drop=True)


def wait_for_free_minute(minute: int | None = None, sleep=time.sleep) -> None:
    """Space-Track asks for catalogue queries away from the full and half hour."""
    past = (time.gmtime().tm_min if minute is None else minute) % 30
    if past < 4 or past > 27:
        sleep(60 * (4 - past if past < 4 else 34 - past))


def fetch(client_factory, start: str, days: int, n: int, out: Path) -> dict:
    """Download what is missing, then write tles.parquet and info.json into out."""
    out.mkdir(parents=True, exist_ok=True)
    t0 = pd.Timestamp(start)
    t1 = t0 + pd.Timedelta(days=days)
    request = {"start": f"{t0:%Y-%m-%d}", "days": days, "max_objects": n, "chunk": CHUNK}
    request_file, objects_file = out / "request.json", out / "objects.parquet"
    if request_file.exists() and json.loads(request_file.read_text()) != request:
        raise SystemExit(f"{out} holds another request; delete that folder to start a new one")

    client = None

    def connect():
        nonlocal client
        client = client or client_factory()
        return client

    try:
        if not objects_file.exists():
            wait_for_free_minute()
            chosen = select_objects(pd.DataFrame(connect().query(CATALOGUE)), n)
            if len(chosen) < MIN_OBJECTS:
                raise SystemExit(f"only {len(chosen)} passive objects found, need {MIN_OBJECTS}")
            chosen.to_parquet(objects_file, index=False)
            request_file.write_text(json.dumps(request))
        objects = pd.read_parquet(objects_file)
        ids = objects["norad"].tolist()
        log(f"{len(ids)} passive objects, {-(-len(ids) // CHUNK)} history queries in all")

        parts = []
        for k in range(0, len(ids), CHUNK):
            part = out / f"history_{k // CHUNK:02d}.parquet"
            if not part.exists():
                sets = connect().gp_history(
                    ids[k : k + CHUNK], f"{t0:%Y-%m-%d}", f"{t1:%Y-%m-%d}",
                    chunk=CHUNK, predicates=PREDICATES,
                )  # fmt: skip
                if sets.empty:
                    raise SystemExit(f"history query {k // CHUNK} returned nothing")
                sets.to_parquet(part, index=False)
            parts.append(pd.read_parquet(part))
    finally:
        if client is not None:
            client.close()

    sets = pd.concat(parts, ignore_index=True)
    sets = sets[(sets["epoch"] >= t0) & (sets["epoch"] < t1)]
    # a corrected element set replaces the earlier one of the same epoch
    sets = sets.sort_values(["norad", "epoch", "created"]).drop_duplicates(
        ["norad", "epoch"], keep="last"
    )
    found = sets["norad"].nunique()
    if found < 0.8 * len(ids):
        raise SystemExit(f"element sets for only {found} of {len(ids)} objects")
    sets[["norad", "epoch", "TLE_LINE1", "TLE_LINE2"]].to_parquet(out / "tles.parquet", index=False)
    info = {
        "source": "Space-Track gp_history (element sets not redistributed)",
        "objects_requested": len(ids),
        "objects_with_element_sets": int(found),
        "object_types": {k: int(v) for k, v in objects["type"].value_counts().items()},
        "element_sets": len(sets),
        "window": quiet_summary(observed_ap(), start, days),
    }
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main(argv=None, client_factory=SpaceTrack) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", default=WINDOW_START)
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--objects", type=int, default=3000)
    ap.add_argument("--suggest", action="store_true", help="print the quietest window and stop")
    args = ap.parse_args(argv)
    if args.suggest:
        print(json.dumps(quietest_window(observed_ap(), args.days), indent=2))
        return 0
    if args.objects > 10_000:
        ap.error("more than 10,000 objects: use Space-Track's yearly files instead")
    print(json.dumps(fetch(client_factory, args.start, args.days, args.objects, OUT), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
