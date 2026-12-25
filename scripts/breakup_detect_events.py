"""Would observatory/breakup_detect.py have found the documented break-ups, N days after each one?

For every event of data/breakup_events.csv and data/breakup_events_no_mass.csv (events without a citable parent
mass, which the detector does not need) and N = 3, 10, 30 days the detector gets what Space-Track had
published by then (CREATION_DATE <= event + N days) and nothing else:
- the first element set of EVERY object catalogued in the 35 days before that date, not only the fragments:
  the satellites of ordinary launches are in there too, and are the real-data false-alarm test;
- as possible parents, every catalogued object whose orbit passes near the pinch point the detector found.
The published time sets only the cut-off date; the detector searches the 35 days before it. Time, parent and
names are otherwise used only afterwards, to mark the answer.

Output: store/breakup/detect_events.json (derived numbers only), written after every event; a later run with
other --events adds to it. The exit code is 1 when an event could not be run. Element sets stay in store/breakup/cache/.
env: SPACETRACK_USER, SPACETRACK_PASS
usage: python scripts/breakup_detect_events.py [--events NAME ...] [--days 3 10 30] [--print-queries]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sgp4.api import Satrec

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import breakup_validation as V                                            # noqa: E402
from observatory import breakup_detect as D                               # noqa: E402
from observatory import config as C                                       # noqa: E402

DAYS = (3, 10, 30)
LOOKBACK = 35                       # days before the cut-off in which an object counts as newly catalogued
MIN_LAUNCH = 5                      # objects of one launch for it to count as a deployment
MAX_NUMBER, SIX_DIGITS = 79999, (100000, 199999)       # 80000 to 99999 are analyst numbers
SIX_DIGITS_FROM = pd.Timestamp("2026-06-01")            # the catalogue went from 69999 to 100000 in mid-2026
NO_MASS_CSV = V.EVENTS_CSV.with_name("breakup_events_no_mass.csv")
TIME_NOTE = {13552: "published time is itself a pinch-point estimate: agreement shows consistency, not accuracy",
             100472: "published time is that of the detection by radar, not of the break-up"}
OUT = V.OUT / "detect_events.json"
FIELDS = "NORAD_CAT_ID,OBJECT_ID,OBJECT_TYPE,EPOCH,CREATION_DATE,TLE_LINE1,TLE_LINE2"


# ---------------------------------------------------------------- queries
def newest_number_path(day, span=(1, MAX_NUMBER)):
    """The highest catalogue number in use on a day: anything above it was catalogued later."""
    return (f"class/gp_history/NORAD_CAT_ID/{span[0]}--{span[1]}/EPOCH/{day - pd.Timedelta(days=1):%Y-%m-%d}--{day:%Y-%m-%d}/"
            "predicates/NORAD_CAT_ID/orderby/NORAD_CAT_ID%20desc/limit/1/format/json")


def new_objects_path(first, last, start, end):
    return (f"class/gp_history/NORAD_CAT_ID/{first}--{last}/EPOCH/{start:%Y-%m-%d}--{end:%Y-%m-%d}/"
            "predicates/NORAD_CAT_ID,OBJECT_ID/distinct/true/orderby/NORAD_CAT_ID%20asc/format/json")


def candidate_paths(pinch):
    """Objects near the pinch orbit in the three days before it. The node range allows for its drift."""
    t = pinch["t"]
    a, b = t - pd.Timedelta(days=3), t + pd.Timedelta(days=1)
    half = 8 + 3 * abs(pinch["node_rate_deg_day"])
    lo, hi = pinch["node_deg"] - half, pinch["node_deg"] + half
    spans = [(0, 360)] if half >= 180 else [(lo % 360, 360), (0, hi % 360)] if lo < 0 or hi > 360 else [(lo, hi)]
    return [(f"class/gp_history/EPOCH/{a:%Y-%m-%d}--{b:%Y-%m-%d}/INCLINATION/{max(pinch['inc_deg'] - 6, 0):.1f}--"
             f"{min(pinch['inc_deg'] + 6, 180):.1f}/RA_OF_ASC_NODE/{x:.1f}--{y:.1f}/PERIAPSIS/%3C{pinch['alt_km'] + 170:.0f}/"
             f"APOAPSIS/%3E{pinch['alt_km'] - 170:.0f}/predicates/{FIELDS}/orderby/NORAD_CAT_ID%20asc/format/json") for x, y in spans]


def history_path(ids, t, end):
    a = t - pd.Timedelta(days=10)
    return (f"class/gp_history/NORAD_CAT_ID/{','.join(map(str, ids))}/EPOCH/{a:%Y-%m-%d}--{end:%Y-%m-%d}/predicates/{FIELDS}/"
            "orderby/EPOCH%20asc/format/json")


class WithCreationDate:
    """Lets breakup_validation.first_element_sets ask for the publication date as well."""

    def __init__(self, st):
        self.st = st

    def query(self, path):
        return self.st.query(path.replace("EPOCH,TLE_LINE1", "EPOCH,CREATION_DATE,TLE_LINE1"))


# ---------------------------------------------------------------- what was public when
def table(rows):
    d = pd.DataFrame([dict(norad=int(r["NORAD_CAT_ID"]), object_id=r.get("OBJECT_ID") or "",
                           debris=(r.get("OBJECT_TYPE") or "").upper() == "DEBRIS", epoch=r["EPOCH"],
                           created=r.get("CREATION_DATE"), l1=r["TLE_LINE1"], l2=r["TLE_LINE2"]) for r in rows],
                     columns=["norad", "object_id", "debris", "epoch", "created", "l1", "l2"])
    d["epoch"], d["created"] = pd.to_datetime(d.epoch, format="ISO8601"), pd.to_datetime(d.created, format="ISO8601")
    return d


def published(d):
    """(when each set became public, whether that had to be assumed). Creation dates of sets that were loaded
    into the archive again much later say nothing: if the typical delay is over 5 days, epoch + 1 day is used."""
    delay = (d.created - d.epoch) / pd.Timedelta(days=1)
    if len(d) and not delay.median() <= 5:
        return d.epoch + pd.Timedelta(days=1), True
    return d.created.fillna(d.epoch + pd.Timedelta(days=1)), False


def new_number_spans(st, start, end):
    """Ranges of catalogue numbers given out after `start`."""
    top = st.query(newest_number_path(start, SIX_DIGITS)) if start >= SIX_DIGITS_FROM else []
    if top:
        return [(int(top[0]["NORAD_CAT_ID"]) + 1, SIX_DIGITS[1])]
    top = st.query(newest_number_path(start))
    if not top:
        raise ValueError(f"no element sets around {start:%Y-%m-%d}")
    return [(int(top[0]["NORAD_CAT_ID"]) + 1, MAX_NUMBER)] + ([SIX_DIGITS] if end >= SIX_DIGITS_FROM else [])


def load_events():
    """The events table, then the events without a parent mass."""
    extra = pd.read_csv(NO_MASS_CSV)
    if list(extra.columns) != V.EVENT_COLUMNS:
        raise ValueError(f"{NO_MASS_CSV.name}: columns must be {V.EVENT_COLUMNS}")
    extra["event_utc"] = pd.to_datetime(extra.event_utc, utc=True).dt.tz_localize(None)
    return pd.concat([V.load_events(), extra], ignore_index=True)


def new_objects(st, event, last_day):
    """First element set of every object catalogued from 35 days before the event to its last_day."""
    start, end = event - pd.Timedelta(days=LOOKBACK), event + pd.Timedelta(days=last_day + 1)
    spans = new_number_spans(st, start, end)
    ids = sorted({int(r["NORAD_CAT_ID"]) for a, b in spans for r in st.query(new_objects_path(a, b, start, end))})
    d = table(list(V.first_element_sets(WithCreationDate(st), ids).values()))
    if d.empty:
        raise ValueError("no newly catalogued objects")
    d["public"], assumed = published(d)
    return d, assumed


def pinch_orbit(det, sats):
    """Orbit of the mean fragment at the pinch: what the parent search is centred on."""
    M = [sats[i] for i in det.members]
    el = np.array([(s.im, s.Om, s.nodedot) for s in M if s.sgp4_tsince((det.jd - D.epoch_of(s)) * 1440)[0] == 0])
    node = np.arctan2(np.median(np.sin(el[:, 1])), np.median(np.cos(el[:, 1])))
    return dict(t=det.t_utc, alt_km=det.place["alt_km"], inc_deg=float(np.degrees(np.median(el[:, 0]))),
                node_deg=float(np.degrees(node) % 360), node_rate_deg_day=float(np.degrees(np.median(el[:, 2])) * 1440))


def parent_history(st, dets, sats, cutoff, assumed):
    """Element sets, public at the cut-off, of the possible parents of all detections: first everything near
    the pinch orbit, then ten days of history of the ten best."""
    parts = []
    for det in dets:
        o = pinch_orbit(det, sats)
        near = table([r for q in candidate_paths(o) for r in st.query(q)])
        near = near[_public(near, assumed) <= cutoff]
        if near.empty:
            continue
        parts.append(near)
        v = D.velocities_at([sats[i] for i in det.members], det.jd, _place_teme(det, sats))
        f = dict(jd=det.jd, c=_place_teme(det, sats), p=_AtOnce(det, sats))
        s, _ = D.parent_scores(near.drop_duplicates(["norad", "l1"]), f, np.zeros(1, int), v[np.isfinite(v).all(axis=1)])
        best = s.norad.head(10).astype(int).tolist()
        if best:
            h = table(st.query(history_path(best, det.t_utc, cutoff)))
            parts.append(h[_public(h, assumed) <= cutoff])
    if not parts:
        return None
    return pd.concat(parts).drop_duplicates(["norad", "l1"]).reset_index(drop=True)


def _public(d, assumed):
    return d.epoch + pd.Timedelta(days=1) if assumed else d.created.fillna(d.epoch + pd.Timedelta(days=1))


def _place_teme(det, sats):
    r, _, ok = D.states([sats[i] for i in det.members], det.jd)
    return np.median(r[ok[:, 0], 0], axis=0)


class _AtOnce:
    """The pinch at its best time only, with a generous 30 km of uncertainty: enough to shortlist parents."""

    def __init__(self, det, sats):
        self.jd, self.c, self.cov = np.array([det.jd]), _place_teme(det, sats)[None], np.eye(3)[None] * 30.0 ** 2


# ---------------------------------------------------------------- one event, one cut-off
def launch(object_id):
    return str(object_id)[:8]


def judge(det, d, event):
    """Compare one detection with the documented event. Only here are designators and types looked at."""
    who = Counter(launch(d.object_id.iloc[i]) for i in det.members)
    main, k = who.most_common(1)[0]
    err = (det.t_utc - event.event_utc).total_seconds() / 60
    top = det.parents.head(3)
    debris = d.debris.iloc[det.members].mean()                 # a launch that broke up also deployed satellites
    row = dict(is_event=main == event.intl_designator_prefix and debris > 0.5, main_launch=main, share_of_main_launch=k / len(det.members),
               alarm=det.alarm, log_lr=det.log_lr, members=len(det.members), t_utc=str(det.t_utc), t_lo=str(det.t_lo), t_hi=str(det.t_hi),
               windows=[[str(a), str(b), s] for a, b, s in det.windows[:5]], place=det.place, type_probability=det.p_type,
               bunching=det.bunching, dv=det.dv, p_not_in_catalogue=det.p_not_in_catalogue,
               parents=[dict(norad=int(p.norad), probability=float(p.probability), miss_km=float(p.miss_km),
                             post_event_change=float(p.post_event_change)) for p in top.itertuples()])
    if row["is_event"]:
        rank = np.flatnonzero(det.parents.norad.to_numpy() == event.parent_norad)
        row.update(time_error_min=err, interval_covers=bool(det.t_lo <= event.event_utc <= det.t_hi),
                   parent_rank=int(rank[0]) + 1 if len(rank) else None,
                   parent_probability=float(det.parents.probability.iloc[rank[0]]) if len(rank) else 0.0,
                   type_right=(det.p_type["explosion"] > det.p_type["collision"]) == (event.kind == "explosion"))
    return row


def at_cutoff(st, event, new, assumed, days):
    cutoff = event.event_utc + pd.Timedelta(days=days)
    d = new[(new.public <= cutoff) & (new.epoch > cutoff - pd.Timedelta(days=LOOKBACK))].reset_index(drop=True)
    of_event = (d.object_id.map(launch) == event.intl_designator_prefix) & d.debris & (d.norad != event.parent_norad)
    out = dict(days=days, new_objects=len(d), fragments_public=int((of_event & (d.epoch > event.event_utc)).sum()))
    sats = [Satrec.twoline2rv(a, b) for a, b in zip(d.l1, d.l2)]
    args = dict(lookback_days=float(LOOKBACK), jd_end=D.to_jd(cutoff), max_events=20)
    dets = D.detect(sats, **args) if len(sats) >= D.MIN_MEMBERS else []
    alarms = [x for x in dets if x.alarm]
    if alarms:
        hist = parent_history(st, alarms, sats, cutoff, assumed)
        dets = D.detect(sats, hist, **args)                    # same seed, same detections, now with parents
    rows = [judge(x, d, event) for x in dets]
    n = d.object_id.map(launch).value_counts()
    ordinary = [x for x in n[n >= MIN_LAUNCH].index if x != event.intl_designator_prefix]
    out.update(detected=any(r["is_event"] and r["alarm"] for r in rows), detections=rows, ordinary_launches=ordinary,
               launches_with_false_alarm=sorted({r["main_launch"] for r in rows if r["alarm"] and not r["is_event"]}))
    return out


def run(events, st, days=DAYS, out=OUT, fresh=False):
    out = Path(out)
    old = json.loads(out.read_text()) if out.exists() and not fresh else {}
    doc, failed = old.get("events", {}), old.get("not_run", {})
    for event in events.itertuples(index=False):
        V.log("event", event.name)
        failed.pop(event.name, None)
        try:
            new, assumed = new_objects(st, event.event_utc, max(days))
            res = [at_cutoff(st, event, new, assumed, n) for n in days]
        except (ValueError, RuntimeError) as ex:              # no data, or Space-Track gave up; the others can run
            V.log("  not run:", ex)
            failed[event.name] = str(ex)[:300]
            save(doc, failed, out)
            continue
        doc[event.name] = dict(event_utc=str(event.event_utc) + "Z", time_note=TIME_NOTE.get(int(event.parent_norad)),
                               parent_norad=int(event.parent_norad), kind=event.kind, source_url=event.source_url,
                               publication_dates_assumed=bool(assumed), after_days=res)
        for r in res:
            hit = next((x for x in r["detections"] if x["is_event"] and x["alarm"]), None)
            V.log(f"  {r['days']} d: {r['fragments_public']} fragments among {r['new_objects']} new objects; " + (
                f"estimated {hit['t_utc'][:19]} (90%: {hit['t_lo'][:19]} to {hit['t_hi'][:19]}), published {event.event_utc}, "
                f"difference {hit['time_error_min']:+.1f} min; parent rank {hit['parent_rank']} (p = {hit['parent_probability']:.2f})"
                if hit else "not found")
                + f"; false alarms on {len(r['launches_with_false_alarm'])} of {len(r['ordinary_launches'])} launches")
        save(doc, failed, out)
    return save(doc, failed, out)


def save(doc, failed, out):
    """Everything so far, with the totals over all events. Each launch counts once; launches that had a
    documented break-up are not ordinary."""
    documented = set(load_events().intl_designator_prefix)
    seen, wrong, total = set(), set(), {}
    for e in doc.values():
        for r in e["after_days"]:
            seen |= set(r["ordinary_launches"]) - documented
            wrong |= set(r["launches_with_false_alarm"]) - documented
            t = total.setdefault(str(r["days"]), dict(events=0, enough_fragments=0, detected=0))
            t["events"] += 1
            t["enough_fragments"] += r["fragments_public"] >= D.MIN_MEMBERS
            t["detected"] += r["detected"]
    text = json.dumps(C.clean_json(dict(
        source="Space-Track gp_history (element sets not included)", summary=total, ordinary_launches=len(seen),
        alarms_on_ordinary_launches=sorted(wrong & seen), other_alarms=sorted(wrong - seen), not_run=failed, events=doc)),
        indent=1, allow_nan=False)
    V.check_derived_only(text, pd.DataFrame())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    return json.loads(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", nargs="*", help="only events whose name contains one of these")
    ap.add_argument("--days", nargs="*", type=int, default=list(DAYS))
    ap.add_argument("--fresh", action="store_true", help="do not add to the results of earlier runs")
    ap.add_argument("--print-queries", action="store_true", help="print the fixed query URLs and stop (no network)")
    a = ap.parse_args(argv)
    ev = load_events()
    if a.events:
        ev = ev[[any(w.lower() in n.lower() for w in a.events) for n in ev.name]]
        if ev.empty:
            ap.error("no event matches")
    if a.print_queries:
        for e in ev.itertuples():
            s = e.event_utc - pd.Timedelta(days=LOOKBACK)
            span = SIX_DIGITS if s >= SIX_DIGITS_FROM else (1, MAX_NUMBER)
            print(f"# {e.name}", V.BASE_QUERY + newest_number_path(s, span), V.BASE_QUERY + new_objects_path(
                "{number + 1}", span[1], s, e.event_utc + pd.Timedelta(days=max(a.days) + 1)), sep="\n")
        return
    st = V.CachedSpaceTrack(V.OUT / "cache")
    try:
        doc = run(ev, st, a.days, fresh=a.fresh)
    finally:
        st.close()
    missed = [n for n in ev.name if n in doc["not_run"]]
    if missed:
        raise SystemExit(f"not run: {', '.join(missed)}")


if __name__ == "__main__":
    main()
