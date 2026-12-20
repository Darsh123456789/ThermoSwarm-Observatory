"""Private alerting: after the daily run, open an issue in this private repository when something
needs attention (GitHub then notifies the owner by e-mail and in the app). Nothing is posted publicly.

Triggers: Storm Watch level above 'normal'; any approach with collision probability >= 1e-4
(nominal, storm-aware, worst-case or physics-based); course deviations not explained by the
atmosphere; possible impacts, fragmentations, releases."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEED = ROOT / "docs" / "feed" / "sentinel.json"


def main():
    if not FEED.exists():
        return 0
    f = json.loads(FEED.read_text())
    lines, urgent = [], False
    sw = f.get("storm_watch") or {}
    if sw.get("level") and sw["level"] not in ("normal", "none", "quiet"):
        urgent = True
        sc = sw.get("scenario") or {}
        lines.append(f"**Storm Watch: {sw['level']}** (forecast Kp {sc.get('kp')}, {sc.get('cls')}).")
    hi = [e for e in f.get("events", []) if max([x for x in (e.get("pc_nominal"), e.get("pc_storm"), e.get("pc_max"),
                                                              e.get("pc_phys")) if x is not None] or [0]) >= 1e-4]
    if hi:
        urgent = True
        lines.append(f"**{len(hi)} approaches with collision probability >= 1e-4** in the next 72 h:")
        def g(x):
            return "" if x is None else f"{x:.1e}"
        tab = ["| Objects | TCA (UTC) | Miss (km) | Pc nominal | Pc storm-aware | Pc physics |", "|---|---|---|---|---|---|"]
        for e in sorted(hi, key=lambda e: -(e.get("pc_max") or 0))[:15]:
            tab.append(f"| {e['i']} {e.get('name_i', '')} / {e['j']} {e.get('name_j', '')} | {e['tca']} | "
                       f"{e['miss_km']:.3f} | {g(e.get('pc_nominal'))} | {g(e.get('pc_storm'))} | {g(e.get('pc_phys'))} |")
        lines.append("\n".join(tab))
    al = f.get("alerts", {})
    dev = [d for d in al.get("deviations", []) if not str(d.get("cause", "")).startswith("atmosphere")]
    if dev:
        urgent = True
        lines.append(f"**{len(dev)} objects left their predicted course** (not explained by the atmosphere):")
        for d in dev[:20]:
            lines.append(f"- {d['norad']} at {d['alt_km']} km: {d.get('cause')} (confidence {d.get('confidence')}), "
                         f"along-track offset {d['d_rtn_km'][1]:.2f} km, {d['z_max']:.1f} sigma")
    un = al.get("unseen", {})
    for k, lab in (("impacts", "possible debris impacts"), ("releases", "possible releases"),
                   ("populations", "hidden-population candidates")):
        if un.get(k):
            urgent = True
            lines.append(f"**{len(un[k])} {lab}.**")
    if al.get("fragmentations"):
        urgent = True
        lines.append(f"**{len(al['fragmentations'])} possible fragmentations.**")
    if not urgent:
        print("nothing to alert")
        return 0
    body = "\n\n".join([f"Daily run {f.get('generated')} (source: {f.get('source')}).", *lines,
                        "Full feed: docs/feed/sentinel.json in this repository."])
    title = f"Observatory alert {str(f.get('generated'))[:10]}"
    if os.environ.get("GITHUB_ACTIONS"):
        subprocess.run(["gh", "label", "create", "alert", "--color", "B60205", "--force"], check=False)
        r = subprocess.run(["gh", "issue", "list", "--label", "alert", "--state", "open", "--json", "number,title"],
                           capture_output=True, text=True, check=False)
        same = [i for i in (json.loads(r.stdout or "[]")) if i["title"] == title]
        if same:            # one issue per day: a re-run updates it
            subprocess.run(["gh", "issue", "edit", str(same[0]["number"]), "--body", body], check=False)
        else:
            subprocess.run(["gh", "issue", "create", "--title", title, "--body", body, "--label", "alert"], check=False)
    else:
        print(title)
        print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
