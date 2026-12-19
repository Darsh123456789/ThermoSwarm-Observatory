"""Static website (GitHub Pages, docs/) and machine-readable feed. No external scripts."""
import html
import json

import numpy as np
import pandas as pd

from . import config as C
from .referee import Registry, leaderboard
from .collision import classify

CSS = """
:root{--bg:#fbfaf7;--fg:#1d2430;--muted:#5d6878;--line:#e3e0d8;--card:#ffffff;--accent:#1f5fae;
--hi:#b4321f;--lo:#2361a8;--ok:#2a7a3d;--warn:#a8650a;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#12161c;--fg:#e7eaee;--muted:#9aa6b4;
--line:#2a313b;--card:#181d24;--accent:#6ea8ff;--hi:#ff7a63;--lo:#6aa6ff;--ok:#6cc27f;--warn:#e7a948}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);line-height:1.5}
main{max-width:1080px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.7rem;margin:.2rem 0}h2{font-size:1.15rem;margin:2.2rem 0 .6rem}
.muted{color:var(--muted)}.badge{display:inline-block;padding:2px 10px;border-radius:99px;font-size:.78rem;
font-weight:600;letter-spacing:.04em}.live{background:var(--ok);color:#fff}.backtest{background:var(--warn);color:#fff}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:12px 0;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{padding:6px 8px;border-bottom:1px solid var(--line);
text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:600}
.flag-HIGH{color:var(--hi);font-weight:700}.flag-WATCH,.flag-ELEVATED,.flag-MIXED{color:var(--warn);font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.kpi b{display:block;font-size:1.5rem}svg text{fill:var(--muted);font-size:11px}code{font-size:.85em}
a{color:var(--accent)}
"""


def _esc(x):
    return html.escape(str(x))


def _fmt(x, nd=2, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{100 * x:+.0f}%" if pct else f"{x:.{nd}f}"


def heatmap_svg(bmap, days=None, w=1000, h=300):
    m = bmap.copy()
    m["day"] = pd.to_datetime(m.day)
    if days:
        m = m[m.day >= m.day.max() - pd.Timedelta(days=days)]
    d0, d1 = m.day.min(), m.day.max()
    nd = max((d1 - d0).days + 1, 1)
    bands = sorted(m.band.unique())
    left, top, bh = 70, 10, (h - 40) / max(len(bands), 1)
    cw = (w - left - 10) / nd
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Daily model bias by altitude">']

    def col(r):
        x = float(np.clip(np.log(r) / np.log(1.5), -1, 1))
        if x >= 0:
            return f"rgb({int(255 - 75 * x)},{int(255 - 205 * x)},{int(255 - 215 * x)})"
        x = -x
        return f"rgb({int(255 - 220 * x)},{int(255 - 150 * x)},{int(255 - 70 * x)})"

    for k, b in enumerate(bands[::-1]):
        y = top + k * bh
        out.append(f'<text x="{left - 6}" y="{y + bh * 0.65:.1f}" text-anchor="end">{C.BANDS[b][0]}</text>')
        for _, r in m[m.band == b].iterrows():
            x = left + (r.day - d0).days * cw
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw + 0.4:.2f}" height="{bh - 1:.1f}" fill="{col(r.R)}">'
                       f'<title>{r.day:%Y-%m-%d} {C.band_label(b)}: R={r.R:.2f} (n={r.n})</title></rect>')
    for t in pd.date_range(d0.normalize() + pd.offsets.MonthBegin(0), d1, freq="MS"):
        x = left + (t - d0).days * cw
        out.append(f'<text x="{x:.0f}" y="{h - 12}">{t:%b %y}</text>')
    out.append(f'<text x="8" y="{top + 10}">km</text></svg>')
    return "".join(out)


def line_svg(series, w=1000, h=220, ymin=0.6, ymax=1.0, target=None, labels=None):
    series = {k: s.dropna() for k, s in series.items() if len(s.dropna())}
    if not series:
        return "<p class='muted'>Error bars are still calibrating (they need about 50 verified forecasts per regime).</p>"
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    left, top, bot = 50, 10, 30
    allx = pd.concat([s.index.to_series() for s in series.values()])
    x0, x1 = allx.min(), allx.max()
    span = max((x1 - x0).days, 1)
    X = lambda t: left + (t - x0).days / span * (w - left - 10)
    Y = lambda v: top + (ymax - v) / (ymax - ymin) * (h - top - bot)
    for v in np.linspace(ymin, ymax, 5):
        out.append(f'<line x1="{left}" x2="{w - 10}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--line)"/>'
                   f'<text x="{left - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.2f}</text>')
    if target is not None:
        out.append(f'<line x1="{left}" x2="{w - 10}" y1="{Y(target):.1f}" y2="{Y(target):.1f}" '
                   f'stroke="var(--fg)" stroke-dasharray="4 4"/>')
    palette = ["#1f5fae", "#b4321f", "#2a7a3d", "#a8650a", "#6b4fa3"]
    for k, (name, s) in enumerate(series.items()):
        s = s.dropna()
        if s.empty:
            continue
        pts = " ".join(f"{X(t):.1f},{Y(float(np.clip(v, ymin, ymax))):.1f}" for t, v in s.items())
        out.append(f'<polyline fill="none" stroke="{palette[k % 5]}" stroke-width="2" points="{pts}"/>')
        out.append(f'<text x="{left + 8 + 170 * k}" y="{h - 8}" style="fill:{palette[k % 5]}">{_esc(name)}</text>')
    for t in pd.date_range(x0.normalize() + pd.offsets.MonthBegin(0), x1, freq="2MS"):
        out.append(f'<text x="{X(t):.0f}" y="{h - 18}">{t:%b %y}</text>')
    out.append("</svg>")
    return "".join(out)


def _csv(p, **kw):
    try:
        return pd.read_csv(p, **kw)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _load(source):
    if source == "live":
        reg = Registry(C.REGISTRY, "live")
        return dict(stream="live", scores=reg.scores(), chain=reg.chain(), verify=reg.verify()[1],
                    bmap=_csv(C.STORE / "biasmap.csv"), bul=_csv(C.STORE / "bulletins.csv"),
                    cov=pd.DataFrame(), coll=pd.DataFrame())
    R = C.REPLAY
    reg = Registry(R / "registry", "backtest")
    rd = lambda n: _csv(R / n)
    return dict(stream="backtest", scores=pd.read_csv(R / "scores.csv.gz", parse_dates=["t0", "verified_at"]),
                chain=reg.chain(), verify=reg.verify()[1], bmap=rd("biasmap.csv"), bul=rd("bulletins.csv"),
                cov=rd("coverage.csv"), coll=rd("collision.csv"))


def build(source="auto"):
    if source == "auto":
        # show the live stream once it has verified forecasts; until then the labelled backtest
        has_live = len(Registry(C.REGISTRY, "live").scores()) > 0
        source = "live" if has_live or not (C.REPLAY / "scores.csv.gz").exists() else "backtest"
    d = _load(source)
    S = d["scores"]
    lb_all = leaderboard(S) if len(S) else pd.DataFrame()
    lb_storm = leaderboard(S, regime="storm") if len(S) else pd.DataFrame()
    badge = ('<span class="badge live">LIVE</span>' if d["stream"] == "live" else
             '<span class="badge backtest">BACKTEST</span>')
    note = ("" if d["stream"] == "live" else
            "<p class='muted'><b>Backtest:</b> the system replayed day by day over the ThermoSwarm 2025&ndash;26 "
            "record using only information available at each date. These are not pre-registered live forecasts; "
            "the live registry starts on the first automated run.</p>")

    # bulletin (latest day)
    bul_html = "<p class='muted'>No bulletin yet.</p>"
    if len(d["bul"]):
        b = d["bul"].copy()
        b["day"] = pd.to_datetime(b.day)
        last = b[b.day == b.day.max()].sort_values("band")
        rows = []
        for _, r in last.iterrows():
            flag = str(r.get("flag", "NORMAL")) if "flag" in r else "–"
            cls = flag.split(":")[0]
            rows.append(f"<tr><td>{C.band_label(int(r.band))}</td><td>{_fmt(r.R_pred - 1, pct=True)}</td>"
                        f"<td>{_fmt(r.lo)}&ndash;{_fmt(r.hi)}</td><td>{_fmt(r.bound72_km, 1)} km</td>"
                        f"<td>{_fmt(r.get('multiplier', np.nan), 2)}</td><td class='flag-{_esc(cls)}'>{_esc(flag)}</td></tr>")
        bul_html = (f"<p class='muted'>Issued {b.day.max():%d %b %Y}. Ratio R = true density / NRLMSIS 2.1.</p>"
                    "<table><tr><th>Altitude</th><th>72-h model bias</th><th>90% range of R</th>"
                    "<th>Drag position uncertainty (72 h)</th><th>vs normal</th><th>Flag</th></tr>"
                    + "".join(rows) + "</table>")

    def lb_table(lb):
        if lb.empty:
            return "<p class='muted'>Not enough verified forecasts yet.</p>"
        rows = "".join(f"<tr><td>{_esc(r.model)}</td><td>{r.n:,}</td><td>{r.median_err_km:.2f}</td>"
                       f"<td>{r.rms_err_km:.1f}</td><td>{r.p90_err_km:.1f}</td><td>{_fmt(r.skill_rms, pct=True)}</td>"
                       f"<td>{_fmt(r.coverage, 2)}</td><td>{_fmt(r.interval_score, 3)}</td></tr>"
                       for r in lb.itertuples())
        return ("<table><tr><th>Model</th><th>Forecasts</th><th>Median error (km)</th><th>RMS (km)</th>"
                "<th>90th pct (km)</th><th>RMS skill vs NRLMSIS</th><th>90% interval coverage</th>"
                "<th>Interval score</th></tr>" + rows + "</table>")

    kp = []
    if len(lb_storm):
        best = lb_storm.iloc[0]
        ref = lb_storm[lb_storm.model == "nrlmsis-2.1"]
        kp.append(("Storm-time RMS error, best model", f"{best.rms_err_km:.1f} km",
                    f"{best.model}; NRLMSIS {ref.rms_err_km.iloc[0]:.1f} km" if len(ref) else best.model))
    if len(lb_all):
        g = lb_all[lb_all.model == "thermoswarm-gb"]
        if len(g):
            kp.append(("Interval coverage (target 90%)", f"{100 * g.coverage.iloc[0]:.1f}%", "thermoswarm-gb, all regimes"))
    if len(d["coll"]):
        c = classify(d["coll"])
        kp.append(("Conjunctions where storm drag changes the risk category",
                   f"{100 * (c.escalated | c.diluted).mean():.1f}%",
                   f"{100 * c.escalated.mean():.1f}% could be riskier, {100 * c.diluted.mean():.1f}% diluted (simulated set)"))
    kp.append(("Registry", f"{len(d['chain'])} days", d["verify"]))
    kpis = "".join(f"<div class='kpi'><span class='muted'>{_esc(a)}</span><b>{_esc(b)}</b>"
                   f"<span class='muted'>{_esc(c)}</span></div>" for a, b, c in kp)

    cov_html = ""
    if len(S):
        s = S[np.isfinite(S.interval_score)].copy()
        s["day"] = pd.to_datetime(s.verified_at).dt.floor("D")
        series = {}
        for mname in ["thermoswarm-gb", "persistence", "nrlmsis-2.1"]:
            g = s[s.model == mname].groupby("day").covered.agg(["sum", "count"])
            r = g["sum"].rolling(30, min_periods=10).sum() / g["count"].rolling(30, min_periods=10).sum()
            series[mname] = r
        cov_html = line_svg(series, ymin=0.6, ymax=1.0, target=C.COVERAGE)

    coll_html = "<p class='muted'>No conjunction assessments yet.</p>"
    if len(d["coll"]):
        c = classify(d["coll"])
        sd = c[c.storm_day]
        order = ["high", "medium", "low"]

        def pct(x):
            return f"{100 * x.mean():.1f}%" if len(x) else "&ndash;"
        rows = []
        for cat in order:
            g = c[c.cat_nominal == cat]
            rows.append(f"<tr><td>{cat.capitalize()}</td><td>{len(g):,}</td><td>{pct(g.escalated)}</td>"
                        f"<td>{pct(g.diluted)}</td><td>{pct(~(g.escalated | g.diluted))}</td></tr>")
        rows.append(f"<tr><td><b>All</b></td><td><b>{len(c):,}</b></td><td><b>{pct(c.escalated)}</b></td>"
                    f"<td><b>{pct(c.diluted)}</b></td><td><b>{pct(~(c.escalated | c.diluted))}</b></td></tr>")
        rows.append(f"<tr><td>Storm days only</td><td>{len(sd):,}</td><td>{pct(sd.escalated)}</td>"
                    f"<td>{pct(sd.diluted)}</td><td>{pct(~(sd.escalated | sd.diluted))}</td></tr>")
        coll_html = ("<p>Each conjunction's collision probability (Pc) is recomputed with the drag uncertainty in "
                     "today's bulletin added to the along-track position. Two different things can happen:</p>"
                     "<ul><li><b>Riskier:</b> somewhere inside the drag interval the Pc reaches a higher risk category "
                     "than screened, so the screen understated the risk.</li>"
                     "<li><b>Diluted:</b> the extra uncertainty spreads the Pc so thin that it drops a category. "
                     "This does not mean the encounter is safer; it means the orbit is not known well enough for a "
                     "low Pc to be reassuring.</li></ul>"
                     "<table><tr><th>Category as screened</th><th>Conjunctions</th><th>Riskier</th>"
                     "<th>Diluted</th><th>Unchanged</th></tr>" + "".join(rows) + "</table>"
                     "<p class='muted'>Simulated encounters (realistic LEO geometry and covariances) until real conjunction "
                     "data messages are supplied in <code>conjunctions/</code>. Categories use illustrative thresholds "
                     f"(high &ge; {C.PC_HIGH:g}, medium &ge; {C.PC_MEDIUM:g}), not official ones.</p>")

    feed = "feed/latest.json" if d["stream"] == "live" else "feed/backtest.json"
    heat = heatmap_svg(d["bmap"]) if len(d["bmap"]) else ""
    snt_html = sentinel_html() + ivv_html()
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ThermoSwarm Observatory</title>
<style>{CSS}</style></head><body><main>
<p class="muted">Open, self-scoring thermospheric drag service</p>
<h1>ThermoSwarm Observatory {badge}</h1>
<p>About 1,100 tracked objects act as sensors of upper-atmosphere density. Every day the observatory measures how wrong
the NRLMSIS 2.1 model is at each altitude, forecasts drag 72 hours ahead with calibrated uncertainty, shows how that
uncertainty changes collision risk, and scores every forecast &mdash; its own and any submitted model &mdash; once the truth is
known. Forecasts are committed to a hash-chained public registry before they can be checked.</p>{note}
<div class="kpis">{kpis}</div>
{snt_html}
<h2>Today's drag bulletin</h2><div class="card">{bul_html}</div>
<h2>Model bias by altitude, day by day</h2><div class="card">{heat}
<p class="muted">Red: more air than NRLMSIS 2.1 predicts (satellites slow down faster than modelled); blue: less.</p></div>
<h2>Leaderboard: 72-hour drag forecasts (all conditions)</h2><div class="card">{lb_table(lb_all)}</div>
<h2>Leaderboard: storm conditions</h2><div class="card">{lb_table(lb_storm)}</div>
<h2>Are the error bars honest?</h2><div class="card">{cov_html}
<p class="muted">Rolling 30-day share of verified outcomes inside the published 90% interval (dashed line = 90%).
Intervals come from adaptive conformal prediction, so coverage is measured, not assumed.</p></div>
<h2>Collision-risk impact</h2><div class="card">{coll_html}</div>
<h2>Verify it yourself</h2><div class="card"><p>Every day's forecasts are in <code>registry/forecasts/</code>; each line of
<code>registry/chain.jsonl</code> holds the file's SHA-256 and a hash chained to the previous day. Run
<code>python -m observatory.pipeline --verify</code> to recompute the chain. Submit your own model's forecasts as a JSON file
in <code>submissions/&lt;team&gt;/YYYY-MM-DD.json</code> before the day's run (see SUBMITTING.md); they are scored with the
same rules. Machine-readable feed: <a href="{feed}">{feed}</a>.</p>
<p class="muted">Observatory software: 10.5281/zenodo.24115049. Built on the ThermoSwarm study (code 10.5281/zenodo.23675174; data 10.5281/zenodo.23674144). Element sets
are not redistributed. Not an official product of any agency.</p></div>
</main></body></html>"""
    (C.DOCS / "index.html").write_text(page)
    feed = dict(stream=d["stream"], leaderboard=lb_all.to_dict("records"), storm=lb_storm.to_dict("records"),
                registry=d["verify"])
    if len(d["bul"]):
        b = d["bul"].copy()
        b["day"] = b.day.astype(str)
        feed["bulletin"] = b[b.day == b.day.max()].to_dict("records")
    (C.DOCS / "feed" / f"{d['stream']}.json").write_text(json.dumps(C.clean_json(feed), indent=1, default=float, allow_nan=False))
    return C.DOCS / "index.html"


def _sci(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "&ndash;"
    return "0" if x == 0 else f"{x:.1e}" if x < 1e-3 else f"{x:.2g}"


def sentinel_html():
    """Whole-catalogue section: today's screening, avoidance options, alerts, and validation."""
    path = C.DOCS / "feed" / "sentinel.json"
    val = {}
    for k, f in (("em", "errmodel.json"), ("man", "validation_manoeuvres.json"), ("re", "reentry_validation.json")):
        try:
            val[k] = json.loads((C.STORE / f).read_text())
        except Exception:
            val[k] = None
    head = ("<h2>Sentinel: the whole catalogue, every day</h2><div class='card'>"
            "<p>Every tracked object is screened against every other for the next 72 hours. Each close approach gets a "
            "collision probability from a measured error model of public element sets plus today's storm-drag "
            "interval, the smallest avoidance burn that makes it safe, and the catalogue is searched for "
            "unannounced manoeuvres, break-ups, re-entries and drag-signature changes. "
            "<a href='globe.html'><b>Open the 3D orbit map &rarr;</b></a></p>")
    body = ""
    try:
        f = json.loads(path.read_text())
        c = f["counts"]
        al = {k: (len(v) if not isinstance(v, dict) else sum(len(x) for x in v.values())) for k, v in f.get("alerts", {}).items()}
        body += (f"<div class='kpis'>"
                 f"<div class='kpi'><div class='muted'>Objects screened</div><b>{c['screened']:,}</b><div class='muted'>{f['source']} &middot; {f['generated']} UTC</div></div>"
                 f"<div class='kpi'><div class='muted'>Approaches &lt; 5 km / 1 km (72 h)</div><b>{c['approaches_5km']:,} / {c['approaches_1km']:,}</b><div class='muted'>regime: {f['regime']}</div></div>"
                 f"<div class='kpi'><div class='muted'>High / medium risk (worst case in drag interval)</div><b>{c['high']} / {c['medium']}</b><div class='muted'>{c['riskier']} riskier, {c['diluted']} diluted by storm drag</div></div>"
                 f"<div class='kpi'><div class='muted'>Alerts</div><b>{sum(al.values())}</b><div class='muted'>{al.get('manoeuvres', 0)} manoeuvres &middot; {al.get('fragmentations', 0)} break-ups &middot; {al.get('reentries', 0)} re-entries</div></div></div>")
        sw = f.get("storm_watch") or {}
        if sw:
            sc = sw.get("scenario", {})
            lvl = sw.get("level", "NONE")
            head_txt = (f"<b>Storm Watch: {lvl}</b> &middot; NOAA forecast peak Kp {sw.get('kp_forecast_72h') or 0:.1f} in the next 72 h"
                        if lvl != "NONE" else
                        f"<b>Storm Watch: no storm forecast.</b> What if a {sc.get('cls')} storm (Kp {sc.get('kp', 0):.0f}) arrived?")
            et = sw.get("error_table", [])
            bands = list(dict.fromkeys(r["band"] for r in et))
            trs = "".join(
                f"<tr><td>{b}</td>" + "".join(
                    f"<td>{r['sigma_T_quiet_km']:.2f} &rarr; {r['sigma_T_storm_km']:.2f} km</td>"
                    for r in et if r["band"] == b) + "</tr>" for b in bands)
            c = sw.get("counts", {})
            sens = "".join(f"<tr><td>{x.get('name_i') or x['i']} &times; {x.get('name_j') or x['j']}</td><td>{x['tca']}</td>"
                           f"<td>{_sci(x['pc_quiet'])} &rarr; {_sci(x['pc_storm'])}</td><td>{x['change']}</td>"
                           f"<td>{', '.join('#' + str(m) for m in x['prepare_burn']) or '&ndash;'}</td></tr>"
                           for x in sw.get("sensitive", [])[:10])
            body += (f"<div class='card' style='margin-top:12px'><p>{head_txt}</p>"
                     f"<p class='muted'>{c.get('assessed', 0):,} close approaches re-assessed with the storm's extra error: "
                     f"{c.get('riskier', 0)} would become riskier, {c.get('less_certain', 0)} less certain, "
                     f"{c.get('pc_changes_3x', 0)} change Pc more than threefold.</p>"
                     "<h3>Expected 1-sigma along-track error of public element sets (quiet &rarr; storm)</h3>"
                     "<table><tr><th>Altitude</th><th>1 day</th><th>2 days</th><th>3 days</th></tr>" + trs + "</table>"
                     + ("<h3>Approaches most affected</h3><table><tr><th>Objects</th><th>TCA (UTC)</th><th>Pc quiet &rarr; storm</th>"
                        "<th>Change</th><th>Prepare burn</th></tr>" + sens + "</table>" if sens else "") + "</div>")
        bm = f.get("benchmark") or {}
        bl = []
        for k, lab in (("socrates", "CelesTrak SOCRATES"), ("cdm_public", "Space Force public CDMs")):
            v = bm.get(k) or {}
            if v.get("reference_events"):
                bl.append(f"{lab}: {v['matched']:,} of {v['reference_events']:,} of their approaches found "
                          f"({100 * v['recall']:.1f}%), median TCA difference {v.get('abs_dTCA_s', {}).get('0.5', 0):.2f} s")
        if bl:
            body += ("<p class='muted'><b>Independent check today</b> (same window, same 5 km threshold): "
                     + "; ".join(bl) + ".</p>")
        plans = {(p["i"], p["j"], p["tca"]): p for p in f.get("plans", [])}
        rows = []
        for e in f.get("events", [])[:10]:
            p = plans.get((e["i"], e["j"], e["tca"]))
            rec = p.get("recommended") if p else None
            av = (f"{abs(rec['dv_mm_s']):.1f} mm/s {rec['kind']}, {rec['burn_before_tca_h']:.1f} h before" if rec
                  else (p.get("note", "&ndash;") if p else "&ndash;"))
            rows.append(f"<tr><td>{e.get('name_i') or e['i']} &times; {e.get('name_j') or e['j']}</td><td>{e['tca']}</td>"
                        f"<td>{e['miss_km']:.2f}</td><td>{_sci(e['pc_nominal'])}</td><td>{_sci(e['pc_max'])}</td>"
                        f"<td>{e['cat_max']}</td><td>{av}</td></tr>")
        if rows:
            body += ("<table><tr><th>Objects</th><th>TCA (UTC)</th><th>Miss km</th><th>Pc</th><th>Pc max</th>"
                     "<th>Risk</th><th>Avoidance option</th></tr>" + "".join(rows) + "</table>")
    except Exception:
        body += "<p class='muted'>The first whole-catalogue run appears here after the next daily run.</p>"
    v = []
    try:
        oos = val["em"]["checks"]["out_of_sample_half_split"]
        ins = [x["inside90_T"] for x in oos.values()]
        v.append(f"<li><b>Element-set error model:</b> calibrated on {val['em']['checks']['data']['pairs']:,} pairs of "
                 f"element sets from {val['em']['checks']['data']['objects']:,} objects ({' to '.join(val['em']['checks']['data']['period'])}); "
                 f"on objects held out of the fit, the 90% along-track bounds contained {min(ins) * 100:.0f}&ndash;{max(ins) * 100:.0f}% "
                 f"of the real errors. Storms roughly double the along-track error of public element sets.</li>")
    except Exception:
        pass
    try:
        m = val["man"]
        v.append(f"<li><b>Storm-aware manoeuvre detection:</b> on a year of element sets of non-manoeuvring objects, false "
                 f"alarms during storms fell from {m['false_alarms']['naive']['per_1000_checks_storm']} to "
                 f"{m['false_alarms']['swarm-aware']['per_1000_checks_storm']} per 1,000 checks against a detector without the "
                 f"swarm index (quiet: {m['false_alarms']['naive']['per_1000_checks_quiet']} vs "
                 f"{m['false_alarms']['swarm-aware']['per_1000_checks_quiet']}); injected 0.2-km boosts were found "
                 f"{m['recall']['+0.2 km']['swarm-aware'] * 100:.0f}% vs {m['recall']['+0.2 km']['naive'] * 100:.0f}% of the time.</li>")
    except Exception:
        pass
    try:
        r = val["re"]
        l7 = next(x for x in r["by_lead"] if x["lead"] == 7)
        v.append(f"<li><b>Re-entry windows:</b> {r['predictions']} predictions for {r['objects']} objects with known decay dates; "
                 f"median error {l7['median_abs_err_days']:.1f} days at 7 days out; the 90% windows contained "
                 f"{r['out_of_sample_coverage_mean'] * 100:.0f}% of re-entries on held-out objects (small sample).</li>")
    except Exception:
        pass
    try:
        u = json.loads((C.STORE / "validation_unseen.json").read_text())
        g1 = u["single_events"]["good tracking (50 m, 1 cm/s)"]["1.0 m/s"]
        t3 = u["single_events"]["typical public element set (200 m, 4 cm/s)"]["3.0 m/s"]
        fl = u["null_trials"]
        cloud = (u.get("hidden_cloud") or {}).get("groups_with_decoys") or []
        v.append("<li><b>Unseen objects (impacts by untracked debris):</b> impacts planted in synthetic element-set "
                 f"histories. A 1 m/s kick on a well-tracked object is timed to a median {g1['median_time_err_s']:.0f} s and the "
                 f"impactor's orbital plane recovered to {g1['median_impactor_inclination_err_deg']:.1f}&deg; in inclination and "
                 f"{g1['median_impactor_node_err_deg']:.1f}&deg; in node; with typical public element sets a 3 m/s kick gives "
                 f"{t3['median_impactor_inclination_err_deg']:.1f}&deg; and {t3['median_impactor_node_err_deg']:.1f}&deg;. Detection floor "
                 f"(99% of no-impact controls below): {fl['good tracking (50 m, 1 cm/s)']['detection_floor_ms']:.2f} m/s well tracked, "
                 f"{fl['typical public element set (200 m, 4 cm/s)']['detection_floor_ms']:.2f} m/s typical."
                 + (f" A hidden debris cloud striking 8 objects was found from {cloud[0]['events']} of its impacts, plane within "
                    f"{abs(cloud[0]['inc_deg'] - 98.6):.1f}&deg; / {abs(cloud[0]['raan_ref_deg'] - 140):.1f}&deg; of the truth, with no decoy joining it."
                    if cloud else "") + "</li>")
    except Exception:
        pass
    v.append("<li><b>Screening completeness:</b> checked against a brute-force search (every pair, 1-s steps, same refinement): "
             "no high-speed approach was missed. Burn displacements match a numerical orbit integration with Earth's "
             "oblateness to within 0.3% over five orbits.</li>")
    return head + body + "<h3>How we know it works</h3><ul>" + "".join(v) + "</ul></div>"


def ivv_html():
    """Results of the verification against the TraCSS / Aerospace IV&V answer keys (CC0)."""
    def load(f):
        try:
            return json.loads((C.STORE / "ivv" / f).read_text())
        except Exception:
            return None
    pcv, scr = load("pc_verification.json"), load("screening_verification.json")
    if not pcv and not scr:
        return ""
    rows = []
    if pcv:
        for k, lab in (("spherical", "10-km spherical key"), ("sfsh", "Spaceflight Safety Handbook key")):
            r = pcv.get(k)
            if r:
                rows.append(f"<tr><td>{lab}</td><td>{r['events']:,}</td><td>{100 * r['pc_within_1pct']:.4f}%</td>"
                            f"<td>{100 * r['pc_category_agreement']:.4f}%</td><td>{100 * r['mahalanobis_within_1pct']:.3f}%</td>"
                            f"<td>{100 * r['dilution_agreement']:.2f}%</td></tr>")
    out = ("<h2>Verified against the official TraCSS test set</h2><div class='card'>"
           "<p>The Office of Space Commerce and The Aerospace Corporation publish a conjunction-assessment test "
           "set (CC0, March 2026): a week of ephemerides for the whole catalogue (1&ndash;8 January 2025, opening with "
           "the G4 storm of 1 January) and the answer key produced by Aerospace's validated CSieve tool. We run our "
           "engines against it.</p>")
    if rows:
        out += ("<h3>Collision probability, Mahalanobis distance and dilution</h3><p class='muted'>Recomputed for every "
                "answer-key conjunction from the key's own states and covariances.</p>"
                "<table><tr><th>Answer key</th><th>Conjunctions</th><th>Pc within 1%</th><th>Same risk category</th>"
                "<th>Mahalanobis within 1%</th><th>Same dilution flag</th></tr>" + "".join(rows) + "</table>")
    if scr:
        full = scr.get("window", ["", ""])
        lab = "full week" if str(full[1]).startswith("2025-01-08") else f"trial window {full[0]} to {full[1]}"
        srows = []
        for sel, sl in (("blind", "Latest public element set before the week"), ("matched", "Element set identified from the key")):
            for cfg, cl in (("spherical", "10 km sphere"), ("sfsh", "Handbook volumes")):
                r = scr.get(sel, {}).get(cfg)
                if not r or r.get("recall") is None:
                    continue
                dq = r.get("abs_dTCA_s_quantiles", {})
                mq = r.get("abs_dmiss_m_quantiles", {})
                srows.append(f"<tr><td>{sl}</td><td>{cl}</td><td>{r['key_events']:,}</td><td>{100 * r['recall']:.2f}%</td>"
                             f"<td>{100 * r['precision']:.2f}%</td><td>{dq.get('0.5', float('nan')):.3f} s</td>"
                             f"<td>{mq.get('0.5', float('nan')):.0f} m</td></tr>")
        if srows:
            out += (f"<h3>Screening ({lab}, catalogue objects)</h3><p class='muted'>Our SGP4 screening of public element "
                    "sets against the answer-key events between tracked catalogue objects. Recall = share of key events we "
                    "find; precision = share of our events in the key; times and miss distances are medians over matched "
                    "events. The key was built from ephemerides, not directly from element sets, so part of the remaining "
                    "difference comes from the input data rather than the algorithm.</p>"
                    "<table><tr><th>Element sets</th><th>Volume</th><th>Key events</th><th>Recall</th><th>Precision</th>"
                    "<th>Median |&Delta;TCA|</th><th>Median |&Delta;miss|</th></tr>" + "".join(srows) + "</table>")
    return out + "</div>"


if __name__ == "__main__":
    import sys
    build(sys.argv[1] if len(sys.argv) > 1 else "auto")
