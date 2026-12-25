"""Storm rule: how much extra position error to expect, by storm strength, altitude and lead time.

Built from every geomagnetic storm in a year of public element sets (Phase B):

1. storms()        finds storms in the 3-hourly Kp record (Kp >= 5-, i.e. NOAA G1 or stronger),
                   merging bursts less than 24 h apart, and grades each by its peak Kp.
2. underestimation() for each element-set prediction that crosses a storm, compares the real
                   position error with the uncertainty a standard method would have published for it,
                   giving the ratio U = |real error| / sigma_standard per component (R, T, N).
3. StormRule.fit() summarises U by (storm class, altitude band, lead-time bin) as the factor k such
                   that the standard sigma times k contains 90% of real errors (the same convention
                   as the element-set error model), with bootstrap-by-storm confidence intervals, and
                   a smooth monotone model across classes so rare strong storms borrow strength from
                   the weaker ones.
4. leave_one_storm_out() refits the rule without each storm in turn and checks how often the
                   corrected 90% bounds contain that storm's real errors. This is the test that the
                   rule generalises to a storm it has never seen.

The daily system applies StormRule.factor(kp, alt, lead) to every covariance whenever the
observed or NOAA-forecast Kp reaches storm level.
"""
import json

import numpy as np
import pandas as pd

Z90 = 1.6448536
KP_STORM = 14 / 3 - 0.005            # Kp 5- (5 - 1/3); GFZ writes thirds as 4.667, NOAA as 4.67
CLASSES = [(KP_STORM + k, KP_STORM + k + 1, f"G{k + 1}") for k in range(5)]
ALT_BANDS = [(150, 350), (350, 450), (450, 550), (550, 700), (700, 1000), (1000, 2000)]
LEAD_BINS = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 8)]          # days of propagation across the storm


def storm_class(kp_max):
    for lo, hi, name in CLASSES:
        if lo <= kp_max < hi:
            return name
    return None


def alt_band(alt):
    for k, (lo, hi) in enumerate(ALT_BANDS):
        if lo <= alt < hi:
            return k
    return -1


def lead_bin(days):
    for k, (lo, hi) in enumerate(LEAD_BINS):
        if lo <= days < hi:
            return k
    return len(LEAD_BINS) - 1 if days >= LEAD_BINS[-1][1] else -1      # older sets: the last calibrated factor


def storms(kp, threshold=KP_STORM, merge_h=24):
    """kp: Series of 3-hourly Kp (decimal, index = interval start). Returns one row per storm:
    start, end (last storm interval + 3 h), peak time, kp_max, class, hours at storm level."""
    hot = kp[kp >= threshold - 1e-6]
    if hot.empty:
        return pd.DataFrame(columns=["start", "end", "peak", "kp_max", "cls", "storm_hours"])
    groups, cur = [], [hot.index[0]]
    for t in hot.index[1:]:
        if (t - cur[-1]) <= pd.Timedelta(hours=merge_h):
            cur.append(t)
        else:
            groups.append(cur)
            cur = [t]
    groups.append(cur)
    rows = []
    for g in groups:
        seg = kp.loc[g[0]:g[-1]]
        peak = seg.idxmax()
        rows.append(dict(start=g[0], end=g[-1] + pd.Timedelta(hours=3), peak=peak, kp_max=float(seg.max()),
                         cls=storm_class(float(seg.max())), storm_hours=3 * len(g)))
    out = pd.DataFrame(rows)
    out.insert(0, "storm", [f"S{k + 1:02d}" for k in range(len(out))])
    return out


def assign_storm(t0, t1, st, lag_h=24):
    """Storm whose disturbed period [start, end + lag] overlaps the propagation span [t0, t1]
    (the strongest if several), or None."""
    hit = st[(st.start <= t1) & (st.end + pd.Timedelta(hours=lag_h) >= t0)]
    if hit.empty:
        return None
    return hit.sort_values("kp_max").iloc[-1]


def underestimation(diffs, sigma_fn, st, lag_h=24):
    """diffs: rows of measured element-set prediction errors (km) with columns
    norad, jd0, jd1, alt, dR, dT, dN (errmodel.measure format). sigma_fn(alt, dt_days) -> (n, 3)
    standard-method sigmas (km). Returns diffs tagged with storm, class and ratios U_R, U_T, U_N."""
    d = diffs.copy()
    d["dt"] = d.jd1 - d.jd0
    t0 = pd.to_datetime(d.jd0 - 2440587.5, unit="D")
    t1 = pd.to_datetime(d.jd1 - 2440587.5, unit="D")
    sid = np.full(len(d), None, object)
    kpm = np.full(len(d), np.nan)
    if len(st):
        s_start = st.start.to_numpy()
        s_end = (st.end + pd.Timedelta(hours=lag_h)).to_numpy()
        order = np.argsort(st.kp_max.to_numpy())               # strongest last -> wins
        for k in order:
            m = (t0.to_numpy() <= s_end[k]) & (t1.to_numpy() >= s_start[k])
            sid[m] = st.storm.iloc[k]
            kpm[m] = st.kp_max.iloc[k]
    d["storm"], d["kp_max"] = sid, kpm
    d["cls"] = [storm_class(x) if np.isfinite(x) else "quiet" for x in kpm]
    sig = sigma_fn(d.alt.to_numpy(), d.dt.to_numpy())
    for c, comp in enumerate("RTN"):
        d[f"U_{comp}"] = np.abs(d[f"d{comp}"].to_numpy()) / np.maximum(sig[:, c], 1e-6)
    d["band"] = [alt_band(a) for a in d.alt]
    d["lead"] = [lead_bin(x) for x in d.dt]
    return d


def k90(u):
    """Factor that makes the standard 90% bound (1.645 sigma) contain 90% of real errors."""
    u = np.asarray(u, float)
    u = u[np.isfinite(u)]
    return float(np.quantile(u, 0.90) / Z90) if len(u) else np.nan


class StormRule:
    """k(class, band, lead, component): multiply the standard sigma by k during a storm of that class."""

    def __init__(self, table=None, model=None, meta=None):
        self.table = table or {}          # "cls|band|lead|comp" -> dict(k, lo, hi, n, storms)
        self.model = model or {}          # "band|lead|comp" -> [a, b]: log k = a + b * (kp_max - 4.67)
        self.meta = meta or {}

    @classmethod
    def fit(cls, d, min_n=50, n_boot=200, seed=0):
        rng = np.random.default_rng(seed)
        table, model = {}, {}
        sd = d[d.cls != "quiet"]
        quiet = d[d.cls == "quiet"]
        for (b, l), g in sd.groupby(["band", "lead"]):
            if b < 0 or l < 0:
                continue
            for comp in "RTN":
                xs, ys, ws = [], [], []
                q = quiet[(quiet.band == b) & (quiet.lead == l)][f"U_{comp}"]
                kq = k90(q) if len(q) >= min_n else np.nan
                for c, gc in g.groupby("cls"):
                    if len(gc) < min_n:
                        continue
                    u = gc[f"U_{comp}"].to_numpy(float)
                    k = k90(u)
                    ids = gc.storm.to_numpy()
                    lo = hi = np.nan
                    if n_boot:
                        # bootstrap whole storms (storms, not pairs, are independent): weighted 90% point
                        # of the sorted values with weight = how often each storm was drawn
                        if len(u) > 20000:
                            sel = rng.choice(len(u), 20000, replace=False)
                            u_b, ids_b = u[sel], ids[sel]
                        else:
                            u_b, ids_b = u, ids
                        order = np.argsort(u_b)
                        us, sid = u_b[order], ids_b[order]
                        names, inv = np.unique(sid, return_inverse=True)
                        boots = []
                        for _ in range(n_boot):
                            mult = rng.multinomial(len(names), np.full(len(names), 1 / len(names)))
                            w = mult[inv].astype(float)
                            cw = np.cumsum(w)
                            if cw[-1] <= 0:
                                continue
                            boots.append(us[min(np.searchsorted(cw, 0.9 * cw[-1]), len(us) - 1)] / Z90)
                        if boots:
                            lo, hi = np.quantile(boots, [0.05, 0.95])
                    table[f"{c}|{b}|{l}|{comp}"] = dict(k=k, lo=float(lo), hi=float(hi), n=int(len(gc)),
                                                         storms=int(len(np.unique(ids))), k_quiet=kq)
                    xs.append(float(gc.kp_max.median()))
                    ys.append(np.log(max(k, 1e-6)))
                    ws.append(np.sqrt(len(ids)))
                if xs:
                    x, y, w = np.array(xs), np.array(ys), np.array(ws)
                    a0 = np.log(max(kq, 1e-6)) if np.isfinite(kq) else y.min()
                    if len(xs) >= 2:
                        # weighted fit, slope >= 0: stronger storms never get a smaller factor
                        A = np.vstack([np.ones_like(x), x - KP_STORM]).T * w[:, None]
                        coef, *_ = np.linalg.lstsq(A, y * w, rcond=None)
                        if coef[1] < 0:
                            coef = np.array([np.average(y, weights=w), 0.0])
                    else:
                        coef = np.array([y[0], max((y[0] - a0) / max(x[0] - KP_STORM, 0.33), 0.0)])
                    model[f"{b}|{l}|{comp}"] = [float(coef[0]), float(coef[1])]
        meta = dict(storms=int(sd.storm.nunique()), pairs_storm=int(len(sd)), pairs_quiet=int(len(quiet)))
        return cls(table, model, meta)

    def factor(self, kp_max, alt, lead_days):
        """(kR, kT, kN) for a storm with peak kp_max, an object at alt (km), lead_days of propagation.
        1.0 below storm level or where no calibration exists (never shrinks a covariance)."""
        if kp_max is None or not np.isfinite(kp_max) or kp_max < KP_STORM - 1e-6:
            return np.ones(3)
        b, l = alt_band(alt), lead_bin(abs(lead_days))
        out = []
        for comp in "RTN":
            key = f"{b}|{l}|{comp}"
            if key not in self.model:
                out.append(1.0)
                continue
            a, s = self.model[key]
            out.append(max(1.0, float(np.exp(a + s * (min(kp_max, 9.0) - KP_STORM)))))
        return np.array(out)

    def to_json(self):
        return json.dumps(dict(table=self.table, model=self.model, meta=self.meta), indent=1)

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        return cls(d.get("table"), d.get("model"), d.get("meta"))


def coverage(d, rule, sigma_fn=None):
    """Share of real errors inside the corrected 90% bound (1.645 * k * sigma_standard), per component."""
    k = np.array([rule.factor(kp, a, dt) for kp, a, dt in zip(d.kp_max.fillna(0), d.alt, d.dt)])
    res = {}
    for c, comp in enumerate("RTN"):
        res[comp] = float(np.mean(d[f"U_{comp}"].to_numpy() <= Z90 * k[:, c]))
        res[comp + "_standard"] = float(np.mean(d[f"U_{comp}"].to_numpy() <= Z90))
    return res


def leave_one_storm_out(d, **fit_kw):
    """Refit without each storm, test on it. Returns one row per storm with coverage before/after."""
    rows = []
    for s in sorted(x for x in d.storm.dropna().unique()):
        train = d[(d.storm != s) | d.storm.isna()]
        test = d[d.storm == s]
        if len(test) < 30:
            continue
        rule = StormRule.fit(train, **{"n_boot": 0, **fit_kw})
        cov = coverage(test, rule)
        rows.append(dict(storm=s, kp_max=float(test.kp_max.iloc[0]), cls=test.cls.iloc[0], n=len(test), **cov))
    return pd.DataFrame(rows)
