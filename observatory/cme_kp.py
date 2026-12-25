"""P(Kp >= 5) and P(Kp >= 6) for the next 72 h from a small, constrained CME model.

    P(storm in V | known at T) = calibrate(1 - (1 - background) * prod over CMEs (1 - q))
    q = sum over arrival times a of P(CME arrives at a | known at T) * P(Kp >= k | hours since a)

Components (about ten fitted numbers or fewer each; ``CmeKpModel.describe`` lists them):
  ArrivalModel  7  miss chance, bias and spread of the arrival error, for direct and glancing
                   hits separately, and the rate of unrelated shocks
  ImpactModel   8  Kp after an arrival, from the predicted Kp, speed, hit type and elapsed time
  Background   10  27-day recurrence, coronal-hole streams, current wind and activity
  Calibration   3  one slope and an intercept per Kp level, for the combined probability
  Thresholds    4  warning probability for each lead bin, per Kp level
  NoaaBlend     5  our probability combined with NOAA's issued Kp, per Kp level

What is known at issue time T:
  * simulations with ``completed`` < T; those completed after their own predicted arrival are dropped;
  * shocks at Earth as DONKI had published them by T (tables from solar_features);
  * the 27-day outlook published by T; the solar wind to T - 1 h; Kp to the interval ending at T.
A model fitted for ``cutoff`` uses only Kp, shocks and simulations from before the cutoff.

``python -m observatory.cme_kp`` runs the walk-forward test and writes store/drivers/cme_kp_eval.json.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from . import forecast_verify as fv
from . import solar_features as sf
from .kpml import LEADS_H, noaa_features, omni_features

ROOT = Path(__file__).resolve().parents[1]
DRIVERS = ROOT / "store" / "drivers"
LEVELS = (5, 6)                      # the Kp levels that are forecast
LEAD_BINS = fv.LEAD_BINS
HOUR = np.timedelta64(3600 * 10**9, "ns")

# Fixed by design, not fitted.
START = "2013-01-01"                 # first year with CME simulations
LINK_H = 12.0                        # runs predicting arrivals this close are the same CME
RUN_WEIGHT = 0.5                     # weight of the newest run against the earlier ones
MATCH_H = 36.0                       # a shock this close to the prediction can be its arrival
REPORT_H = 12.0                      # a shock may take this long to be reported
IMPACT_H = 48.0                      # length of a CME's effect on Kp
STEP_H = 1.0                         # grid for integrating over the arrival time
GRID = np.arange(-60.0, 132.0, STEP_H) + STEP_H / 2          # arrival time minus issue time
FIT_LEVELS = (4, 5, 6, 7)            # levels that share one slope, to steady the rare ones
ROWS_PER_EVENT = 24.0                # an interval is forecast from 24 issue times: count it once
EPS = 1e-6


def _ns(t):
    return pd.DatetimeIndex(t).to_numpy().astype("datetime64[ns]")


# ------------------------------------------------------------------------ inputs

@dataclass
class Inputs:
    """Everything the model reads. Times are UTC without a time zone."""
    kp: pd.Series                    # observed Kp by interval start
    wind: pd.DataFrame               # kpml.omni_features, hourly
    runs: pd.DataFrame               # store/drivers/donki_enlil.csv
    shocks: pd.DataFrame             # solar_features table "IPS"
    outlook: pd.DataFrame            # solar_features table "OUTLOOK27"
    noaa: pd.DataFrame | None = None  # store/drivers/swpc_kp_forecasts.csv


def load_inputs(folder=DRIVERS):
    folder = Path(folder)
    omni = pd.read_parquet(folder / "omni_hourly.parquet").set_index("t").astype(float).sort_index()
    omni["Kp"] = omni["Kp"].where(omni["Kp"] <= 9)            # OMNI writes 9.9 for "not yet known"
    noaa = pd.read_csv(folder / "swpc_kp_forecasts.csv", parse_dates=["issued", "valid"])
    tables = sf.load_tables(folder / "solar")
    return Inputs(kp=omni["Kp"].resample("3h").first(), wind=omni_features(omni),
                  runs=pd.read_csv(folder / "donki_enlil.csv"), shocks=tables["IPS"],
                  outlook=tables["OUTLOOK27"], noaa=noaa)


# --------------------------------------------------------------- repeated CME runs

def combine_runs(runs):
    """Group repeated simulations of one CME. One row per state of knowledge.

    Runs are taken in order of completion. A run joins the CME whose current estimate is nearest
    and within LINK_H, else starts a new one; an estimate then moves RUN_WEIGHT of the way to the
    new run. A row holds from ``since`` (exclusive) to ``until`` (inclusive), so it never uses a
    later run. The file has no CME identifier, so two CMEs due within LINK_H count as one.
    """
    d = runs.copy()
    for c in ("completed", "arrival"):
        d[c] = pd.to_datetime(d[c], utc=True).dt.tz_localize(None).astype("datetime64[ns]")
    d = d[d["arrival"] > d["completed"]].sort_values(["completed", "sim_id"])
    d["kp"] = d[["kp_90", "kp_135", "kp_180"]].mean(axis=1)
    cmes, rows = [], []
    for r in d.itertuples():
        near = [(abs((r.arrival - c["arrival"]) / pd.Timedelta("1h")), i) for i, c in enumerate(cmes)]
        gap, i = min(near, default=(np.inf, -1))
        if gap <= LINK_H:
            c = cmes[i]
            c["arrival"] += (r.arrival - c["arrival"]) * RUN_WEIGHT
            for name in ("kp", "speed"):
                old, new = c[name], getattr(r, name)
                c[name] = old if np.isnan(new) else new if np.isnan(old) else (
                    old + RUN_WEIGHT * (new - old))
            c["glancing"], c["runs"] = bool(r.glancing), c["runs"] + 1
        else:
            i, c = len(cmes), dict(arrival=r.arrival, kp=r.kp, speed=float(r.speed),
                                   glancing=bool(r.glancing), runs=1)
            cmes.append(c)
        rows.append(dict(cme=i, since=r.completed, **c))
    out = pd.DataFrame(rows, columns=["cme", "since", "arrival", "kp", "speed", "glancing", "runs"])
    out["until"] = out.groupby("cme")["since"].shift(-1).fillna(pd.Timestamp("2200-01-01"))
    return out


def shocks_at_earth(table, asof=None):
    """Published shocks at Earth: ``event`` and the time span in which that version was current."""
    if asof is not None:
        table = table[table["submission_time"] < pd.Timestamp(asof, tz="UTC")]
    d = sf._revisions(table, pd.Timedelta(0))
    if d is None:
        return pd.DataFrame(columns=["event", "avail", "until"], dtype="datetime64[ns]")
    d = d[(d["location"] == "Earth") & d["event"].notna()]
    return d[["event", "avail", "until"]].sort_values("event", ignore_index=True)


# ------------------------------------------------------------------------ fitting

def _fit_logistic(X, y, offset=None, weight=1.0, ridge=1.0, free=1):
    """Ridge logistic regression by Newton steps; the first ``free`` columns are not penalised."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    offset = np.zeros(len(y)) if offset is None else offset
    pen = np.r_[np.full(free, 1e-6), np.full(X.shape[1] - free, ridge)]
    b = np.zeros(X.shape[1])
    b[0] = logit(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    for _ in range(50):
        p = expit(X @ b + offset)
        grad = weight * (X.T @ (y - p)) - pen * b
        hess = weight * (X.T * np.clip(p * (1 - p), 1e-9, None)) @ X + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        b += np.clip(step, -2, 2)
        if np.abs(step).max() < 1e-7:
            break
    return b


class ArrivalModel:
    """When a predicted CME arrives, if it does.

    Shocks seen within MATCH_H of a prediction are either its arrival (probability 1 - miss, error
    from a logistic distribution) or unrelated (a constant rate). Both are fitted together, so a
    chance coincidence is not taken for a hit. Weak priors, set from published WSA-Enlil errors of
    about 10 h, keep a year with few CMEs from giving extreme values.
    """

    def __init__(self):
        self.miss, self.bias, self.scale, self.rate = {}, {}, {}, np.nan

    def fit(self, states, shocks, start, cutoff):
        last = states.drop_duplicates("cme", keep="last")
        margin = pd.Timedelta(hours=MATCH_H)
        last = last[(last["arrival"] >= start) & (last["arrival"] < pd.Timestamp(cutoff) - margin)]
        event = _ns(shocks["event"])
        near = np.abs((event[:, None] - _ns(last["arrival"])[None, :]) / HOUR).min(
            axis=1, initial=np.inf) <= MATCH_H
        inside = (event >= np.datetime64(start)) & (event < np.datetime64(cutoff))
        hours = (pd.Timestamp(cutoff) - pd.Timestamp(start)) / pd.Timedelta("1h")
        self.rate = max((inside & ~near).sum(), 1) / max(hours - 2 * MATCH_H * len(last), 1000.0)
        for kind in (False, True):
            part = last[last["glancing"] == kind]
            errors = [(e := (event - a) / HOUR)[np.abs(e) <= MATCH_H]
                      for a in _ns(part["arrival"])]

            def loss(q):
                miss, bias, scale = expit(q[0]), q[1], np.exp(q[2])
                total = 0.0
                for e in errors:
                    hit = (self._pdf(e, bias, scale) / self.rate).sum()
                    total -= np.log(miss + (1 - miss) * (hit if len(e) else self._tail(bias, scale)))
                prior = (np.log1p(np.exp(-q[0])) + np.log1p(np.exp(q[0]))
                         + (bias / 6) ** 2 / 2 + ((q[2] - np.log(6.0)) / 0.5) ** 2 / 2)
                return total + prior
            q = minimize(loss, [0.0, 0.0, np.log(6.0)], method="Nelder-Mead").x
            self.miss[kind], self.bias[kind], self.scale[kind] = expit(q[0]), q[1], np.exp(q[2])
        return self

    @staticmethod
    def _pdf(e, bias, scale):
        p = expit((e - bias) / scale)
        return p * (1 - p) / scale

    @staticmethod
    def _tail(bias, scale):
        """Chance that a real arrival falls outside the matching window."""
        return 1 - expit((MATCH_H - bias) / scale) + expit((-MATCH_H - bias) / scale)

    def weights(self, to_arrival, glancing, seen):
        """P(arrival in each GRID cell | issue time). Rows follow ``to_arrival``, the predicted
        arrival minus issue time in hours. ``seen`` lists the reported shocks, as hours from issue
        time, for each row. The rest of the probability is a miss."""
        miss, bias, scale = (d[glancing] for d in (self.miss, self.bias, self.scale))
        err = GRID[None, :] - np.asarray(to_arrival, float)[:, None]
        w = (1 - miss) * self._pdf(err, bias, scale) * STEP_H
        w[:, GRID < -REPORT_H] = 0.0                       # it would have been reported by now
        for i, s in enumerate(seen):
            e = s - to_arrival[i]
            ok = np.abs(e) <= MATCH_H
            cell = np.clip(((s[ok] - GRID[0]) / STEP_H).round().astype(int), 0, len(GRID) - 1)
            np.add.at(w[i], cell, (1 - miss) * self._pdf(e[ok], bias, scale) / self.rate)
        return w / (miss + w.sum(axis=1, keepdims=True))


class ImpactModel:
    """P(Kp >= k) in the 3-hour interval that starts ``tau`` hours after an arrival (tau > -3).

    A logistic model whose slopes are shared by the levels 4 to 7. The predicted Kp is the mean of
    kp_90, kp_135 and kp_180. It is missing for many glancing hits: ``kp_fill`` then stands in.
    """
    NAMES = ("intercept at Kp 5", "per Kp level", "interval that contains the arrival",
             "per day after arrival", "per unit of predicted Kp above 5", "log(speed / 600 km/s)",
             "glancing")

    def fit(self, states, shocks, kp, start, cutoff):
        last = states.drop_duplicates("cme", keep="last")
        last = last[(last["arrival"] >= start) & (last["arrival"] < cutoff)]
        fill = last.loc[last["glancing"], "kp"].mean()
        self.kp_fill = float(fill) if np.isfinite(fill) else 4.0
        event, rows, best = _ns(shocks["event"]), [], {}
        for r in last.itertuples():                        # each shock goes to its nearest CME
            gap = np.abs((event - np.datetime64(r.arrival, "ns")) / HOUR)
            if len(gap) and gap.min() <= MATCH_H:
                j = int(gap.argmin())
                if j not in best or gap[j] < best[j][0]:
                    best[j] = (gap[j], r)
        self.n_arrivals = len(best)
        y = []
        for j, (_, r) in best.items():
            t0 = pd.Timestamp(event[j])
            v = pd.date_range(t0.floor("3h"), periods=int(IMPACT_H // 3), freq="3h")
            v = v[v < pd.Timestamp(cutoff)]
            obs = kp.reindex(v).to_numpy()
            tau = np.asarray((v - t0) / pd.Timedelta("1h"), float)
            ok = np.isfinite(obs)
            for k in FIT_LEVELS:
                rows.append(self._design(tau[ok], k, r.kp, r.speed, r.glancing))
                y.append(obs[ok] >= k - EPS)
        weight = 1 / (len(FIT_LEVELS) * 3)                 # levels and neighbours repeat each other
        self.coef = _fit_logistic(np.vstack(rows), np.concatenate(y), weight=weight, free=2)
        return self

    def _design(self, tau, k, kp, speed, glancing):
        kp = self.kp_fill if np.isnan(kp) else kp
        one = np.ones_like(tau)
        return np.column_stack([one, one * (k - 5), tau < 0, np.clip(tau, 0, None) / 24,
                                one * (kp - 5), one * np.log(max(speed, 200.0) / 600), one * glancing])

    def kernel(self, k, kp, speed, glancing):
        """P(Kp >= k) for every (GRID arrival, lead); zero outside the CME's effect."""
        tau = (LEADS_H[None, :] - GRID[:, None]).ravel().astype(float)
        p = expit(self._design(tau, k, kp, speed, glancing) @ self.coef)
        p[(tau <= -3) | (tau >= IMPACT_H)] = 0.0
        return p.reshape(len(GRID), len(LEADS_H))


class Background:
    """Storm probability without a simulated CME: logistic, with slopes shared by levels 4 to 6."""
    NAMES = ("intercept at Kp 5", "per Kp level", "Kp 27 days earlier (24 h mean)",
             "wind speed 27 days earlier (100 km/s)", "log outlook Ap / 8",
             "latest Kp, fading over 24 h", "wind speed now, fading over 48 h",
             "solar-wind coupling now, fading over 6 h", "mean Kp of the last 27 days", "equinox")

    @staticmethod
    def features(inputs, issues):
        """Rows ordered by issue time, then lead. Missing inputs take their neutral value."""
        T, L = pd.DatetimeIndex(issues), LEADS_H.astype(float)
        V = pd.DatetimeIndex((_ns(T)[:, None] + (L * 3600e9).astype("timedelta64[ns]")).ravel())
        lead = np.tile(L, len(T))
        kp, wind, back = inputs.kp, inputs.wind, pd.Timedelta("27D")
        rec = kp.rolling(9, center=True, min_periods=5).mean()
        speed = wind["V_1"].rolling(25, center=True, min_periods=13).mean()

        def now(series, shift, neutral):
            x = series.reindex(T - pd.Timedelta(shift)).fillna(neutral).to_numpy(float)
            return np.repeat(x - neutral, len(L))
        out = pd.DataFrame({
            "rec_kp": rec.reindex(V - back).to_numpy() - 1.8,
            "rec_v": (speed.reindex(V - back).to_numpy() - 430) / 100,
            "outlook": np.log(sf._outlook_features(inputs.outlook, _ns(T.repeat(len(L))), _ns(V),
                                                   pd.Timedelta(0))["outlook_ap"].to_numpy() / 8),
            "kp_now": now(kp, "3h", 1.8) * np.exp(-lead / 24),
            "v_now": now(wind["V_3"], "1h", 430) / 100 * np.exp(-lead / 48),
            "coupling": now(wind["newell_3"], "1h", 4000) / 4000 * np.exp(-lead / 6),
            "kp27": now(kp.rolling(216, min_periods=100).mean(), "3h", 1.8),
            "equinox": np.cos(4 * np.pi * (V.dayofyear.to_numpy() - 80) / 365.25)})
        return out.fillna(0.0)

    def fit(self, X, y):
        A = np.column_stack([np.ones(len(X)), np.zeros(len(X)), X.to_numpy()])
        parts, ys = [], []
        for k in (4, 5, 6):
            A[:, 1] = k - 5
            parts.append(A.copy())
            ys.append(y >= k - EPS)
        self.coef = _fit_logistic(np.vstack(parts), np.concatenate(ys),
                                  weight=1 / (3 * ROWS_PER_EVENT), free=2)
        return self

    def predict(self, X, k):
        return expit(self.coef[0] + self.coef[1] * (k - 5) + X.to_numpy() @ self.coef[2:])


# ------------------------------------------------------------------ whole model

def lead_bin(lead):
    return np.searchsorted([hi for _, hi in LEAD_BINS], np.asarray(lead), side="right")


def best_threshold(p, event):
    """Warning probability with the highest Heidke skill."""
    grid = np.arange(0.02, 0.90, 0.01)
    warn = np.asarray(p)[:, None] >= grid
    e = np.asarray(event, bool)[:, None]
    skill = fv.contingency_scores((warn & e).sum(0), (warn & ~e).sum(0), (~warn & e).sum(0),
                                  (~warn & ~e).sum(0))["heidke"]
    return float(grid[np.nanargmax(np.where(np.isfinite(skill), skill, -1.0))])


@dataclass
class CmeKpModel:
    arrival: ArrivalModel = field(default_factory=ArrivalModel)
    impact: ImpactModel = field(default_factory=ImpactModel)
    background: Background = field(default_factory=Background)
    calibration: tuple = (1.0, {5: 0.0, 6: 0.0})
    thresholds: dict = field(default_factory=lambda: {k: (0.5,) * 4 for k in LEVELS})
    background_thresholds: tuple = (0.5,) * 4
    cutoff: str = ""

    @classmethod
    def fit(cls, inputs, cutoff, start=START, rows=None):
        """Fit on everything observed before ``cutoff``. ``rows`` can pass in make_rows output."""
        m, cutoff, start = cls(cutoff=str(cutoff)), pd.Timestamp(cutoff), pd.Timestamp(start)
        states = combine_runs(inputs.runs)
        states = states[states["since"] < cutoff]
        truth = shocks_at_earth(inputs.shocks, asof=cutoff)
        m.arrival.fit(states, truth, start, cutoff)
        m.impact.fit(states, truth, inputs.kp, start, cutoff)
        rows = make_rows(inputs, start, cutoff) if rows is None else rows
        rows = rows[(rows["issue"] >= start) & (rows["issue"] < cutoff)]
        rows = rows.reset_index(drop=True)
        q, active = m._cme_probability(inputs, rows, states)
        use = ((rows["valid"] < cutoff) & rows["y"].notna()).to_numpy()
        X, y = rows[FEATURES], rows["y"].to_numpy()
        m.background.fit(X[use & ~active], y[use & ~active])
        raw = {k: logit(np.clip(1 - (1 - m.background.predict(X, k)) * (1 - q[k]), EPS, 1 - EPS))
               for k in LEVELS}
        A = np.vstack([np.column_stack([np.full(use.sum(), k == 5), np.full(use.sum(), k == 6),
                                        raw[k][use]]) for k in LEVELS]).astype(float)
        b = _fit_logistic(A, np.concatenate([y[use] >= k - EPS for k in LEVELS]),
                          weight=1 / ROWS_PER_EVENT, ridge=0.0, free=2)
        m.calibration = (float(b[2]), {5: float(b[0]), 6: float(b[1])})
        group, storm = lead_bin(rows["lead"])[use], y[use] >= 5 - EPS
        for k in LEVELS:
            p, event = m._calibrate(raw[k], k)[use], y[use] >= k - EPS
            m.thresholds[k] = tuple(
                best_threshold(p[group == g], event[group == g]) for g in range(4))
        bg = m.background.predict(X, 5)[use]
        m.background_thresholds = tuple(
            best_threshold(bg[group == g], storm[group == g]) for g in range(4))
        return m

    def _calibrate(self, z, k):
        return expit(self.calibration[1][k] + self.calibration[0] * z)

    def _cme_probability(self, inputs, rows, states=None):
        """(q for each level, flag for intervals near a predicted arrival), one value per row."""
        states = combine_runs(inputs.runs) if states is None else states
        issues = _ns(rows["issue"])[::len(LEADS_H)]
        shocks = shocks_at_earth(inputs.shocks)
        event, avail, until = (_ns(shocks[c]) for c in ("event", "avail", "until"))
        clear = {k: np.ones((len(issues), len(LEADS_H))) for k in LEVELS}
        active = np.zeros((len(issues), len(LEADS_H)), bool)
        horizon = np.timedelta64(int(IMPACT_H + MATCH_H), "h")
        for r in states.itertuples():
            due = np.datetime64(r.arrival, "ns")
            lo = np.searchsorted(issues, np.datetime64(r.since, "ns"), side="right")
            hi = np.searchsorted(issues, min(np.datetime64(r.until, "ns"), due + horizon), side="right")
            if lo >= hi:
                continue
            T = issues[lo:hi]
            close = np.abs((event - due) / HOUR) <= MATCH_H
            seen = [(event[s] - t) / HOUR for t in T
                    for s in [close & (avail <= t) & (t < until) & (event <= t)]]
            gap = (due - T) / HOUR
            w = self.arrival.weights(gap, r.glancing, seen)
            for k in LEVELS:
                clear[k][lo:hi] *= 1 - w @ self.impact.kernel(k, r.kp, r.speed, r.glancing)
            tau = LEADS_H[None, :] - gap[:, None]
            active[lo:hi] |= (tau > -18) & (tau < IMPACT_H)
        return {k: 1 - c.ravel() for k, c in clear.items()}, active.ravel()

    def predict_rows(self, inputs, rows):
        """p5, p6, the warnings and their parts for make_rows output.

        Every issue time must keep all its leads, in order.
        """
        if not np.array_equal(rows["lead"], np.tile(LEADS_H, len(rows) // len(LEADS_H))):
            raise ValueError("rows must hold every lead of every issue time, in order")
        out = rows[["issue", "valid", "lead"]].copy()
        q, _ = self._cme_probability(inputs, rows)
        for k in LEVELS:
            bg = self.background.predict(rows[FEATURES], k)
            z = logit(np.clip(1 - (1 - bg) * (1 - q[k]), EPS, 1 - EPS))
            out[f"p{k}"], out[f"p{k}_background"], out[f"p{k}_cme"] = self._calibrate(z, k), bg, q[k]
        out["p6"] = np.minimum(out["p6"], out["p5"])
        group = lead_bin(out["lead"])
        for k, name in ((5, "warning"), (6, "warning6")):
            out[name] = out[f"p{k}"] >= np.array(self.thresholds[k])[group]
        out["warning_background"] = out["p5_background"] >= np.array(self.background_thresholds)[group]
        return out

    def predict(self, inputs, issues):
        """The forecast for the given issue times: 24 three-hour intervals each."""
        return self.predict_rows(inputs, make_rows(inputs, issues=issues))

    def describe(self):
        """Every fitted number, by component."""
        kind = {False: "direct", True: "glancing"}
        return {
            "arrival": {f"{n}, {kind[g]}": float(d[g]) for g in kind for n, d in (
                ("miss probability", self.arrival.miss), ("arrival bias (h)", self.arrival.bias),
                ("arrival spread (h, logistic scale)", self.arrival.scale))}
            | {"unrelated shocks per day": float(self.arrival.rate * 24)},
            "impact": dict(zip(ImpactModel.NAMES, map(float, self.impact.coef)))
            | {"predicted Kp when missing": self.impact.kp_fill},
            "background": dict(zip(Background.NAMES, map(float, self.background.coef))),
            "calibration": {"slope": self.calibration[0],
                            **{f"intercept Kp {k}": v for k, v in self.calibration[1].items()}},
            **{f"thresholds Kp {k}": {f"{lo}-{hi} h": t for (lo, hi), t in zip(LEAD_BINS, ts)}
               for k, ts in self.thresholds.items()},
        }


FEATURES = ["rec_kp", "rec_v", "outlook", "kp_now", "v_now", "coupling", "kp27", "equinox"]


def make_rows(inputs, start=None, end=None, issues=None):
    """One row per (3-hourly issue time, lead) with background features and the observed Kp."""
    if issues is None:
        issues = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="3h", inclusive="left")
    issues = pd.DatetimeIndex(issues).unique().sort_values().as_unit("ns")
    if (issues != issues.floor("3h")).any():
        raise ValueError("issue times must lie on the 3-hour UTC grid")
    X = Background.features(inputs, issues)
    X.insert(0, "issue", issues.repeat(len(LEADS_H)))
    X.insert(1, "lead", np.tile(LEADS_H, len(issues)))
    X.insert(2, "valid", X["issue"] + pd.to_timedelta(X["lead"], unit="h"))
    X["y"] = inputs.kp.reindex(pd.DatetimeIndex(X["valid"])).to_numpy()
    return X


# --------------------------------------------------------------------- NOAA blend

class NoaaBlend:
    """Logistic regression on NOAA's issued Kp, with or without our probability.

    Without ours it is the fair reference: NOAA's own forecast, recalibrated and given the same
    freedom to choose a warning threshold. The difference between the two is what we add.
    """

    def __init__(self, with_ours=True):
        self.with_ours = with_ours

    def _design(self, d, k):
        cols = [np.ones(len(d)), d["noaa_kp"] - 3, d["noaa_kp"] >= 5 - EPS, d["lead"] / 24]
        if self.with_ours:
            cols.append(logit(np.clip(d[f"p{k}"], EPS, 1 - EPS)))
        return np.column_stack(cols).astype(float)

    def fit(self, d):
        self.coef = {k: _fit_logistic(self._design(d, k), d["y"] >= k - EPS,
                                      weight=1 / ROWS_PER_EVENT) for k in LEVELS}
        p, g = self.predict(d, 5), lead_bin(d["lead"])
        self.thresholds = np.array([best_threshold(p[g == i], d["y"][g == i] >= 5 - EPS)
                                    for i in range(4)])
        return self

    def predict(self, d, k):
        return expit(self._design(d, k) @ self.coef[k])


# ------------------------------------------------------------------ walk forward

def walk_forward(inputs, years=range(2018, 2027), start=START):
    """Forecast each year with a model fitted on earlier years only. Returns (rows, models)."""
    end = inputs.kp.last_valid_index() + pd.Timedelta("3h")
    rows = make_rows(inputs, start, end)
    parts, models = [], {}
    for year in years:
        models[year] = CmeKpModel.fit(inputs, f"{year}-01-01", start, rows)
        test = rows[rows["issue"].dt.year == year].reset_index(drop=True)
        parts.append(models[year].predict_rows(inputs, test).assign(y=test["y"]))
    out = pd.concat(parts, ignore_index=True)
    if inputs.noaa is not None:
        out = pd.concat([out, noaa_features(out["issue"], out["valid"], inputs.noaa)], axis=1)
    return out, models


def add_blend(rows, years=range(2023, 2027)):
    """Walk-forward blends with NOAA, for years with at least one earlier year of NOAA forecasts."""
    d = rows.dropna(subset=["noaa_kp", "y"])
    parts = []
    for year in years:
        cut = pd.Timestamp(f"{year}-01-01")
        train, test = d[d["valid"] < cut], d[d["issue"].dt.year == year].copy()
        for name, ours in (("noaa_only", False), ("blend", True)):
            m = NoaaBlend(ours).fit(train)
            for k in LEVELS:
                test[f"{name}_p{k}"] = m.predict(test, k)
            test[f"{name}_warning"] = test[f"{name}_p5"] >= m.thresholds[lead_bin(test["lead"])]
        parts.append(test)
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------ scoring

def _thin(roc, n=40):
    """At most ``n`` points of a ROC curve, evenly spread and keeping both ends."""
    if roc is None or len(roc) <= n:
        return roc
    return [roc[i] for i in np.unique(np.linspace(0, len(roc) - 1, n).round().astype(int))]


def score(d, p, warning, level=5, reference=None, n_boot=2000):
    """Scores by lead bin from forecast_verify, against NOAA's Kp as issued or ``reference``.

    ``p`` and ``warning`` are column names. verify() tests warnings at Kp 5 only, so for level 6
    observations and NOAA's Kp are shifted down by one. ``reference`` names another warning column
    to compare with. verify() also needs quantiles; this model has none, so constants are passed
    and every score that depends on them is left out.
    """
    shift = level - 5
    noaa = d["noaa_kp"] - shift if reference is None else d[reference] * 9.0
    f = pd.DataFrame({"issue": d["issue"], "valid": d["valid"], "lead": d["lead"], "q10": 0.0,
                      "q50": 0.0, "q90": 0.0, "p_storm": d[p], "storm_warning": d[warning].astype(bool),
                      "noaa_kp": noaa.clip(lower=0)})
    obs = (d.drop_duplicates("valid").set_index("valid")["y"] - shift).clip(lower=0)
    out = {}
    for name, b in fv.verify(f, obs, n_boot=n_boot)["lead_bins"].items():
        e, prob = b["storm_events"]["5"], b["p_storm"]
        diff = b["significance"]["bootstrap"]["ours_minus_noaa"]
        out[name] = {"rows": b["n_paired_rows"], "events": e["events"],
                     "ours": e.get("ours_storm_warning"), "reference": e.get("noaa"),
                     "heidke_difference": diff["kp5_ours_storm_warning_heidke"],
                     "brier": prob["brier"], "brier_skill": prob["brier_skill"],
                     "brier_minus_climatology": prob["brier_minus_climatology"],
                     "auc": prob["auc"], "roc": _thin(prob["roc"]), "reliability": prob["reliability"]}
    return out


def brier_difference(d, a, b, level=5, n_boot=2000, seed=20260101):
    """Brier score of column ``a`` minus column ``b`` by lead bin, with a block-bootstrap interval."""
    out = {}
    for i, (lo, hi) in enumerate(LEAD_BINS):
        g = d[(d["lead"] >= lo) & (d["lead"] < hi)]
        e = (g["y"] >= level - EPS).to_numpy(float)
        cols = np.column_stack([np.ones(len(g)), (g[a] - e) ** 2 - (g[b] - e) ** 2])
        total, boot = cols.sum(axis=0), fv.BlockBootstrap(g["valid"], n_boot, seed + i)
        ci = None
        if boot.reason is None:
            s = boot.sums(cols)
            ci = [float(x) for x in np.percentile(s[:, 1] / s[:, 0], [2.5, 97.5])]
        out[f"{lo}-{hi}h"] = {"difference": float(total[1] / total[0]), "ci95": ci}
    return out


def evaluate(inputs, n_boot=2000):
    """The whole test. Returns (results for JSON, forecast rows, rows with the NOAA blends)."""
    rows, models = walk_forward(inputs)
    test = rows[rows["issue"] >= "2022-01-01"].reset_index(drop=True)
    features = make_rows(inputs, issues=test["issue"].unique())
    frozen = models[2022].predict_rows(inputs, features)         # never refitted after 2021
    test["frozen_p5"], test["frozen_warning"] = frozen["p5"], frozen["warning"]
    paired = test.dropna(subset=["y", "noaa_kp"]).reset_index(drop=True)
    blended = add_blend(rows)

    def compare(d, p="p5", warning="warning", **kw):
        return score(d, p, warning, n_boot=n_boot, **kw)
    result = {
        "rows": {"first_issue": str(paired["issue"].min()), "last_issue": str(paired["issue"].max())},
        "parameters": {str(y): m.describe() for y, m in models.items()},
        "arrivals_used_for_impact": {str(y): m.impact.n_arrivals for y, m in models.items()},
        "kp5_model_vs_noaa": compare(paired),
        "kp5_model_vs_noaa_within_3h_of_issue": compare(paired[paired["noaa_age_h"] <= 3]),
        "kp5_frozen_2021_vs_noaa": compare(paired, "frozen_p5", "frozen_warning"),
        "kp5_background_vs_noaa": compare(paired, "p5_background", "warning_background"),
        "kp5_model_vs_background": compare(paired, reference="warning_background"),
        "brier_model_minus_background": brier_difference(paired, "p5", "p5_background",
                                                         n_boot=n_boot),
        "kp6_model_vs_noaa": compare(paired, "p6", "warning6", level=6),
        "blend_2023_on": {
            "blend_vs_noaa": compare(blended, "blend_p5", "blend_warning"),
            "recalibrated_noaa_vs_noaa": compare(blended, "noaa_only_p5", "noaa_only_warning"),
            "blend_vs_recalibrated_noaa": compare(blended, "blend_p5", "blend_warning",
                                                  reference="noaa_only_warning"),
            "model_vs_recalibrated_noaa": compare(blended, reference="noaa_only_warning"),
            "brier_blend_minus_recalibrated_noaa": brier_difference(
                blended, "blend_p5", "noaa_only_p5", n_boot=n_boot),
            "brier6_blend_minus_recalibrated_noaa": brier_difference(
                blended, "blend_p6", "noaa_only_p6", 6, n_boot)},
        "kp5_by_year": {str(y): {lead: {"storm_intervals": r["events"]["n_intervals"],
                                        "model": r["ours"]["heidke"],
                                        "noaa": r["reference"]["heidke"]}
                                 for lead, r in score(g, "p5", "warning", n_boot=0).items()}
                        for y, g in paired.groupby(paired["issue"].dt.year)},
    }
    early = rows[rows["issue"] < "2022-01-01"].dropna(subset=["y"]).assign(noaa_kp=0.0)
    result["kp5_model_2018_2021"] = score(early, "p5", "warning", n_boot=0)
    for r in result["kp5_model_2018_2021"].values():             # no NOAA archive before 2022
        del r["reference"], r["heidke_difference"]
    return result, rows, blended


def main():
    result, _, _ = evaluate(load_inputs())
    blend = result["blend_2023_on"]
    (DRIVERS / "cme_kp_eval.json").write_text(json.dumps(result, indent=1, allow_nan=False))
    for name, table in (("model", result["kp5_model_vs_noaa"]),
                        ("blend, 2023 on", blend["blend_vs_noaa"])):
        for lead, r in table.items():
            print(name, lead, "events", r["events"]["n_intervals"],
                  "Heidke ours/NOAA %.3f %.3f" % (r["ours"]["heidke"], r["reference"]["heidke"]),
                  "AUC %.3f" % r["auc"], "Brier skill %.3f" % r["brier_skill"])


if __name__ == "__main__":
    sys.exit(main())
