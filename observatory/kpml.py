"""ThermoSwarm Kp forecaster: 3-hourly Kp for the next 72 hours, with uncertainty.

Inputs, all as they were known at the forecast time:
- the upstream solar wind and magnetic field (NASA OMNI2 for training, NOAA real-time solar wind in
  operations): speed, density, field strength, southward field, Newell coupling, recent extremes;
- the Kp and Dst history, the 27-day solar-rotation recurrence of Kp, F10.7;
- coronal mass ejections on their way: NASA CCMC WSA-Enlil simulations completed before the forecast
  time (predicted shock arrival, CME speed, glancing blow, Kp estimates for assumed field orientations);
- the NOAA SWPC 3-day forecast issued before the forecast time.

One gradient-boosted model per quantile (10%, 50%, 90%) with lead time as an input. Every score is on
years the model never saw, against NOAA's own issued forecast.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

LEADS_H = np.arange(0, 72, 3)
QUANTILES = (0.1, 0.5, 0.9)


def omni_features(O):
    """Hourly solar-wind features (causal rolling windows)."""
    O = O.sort_index().ffill(limit=3)              # past values only: interpolation would use the future
    clock = np.arctan2(O.By_gsm, O.Bz_gsm)
    O = O.assign(newell=(O.V.clip(lower=0) ** (4 / 3)) * (np.hypot(O.By_gsm, O.Bz_gsm) ** (2 / 3))
                 * np.abs(np.sin(clock / 2)) ** (8 / 3))
    H = pd.DataFrame(index=O.index)
    for c in ["Bz_gsm", "V", "N", "B", "Pdyn", "newell"]:
        H[c + "_1"] = O[c]
        H[c + "_3"] = O[c].rolling(3, min_periods=1).mean()
        H[c + "_12"] = O[c].rolling(12, min_periods=3).mean()
    H["bzmin6"] = O.Bz_gsm.rolling(6, min_periods=2).min()
    H["vmax24"] = O.V.rolling(24, min_periods=6).max()
    H["dst"] = O.Dst
    H["dst_d6"] = O.Dst - O.Dst.shift(6)
    return H


def donki_features(issue, valid, D):
    """CME features for each (issue time, valid time): simulations completed before the issue time
    whose predicted Earth arrival is within 7 days before the valid time."""
    out = np.full((len(issue), 6), np.nan)
    if D is None or not len(D):
        return pd.DataFrame(out, columns=["cme_dt_h", "cme_kp", "cme_speed", "cme_n", "cme_glancing", "cme_since_h"])
    comp = D.completed.to_numpy("datetime64[s]").astype("int64")
    arr = D.arrival.to_numpy("datetime64[s]").astype("int64")
    kp = D[["kp_90", "kp_135", "kp_180"]].max(axis=1).to_numpy(float)
    spd = D.speed.to_numpy(float)
    gl = D.glancing.astype(float).to_numpy()
    iss = np.asarray(issue, "datetime64[s]").astype("int64")
    val = np.asarray(valid, "datetime64[s]").astype("int64")
    order = np.argsort(comp)
    comp, arr, kp, spd, gl = comp[order], arr[order], kp[order], spd[order], gl[order]
    for k in range(len(iss)):
        n = np.searchsorted(comp, iss[k], side="left")
        n0 = np.searchsorted(comp, iss[k] - 10 * 86400)
        if n == n0:
            continue
        a = arr[n0:n]
        dt = (val[k] - a) / 3600.0                       # hours since predicted arrival
        m = (dt > -36) & (dt < 7 * 24) & (a > iss[k] - 5 * 86400)
        if not m.any():
            continue
        j = n0 + np.where(m)[0]
        dt = np.full(len(arr), np.nan)
        dt[j] = (val[k] - arr[j]) / 3600.0
        best = j[np.argmin(np.abs(dt[j] - 6))]          # the arrival most relevant to this valid time
        out[k] = [dt[best], np.nanmax(kp[j]) if np.isfinite(kp[j]).any() else np.nan, np.nanmax(spd[j]), len(j),
                  gl[best], (iss[k] - arr[best]) / 3600.0]
    return pd.DataFrame(out, columns=["cme_dt_h", "cme_kp", "cme_speed", "cme_n", "cme_glancing", "cme_since_h"])


def noaa_features(issue, valid, F):
    """The NOAA forecast for each valid time from the latest issue before the issue time."""
    if F is None or not len(F):
        return pd.DataFrame({"noaa_kp": np.nan, "noaa_age_h": np.nan}, index=range(len(issue)))
    iss_list = np.sort(F.issued.unique())
    pos = np.searchsorted(iss_list, np.asarray(issue, "datetime64[ns]"), side="left") - 1
    used = np.where(pos >= 0, iss_list[np.clip(pos, 0, None)], np.datetime64("NaT", "ns"))
    look = F.drop_duplicates(["issued", "valid"], keep="last").set_index(["issued", "valid"]).kp_pred
    key = pd.MultiIndex.from_arrays([pd.DatetimeIndex(used), pd.DatetimeIndex(valid)])
    v = look.reindex(key).to_numpy()
    age = (pd.DatetimeIndex(issue) - pd.DatetimeIndex(used)).total_seconds().to_numpy() / 3600
    return pd.DataFrame({"noaa_kp": v, "noaa_age_h": age})


def build(issue_times, kp, f107_daily, H, D=None, F=None, leads=LEADS_H, with_target=True):
    """Rows (issue time x lead) with features and, if with_target, the observed Kp."""
    T = pd.DatetimeIndex(issue_times)
    base = pd.DataFrame(index=T)
    k1 = kp.shift(freq="3h")                         # by time, so a history ending at T - 3h still reaches T
    base["kp0"] = k1.reindex(T).to_numpy()
    base["kpmax24"] = k1.rolling(8, min_periods=1).max().reindex(T).to_numpy()
    base["kpmean24"] = k1.rolling(8, min_periods=1).mean().reindex(T).to_numpy()
    base["f107"] = f107_daily.reindex(T.floor("D") - pd.Timedelta("1D")).to_numpy()
    hf = H.reindex(T - pd.Timedelta("1h"))
    hf.index = T
    base = base.join(hf)
    base["doy_s"] = np.sin(2 * np.pi * T.dayofyear / 365.25)
    base["doy_c"] = np.cos(2 * np.pi * T.dayofyear / 365.25)
    base["ut"] = T.hour
    parts = []
    for L in leads:
        b = base.copy()
        b["lead"] = L
        v = T + pd.Timedelta(hours=int(L))
        b["valid"] = v
        b["rec27"] = kp.reindex(v - pd.Timedelta("27D")).to_numpy()
        if with_target:
            b["y"] = kp.reindex(v).to_numpy()
        parts.append(b)
    X = pd.concat(parts)
    X["issue"] = X.index
    X = X.reset_index(drop=True)
    X = pd.concat([X, donki_features(X.issue, X.valid, D), noaa_features(X.issue, X.valid, F)], axis=1)
    return X


FEATURES_BASE = ["kp0", "kpmax24", "kpmean24", "f107", "doy_s", "doy_c", "ut", "lead", "rec27",
                 "cme_dt_h", "cme_kp", "cme_speed", "cme_n", "cme_glancing", "cme_since_h"]


def feature_list(X, with_noaa):
    cols = [c for c in X.columns if c.endswith(("_1", "_3", "_12")) or c in ("bzmin6", "vmax24", "dst", "dst_d6")]
    f = FEATURES_BASE + cols
    if with_noaa:
        f += ["noaa_kp", "noaa_age_h"]
    return f


NEAR_H = 6                                     # leads below this use the detailed storm classifier
STORM_BINS = [0, 6, 24, 48, 72]


class KpForecaster:
    def __init__(self, models=None, features=None, meta=None):
        self.models = models or {}
        self.features = features or []
        self.meta = meta or {}

    @classmethod
    def train(cls, X, with_noaa, n_estimators=500, storm_kp=5.0, **kw):
        """Quantile models plus a storm classifier in two parts: leads under NEAR_H hours use the detailed
        model, longer leads a strongly regularised one (chosen by cross-validation on 2001-2021). The warning
        threshold is set per lead bin on held-out 27-day blocks, never on the rows the classifier was fitted to.
        CME columns enter only the regularised classifier: the detailed trees memorise single events."""
        import xgboost as xgb
        f = feature_list(X, with_noaa)
        fq = [c for c in f if not c.startswith("cme_")]
        X = X.dropna(subset=["y"])
        jobs = kw.get("n_jobs", 2)
        near_cfg = dict(n_estimators=n_estimators, max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.8)
        far_cfg = dict(n_estimators=min(400, n_estimators), max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.6,
                       min_child_weight=200, reg_lambda=10)
        ms = {}
        for q in QUANTILES:
            m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=q, n_estimators=n_estimators,
                                 max_depth=7, learning_rate=0.05, subsample=0.7, colsample_bytree=0.8,
                                 tree_method="hist", n_jobs=jobs)
            m.fit(X[fq], X.y)
            ms[q] = m
        yb = (X.y >= storm_kp).astype(int)
        block = ((X.issue - pd.Timestamp("1990-01-01")).dt.days // 27) % 5 == 0
        grid, thr = np.arange(0.05, 0.9, 0.025), [None] * (len(STORM_BINS) - 1)
        for name, cols, cfg in (("storm", fq, near_cfg), ("storm_far", f, far_cfg)):
            def new():
                return xgb.XGBClassifier(tree_method="hist", n_jobs=jobs, **cfg)
            c = new().fit(X[cols][~block], yb[~block])
            p = c.predict_proba(X[cols][block])[:, 1]
            y, lead = X.y[block].to_numpy(), X.lead[block].to_numpy()
            for k, (lo, hi) in enumerate(zip(STORM_BINS[:-1], STORM_BINS[1:])):
                if (lo < NEAR_H) != (name == "storm"):
                    continue
                m = (lead >= lo) & (lead < hi)
                skill = [_det(y[m], np.where(p[m] >= t, 9.0, 0.0), storm_kp)["heidke"] for t in grid]
                thr[k] = float(grid[int(np.argmax([-1 if v is None or not np.isfinite(v) else v for v in skill]))])
            ms[name] = new().fit(X[cols], yb)
        return cls(ms, f, dict(rows=int(len(X)), with_noaa=with_noaa, storm_kp=storm_kp, storm_thresholds=thr,
                               quantile_features=fq))

    def predict(self, X):
        out = pd.DataFrame(index=X.index)
        fq = self.meta.get("quantile_features", self.features)
        for q in QUANTILES:
            out[f"q{int(q * 100)}"] = self.models[q].predict(X[fq])
        if "storm" in self.models:
            out["p_storm"] = self.models["storm"].predict_proba(X[fq])[:, 1]
        if "storm_far" in self.models:
            far = X.lead.to_numpy() >= NEAR_H
            if far.any():
                out.loc[far, "p_storm"] = self.models["storm_far"].predict_proba(X.loc[far, self.features])[:, 1]
        out[["q10", "q50", "q90"]] = out[["q10", "q50", "q90"]].clip(0, 9)
        if "storm_thresholds" in self.meta:
            thr = np.array(self.meta["storm_thresholds"])[np.clip(np.digitize(X.lead, STORM_BINS) - 1, 0, len(STORM_BINS) - 2)]
        else:
            thr = self.meta.get("storm_threshold", 1.1)
        out["storm_warning"] = out.get("p_storm", pd.Series(0, index=out.index)) >= thr
        s = np.sort(out[["q10", "q50", "q90"]].to_numpy(), axis=1)      # no quantile crossing
        out[["q10", "q50", "q90"]] = s
        return out

    def save(self, d):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        for q, m in self.models.items():
            m.save_model(d / (f"{q}.json" if isinstance(q, str) else f"q{int(q * 100)}.json"))
        (d / "meta.json").write_text(json.dumps(dict(features=self.features, **self.meta), indent=1))

    @classmethod
    def load(cls, d):
        import xgboost as xgb
        d = Path(d)
        meta = json.loads((d / "meta.json").read_text())
        ms = {}
        for q in QUANTILES:
            m = xgb.XGBRegressor()
            m.load_model(d / f"q{int(q * 100)}.json")
            ms[q] = m
        for name in ("storm", "storm_far"):
            if (d / f"{name}.json").exists() and (name == "storm" or "storm_thresholds" in meta):
                c = xgb.XGBClassifier()
                c.load_model(d / f"{name}.json")
                ms[name] = c
        return cls(ms, meta.pop("features"), meta)


def _det(y, p, storm_kp):
    o, f = y >= storm_kp, p >= storm_kp
    a, b, c, d = (f & o).sum(), (f & ~o).sum(), (~f & o).sum(), (~f & ~o).sum()
    n = a + b + c + d
    e = ((a + b) * (a + c) + (c + d) * (b + d)) / n if n else 0
    return dict(hit_rate=float(a / (a + c)) if a + c else None, false_alarm_ratio=float(b / (a + b)) if a + b else None,
                heidke=float((a + d - e) / (n - e)) if n - e else None, storms=int(a + c))


def scores(y, pred, noaa=None, storm_kp=5.0):
    """MAE overall and in storm intervals (observed Kp >= 5), and storm detection (hit rate,
    false-alarm ratio, Heidke skill) of the median forecast; with noaa, both on the rows NOAA covers."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)

    def one(yy, pp):
        o = yy >= storm_kp
        return dict(n=int(len(yy)), mae=float(np.mean(np.abs(pp - yy))),
                    mae_storm=float(np.mean(np.abs(pp[o] - yy[o]))) if o.any() else None,
                    storm_detection=_det(yy, pp, storm_kp))
    r = dict(all=one(y, pred))
    if noaa is not None:
        noaa = np.asarray(noaa, float)
        m = ~np.isnan(noaa)
        if m.any():
            r["thermoswarm_on_noaa_rows"] = one(y[m], pred[m])
            r["noaa"] = one(y[m], noaa[m])
    return r
