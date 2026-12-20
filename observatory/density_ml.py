"""ThermoSwarm-DA, part 1: a machine-learned storm-time correction to NRLMSIS 2.1.

Target:   y = ln(rho_observed / rho_MSIS)   from accelerometer / POD densities (CHAMP, GRACE, GRACE-FO, Swarm)
Inputs:   position and local time, season, solar flux, and the recent HISTORY of geomagnetic activity
          (the thermosphere responds to storms over hours to days, so lagged and accumulated ap
          carry most of the storm signal), optionally the live multi-object decay signal from the
          whole catalogue (part 2, observatory/density_da.py).
Output:   median and 5% / 95% quantiles of y (gradient-boosted quantile trees), then split-conformal
          calibration so the 90% interval holds 90% of out-of-sample errors.

The model never sees the satellites it is tested on: GRACE-FO and Swarm B are held out entirely.
"""
import json

import numpy as np
import pandas as pd

FEATURES = ["alt_km", "sin_lat", "cos_lat", "lat_abs", "sin_lst", "cos_lst", "sin_doy", "cos_doy",
            "f107", "f107a", "df107", "kp", "kp_max24", "ap24", "ap_3h", "ap_6h", "ap_9h", "ap_12h",
            "ap_mean12", "ap_mean48", "ap_mean96", "ap_int_decay", "h_since_storm", "sza_proxy"]
QUANTILES = (0.05, 0.5, 0.95)


def ap_history(three):
    """Lagged and accumulated ap features on the 3-hourly grid."""
    ap = three.ap.astype(float)
    h = pd.DataFrame(index=ap.index)
    for lag in (1, 2, 3, 4):
        h[f"ap_{3 * lag}h"] = ap.shift(lag)
    h["ap_mean12"] = ap.rolling(4, min_periods=1).mean()
    h["ap_mean48"] = ap.rolling(16, min_periods=1).mean()
    h["ap_mean96"] = ap.rolling(32, min_periods=1).mean()
    # exponentially decaying storm energy (e-folding ~ 12 h, the thermosphere's recovery time scale)
    w = np.exp(-3.0 / 12.0)
    acc, out = 0.0, np.empty(len(ap))
    for i, a in enumerate(np.nan_to_num(ap.to_numpy())):
        acc = acc * w + a
        out[i] = acc
    h["ap_int_decay"] = out * (1 - w)
    storm = (three.kp >= 4.67).to_numpy()
    last, hs = -1e9, np.empty(len(ap))
    for i, s in enumerate(storm):
        if s:
            last = i
        hs[i] = min(240.0, (i - last) * 3.0)
    h["h_since_storm"] = hs
    return h


def features(df, three):
    """Feature matrix for rows with columns t, lat_gd, alt_km, lst_h, f107, f107a, kp, kp_max24, ap24."""
    h = ap_history(three)
    k = df.t.dt.floor("3h")
    X = pd.DataFrame(index=df.index)
    X["alt_km"] = df.alt_km
    lat = np.radians(df.lat_gd.astype(float))
    X["sin_lat"], X["cos_lat"], X["lat_abs"] = np.sin(lat), np.cos(lat), np.abs(df.lat_gd)
    lst = 2 * np.pi * df.lst_h.astype(float) / 24
    X["sin_lst"], X["cos_lst"] = np.sin(lst), np.cos(lst)
    doy = 2 * np.pi * df.t.dt.dayofyear / 365.25
    X["sin_doy"], X["cos_doy"] = np.sin(doy), np.cos(doy)
    X["f107"], X["f107a"] = df.f107, df.f107a
    X["df107"] = df.f107 - df.f107a
    X["kp"], X["kp_max24"], X["ap24"] = df.kp, df.kp_max24, df.ap24
    for c in ("ap_3h", "ap_6h", "ap_9h", "ap_12h", "ap_mean12", "ap_mean48", "ap_mean96", "ap_int_decay", "h_since_storm"):
        X[c] = h[c].reindex(k).to_numpy()
    # crude solar-zenith proxy: daytime high latitudes in summer heat differently
    X["sza_proxy"] = np.cos(lst - np.pi) * np.cos(lat) + np.sin(lat) * np.sin(np.radians(23.44) * np.sin(doy - 1.39))
    return X[FEATURES].astype("float32")


class DensityModel:
    def __init__(self, boosters=None, conformal=None, meta=None):
        self.boosters = boosters or {}
        self.conformal = conformal or {}
        self.meta = meta or {}

    @classmethod
    def fit(cls, X, y, Xcal, ycal, rounds=1500, seed=0, nthread=4, extra_features=()):
        import xgboost as xgb
        feats = list(X.columns)
        dtr = xgb.DMatrix(X, label=y, feature_names=feats, nthread=nthread)
        dcal = xgb.DMatrix(Xcal, label=ycal, feature_names=feats, nthread=nthread)
        boosters = {}
        for q in QUANTILES:
            p = dict(objective="reg:quantileerror", quantile_alpha=q, tree_method="hist", max_depth=8, eta=0.05,
                     subsample=0.7, colsample_bytree=0.8, min_child_weight=50, seed=seed, nthread=nthread)
            boosters[q] = xgb.train(p, dtr, rounds, evals=[(dcal, "cal")], early_stopping_rounds=100, verbose_eval=False)
        m = cls(boosters, meta=dict(features=feats, rounds={str(q): b.best_iteration for q, b in boosters.items()}))
        lo, med, hi = m.predict_raw(Xcal)
        # split-conformal (CQR): widen the quantile band by the 90% quantile of the conformity score
        s = np.maximum(lo - ycal, ycal - hi)
        n = len(s)
        m.conformal["q90"] = float(np.quantile(s, min(1.0, np.ceil((n + 1) * 0.9) / n)))
        return m

    def predict_raw(self, X):
        import xgboost as xgb
        d = xgb.DMatrix(X[self.meta["features"]], feature_names=self.meta["features"])
        out = [b.predict(d, iteration_range=(0, b.best_iteration + 1)) for b in (self.boosters[q] for q in QUANTILES)]
        lo, med, hi = np.sort(np.vstack(out), axis=0)
        return lo, med, hi

    def predict(self, X):
        """(median, lower, upper) of ln(rho/rho_MSIS), conformal 90% interval."""
        lo, med, hi = self.predict_raw(X)
        c = self.conformal.get("q90", 0.0)
        return med, lo - c, hi + c

    def save(self, folder):
        from pathlib import Path
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for q, b in self.boosters.items():
            b.save_model(folder / f"q{int(q * 100):02d}.json")
        (folder / "meta.json").write_text(json.dumps(dict(meta=self.meta, conformal=self.conformal), indent=1))

    @classmethod
    def load(cls, folder):
        import xgboost as xgb
        from pathlib import Path
        folder = Path(folder)
        info = json.loads((folder / "meta.json").read_text())
        boosters = {}
        for q in QUANTILES:
            b = xgb.Booster()
            b.load_model(folder / f"q{int(q * 100):02d}.json")
            boosters[q] = b
        m = cls(boosters, info["conformal"], info["meta"])
        return m


def scores(y, pred, lo=None, hi=None):
    """Skill in ln-density: bias, RMS, and the share of errors within a factor; interval coverage."""
    e = pred - y
    out = dict(n=int(len(y)), bias=float(np.mean(e)), rms=float(np.sqrt(np.mean(e ** 2))),
               mae=float(np.mean(np.abs(e))), within_10pct=float(np.mean(np.abs(e) < np.log(1.1))),
               within_25pct=float(np.mean(np.abs(e) < np.log(1.25))))
    if lo is not None:
        out["coverage90"] = float(np.mean((y >= lo) & (y <= hi)))
        out["median_width_factor"] = float(np.exp(np.median(hi - lo)))
    return out
