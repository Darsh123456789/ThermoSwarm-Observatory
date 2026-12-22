"""ThermoSwarm Predictor, final stage: a learned, lead-time-dependent combination of numerical
predictions (orbit/drag fit + AI density, driven by different space-weather forecasts) and SGP4 from
the latest element set.

The members make partly independent errors: the numerical prediction is better in the first hours (it
smooths several element sets) and when the coming space weather is known; SGP4 carries the operator
fit's mean motion through the middle leads; the bias-corrected NOAA forecast helps inside the
forecast's 3 days and the raw forecast beyond. For each lead-time bin the weights minimise the median
3-D error on precise-orbit truth:   r = sum_k w_k r_k + (1 - sum_k w_k) r_sgp4.
Weights are fitted on all validation periods for operations; reported scores are leave-one-period-out
(each period predicted with weights fitted on the others)."""
import itertools
import json

import numpy as np

EDGES = [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7.01]


class Blend:
    def __init__(self, weights=None, variants=("pred_ml",)):
        self.variants = list(variants) if not isinstance(variants, str) else [variants]
        w = weights or [[0.5 / len(self.variants)] * len(self.variants)] * (len(EDGES) - 1)
        self.weights = [list(x) if isinstance(x, (list, tuple)) else [x] for x in w]

    @property
    def variant(self):
        return self.variants[0]

    def w(self, lead_days):
        b = np.clip(np.digitize(np.asarray(lead_days, float), EDGES) - 1, 0, len(self.weights) - 1)
        return np.asarray(self.weights)[b]                       # (..., n_variants)

    def combine(self, r_pred, r_sgp4, lead_days):
        """r_pred: one array (first variant) or a list, one per variant."""
        preds = r_pred if isinstance(r_pred, (list, tuple)) else [r_pred]
        W = self.w(lead_days)
        W = W.reshape(W.shape[:-1] + (1,) + W.shape[-1:]) if np.ndim(r_sgp4) > 1 else W
        out = np.asarray(r_sgp4, float) * (1 - W[..., : len(preds)].sum(-1))
        for k, p in enumerate(preds):
            out = out + W[..., k] * np.asarray(p, float)
        return out

    @staticmethod
    def _wide(E, variants):
        key = ["sat", "epoch_jd", "lead_days"]
        W = E[E.variant.isin(list(variants) + ["sgp4"])].pivot_table(index=key + ["window", "kind"], columns="variant",
                                                                    values=["dR", "dT", "dN"]).dropna().reset_index()
        W.columns = ["_".join([c for c in col if c]) for col in W.columns]
        return W

    @classmethod
    def fit(cls, E, variants=("pred_ml",), step=0.1):
        variants = [variants] if isinstance(variants, str) else list(variants)
        W = cls._wide(E, variants) if "variant" in E else E
        b = np.digitize(W.lead_days, EDGES) - 1
        grid = [g for g in itertools.product(np.arange(0, 1 + 1e-9, step), repeat=len(variants)) if sum(g) <= 1 + 1e-9]
        ws = []
        for k in range(len(EDGES) - 1):
            g = W[b == k]
            if not len(g):
                ws.append([0.5 / len(variants)] * len(variants))
                continue
            S = {c: g[f"d{c}_sgp4"].to_numpy() for c in "RTN"}
            Pm = {(v, c): g[f"d{c}_{v}"].to_numpy() for v in variants for c in "RTN"}

            def med(a):
                tot = 0.0
                for c in "RTN":
                    e = S[c] * (1 - sum(a)) + sum(w_ * Pm[(v, c)] for w_, v in zip(a, variants))
                    tot = tot + e ** 2
                return np.median(np.sqrt(tot))
            ws.append([float(x) for x in min(grid, key=med)])
        return cls(ws, variants)

    def to_json(self):
        return json.dumps(dict(edges=EDGES, weights=self.weights, variants=self.variants), indent=1)

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        if d.get("edges", EDGES) != EDGES:
            raise ValueError("blend weights were fitted on other lead-time bins")
        return cls(d["weights"], d.get("variants") or [d.get("variant", "pred_ml")])
