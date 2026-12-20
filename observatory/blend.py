"""ThermoSwarm Predictor, final stage: a learned, lead-time-dependent combination of the numerical
prediction (orbit/drag fit + AI density) and SGP4 from the latest element set.

The two make partly independent errors: the numerical prediction is better in the first hours (it
smooths several element sets) and when the coming space weather is known; SGP4 carries the operator
fit's mean motion through the middle leads. For each lead-time bin the weight w minimises the median
3-D error on precise-orbit truth:   r = w * r_predictor + (1 - w) * r_sgp4.
Weights are fitted on all validation windows for operations; the report quotes leave-one-window-out
scores (each window predicted with weights fitted on the others)."""
import json

import numpy as np

EDGES = [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7.01]


class Blend:
    def __init__(self, weights=None, variant="pred_ml"):
        self.weights = weights or [0.5] * (len(EDGES) - 1)
        self.variant = variant

    def w(self, lead_days):
        b = np.clip(np.digitize(np.asarray(lead_days, float), EDGES) - 1, 0, len(self.weights) - 1)
        return np.asarray(self.weights)[b]

    def combine(self, r_pred, r_sgp4, lead_days):
        w = self.w(lead_days)[..., None]
        return w * np.asarray(r_pred) + (1 - w) * np.asarray(r_sgp4)

    @staticmethod
    def _wide(E, variant):
        key = ["sat", "epoch_jd", "lead_days"]
        W = E[E.variant.isin([variant, "sgp4"])].pivot_table(index=key + ["window", "kind"], columns="variant",
                                                            values=["dR", "dT", "dN"]).dropna().reset_index()
        W.columns = ["_".join([c for c in col if c]) for col in W.columns]
        return W

    @classmethod
    def fit(cls, E, variant="pred_ml", grid=np.linspace(0, 1, 21)):
        W = cls._wide(E, variant) if "variant" in E else E
        b = np.digitize(W.lead_days, EDGES) - 1
        ws = []
        for k in range(len(EDGES) - 1):
            g = W[b == k]
            if not len(g):
                ws.append(0.5)
                continue
            def med(a):
                return np.median(np.sqrt(sum((a * g[f"d{c}_{variant}"] + (1 - a) * g[f"d{c}_sgp4"]) ** 2 for c in "RTN")))
            ws.append(float(min(grid, key=med)))
        return cls(ws, variant)

    def to_json(self):
        return json.dumps(dict(edges=EDGES, weights=self.weights, variant=self.variant), indent=1)

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        return cls(d["weights"], d.get("variant", "pred_ml"))
