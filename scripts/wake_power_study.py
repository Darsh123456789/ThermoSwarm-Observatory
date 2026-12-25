"""Error rate, signal loss and power of the wake null test on synthetic data (no real data used).

  python scripts/wake_power_study.py --runs 1000 --out .cache/wake/power_study.json

Each run is a new synthetic catalogue (tests/wake_synth.py) put through run_test. The steps:

1. no effect: false-positive rate with independent and with tracking-like TLE errors, with and
   without miss-distance errors, sparse and crowded;
2. a large effect: share that survives TLE fitting (Config.fit_response) and miss errors;
3. an effect at the corrected minimum detectable size: power;
4. error rate and power at the planned size: 3,000 objects, 15 approaches a day within 20 km.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from wake_synth import simulate, wake  # noqa: E402

TRACKING = {"tracking": True}
MISS = {"tracking": True, "miss_sigma_km": 1.0}
PLANNED = {"tracking": True, "miss_sigma_km": 1.0, "n_obj": 3000, "rate_20km": 15.0}
CROWDED = {"tracking": True, "miss_sigma_km": 1.0, "rate_20km": 30.0, "effect_km": 1.0}


def one(job) -> list[float]:
    seed, effect, options, draws = job
    r = wake.run_test(*simulate(seed, effect, **options), replace(wake.Config(draws=draws), seed=seed))
    if r["status"] != "ok":
        return [np.nan] * 10
    p, m = r["primary"], r["minimum_detectable_effect"]
    u = r["diagnostics"]["unweighted_mean"]
    f = m["factors"]
    return [
        p["p"], u["p"], p["estimate"], *p["ci95"], m["normalised"],
        f["straddling_pair"], f["miss_distance"], u["se"] * m["normalised"] / p["se"], p["se"],
    ]  # fmt: skip


def summarise(x: np.ndarray, effect: float) -> dict:
    ok = x[np.isfinite(x[:, 0])]
    share, plain = (ok[:, 0] < 0.05).mean(), (ok[:, 1] < 0.05).mean()
    seen = ok[:, 2] / ok[:, 6]
    out = {
        "runs": len(ok),
        "not_run": len(x) - len(ok),
        "effect": effect,
        "rejected": float(share),
        "rejected_se": float(np.sqrt(share * (1 - share) / len(ok))),
        "rejected_unweighted": float(plain),
        "mean_observed_effect": float(seen.mean()),
        "mean_observed_effect_se": float(seen.std(ddof=1) / np.sqrt(len(ok))),
        "mde_observed_scale": float(np.mean(ok[:, 5] / ok[:, 6])),
        "mde_observed_scale_unweighted": float(np.mean(ok[:, 8] / ok[:, 6])),
        "true_sd_of_estimate": float(ok[:, 2].std(ddof=1)),
        "stated_se": float(np.mean(ok[:, 9])),
        "miss_factor": float(ok[:, 7].mean()),
    }
    if effect == 0:
        out["interval_covers_zero"] = float(((ok[:, 3] <= 0) & (ok[:, 4] >= 0)).mean())
    else:
        out["surviving_share"] = out["mean_observed_effect"] / effect
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--draws", type=int, default=999)
    ap.add_argument("--seed", type=int, default=20_000_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / ".cache" / "wake" / "power_study.json")
    args = ap.parse_args(argv)
    result, block = {"draws": args.draws, "seed": args.seed}, 0
    with ProcessPoolExecutor(args.workers) as pool:

        def study(name, effect, options, runs):
            nonlocal block
            block += 1
            jobs = [(args.seed + block * 100_000 + k, effect, options, args.draws) for k in range(runs)]
            rows = np.array(list(pool.map(one, jobs, chunksize=8)))
            result[name] = summarise(rows, effect)
            print(name, json.dumps(result[name]), flush=True)
            return result[name]

        study("null_independent_errors", 0, {}, args.runs)
        study("null_tracking_errors", 0, TRACKING, 2 * args.runs)
        null = study("null_tracking_and_miss_errors", 0, MISS, args.runs)
        study("null_crowded_1km", 0, CROWDED, args.runs)

        few, big = max(args.runs // 2, 8), 0.3
        base = study("large_effect_independent_errors", big, {}, few)
        fit = study("large_effect_tracking_errors", big, TRACKING, few)
        sudden = {**TRACKING, "effect_hours": 1}
        study("large_sudden_effect_tracking_errors", big, sudden, few)
        both = study("large_effect_tracking_and_miss_errors", big, MISS, few)
        response = fit["surviving_share"] / base["surviving_share"]
        result["fit_response"] = response
        result["miss_factor_simulated"] = both["surviving_share"] / fit["surviving_share"]

        def corrected_mde(null):
            return null["mde_observed_scale"] / response / null["miss_factor"]

        study("power_at_corrected_mde", corrected_mde(null), MISS, args.runs)
        study("power_at_uncorrected_mde", null["mde_observed_scale"], MISS, args.runs)
        planned = study("null_planned_size", 0, PLANNED, args.runs)
        study("power_planned_size", corrected_mde(planned), PLANNED, args.runs // 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if not isinstance(v, dict)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
