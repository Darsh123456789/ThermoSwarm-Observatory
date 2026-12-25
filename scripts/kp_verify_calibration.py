"""How often do the Kp verification tools make a false claim? (offline simulation)

Four studies, each on forecasters of exactly equal skill, nominal rate 5%:
  intervals  95% interval of the MAE difference excludes zero (old and new method)
  claims     claim() says anything but "not shown" about an equally good reference
  monitor    monitor's rule, looked at after every step for two years
  real       intervals and monitor on this repository's own forecast errors, with
             the mean difference removed and long stretches resampled

Two kinds of synthetic error. "overlap": innovations between issue and valid time
accumulate, so issues are dependent only through overlap. "persistent": errors are
also autocorrelated in valid time, e-folding about 1.2 days (phi 0.90 per 3 h) or
6 days (phi 0.98), whatever the issue time.

    python scripts/kp_verify_calibration.py [--study NAME] [--scale 0.1]
"""
import argparse
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from observatory import forecast_monitor as fm                              # noqa: E402
from observatory.forecast_bootstrap import BlockBootstrap                   # noqa: E402
from observatory.forecast_claims import claim, holm                         # noqa: E402
from observatory.forecast_verify import LEAD_BINS, dm_test, verify          # noqa: E402

T0 = pd.Timestamp("2025-01-01", tz="UTC")
ERRORS = {"overlap": None, "persistent 0.90": 0.90, "persistent 0.98": 0.98}
YEARS2 = 730  # days
CYCLE = fm.CYCLE_DAYS * 8
BLOCK = fm.BLOCK_DAYS * 8


def ar1(rng, n, phi):
    e = rng.standard_normal(n) * math.sqrt(1 - phi**2)
    e[0] = rng.standard_normal()
    return lfilter([1], [1, -phi], e)


def errors(rng, days, step, phi):
    """Forecast errors, shape (issues, 24 leads); issues every ``step`` slots."""
    v = np.arange(0, days * 8, step)[:, None] + np.arange(24)
    n = days * 8 + 24
    if phi is None:
        return lfilter([math.sqrt(0.19)], [1, -0.9], rng.standard_normal(n)[v], axis=1)
    return 0.8 * ar1(rng, n, phi)[v] + 0.6 * rng.standard_normal(v.shape)


def se(p, n):
    return 100 * math.sqrt(max(p * (1 - p), 1e-9) / n)


# -- intervals ---------------------------------------------------------------

def mean_of(s):
    return s[..., 1] / s[..., 0]


def old_interval_excludes(d, slot, rng, n_boot=400):
    """The method this replaces: plain percentile interval, 3-day moving blocks."""
    n = slot.max() + 1
    c = [np.r_[0, np.cumsum(np.bincount(slot, w, n))] for w in (np.ones(len(d)), d)]
    start = rng.integers(0, n - 23, (n_boot, math.ceil(n / 24)))
    num, den = ((x[start + 24] - x[start]).sum(axis=1) for x in (c[1], c[0]))
    lo, hi = np.percentile(num / den, [2.5, 97.5])
    return lo > 0 or hi < 0


def one_interval(args):
    seed, days, step, phi = args
    rng = np.random.default_rng([1, seed])
    d = np.abs(errors(rng, days, step, phi)) - np.abs(errors(rng, days, step, phi))
    issue = np.arange(0, days * 8, step)
    out = []
    for lo, hi in LEAD_BINS:
        lead = np.arange(lo // 3, hi // 3)
        x = d[:, lead].ravel()
        slot = (issue[:, None] + lead).ravel()
        slot = slot - slot.min()
        valid = T0 + pd.to_timedelta(3 * slot, unit="h")
        ci = BlockBootstrap(valid, 500, seed).interval(
            np.column_stack([np.ones(len(x)), x]), mean_of)["ci95"]
        dm = dm_test(x, T0 + pd.to_timedelta(3 * np.repeat(issue, len(lead)), unit="h"), hi)
        out.append([old_interval_excludes(x, slot, rng), ci[0] > 0 or ci[1] < 0,
                    dm["p_value"] < 0.05, dm["p_value_long_lag"] < 0.05])
    return out


def intervals(pool, scale):
    n = int(1000 * scale)
    print(f"\nINTERVALS: coverage in %, {n} repeats (standard error about "
          f"{se(.05, n):.1f}); DM columns are rejection rates in %")
    print("errors            issues   days  bin      old   NEW   DM  DM-long")
    for name, phi in ERRORS.items():
        for step, every in ((8, "daily"), (1, "3-hourly")):
            for days in (200, YEARS2):
                r = np.mean(pool.map(one_interval, [(s, days, step, phi) for s in range(n)],
                                     chunksize=10), axis=0)
                for (lo, hi), x in zip(LEAD_BINS, r):
                    print(f"{name:16s}  {every:8s} {days:4d}  {lo:2d}-{hi:<2d}h "
                          f"{100 - 100 * x[0]:5.1f} {100 - 100 * x[1]:5.1f}"
                          f" {100 * x[2]:5.1f} {100 * x[3]:5.1f}", flush=True)


# -- claims ------------------------------------------------------------------

def one_claims(args):
    """Full pipeline; NOAA is exactly as good as ours, so any claim on it is false."""
    seed, days, phi = args
    rng = np.random.default_rng([2, seed])
    n = days * 8 + 24
    kp = np.clip(np.round(2.2 * np.exp(0.5 * ar1(rng, n + 1, 0.85)) * 3) / 3, 0, 9)
    times = pd.date_range(T0 - pd.Timedelta("3h"), periods=n + 1, freq="3h")
    issue = np.repeat(np.arange(days) * 8, 24)
    lead = np.tile(np.arange(24), days)
    obs = kp[1 + issue + lead]
    ours, noaa = (np.clip(obs + 0.8 * errors(rng, days, 8, phi).ravel(), 0, 9)
                  for _ in range(2))
    table = pd.DataFrame({
        "issue": times[1 + issue], "valid": times[1 + issue + lead], "lead": 3 * lead,
        "q10": ours - 1, "q50": ours, "q90": ours + 1, "p_storm": 0.05,
        "storm_warning": ours >= 5, "noaa_kp": noaa})
    r = verify(table, pd.Series(kp, index=times), n_boot=500, seed=seed)
    said = claim(r)
    rows = [h for h in r["headline"]["scores"] if h["reference"] == "noaa"]
    heidke = [h["ci95"] for h in rows if h["score"] == "heidke_kp5" and h["ci95"]]
    return (any(said[h["name"]] != "not shown" for h in rows),
            any(h["p_value"] is not None and h["p_value"] < 0.05 for h in rows),
            np.mean([c[0] > 0 or c[1] < 0 for c in heidke]) if heidke else np.nan)


def claims(pool, scale):
    n = int(400 * scale)
    print(f"\nCLAIMS: % of runs with a false claim among the 8 scores against an equal "
          f"reference, {n} runs of 365 daily issues")
    print("errors            claim()   any raw p<0.05   Heidke interval coverage")
    for name, phi in ERRORS.items():
        r = np.array(pool.map(one_claims, [(s, 365, phi) for s in range(n)], chunksize=4))
        print(f"{name:16s}  {100 * r[:, 0].mean():5.1f}     {100 * r[:, 1].mean():5.1f}"
              f"            {100 - 100 * np.nanmean(r[:, 2]):5.1f}", flush=True)


# -- monitor -----------------------------------------------------------------

def ever_claimed(d):
    """monitor's rule on per-issue differences (series, issues): (family, single).

    e-values change only when a block finishes, so the largest over finished blocks
    is the largest over every 3-hourly look; Holm on it is the final state of the
    replay in ``monitor``, where claims are never withdrawn.
    """
    cycles = d.shape[1] // CYCLE
    x = d[:, :cycles * CYCLE].reshape(len(d), cycles, CYCLE)[:, :, :BLOCK].mean(axis=2)
    top = fm.log_e_process(x).max(axis=1)
    return min(holm(np.exp(-top))) <= 0.05, top >= math.log(20)


def one_monitor(args):
    seed, phi = args
    rng = np.random.default_rng([3, seed])
    ours, a, b = (np.abs(errors(rng, YEARS2, 1, phi)) for _ in range(3))
    d = np.array([(ours - r)[:, lo // 3:hi // 3].mean(axis=1)
                  for lo, hi in LEAD_BINS for r in (a, b)])
    family, single = ever_claimed(d)
    # what repeated looking does to an ordinary p-value: daily issues, weekly looks
    x, naive = d[4][::8], False
    if seed < 300:
        issue = T0 + pd.to_timedelta(np.arange(YEARS2), unit="D")
        naive = any(dm_test(x[:k], issue[:k], 48)["p_value"] < 0.05
                    for k in range(60, YEARS2 + 1, 7))
    return family, single.mean(), naive


def monitor_study(pool, scale):
    n = int(4000 * scale)
    print(f"\nMONITOR: % of two-year records (5840 three-hourly issues, a look at every "
          f"step) with any false claim, {n} records")
    print("errors            8 series, Holm   one series   ordinary DM p, weekly looks")
    for name, phi in ERRORS.items():
        r = np.array(pool.map(one_monitor, [(s, phi) for s in range(n)], chunksize=20),
                     dtype=float)
        k = min(n, 300)
        print(f"{name:16s}  {100 * r[:, 0].mean():6.2f} +- {se(r[:, 0].mean(), n):.2f}"
              f"  {100 * r[:, 1].mean():6.2f}       {100 * r[:k, 2].mean():5.1f}", flush=True)


# -- real errors -------------------------------------------------------------

def real_errors():
    """Per-issue MAE differences on a full 3-hourly grid: {(bin, reference): array}."""
    from kp_verify_backtest import backtest
    table, kp = backtest()
    t = table.dropna(subset=["noaa_kp"])
    y = kp.reindex(t.valid).to_numpy()
    last = kp.reindex(t.issue - pd.Timedelta("3h")).to_numpy()
    grid = pd.date_range(t.issue.min(), t.issue.max(), freq="3h")
    out = {}
    for lo, hi in LEAD_BINS:
        m = ((t.lead >= lo) & (t.lead < hi)).to_numpy()
        for ref, f in (("noaa", t.noaa_kp.to_numpy()), ("persistence", last),
                       ("climatology", np.full(len(t), 4 / 3))):
            d = pd.Series((np.abs(t.q50 - y) - np.abs(f - y))[m].to_numpy())
            out[f"{lo}-{hi}h", ref] = d.groupby(
                t.issue[m].to_numpy()).mean().reindex(grid).to_numpy()
    return out


def real(pool, scale):
    n = int(4000 * scale)
    series = real_errors()
    print("\nREAL ERRORS, mean removed (missing issues set to zero difference)")
    print("Records of two years are rebuilt from random stretches of the given length, so "
          "dependence up to that length is kept.")
    centred = {k: np.nan_to_num(d - np.nanmean(d)) for k, d in series.items()}
    m = len(next(iter(centred.values())))
    t_look = YEARS2 * 8
    issue = T0 + pd.to_timedelta(3 * np.arange(t_look), unit="h")
    print("stretch  monitor family   worst single: noaa/persistence   climatology"
          f"   ({n} records)")
    n_ci = int(600 * scale)
    coverage = {}
    for days in (27, 54, 108):
        rng = np.random.default_rng([4, days])
        family, single = [], {k: [] for k in centred}
        cover = {k: [] for k in centred}
        for i in range(n):
            start = rng.integers(0, m, math.ceil(t_look / (days * 8)))
            idx = ((start[:, None] + np.arange(days * 8)) % m).ravel()[:t_look]
            d = {k: x[idx] for k, x in centred.items()}
            fam, _ = ever_claimed(np.array([x for k, x in d.items()
                                            if k[1] != "climatology"]))
            family.append(fam)
            for k, x in d.items():
                single[k].append(ever_claimed(x[None])[1][0])
                if i < n_ci:
                    ci = BlockBootstrap(issue, 400, i).interval(
                        np.column_stack([np.ones(t_look), x]), mean_of)["ci95"]
                    cover[k].append(ci[0] <= 0 <= ci[1])
        s = {k: 100 * np.mean(v) for k, v in single.items()}
        print(f"{days:4d} d   {100 * np.mean(family):6.2f} +- {se(np.mean(family), n):.2f}"
              f"      {max(v for k, v in s.items() if k[1] != 'climatology'):5.2f}"
              f"                            {max(v for k, v in s.items() if k[1] == 'climatology'):5.2f}",
              flush=True)
        coverage[days] = {k: 100 * np.mean(v) for k, v in cover.items()}
    print(f"\n95% interval coverage on the same rebuilt records ({n_ci} records), %")
    print("series                    27 d    54 d   108 d")
    for k in centred:
        print(f"{k[0]:7s} {k[1]:12s}", *(f"{coverage[x][k]:7.1f}" for x in coverage))
    print("\nDays until monitor's single-series claim (e >= 20), true difference kept, "
          "starting every 30 days: median [worst]")
    for k, x in series.items():
        filled = np.where(np.isnan(x), np.nanmean(x), x)
        waits = []
        for s in range(0, m - t_look, 240):
            y = filled[s:s + t_look]
            c = t_look // CYCLE
            e = fm.log_e_process(y[:c * CYCLE].reshape(c, CYCLE)[:, :BLOCK].mean(axis=1))
            hit = np.flatnonzero(e >= math.log(20))
            waits.append((hit[0] + 1) * fm.CYCLE_DAYS if len(hit) else math.inf)
        print(f"{k[0]:7s} {k[1]:12s} {np.nanmean(x):+.3f}  {np.median(waits):5.0f} [{max(waits):.0f}]")


STUDIES = {"intervals": intervals, "claims": claims, "monitor": monitor_study, "real": real}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", choices=STUDIES, action="append")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the repeats")
    args = ap.parse_args()
    with Pool() as pool:
        for name in args.study or STUDIES:
            STUDIES[name](pool, args.scale)


if __name__ == "__main__":
    main()
