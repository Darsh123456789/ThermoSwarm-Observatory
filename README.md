# ThermoSwarm Observatory

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24115049.svg)](https://doi.org/10.5281/zenodo.24115049)

**A public, tamper-evident referee for satellite-drag forecasts, and a daily storm-time
drag-uncertainty bulletin, built from the orbital decay of about a thousand objects already
in orbit.**

Every day the Observatory:

1. **Collects** new element sets for 1,137 low-Earth-orbit objects (200–800 km, near-circular)
   and turns each object's orbital decay into an orbit-averaged measurement of
   thermospheric density, relative to NRLMSIS 2.1 (method of the ThermoSwarm paper,
   [doi:10.5281/zenodo.23675174](https://doi.org/10.5281/zenodo.23675174)).
2. **Maps the bias** of NRLMSIS 2.1 in twelve 50-km altitude bands: how much more or less
   air there is than the model says, with bootstrap confidence intervals.
3. **Forecasts** the density ratio for every object over the next 72 hours with four
   built-in models (NRLMSIS as issued, persistence, a 7-day baseline and the ThermoSwarm
   gradient-boosted model) plus any model submitted by an outside team, and attaches
   **90% error bars** from a model-agnostic adaptive conformal layer, separately for quiet
   and storm conditions.
4. **Translates** the drag uncertainty into **collision-probability uncertainty**: for each
   conjunction it reports the nominal Pc, a storm-aware Pc and the worst case across the
   72-hour error bar, and flags conjunctions whose risk category could change.
5. **Commits** all forecasts to an append-only, SHA-256 hash-chained registry *before* the
   verifying observations exist, then scores them automatically when they arrive, and
   publishes a leaderboard.
6. **Publishes** a web page and a JSON feed through GitHub Actions and GitHub Pages.

On top of that density layer, **Sentinel** works on the whole public catalogue (~30,000 objects) every day:

7. **Screens every object against every other** for the next 72 hours (k-d-tree sieve on an SGP4
   time grid, sub-millisecond refinement of each closest approach), and computes each approach's
   collision probability with an **empirical, calibrated covariance** for public element sets, the
   **official per-object hard-body radii** where known, and the day's measured storm-drag interval
   (worst case and dilution flagged).
8. **Plans avoidance**: the smallest burn, and when, that brings each risky approach below 1 in a
   million (Hill-equation burn effects, checked against numerical integration with J2).
9. **Storm Watch**: when NOAA forecasts a storm, an advisory before it arrives (expected extra
   position error by altitude and lead time, approaches that change most, satellites that should
   prepare contingency burns), from a **storm rule** fitted on every storm in a year of data; a G2
   "what if" when none is forecast.
10. **Finds what nobody announced**: storm-aware manoeuvre detection, break-ups and their time,
    sub-satellite releases traced to their parent, possible dockings, re-entries with calibrated
    windows, drag-signature changes, and **unseen objects**: impacts by debris too small to track,
    reconstructed from the struck object's orbit change, with the impactor's orbital plane and
    clustering of several impacts into a hidden debris population.
11. **Speaks the standard**: the riskiest approaches as CCSDS Conjunction Data Messages.
12. **Is checked against the official TraCSS test set** (The Aerospace Corporation's CSieve answer
    keys, CC0) – see below – and, every day, against CelesTrak SOCRATES and the Space Force's public
    CDMs (agreement published in the feed and in `store/sentinel_benchmark.csv`).

Verified so far (all retrospective, not pre-registered):

| Check | Result |
| --- | --- |
| Pc vs the official answer key, 1,196,925 conjunctions | within 1% for 99.99%; risk category 100% |
| Screening from the official ephemerides (spherical) | recall 99.72%, precision 99.79%; median TCA difference 0.009 ms |
| Storm-time uncertainty, January 2025 storm week (Kp 8), 90% bound | radial 89.1%, along-track 87.1%, cross-track 79.5% (IV&V COVGEN: 81.3 / 65.7 / 90.0); storm rule fitted only on later storms |

A 3D map (`docs/globe.html`) shows the catalogue live, each close approach with its avoidance
options, every alert, and a replay of the official test week of January 2025 under the G4 storm.

> **Status.** Research prototype by a high-school student. It is not an operational
> product, is not affiliated with or endorsed by NOAA, the Office of Space Commerce,
> TraCSS, the U.S. Space Force or any other agency, and its Pc categories are illustrative
> thresholds (high >= 1e-4, medium >= 1e-6), not official ones. Element sets carry no covariance;
> Pc values are estimates from a calibrated error model, not operational conjunction data messages.

## Why it matters

Drag is the largest source of error in low-Earth-orbit predictions during geomagnetic
storms, and collision-probability (Pc) screening inherits that error. Today a satellite
operator receiving a conjunction warning during a storm has no independent, measured
statement of how wrong the density model is likely to be *at their altitude* over the next
three days. The Observatory provides that statement, and it does so with forecasts that
are publicly committed in advance, so their skill can be checked by anyone rather than
claimed after the fact.

## Full-year replay (backtest)

The pipeline was run causally, day by day, over a full year of archived element sets
(forecasts issued only from information available at the time, models retrained weekly,
error bars updated only from already-verified forecasts). This is a **backtest**: it
was not pre-registered, and it is kept in `replay/` under a separate `backtest` stream so
it can never be confused with live forecasts in `registry/`.

293 daily forecast files, 2025-11-19 to 2026-09-15, 1,129 objects, 98,019 verified
72-hour windows per model (392,076 forecast–outcome pairs). Errors are the 72-hour
along-track position error implied by each density forecast. The registry for this stream
verifies end to end (`293 daily commits verified`).

**All conditions**

| Model | Median error (km) | RMS error (km) | 90th pct (km) | RMS skill vs NRLMSIS | 90% interval coverage | Interval score |
|---|---|---|---|---|---|---|
| persistence | 2.56 | 45.0 | 25.3 | +0.302 | 91.0% | 0.852 |
| thermoswarm-gb | 2.72 | 47.1 | 28.8 | +0.270 | 91.1% | 0.721 |
| baseline-7d | 2.90 | 48.3 | 29.8 | +0.251 | 90.7% | 0.753 |
| nrlmsis-2.1 | 3.51 | 64.5 | 37.6 | +0.000 | 90.5% | 0.883 |

**Storm conditions** (Kp ≥ 5− in the previous 24 h, or within 48 h of storm onset; 24,458 windows)

| Model | Median error (km) | RMS error (km) | 90th pct (km) | RMS skill vs NRLMSIS | 90% interval coverage | Interval score |
|---|---|---|---|---|---|---|
| thermoswarm-gb | 3.12 | 46.6 | 32.4 | +0.171 | 90.8% | 0.748 |
| baseline-7d | 3.27 | 46.6 | 31.1 | +0.171 | 90.5% | 0.744 |
| persistence | 3.11 | 48.8 | 31.9 | +0.133 | 90.4% | 0.987 |
| nrlmsis-2.1 | 3.57 | 56.2 | 35.7 | +0.000 | 91.2% | 0.914 |

What this shows:

- Every model's published **90% intervals cover 90.4–91.2%** of outcomes, in quiet and in
  storm conditions, so the error bars mean what they say.
- All three data-driven models beat NRLMSIS 2.1 as issued: RMS along-track error falls from
  64.5 km to 45.0 km with simple persistence (30% skill).
- **In storms the ThermoSwarm model is the most accurate** (RMS skill 0.171 against 0.133 for
  persistence) and its interval score is 24% better than persistence's (0.748 against
  0.987; lower is better). In quiet conditions persistence has the lowest RMS error.
- **Collision risk (simulated conjunctions).** 20,800 simulated conjunctions over 52
  assessment days. Adding the 72-hour drag uncertainty changed the risk category of
  **20.7%** of them, in two opposite ways:
  - **1.4% became riskier:** somewhere inside the drag interval the Pc reaches a higher
    category than screened (5.1% of medium-risk conjunctions reach high).
  - **19.3% were diluted:** the extra along-track uncertainty spreads the Pc so thin that it
    falls a category (37.7% of high-risk conjunctions). A low Pc in that situation means the
    orbit is not known well enough, not that the encounter is safe, which is exactly what an
    operator needs to be told during a storm.

  These are simulated encounters, so they show the size of the effect, not real-world rates.

## Verified against the official TraCSS test set

The Office of Space Commerce and The Aerospace Corporation publish a conjunction-assessment
verification set (CC0, March 2026): one week of ephemerides for the whole catalogue (1&ndash;8 January
2025, opening with the G4 geomagnetic storm of 1 January) and the answer key produced by Aerospace's
validated CSieve tool. Results are in `store/ivv/`; the scripts are `scripts/ivv_pc_check.py`,
`scripts/ivv_screen.py` and `scripts/ivv_tar_inventory.py`.

**Collision probability, Mahalanobis distance and dilution** (every answer-key conjunction, from the
key's own states and covariances; HBR 0.5 m per object for the spherical key, per-object values summed
for the Handbook key):

| Answer key | Conjunctions | Same risk category | Pc within 0.1% | Mahalanobis within 1% | Same dilution flag |
|---|---|---|---|---|---|
| 10-km spherical | 913,330 | 100.0000% | 100.000% | 99.995% | 99.94% |
| Spaceflight Safety Handbook | 283,595 | 100.0000% | 99.995% | 99.996% | 99.97% |
The five Handbook-key events that differ by more than 1% all involve two reconstructed historical-CDM
objects at Pc near the key's 1e-10 floor. Against an ultra-fine numerical reference, our Pc has a
largest relative error of 5e-7 (closed form with its second-order term where the hard body is small
compared with the uncertainty, Gauss-Legendre quadrature elsewhere).

SCREEN_SECTION
## Repository layout

| Path | Contents |
|---|---|
| `observatory/` | the pipeline: `ingest`, `sensors`, `physics`, `biasmap`, `models`, `conformal`, `collision`, `referee`, `pipeline`, `site`, `replay` |
| `store/` | derived, shareable data: object list, densities, drivers, model state |
| `registry/` | **live** hash-chained forecast registry and scores |
| `replay/` | full-year backtest outputs (separate `backtest` stream) |
| `docs/` | GitHub Pages site (`index.html`) and JSON feed (`feed/latest.json`) |
| `submissions/` | forecasts from outside teams (see [SUBMITTING.md](SUBMITTING.md)) |
| `conjunctions/` | optional CCSDS CDM files (`*.cdm`) to assess instead of simulated ones |
| `tests/` | unit tests |

Raw element sets are cached in `.cache/` and are **never committed**: Space-Track's user
agreement does not allow redistribution. Only derived densities and forecasts are
published.

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # unit tests
python -m observatory.pipeline                 # one daily run (needs network)
python -m observatory.pipeline --verify        # check the registry's hash chain
python scripts/offline_e2e.py                  # 16-day end-to-end run on archived data, no network
python -m observatory.replay <data_dir>        # full-year backtest
python -m observatory.site                     # rebuild docs/index.html
```

### Setting up the daily run on GitHub

1. **Settings → Pages**: deploy from branch `main`, folder `/docs`.
2. **Settings → Secrets and variables → Actions → Secrets**: add `SPACETRACK_USER` and
   `SPACETRACK_PASS` (a free [Space-Track](https://www.space-track.org) account).
3. Optional **variable** `TRACSS_OMM_URL`: an OMM JSON endpoint from the public TraCSS API.
   If neither source is available the pipeline falls back to CelesTrak.
4. **Actions → daily → Run workflow** once to check it; afterwards it runs daily at 23:30 UTC (05:00 IST).

Each run verifies the existing chain first and stops if anything was altered.

## How the pieces work

- **Density from decay.** For a pair of element sets 1–3 days apart, the change in mean
  motion is compared with the drag integral along the SGP4 orbit through NRLMSIS 2.1.
  Each object's ballistic factor is calibrated causally from its own quiet-time intervals
  over the previous 30 days, so the ratio R = 1 means NRLMSIS is right.
- **Error bars.** Adaptive conformal prediction (Gibbs & Candès, 2021) on the log-ratio
  error, one learner per model and regime. The miscoverage level takes one step per day,
  driven by that day's miss rate, so the published 90% intervals keep their coverage when
  the atmosphere changes. It works for any submitted model, not only the built-in ones.
- **Collision.** Short-encounter 2-D Pc by Gauss–Legendre quadrature (checked against
  Monte Carlo in the tests). The 72-hour along-track error bound from the forecast
  interval is added to the along-track covariance and as a shift, and the Pc is scanned
  across the interval.
- **Referee.** Forecasts for a day are written as a deterministic gzip file; the chain line
  stores its SHA-256 and the hash of the previous line. `--verify` recomputes everything.
  Scores use the paper's along-track error, `e = a · (B·R_pred − f72) · J`, plus interval
  coverage and the Winkler interval score.

## Citation

Chaudhary, D. (2026). *ThermoSwarm Observatory* (v0.1.0). Zenodo.
[doi:10.5281/zenodo.24115049](https://doi.org/10.5281/zenodo.24115049). See [CITATION.cff](CITATION.cff). The underlying method is described in Chaudhary (2026),
*ThermoSwarm: Altitude-Resolved Storm-Time Thermospheric Density From Multi-Object Orbital
Decay, With Physics-Informed Drag Forecasting*.

## Licence

MIT. Derived data in `store/`, `registry/` and `replay/` are released under the same terms.
