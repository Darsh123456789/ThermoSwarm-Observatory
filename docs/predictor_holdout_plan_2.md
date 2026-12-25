# Second held-out test: plan for the improved orbit fit

Written 2026-12-22, before the data of this test were fetched and before the first held-out test was scored.

## What changes
The orbit fit uses more of each public element set: four orbits before its epoch instead of half an orbit,
and the newest set's own prediction some hours ahead. How far ahead is chosen **only** from the second fit
experiment on the original periods and satellites (`store/predictor/fit_experiment2.parquet`): the
configuration with the lowest mean error ratio to SGP4 over the lead bins; ties within 0.005 go to the
simpler one. The blend and the uncertainty floor are then refitted on the original data and everything is
committed ("frozen") before scoring.

## Data
Satellites never used before: Jason-3, Sentinel-6A, SWOT, CryoSat-2, SARAL, HY-2C, HY-2D (NASA CDDIS precise
orbits, 717-1345 km), in the 8 original and the 6 periods of 2026 of the first test. They fly higher than the
satellites used for tuning, so this test says little about orbits below 500 km. The six 2026 periods of the
first test are reported for all its satellites too, marked as already seen once.

## Questions
1. **Primary:** is the improved Predictor more accurate than the previous operational one on identical
   predictions? Same metric as the first test (mean over nine lead bins of the median error ratio to SGP4),
   paired difference, 95% interval from 2,000 bootstrap draws that resample satellites and periods separately
   (satellites of one period share its space weather). All 14 periods must be present; failed fits are counted. It goes live only
   if the interval excludes zero in its favour and no lead bin is worse by more than 5%.
2. Is it more accurate than SGP4 at every lead?

## Amendments of 2026-12-25 (before any orbit, element set or error of this test was seen)
The first held-out test had been scored on 2026-12-22, so its result was known when this was written. The
download for this test was cancelled on 2026-12-22 and nothing from it was stored.

1. **Chosen fit.** By the rule above, `b4_f2`: four orbits before each epoch, the newest set's own prediction
   up to 2 days ahead, along-track weight growing by 1 km a day. Mean error ratio to SGP4 on the original periods
   0.708, against 1.039 for the operational fit (both without the blend); the next best was 0.718. It is
   `FIT_SETTINGS["improved"]` in `observatory/predictor.py`.
2. **No future information.** The Kp of the running 3-hour interval was treated as known. Fixed for both fits.
   F10.7 values measured during solar flares are replaced by the last good value, using past values only.
   Both original-period validations are rerun with these fixes before the blends and floors are frozen.
3. **Interval.** Satellites and periods are resampled separately. In simulations such an interval covers about
   89%, not 95%, because 14 periods are few: a result close to the limit is called undecided.
4. **Completeness.** Scoring stops if one of the 14 periods is missing for a fit. Failed fits are counted and
   listed. Partial days of the precise orbits are used as they are, and the coverage per satellite and period is
   reported. An empty lead bin means the fit does not go live.
5. **Manoeuvres (secondary).** If the operators' manoeuvre records have been verified by the time of scoring, the
   result is also given without predictions whose fit span or forecast contains a recorded burn. The
   primary result keeps all predictions.
6. **Not changed.** The density model, the Kp models and the daily-Ap mode of NRLMSIS stay as they are for this
   test. Changes to them are for a third test, on periods after the freeze and with satellites below 500 km.

Scoring code: `scripts/exam2.py`, tested on synthetic errors in `tests/test_exam2.py`; job: `exam2`.
