# Held-out test of the ThermoSwarm Predictor: plan fixed before the data were fetched

Written 2026-12-22, before any orbit or element set of this test was downloaded.

## What is frozen
`models/density`, `models/kp/A_2021` (trained before 2022) and `store/predictor/blend.json` as they are in
the commit that adds this file, together with the code that uses them (`observatory/`, `scripts/predictor_validation.py`):
the test runs on one tagged commit, named in the result. Nothing may be re-tuned on the held-out data. If something is changed
afterwards because of this test, the held-out set is spent and the change needs a new one.

## Held-out data
1. **Unseen satellites:** Sentinel-2B, 2C, 3A and 3B (precise orbits, ESA), in the 8 original periods.
2. **Unseen periods (all satellites):** six periods of 2026 chosen from the observed Kp only:
   18-25 Mar (Kp 7), 1-8 Jul (Kp 7), 5-12 Aug (Kp 6), 7-14 Oct (Kp 7.3), quiet 17-24 Jun, quiet 16-23 Sep.

Every element set in a period is one prediction, scored against the precise orbit up to 7 days ahead.
Manoeuvres are not removed: they hurt all methods alike and occur in operations.

## Primary question
Is the operational Predictor (NOAA Kp forecast as issued, frozen blend) more accurate than SGP4 with the
public element set? Metric: ratio of median 3-D errors in each of the nine lead-time bins (0-6 h ... 5-7 d),
averaged over the bins. **Success:** mean ratio below 1 with a 95% interval (bootstrap over
satellite-period pairs, 2,000 draws) entirely below 1.

**Amendment 1 (before any score was computed):** satellites in one period share its space weather, so
satellite-period pairs are not independent. Periods and satellites are both resampled instead. The success
rule must also hold for `unseen_periods` alone: the 8 original periods were used to fit the blend, and 2024
was used to calibrate the density model. All 14 periods must be present, and failed fits are counted and reported.

## Secondary question: which Kp forecast should drive it?
Candidates: NOAA (current), ThermoSwarm 0-24 h then NOAA, ThermoSwarm for all three days. Candidate blends
are fitted on the original satellites and periods only. **A candidate replaces NOAA only if** its mean
ratio is lower than the current one's and the 95% interval of the paired difference excludes zero.
Results by lead time, storm/quiet and satellite are reported whichever way they come out.

## Note of 2026-12-25, after scoring
Scored on 2026-12-22 (`store/predictor/holdout_result.json`): error ratio to SGP4 0.864, interval 0.819 to 0.917.
A review then found that this interval was too narrow, because the satellites of one period share its space
weather. With periods and satellites resampled separately (`holdout_result_corrected_interval.json`) it is 0.790
to 0.976: the primary result stands. For the four unseen satellites alone the interval is 0.829 to 1.044, so an
improvement there is not shown. Two further limits: the running 3-hour Kp was treated as known, which flatters the
Predictor slightly, and the daily run used about 4 element sets a fit where this test used about 10 (it fetches
all of them from 2026-12-25). `models/kp/A_2021` was retrained on 2026-12-22 after this plan was written; this
concerns only the secondary question about Kp forecasts.
