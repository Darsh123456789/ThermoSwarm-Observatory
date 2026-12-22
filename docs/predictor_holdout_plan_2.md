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
   paired difference, 95% interval from 2,000 bootstrap draws of satellite-period pairs. It goes live only
   if the interval excludes zero in its favour and no lead bin is worse by more than 5%.
2. Is it more accurate than SGP4 at every lead?
