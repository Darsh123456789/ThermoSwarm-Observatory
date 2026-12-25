# Wake null test: pre-registered analysis plan

Project: ThermoSwarm Observatory. Version 1.0, 2026-12-21.
Status: written before any real element set or approach was analysed. Synthetic
data may be used to debug the code. Commit this file before running the script
on real data; the script stores the file's SHA-256 in its output.

## 1. Question and hypotheses

When a tracked object passes close to another at 300-600 km altitude, does the
neighbour's orbital decay rate change afterwards?

- **H0:** the mean matched change in normalised decay rate, `Delta`, is 0.
- **H1:** `Delta != 0` (two-sided: the disturbance could raise or lower drag).

Prior expectation: about 1e-12 m/s of velocity change per approach, far below
detection. We expect not to reject H0. A non-rejection is **not** evidence that
the effect is zero, and it cannot confirm the 1e-12 m/s estimate. It only bounds
the effect at the sensitivity stated in the output.

## 2. Data and eligibility

- Element sets: `tles.parquet`. Approaches: `approaches.parquet`, miss < 20 km.
- Semi-major axis `a`: from the TLE mean motion, with the SGP4 (WGS-72)
  Kozai-to-Brouwer conversion. Altitude = `a` - 6378.137 km.
- Objects: eccentricity <= 0.01, altitude 300-600 km at the time of the event.
- **Passive objects only.** Net decay over the data span of at least 1 m/day, and
  at most 5% of consecutive pairs showing a rise in `a` above 100 m. Operators
  manoeuvre *because of* predicted close approaches, which would imitate H1.
- **Flagged pairs.** A pair is flagged if its gap exceeds 3 days, or if its change
  in `a` departs from the object's usual share of the background by more than the
  larger of 100 m and 50% of the expected change. An event with a flagged pair in
  its window is dropped. The same rule applies to cases and controls, and the
  drop rates of both are reported.

## 3. Decay rate and removal of the atmosphere

1. For consecutive element sets, rate = change in `a` / change in time.
2. Daily rate per object = time-weighted mean of the rates overlapping that UTC day.
3. Background `B(band, day)` = median daily rate over passive objects in the same
   25 km altitude band on that day. At least 10 objects are required, and `B` must
   be a decay of at least 0.5 m/day; otherwise the band-day is unusable.
4. Normalised rate of a pair = its rate / the time-weighted `B` over the pair.
   A value of 1 means "decays like the median object"; larger means faster.

Departure from "median of all objects": station-kept satellites have a rate near
zero and would drag the median towards zero, making the ratio unstable. The
background therefore uses passive objects only.

## 4. Primary metric

For object `o` and time `t`:

`d(o, t) = mean normalised rate after t - mean normalised rate before t`

- *Before*: pairs whose two epochs both lie in [t - 3 d, t].
- *After*: pairs whose later epoch lies in (t, t + 3 d]. This includes the pair
  that straddles `t`, so that a sudden velocity change at `t` is fully captured.
- Means are weighted by pair duration; each side needs at least 2 days.

A persistent rate change is slightly diluted by the straddling pair. The known
dilution factor is reported, and the detectable rate is corrected for it.

## 5. Cases

Each approach gives two units, because either object may be the disturbed one.

**The 20 km limit cannot define exposure in a dense catalogue.** For 5,000 objects
spread evenly over 300-600 km with a mean relative speed of 10 km/s, each object
has about 31 approaches per day within 20 km, so a time "with no approach within
3 days" does not exist. The exposure distance `D_treat` is therefore set by a rule
that uses approach times only, never decay rates:

> `D_treat` is the largest of {20, 10, 5, 2, 1, 0.5} km for which at least 30% of
> eligible object-times (6-hour grid) have no approach within `D_treat` in +/-3 days.
> If none qualifies, the test is not run.

The same estimate gives 63% clean object-times at 1 km and 16% at 2 km, so 1 km is
the likely choice for a full catalogue. More distant approaches then occur equally
around cases and controls, and the test measures the *extra* effect of an approach
within `D_treat`.

A **case** is an object with an approach within `D_treat` and no other approach
within `D_treat` in +/-3 days.

## 6. Controls

For each case, up to 3 of each kind, drawn at random with a fixed seed:

- **Self:** the same object at a random time at least 6 days from the case, with no
  approach within `D_treat` in +/-3 days. The 6 days keep the windows disjoint.
- **Altitude-matched:** another eligible object within 12.5 km of altitude at the
  same time, with no approach within `D_treat` in +/-3 days.

A case needs at least one valid control of each kind. Its matched contrast is

`D = d(case) - 1/2 mean d(self controls) - 1/2 mean d(altitude controls)`

and the primary statistic `Delta` is the unweighted mean of `D` over all cases.

## 7. Inference and significance threshold

- **Primary test:** two-sided permutation test with 10,000 draws, alpha = 0.05.
  The case and control labels are swapped jointly for all cases of one object,
  which flips the sign of that object's summed `D`. This respects repeated use of
  an object. p = (1 + number of draws at least as extreme) / (draws + 1).
- **Interval:** 95% percentile bootstrap, 10,000 draws, resampling whole objects.
- There is one primary test. It is run once; no interim looks.

## 8. Multiple testing

The secondary family has four tests, controlled together by Holm at 0.05:

1. dose-response: `D` against miss distance (rank correlation);
2. dose-response: `D` against relative speed (rank correlation);
3. `Delta` using self controls only;
4. `Delta` using altitude controls only.

Dose-response p-values use the same object-level sign flips, applied to each
object's contribution to the rank covariance.

Diagnostics, never used to claim an effect: a placebo test (a self control in the
role of the case), a 5% trimmed mean, a precision-weighted mean (weights from
the control variance per altitude band), and the event drop rates.

## 9. Decision rule

A **detection** is claimed only if all of these hold:

1. primary p < 0.05;
2. both single-control tests are significant after Holm with the same sign;
3. the miss-distance test is significant after Holm, with a larger effect at
   smaller miss distance;
4. the placebo test has p >= 0.05.

If only (1) holds, the result is "significant but not corroborated", to be checked
on new data. Any detection must be replicated on a separate period, because the
predicted effect is so small that an artefact is the likelier explanation.
If (1) fails, the result is "no detection", reported with the interval and the
minimum detectable effect (MDE).

## 10. Power analysis

MDE at 80% power, two-sided alpha = 0.05: `MDE = (1.960 + 0.842) * SE(Delta)`.
The script takes the SE from the object bootstrap and checks the MDE by counting
rejections in shifted bootstrap samples.

Expected values before seeing data, if TLE noise in `a` is independent with
standard deviation `s` and dominates everything else:

- `d` in da/dt units is (a_after - 2 a_event + a_before) / 3 d, so its SD is
  sqrt(6)/3 * s = 0.816 s per day;
- three controls of each kind multiply the variance by 1 + 1/6, so SD(D) = 0.882 s;
- velocity equivalent for a near-circular orbit: `dv = (n/2) * da`, where `n` is
  the mean motion in rad/s and `da` is the change accumulated over 3 days.

At 450 km (n = 1.119e-3 rad/s), with an assumed s = 10 m:

| cases | MDE in da/dt (m/day) | MDE in along-track dv (m/s) | ratio to 1e-12 m/s |
|---|---|---|---|
| 100 | 2.47 | 4.1e-3 | 4e9 |
| 1,000 | 0.78 | 1.3e-3 | 1e9 |
| 10,000 | 0.25 | 4.1e-4 | 4e8 |
| 100,000 | 0.078 | 1.3e-4 | 1e8 |

The MDE scales with s. Attitude and drag-coefficient changes add noise, so real
values will be larger. Reaching 1e-12 m/s would need about 2e21 cases. In
addition, 1e-12 m/s changes `a` by 1.8e-9 m, about a million times less than the
last printed digit of a TLE mean motion (1e-8 rev/day, or 3 mm). **The test has
essentially no power against the predicted effect**; its value is the upper bound.

## 11. Known threats

- TLE position errors are of order 1 km, similar to `D_treat`. Some cases were not
  really that close, which pulls `Delta` towards zero.
- TLE fits use several days of tracking, so a change at `t` can be smeared into the
  following element sets, which also pulls `Delta` towards zero.
- Undetected small manoeuvres can bias `Delta` in either direction.
- Approaches with relative speed below 0.05 km/s (formations, docked objects) are
  excluded: they have no before and after.

## 12. Amendments

Any change after this version is listed here with its date and reason, and whether
real data had been seen.

All amendments below are dated **2026-12-22**. **No real element set or approach had been
analysed.** They rest on synthetic data and on public geomagnetic records (Kp) only. Where
they differ from sections 1-11, the amendments apply.

**Amendment 1. The precision-weighted mean is the primary estimate (sections 6-8).**
`Delta` is now the mean of `D` weighted by 1 / (median absolute deviation)^2 of the control
values in the case's 25 km altitude band. A band with fewer than 60 control values takes the
weight of the nearest band that has them. The weights never use case values. The plain mean
becomes a diagnostic. The single-control tests, the dose-response tests and the placebo test use
the same weights.
Reason: noisy high-altitude objects dominated the plain mean. The weighted mean answers a
slightly different question: it leans towards lower altitudes, where decay is measured best.

**Amendment 2. Miss-distance errors (sections 5, 10 and 11).**
Listed misses carry TLE position errors of about 1 km, so some cases were not truly within
`D_treat`. For each case the script computes the chance that the true miss was within `D_treat`,
given a Gaussian error of 1 km per axis across the line of approach and true offsets that are
equally likely everywhere. The weighted mean of these chances is the share of the effect that
survives. True close approaches that were listed as farther away occur equally around cases and
controls, so they add noise but no bias. The estimate, its interval and the MDE are reported
uncorrected and divided by this share. The MDE is also given for errors of 0.5, 1 and 2 km and
for the repository's two TLE error models, `store/storm/standard_errmodel.json` (whole
catalogue, manoeuvring satellites included) and `store/errmodel.json` (an earlier sample). They
disagree widely, so 1 km stays the headline. The p-value does not depend on the correction.

**Amendment 3. Inference and MDE under realistic TLE errors (sections 7 and 10).**
Synthetic element sets now have errors correlated over 2-5 days and share tracking data.
- *Test.* Objects in the same altitude band and the same 3 days share some noise, which flipping
  signs object by object ignores. The null draws and the bootstrap interval are widened by the
  ratio of the standard error with this shared noise to the one without it, never below 1.
  Alpha stays 0.05.
- *Standard error.* It comes from leaving out one object at a time, plus the shared noise.
- *MDE.* It allows for the scatter that an effect itself adds. For many objects it reduces to
  the formula of section 10. It is also divided by 0.90, the share of a lasting rate change that
  survives fitting an element set to several days of tracking, measured on synthetic data.

**Amendment 4. Data (section 2).**
- *Window:* 2026-11-11 to 2026-12-10, the 30 consecutive days within the last year with the
  fewest disturbed 3-hour slots (ap > 15) in the committed Kp records. It is not entirely quiet:
  94% of the slots are quiet and the highest ap is 40. No fully quiet 30-day window exists in
  that year.
- *Objects:* up to 3,000 debris and rocket bodies at 300-600 km mean altitude, eccentricity at
  most 0.01, drawn at random (fixed seed) if there are more. Payloads are left out because
  whether they manoeuvre is unknown. Approaches to objects outside the sample, such as active
  satellites, are not listed. As in amendment 2, they occur equally around cases and controls.
