# Addendum 47, local scoring of the stored surfaces

**2027-01-01 14:00 PST. Report only. Chosen after seeing results; R-1 to R-3 do not change. Case A, the 16 accepted
thresholds (250 to 6,500 m2), no new solves. Run once (job 57653337; the result file is read-only). Steve's heads were not
read.**

Local error: Addendum 46's second misfit, unchanged. Each surface minus its own 50 m Gaussian mean, model minus lidar;
the local misfit is the mean square (m2).

## Outcome

By the meaning fixed before the run: **lower limit supported**, in the study area and, separately, on the ground outside it.

| Ground | Steps below 440 m2, pooled: added channels that improve the fit | Steps above 1,400 m2, pooled |
| --- | --- | --- |
| Study area | 86 of 205, 42.0 % (39.2 to 48.8) | 57 of 93, 61.3 % (55.3 to 67.9) |
| Outside | 43 of 126, 34.1 % (29.2 to 42.1) | 19 of 31, 61.3 % (48.1 to 78.6) |

The Addendum 46 values from 650 to 6,500 m2 were reproduced exactly before anything was scored.

![Do added channels improve the local fit?](figures/a47/figL1_do_added_channels_improve_the_local_fit.png)

**What it shows.** Study area. (A) Local misfit divided by its lowest value, with the best value and its 95 % interval.
(B) Share of the channels added at each step down in threshold that improve the local fit, with 95 % intervals, plotted
between the two thresholds of the step. Gray band: the published field range.

## Part 1. Local misfit against threshold

| Threshold (m2) | Study area | Ratio | Outside | Ratio |
| ---: | ---: | ---: | ---: | ---: |
| 250 | 22.34 | 1.47 | 21.67 | 1.32 |
| 300 | 21.32 | 1.40 | 20.15 | 1.23 |
| 360 | 20.84 | 1.37 | 19.51 | 1.19 |
| 440 | 15.79 | 1.04 | 16.80 | 1.02 |
| 550 | 15.25 | 1.00 | 16.40 | 1.00 |
| 650 | 15.41 | 1.01 | 21.52 | 1.31 |
| 738 | 15.20 | 1.00 | 21.72 | 1.32 |
| 837 | 15.30 | 1.01 | 21.92 | 1.34 |
| 950 | 15.77 | 1.04 | 21.89 | 1.33 |
| 1,081 | 16.39 | 1.08 | 22.25 | 1.36 |
| 1,230 | 17.30 | 1.14 | 22.73 | 1.39 |
| 1,400 | 17.05 | 1.12 | 23.50 | 1.43 |
| 2,000 | 20.35 | 1.34 | 24.93 | 1.52 |
| 3,000 | 20.90 | 1.37 | 25.22 | 1.54 |
| 4,400 | 24.02 | 1.58 | 28.81 | 1.76 |
| 6,500 | 23.53 | 1.55 | 29.17 | 1.78 |

| Ground | Cells, squares | Lowest at (m2) | Best value (m2) | 95 % interval | Mean of 250, 300, 360 minus mean of 550, 650, 738, 837 | 95 % interval | Draws above zero |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| Study area | 2,012,633, 67 | 738 | 754 | 484 to 841 | +6.21 | +0.32 to +17.17 | 99.0 % |
| Outside | 1,132,636, 57 | 550 | 497 | 452 to 550 | +0.05 | -5.31 to +5.30 | 52.9 % |

## Part 2. One vote per added channel

Share of added channels that improve the local fit (95 % interval), and the median change in mean squared local error
on a channel's ground (negative improves):

| Step (m2) | Study: groups | Share improving | Median change | Outside: groups | Share improving | Median change | Groups dropped (under 12 cells) |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| 6,500 to 4,400 | 11 | 36.4 % (12.5 to 62.5) | +1.96 | 4 | 50.0 % (25.0 to 75.0) | -2.20 | 4 |
| 4,400 to 3,000 | 19 | 68.4 % (46.7 to 76.5) | -4.80 | 7 | 71.4 % (33.3 to 100) | -3.90 | 1 |
| 3,000 to 2,000 | 30 | 60.0 % (52.0 to 75.0) | -2.20 | 6 | 83.3 % (50.0 to 100) | -2.11 | 2 |
| 2,000 to 1,400 | 33 | 66.7 % (55.6 to 78.1) | -1.74 | 14 | 50.0 % (42.9 to 78.6) | -0.54 | 0 |
| 1,400 to 1,230 | 24 | 37.5 % (30.4 to 59.1) | +0.61 | 7 | 71.4 % (40.0 to 83.3) | -0.38 | 0 |
| 1,230 to 1,081 | 20 | 55.0 % (43.8 to 82.4) | -0.40 | 10 | 50.0 % (25.0 to 75.0) | -0.04 | 7 |
| 1,081 to 950 | 30 | 53.3 % (42.8 to 66.7) | -0.21 | 11 | 72.7 % (55.6 to 80.0) | -1.86 | 6 |
| 950 to 837 | 31 | 61.3 % (50.0 to 75.0) | -0.25 | 8 | 50.0 % (33.2 to 85.7) | -0.03 | 7 |
| 837 to 738 | 33 | 54.5 % (40.7 to 67.9) | -0.11 | 11 | 54.5 % (33.3 to 66.7) | -0.15 | 12 |
| 738 to 650 | 31 | 35.5 % (29.2 to 55.6) | +0.42 | 16 | 37.5 % (25.0 to 61.5) | +0.21 | 11 |
| 650 to 550 | 43 | 46.5 % (34.2 to 58.1) | +0.13 | 20 | 45.0 % (31.2 to 61.1) | +0.21 | 25 |
| 550 to 440 | 77 | 42.9 % (37.1 to 51.6) | +0.22 | 35 | 34.3 % (29.0 to 50.0) | +0.33 | 28 |
| 440 to 360 | 71 | 40.8 % (38.7 to 54.4) | +0.17 | 41 | 29.3 % (18.2 to 40.0) | +1.67 | 39 |
| 360 to 300 | 65 | 44.6 % (37.0 to 55.6) | +0.09 | 44 | 43.2 % (36.1 to 55.9) | +0.16 | 52 |
| 300 to 250 | 69 | 40.6 % (30.5 to 47.4) | +0.16 | 41 | 29.3 % (20.0 to 41.2) | +0.86 | 63 |

Pooled median change: study area +0.15 (+0.02 to +0.23) below 440 m2 and -1.39 (-3.44 to -0.69) above 1,400 m2; outside
+0.92 (+0.23 to +1.12) and -1.33 (-6.20 to +0.25).

## What I make of it

- Counted one vote per channel, the channels added above about 800 m2 mostly improve the local fit, and those added
  below about 740 m2 mostly make it worse. That is a lower limit of the kind the field range has, and it shows on both
  grounds.
- The vote is the better evidence of the two parts. The jump in the study area's local misfit between 440 and 360 m2
  (1.04 to 1.37) is large, and the central spot of the earlier maps, one added channel that stands 100 m too high,
  is a likely contributor. The vote gives that channel one vote among 71.
- It is not a strong result. In the study area the pooled interval below 440 m2 tops out at 48.8 %, and only one of the
  three single steps there has an interval wholly under 50 %. Harm per channel is small (median +0.15 m2 against a
  misfit of about 15 to 22).
- Outside the study area the local misfit drops by a quarter between 650 and 550 m2 (21.5 to 16.4) while the votes of
  that step are split (45 %). So one or a few added channels there change the local fit a great deal. The same step
  showed up in the earlier elevation test on that ground. I have not looked at what it is.

## Where it is weak

- Chosen after seeing results, like the other checks of today.
- My own choices, fixed before the run: a group votes on the side (study area or outside) that holds most of its channel
  cells; "below 440" means the three steps from 440 to 250 m2; "above 1,400" the four steps from 6,500 to 1,400 m2.
- The 50 m ground and the 12-cell limit were not varied. 154 groups under 12 cells were dropped in the three lowest
  steps, more than half as many as were kept.
- Not blind: steepness and flow paths come from the same lidar.
- A vote compares two neighboring model surfaces, which also differ away from the added channel. The 50 m ground limits
  that but does not remove it.
- Case A only. The thresholds below 650 m2 were solved by the lifting route and those above by the Addendum 46 route.

## Files

- Script `reports/v2/scripts/a47_local.py`; numbers in `<run>/local/local.json` (read-only).
