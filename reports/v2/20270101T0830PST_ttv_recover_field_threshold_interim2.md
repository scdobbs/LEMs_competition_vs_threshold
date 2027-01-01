# Addendum 47, second interim report: does the topography alone recover the channel threshold measured in the field?

**Interim, 2027-01-01 08:30 PST. Asked for by Steve while the last solves are running. Everything here is provisional:
three thresholds are still open (case A at 200 m2, case B at 300 and 200 m2), and `fit.json` is not written. The numbers
below come from a separate file, `fit/interim2.json`. The readings can still change.**

Directive: `reports/directives/2026-12-31T1225PST_v2_addendum_47_ttv_recover_field_threshold.md`, with Steve's notes of
2026-12-31 (section 6). Run directory: `$GROUP_HOME/lemcvt_results/20261231T202926Z_a47_ttv_recover_threshold`.
First interim report: `20261231T1550PST_ttv_recover_field_threshold_interim.md`.

## 1. Summary

1. The low thresholds now solve. The lifting route gave fully converged surfaces for case A at 550, 440, 360, 300 and
   250 m2 and for case B at 440 m2. The route check passes: case A at 650 m2 by the lifting route matches Addendum 46 to
   4.3e-9 m rms (limit 0.01 m). Every surface so far is accepted as converged; none is flagged and none has failed.
2. R-1 (best value inside 500 to 4,000 m2): holds so far in both cases on both scores. Case A 1,023 m2 (481 to 1,561);
   case B 1,726 m2 (1,403 to 4,878). On the second score: 1,016 and 1,392 m2.
3. R-2 (misfit rises above the range): on the main score it holds in case A (4,400 m2 is 2.48 x the lowest) and fails in
   case B (1.27 x, but the interval of the difference includes zero). On the second score it holds in both.
4. R-3 (misfit rises below the range): on the main score it holds so far in both cases (case A at 250 and 300 m2, 1.15 and
   1.14 x; case B at 440 m2, 1.28 x). On the second score it fails in both: case A is 1.14 x at 250 m2 but the interval
   includes zero; case B is flat at the low end (1.03 x).
5. The two scores disagree on R-2 and R-3, and the reason is the mean elevation error (section 3).
6. Cost: about 91 core-h of the 130 guard; route trials 12.2 of 30. Not a blind test. Steve's 67 mapped heads have not
   been read.

## 2. What is observed

### 2.1 Misfit against threshold

![Is the misfit lowest inside the field range so far?](figures/a47/figI3_is_the_misfit_lowest_inside_the_field_range_so_far.png)

**What it shows.** Misfit divided by the lowest misfit of each case, against the area x slope^2 threshold: main score (A)
and the score with the mean elevation error removed (B). Open symbols with bars are the best values and their 95 %
intervals. Gray band: the published field range. Provisional.

Main score = mean squared elevation difference over the study area (m2). Second score = main minus mean error squared.
"Ratio" is the score divided by the lowest of the case. "Interval" is the 95 % interval of the difference from the lowest
(200 m squares, 2,000 draws, seed 46). Steep cells are hillslope cells steeper than S_c 0.554.

| Case | Threshold (m2) | Route | Main | Ratio | Interval | Mean error (m) | Second | Ratio | Interval | Hillslope cells steeper than S_c | Share of squared error in those cells |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| A | 200 | lifting | running | | | | | | | | |
| A | 250 | lifting | 612.6 | 1.15 | +5 to +185 | -2.44 | 606.6 | 1.14 | -5 to +185 | 5.33 % | 9.75 % |
| A | 300 | lifting | 608.4 | 1.14 | +4 to +173 | -2.59 | 601.7 | 1.13 | -6 to +174 | 4.35 % | 8.08 % |
| A | 360 | lifting | 596.7 | 1.12 | -2 to +153 | -2.64 | 589.7 | 1.11 | -13 to +152 | 3.49 % | 3.92 % |
| A | 440 | lifting | 547.7 | 1.03 | -21 to +49 | -3.07 | 538.3 | 1.01 | -29 to +37 | 2.08 % | 1.82 % |
| A | 550 | lifting | 541.4 | 1.01 | -22 to +37 | -2.74 | 533.9 | 1.00 | -27 to +26 | 1.62 % | 1.36 % |
| A | 650 | Addendum 46 | 545.9 | 1.02 | -15 to +39 | -2.52 | 539.5 | 1.01 | -20 to +30 | 1.06 % | 1.19 % |
| A | 738 | Addendum 46 | 539.4 | 1.01 | -20 to +29 | -2.42 | 533.5 | 1.00 | -24 to +23 | 0.73 % | 0.84 % |
| A | 837 | Addendum 46 | 537.5 | 1.01 | -18 to +23 | -2.00 | 533.5 | 1.00 | -23 to +19 | 0.54 % | 0.82 % |
| A | 950 | Addendum 46 | 536.2 | 1.00 | -14 to +16 | -1.50 | 534.0 | 1.00 | -17 to +13 | 0.54 % | 0.82 % |
| A | 1,081 | Addendum 46 | 533.8 | 1.00 | lowest | -0.67 | 533.3 | 1.00 | lowest | 0.46 % | 0.80 % |
| A | 1,230 | Addendum 46 | 565.2 | 1.06 | +6 to +64 | +0.51 | 564.9 | 1.06 | +9 to +60 | 0.46 % | 0.76 % |
| A | 1,400 | Addendum 46 | 540.1 | 1.01 | -42 to +59 | +1.75 | 537.0 | 1.01 | -38 to +47 | 0.15 % | 0.10 % |
| A | 2,000 | Addendum 46 | 705.5 | 1.32 | +23 to +344 | +5.71 | 672.8 | 1.26 | +24 to +269 | 0.06 % | 0.03 % |
| A | 3,000 | Addendum 46 | 845.0 | 1.58 | +71 to +565 | +11.10 | 721.7 | 1.35 | +35 to +351 | 0.05 % | 0.03 % |
| A | 4,400 | Addendum 46 | 1,326.3 | 2.48 | +335 to +1,321 | +19.55 | 944.3 | 1.77 | +148 to +695 | 0.19 % | 0.02 % |
| A | 6,500 | Addendum 46 | 1,747.0 | 3.27 | +521 to +2,120 | +24.93 | 1,125.4 | 2.11 | +162 to +1,073 | 0.20 % | 0.02 % |
| B | 200 | lifting | not started | | | | | | | | |
| B | 300 | lifting | running | | | | | | | | |
| B | 440 | lifting | 1,222.3 | 1.28 | +114 to +416 | -20.19 | 814.5 | 1.03 | -58 to +98 | 1.22 % | 0.78 % |
| B | 650 | Addendum 46 route | 1,187.2 | 1.24 | +91 to +369 | -19.30 | 814.9 | 1.03 | -47 to +91 | 0.54 % | 0.24 % |
| B | 950 | Addendum 46 route | 1,118.4 | 1.17 | +46 to +282 | -17.76 | 802.9 | 1.02 | -41 to +68 | 0.29 % | 0.16 % |
| B | 1,081 (added) | Addendum 46 route | 1,068.9 | 1.12 | +9 to +222 | -16.68 | 790.5 | 1.00 | -51 to +48 | 0.23 % | 0.13 % |
| B | 1,230 (added) | Addendum 46 route | 1,060.2 | 1.11 | +16 to +204 | -15.31 | 825.8 | 1.04 | +4 to +75 | 0.23 % | 0.13 % |
| B | 1,400 | Addendum 46 route | 978.6 | 1.02 | -29 to +76 | -13.72 | 790.4 | 1.00 | lowest | 0.03 % | 0.04 % |
| B | 1,577 (added) | Addendum 46 route | 988.1 | 1.03 | -10 to +73 | -12.72 | 826.1 | 1.05 | +3 to +73 | 0.03 % | 0.01 % |
| B | 1,776 (added) | Addendum 46 route | 957.1 | 1.00 | lowest | -10.86 | 839.2 | 1.06 | +3 to +98 | 0.03 % | 0.02 % |
| B | 2,000 | Addendum 46 route | 1,045.0 | 1.09 | +2 to +201 | -9.20 | 960.4 | 1.22 | +36 to +328 | 0.03 % | 0.02 % |
| B | 3,000 | Addendum 46 route | 1,010.4 | 1.06 | -133 to +274 | -2.94 | 1,001.7 | 1.27 | +32 to +419 | 0.02 % | 0.02 % |
| B | 4,400 | Addendum 46 route | 1,219.3 | 1.27 | -115 to +657 | +6.63 | 1,175.4 | 1.49 | +119 to +653 | 0.07 % | 0.03 % |
| B | 6,500 | Addendum 46 route | 1,464.4 | 1.53 | -72 to +1,210 | +12.41 | 1,310.4 | 1.66 | +99 to +988 | 0.08 % | 0.02 % |

Fit so far:

| Case | Score | Lowest at (m2) | Best value (m2) | 95 % interval (m2) | Within 10 % of lowest (m2) | Best ÷ 1,500 |
| --- | --- | ---: | ---: | --- | --- | ---: |
| A | main | 1,081 | 1,023 | 481 to 1,561 | 374 to 1,549 | 0.68 |
| A | second | 1,081 | 1,016 | 466 to 1,562 | 364 to 1,595 | 0.68 |
| B | main | 1,776 | 1,726 | 1,403 to 4,878 | 1,245 to 3,242 | 1.15 |
| B | second | 1,400 | 1,392 | 440 to 1,623 | 440 (open) to 1,830 | 0.93 |

- Case A is flat from 440 to 1,400 m2 (within 3 % of the lowest, apart from 1,230 m2 at 6 %). It rises to 1.15 x at
  250 m2 and to 3.27 x at 6,500 m2.
- Case B's main score is lowest at one of the added thresholds (1,776 m2). From 1,400 to 3,000 m2 it stays within 9 %.
- Case B's scores are about twice case A's at every threshold.

### 2.2 Mean error and steep cells

![How do the mean error and the steep cells change with the threshold?](figures/a47/figI4_how_do_the_mean_error_and_the_steep_cells_change.png)

**What it shows.** Mean elevation error, model minus lidar (A), and the share of hillslope cells steeper than the slope
limit (B), for every accepted surface. Provisional.

- Mean error rises with the threshold in both cases. Case A crosses zero near 1,150 m2; case B near 3,500 m2. Case B is
  13 to 20 m too low over the range where its misfit is lowest.
- The share of steep hillslope cells is under 0.6 % from 837 m2 up. Below 650 m2 in case A it climbs: 2.1 % at 440 m2,
  3.5 % at 360 m2, 5.3 % at 250 m2. At 250 m2 those cells carry 9.8 % of the squared error.

### 2.3 How the low thresholds were solved

- Route 2 (time steps) was stopped as failed at 1 m. Route 1 (start from the neighbor) failed at 440 m2 and at three
  inserted thresholds (535, 590, 619 m2) and was closed.
- The lifting route worked. From an accepted neighbor surface, the new channel cells are moved to their heights in 10
  equal steps. In-between steps pass on at a relative residual of at most 1e-3. The final step is judged by the unchanged
  acceptance rule. At every threshold so far the final steady solve stalled at a residual of 8e-7 to 1.5e-4, and 4 to 69
  time steps from the stalled surface then let the steady solve converge fully (residuals under 1e-15, mass error
  under 1e-11).
- No halving was needed. Cost per threshold: 2.1 to 3.6 h in case A, 7.4 h for case B at 440 m2.
- Case B from 650 to 6,500 m2 and the four added thresholds used the Addendum 46 route. Two needed one halved step
  (4,400 and 6,500 m2).

## 3. What I make of it so far

- The topography puts the threshold inside the field range in both cases. That part looks firm: the best values are
  1,000 to 1,700 m2 and the intervals of three of the four sit inside 440 to 1,650 m2.
- The upper limit is well resolved in case A and weakly in case B. In case B the main score is nearly flat from 1,400 to
  4,400 m2, and its interval reaches 4,878 m2.
- The lower limit is weak. Case A is only 15 % worse at 250 m2, and the interval of that difference starts at +5 (main)
  or -5 (second). Case B shows a lower limit only through its mean error.
- The two scores differ because raising the threshold lifts the whole surface. In case B that lift removes a 20 m low
  bias, so the main score keeps rewarding larger thresholds; with the mean error removed, case B's curve looks like
  case A's. I would read the second score as the one that speaks about the shape of the land, and the main score as
  mixing shape with the overall height, which the steepness value largely sets.
- My expectation for the final readings, if the last three solves do not change the picture: R-1 holds; R-2 holds on the
  second score and fails on the main score because of case B; R-3 holds on the main score and fails on the second.
  That is a mixed result, and I would not call the 500 m2 lower limit recovered.

## 4. Where it is weak

- Provisional. Case A at 200 m2 and case B at 300 and 200 m2 can change R-3 and the best values, mainly in case B.
- Not blind. Both steepness values come from the same lidar the surfaces are scored against, and the flow paths are the
  lidar's.
- Below 650 m2 a growing share of hillslope cells sits above the slope limit (up to 5.3 %), and they carry up to 9.8 % of
  the squared error. Part of the rise in misfit at low thresholds comes from those cells. It is a property of the slope
  clip as much as of the threshold.
- The low thresholds and the high ones were solved by different routes. The route check at 650 m2 says the two routes
  give the same surface there; it was not repeated at other thresholds.
- Case A's curve has a bump at 1,230 m2 (6 % above its neighbors) that comes from Addendum 46. The curve is not smooth at
  the 5 % level, which is the size of several of the differences that decide R-3.
- The 10 % good-fit range for case A reaches down to 374 m2, below the field range.

## 5. What comes next

1. Case A at 200 m2 (final step running) and case B at 300 and then 200 m2 (about 8 h more).
2. Then `fit.json` (read-only), the comparison with the 63 field heads, the figure and the full report.
3. The 4 m supplement is not needed, since R-3 is tested at 1 m.

## 6. Appendix

- Steve's notes of 2026-12-31 followed here: case B first; Part A not used as evidence on the 500 m2 limit; lifting route
  with the pass-on rule for in-between steps (early stop at that rule) and the time-step finish; surfaces saved at every
  kept step; trial cap 30 core-h; steep-cell columns; guard 130 core-h.
- One deviation: the low chains were started alongside the 650 m2 route check, not after it. The check passed.
- One deviation: the four case B thresholds were added around 1,400 m2 (the lowest of the ladder at that time) before
  440 m2 and below were solved. 440 m2 has since scored above 650 m2, so the choice stands unless 300 or 200 m2 scores
  below 957.
- Scripts: `reports/v2/scripts/a47_*.py`; this note's figures: `a47_interim2_figs.py`.
- Jobs since the first note: lifting trial 57601304 (stopped, too slow) and 57614190; route check 57624833; case A 550
  57624834; case A low chain 57624836; case B low chain 57624837; case B added thresholds 57632092 to 57632095; scoring
  57615098, 57630565, 57631675, 57638297, 57639489.
- Nothing is committed. Both interim notes and their figures go in with the final report.
