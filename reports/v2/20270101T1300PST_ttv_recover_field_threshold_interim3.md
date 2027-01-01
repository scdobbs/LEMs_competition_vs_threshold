# Addendum 47, third interim report: does the topography alone recover the channel threshold measured in the field?

**Interim, 2027-01-01 13:00 PST. Asked for by Steve. Still provisional: case B at 200 m2 is running and `fit.json` is not
written. The numbers come from `fit/interim3.json`, `fit/low_check.json` and `outside/outside.json`. R-1 to R-3 are read
from the study area only and can still change in case B.**

Directive: `reports/directives/2026-12-31T1225PST_v2_addendum_47_ttv_recover_field_threshold.md`, with Steve's notes of
2026-12-31 and 2027-01-01 (section 6). Run directory: `$GROUP_HOME/lemcvt_results/20261231T202926Z_a47_ttv_recover_threshold`.
Earlier notes: `20261231T1550PST_..._interim.md`, `20270101T0830PST_..._interim2.md`.

## 1. Summary

1. New since the second note: case B at 300 m2 is accepted; case A at 200 m2 ended "not accepted" (mass error 2.4e-4,
   limit 1e-4) and is kept as a near-solution, report only; two report-only checks asked for by Steve are done.
2. R-1 (best value inside 500 to 4,000 m2): holds in both cases on both scores. Case A 1,023 m2 (481 to 1,561); case B
   1,726 m2 (1,403 to 4,878). Second score: 1,016 and 1,392 m2.
3. R-2 (misfit rises above the range): main score holds in case A (2.48 x at 4,400 m2), fails in case B (1.27 x, interval
   includes zero). Second score holds in both.
4. R-3 (misfit rises below the range): main score holds in both cases (case A 1.15 x at 250 m2; case B 1.32 x at 300 m2).
   Second score fails in both (intervals include zero).
5. The test on unscored ground fails. Outside the study area, case A's thresholds below 400 m2 fit better than those
   from 440 to 1,400 m2 (0.2 % of draws above zero; 95 % needed). The same ground does detect the upper limit (100 %).
6. Cost: about 99 core-h of the 130 guard; route trials 12.2 of 30. Not a blind test. Steve's 67 heads have not been read.

## 2. What is observed

### 2.1 Misfit against threshold, study area

![Is the misfit lowest inside the field range so far?](figures/a47/figI5_is_the_misfit_lowest_inside_the_field_range_so_far.png)

**What it shows.** Misfit divided by the lowest misfit of each case, against the area x slope^2 threshold: main score (A)
and the score with the mean elevation error removed (B). Open symbols with bars are the best values and their 95 %
intervals. The cross marks case A at 200 m2, which has no accepted surface. Gray band: the published field range.
Provisional.

Rows that are new or changed since the second note (the rest of the table is unchanged there):

| Case | Threshold (m2) | Status | Main | Ratio | Interval of the difference | Mean error (m) | Second | Ratio | Interval | Hillslope cells steeper than S_c | Share of squared error in those cells |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| A | 200 | not accepted | (622.8) | | | | | | | | |
| B | 200 | running | | | | | | | | | |
| B | 300 | accepted | 1,267.4 | 1.32 | +149 to +465 | -20.02 | 866.7 | 1.10 | -29 to +191 | 3.14 % | 2.00 % |

Fit so far:

| Case | Score | Lowest at (m2) | Best value (m2) | 95 % interval (m2) | Within 10 % of lowest (m2) | Best ÷ 1,500 |
| --- | --- | ---: | ---: | --- | --- | ---: |
| A | main | 1,081 | 1,023 | 481 to 1,561 | 374 to 1,549 | 0.68 |
| A | second | 1,081 | 1,016 | 466 to 1,562 | 364 to 1,595 | 0.68 |
| B | main | 1,776 | 1,726 | 1,403 to 4,878 | 1,245 to 3,242 | 1.15 |
| B | second | 1,400 | 1,392 | 450 to 1,623 | 300 (open) to 1,830 | 0.93 |

Readings so far, by case (ratio to the lowest; interval of the difference in brackets):

| Reading | Case A, main | Case A, second | Case B, main | Case B, second |
| --- | --- | --- | --- | --- |
| R-1 | holds | holds | holds | holds |
| R-2, at 4,400 m2 | holds: 2.48 (+335 to +1,321) | holds: 1.77 (+148 to +695) | fails: 1.27 (-115 to +657) | holds: 1.49 (+119 to +653) |
| R-3 | holds: 250 m2 1.15 (+5 to +185); 300 m2 1.14 (+4 to +173) | fails: 250 m2 1.14 (-5 to +185) | holds: 300 m2 1.32 (+149 to +465) | fails: 300 m2 1.10 (-29 to +191) |

### 2.2 Case A at 200 m2: not accepted

- The lifting route's final step stalled. The time-step finish ran to its cap of 200 steps. The last steady solve ended
  with relative residual 1.5e-8 and mass error +2.4e-4. The rule needs a mass error of at most 1e-4 for "accepted,
  flagged", so the surface is not accepted.
- Steve asked for the mass error of the surface part way through (time step 110): residual 1.4e-7 on the saved copy
  (4.5e-8 in the solver's log), mass error +3.75e-4. Not accepted then either.
- The near-solution is kept and labeled "not accepted". Its main score is 622.8 m2; over the last 10 kept states it
  ranged from 622.823 to 622.826. It is report only, does not count toward R-3, and is left out of every fit and check.
- So case A's lowest accepted threshold is 250 m2. 200 m2 is untested, not a bad fit.

### 2.3 Report-only check, chosen after seeing the second interim note

Steve asked for this after the second note, so it was not planned in advance. R-3 does not change. Mean misfit of the
accepted thresholds below 400 m2 minus the mean of those from 440 to 1,400 m2, study area, the same 2,000 draws (seed 46):

| Case | Score | Below 400 m2 | 440 to 1,400 m2 | Difference | 95 % interval | Draws above zero |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| A (250, 300, 360) | main | 605.9 | 543.0 | +62.9 | -0.7 to +161.0 | 97.2 % |
| A | second | 599.4 | 538.7 | +60.7 | -5.1 to +163.2 | 95.4 % |
| B (300 only so far) | main | 1,267.4 | 1,105.9 | +161.5 | +94.0 to +233.2 | 100.0 % |
| B | second | 866.7 | 806.5 | +60.2 | -6.7 to +144.5 | 94.8 % |

Case B will be redone when 200 m2 is in.

### 2.4 One test on unscored ground (fixed before looking, run once)

Steve fixed this test before any number was seen. Case A only, no new solves. R-1 to R-3 do not change.

- Ground: every domain cell outside the study area. 1,132,636 cells in 57 squares of 200 m (study area: 2,012,633 cells
  in 67 squares).
- Not scored before: I read every Addendum 46 and 47 script that uses the case A surfaces. Every score, the hillslope set
  of the gradient measure and the steep cells' share of squared error are cut to the study-area polygon. What did touch
  the outside cells was not a comparison with the lidar: the solver's mass balance, the route checks (model against
  model) and the count of steep hillslope cells (model slopes).
- Prediction: mean misfit of the accepted thresholds below 400 m2 is higher than the mean of those from 440 to 1,400 m2.
  Holds if at least 95 % of 2,000 draws (seed 47) are above zero on the main score.

![Does the ground outside the study area show a lower limit?](figures/a47/figI7_does_the_ground_outside_the_study_area_show_a_lower_limit.png)

**What it shows.** Case A's misfit against the threshold inside the study area and on the domain cells outside it: main
score (A) and with the mean error removed (B). Gray band: the published field range.

| Comparison | Score | Group mean | 440 to 1,400 m2 mean | Difference | 95 % interval | Draws above zero |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Below 400 m2 (250, 300, 360) minus middle | main | 796.4 | 1,075.6 | -279.2 | -539.0 to -72.0 | 0.2 % |
| Below 400 m2 minus middle | second | 768.0 | 992.8 | -224.7 | -410.7 to -54.7 | 0.1 % |
| 4,400 and 6,500 m2 minus middle | main | 3,319.6 | 1,075.6 | +2,244.1 | +1,115.2 to +3,590.6 | 100.0 % |
| 4,400 and 6,500 m2 minus middle | second | 1,643.3 | 992.8 | +650.5 | +129.2 to +1,170.0 | 99.4 % |

**The prediction fails.** Per threshold, outside the study area:

| Threshold (m2) | 250 | 300 | 360 | 440 | 550 | 650 | 738 | 837 | 950 | 1,081 | 1,230 | 1,400 | 2,000 | 3,000 | 4,400 | 6,500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | 792 | 799 | 799 | 797 | 811 | 1,042 | 1,104 | 1,134 | 1,159 | 1,208 | 1,210 | 1,215 | 1,567 | 1,543 | 3,067 | 3,572 |
| Mean error (m) | +5.4 | +5.3 | +5.3 | +5.2 | +5.4 | +7.5 | +8.4 | +9.2 | +9.7 | +10.5 | +11.5 | +12.0 | +18.0 | +19.8 | +35.7 | +45.6 |
| Second | 763 | 770 | 771 | 771 | 782 | 986 | 1,034 | 1,049 | 1,064 | 1,098 | 1,079 | 1,071 | 1,244 | 1,152 | 1,794 | 1,492 |

- Outside the study area the misfit is flat from 250 to 550 m2 and rises with the threshold from 650 m2 up.
- The model is too high there at every threshold, +5 m at the low end and +46 m at 6,500 m2.
- There is a step of 231 (main) between 550 and 650 m2. Inside the study area those two are within 1 %.

### 2.5 Mean error and steep cells, study area

![How do the mean error and the steep cells change with the threshold?](figures/a47/figI6_how_do_the_mean_error_and_the_steep_cells_change.png)

**What it shows.** Mean elevation error, model minus lidar (A), and the share of hillslope cells steeper than the slope
limit (B), for every accepted surface. Provisional.

Case B at 300 m2 has 3.1 % of hillslope cells steeper than S_c, against 1.2 % at 440 m2. Case A reaches 5.3 % at 250 m2.

## 3. What I make of it

- The topography puts the best threshold inside the field range, and it rejects thresholds above it. Both hold inside
  the study area (case B only once the mean error is removed) and the upper limit also holds on the ground outside.
- The topography does not recover the 500 m2 lower limit. Inside the study area the rise below 400 m2 is about 12 %,
  with intervals that touch zero. On the ground outside it, the sign is reversed and the interval excludes zero.
- Inside the study area the formal R-3 holds on the main score in both cases. I would not lean on it. In case A it
  rests on differences whose intervals start at +4 and +5. In case B it comes from the mean error: case B sits 20 m too
  low at the low end, and the second score shows no significant rise.
- Part of the rise at low thresholds inside the study area comes from hillslope cells above the slope limit (up to 10 %
  of the squared error at 250 m2), which is a property of the slope clip as much as of the threshold.
- Why inside and outside differ at the low end, I do not know. The mean errors have opposite signs at the low end
  (about -2.5 m inside, +5 m outside), so adding channels, which lowers the surface, helps outside and hurts slightly
  inside. That is a description, not an explanation.

## 4. Where it is weak

- Provisional in case B until 200 m2 is in.
- Not blind. Both steepness values come from the same lidar, and the flow paths are the lidar's, inside and outside the
  study area.
- The outside ground is smaller (57 squares) and may differ in kind from the study area: it includes the domain's
  margins, and I have not looked at what it contains. The step between 550 and 650 m2 is unexplained. I do not think it
  is the solver route, because the 650 m2 route check matched Addendum 46 to 4.3e-9 m over all cells, but I have not
  looked further: the test was to be run once.
- The outside test is case A only, and the check in section 2.3 was chosen after seeing results.
- Case A at 200 m2 is untested. Its near-solution score (622.8) is in line with 250 and 300 m2 but does not count.
- Low thresholds (lifting route) and high ones (Addendum 46 route) were solved by different routes, checked against
  each other at 650 m2 only.

## 5. What comes next

1. Case B at 200 m2 (time-step finish running; a few hours at most).
2. Then `fit.json` (read-only), the low check for case B again, the comparison with the 63 field heads, the figure and
   the full report. The 4 m supplement is not needed, since R-3 is tested at 1 m.

## 6. Appendix

- Steve's notes followed: those of 2026-12-31 (see the second note), and of 2027-01-01: the report-only low check
  (`a47_fit.py --low-check`); the mass-error question on case A at 200 m2 (`a47_state_check.py`, job 57644743); the
  test on unscored ground (`a47_outside.py`, job 57650799, result file read-only, the script refuses a second run).
- Figures of this note: `a47_interim3_figs.py` (job 57651066).
- Solve jobs since the second note: case A low chain 57624836 (ended at 200 m2, not accepted); case B low chain 57624837
  (running).
- Nothing is committed. All three interim notes and their figures go in with the final report.
