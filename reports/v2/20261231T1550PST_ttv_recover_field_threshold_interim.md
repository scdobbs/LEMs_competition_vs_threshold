# Addendum 47, interim report: does the topography alone recover the channel threshold measured in the field?

**Interim, 2026-12-31 15:50 PST. Asked for by Steve while the solves are running. No new threshold has been solved or
scored yet, so readings R-1, R-2 and R-3 are all still open. This note covers only the groundwork.**

Directive: `reports/directives/2026-12-31_v2_addendum_47_ttv_recover_field_threshold.md`.
Run directory: `$GROUP_HOME/lemcvt_results/20261231T202926Z_a47_ttv_recover_threshold`.

## 1. Summary

1. The model set-up reproduces Addendum 46: case A at 950 m2, solved again, gives the same surface (0.0 m rms; limit 0.01 m).
2. Part A is done. Every network has channel cells that stand above the slope limit, the solved ones too. The share rises
   smoothly as the threshold drops (1 % at 2,000 m2, 6 % at 650 m2, 10 % at 440 m2, 23 % at 200 m2 in case A). There is no
   jump between the lowest solved threshold and the highest failed one.
3. The route trials on case A at 440 m2 are running. Route 2 (time steps) has not settled after 24 steps. Route 1 (start
   from the neighbor) has not reported yet. No route is chosen.
4. Case B at 650 to 6,500 m2 is running on the Addendum 46 route. Every step so far is accepted at full Newton tolerance.
5. Cost so far: 5.3 core-h. Estimate for the whole addendum: about 75 core-h (about 90 if 9,500 and 14,000 m2 are needed).
   Guard: 130.
6. Not a blind test. Steve's 67 mapped heads have not been read. No field number has been compared with anything yet.

## 2. What is observed

### 2.1 Check: case A at 950 m2

Solved again by the Addendum 46 route (job 57587708, 2.8 h). Difference from the Addendum 46 surface: 0.0 m rms, 0.0 m
largest, over 3,145,269 cells. Both solves took 130 Newton iterations. The check passes.

### 2.2 Part A: channel cells above the slope limit

For each network, a shortest-path pass from all channel cells (cost S_c x step length, 8 neighbors, S_c 0.554) gives the
highest elevation each channel cell could have without any path to another channel cell being steeper than S_c. A cell
"breaks the rule" when its fixed elevation is above that. The excess is how far above. The pair distance is the straight
distance to the channel cell that sets the limit.

![Do the networks that failed break the slope limit more than the ones that solved?](figures/a47/figI1_do_the_failed_networks_break_the_slope_limit_more.png)

**What it shows.** Share of channel cells above the slope limit (A) and the largest excess (B) for every network, against
the area x slope^2 threshold. Crosses are the case A thresholds with no solution in Addendum 46.

| Case | Threshold (m2) | Solve so far | Channel cells | Break the rule | Share | Largest excess (m) | Pairs under 5 m | 5 to 12 m | Over 12 m | Excess over 1 m |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 200 | no solution found | 47,270 | 10,762 | 22.8 % | 80.2 | 2,178 | 3,339 | 5,245 | 7,458 |
| A | 250 | not yet run | 42,036 | 8,059 | 19.2 % | 80.2 | 1,626 | 2,545 | 3,888 | 5,573 |
| A | 300 | no solution found | 38,807 | 6,393 | 16.5 % | 68.2 | 1,220 | 1,945 | 3,228 | 4,398 |
| A | 360 | not yet run | 35,648 | 5,098 | 14.3 % | 73.1 | 862 | 1,481 | 2,755 | 3,605 |
| A | 440 | no solution found | 31,120 | 3,057 | 9.8 % | 24.4 | 553 | 933 | 1,571 | 2,054 |
| A | 550 | not yet run | 27,532 | 2,067 | 7.5 % | 18.2 | 340 | 602 | 1,125 | 1,433 |
| A | 650 | solved | 24,526 | 1,493 | 6.1 % | 15.5 | 265 | 469 | 759 | 990 |
| A | 738 | solved | 22,857 | 990 | 4.3 % | 15.5 | 195 | 357 | 438 | 629 |
| A | 837 | solved | 21,197 | 680 | 3.2 % | 15.5 | 126 | 292 | 262 | 425 |
| A | 950 | solved | 20,029 | 675 | 3.4 % | 15.5 | 110 | 291 | 274 | 437 |
| A | 1,081 | solved | 18,394 | 401 | 2.2 % | 15.5 | 42 | 125 | 234 | 255 |
| A | 1,230 | solved | 17,387 | 384 | 2.2 % | 15.5 | 37 | 114 | 233 | 255 |
| A | 1,400 | solved | 16,067 | 187 | 1.2 % | 4.7 | 6 | 96 | 85 | 95 |
| A | 2,000 | solved | 13,123 | 136 | 1.0 % | 4.7 | 5 | 89 | 42 | 58 |
| A | 3,000 | solved | 10,938 | 111 | 1.0 % | 4.7 | 3 | 89 | 19 | 42 |
| A | 4,400 | solved | 7,762 | 117 | 1.5 % | 5.6 | 10 | 83 | 24 | 52 |
| A | 6,500 | solved | 6,840 | 118 | 1.7 % | 5.6 | 11 | 83 | 24 | 52 |
| B | 200 | not yet run | 53,272 | 10,638 | 20.0 % | 65.0 | 2,419 | 3,465 | 4,754 | 7,247 |
| B | 300 | not yet run | 41,785 | 5,749 | 13.8 % | 51.3 | 1,240 | 1,918 | 2,591 | 3,796 |
| B | 440 | not yet run | 32,019 | 2,290 | 7.2 % | 17.8 | 485 | 758 | 1,047 | 1,461 |
| B | 650 | running | 24,822 | 963 | 3.9 % | 12.2 | 211 | 330 | 422 | 553 |
| B | 950 | running | 20,085 | 410 | 2.0 % | 7.2 | 75 | 194 | 141 | 252 |
| B | 1,400 | running | 16,074 | 63 | 0.4 % | 3.3 | 1 | 44 | 18 | 19 |
| B | 2,000 | running | 13,143 | 53 | 0.4 % | 3.3 | 5 | 36 | 12 | 23 |
| B | 3,000 | running | 10,938 | 34 | 0.3 % | 3.3 | 1 | 33 | 0 | 14 |
| B | 4,400 | running | 7,783 | 59 | 0.8 % | 3.3 | 5 | 38 | 16 | 29 |
| B | 6,500 | running | 6,873 | 69 | 1.0 % | 3.3 | 8 | 43 | 18 | 29 |
| B | 9,500 | only if needed | 5,944 | 49 | 0.8 % | 3.3 | 0 | 33 | 16 | 29 |
| B | 14,000 | only if needed | 4,603 | 67 | 1.5 % | 3.3 | 2 | 38 | 27 | 33 |

Case A "solved" and "no solution found" are from Addendum 46. Observations:

- No network is free of such cells. The solved networks have 1 to 6 %.
- The share rises smoothly as the threshold drops. Between 650 m2 (solved, 6.1 %) and 440 m2 (failed, 9.8 %) there is no
  break in the trend.
- The largest excess does step: about 5 m from 1,400 m2 up, 15.5 m from 650 to 1,230 m2, 24 m at 440 m2, 68 to 80 m at
  360 m2 and below.
- All three distance classes are present at every low threshold. Pairs over 12 m apart are the largest class.
- Case B has fewer such cells than case A at the same threshold, and smaller excesses.

### 2.3 Route trials on case A at 440 m2 (running)

![Is the time-step route settling at 1 m?](figures/a47/figI2_is_the_time_step_route_settling_at_1_m.png)

**What it shows.** Route 2 on case A at 440 m2, started from the 650 m2 surface: the relative residual after each time step
(A) and the time step used (B), as of 15:50 PST.

- Route 2 (job 57591339): 24 time steps, 19 kept, 5 rejected. The residual started at 0.25, rose as high as 3.7, and is
  now 0.05, its lowest so far. The steady solve is tried only below 1e-4. The time step fell from 1,000 yr to about 1 yr
  and is back near 70 yr. The largest change in one step has been tens to hundreds of meters.
- Route 1 (job 57591344): started, nothing reported yet.

### 2.4 Case B, 650 to 6,500 m2 (running)

Seven jobs (57591326, 57591331, 57591334 to 57591338) on the Addendum 46 route. Each has accepted its first one to three
slope-limit steps with residuals near 1e-14 and no cell at the slope limit yet. The hard part of this route is the last
steps toward S_c 0.554, which none has reached.

### 2.5 Where the two steepness values come from

- 4.859: lidar channels with area of at least 10^3 m2 (4 basins, 64,931 channel pixels; Addendum 23 domain record).
- 3.95: the same fit using only channels with area of at least 10^5 m2 (Coos Bay step 1 report).

## 3. What I make of it so far

- The slope-limit rule by itself does not explain why 200, 300 and 440 m2 failed in Addendum 46. Networks with 6 % of
  channel cells above the limit solved; one with 10 % did not. That is a matter of degree, with no clean line.
- The pair distances say the cause is mixed: some close parallel threads (under 5 m), but more pairs over 12 m apart,
  which are separate channels with a real height difference between them.
- Code tests at 4 m (not results) suggested the failures were mostly a solver stall, and that route 2 fixes it. At 1 m
  route 2 is behaving much worse than at 4 m. It may still settle, but I would not count on it yet. If neither route 1 nor
  route 2 works, route 3 (24 steps in S_c) is next, as the directive says.
- If no route solves a threshold below 500 m2, R-3 is untested for that case. That outcome is now a real possibility.

## 4. Where it is weak

- Nothing here bears on R-1 to R-3 yet.
- Section 2.3 is a snapshot of a running job and will be out of date within the hour.
- The 4 m code tests are on a different grid and are not evidence about the 1 m solves.
- Part A marks cells against a straight S_c cone. The model's slope clip lets hillslope cells exceed S_c (1.1 % of cells
  at 650 m2 in Addendum 46), so a cell that breaks the rule does not by itself make a solution impossible.

## 5. What comes next

1. Route decision when the trials end (limits 4.5 h and 5.5 h), then the route check on case A at 650 m2 (0.01 m rms).
2. Case A downward from 550 m2; case B below 650 m2.
3. Case B refinement around its lowest misfit, then scores, `fit.json`, the figure and the full report.

## 6. Appendix

- Scripts: `reports/v2/scripts/a47_common.py`, `a47_solve.py`, `a47_parta.py`, `a47_fit.py`, `a47_figs.py`,
  `a47_tables.py`, `a47_interim_figs.py` (this note's figures).
- Jobs so far: Part A 57587949 (57587757 died on an unset variable in the job file, fixed); check 57587708; case B
  57591326, 57591331, 57591334, 57591335, 57591336, 57591337, 57591338; route trials 57591339 (route 2), 57591344 (route 1).
- 4 m code tests wrote to `..._a47_ttv_recover_threshold_codetest4m` (not results, about 0.7 core-h, outside the ledger).
- Nothing is committed yet. This note and its figures go in with the final report unless Steve wants them pushed now.
