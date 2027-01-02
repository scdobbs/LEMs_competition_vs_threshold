# Addendum 48: does the topography at Coos Bay recover the channel threshold measured there?

2027-01-01 17:15 PST. Branch v2.3-tiles. Directive: `reports/directives/2027-01-01_v2_addendum_48_coos_bay_recover_field_threshold.md`.
Run directory: `$GROUP_HOME/lemcvt_results/20270102T000257Z_a48_coos_bay_recover_threshold`. **Stopped at the directive's first stop: the 4 m test at Tennessee Valley fails, so Coos Bay was not run.**

## 1. Summary

1. **The 4 m test fails, by a small margin.** On local misfit the best threshold at 4 m is 496 m2 (95 % interval 405 to 535). The rule asked for 503 to 1,131 m2, a factor of 1.5 around the 1 m value of 754.
2. The other three conditions hold. All elevations: best value 1,245 m2, inside 682 to 1,535. Misfit at 4,400 m2 is 1.61 (local) and 1.83 (all elevations) times the lowest.
3. The 4 m grid can show a lower limit at Tennessee Valley: local misfit at 300 m2 is 1.26 times the lowest.
4. **No Coos Bay model was solved. C-1 to C-3 are not read.** `fit.json` was not written and no script opened the heads file.
5. The Coos Bay 4 m grid, blocks and networks were built (no solve). The site is on Mettman Ridge: the registered map is centered at 43.4635 N, 124.1153 W.
6. Cost 0.88 core-h of the 40 guard. Not a blind test.

## 2. The figure

The directive's two-panel figure needs Coos Bay and was not made. The Tennessee Valley panel alone:

![Does the 4 m grid give the Tennessee Valley answer?](figures/a48/figA_does_the_4_m_grid_give_the_tennessee_valley_answer.png)

**What it shows.** Tennessee Valley at 4 m: local misfit and all-elevations misfit divided by their lowest values, with the best local value and its 95 % interval (open circle). The diamond and bar are the 1 m best value and the range the 4 m value had to fall in.

## 3. Part A: Tennessee Valley, 4 m beside 1 m

Case A of Addendum 47 (k_s 4.859, D/U 71.4 m, S_c 0.554, minimum area 721 m2) on the Addendum 26/36 4 m grid. Scored on the study area: 126,085 cells in 67 squares. Misfits in m2. "Ratio" is misfit divided by the lowest of its column. The 1 m columns are Addendum 47's stored values (its ladder had 250 m2, not 200).

| Threshold (m2) | Solve at 4 m | Local, 4 m | Ratio | Interval of the difference | All elevations, 4 m | Ratio | Interval of the difference | Local, 1 m | Ratio | All elevations, 1 m | Ratio |
| ---: | --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 200 | accepted, lifting route | 20.11 | 1.34 | +1.22 to +11.56 | 792.2 | 1.15 | -2.5 to +205.4 | (250: 22.34) | 1.47 | (250: 612.6) | 1.15 |
| 300 | accepted, flagged | 18.83 | 1.26 | +0.47 to +9.87 | 769.8 | 1.12 | -21.1 to +180.6 | 21.32 | 1.40 | 608.4 | 1.14 |
| 440 | accepted | **14.98** | 1.00 | | 725.7 | 1.05 | -56.3 to +126.7 | 15.79 | 1.04 | 547.7 | 1.03 |
| 650 | accepted | 15.93 | 1.06 | -0.00 to +2.05 | 725.1 | 1.05 | -45.4 to +115.0 | 15.41 | 1.01 | 545.9 | 1.02 |
| 950 | accepted | 17.44 | 1.16 | +1.02 to +4.16 | 724.6 | 1.05 | -19.1 to +92.3 | 15.77 | 1.04 | 536.2 | 1.01 |
| 1,400 | accepted | 19.54 | 1.30 | +2.41 to +6.89 | **688.5** | 1.00 | | 17.05 | 1.12 | 540.1 | 1.01 |
| 2,000 | accepted | 22.85 | 1.53 | +5.00 to +11.01 | 817.5 | 1.19 | +10.6 to +281.4 | 20.35 | 1.34 | 705.5 | 1.32 |
| 3,000 | accepted | 23.11 | 1.54 | +5.59 to +10.54 | 902.7 | 1.31 | +4.6 to +462.9 | 20.90 | 1.38 | 845.0 | 1.58 |
| 4,400 | accepted | 24.04 | 1.61 | +6.00 to +11.92 | 1,261.7 | 1.83 | +143.0 to +1,051.3 | 24.02 | 1.58 | 1,326.3 | 2.49 |
| 6,500 | accepted | 23.57 | 1.57 | +5.47 to +11.58 | 1,620.5 | 2.35 | +270.8 to +1,677.1 | 23.53 | 1.55 | 1,747.0 | 3.27 |

| Score | 1 m best (m2) | Allowed at 4 m (m2) | 4 m lowest at (m2) | 4 m best (m2) | 95 % interval | 4 m ÷ 1 m | Inside? | Misfit at 4,400 ÷ lowest | At least 1.10? |
| --- | ---: | --- | ---: | ---: | --- | ---: | --- | ---: | --- |
| Local misfit (primary) | 754 | 503 to 1,131 | 440 | **496** | 405 to 535 | 0.66 | **no** | 1.61 | yes |
| All elevations | 1,023 | 682 to 1,535 | 1,400 | 1,245 | 461 to 1,904 | 1.22 | yes | 1.83 | yes |

Per threshold at 4 m:

| Threshold (m2) | Starts | Median start area (m2) | Median start slope | Channel cells | Differs from next higher | Mean error (m) | Relief ÷ lidar | Hillslope gradient ÷ lidar |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 389 | 1,728 | 0.421 | 10,517 | 23.9 % | -9.55 | 0.756 | 0.987 |
| 300 | 271 | 2,160 | 0.436 | 8,533 | 27.1 % | -9.59 | 0.771 | 0.982 |
| 440 | 183 | 2,592 | 0.459 | 6,710 | 25.0 % | -9.73 | 0.784 | 0.980 |
| 650 | 112 | 4,032 | 0.451 | 5,373 | 23.3 % | -8.98 | 0.814 | 0.995 |
| 950 | 76 | 6,912 | 0.412 | 4,320 | 22.2 % | -7.11 | 0.824 | 1.023 |
| 1,400 | 52 | 9,936 | 0.423 | 3,468 | 20.8 % | -3.64 | 0.827 | 1.063 |
| 2,000 | 35 | 13,392 | 0.404 | 2,824 | 15.7 % | +0.45 | 0.841 | 1.108 |
| 3,000 | 23 | 21,168 | 0.404 | 2,388 | 28.6 % | +6.10 | 0.893 | 1.157 |
| 4,400 | 17 | 29,808 | 0.447 | 1,740 | 15.1 % | +14.40 | 1.110 | 1.207 |
| 6,500 | 12 | 33,264 | 0.498 | 1,525 | | +19.85 | 1.233 | 1.227 |

Observations:

- **Local misfit.** At 4 m the lowest ladder value is 440 m2 and the curve rises on both sides. At 1 m the lowest was 738 m2, with 440 to 950 m2 all within 4 % of it. At 4 m, 950 m2 is 16 % above the lowest and its difference interval excludes zero.
- **The two ladders differ.** The 1 m ladder had 550, 738, 837, 1,081 and 1,230 m2 as well. The 4 m ladder is the directive's ten values, so the 4 m parabola runs through 300, 440 and 650 m2 only.
- **All elevations.** Nearly flat from 440 to 1,400 m2 (within 5 %), as at 1 m. The model sits 7 to 10 m below the lidar on average at 950 m2 and below; at 1 m it was about 2.5 m below.
- **Upper side.** Every threshold from 2,000 m2 up is worse on both scores. No network is the same test as its neighbor.
- **Solves.** Nine thresholds solved by the Addendum 46 route (300 m2 accepted as flagged: residual 1.7e-8, mass error 3.9e-5). 200 m2 failed on that route and was accepted by the lifting route from 300 m2. Route check: 300 m2 lifted from 440 m2 against its Addendum 46 surface, 0.0003 m root mean square (limit 0.01 m).
- **Score check.** `a48_fit.py`'s two scores equal Addendum 46's own code (`a46_fit.measure_surface`) to the last digit on three 4 m surfaces.

## 4. Coos Bay table

Not run. What was built without solving:

- **4 m grid.** Block means of the step 1 TIN surface, filled and routed. The three step 1 outlets do not sit on the 4 m flow paths cell for cell (the 4 m paths join a few cells away), so the domain was rebuilt on the 4 m grid by step 1's own rule, as Addendum 26 did at Tennessee Valley. Result: 5.114 km2 (step 1: 5.146), three outlets 9 to 35 m from the step 1 outlets, 98.6 % of the 1 m domain and 99.3 % of the mapped area covered.
- **Inputs confirmed from the step 1 record.** k_s 7.045 used channels of at least 10^3 m2 at m = 0.33. Large channels (at least 10^5 m2): 6.586. Minimum area 188.7 m2 (directive 189). On the 4 m grid itself k_s is 7.53 and 7.06; the model would have used the 1 m values, as at Tennessee Valley.
- **Networks (main case, no solve).** Channel cells: 44,369 at 100 m2, 41,071 at 140, 36,012 at 200, 29,064 at 300, 21,478 at 440, 15,587 at 650, 11,863 at 950, 9,394 at 1,400, 7,489 at 2,000, 5,758 at 3,000, 4,589 at 4,400, 3,379 at 6,500. Every pair of neighbors differs by 20 to 38 % of channel cells, so none would have been "the same test". The minimum area removes 25 % of channel cells at 100 m2 and 10 % at 300 m2. Median start area is 576 m2 at 100, 140 and 200 m2 alike (four 12 m blocks).
- **Location.** Domain centroid 43.4673 N, 124.1019 W; it spans 43.449 to 43.481 N and 124.085 to 124.120 W. The registered Montgomery and Dietrich map is centered at 43.4635 N, 124.1153 W and lies inside the domain. It was registered in step 1 by matching its 25 drawn channel junctions to lidar confluences (21 matched, 7.7 m root mean square). The planner's reading of Heimsath et al. (2001), 43.46 N, 124.03 W, is 5.8 km east of the centroid and outside the domain. I could not check that figure: the paper is not in `papers/`. The latitude agrees; the longitude does not.

## 5. Gaussian widths and votes (Tennessee Valley, 4 m, report only)

| Gaussian width | Lowest at (m2) | Best value (m2) | 95 % interval | Ratio at 300 | Ratio at 950 | Ratio at 4,400 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 30 m | 440 | 520 | 462 to 590 | 1.34 | 1.10 | 1.60 |
| 50 m (the score) | 440 | 496 | 405 to 535 | 1.26 | 1.16 | 1.61 |
| 80 m | 440 | 472 | 366 to 530 | 1.19 | 1.22 | 1.66 |

One vote per added channel (groups under 12 m of channel length, 3 cells, dropped):

| Step (m2) | Groups | Share that improve the local fit | 95 % interval | Median change | Dropped |
| --- | ---: | ---: | --- | ---: | ---: |
| 6,500 to 4,400 | 12 | 25.0 % | 11.1 to 50.0 | +2.81 | 2 |
| 4,400 to 3,000 | 21 | 71.4 % | 47.4 to 80.0 | -1.68 | 1 |
| 3,000 to 2,000 | 31 | 54.8 % | 46.1 to 68.2 | -1.59 | 1 |
| 2,000 to 1,400 | 33 | 60.6 % | 53.6 to 75.0 | -0.89 | 2 |
| 1,400 to 950 | 53 | 66.0 % | 56.5 to 75.5 | -1.36 | 7 |
| 950 to 650 | 71 | 57.7 % | 50.0 to 67.7 | -0.48 | 15 |
| 650 to 440 | 109 | 51.4 % | 45.6 to 59.8 | -0.05 | 38 |
| 440 to 300 | 121 | 44.6 % | 42.2 to 55.4 | +0.15 | 53 |
| 300 to 200 | 151 | 39.7 % | 36.4 to 48.1 | +0.20 | 85 |

Pooled: steps from 440 m2 down, 272 groups, 41.9 % improve (40.5 to 49.5); steps from 1,400 m2 up, 97 groups, 56.7 % improve (50.7 to 64.5). Addendum 47 at 1 m gave 42.0 % and 61.3 %.

Sensitivities S1 and S2 are Coos Bay cases and were not run.

## 6. Readings and expectations

| Item | Outcome |
| --- | --- |
| 4 m test | **Fails.** Local best value 496 m2, 7 m2 below the lower bound of 503. The other three conditions hold |
| Lower limit visible at 4 m | Yes (1.26 at 300 m2) |
| C-1, C-2, C-3 | Not read: Coos Bay was not run |
| Planner expected: the 4 m test passes at Tennessee Valley | Did not hold |

What I make of it:

- The 4 m grid gives the same picture as 1 m in kind: a minimum near the low end of the field range, a clear rise above 2,000 m2, and a rise below 440 m2. The votes at 4 m match the 1 m votes closely.
- It does not give the same number. The local minimum sits lower and is sharper at 4 m: 440 m2 against 738 m2, and the 4 m interval (405 to 535) overlaps the 1 m interval (484 to 841) only between 484 and 535 m2.
- The fail is by 1.4 % of the bound, on a parabola through three ladder values spaced a factor of 1.5 apart. That does not change the reading: the rule was fixed in advance and the value is outside it.
- If the 4 m answer is biased low by about a third at Tennessee Valley, a Coos Bay best value would carry the same doubt, in a field range that starts at 300 m2.

Choices for Steve, none of which I have taken:

1. Accept the stop: Coos Bay cannot be tested at 4 m under this rule.
2. Add thresholds to the 4 m Tennessee Valley ladder (for example 360, 550, 738, 837 m2, as at 1 m) and read the test again. This changes the test after seeing its result, and 440 m2 would very likely stay the lowest.
3. Run Coos Bay anyway as report only, with the 4 m to 1 m ratios at Tennessee Valley (0.66 local, 1.22 all elevations) stated beside every Coos Bay number. About 5 to 10 core-h by the timing here (4 to 6 minutes per Tennessee Valley solve; the Coos Bay grid has 1.7 times the cells).

## 7. Where it is weak

- **Not blind.** Steve, the planner and I know the field numbers at both sites.
- **A slip of mine.** At the start of the session I printed the digitized heads file on screen while locating the directive, before I had read the rule that it stays closed until `fit.json`. Its summary numbers are in the directive. No script read it, and nothing in Part A depends on it.
- **The 1 m value being matched (754 m2) is itself soft.** The local score was chosen at 1 m after results were seen, and the 1 m curve is within 4 % of its lowest from 440 to 950 m2.
- **The ladders differ between 1 m and 4 m,** so part of the 754 to 496 difference may come from where the ladder values fall. I have not measured how much.
- **One stale file.** A job of mine that ran before any solve wrote a route-check file saying "not made". I set it aside (`check_route/stale_...txt`), fixed the script so that case writes nothing, and ran the check.
- **The hillslope gradient measure here is new** (4 m centered differences on a fixed set of cells). It reads about 0.015 higher than the Addendum 46 scorecard measure on the same surfaces (0.980 against 0.966 at 440 m2).
- The Coos Bay points of the directive's list (heads read off a figure with no locations, steep channels and debris flows, landslide scars, flow paths and k_s from the fitted lidar, 12 m blocks, logging roads, steady state) stand as written there. None was tested.

## 8. Appendix

**Choices made.** All are in the docstring of `reports/v2/scripts/a48_common.py`. The main ones:

- K at Coos Bay would use the unrounded k_s 7.045448 (K 1.41936e-5; the directive prints 1.418e-5).
- Scored ground: study area at Tennessee Valley (held and channel cells included, as in Addenda 46 and 47).
- Best value by `a46_common.best_threshold`; draws: 200 m squares, 2,000 draws, seed 48, one set for every threshold and score.
- "Worse": at least 10 % above the lowest and the 95 % interval of the difference from the lowest threshold excludes zero.
- Solver: Addendum 47's own functions (`a47_solve.solve_ladder`, `a47_solve.lift`), called with their output pointed at this run directory. No Addendum 47 file or job was touched.
- Coos Bay domain on the 4 m grid by step 1's rule (section 4). The step 1 record lists outlet coordinates and outlet areas in different orders.
- Votes pooled as in Addendum 47 (steps from 440 m2 down; steps from 1,400 m2 up).

**Jobs (serc, 1 CPU each).** 57661417 and 57661804 failed in under 30 s on script errors of mine (outlet placement; a missing library), before any solve. 57662105 ran with nothing to do. 57662452 (grid, networks, 6,500 and 4,400 m2: 354 and 323 s, printed estimate 0.9 core-h for ten), 57662454 (3,000 to 950 m2), 57662457 (650 to 200 m2), 57662459 (lifting route at 200 m2, scores, `fit/parta.json`, read-only), 57665432 (route check, score check, votes).

**Cost.** 0.88 core-h on the ledger; guard 40.

**Files.** Scripts `reports/v2/scripts/a48_{common,prep,solve,fit,figs,check_scores}.py`. Run directory: `grids/`, `networks/`, `solve/`, `surfaces/`, `fit/parta.json`, `fit/show_TTV.json`, `fit/check_scores.json`, `check_route/check_TTV.json`. Job files and logs in `$SCRATCH/lemcvt_jobs/a48/`. The heads file stays at `reports/directives/coos_bay_heads_md1988_fig1a_digitized.csv`. No earlier file was changed. Nothing merged or tagged. The paper was not edited.
