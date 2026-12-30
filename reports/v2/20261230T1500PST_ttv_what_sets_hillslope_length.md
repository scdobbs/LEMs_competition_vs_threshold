# Tennessee Valley: do creep and a channel threshold together predict where channels begin? (Addendum 45)

2026-12-30 15:00 PST. Branch v2.3-tiles. Lidar and Steve's 67 mapped heads only; no landscape model, no solve. Directive `reports/directives/2026-12-30_v2_addendum_45_ttv_what_sets_hillslope_length.md`.

## 1. Summary

- **T-1 holds.** S_c measured on 1,679 side-slope blocks away from the hollows is 0.554 (95 % interval 0.494 to 0.640; upper ÷ lower 1.30, limit 1.5). Error 0.250 against 0.578 for the linear law.
- **T-2 fails.** Nonlinear creep predicts a slope 1.35 times the measured slope at the mapped heads (band 0.8 to 1.25). Linear creep: 5.75 times.
- **T-3 holds, near the limit.** Nonlinear creep plus the threshold puts the head at 0.85 (random halves) and 0.84 (neighboring groups) of the mapped distance: 122 m against 152 m. Linear creep: 0.42.
- **T-4 fails.** The threshold rule (error 0.279) is not better than area alone (0.280) or the competition rule (0.284). Differences +0.001 and +0.005, both intervals span zero, under both splits.
- **T-5 fails.** Nonlinear creep plus the threshold does not beat a constant distance (+0.018, interval -0.044 to +0.079).
- **By the meanings fixed in the directive (T-4 fails):** these heads cannot separate a threshold from competition, and the paper must not say that they do. Because T-2 also fails, the claim that creep and the threshold jointly predict the length is not supported either, although the typical length (T-3) is within the band.
- Added check: hollows that are steeper over their first 48 m have their heads closer to the divide (rank correlation -0.53, 0 of 10,000 shuffles as strong).
- Cost 0.29 core-hours (guard 10).

## 2. State check and section 1

- v2.3-tiles was at `e63920e`, equal to origin, before this work. No job was running. `/etc/agents/AGENTS.md` and its topic files were read first.
- **Section 1 check passes.** With the Addendum 42 code and paths on the lidar's 12 m blocks: 67 usable paths of 67; median divide-to-head distance 151.9 m (152); median head area 6,048 m2.
- **Not a blind test** (directive 0.4). Known before this work, from the lidar: C = 876 m2, the median distance 152 m, and the area and slope at every head. Known from Montgomery and Dietrich's Table 1 (63 heads): the planner's split-half check of 30 December, in which area x slope^2 beat area alone by 0.064 in mean |ln error| (95 % interval 0.012 to 0.121). S_c on the side slopes had not been seen.
- **Order kept.** `partA_sc.json` was written at 14:45:36 PST (job 57516013) and made read-only. Parts B and C ran afterward (job 57516484, 14:46 PST). Part A was not changed.
- **One number differs from the directive, and it is not one of the three checked.** The median area x slope^2 at the 67 heads on this block lattice is 859 m2, not 876. The 876 is from the Addendum 27 lattice (full-site origin, median area 6,120 m2); the Addendum 42 paths use the Addendum 35 lattice (6,048 m2). C is recomputed from the training heads in every split, as section 3 of the directive says, so 876 is never used.
- The `channels` and `channel_heads` layers of `md1989_fig3.gpkg` were not read.

## 3. Part A: S_c away from the hollows

### 3.1 Blocks

13,683 blocks of 12 m lie wholly inside the study area.

**Table 1. What each condition removes.**

| Condition | removes on its own | removes in sequence | left |
|---|---|---|---|
| In the catchment above a mapped head | 3,303 | 3,303 | 10,380 |
| In a mapped hollow polygon | 3,990 | 1,997 | 8,383 |
| On or next to a channel | 3,475 | 2,416 | 5,967 |
| On a road (10 m buffer) | 1,182 | 612 | 5,355 |
| Not nearly planar (a ÷ L outside 0.67 to 1.5) | 9,377 | 3,457 | 1,898 |
| L under 24 m | 5,027 | 219 | 1,679 |
| Slope not above 0 | 2,760 | 0 | 1,679 |

- **1,679 blocks remain, in 106 hillslopes** (101 drain to a channel link; 66 blocks in 5 groups leave the grid without meeting a mapped channel). The stop rule (under 100 blocks or under 5 hillslopes) is not triggered.
- Blocks per hillslope: median 8 (middle half 3 to 24, largest 79).
- L of the blocks used: median 48 m (middle half 34 to 68). Only 62 blocks have L over 126 m.
- With no road buffer the road condition would remove 528 on its own instead of 1,182.

### 3.2 Fit

![Do the side slopes level off?](figures/a45/fig1_do_the_side_slopes_level_off.png)

**Figure 1.** What it shows: slope against distance from the divide on the side-slope blocks, with the linear law, the fitted nonlinear law and its 95 % interval; right, the blocks used.

**Table 2. The fits.** Error is the median |ln(observed ÷ predicted slope)|.

| Fit | D/U (m) | S_c (95 % interval) | error | error as a factor |
|---|---|---|---|---|
| **A1 (primary)** | 71.4, held | **0.554 (0.494 to 0.640)** | 0.250 | 1.28 |
| A2, linear law | 71.4, held | none | 0.578 | 1.78 |
| A3 (report only) | 10.8 (10.0 to 43.0), fitted | 0.42 (0.38 to 0.48) | 0.219 | 1.24 |
| Added, report only: as A1 | 38.5, held | 0.442 (0.418 to 0.510) | 0.224 | 1.25 |

Observations.

- A1 is not at an edge of the search (0.3 to 3), and no bootstrap draw is. T-1's two conditions are met.
- Beside it, not used: the Addendum 26 E*-R* value is 0.345 and the paper uses 0.50. A1's error at 0.345 is 0.414; at 0.50 it is 0.261. The value 0.50 is inside A1's interval; 0.345 is not.
- The measured median slope is nearly the same at every distance from 24 m to 120 m: 0.37 to 0.41 (Figure 1). Beyond 130 m it falls to 0.23 to 0.35, on 62 blocks.
- The fitted curve does not follow that shape. It is too gentle at 24 to 34 m (0.26 to 0.33 against 0.37 to 0.39) and too steep beyond 85 m (0.45 to 0.50 against 0.30 to 0.41).
- A3's D/U interval has its lower end at the edge of its grid (10 m).

Interpretation.

- The side slopes do level off, and a linear law cannot describe them.
- The slopes level off closer to the divide than D/U = 71.4 m allows. This is why A3 prefers a much smaller D/U and why S_c depends on the D/U that is held (0.554 at 71.4 m, 0.442 at 38.5 m, 0.42 with D/U free). So S_c is measured to within a factor of 1.3 only given the field D/U.

## 4. Part B: does creep give the right slope and distance?

S_c = 0.554 from A1.

### 4.1 Slope, no threshold

**Table 3. Creep's predicted slope ÷ the measured slope.** Median (middle half) over paths; the fixed distances use the paths whose head lies farther down.

| Creep law | at the mapped head (67) | 48 m (67) | 72 m (64) | 96 m (58) |
|---|---|---|---|---|
| **Nonlinear, S_c 0.554** | **1.35 (1.09 to 1.65)** | 1.36 (0.94 to 1.83) | 1.27 (1.01 to 1.65) | 1.33 (1.09 to 1.71) |
| Linear | 5.75 (3.67 to 7.79) | 2.46 (1.70 to 3.31) | 3.04 (2.42 to 3.95) | 3.95 (3.24 to 5.08) |
| Nonlinear, S_c 0.494 (lower end) | 1.23 (0.99 to 1.49) | 1.26 | 1.17 | 1.21 |
| Nonlinear, S_c 0.640 (upper end) | 1.53 (1.22 to 1.88) | 1.48 | 1.41 | 1.49 |
| Nonlinear, S_c 0.50 (the paper's value) | 1.25 (1.00 to 1.50) | 1.27 | 1.18 | 1.22 |
| Linear, D/U 38.5 m | 10.68 | 4.56 | 5.65 | 7.34 |
| Nonlinear, D/U 38.5 m, S_c 0.554 | 1.44 (1.18 to 1.72) | 1.63 | 1.44 | 1.46 |
| Nonlinear, D/U 38.5 m, S_c refitted there (0.442) | 1.17 (0.96 to 1.39) | 1.36 | 1.19 | 1.19 |
| Linear, flux A/W in place of L | 7.15 (3.34 to 11.89) | 0.97 | 1.84 | 3.18 |
| Nonlinear, flux A/W in place of L | 1.37 (1.02 to 1.62) | 0.73 | 0.97 | 1.18 |

- The measured slope at the heads has a median of 0.355 (middle half 0.30 to 0.43). Nonlinear creep predicts 0.48 at the median distance.
- The ratio is about the same at 48, 72 and 96 m as at the heads (1.27 to 1.36), so the hollow paths are gentler than the side slopes all the way down, not only at the heads.
- T-2 turns on S_c inside its own interval: it fails at 0.554 and at the upper end, and it would hold at the lower end (1.23) and at 0.50 (1.25, on the limit).
- W (Addendum 28's width of Steve's polygon at the head) has a median of 37 m (28 to 50); no hollow has W = 0.

### 4.2 Distance

![Where does a creep-built slope meet the threshold?](figures/a45/fig2_where_does_creep_meet_the_threshold.png)

**Figure 2.** What it shows: the slope a threshold of 859 m2 needs at each distance on the paths' median area, the two creep laws, their crossings, and the 67 mapped heads.

**Table 4. Predicted head: the first point where area x (creep slope)^2 reaches C.** C is the median area x slope^2 at the training heads. Signed median is predicted ÷ mapped distance.

| Creep law | random halves: signed median | median predicted (m) | mean abs(ln error) | neighboring groups: signed median | mean abs(ln error) |
|---|---|---|---|---|---|
| **Nonlinear, S_c 0.554** | **0.85** | 122 | 0.301 | **0.84** | 0.300 |
| Linear | 0.42 | 63 | 0.849 | 0.42 | 0.849 |
| Nonlinear, S_c 0.494 | 0.93 | 133 | 0.278 | 0.93 | 0.271 |
| Nonlinear, S_c 0.640 | 0.76 | 108 | 0.361 | 0.75 | 0.358 |
| Nonlinear, S_c 0.50 | 0.93 | 132 | 0.279 | 0.93 | 0.272 |
| Linear, D/U 38.5 m | 0.30 | 44 | 1.221 | 0.30 | 1.221 |
| Nonlinear, D/U 38.5 m, S_c 0.554 | 0.78 | 111 | 0.342 | 0.79 | 0.340 |
| Nonlinear, D/U 38.5 m, S_c 0.442 | 0.94 | 138 | 0.277 | 0.95 | 0.274 |
| Linear, flux A/W | 0.56 | 79 | 0.670 | 0.55 | 0.670 |
| Nonlinear, flux A/W | 0.85 | 124 | 0.311 | 0.85 | 0.309 |

- The nonlinear prediction is short of the mapped heads by about 30 m (122 against 152 m). No path fails to reach the threshold.
- T-3 holds at 0.554 and at the lower end of the interval, and fails at the upper end (0.76).
- Linear creep puts heads at 63 m. It fails T-2 and T-3 under every sensitivity.
- Replacing L by the flux A/W does not change the nonlinear result (0.85).

Interpretation.

- The prediction is short because the predicted slope is too steep (section 4.1): with a steeper slope the threshold is met at a smaller area.
- As the directive states, one creep law gives one slope at each distance, so Part B tests the typical length only. The typical length is within the band and the slope is not.

## 5. Part C: does slope matter to where channels begin?

![Which rule best places heads it has not seen?](figures/a45/fig3_which_rule_places_unseen_heads.png)

**Figure 3.** What it shows: the mean error of each rule on held-out heads under both splits, with 95 % intervals.

**Table 5. The rules on held-out heads.**

| Rule | random halves: mean abs(ln error) | median, as a factor | signed median | median error (m) | neighboring groups: mean abs(ln error) | median, as a factor | signed median | median error (m) |
|---|---|---|---|---|---|---|---|---|
| R0, distance | 0.319 | 1.30 | 0.98 | 37 | 0.328 | 1.30 | 1.01 | 38 |
| R1, area | 0.280 | 1.27 | 0.97 | 36 | 0.279 | 1.28 | 1.01 | 37 |
| R2, upstream maximum of area x slope^2 | 0.279 | 1.23 | 1.01 | 32 | 0.280 | 1.24 | 1.01 | 32 |
| R3, K A^m L / D | 0.284 | 1.29 | 1.02 | 32 | 0.282 | 1.29 | 0.99 | 31 |
| Linear creep and threshold | 0.849 | 2.40 | 0.42 | 82 | 0.849 | 2.40 | 0.42 | 81 |
| Nonlinear creep and threshold | 0.301 | 1.26 | 0.85 | 28 | 0.300 | 1.27 | 0.84 | 28 |

Never reached by the end of the path: R2 on one head (hollow 37, 1.5 % of tests); no other rule on any head.

**Table 6. Differences in error.** Mean of (error of a - error of b); positive means b is better.

| a | b | random halves (95 % interval) | neighboring groups (95 % interval) |
|---|---|---|---|
| **R1, area** | **R2, threshold** | **+0.001 (-0.056 to +0.059)** | **-0.001 (-0.079 to +0.065)** |
| **R3, competition** | **R2, threshold** | **+0.005 (-0.055 to +0.066)** | **+0.002 (-0.093 to +0.087)** |
| R0, distance | R2, threshold | +0.039 (-0.028 to +0.107) | +0.048 (-0.056 to +0.151) |
| **R0, distance** | **Nonlinear creep and threshold** | **+0.018 (-0.044 to +0.079)** | +0.029 (-0.021 to +0.083) |
| R0, distance | Linear creep and threshold | -0.530 (-0.634 to -0.415) | -0.520 (-0.630 to -0.409) |
| R0, distance | R1, area | +0.039 (-0.005 to +0.085) | +0.049 (-0.017 to +0.106) |
| R0, distance | R3, competition | +0.035 (+0.009 to +0.061) | +0.047 (+0.012 to +0.075) |
| R2, threshold | Nonlinear creep and threshold | -0.022 (-0.096 to +0.051) | -0.020 (-0.106 to +0.059) |
| R1, area | R3, competition | -0.004 (-0.026 to +0.018) | -0.003 (-0.035 to +0.033) |

Observations.

- R1, R2 and R3 have the same error to within 0.005 under both splits. A constant distance (R0) is worse by about 0.04, and only R3 beats it with an interval above zero.
- The lidar result is smaller than the planner's check on Table 1: +0.001 here against +0.064 there for area x slope^2 over area alone.
- **Added check (not a pass or fail).** Rank correlation between H and the mean slope of the path's first 48 m: -0.53 on 67 hollows. None of 10,000 shuffles is as strong (95 % of shuffles lie within -0.23 to +0.24). The first 48 m have a median slope of 0.24 (0.18 to 0.32).

Interpretation.

- With these heads and these 12 m measures, adding slope to area does not place unseen heads better, and a rule with distance in place of slope does equally well. The three rules share area, which rises steeply along a hollow, so any constant on area lands near the head.
- The added check shows that slope near the divide is related to where the head is, in the direction a threshold predicts (steeper hollows, shorter distance). It does not show that slope improves a prediction once area is known; Table 6 says it does not. Other causes of the same correlation are not excluded here.

## 6. Readings and expectations

| Reading | Result | Numbers | Planner expected |
|---|---|---|---|
| T-1 S_c can be measured | **holds** | interval ratio 1.30 (limit 1.5); A1 error 0.250 below A2's 0.578; not at an edge | uncertain |
| T-2 creep gives the slope at heads | **fails** | 1.35 (band 0.8 to 1.25); linear 5.75 | uncertain, close to the limits: held as "close" |
| T-3 creep plus threshold gives the length | **holds** | 0.85 and 0.84; linear 0.42 and 0.42 | uncertain, close to the limits: held as "close" |
| T-4 slope matters | **fails** | R1 - R2 +0.001 and -0.001; R3 - R2 +0.005 and +0.002; all four intervals span zero | holds for random halves, uncertain for groups: **not held** |
| T-5 explains hollow-to-hollow differences | **fails** | R0 - nonlinear creep +0.018 (-0.044 to +0.079) | fails: held |

**What the outcome allows, by the directive's table.** T-4 fails: these heads cannot separate a threshold from competition, and the paper must not say that they do. The row "T-1 to T-4 hold" is not met. T-2 fails as well, so the claim that creep and the threshold jointly predict the length is not supported by the slope, although the typical distance is within the band.

As the directive says, no outcome shows what sets the value of C, or that competition is wrong in general.

## 7. Where it is weak

- **The site is not in steady state.** Ridges lower at about 35 m/Myr and basins at 65. The planar steady law is applied to both the side slopes and the hollows.
- **Grazing and Holocene infilling have moved some heads.** The error of every rule (a factor of about 1.25 to 1.3) includes this.
- **S_c depends on the held D/U** (section 3.2), and T-2 and T-3 both change reading within S_c's 95 % interval. Neither is a firm result.
- **The side-slope blocks are short.** Their median L is 48 m; the heads are at 152 m. The fit is set by blocks at 24 to 70 m and is used at two to three times that distance, where the few long side slopes are gentler than the fit.
- **Side slopes end at channels.** Their lower parts may be steepened by incision at the foot; blocks next to a channel are removed, but only one block deep.
- **The 12 m blocks.** L is measured between block centers from the center of the divide block, and the slope of a block is read over the block above it. On a perfectly planar slope a ÷ L is (L + 12) ÷ L, so short slopes sit near the upper limit of the planar band. Predicted heads are read to a fraction of a 12 to 17 m step, about a tenth of H; differences between rules smaller than that cannot be seen.
- **T-4's test has little power here.** The intervals on R1 - R2 and R3 - R2 are about ±0.06, the size of the effect the planner found on Table 1. An effect of that size is not excluded by the upper ends (+0.059, +0.066); what the data show is no sign of it.
- **The spatial groups are small** (4 to 11 heads in 8 groups), so the group intervals are wide.
- **Not blind** (section 2).

## 8. Appendix

### 8.1 Every choice made

1. **Grid and paths:** the Addendum 42 block grid and paths, unchanged. Distance is along the path through block centers; at and above the head it equals the block's longest upslope D8 distance L.
2. **Inside the study area:** every 1 m cell of the block is in the Addendum 23 domain and the M&D polygon.
3. **Catchment above a head:** the Addendum 42 head block and every block draining to it on the block grid's D8. **Hollow polygon:** any 1 m cell center of the block inside any of Steve's 67 polygons.
4. **Channel:** every block at or downstream of a head block on the block grid's D8; "next to" is the 8 neighbors.
5. **Road:** any 1 m cell of the block within 10 m of a TIGER road line (the Addendum 23 road distance and the buffer it used for hillslope and crest sets).
6. **Planar:** a = D-infinity area ÷ 12 m (package `lemcvt.hydro.dinf` on the filled block surface, the block's own cell included); L the longest upslope D8 distance.
7. **Slope not above 0** is removed (it cannot enter a log error); it removed nothing in sequence.
8. **Hillslope:** blocks draining to one channel link; a link runs from a head block, or from below a junction, to the next junction. Blocks that leave the grid without meeting a channel are grouped by where they leave. Both banks of a link are one hillslope.
9. **Fit:** predicted slope S = 2q ÷ (1 + sqrt(1 + 4q^2 ÷ S_c^2)), q = L U ÷ D. S_c on a grid of step 0.002 from 0.3 to 3; the best value is the first grid value with the lowest error. D/U = D ÷ U = 71.43 m and 38.46 m.
10. **Bootstrap:** 2,000 draws of 106 hillslopes with replacement, `numpy.random.default_rng(45)`; 2.5th to 97.5th percentile. The same draws for A1, A3 and the 38.5 m refit.
11. **A3:** D/U on 61 log-spaced values from 10 to 1,000 m; S_c on a step of 0.02.
12. **Added before any result, report only:** A1 refitted with D/U held at 38.5 m, so that the D/U sensitivity of Part B could be shown with S_c held and with S_c refitted.
13. **A rule's quantity** is read at the path's block centers and taken as linear between them; the predicted head is the first point where it reaches the constant. Past 150 m of path below the head the rule is "never reached" and takes the path's end.
14. **Constants:** the median at the training heads' head blocks of H (R0), area (R1), the upstream maximum of area x slope^2 (R2), K A^m H ÷ D (R3) and area x slope^2 (the creep predictions' C).
15. **Random halves:** 34 train and 33 test, 2,000 permutations from `default_rng(45)`.
16. **Neighboring groups:** `scipy.cluster.vq.kmeans2` on the mapped coordinates, k = 8, start "++", seed 45 (scikit-learn is not in the environment). Sizes 10, 9, 11, 4, 10, 7, 5, 11.
17. **Error of a head:** its mean |ln(predicted ÷ mapped)| over the splits in which it was held out. Signed median: exp of the median over heads of the mean ln ratio. Meters: the median over heads of the mean absolute difference.
18. **Comparing rules:** 5,000 draws of heads, or of the 8 groups, with replacement; 2.5th to 97.5th percentile.
19. **T-3 "under both splits":** the signed median inside 0.8 to 1.25 in each. **T-4:** both mean differences above zero with the lower end of each interval above zero, in each split.
20. **Slope at fixed distances:** the path's block slopes interpolated linearly at 48, 72 and 96 m.
21. **Flux sensitivity:** A ÷ W in place of L at every point of the path, A the path's area there and W the Addendum 28 width of Steve's polygon at the head (`bracket/field.json`, `fill_width_m`).
22. **Added check:** the drop of the filled block surface over the path's first 48 m, divided by 48 m; Spearman rank correlation; 10,000 shuffles of H, two-sided, `default_rng(45)`.
23. **Figure 2's threshold curve** uses the median area of the 67 paths at each distance (paths that reach it; at least 10) and C from all 67 heads (859 m2). It is a picture of the typical path; the readings come from the held-out predictions.
24. **Figure 3's intervals** are 5,000 draws of heads (random halves) or groups (neighboring groups) on each rule's own error.

### 8.2 Run ids, files and cost

- Run directory `$GROUP_HOME/lemcvt_results/20261230T223522Z_a45_ttv_hillslope_length/`: `check.json`; `parta/blocks.json`, `blocks.npz`, `blocks_map.png`, `partA_sc.json` (read-only); `partbc/partbc.json`, `tables.md`, `per_hollow.md`, `arrays.npz`, `figs.json`; `pub/` PDFs and grayscale previews.
- Scripts `reports/v2/scripts/a45_common.py`, `a45_parta.py`, `a45_partbc.py`, `a45_figs.py`. Job scripts in `$SCRATCH/lemcvt_jobs/a45/`.
- Read only: the Addendum 23 domain and road distance, the Addendum 35 block lattice, the Addendum 28 hollow widths, `data/ttv/` heads and hollows version 2.

| Job | What | State | Elapsed | CPUs | Core-seconds |
|---|---|---|---|---|---|
| 57515812 | Check and blocks (first try) | failed: a directory was not made before the job record was written; fixed | 0:00:14 | 2 | 28 |
| 57515981 | Check and blocks | completed | 0:00:23 | 2 | 46 |
| 57516013 | Part A fit | completed | 0:07:48 | 2 | 936 |
| 57516484 | Parts B and C | completed | 0:00:15 | 2 | 30 |

Total 1,040 core-seconds = 0.29 core-hours by `sacct` (expected under 2; guard 10). On a login node: the figure script twice (under a minute each).

### 8.3 Per-hollow table

Group is the neighboring group (1 to 8). Predicted H is each head's geometric mean over the random halves in which it was held out.

| Hollow | group | H (m) | area at head (m2) | slope at head | area x slope^2 (m2) | upstream maximum (m2) | K A^m L / D | W (m) | slope of first 48 m | creep slope at H, nonlinear | linear | predicted H, held out (m): R0 | R1 | R2 | R3 | linear creep | nonlinear creep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 171 | 9648 | 0.31 | 950 | 950 | 10.17 | 54 | 0.14 | 0.49 | 2.39 | 148 | 129 | 171 | 137 | 54 | 106 |
| 2 | 4 | 212 | 13248 | 0.28 | 1036 | 1036 | 14.00 | 65 | 0.18 | 0.50 | 2.97 | 148 | 139 | 172 | 140 | 68 | 123 |
| 3 | 7 | 236 | 14400 | 0.28 | 1130 | 1130 | 16.02 | 52 | 0.13 | 0.51 | 3.30 | 148 | 180 | 218 | 168 | 58 | 172 |
| 4 | 7 | 65 | 1440 | 0.31 | 135 | 135 | 2.06 | 45 | 0.25 | 0.41 | 0.91 | 151 | 124 | 129 | 136 | 60 | 81 |
| 5 | 7 | 109 | 3312 | 0.44 | 635 | 635 | 4.55 | 25 | 0.40 | 0.46 | 1.52 | 151 | 152 | 125 | 147 | 61 | 119 |
| 6 | 7 | 294 | 16848 | 0.28 | 1305 | 1305 | 21.01 | 50 | 0.18 | 0.52 | 4.11 | 148 | 193 | 269 | 183 | 67 | 188 |
| 7 | 7 | 160 | 6912 | 0.28 | 534 | 534 | 8.52 | 28 | 0.18 | 0.49 | 2.24 | 149 | 156 | 187 | 152 | 74 | 145 |
| 8 | 3 | 193 | 6048 | 0.30 | 540 | 540 | 9.84 | 31 | 0.29 | 0.50 | 2.70 | 148 | 183 | 214 | 150 | 68 | 126 |
| 9 | 3 | 182 | 8208 | 0.42 | 1435 | 1772 | 10.25 | 34 | 0.30 | 0.50 | 2.54 | 148 | 162 | 154 | 158 | 74 | 154 |
| 10 | 3 | 251 | 19872 | 0.25 | 1196 | 1887 | 18.94 | 45 | 0.11 | 0.51 | 3.51 | 147 | 150 | 151 | 144 | 72 | 129 |
| 11 | 3 | 162 | 11088 | 0.29 | 920 | 920 | 10.08 | 28 | 0.13 | 0.49 | 2.27 | 148 | 149 | 163 | 148 | 55 | 129 |
| 12 | 3 | 179 | 12960 | 0.29 | 1077 | 1077 | 11.73 | 48 | 0.13 | 0.50 | 2.50 | 148 | 149 | 163 | 148 | 55 | 130 |
| 13 | 3 | 106 | 4176 | 0.43 | 786 | 786 | 4.78 | 55 | 0.09 | 0.46 | 1.48 | 150 | 126 | 123 | 137 | 61 | 105 |
| 14 | 3 | 172 | 2160 | 0.34 | 244 | 244 | 6.24 | 17 | 0.12 | 0.49 | 2.40 | 148 | 206 | 197 | 185 | 60 | 189 |
| 15 | 3 | 329 | 21024 | 0.28 | 1606 | 2314 | 25.28 | 11 | 0.09 | 0.52 | 4.60 | 148 | 183 | 174 | 166 | 74 | 164 |
| 16 | 3 | 295 | 3312 | 0.57 | 1093 | 1093 | 12.32 | 10 | 0.08 | 0.52 | 4.13 | 148 | 342 | 287 | 190 | 63 | 281 |
| 17 | 3 | 234 | 26352 | 0.24 | 1518 | 1518 | 19.38 | 35 | 0.18 | 0.51 | 3.27 | 148 | 139 | 176 | 140 | 57 | 109 |
| 18 | 8 | 179 | 11952 | 0.44 | 2265 | 2265 | 11.42 | 57 | 0.30 | 0.50 | 2.50 | 148 | 128 | 128 | 135 | 74 | 122 |
| 19 | 8 | 196 | 18576 | 0.39 | 2869 | 2869 | 14.46 | 28 | 0.32 | 0.50 | 2.74 | 148 | 142 | 146 | 143 | 54 | 127 |
| 20 | 8 | 94 | 3456 | 0.36 | 443 | 453 | 3.98 | 47 | 0.38 | 0.45 | 1.32 | 150 | 117 | 115 | 132 | 55 | 108 |
| 21 | 8 | 164 | 11520 | 0.42 | 2072 | 2072 | 10.34 | 53 | 0.21 | 0.49 | 2.29 | 148 | 123 | 132 | 131 | 65 | 117 |
| 22 | 8 | 135 | 4176 | 0.52 | 1110 | 1665 | 6.09 | 51 | 0.20 | 0.48 | 1.89 | 150 | 162 | 93 | 154 | 72 | 119 |
| 23 | 8 | 142 | 4320 | 0.64 | 1757 | 1757 | 6.48 | 3 | 0.73 | 0.48 | 1.99 | 150 | 178 | 71 | 157 | 63 | 133 |
| 24 | 8 | 113 | 4464 | 0.54 | 1292 | 1340 | 5.21 | 34 | 0.53 | 0.47 | 1.58 | 150 | 137 | 63 | 142 | 56 | 106 |
| 25 | 8 | 125 | 3888 | 0.43 | 724 | 724 | 5.51 | 44 | 0.28 | 0.47 | 1.75 | 150 | 161 | 132 | 151 | 61 | 127 |
| 26 | 8 | 77 | 1728 | 0.63 | 688 | 688 | 2.60 | 32 | 0.55 | 0.43 | 1.08 | 150 | 183 | 170 | 160 | 58 | 145 |
| 27 | 8 | 150 | 5472 | 0.33 | 597 | 597 | 7.39 | 20 | 0.31 | 0.49 | 2.10 | 149 | 161 | 170 | 151 | 72 | 138 |
| 28 | 8 | 417 | 32112 | 0.36 | 4111 | 4166 | 36.87 | 27 | 0.18 | 0.53 | 5.83 | 148 | 136 | 341 | 139 | 60 | 111 |
| 29 | 1 | 121 | 2448 | 0.57 | 802 | 802 | 4.57 | 52 | 0.19 | 0.47 | 1.69 | 151 | 180 | 135 | 160 | 74 | 147 |
| 30 | 1 | 63 | 1152 | 0.60 | 414 | 414 | 1.86 | 14 | 0.40 | 0.41 | 0.88 | 150 | 105 | 99 | 119 | 63 | 101 |
| 31 | 1 | 116 | 6192 | 0.51 | 1608 | 1608 | 5.96 | 27 | 0.38 | 0.47 | 1.62 | 150 | 102 | 79 | 130 | 51 | 82 |
| 32 | 1 | 201 | 8352 | 0.36 | 1110 | 1182 | 11.39 | 35 | 0.24 | 0.50 | 2.81 | 148 | 157 | 159 | 149 | 72 | 129 |
| 33 | 1 | 133 | 4752 | 0.25 | 307 | 837 | 6.26 | 28 | 0.20 | 0.48 | 1.86 | 150 | 154 | 181 | 148 | 73 | 120 |
| 34 | 1 | 155 | 6048 | 0.39 | 919 | 919 | 7.89 | 61 | 0.22 | 0.49 | 2.17 | 149 | 155 | 160 | 148 | 63 | 123 |
| 35 | 4 | 210 | 11952 | 0.31 | 1118 | 1219 | 13.40 | 51 | 0.17 | 0.50 | 2.94 | 148 | 148 | 169 | 145 | 70 | 123 |
| 36 | 4 | 242 | 11376 | 0.31 | 1083 | 1083 | 15.19 | 64 | 0.13 | 0.51 | 3.38 | 148 | 181 | 225 | 159 | 74 | 152 |
| 37 | 6 | 133 | 5472 | 0.35 | 689 | 689 | 6.56 | 78 | 0.19 | 0.48 | 1.86 | 150 | 184 | 283 | 148 | 71 | 127 |
| 38 | 6 | 125 | 3888 | 0.39 | 588 | 588 | 5.51 | 77 | 0.15 | 0.47 | 1.75 | 151 | 145 | 201 | 145 | 69 | 125 |
| 39 | 6 | 130 | 3168 | 0.54 | 937 | 937 | 5.35 | 46 | 0.13 | 0.48 | 1.82 | 150 | 192 | 145 | 167 | 69 | 156 |
| 40 | 6 | 189 | 7632 | 0.37 | 1042 | 1042 | 10.39 | 35 | 0.18 | 0.50 | 2.64 | 148 | 161 | 169 | 152 | 74 | 144 |
| 41 | 1 | 167 | 13392 | 0.40 | 2143 | 2143 | 11.06 | 38 | 0.25 | 0.49 | 2.34 | 148 | 114 | 122 | 125 | 57 | 103 |
| 42 | 1 | 75 | 1728 | 0.30 | 159 | 418 | 2.53 | 15 | 0.53 | 0.43 | 1.05 | 151 | 79 | 80 | 106 | 57 | 78 |
| 43 | 1 | 68 | 720 | 0.43 | 132 | 132 | 1.72 | 52 | 0.32 | 0.42 | 0.95 | 150 | 126 | 100 | 134 | 75 | 113 |
| 44 | 1 | 152 | 4032 | 0.47 | 894 | 894 | 6.78 | 50 | 0.21 | 0.49 | 2.13 | 149 | 163 | 152 | 156 | 71 | 147 |
| 45 | 2 | 152 | 8352 | 0.32 | 846 | 1006 | 8.62 | 46 | 0.25 | 0.49 | 2.13 | 149 | 120 | 94 | 135 | 53 | 99 |
| 46 | 6 | 104 | 3024 | 0.39 | 460 | 460 | 4.21 | 54 | 0.32 | 0.46 | 1.45 | 151 | 157 | 186 | 150 | 61 | 124 |
| 47 | 6 | 135 | 4320 | 0.50 | 1060 | 1060 | 6.16 | 40 | 0.34 | 0.48 | 1.89 | 151 | 171 | 126 | 154 | 64 | 121 |
| 48 | 6 | 167 | 7200 | 0.42 | 1262 | 1680 | 9.01 | 31 | 0.20 | 0.49 | 2.34 | 148 | 144 | 125 | 143 | 70 | 116 |
| 49 | 5 | 109 | 4032 | 0.31 | 389 | 389 | 4.86 | 34 | 0.26 | 0.46 | 1.52 | 151 | 155 | 160 | 148 | 59 | 115 |
| 50 | 5 | 234 | 8352 | 0.32 | 859 | 859 | 13.27 | 46 | 0.22 | 0.51 | 3.27 | 148 | 160 | 265 | 148 | 65 | 126 |
| 51 | 5 | 128 | 3168 | 0.28 | 256 | 326 | 5.27 | 37 | 0.37 | 0.47 | 1.79 | 150 | 145 | 146 | 146 | 70 | 144 |
| 52 | 2 | 239 | 11952 | 0.24 | 713 | 1713 | 15.25 | 27 | 0.23 | 0.51 | 3.34 | 148 | 127 | 130 | 137 | 69 | 104 |
| 53 | 2 | 198 | 9072 | 0.28 | 728 | 728 | 11.53 | 12 | 0.29 | 0.50 | 2.77 | 148 | 152 | 226 | 146 | 75 | 132 |
| 54 | 2 | 135 | 6336 | 0.30 | 587 | 658 | 6.99 | 33 | 0.43 | 0.48 | 1.89 | 150 | 131 | 238 | 140 | 53 | 104 |
| 55 | 2 | 135 | 4752 | 0.27 | 355 | 689 | 6.35 | 10 | 0.42 | 0.48 | 1.89 | 150 | 150 | 220 | 147 | 55 | 109 |
| 56 | 2 | 85 | 1728 | 0.34 | 205 | 574 | 2.86 | 17 | 0.56 | 0.44 | 1.19 | 150 | 109 | 145 | 121 | 55 | 106 |
| 57 | 2 | 82 | 2736 | 0.30 | 248 | 575 | 3.22 | 39 | 0.52 | 0.44 | 1.15 | 150 | 100 | 157 | 122 | 51 | 96 |
| 58 | 2 | 162 | 9360 | 0.32 | 953 | 953 | 9.53 | 39 | 0.52 | 0.49 | 2.27 | 148 | 121 | 137 | 134 | 58 | 96 |
| 59 | 2 | 114 | 7632 | 0.33 | 845 | 845 | 6.27 | 46 | 0.10 | 0.47 | 1.59 | 150 | 108 | 208 | 127 | 66 | 101 |
| 60 | 5 | 121 | 6480 | 0.33 | 686 | 875 | 6.31 | 42 | 0.21 | 0.47 | 1.69 | 150 | 113 | 118 | 130 | 56 | 95 |
| 61 | 5 | 102 | 3600 | 0.42 | 647 | 647 | 4.38 | 30 | 0.30 | 0.46 | 1.43 | 150 | 121 | 109 | 127 | 57 | 107 |
| 62 | 5 | 142 | 4176 | 0.42 | 750 | 750 | 6.41 | 30 | 0.22 | 0.48 | 1.99 | 150 | 161 | 147 | 152 | 68 | 127 |
| 63 | 5 | 77 | 1008 | 0.53 | 288 | 288 | 2.17 | 42 | 0.26 | 0.43 | 1.08 | 150 | 102 | 101 | 106 | 69 | 101 |
| 64 | 5 | 109 | 6336 | 0.42 | 1092 | 1092 | 5.64 | 37 | 0.26 | 0.46 | 1.52 | 151 | 106 | 105 | 134 | 52 | 89 |
| 65 | 3 | 153 | 4464 | 0.49 | 1089 | 1208 | 7.05 | 5 | 0.47 | 0.49 | 2.14 | 149 | 174 | 111 | 155 | 58 | 118 |
| 66 | 5 | 184 | 21168 | 0.25 | 1353 | 2762 | 14.17 | 30 | 0.21 | 0.50 | 2.57 | 148 | 112 | 116 | 128 | 56 | 94 |
| 67 | 5 | 170 | 7632 | 0.32 | 791 | 832 | 9.35 | 65 | 0.26 | 0.49 | 2.38 | 148 | 164 | 193 | 158 | 70 | 156 |
