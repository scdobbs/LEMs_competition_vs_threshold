# Tennessee Valley: does competition between creep and incision set where channels begin? (Addendum 42)

2026-12-28 18:00 PST. Branch v2.3-tiles. Part A: stored surfaces and two new linear solves at 4 m. Part B: the mixed model with nonlinear creep at 8, 4 and 2 m. **The 1 m run of Part B is still running** (section 4.3); C-4 below is read on the 2 m grid and will be read again when 1 m ends.

## 1. Summary

- **Outcome, by the meanings fixed in the directive: two limits.** C-2 holds and C-3 and C-4 fail. Competition is consistent with where valleys begin, and channels begin farther down, which needs something more. No threshold is measured here, so this does not prove one.
- **C-1 fails.** The mixed model's valley start is 110, 76 and 70 m from the divide at 2, 4 and 8 m (1.57 times, limit 1.25). It does grow with D (56, 76, 98 m).
- **C-2 holds, weakly.** Real landscape 58 m, mixed model (4 m) 76 m, ratio 0.76. Only the medians agree: hollow by hollow there is no relation (rank correlation -0.07), and C-2 fails under two of the four sensitivities.
- **C-3 fails.** Mixed model 76 m against the mapped heads' 152 m, ratio 0.50. It fails under every sensitivity.
- **C-4 fails** on the finest grid finished so far (2 m, S_c 0.50 reached): 78 m, ratio 0.51. Nonlinear creep does not move the valley start (68, 76, 78 m at 8, 4, 2 m).
- **C-5 fails, on the low side.** Median B over the last 50 m above the heads is 0.52 (band 0.8 to 1.25). Uplift plus creep supply is about twice the predicted incision. The directive fixed no meaning for B below 0.8.
- **C-6 fails.** B is 0.57 below the heads and 0.52 above; the difference (0.05) is far inside the middle half above (0.30 wide).
- Planner's expectations: C-1 "holds" not held; C-3 "fails" held; C-2, C-4, C-5 were uncertain; C-6 had none.

## 2. State check and the area check

- v2.3-tiles was at `2ff6169`, equal to origin, before this work. The paste a41-2 report (`20261228T1420PST_ttv_loop_passes.md`) is committed. No job was running.
- **Area check passes.** The median D8 area at the 67 mapped heads on the lidar's 12 m blocks is 6,048 m2 (middle half 3,744 to 10,368), a factor 1.22 from Montgomery and Dietrich's 7,400 m2 (limit 1.5).
- **Paths.** 67 of 67 are usable. Divide to head: median 152 m (115 to 186), the Addendum 40 value. Every path has its full 150 m below the head.
- The 3 x 3 block rule moves every head: the head block's center is a median 15 m (7 to 22) from the mapped point. This is the Addendum 40 rule, kept so that the paths are the same; it shows in Figure 3.
- l_c at field values is 33.9 m; 23.4 m at D = 0.0025 and 39.2 m at D = 0.0059, as in the directive.
- The stored 4 m mixed surface is reproduced exactly (0 m difference) by the solve used for the two other diffusivities.
- The `channels` and `channel_heads` layers of `md1989_fig3.gpkg` were not read.

## 3. Part A

### 3.1 Where each surface turns from convex to concave

![Where does each surface turn from convex to concave?](figures/a42/fig1_where_does_each_surface_turn.png)

**Figure 1.** What it shows: the distance from the divide to the valley start along the same 67 paths, one row per surface; heavy line the median, box the middle half. The gray band is the middle half of the mapped channel heads (line: median), the tan band is l_c for D from 0.0025 to 0.0059.

**Table 1. Valley start V.** Meters from the divide; median (middle half). A path with no V counts as farther than any distance. Mapped heads H: 152 (115 to 186).

| Surface | V, main case (sigma 8 m, 24 m) | paths with no V | V ÷ H | sigma 4 m | sigma 12 m | 12 m of path | 48 m of path |
|---|---|---|---|---|---|---|---|
| Real landscape (1 m lidar) | 58 (45 to 85) | 0 | 0.38 | 60 (40 to 89) | 60 (47 to 84) | 58 (43 to 84) | 58 (45 to 86) |
| Mixed model, 1 m | 164 (15 to 301) | 16 | 1.08 | 142 (26 to 210) | 176 (19 to none) | 140 (10 to 263) | 210 (25 to none) |
| Mixed model, 2 m | 110 (12 to 185) | 7 | 0.72 | 102 (11 to 156) | 120 (16 to 236) | 82 (9 to 159) | 114 (13 to 201) |
| Mixed model, 4 m | 76 (17 to 138) | 2 | 0.50 | 68 (16 to 127) | 94 (16 to 152) | 76 (17 to 138) | 88 (18 to 149) |
| Mixed model, 8 m | 70 (38 to 110) | 0 | 0.46 | 66 (29 to 102) | 76 (39 to 127) | 68 (35 to 109) | 72 (42 to 119) |
| Mixed model, 4 m, D = 0.0025 | 56 (16 to 99) | 0 | 0.37 | 52 (13 to 85) | 62 (18 to 118) | 54 (16 to 94) | 58 (20 to 108) |
| Mixed model, 4 m, D = 0.0059 | 98 (19 to 152) | 5 | 0.65 | 80 (18 to 142) | 102 (23 to 170) | 98 (18 to 147) | 102 (20 to 169) |
| Nonlinear split model (own network) | 112 (68 to 160) | 2 | 0.74 | 112 (67 to 167) | 114 (69 to 154) | 112 (65 to 160) | 118 (70 to 164) |
| Mixed model with nonlinear creep, 8 m | 68 (0 to 130) | 1 | 0.45 | 62 (0 to 137) | 70 (0 to 142) | 68 (0 to 128) | 68 (0 to 131) |
| Mixed model with nonlinear creep, 4 m | 76 (0 to 147) | 2 | 0.50 | 68 (0 to 138) | 78 (0 to 159) | 70 (0 to 138) | 76 (0 to 157) |
| Mixed model with nonlinear creep, 2 m | 78 (0 to 161) | 3 | 0.51 | 70 (0 to 150) | 80 (0 to 178) | 78 (0 to 161) | 78 (0 to 161) |
| Linear split model | none, by construction | | | | | | |

Observations.

- **Real landscape.** V is 58 m, and it does not move with the smoothing width, the length of path required, or the grid (58 m on the lidar of the 2, 4 and 8 m grids). Every path has a V.
- **Mixed model, grid.** V is 164, 110, 76 and 70 m at 1, 2, 4 and 8 m. On finer grids more paths have no V at all (16, 7, 2, 0). The middle half is wide on every grid (17 to 138 m at 4 m, against 45 to 85 m on the real landscape).
- **Mixed model, D.** At 4 m V grows with D: 56, 76 and 98 m for l_c of 23.4, 33.9 and 39.2 m. V is 2.4, 2.2 and 2.5 times l_c (Table 2).
- **Nonlinear split.** V is 112 m, between the real landscape's V and the mapped heads.
- **Linear split.** Reported as "none", as the directive says. Measured anyway as a check on the measure, the same procedure gives 100 m (75 to 139): smoothing at 8 m spreads the channel's notch upslope. So on a model surface a V within a few tens of meters above a channel can come from the channel itself. The real landscape's V is 73 m above the mapped heads, beyond that reach.

**Table 2. V against l_c, mixed model at 4 m.**

| D (m2/yr) | l_c (m) | V (m) | V ÷ l_c |
|---|---|---|---|
| 0.0025 | 23.4 | 56 (16 to 99) | 2.40 |
| 0.004643 | 33.9 | 76 (17 to 138) | 2.24 |
| 0.0059 | 39.2 | 98 (19 to 152) | 2.50 |

### 3.2 V against H on the real landscape, hollow by hollow

**Table 3.**

| Quantity | Median (middle half) | n |
|---|---|---|
| H, divide to mapped head (m) | 152 (115 to 186) | 67 |
| V (m) | 58 (45 to 85) | 67 |
| H - V (m) | 73 (58 to 121) | 67 |
| V ÷ H | 0.44 (0.28 to 0.55) | 67 |
| V above the head / at or below it | 65 / 2 | |

The valley start is above the mapped head in 65 of 67 hollows. The two exceptions are hollows 16 and 63.

### 3.3 Does the mixed model put V where the real landscape does? (added, not a reading)

C-2 compares medians. I added a hollow-by-hollow comparison because the per-hollow table showed wide scatter.

**Table 4 (added).**

| Surface | hollows with a V on both | rank correlation with the real V (p) | share of 67 hollows within 0.67 to 1.5 x the real V | hollows with V = 0 | median absolute difference (m) |
|---|---|---|---|---|---|
| Mixed model, 1 m | 51 | -0.22 (0.11) | 0.13 | 12 | 84 |
| Mixed model, 2 m | 60 | -0.14 (0.30) | 0.09 | 11 | 79 |
| Mixed model, 4 m | 65 | -0.07 (0.57) | 0.16 | 7 | 54 |
| Mixed model, 8 m | 67 | 0.17 (0.18) | 0.27 | 4 | 40 |
| Mixed model with nonlinear creep, 2 m | 64 | -0.27 (0.03) | 0.19 | 21 | 65 |
| Nonlinear split model | 65 | 0.22 (0.08) | 0.33 | 2 | 48 |
| Linear split model (measured anyway) | 67 | 0.47 (0.00005) | 0.49 | 0 | 30 |
| Lidar of the 8 m grid | 67 | 0.99 | 0.97 | 0 | 0 |

- No mixed surface has a V that follows the real one from hollow to hollow. At 4 m, 16 % of hollows are within the "matches" band and the median difference is 54 m, about the size of V itself.
- On the mixed model, 7 paths (4 m) start concave at the divide block (V = 0); with nonlinear creep, about 20 do.

### 3.4 The balance in the hollows

![Does creep balance incision in the hollows?](figures/a42/fig2_does_creep_balance_incision.png)

**Figure 2.** What it shows: on the real landscape, the predicted incision I/U and the uplift plus creep supply (U + C)/U along the 67 paths, against distance from the mapped head, in 12 m bins; lines are medians over paths, shading the middle halves.

**Table 5. The balance on the real landscape (12 m blocks).** Each path gives one median per window; median (middle half) over paths.

| Window | paths | I/U | C/U | B = I/(U + C) | nonlinear creep: C/U | B | paths |
|---|---|---|---|---|---|---|---|
| Between V and H | 63 | 1.05 (0.87 to 1.19) | 1.05 (0.68 to 1.86) | 0.48 (0.41 to 0.56) | 1.52 (0.80 to 2.85) | 0.32 (0.21 to 0.38) | 42 |
| Last 50 m above the head | 67 | 1.18 (0.95 to 1.39) | 1.06 (0.69 to 1.99) | 0.52 (0.42 to 0.72) | 1.71 (-0.01 to 3.02) | 0.33 (0.21 to 0.45) | 39 |
| At the mapped head | 66 | 1.34 (1.15 to 1.53) | 1.57 (0.85 to 2.38) | 0.54 (0.42 to 0.68) | 2.79 (1.32 to 5.53) | 0.29 (0.18 to 0.47) | 34 |
| First 50 m below the head | 67 | 1.55 (1.28 to 1.84) | 1.60 (0.99 to 2.40) | 0.57 (0.49 to 0.72) | 3.04 (1.41 to 5.44) | 0.34 (0.22 to 0.55) | 40 |

Observations.

- **Predicted incision exceeds uplift near the heads, as the directive noted.** I/U is 1.18 over the last 50 m above the heads and 1.34 at the head. (The directive's 1.8 used M&D's field slopes; the 12 m lidar slopes are gentler.)
- **The creep supply is larger than the excess.** Balance needs a Laplacian of 0.0025 per m above the heads (median); the lidar's is 0.0148 per m (0.0096 to 0.0279). So U + C is about 2.1 U against I of 1.2 U, and B is 0.52.
- **B is below 1 in almost every hollow.** Over the last 50 m above the heads, the middle half is 0.42 to 0.72. Between V and H it is 0.48 (0.41 to 0.56).
- **Nonlinear creep widens the gap.** Where the slope is under 0.45, B is 0.33. 34 % of the hollow blocks are left out as too steep, and 39 of 67 paths have a value.
- **Nothing changes at the head.** I/U and C/U both rise downslope, and B goes from 0.52 above to 0.57 below.
- 50 of 1,490 path blocks have U + C at or below 0 (convex ground near the divides) and have no B. Four paths have no block between V and H.

**Table 6. Size of the Laplacian along the paths (1/m x 1000).** Each path's mean over the 48 m above and below the mapped head; median (middle half).

| Surface | 48 m above the head | 48 m below the head |
|---|---|---|
| Real landscape | 14.1 (8.5 to 21.8) | 20.8 (12.8 to 26.3) |
| Mixed model, 1 m | -4.4 (-8.8 to 4.0) | -1.9 (-7.1 to 5.8) |
| Mixed model, 2 m | 0.5 (-6.2 to 7.9) | 2.4 (-4.6 to 12.9) |
| Mixed model, 4 m | 3.8 (-3.4 to 10.3) | 7.8 (1.5 to 14.1) |
| Mixed model, 8 m | 5.1 (0.2 to 10.0) | 9.6 (4.9 to 14.6) |
| Mixed model, 4 m, D = 0.0025 | 9.6 (1.0 to 19.8) | 16.6 (8.2 to 23.3) |
| Mixed model, 4 m, D = 0.0059 | 2.0 (-3.8 to 7.1) | 4.1 (-0.4 to 11.2) |
| Nonlinear split model | 1.7 (-3.8 to 14.2) | 19.5 (1.0 to 28.2) |
| Mixed model with nonlinear creep, 8 / 4 / 2 m | 0.3 / 0.2 / 0.2 | 0.5 / 0.4 / 0.3 |

- The real hollows are strongly concave above the heads (0.014 per m). The mixed model's are weakly concave at 8 and 4 m and not concave at 1 m, at the same smoothing.
- With nonlinear creep the mixed model is nearly planar along the paths (0.0002 per m). Its V is a sign test on a signal 50 times smaller than the lidar's.

### 3.5 The paths

![What do the paths look like?](figures/a42/fig3_what_do_the_paths_look_like.png)

**Figure 3.** What it shows: a 400 m window of the lidar hillshade with the divide-to-head paths (continued 150 m past the head), the valley start on the real landscape and on the mixed model (4 m), and the mapped channel heads.

- The paths run through 12 m block centers, so they are straight in pieces and sit up to about 20 m from the mapped points.
- Checked against the 1 m lidar: 93 % of the paths have a positive smoothed Laplacian 12 m above the head and 97 % 24 m below it, so the paths are in the hollows.

## 4. Part B: the mixed model with nonlinear creep

### 4.1 Solver check

At 8 m, with S_c = 1e12, Newton started from the lidar reproduces the stored linear mixed surface to 1.5e-11 m of 1,151 m relief, 1.3e-14 relative (limit 1e-8). Passed.

### 4.2 Results per grid

**Table 7.** Every continuation step on every grid was accepted on the first try, converged to the package tolerance; no step was halved.

| Grid (m) | S_c reached | Solver status | First rung | Solves (failed) | Newton iterations | Cells at the slope limit | V (m) | Relief (m); lidar; linear mixed | Hillslope gradient ÷ lidar (linear mixed) | Channel steepness ÷ expected (linear mixed) | Share of U x area leaving by incision | Core-hours |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 0.50 | converged | 4.34 | 13 (0) | 103 | 2.7 % | 68 (0 to 130) | 744; 271; 1,151 | 1.27 (2.21) | 2.44 (4.55) | 0.41 | 0.02 |
| 4 | 0.50 | converged | 12.1 | 13 (0) | 120 | 3.9 % | 76 (0 to 147) | 751; 272; 2,116 | 1.27 (3.65) | 2.45 (7.37) | 0.28 | 0.21 |
| 2 | 0.50 | converged | 109.5 | 13 (0) | 142 | 5.0 % | 78 (0 to 161) | 764; 273; 3,830 | 1.27 (5.90) | 2.60 (12.3) | 0.19 | 2.22 |
| 1 | running | | | | | | | | | | | |

Observations.

- **A steady surface exists at S_c 0.50 on all three grids.** The directive allowed that there might be none.
- **V does not move.** 68, 76 and 78 m, against 70, 76 and 110 m with linear creep. The hand estimate of 55 to 118 m brackets it; the mapped heads at 152 m are out of reach.
- **Nonlinear creep removes most of the grid dependence of the mixed model's shape.** Relief is 744 to 764 m on the three grids (linear creep: 1,151 to 3,830 m), the hillslope gradient is 1.27 times the lidar's on all three, and channel steepness is 2.4 to 2.6 times expected.
- **The surface is still far from the real one.** Relief is 2.8 times the lidar's.
- **Creep carries most of the mass.** At S_c 0.50, incision removes 41, 28 and 19 % of U x area at 8, 4 and 2 m; the rest leaves as creep into the held outlet cells. 3 to 5 % of cells are at the slope limit, and the share grows on finer grids.
- **The hollows are nearly planar** (Table 6), so V on these surfaces is weakly defined.

### 4.3 The 1 m run

The 2 m run took 2.2 core-hours, under the 10 that the directive sets, so the 1 m run was started (job 57352463). Printed estimate: 18 to 30 core-hours on one CPU, more if a step fails. The 60 core-hour guard stops it before a step that would pass it. This report will get the 1 m row and the C-4 reading at 1 m when it ends.

## 5. Readings and expectations

| Reading | Rule | Value | Result | Expected |
|---|---|---|---|---|
| C-1 | V on the linear mixed model within 25 % among 2, 4, 8 m, and grows with D | 110, 76, 70 m (1.57 x); 56, 76, 98 m with D | **fails** (grid clause; the D clause holds) | holds: not held |
| C-2 | V real ÷ V mixed (4 m) in 0.67 to 1.5 | 58 ÷ 76 = 0.76 | **holds** | uncertain |
| C-3 | V mixed (4 m) ÷ H in 0.67 to 1.5 | 76 ÷ 152 = 0.50 | **fails** | fails: held |
| C-4 | V nonlinear mixed ÷ H, finest grid at S_c 0.50 | 2 m: 78 ÷ 152 = 0.51 | **fails** (1 m pending) | uncertain |
| C-5 | median B over the last 50 m above the heads in 0.8 to 1.25 | 0.52 (0.42 to 0.72) | **fails**, below the band | uncertain |
| C-6 | B below differs from B above by more than the middle half above | 0.57 against 0.52; 0.05 against 0.30 | **fails** | none |

**Sensitivities.**

| Case | C-1: 2, 4, 8 m (spread); by D | C-2 ratio | C-3 ratio | C-4 ratio (2 m) |
|---|---|---|---|---|
| Main: sigma 8 m, 24 m | 110, 76, 70 (1.57); 56, 76, 98: fails | 0.76 holds | 0.50 fails | 0.51 fails |
| sigma 4 m | 102, 68, 66 (1.55); 52, 68, 80: fails | 0.88 holds | 0.45 fails | 0.46 fails |
| sigma 12 m | 120, 94, 76 (1.58); 62, 94, 102: fails | 0.64 fails | 0.62 fails | 0.53 fails |
| 12 m of path | 82, 76, 68 (1.21); 54, 76, 98: holds | 0.76 holds | 0.50 fails | 0.51 fails |
| 48 m of path | 114, 88, 72 (1.58); 58, 88, 102: fails | 0.66 fails | 0.58 fails | 0.51 fails |

C-5 and C-6 do not depend on these choices; they use windows around the mapped head.

**What the outcome means, as fixed in the directive.**

- C-2 holds, C-3 and C-4 fail: two limits. Competition sets where valleys begin, and channels need something more, consistent with a threshold.
- C-5 fails, but with B below 0.8, not above 1.25. Neither fixed meaning applies. The "above 1.25" meaning (evidence for a limit on incision) is not reached. What the numbers say is the reverse: where no channel exists, predicted incision is about half of uplift plus creep supply.
- In every case: this tests competition at field rates at one site. It does not prove a threshold, because no threshold is measured here.

**Interpretation (mine, separate from the observations).**

- The C-2 match is a match of two medians. The mixed model does not reproduce where each hollow turns concave, its V depends on the grid, and its hollows are much less concave than the real ones. I would not write "competition sets where valleys begin" on C-2 alone; "the competition length scale is of the right order for valley starts" is as far as these numbers go.
- B near 0.5 means that, at K0 and D from the field, the real hollows are more concave than a steady balance needs. Read at face value they are filling. Two of the directive's caveats bear on this: K0 is extrapolated from channels to hollows, and the site is not in steady state. M&D's Holocene infilling is in the same direction. I have not tested any of these.
- C-3 and C-4 failing by a factor of two under every sensitivity is the firm result: at field rates the convex-to-concave turn of the mixed model is at about half the distance to the mapped heads, with linear or nonlinear creep.

## 6. Where it is weak

- **V on the mixed model is not a stable number.** It changes with the grid, and at 1 m a quarter of the paths have none. The 4 m grid named in C-2 and C-3 gives the closest match to the real landscape; at 2 m the C-2 ratio would be 0.53 and at 1 m 0.35.
- **The paths are fixed from the lidar.** A model whose own divides are elsewhere can be concave at the path's start (V = 0 on 7 paths at 4 m, about 20 with nonlinear creep). The middle halves for the models are wide for this reason.
- **Smoothing reaches upslope from channels** (the linear split control, 100 m). This matters for model surfaces, less for the real landscape.
- **The 12 m blocks.** I, C and B are on 12 m blocks, and the path's head block is a median 15 m from the mapped point. The Laplacian above the heads on blocks (0.0148 per m) agrees with the 4 m smoothed value (0.0141), so the creep supply does not hang on the block size.
- **C-5 has no fixed meaning below 0.8.** The reading is reported as failed; what to claim is for you.
- **The nonlinear balance covers 39 of 67 paths,** because a third of hollow blocks are steeper than 0.45.
- **C-4 at 1 m is pending.** The three finished grids agree to within 10 m, so I do not expect it to change.
- The directive's caveats stand: K0 comes from channels and is applied upslope; ridges lower at about 35 m/Myr and basins at 65, so the site is not in steady state; Holocene infilling and grazing have moved some heads (M&D argue the positions are close to the long-term ones); routing is fixed from the lidar, so no model chooses where its valleys run; the Laplacian on lidar is noisy and the median matters, not single paths.

## 7. Appendices

### 7.1 Formulas as implemented

- **Laplacian.** Surface cut to the domain; Gaussian of sigma 8 m on its own grid, cells outside the domain carrying no weight; block means to 4 m (1 m: 4 x 4, 2 m: 2 x 2; a 4 m cell needs all its fine cells); the 8 m grid keeps its spacing. Laplacian = (4 x the four edge neighbors + the four corner neighbors - 20 x the center) / (6 h^2). Read along the path by bilinear interpolation every 2 m; a sample without a value counts as not positive (0.1 to 1.3 % of samples).
- **V.** The distance of the first sample with Laplacian > 0 whose next 24 m of path are all positive; "none" if there is none, including where fewer than 24 m of path remain.
- **I/U** = K0 A^m S / U; A the D8 area and S the M&D-style slope (10 m reach up the largest-area donor; S below 0 counts as 0) on the lidar's 12 m blocks (`a27_common.md_products`).
- **C/U** = D x (9-point Laplacian of the filled 12 m block-mean surface) / U.
- **Nonlinear C** = divergence of D grad z / (1 - (|grad z| / S_c)^2) from the block's four face fluxes; the gradient at a face is the difference across it and the mean of the two blocks' centered differences along it. A block is left out if any face gradient is 0.45 or more.
- **B** = I / (U + C); no value where U + C is at or below 0.
- **l_c** = (D / K0)^(1 / (2m + 1)).
- **Part B.** 0 = U + div(D grad z / (1 - (|grad z| / S_c)^2)) - K0 A^m (z - z_receiver) / dL on every cell that is not a held outlet; `a37_common.make_incision_system` with the plain coefficient on every cell; package flux-form operator, tangent clip, Newton, direct linear solver.

### 7.2 Per-hollow table

H, V, area and slope at the head block, I/U at the head, and B in three windows. "none" for B means no block in that window has a value.

| Hollow | H (m) | V real (m) | V mixed 4 m (m) | V mixed 1 m (m) | V nonlinear split (m) | Area at head (m2) | Slope at head | I/U at head | B last 50 m above | B first 50 m below | B between V and H |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 171 | 50 | 50 | 18 | 92 | 9648 | 0.31 | 1.33 | 0.65 | 0.73 | 0.53 |
| 2 | 212 | 84 | 64 | 0 | 80 | 13248 | 0.28 | 1.32 | 0.58 | 0.57 | 0.57 |
| 3 | 236 | 26 | 0 | 0 | 170 | 14400 | 0.28 | 1.36 | 0.53 | 0.66 | 0.48 |
| 4 | 65 | 48 | 18 | 0 | 88 | 1440 | 0.31 | 0.69 | 0.56 | 0.66 | 0.49 |
| 5 | 109 | 46 | 134 | 164 | 152 | 3312 | 0.44 | 1.31 | 0.35 | 0.54 | 0.35 |
| 6 | 294 | 190 | 18 | 8 | 148 | 16848 | 0.28 | 1.42 | 0.39 | 0.67 | 0.40 |
| 7 | 160 | 86 | 76 | none | 0 | 6912 | 0.28 | 1.06 | 0.47 | 0.31 | 0.43 |
| 8 | 193 | 44 | 20 | 108 | 146 | 6048 | 0.30 | 1.09 | 0.51 | 0.58 | 0.42 |
| 9 | 182 | 124 | 148 | 220 | 100 | 8208 | 0.42 | 1.68 | 0.43 | 0.47 | 0.43 |
| 10 | 251 | 102 | 122 | 262 | 112 | 19872 | 0.25 | 1.32 | 0.43 | 0.53 | 0.48 |
| 11 | 162 | 58 | 164 | none | 58 | 11088 | 0.29 | 1.28 | 0.78 | 0.52 | 0.49 |
| 12 | 179 | 58 | 164 | 290 | 58 | 12960 | 0.29 | 1.35 | 0.71 | 0.52 | 0.48 |
| 13 | 106 | 50 | 96 | none | 60 | 4176 | 0.43 | 1.40 | 0.44 | 0.59 | 0.44 |
| 14 | 172 | 82 | 104 | none | 90 | 2160 | 0.34 | 0.87 | 177.33 | 0.66 | 0.62 |
| 15 | 329 | 130 | 94 | 166 | 296 | 21024 | 0.28 | 1.52 | 0.93 | 1.32 | 0.75 |
| 16 | 295 | 312 | 132 | 206 | 280 | 3312 | 0.57 | 1.72 | 3.61 | 0.78 | none |
| 17 | 234 | 60 | 108 | 284 | 88 | 26352 | 0.24 | 1.42 | 0.52 | 0.38 | 0.45 |
| 18 | 179 | 106 | 114 | none | 102 | 11952 | 0.44 | 1.99 | 0.57 | 0.50 | 0.57 |
| 19 | 196 | 18 | 82 | 312 | 76 | 18576 | 0.39 | 2.07 | 0.63 | 0.50 | 0.53 |
| 20 | 94 | 26 | 80 | none | 158 | 3456 | 0.36 | 1.08 | 0.44 | 0.55 | 0.45 |
| 21 | 164 | 22 | 66 | 272 | 58 | 11520 | 0.42 | 1.91 | 0.85 | 0.46 | 0.74 |
| 22 | 135 | 74 | 14 | 74 | 46 | 4176 | 0.52 | 1.66 | 0.67 | 0.68 | 0.67 |
| 23 | 142 | 68 | 18 | 62 | 150 | 4320 | 0.64 | 2.08 | 0.85 | 0.94 | 0.85 |
| 24 | 113 | 48 | 16 | 170 | 162 | 4464 | 0.54 | 1.77 | 0.59 | 0.53 | 0.59 |
| 25 | 125 | 58 | 16 | 0 | 178 | 3888 | 0.43 | 1.36 | 0.40 | 0.57 | 0.40 |
| 26 | 77 | 52 | 80 | 140 | 114 | 1728 | 0.63 | 1.52 | 0.83 | 0.71 | 0.76 |
| 27 | 150 | 92 | 2 | 72 | 130 | 5472 | 0.33 | 1.16 | 0.42 | 0.50 | 0.42 |
| 28 | 417 | 56 | 190 | 246 | 146 | 32112 | 0.36 | 2.26 | 1.02 | 0.87 | 0.37 |
| 29 | 121 | 96 | 48 | 100 | none | 2448 | 0.57 | 1.55 | 0.75 | 0.57 | 0.36 |
| 30 | 63 | 54 | 12 | 124 | none | 1152 | 0.60 | 1.26 | 2.11 | 0.50 | none |
| 31 | 116 | 24 | 8 | none | 28 | 6192 | 0.51 | 1.87 | 0.34 | 0.37 | 0.32 |
| 32 | 201 | 62 | 8 | 2 | 204 | 8352 | 0.36 | 1.48 | 0.49 | 0.76 | 0.39 |
| 33 | 133 | 76 | 190 | 256 | 62 | 4752 | 0.25 | 0.85 | 0.37 | 0.43 | 0.43 |
| 34 | 155 | 64 | 34 | 40 | 238 | 6048 | 0.39 | 1.42 | 0.67 | 0.56 | 0.58 |
| 35 | 210 | 78 | 0 | 0 | 112 | 11952 | 0.31 | 1.39 | 0.60 | 0.49 | 0.56 |
| 36 | 242 | 126 | 40 | 0 | 154 | 11376 | 0.31 | 1.38 | 0.73 | 0.70 | 0.71 |
| 37 | 133 | 90 | 38 | 48 | 250 | 5472 | 0.35 | 1.25 | 0.86 | 0.71 | 0.75 |
| 38 | 125 | 88 | none | none | 38 | 3888 | 0.39 | 1.22 | 0.69 | 0.47 | 0.55 |
| 39 | 130 | 124 | none | 0 | 68 | 3168 | 0.54 | 1.60 | 2.87 | 0.64 | none |
| 40 | 189 | 128 | 0 | 0 | 236 | 7632 | 0.37 | 1.45 | 0.38 | 0.38 | 0.38 |
| 41 | 167 | 44 | 22 | 12 | 68 | 13392 | 0.40 | 1.89 | 0.38 | 0.51 | 0.41 |
| 42 | 75 | 38 | 50 | 52 | 38 | 1728 | 0.30 | 0.73 | 0.45 | 0.59 | 0.37 |
| 43 | 68 | 36 | 192 | none | 140 | 720 | 0.43 | 0.77 | 0.48 | 0.61 | 0.47 |
| 44 | 152 | 84 | 164 | none | 180 | 4032 | 0.47 | 1.50 | 0.90 | 0.59 | 0.75 |
| 45 | 152 | 36 | 142 | 264 | 82 | 8352 | 0.32 | 1.29 | 0.69 | 0.88 | 0.50 |
| 46 | 104 | 56 | 58 | 80 | 100 | 3024 | 0.39 | 1.13 | 0.40 | 0.46 | 0.40 |
| 47 | 135 | 72 | 0 | 0 | 146 | 4320 | 0.50 | 1.61 | 0.44 | 0.56 | 0.43 |
| 48 | 167 | 84 | 0 | 0 | 120 | 7200 | 0.42 | 1.62 | 0.39 | 0.86 | 0.52 |
| 49 | 109 | 48 | 168 | 176 | 148 | 4032 | 0.31 | 0.99 | 0.51 | 0.81 | 0.53 |
| 50 | 234 | 66 | 6 | 8 | 0 | 8352 | 0.32 | 1.30 | 0.81 | 0.79 | 0.73 |
| 51 | 128 | 60 | 116 | 130 | 130 | 3168 | 0.28 | 0.84 | 0.46 | 0.18 | 0.54 |
| 52 | 239 | 58 | 236 | 266 | 276 | 11952 | 0.24 | 1.11 | 0.90 | 1.50 | 0.69 |
| 53 | 198 | 110 | 152 | 204 | 164 | 9072 | 0.28 | 1.18 | 0.66 | 1.59 | 0.52 |
| 54 | 135 | 34 | 80 | none | 38 | 6336 | 0.30 | 1.13 | 0.38 | 0.88 | 0.38 |
| 55 | 135 | 34 | 98 | 210 | 204 | 4752 | 0.27 | 0.92 | 0.52 | 0.72 | 0.52 |
| 56 | 85 | 12 | 72 | 152 | 34 | 1728 | 0.34 | 0.83 | 0.42 | 0.85 | 0.51 |
| 57 | 82 | 24 | 90 | 164 | 28 | 2736 | 0.30 | 0.84 | 0.28 | 0.39 | 0.28 |
| 58 | 162 | 40 | 92 | none | 148 | 9360 | 0.32 | 1.34 | 0.37 | 0.68 | 0.34 |
| 59 | 114 | 46 | 148 | none | 68 | 7632 | 0.33 | 1.31 | 0.34 | 0.31 | 0.27 |
| 60 | 121 | 52 | 166 | none | 94 | 6480 | 0.33 | 1.21 | 0.41 | 0.38 | 0.61 |
| 61 | 102 | 46 | 148 | none | 118 | 3600 | 0.42 | 1.30 | 0.37 | 0.49 | 0.37 |
| 62 | 142 | 86 | 20 | 70 | 38 | 4176 | 0.42 | 1.37 | 0.50 | 0.49 | 0.50 |
| 63 | 77 | 88 | 10 | 2 | 12 | 1008 | 0.53 | 1.08 | 1.54 | 0.36 | none |
| 64 | 109 | 42 | 0 | 0 | 72 | 6336 | 0.42 | 1.54 | 0.32 | 0.95 | 0.34 |
| 65 | 153 | 26 | 14 | 18 | 168 | 4464 | 0.49 | 1.63 | 0.55 | 0.70 | 0.42 |
| 66 | 184 | 52 | 166 | none | 94 | 21168 | 0.25 | 1.39 | 0.33 | 0.40 | 0.41 |
| 67 | 170 | 76 | 0 | 0 | 248 | 7632 | 0.32 | 1.27 | 0.64 | 0.77 | 0.44 |

Hollow 14's B above the head (177) comes from one block where U + C is barely above 0; medians are not affected.

### 7.3 Run ids and files

- Run directory: `$GROUP_HOME/lemcvt_results/20261228T231908Z_a42_ttv_competition/` (`measure/measure.json`, `tables.md`, `per_hollow.md`, `arrays.npz`, `AD_dx4_D0.0025.npy`, `AD_dx4_D0.0059.npy`; `solve/NLAD_dx<d>.json`, `NLAD_dx<d>_last.npz`, `linear_check.json`, `estimate.json`; `pub/` PDFs and grayscale previews; `ledger/`).
- Scripts: `reports/v2/scripts/a42_common.py`, `a42_measure.py`, `a42_solve.py`, `a42_post.py`. Job scripts in `$SCRATCH/lemcvt_jobs/a42/`.
- Inputs read: Addendum 36 `fit/dx<d>_plain.npy`; scorecard `du71/NL71_it5.npy`, `LS71_it20.npy`; the Addendum 23 domain and Addendum 26 grids; the Addendum 35 block lattice; `data/ttv/` heads version 2.

### 7.4 Cost

| Job | What | State | Elapsed | CPUs | Core-seconds |
|---|---|---|---|---|---|
| 57342213 | Part A measures (first run) | completed | 0:00:41 | 2 | 82 |
| 57342219 | Linear check, 8 m and 4 m continuation | completed | 0:14:10 | 1 | 850 |
| 57343207 | Measures and figures with 8 and 4 m | completed | 0:01:08 | 2 | 136 |
| 57342808 | 2 m continuation | completed | 2:13:46 | 1 | 8,026 |
| 57342809 | Measures and figures with 2 m | completed | 0:01:12 | 2 | 144 |
| 57352463 | 1 m continuation | running | | 1 | |

Total so far 9,238 core-seconds = 2.6 core-hours by `sacct` (Part A about 0.1; guard 60). Estimates printed before the runs: Part A measures 0.5 core-hours (took 0.02); 8 m and 4 m 0.75 (took 0.24); 2 m 1.3 to 3.4, stated as about 3 (took 2.2). On a login node: the figure script twice (seconds each), while fixing the layout.

### 7.5 Every choice made

1. **Paths on the 12 m block grid.** Above the head, the longest upslope path of `a40c_measure.py`, traced block by block; below, the block grid's D8 receivers, cut at 150 m. The line through block centers is the path. The directive's "down the lidar's flow path" is read as the lidar's 12 m flow path, so that the path and the balance share one grid.
2. **Head block:** the Addendum 40 rule (largest-area block of the 3 x 3 around the mapped point).
3. **Sampling every 2 m;** usable = divide-to-head distance over 0 and at least 24 m of path below the head.
4. **Bringing fine surfaces to 4 m:** smooth first on the surface's own grid, then block means.
5. **Surfaces are cut to the domain before smoothing,** the lidar too, so that all surfaces are treated alike. The lidar has no data outside the domain in this box, so the uncut version is identical.
6. **"None" in a median** counts as farther than any distance. The median over only the paths with a V is in `tables.md` (mixed model: 74, 76, 72, 70 m at 1, 2, 4, 8 m).
7. **C-1 "differs by less than 25 %"**: largest ÷ smallest median below 1.25. "Grows with D": strictly increasing over the three values.
8. **C-6 "by more than the middle half"**: the difference of the two medians against the width (75th minus 25th percentile) of the paths' values above. The median below is also inside the middle half above.
9. **Windows:** "between V and H" is V ≤ s < H; "last 50 m above" is -50 ≤ s - H < 0; "first 50 m below" is 0 < s - H ≤ 50. One median per path per window, then the median over paths.
10. **C on the filled block surface,** the surface that A and S come from.
11. **Nonlinear creep left out** where any of the block's four face gradients is 0.45 or more (the directive: "where slope is below 0.45").
12. **Nonlinear split surface:** the scorecard's own-network pass 5 (`NL71_it5.npy`), as the directive's table names.
13. **Linear split:** reported as "none"; also measured as a check on the measure and labeled so.
14. **Added, not in the directive:** Table 4 (hollow by hollow), Table 6 (size of the Laplacian), V on the lidar of the coarse grids.
15. **Part B first rung** uses the largest gradient over all unknown cells of the linear surface at the solver's slope stencil (2.89, 8.04, 73.0 at 8, 4, 2 m). "Cells at the slope limit" are cells with slope over 0.99 S_c (the package's tangent clip), as in Addendum 37.
16. **Part B measures** as `a37_measure.py`: relief inside the study area; hillslope gradient on the scorecard's hillslope set after bilinear resampling to 1 m, divided by the same grid's lidar; channel steepness by `a36_common.steepness`.
17. **Cost guard:** a continuation step starts only if the ledger's total plus the cost of the job's previous step is under 60 core-hours.
18. **Figure 3 window:** the 400 m window, on a 50 m lattice of corners, with the most hollows that have both the mapped head and the real landscape's V inside (8).
19. **The 2 m job was submitted while the 4 m run was still on its ladder** (the 8 m run had finished and printed the estimate). The order 8, 4, 2 m is the order of starting.
