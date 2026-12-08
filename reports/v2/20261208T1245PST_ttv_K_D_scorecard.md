# Tennessee Valley: which model gets K, crest shape and slope right at once? (K and D scorecard, Addendum 34 follow-up 2)

Follows `reports/v2/20261208T1200PST_ttv_K_D_recovery.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. No solve, no package change.
Input: `$GROUP_HOME/lemcvt_results/20261208T192125Z_a34b_ttv_K_D_recovery/measures.json`. Run directory for the two added measurements: `$GROUP_HOME/lemcvt_results/20261208T203543Z_a34c_ttv_K_D_scorecard/`.

Names used here. **Crest sharpness**: the 11 m curvature of ridge crests, on the surface's own crests inside the M&D study area. **Hillslope gradient**: the gradient of the surface smoothed at 2 m, on interior hillslope cells inside the study area, valley floor excluded. **K₀**: the channel coefficient from the lidar's channel profiles. **Heimsath's D**: 0.0025 m²/yr, measured where ridgetops lower at 35 m/Myr, so D/U = 71 m.

## 1. Summary

1. **Only the nonlinear split model has K, crest sharpness and gradient all inside the field's own ranges**, at each of the three D values shown (0.0025, 0.004, 0.005). Its K is held at K₀ in these rows, not fitted; where it was fitted (Addendum 34, D 0.003) it was 0.93 × K₀.
2. **The crest band is too wide to choose between those three.** The lidar's own crest sharpness spans 0.21 to 2.00 × its median, so crest ratios of 1.73, 1.10 and 0.89 are all inside it. The band is drawn as measured.
3. **The AD model fails on K and crests** when fitted (K 8.6 × at 1 m, 2.3 × at 8 m; crests 4.2 and 2.8 ×). With Heimsath's D it has no crests to measure and slopes 10 × the lidar's.
4. **The linear split model cannot have both crests and slopes.** Fitted, its crests are 0.24 × as sharp as the lidar's. With Heimsath's D scaled to 65 m/Myr its crests match (1.02 ×) but its slopes are 2.0 × the lidar's.
5. **D/U.** The nonlinear model's crests match the lidar's at D/U = 69 m, against Heimsath's 71 m. That is D of about 0.0024 m²/yr if hillslopes lower at 35 m/Myr and about 0.0045 if they lower at 65 m/Myr; which rate is right is not settled.

## 2. Step 1: the a34b box, and the lidar's own spread

**How the a34b right-panel box was defined.** Its two sides were different kinds of interval.

- **Across (crest curvature):** the 68 % interval of the *median* crest curvature, from the segment bootstrap (2,000 resamples of the 311 ridge segments), over the lidar's 1,654 own crest cells inside the study area: 0.01317 to 0.01451 1/m around a median of 0.01378. As a ratio to the median that is 0.96 to 1.05. It is the uncertainty of the median, not the spread of the crests.
- **Up (gradient):** the 16th to 84th percentile of the 2 m smoothed gradient across the 1,890,131 hillslope cells (interior hillslope cells inside the study area, valley floor excluded): 0.232 to 0.565 around a median of 0.373. As a ratio that is 0.62 to 1.51. It is the spread of the cells, not the uncertainty of the median.

So the box was narrow across and tall up for a reason of definition, not of landscape.

**The lidar's own spread, 10th to 90th percentile divided by the median.**

| measure | over | n | median | 10th | 90th | 10th ÷ median | 90th ÷ median |
|---|---|---|---|---|---|---|---|
| Crest sharpness (1/m) | crest cells | 1,654 | 0.01378 | 0.00288 | 0.02752 | 0.21 | 2.00 |
| Crest sharpness (1/m), one value per ridge segment | segment medians | 311 | 0.00963 | 0.00184 | 0.02069 | 0.19 | 2.15 |
| Hillslope gradient | hillslope cells | 1,890,131 | 0.373 | 0.192 | 0.625 | 0.51 | 1.67 |

The scorecard uses the first and third rows. The crest spread is wider than 0.5 to 2 on its low side (0.21); it is drawn anyway and the caption says so. The spread from ridge segment to ridge segment (second row) is about the same width, so the width is not noise between neighbouring cells.

**The K band.** A stored uncertainty exists: Addendum 23's basin bootstrap of the channel steepness k_s (4.859; 68 % 4.702 to 5.010; 95 % 4.679 to 5.154). With K₀ = U / k_s that is K ÷ K₀ of 0.97 to 1.03 (68 %) and 0.94 to 1.04 (95 %). The scorecard uses the 95 % interval, not the 0.8 to 1.25 fallback. It does not include the uncertainty of U, and the bootstrap has only 4 basins.

## 3. Figure 1: the scorecard

![Figure 1. Which model gets K, crest shape and slope right at once?](figures/a34c/fig1_scorecard.png)

*How to read.* One row per model, labelled with its D and the D/U that implies at 65 m/Myr. Each row has three markers on one logarithmic axis, each the model's value divided by the field's, so 1 (the black line) is a match and a marker to the right is too high. Blue square: the channel coefficient K over K₀, the value read from the lidar's channel profiles. Red circle: crest sharpness, the curvature of the model's own ridge crests over the lidar's. Orange triangle: the median hillslope gradient on the model's own hillslopes over the lidar's. A filled marker means the parameter behind it was fitted (K for the square; D for the circle and the triangle); a hollow marker means it was held at the stated value. The shaded bar behind each marker is the field's own range for that ratio: for K, the 95 % interval of the channel-profile steepness k_s (basin bootstrap, Addendum 23); for crest sharpness and gradient, the lidar's 10th to 90th percentile divided by its median, over crest cells and over hillslope cells. A marker inside its bar is within the real landscape's own variation by that measure. An arrow at the edge is a value off the axis, with the value beside it.

*What it shows.* The field's own ranges: K 0.94 to 1.04; crest sharpness 0.21 to 2.00; hillslope gradient 0.51 to 1.67. Wider than 0.5 to 2, and drawn as measured: crest sharpness (0.21 to 2.00). By row: AD model, fitted at 1 m (D 0.00091, D/U 14 m): K 8.58, crest 4.21, gradient 0.69; AD model, fitted at 8 m (D 0.0014, D/U 22 m): K 2.26, crest 2.82, gradient 0.85; AD model, Heimsath's D (D 0.0025, D/U 38 m): K 1.00 (held), crest 4,471, gradient 10.1; Linear split model, fitted (D 0.02, D/U 304 m): K 0.89, crest 0.24, gradient 0.76; Linear split model, Heimsath's D scaled to 65 m/Myr (D 0.0046, D/U 71 m): K 1.00 (held), crest 1.02, gradient 2.01; Nonlinear split model (the Addendum 26 fit), D 0.0025 (D 0.0025, D/U 38 m): K 1.00 (held), crest 1.73, gradient 1.17; Nonlinear split model, D 0.004 (D 0.004, D/U 62 m): K 1.00 (held), crest 1.10, gradient 0.98; Nonlinear split model, D 0.005 (D 0.005, D/U 77 m): K 1.00 (held), crest 0.89, gradient 0.93. All three markers inside their bars: Nonlinear split model (the Addendum 26 fit), D 0.0025, Nonlinear split model, D 0.004, Nonlinear split model, D 0.005. The AD model with Heimsath's D has only 3 crest cells, so its crest value is not a measurement of a crest. Every row has all three ratios.

**Table 1. The ratios behind Figure 1.** "Held" means the parameter was set, not fitted. "Inside all three ranges" compares each ratio with the last row.

| model | D (m²/yr) | D/U at 65 m/Myr (m) | K ÷ K₀ | crest sharpness ÷ the lidar's | hillslope gradient ÷ the lidar's | inside all three ranges |
|---|---|---|---|---|---|---|
| AD model, fitted at 1 m | 0.0009081 | 14 | 8.58 (fitted) | 4.21 | 0.69 | no |
| AD model, fitted at 8 m | 0.001405 | 22 | 2.26 (fitted) | 2.82 | 0.85 | no |
| AD model, Heimsath's D | 0.0025 (held) | 38 | 1.00 (held) | 4,471 | 10.1 | no |
| Linear split model, fitted | 0.01976 | 304 | 0.89 (fitted) | 0.24 | 0.76 | no |
| Linear split model, Heimsath's D scaled to 65 m/Myr | 0.004643 (held) | 71 | 1.00 (held) | 1.02 | 2.01 | no |
| Nonlinear split model (the Addendum 26 fit), D 0.0025 | 0.0025 (held) | 38 | 1.00 (held) | 1.73 | 1.17 | yes |
| Nonlinear split model, D 0.004 | 0.004 (held) | 62 | 1.00 (held) | 1.10 | 0.98 | yes |
| Nonlinear split model, D 0.005 | 0.005 (held) | 77 | 1.00 (held) | 0.89 | 0.93 | yes |
| The field's own range | | | 0.94 to 1.04 | 0.21 to 2.00 | 0.51 to 1.67 | |

Notes on the rows.

- **Row 3, AD model with Heimsath's D:** in the measures file. Its surface has 3 crest cells, so 4,471 is not a crest measurement; the arrow is drawn because the directive asks for every ratio.
- **Row 5, linear split model with Heimsath's D scaled to 65 m/Myr:** not in the measures file, which has D = 0.0025 at 65 m/Myr (crests 1.89 ×, gradient 3.55 ×). I did not solve for it. Addendum 25's stored surface at 35 m/Myr, D = 0.0025 and K₀ = 35 / k_s is the same steady surface as D = 0.0046 at 65 m/Myr with K₀ = 65 / k_s, because the linear split model's steady state depends only on U/K and U/D; both equalities are asserted from the stored record. That surface was measured by the a34b method. Its crest curvature is 1.0001 × U/D, as it should be.
- **Rows 6 to 8, nonlinear split model:** K is held at K₀ in all three, so the K marker is hollow and sits on 1 by construction. S_c is 0.561 in row 6 and 0.50 in rows 7 and 8 (the 1 % rule).
- **Row 2, AD at 8 m:** measured after interpolation to 1 m; the same treatment moves the lidar's crest value by up to 13 % (the a34b report).

## 4. Figure 2: D/U

![Figure 2. Does the model's D/U match Heimsath's?](figures/a34c/fig2_D_over_U.png)

*How to read.* Each red point is one run of the nonlinear split model. Across: the run's D divided by the lowering rate it was run at, 65 m/Myr, in metres. Up: the curvature of the model's own ridge crests divided by the lidar's, on a logarithmic axis; on the black line the model's crests are as sharp as the real ones, above it they are too sharp. The green line is the D/U of Heimsath's field measurements, 0.0025 m²/yr with ridgetops lowering at 35 m/Myr. The black cross is where the red line meets 1.

*What it shows.* The model's crests match the lidar's at D/U = 69 m, between the runs at 62 m (ratio 1.10) and 77 m (0.89); Heimsath's value is 71 m, so the model's is 0.96 × Heimsath's. Hillslope shape fixes only D/U, not D. The same D/U gives D of about 0.0024 m²/yr if the hillslopes lower at 35 m/Myr and about 0.0045 m²/yr if they lower at 65 m/Myr; which rate is right is not settled. By run (D/U in m: ratio): 23: 2.68, 31: 2.07, 38: 1.70, 46: 1.44, 54: 1.25, 62: 1.10, 77: 0.89, 100: 0.69, 123: 0.57, 154: 0.46.

## 5. Figures checked

I rendered and looked at both figures. Figure 1: no labels overlap; every row has three ratios, two of them as arrows in row 3; redrawn once to take the repeated D out of the nonlinear rows' names. Figure 2: redrawn once to move the legend off the Heimsath line and the D/U label off the curve.

## 6. Choices made

- **Hollow markers:** the K marker is hollow when K was held; the crest and gradient markers are hollow when D was held, because D is the parameter behind both.
- **Lanes:** the three ratios of a row sit on three levels of the row, each over its own shaded bar, so that three bands of different width can share one axis without overlapping.
- **Crest spread over crest cells**, the cells the median is taken over; the per-segment version is in section 2.
- **Percentiles** computed on the lidar in a 2 CPU job; nothing else was recomputed.

## 7. Files and jobs

- Scripts: `reports/v2/scripts/a34c_measure.py` (the lidar's spread, row 5), `a34c_figs.py` (both figures, the table).
- Figures: `reports/v2/figures/a34c/fig1_scorecard.png`, `fig2_D_over_U.png`.
- Job 55192144 `a34c_measure` on `serc`, 2 CPUs, completed, 89 s of computation. The figures were drawn from the stored numbers in a few seconds on the login node.
- Nothing reads the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`.
