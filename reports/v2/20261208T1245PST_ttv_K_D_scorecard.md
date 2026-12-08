# Tennessee Valley: which model gets K, crest shape and slope right at once? (K and D scorecard, Addendum 34 follow-up 2)

Follows `reports/v2/20261208T1200PST_ttv_K_D_recovery.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. No solve, no package change.
Input: `$GROUP_HOME/lemcvt_results/20261208T192125Z_a34b_ttv_K_D_recovery/measures.json`. Run directory for the added measurements: `$GROUP_HOME/lemcvt_results/20261208T203543Z_a34c_ttv_K_D_scorecard/`.

**Revised 8 December, 13:15 PST (paste a34c-2).** The scorecard's shaded bars are now the 68 % uncertainty of the field value, not the spread of cells; each model marker has its own 68 % interval; a ratio is a match when the two overlap. The first version's bars (the lidar's 10th to 90th percentile) are kept in the tables as context. Figure 2 is unchanged.

Names used here. **Crest sharpness**: the 11 m curvature of ridge crests, median over the surface's own crest cells inside the M&D study area. **Hillslope gradient**: the gradient of the surface smoothed at 2 m, median over interior hillslope cells inside the study area, valley floor excluded. **K₀**: the channel coefficient from the lidar's channel profiles. **Heimsath's D**: 0.0025 m²/yr, measured where ridgetops lower at 35 m/Myr, so D/U = 71 m. **Match**: the model's 68 % interval overlaps the field value's 68 % interval.

## 1. Summary

1. **One row matches on all three: the nonlinear split model at D = 0.004 m²/yr** (D/U 62 m). Crests 1.10 × the lidar's (68 % 1.00 to 1.13) against a field bar of 0.96 to 1.05; gradient 0.98 × (0.97 to 0.99) against 0.97 to 1.03. Its K is held at K₀, so the K match is by construction.
2. **Its neighbours on either side do not match.** At D = 0.0025 (the Addendum 26 fit) the crests are 1.73 × and the gradient 1.17 ×. At D = 0.005 the crests are 0.89 × (0.71 to 0.91) and the gradient 0.93 × (0.92 to 0.94), both just below their bars.
3. **The fitted AD model matches on nothing** (K 8.6 × at 1 m and 2.3 × at 8 m; crests 4.2 and 2.8 ×; gradient 0.69 and 0.85 ×). With Heimsath's D it has no crests to measure and slopes 10 × the lidar's.
4. **The linear split model cannot have both crests and slopes.** Fitted, it matches on nothing (K 0.89 ×, crests 0.24 ×, gradient 0.76 ×). With Heimsath's D scaled to 65 m/Myr its crests match (1.02 ×) and its slopes are 2.0 × the lidar's.
5. **The field values are known to about 3 to 5 %** by these intervals: K 0.97 to 1.03, crest sharpness 0.96 to 1.05, gradient 0.97 to 1.03. Those are uncertainties of a median; the landscape's own cell-to-cell spread is far wider (crest 0.21 to 2.00, gradient 0.51 to 1.67).
6. **D/U (Figure 2, unchanged).** The nonlinear model's crests match the lidar's at D/U = 69 m, against Heimsath's 71 m: D of about 0.0024 m²/yr if hillslopes lower at 35 m/Myr and about 0.0045 if they lower at 65 m/Myr; which rate is right is not settled.

## 2. The bars and the rule

**The shaded field bars, all at 68 %, each divided by the field value.**

| ratio | what the bar is | interval | as a ratio |
|---|---|---|---|
| K | basin bootstrap of the channel-profile steepness k_s (Addendum 23; 4 basins), with K₀ = U / k_s | k_s 4.702 to 5.010 around 4.859 | 0.97 to 1.03 |
| Crest sharpness | segment bootstrap of the lidar's median crest curvature (2,000 resamples of 311 ridge segments, 1,654 crest cells) | 0.01317 to 0.01451 around 0.01378 1/m | 0.96 to 1.05 |
| Hillslope gradient | block bootstrap of the lidar's median hillslope gradient | 0.3636 to 0.3835 around 0.3733 | 0.97 to 1.03 |

**The block.** A square of 150 m on the 1 m lattice, about one hillslope: the lidar's median ridge-to-channel length is 143 m (Addendum 34). The 1,893,004 hillslope cells fall in 114 blocks (median 21,390 cells per block, smallest 21, a full block 22,500). One resample draws 114 blocks with replacement and takes the median of the pooled cells; 2,000 resamples, the same draws for the lidar and for every model surface; the interval is the 16th to 84th percentile of the resampled medians. The block and the method were written in `a34c_boot.py` before the job ran.

**The model intervals.** Crest: each surface's own segment-bootstrap interval from the a34b measures file. Gradient: the same block bootstrap on each surface. Both are divided by the lidar's median. K: the stored fits carry no 68 % interval, so K markers have no line.

**The rule.** A ratio is a match when the model's interval overlaps the field bar; for K, when the value is inside the bar. The uncertainty of the lidar's median is in the bar and not also in the model's interval.

## 3. Figure 1: the scorecard

![Figure 1. Which model gets K, crest shape and slope right at once?](figures/a34c/fig1_scorecard.png)

*How to read.* One row per model, labelled with its D and the D/U that implies at 65 m/Myr. Each row has three markers on one logarithmic axis, each the model's value divided by the field's, so 1 (the black line) is a match and a marker to the right is too high. Blue square: the channel coefficient K over K₀, the value read from the lidar's channel profiles. Red circle: crest sharpness, the median curvature of the model's own ridge crests over the lidar's. Orange triangle: the median hillslope gradient on the model's own hillslopes over the lidar's. A filled marker means the parameter behind it was fitted (K for the square; D for the circle and the triangle); a hollow marker means it was held at the stated value. The shaded bar behind each marker is how well the field value itself is known, at 68 %: for K, the bootstrap over the channel basins of the profile steepness; for crest sharpness, the bootstrap over ridge segments of the lidar's median; for gradient, a bootstrap over 150 m square blocks of hillslope of the lidar's median. The line through a crest or gradient marker is the model's own 68 % interval by the same method; most are shorter than the marker is wide. K markers have no line because no interval was stored with the fits. A ratio counts as a match when the model's interval overlaps the shaded bar (for K, when the marker is inside it). An arrow at the edge is a value off the axis, with the value beside it.

*What it shows.* The shaded bars: K 0.97 to 1.03; crest sharpness 0.96 to 1.05; hillslope gradient 0.97 to 1.03. By row, with the model's 68 % interval in brackets: AD model, fitted at 1 m: K 8.58, crest 4.21 (3.94 to 4.30), gradient 0.69 (0.69 to 0.70); AD model, fitted at 8 m: K 2.26, crest 2.82 (2.76 to 2.88), gradient 0.85 (0.85 to 0.86); AD model, Heimsath's D: K 1.00 (held), crest 4,471, gradient 10.1 (9.66 to 10.5); Linear split model, fitted: K 0.89, crest 0.24 (0.24 to 0.24), gradient 0.76 (0.74 to 0.78); Linear split model, Heimsath's D scaled to 65 m/Myr: K 1.00 (held), crest 1.02 (1.02 to 1.02), gradient 2.01 (1.94 to 2.08); Nonlinear split model (the Addendum 26 fit), D 0.0025: K 1.00 (held), crest 1.73 (1.55 to 1.78), gradient 1.17 (1.16 to 1.17); Nonlinear split model, D 0.004: K 1.00 (held), crest 1.10 (1.00 to 1.13), gradient 0.98 (0.97 to 0.99); Nonlinear split model, D 0.005: K 1.00 (held), crest 0.89 (0.71 to 0.91), gradient 0.93 (0.92 to 0.94). All three ratios match: Nonlinear split model, D 0.004. Matches by row: AD model, fitted at 1 m: none; AD model, fitted at 8 m: none; AD model, Heimsath's D: K; Linear split model, fitted: none; Linear split model, Heimsath's D scaled to 65 m/Myr: K, crest; Nonlinear split model (the Addendum 26 fit), D 0.0025: K; Nonlinear split model, D 0.004: K, crest, gradient; Nonlinear split model, D 0.005: K. A K marker on 1 that is hollow matches by construction, because K was set to K₀. The AD model with Heimsath's D has only 3 crest cells, so its crest value is not a measurement of a crest and has no interval. Every row has all three ratios.

**Table 1. The ratios behind Figure 1,** with each model's 68 % interval in brackets. "Held" means the parameter was set, not fitted.

| model | D (m²/yr) | D/U at 65 m/Myr (m) | K ÷ K₀ | crest sharpness ÷ the lidar's (68 %) | hillslope gradient ÷ the lidar's (68 %) | matches on | all three match |
|---|---|---|---|---|---|---|---|
| AD model, fitted at 1 m | 0.0009081 | 14 | 8.58 (fitted) | 4.21 (3.94 to 4.30) | 0.69 (0.69 to 0.70) | none | no |
| AD model, fitted at 8 m | 0.001405 | 22 | 2.26 (fitted) | 2.82 (2.76 to 2.88) | 0.85 (0.85 to 0.86) | none | no |
| AD model, Heimsath's D | 0.0025 (held) | 38 | 1.00 (held) | 4,471 (no interval) | 10.1 (9.66 to 10.5) | K | no |
| Linear split model, fitted | 0.01976 | 304 | 0.89 (fitted) | 0.24 (0.24 to 0.24) | 0.76 (0.74 to 0.78) | none | no |
| Linear split model, Heimsath's D scaled to 65 m/Myr | 0.004643 (held) | 71 | 1.00 (held) | 1.02 (1.02 to 1.02) | 2.01 (1.94 to 2.08) | K, crest | no |
| Nonlinear split model (the Addendum 26 fit), D 0.0025 | 0.0025 (held) | 38 | 1.00 (held) | 1.73 (1.55 to 1.78) | 1.17 (1.16 to 1.17) | K | no |
| Nonlinear split model, D 0.004 | 0.004 (held) | 62 | 1.00 (held) | 1.10 (1.00 to 1.13) | 0.98 (0.97 to 0.99) | K, crest, gradient | yes |
| Nonlinear split model, D 0.005 | 0.005 (held) | 77 | 1.00 (held) | 0.89 (0.71 to 0.91) | 0.93 (0.92 to 0.94) | K | no |
| The field value's 68 % uncertainty (the shaded bars) | | | 0.97 to 1.03 | 0.96 to 1.05 | 0.97 to 1.03 | | |
| For context, not on the figure: the lidar's 10th to 90th percentile ÷ its median | | | | 0.21 to 2.00 | 0.51 to 1.67 | | |

Notes on the rows.

- **Row 3, AD model with Heimsath's D:** its surface has 3 crest cells, so 4,471 is not a crest measurement and has no interval; it is drawn as an arrow so that every row shows three ratios.
- **Row 5, linear split model with Heimsath's D scaled to 65 m/Myr:** not in the measures file, which has D = 0.0025 at 65 m/Myr (crests 1.89 ×, gradient 3.55 ×). I did not solve for it. Addendum 25's stored surface at 35 m/Myr, D = 0.0025 and K₀ = 35 / k_s is the same steady surface as D = 0.0046 at 65 m/Myr with K₀ = 65 / k_s, because the linear split model's steady state depends only on U/K and U/D; both equalities are asserted from the stored record. Its crest curvature is 1.0001 × U/D, as it should be.
- **Rows 6 to 8, nonlinear split model:** K is held at K₀, so the K marker is hollow and on 1 by construction. Where K was fitted (Addendum 34, at D = 0.003) it was 0.93 × K₀, which is outside the K bar. S_c is 0.561 in row 6 and 0.50 in rows 7 and 8 (the 1 % rule).
- **Row 2, AD at 8 m:** measured after interpolation to 1 m. The same treatment moves the lidar's crest value by up to 13 % (the a34b report); that error is not in the row's interval and does not change its verdict.

## 4. Figure 2: D/U (unchanged)

![Figure 2. Does the model's D/U match Heimsath's?](figures/a34c/fig2_D_over_U.png)

*How to read.* Each red point is one run of the nonlinear split model. Across: the run's D divided by the lowering rate it was run at, 65 m/Myr, in metres. Up: the curvature of the model's own ridge crests divided by the lidar's, on a logarithmic axis; on the black line the model's crests are as sharp as the real ones, above it they are too sharp. The green line is the D/U of Heimsath's field measurements, 0.0025 m²/yr with ridgetops lowering at 35 m/Myr. The black cross is where the red line meets 1.

*What it shows.* The model's crests match the lidar's at D/U = 69 m, between the runs at 62 m (ratio 1.10) and 77 m (0.89); Heimsath's value is 71 m, so the model's is 0.96 × Heimsath's. Hillslope shape fixes only D/U, not D. The same D/U gives D of about 0.0024 m²/yr if the hillslopes lower at 35 m/Myr and about 0.0045 m²/yr if they lower at 65 m/Myr; which rate is right is not settled. By run (D/U in m: ratio): 23: 2.68, 31: 2.07, 38: 1.70, 46: 1.44, 54: 1.25, 62: 1.10, 77: 0.89, 100: 0.69, 123: 0.57, 154: 0.46.

## 5. Context: the a34b box and the lidar's own spread

**How the a34b right-panel box was defined.** Its two sides were different kinds of interval. Across (crest curvature): the 68 % segment-bootstrap interval of the median, 0.96 to 1.05 × the median. Up (gradient): the 16th to 84th percentile across the 1,890,131 hillslope cells, 0.62 to 1.51 × the median, which is the spread of the cells and not the uncertainty of the median. So that box was narrow across and tall up by definition.

**The lidar's own spread, 10th to 90th percentile divided by the median.** Not drawn on the figure.

| measure | over | n | median | 10th | 90th | 10th ÷ median | 90th ÷ median |
|---|---|---|---|---|---|---|---|
| Crest sharpness (1/m) | crest cells | 1,654 | 0.01378 | 0.00288 | 0.02752 | 0.21 | 2.00 |
| Crest sharpness (1/m), one value per ridge segment | segment medians | 311 | 0.00963 | 0.00184 | 0.02069 | 0.19 | 2.15 |
| Hillslope gradient | hillslope cells | 1,890,131 | 0.373 | 0.192 | 0.625 | 0.51 | 1.67 |

## 6. Where this is weak

- **The one full match is narrow.** At D = 0.004 the crest interval reaches down to 1.00 and the bar up to 1.05; the gradient interval reaches up to 0.99 and the bar down to 0.97. The ladder has no value between 0.004 and 0.005, where Figure 2 puts the crest match (0.0045).
- **K is not tested on the nonlinear rows.** It was held. The one fitted value, 0.93 × K₀, is outside the 0.97 to 1.03 bar.
- **The K bar rests on 4 basins** and leaves out the uncertainty of U.
- **The intervals are sampling uncertainty only.** They do not include the choice of crest rule, window, smoothing scale or block size. Another block size would change the gradient bar.
- **The model crest intervals are lopsided** (for example 0.89 with 0.71 to 0.91): the nonlinear model's crests fall in 16 to 19 segments against the lidar's 311, so the bootstrap has few segments to draw from.

## 7. Figures checked

I rendered and looked at both figures. Figure 1 was redrawn once in this revision: interval end caps were crowding markers whose interval is shorter than the marker, so caps are drawn only on the longer intervals. No labels overlap; every row has three ratios, two of them as arrows in row 3. Figure 2 is as before.

## 8. Choices made

- **Hollow markers:** the K marker is hollow when K was held; the crest and gradient markers are hollow when D was held, because D is the parameter behind both.
- **Lanes:** the three ratios of a row sit on three levels of the row, each over its own bar.
- **K has no model interval,** so its rule is the value inside the bar.
- **The same bootstrap draws** are used for every surface, but the match rule is the plain overlap asked for, not a paired difference.

## 9. Files and jobs

- Scripts: `reports/v2/scripts/a34c_measure.py` (the lidar's spread, row 5), `a34c_boot.py` (the block bootstrap), `a34c_figs.py` (both figures, the table).
- Figures: `reports/v2/figures/a34c/fig1_scorecard.png`, `fig2_D_over_U.png`.
- Jobs on `serc`, 2 CPUs each, both completed: 55192144 `a34c_measure` (1 min 52 s), 55194267 `a34c_boot` (35 s). The figures were drawn from the stored numbers in a few seconds on the login node.
- Nothing reads the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`.
