# Tennessee Valley: does each model recover the field K and D, measured on its own surface? (Addendum 34 follow-up)

Follow-up to `reports/v2/20261208T1000PST_ttv_free_D_transience.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. Stored surfaces only: no new solve, no package change.
Run directory: `$GROUP_HOME/lemcvt_results/20261208T192125Z_a34b_ttv_K_D_recovery/`.

Names used here. **Own crests**: the ridge crests found on the surface itself, not the lidar's crest pixels. **Crest curvature**: the 11 m curvature, median over the surface's own crest cells inside the M&D study area. **Hillslope gradient**: the median gradient of the surface smoothed at 2 m, over hillslope cells inside the study area. **K₀**: the channel coefficient read from the lidar's channel profiles, 1.338 × 10⁻⁵. **Heimsath's D**: 0.0025 m²/yr; scaled to the channel rate of 65 m/Myr it is 0.0046.

## 1. Observations

1. **K.** The two split models fit K close to K₀: 0.89 × (linear) and 0.93 × (nonlinear). The AD model fits 8.6 × K₀ on the 1 m grid, falling to 5.2, 3.4 and 2.3 × on the 2, 4 and 8 m grids; it does not reach 1 on any grid.
2. **The nonlinear model's crests match the lidar's at D = 0.0045 m²/yr.** The crest ratio falls steadily as D rises, from 2.68 at D = 0.0015 to 0.46 at 0.0100, and crosses 1 between 0.0040 (1.10) and 0.0050 (0.89). That D is D/U = 69 m at 65 m/Myr, or 0.0024 m²/yr at 35 m/Myr. It is 0.96 × Heimsath's D scaled to the channel rate (0.0046), and the same D/U as Heimsath's 0.0025 at the ridgetop rate to within 4 %.
3. **Crests and slopes come right together on the nonlinear model.** At D = 0.0040 and 0.0050 its hillslope gradient is 0.98 and 0.93 × the lidar's, with crests at 1.10 and 0.89 ×. The elevation misfit at those two values is within 1.2 % of the lowest on the ladder (Addendum 34).
4. **The fitted linear models miss in opposite directions.** The fitted linear split model's crests are 0.24 × as sharp as the lidar's (D = 0.020) and its slopes 0.76 ×. The fitted AD model's crests are 2.8 to 4.2 × too sharp (D = 0.0009 to 0.0014) and its slopes 0.69 to 0.85 ×.
5. **With Heimsath's D and nothing fitted, neither linear model has the real slopes.** The linear split model's crests are 1.89 × the lidar's and its slopes 3.5 ×. The AD model's surface has no usable crest set (3 crest cells) and slopes 10 × the lidar's.

## 2. Checks before any new row

All three reproductions were exact, so the method is the Addendum 27 part A method.

| check | expected | measured |
|---|---|---|
| Lidar's crest curvature on its own crests (1/m) | 0.013784936 | 0.013784936 |
| Ratio at the Addendum 26 fit (D 0.0025, S_c 0.561321) | 1.7263 | 1.7263 |
| Ratio at D 0.0030, S_c 0.52 (Addendum 34) | 1.4438 | 1.4438 |

Every surface in the directive's list was found; none is left out. The hillslope cell set has 1,893,004 cells, the same count as Addendum 34's.

## 3. The table

"÷ the lidar's" is the model's value divided by the lidar's by the same measure; 1 is a match. K "held" means the surface was made with K₀ and K was not fitted.

| surface | K ÷ K₀ | D (m²/yr) | crest curvature, own crests (1/m) | 68 % interval | ÷ the lidar's | hillslope gradient (median) | middle 68 % of cells | ÷ the lidar's | crest cells |
|---|---|---|---|---|---|---|---|---|---|
| Real landscape (lidar) |  |  | 0.01378 | 0.01317 to 0.01451 | 1.00 | 0.373 | 0.232 to 0.565 | 1.00 | 1,654 |
| AD model, fitted at 1 m | 8.58 (fitted) | 0.0009081 | 0.05807 | 0.05428 to 0.05931 | 4.21 | 0.258 | 0.216 to 0.335 | 0.69 | 2,409 |
| AD model, fitted at 2 m | 5.18 (fitted) | 0.001012 | 0.05034 | 0.04886 to 0.05136 | 3.65 | 0.273 | 0.224 to 0.349 | 0.73 | 2,183 |
| AD model, fitted at 4 m | 3.36 (fitted) | 0.001257 | 0.03929 | 0.03843 to 0.04000 | 2.85 | 0.295 | 0.240 to 0.366 | 0.79 | 2,221 |
| AD model, fitted at 8 m | 2.26 (fitted) | 0.001405 | 0.03892 | 0.03811 to 0.03967 | 2.82 | 0.319 | 0.259 to 0.381 | 0.85 | 1,999 |
| AD model, Heimsath's D (K₀, nothing fitted) | 1 (held) | 0.0025 | 61.63 | none (too few crest cells) | 4,471 | 3.757 | 2.344 to 5.313 | 10.06 | 3 |
| Linear split model, fitted (K and D) | 0.893 (fitted) | 0.01976 | 0.00329 | 0.00329 to 0.00329 | 0.24 | 0.285 | 0.183 to 0.382 | 0.76 | 924 |
| Linear split model, Heimsath's D (K₀, nothing fitted) | 1 (held) | 0.0025 | 0.02600 | 0.02600 to 0.02600 | 1.89 | 1.324 | 0.684 to 2.301 | 3.55 | 772 |
| Nonlinear split model, the Addendum 26 fit (S_c 0.561321) | 1 (held) | 0.0025 | 0.02380 | 0.02133 to 0.02447 | 1.73 | 0.435 | 0.338 to 0.494 | 1.17 | 1,569 |
| Nonlinear split model, D 0.003, S_c,1% 0.52 | 1 (held) | 0.003 | 0.01990 | 0.01680 to 0.02047 | 1.44 | 0.399 | 0.311 to 0.454 | 1.07 | 1,611 |
| Nonlinear split model, D 0.0015, S_c,1% 0.54 | 1 (held) | 0.0015 | 0.03687 | 0.03036 to 0.03764 | 2.68 | 0.459 | 0.373 to 0.501 | 1.23 | 1,781 |
| Nonlinear split model, D 0.002, S_c,1% 0.52 | 1 (held) | 0.002 | 0.02851 | 0.02562 to 0.02946 | 2.07 | 0.428 | 0.343 to 0.474 | 1.15 | 1,728 |
| Nonlinear split model, D 0.0025, S_c,1% 0.52 | 1 (held) | 0.0025 | 0.02350 | 0.02018 to 0.02414 | 1.70 | 0.413 | 0.326 to 0.464 | 1.11 | 1,662 |
| Nonlinear split model, D 0.0035, S_c,1% 0.5 | 1 (held) | 0.0035 | 0.01723 | 0.01606 to 0.01770 | 1.25 | 0.377 | 0.294 to 0.431 | 1.01 | 1,520 |
| Nonlinear split model, D 0.004, S_c,1% 0.5 | 1 (held) | 0.004 | 0.01521 | 0.01374 to 0.01560 | 1.10 | 0.367 | 0.283 to 0.423 | 0.98 | 1,439 |
| Nonlinear split model, D 0.005, S_c,1% 0.5 | 1 (held) | 0.005 | 0.01226 | 0.00972 to 0.01254 | 0.89 | 0.349 | 0.265 to 0.408 | 0.93 | 1,218 |
| Nonlinear split model, D 0.0065, S_c,1% 0.5 | 1 (held) | 0.0065 | 0.00953 | 0.00799 to 0.00968 | 0.69 | 0.327 | 0.244 to 0.388 | 0.88 | 1,137 |
| Nonlinear split model, D 0.008, S_c,1% 0.5 | 1 (held) | 0.008 | 0.00780 | 0.00615 to 0.00789 | 0.57 | 0.310 | 0.228 to 0.371 | 0.83 | 1,106 |
| Nonlinear split model, D 0.01, S_c,1% 0.5 | 1 (held) | 0.01 | 0.00627 | 0.00497 to 0.00637 | 0.46 | 0.291 | 0.210 to 0.352 | 0.78 | 1,035 |
| Nonlinear split model, K check (D 0.003, S_c 0.52, surface at K 0.95 K₀) | 0.934 (fitted) | 0.003 | 0.02001 | 0.01749 to 0.02056 | 1.45 | 0.402 | 0.316 to 0.455 | 1.08 | 1,484 |
| Control: the lidar averaged to 2 m and brought back to 1 m |  |  | 0.01550 | 0.01419 to 0.01619 | 1.12 | 0.374 | 0.233 to 0.564 | 1.00 | 1,037 |
| Control: the lidar averaged to 4 m and brought back to 1 m |  |  | 0.01371 | 0.01255 to 0.01456 | 0.99 | 0.372 | 0.233 to 0.558 | 1.00 | 957 |
| Control: the lidar averaged to 8 m and brought back to 1 m |  |  | 0.01559 | 0.01371 to 0.01694 | 1.13 | 0.369 | 0.233 to 0.546 | 0.99 | 1,068 |

## 4. The figure

**Figure 1. Does each model recover the field K and D?**

![Figure 1. Does each model recover the field K and D?](figures/a34b/fig1_K_D_recovery.png)

*How to read.* Every measure is taken on the surface's own crests and its own hillslopes, not at the lidar's crest pixels. Red: the nonlinear split model; blue: the linear split model; orange: the AD model; filled markers have the parameter fitted or stepped, open markers are single surfaces named in the legend. Left: the fitted channel coefficient K divided by K₀, the value read from the lidar's channel profiles; the black line is 1 and closer to it is better; the axis is logarithmic; the AD model is shown at each grid spacing it was fitted on, joined by a line. Middle: the curvature of the model's own ridge crests divided by the lidar's, against the surface's D; both axes are logarithmic; the black line is 1 (the model's crests are as sharp as the real ones), above it the model's crests are too sharp and below it too round; the red line joins the nonlinear model's surfaces as D is stepped, and the dashed red line is where it crosses 1; green and purple mark the two values the field D could take; the small labels on the AD points are grid spacings. Right: the median hillslope gradient (up) against the crest curvature (across, logarithmic) of each surface; the star is the real landscape and the grey box spans its 68 % intervals (across: the uncertainty of the crest median; up: the middle 68 % of hillslope cells); a surface inside the box has both the real crests and the real slopes.

*What it shows.* Left, fitted K ÷ K₀: Linear split model, fitted (K and D): 0.893; Nonlinear split model, K check (D 0.003, S_c 0.52, surface at K 0.95 K₀): 0.934; AD model, fitted at 1 m: 8.58; AD model, fitted at 2 m: 5.18 (5.53 against the K₀ of its own grid); AD model, fitted at 4 m: 3.36 (3.78 against the K₀ of its own grid); AD model, fitted at 8 m: 2.26 (2.63 against the K₀ of its own grid). Middle, crest ratio of the nonlinear model by D: 0.0015: 2.68, 0.002: 2.07, 0.0025: 1.70, 0.003: 1.44, 0.0035: 1.25, 0.004: 1.10, 0.005: 0.89, 0.0065: 0.69, 0.008: 0.57, 0.01: 0.46. The ratio crosses 1 between D = 0.004 (1.10) and 0.005 (0.89): the crests match at D = 0.0045 m²/yr, which is D/U = 69 m at 65 m/Myr and D = 0.0024 m²/yr at 35 m/Myr. Linear split model fitted (D 0.0198): 0.239. AD model fitted: 1 m (D 0.000908): 4.21, 2 m (D 0.00101): 3.65, 4 m (D 0.00126): 2.85, 8 m (D 0.0014): 2.82. Right: the lidar's crest curvature is 0.01378 1/m (68 % 0.01317 to 0.01451) and its median hillslope gradient 0.373 (68 % of cells between 0.232 and 0.565). Every surface's two values are in the report's table. Not drawn on the right because they fall outside its axes: Linear split model, Heimsath's D (K₀, nothing fitted) (crests 1.89 ×, gradient 3.55 × the lidar's); AD model, Heimsath's D (K₀, nothing fitted) (crests 4,471 ×, gradient 10.1 × the lidar's).

I rendered and looked at the figure. It was redrawn twice: for overlapping model names under the left panel and overlapping grid-spacing labels in the middle panel, and for a right-hand axis with one tick label.

## 5. Where this is weak

- **The AD rows on the 2, 4 and 8 m grids carry a resampling error.** Those surfaces were interpolated to the 1 m lattice before measuring. The lidar treated the same way gives crest ratios of 1.12, 0.99 and 1.13 (the control rows), so those AD crest ratios are good to about 13 %. The gradient is unaffected (within 1 %).
- **D_crest rests on two ladder values**, 0.0040 and 0.0050, with interpolation in log D between them. The 68 % intervals of the two crest curvatures are 0.01374 to 0.01560 and 0.00972 to 0.01254 1/m against the lidar's 0.01378; the interval at 0.0050 is wide on its low side.
- **The gradient box is wide.** Up the page it spans the middle 68 % of the lidar's hillslope cells (0.232 to 0.565), not the uncertainty of the median, which over 1.9 million cells would be too thin to draw. Every fitted surface's median lies inside it; the ratios in the table are the sharper comparison.
- **The nonlinear K value is a parabola vertex** (0.93); the stored surface nearest to it has K = 0.95 K₀ and that is the one measured.
- **S_c moves along the ladder** (0.54 to 0.50 by the 1 % rule), so the red line is not D alone.

## 6. Choices made

- **Hillslope gradient.** The old figure's vertical axis (Addendum 25 figure 1, Addendum 26 figure 3) is the median gradient of the surface smoothed with a 2 m Gaussian. I kept that measure and changed the cells to the directive's: interior hillslope cells inside the study area, valley floor excluded by the a29b rule. The old cells were the lidar's cells with drainage area under 1,000 m², more than 10 m from a lidar crest pixel; on those the lidar's median was 0.370; on the new cells it is 0.373.
- **The AD model's own hillslopes.** The AD model has no channel cells of its own, so it is measured on the same cells as the split models, whose network is the lidar's.
- **68 % intervals.** Crest curvature: the segment bootstrap of the median, as in Addendum 27. Gradient: the 16th to 84th percentile of the cells.
- **Linear split model, fitted**: Addendum 23's fit of K and D on the lidar's network, the network the nonlinear model uses. Addendum 23's second fitted split model (the area rule network) is not shown.
- **Heimsath's D surfaces**: Addendum 25's runs at U = 65 m/Myr, D = 0.0025, K₀.
- **AD K ÷ K₀** is against the 1 m K₀; against the K₀ of each grid the values are 5.5, 3.8 and 2.6 × at 2, 4 and 8 m (in the caption).
- **Right panel axes** cover crest ratios of 0.2 to 8 and gradient ratios up to 3; the two Heimsath's D surfaces fall outside and are named in the caption.
- All rules were written in `a34b_measure.py` and `a34b_fig.py` before the measurement job ran.

## 7. Files and jobs

- Scripts: `reports/v2/scripts/a34b_measure.py` (rules, measures), `a34b_fig.py` (figure, table).
- Run directory: `measures.json`, `post/table.md`, `post/captions.json`.
- Jobs on `serc`, no `--account`, 2 CPUs at most: 55186325 `a34b_measure` (completed, 2 CPUs, 18 min 29 s, 0.62 core-hours); 55186426 `a34b_fig` (failed after 27 s on a table formatting error for the surface with no crest interval; fixed, and the figure and table were then made in a few seconds on the login node from the measures file).
- Nothing reads the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`.
