# Tennessee Valley: does the topography alone put the start of channels where they were mapped? (Addendum 46)

2026-12-31 11:30 PST. Branch v2.3-tiles. Partitioned model with nonlinear creep at field-based rates; one number, the channel threshold, fitted to the 1 m lidar; the 67 mapped heads read only after the fit was closed. Directive `reports/directives/2026-12-30_v2_addendum_46_ttv_fit_threshold_only.md`. This replaces the interim look of 08:00 PST (`20261231T0800PST_ttv_fit_threshold_only_interim.md`).

## 1. Summary

- **F-1 holds, with a caution.** The misfit is lowest where the model's channels begin at 15,300 m2 of drainage area (95 % interval 9,800 to 26,500; upper ÷ lower 2.71, limit 3). The best value is inside the ladder and its neighbors were all solved. But the minimum is where the model's mean elevation matches the lidar's; with the mean offset removed the misfit has no minimum (section 5.2).
- **F-2 fails high.** Fitted start area ÷ median area at the mapped heads is 2.47 (band 0.67 to 1.5). The whole 95 % interval is above the band (1.58 to 4.27). The misfit that drives it is on the hillslopes, as a broad elevation offset, not in the channels.
- **F-3 fails.** The 4 m grid gives 26,000 m2, 1.70 times the 1 m value (limit 1.25). S3 (k_s 3.95) gives 2.04 times the 4 m main case (limit 2). S1, S2 and S4 are within a factor of 2 (1.07, 0.59, 1.90).
- **F-4 holds.** The fitted area x slope^2 threshold is 1,023 m2, 1.02 times its median at the heads (1,006 m2). Its 95 % interval is 710 to 1,561 m2, and the misfit is nearly flat from 650 to 1,400 m2.
- **By the meanings fixed in the directive:** F-1 holds and F-2 fails high, so the model wants longer hillslopes than the real ones; and F-3 fails, so the fitted threshold reflects the chosen rates and grid as much as the landscape and must not be used as support. The fitted start is not nearer the valley start (1,728 m2) than the heads.
- No outcome here shows that a threshold beats competition. The model assumes a boundary and finds its best position.
- Not a blind test (section 2). Cost 159.1 core-hours on the ledger (162.8 by `sacct`); the directive's guard was 100 and Steve raised it three times (section 9.1).

## 2. State check, Part 0 and the check of 2.3

- v2.3-tiles was at `74bb367`, equal to origin, before this work, with the Addendum 45 report committed and no job running. `/etc/agents/AGENTS.md` and its topic files were read first.
- **Not a blind test** (directive 0.6). Before this work the planner and Steve knew the median area at the heads (about 6,120 m2 on the 12 m full-site blocks), the 876 m2 value, and the earlier fits of directive 0.2. None of them was used in Parts A or B. S_c 0.554 was measured away from the heads, but the heads were used to choose which ground to leave out.
- **Order kept.** `fit.json` was written at 11:14:34 PST on 31 December (job 57569974) and made read-only. `a46_heads.py`, the only a46 script that reads a head, refuses to run before that; it first ran seconds later in the same job.
- **One thing went wrong in Part C and was repaired.** That first run printed the head areas and then stopped on an error in my code: it looked for Addendum 42's valley-start distances in the wrong file. I changed only that lookup and ran Part C again (job 57582477). No threshold, misfit or fit value was changed after a head was read; `fit.json` is as written.
- **An interim report was written before the fit closed** (08:00 PST, by Steve's request), from the solves then done. It read no head. Two of its numbers moved when the last six solves finished: the best start area (16,600 to 15,300 m2) and the upper end of its interval (22,700 to 26,500 m2).
- **Check 2.3 passes.** The Addendum 37 control at 1 m and S_c 0.50 is reproduced to 4.1e-6 m root mean square (largest 1.5e-5 m; limit 0.01 m) over 3,145,269 cells.
- **Part 0** (section 9.2). With A_crit free and K and D fixed, Addendum 18 gave 199 to 2,829 m2 on the 9 Tennessee Valley tiles that had a D; TTV3 and TTV4 had none. Those were 1 km tiles with pinned edges, linear creep and each tile's own K and D.
- The `channels` and `channel_heads` layers of `md1989_fig3.gpkg` were not read.

## 3. Set-up as run

- Partitioned model, nonlinear creep in flux form, tangent clip, Addendum 23 domain at 1 m (3,145,269 cells; 2,012,633 in the study area), outlets held, other edges no-flux. U 65 m/Myr, k_s 4.859 (K 1.338e-5), m 0.33, n 1, D 0.004643 m2/yr, S_c 0.554. A_min 721 m2.
- Thresholds are applied to the lidar's 12 m blocks; the start area is the median 12 m block area at the uppermost channel cells left after the minimum area, inside the study area.
- The minimum area removes few cells near the best value (0.1 % at 15,000 m2) and many at the dense end (20.8 % at 1,000 m2).
- No two neighboring thresholds gave networks that differ by under 2 % of channel cells.

## 4. The fit

![Which threshold fits the topography best?](figures/a46/fig1_which_threshold_fits_the_topography_best.png)

**Figure 1.** What it shows: misfit against the drainage area where the model's channels begin, for nonlinear and linear creep, with the best values, the mapped heads and the valley start; A, all elevations; B, after removing each surface's 50 m mean.

**Table 1. Version 1 (area), 1 m, main case.** "(added)" marks thresholds added after the first pass. Misfit is the mean squared elevation difference; "second" is the same after removing each surface's 50 m Gaussian mean. Relief and gradient are divided by the lidar's (273.3 m; 0.373).

| Threshold (m2) | Start area (m2) | Starts | Removed by minimum area | Solve | Misfit (m2) | Second (m2) | Relief | Gradient | Linear creep: misfit (m2) | second (m2) | relief | gradient |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,296 | 481 | 20.8 % | failed (last S_c 2.40) | none | none | none | none | 714 | 39.8 | 0.88 | 1.34 |
| 1,500 | 1,728 | 288 | 7.3 % | failed (last S_c 2.96) | none | none | none | none | 711 | 42.4 | 0.96 | 1.36 |
| 2,200 | 2,592 | 174 | 2.9 % | failed (last S_c 1.31) | none | none | none | none | 767 | 51.1 | 1.07 | 1.44 |
| 3,200 | 3,744 | 121 | 1.1 % | accepted | 591.5 | 19.66 | 0.80 | 0.97 | 981 | 68.9 | 1.12 | 1.57 |
| 4,700 | 5,328 | 90 | 0.3 % | failed (last S_c 2.32) | none | none | none | none | 1,455 | 92.5 | 1.20 | 1.75 |
| 6,800 | 7,416 | 66 | 0.1 % | accepted | 547.1 | 16.02 | 0.81 | 0.99 | 2,594 | 133.1 | 1.34 | 1.96 |
| 10,000 | 11,088 | 48 | 0.0 % | accepted | 503.0 | 16.06 | 0.82 | 1.03 | 6,117 | 198.7 | 1.53 | 2.32 |
| 11,447 (added) | 12,240 | 46 | 0.1 % | accepted | 507.6 | 16.72 | 0.82 | 1.04 | 8,123 | 228.8 | 1.54 | 2.46 |
| 13,104 (added) | 13,896 | 42 | 0.2 % | accepted | 500.8 | 19.23 | 0.83 | 1.05 | 10,927 | 269.0 | 1.68 | 2.62 |
| **15,000** | **15,696** | 40 | 0.1 % | accepted | **488.9** | 19.45 | 0.84 | 1.07 | 15,606 | 313.9 | 1.88 | 2.82 |
| 17,043 (added) | 18,000 | 34 | 0.1 % | accepted | 514.9 | 20.20 | 0.85 | 1.09 | 21,690 | 363.0 | 2.03 | 3.05 |
| 19,363 (added) | 21,096 | 30 | 0.1 % | accepted | 540.9 | 19.32 | 0.87 | 1.11 | 28,643 | 411.7 | 2.15 | 3.27 |
| 22,000 | 23,760 | 26 | 0.1 % | accepted | 528.5 | 19.86 | 0.89 | 1.12 | 39,038 | 466.7 | 2.58 | 3.50 |
| 32,000 | 33,408 | 17 | 0.0 % | accepted | 647.2 | 20.56 | 0.90 | 1.15 | 78,142 | 616.1 | 3.19 | 4.07 |
| 47,000 | 49,104 | 10 | 0.2 % | accepted | 874.0 | 22.59 | 1.02 | 1.21 | 203,098 | 941.3 | 4.64 | 4.84 |
| 68,000 | 74,016 | 7 | 0.0 % | accepted | 1,119.8 | 23.78 | 1.09 | 1.24 | 332,183 | 1,200.0 | 5.41 | 5.45 |
| 100,000 | 109,008 | 5 | 0.0 % | accepted | 1,404.2 | 25.75 | 1.12 | 1.25 | 443,950 | 1,383.9 | 6.07 | 5.85 |

**Table 2. Best values at 1 m.**

| Version | Creep | Misfit | Best threshold (m2) | Best start area (m2) | 95 % interval, start area (m2) | Upper ÷ lower | Start areas within 5 % of the lowest misfit (m2) |
| --- | --- | --- | ---: | ---: | --- | ---: | --- |
| 1, area | nonlinear | main | 14,588 | **15,307** | 9,766 to 26,461 | 2.71 | 11,088 to 15,696 |
| 1, area | nonlinear | second | 8,161 | 8,970 | 5,405 to 11,296 | 2.09 | 7,416 to 12,240 |
| 1, area | linear | main | 1,253 | 1,521 | 1,296 to 1,956 | 1.51 | 1,296 to 1,728 |
| 1, area | linear | second | 1,000 (end of ladder) | 1,296 | none | none | 1,296 |
| 2, area x slope^2 | nonlinear | main | 1,023 | 6,831 | 3,891 to 10,792 | 2.77 | 3,312 to 10,080 |
| 2, area x slope^2 | nonlinear | second | 754 | 4,248 | 3,312 to 4,668 | 1.41 | 3,312 to 6,120 |
| 2, area x slope^2 | linear | main | 200 (end of ladder) | 1,440 | none | none | 1,440 |

Observations:

- **Version 1, nonlinear creep.** The lowest misfit is 488.9 m2 at a threshold of 15,000 m2 (a root mean square difference of 22 m on 273 m of relief). From 11,000 to 14,000 m2 of start area it is 501 to 508 m2; at 18,000 it is 515. In the 2,000 draws the lowest ladder value was 15,000 m2 in 1,098, 10,000 in 528 and 22,000 in 288.
- **The curve is not smooth above the minimum:** 514.9, 540.9, 528.5 at 18,000, 21,096 and 23,760 m2. The upper end of the interval (26,461 m2) comes from the draws that prefer 22,000.
- **Four thresholds have no nonlinear surface:** 1,000, 1,500, 2,200 and 4,700 m2 failed after four halved steps (last accepted S_c 1.31 to 2.96). They are not filled in. The best value is not next to any of them.
- **The second misfit prefers a smaller area,** 9,000 m2 (5,400 to 11,300). Its lowest ladder value (6,800 m2) is next to the failed solve at 4,700.
- **Relief and gradient.** At the best value the model's relief is 0.84 of the lidar's and its hillslope gradient 1.07 of it. Relief reaches the lidar's near 47,000 m2, where the gradient is 1.21.
- **Linear creep at field D (by-product, no reading).** Lowest where channels begin at about 1,500 m2 (misfit 711 m2, relief 0.96, gradient 1.36). The misfit then rises without limit as channels shorten.
- **Version 2.** Seven accepted thresholds from 650 to 1,400 m2 have misfits of 534 to 565 m2; six are within 5 % of the lowest (533.8 m2 at 1,081). Thresholds 200, 300 and 440 failed. The lowest misfit of version 2 is 9 % above the lowest of version 1 (533.8 against 488.9 m2). The full table is in section 9.4.

## 5. Sensitivities and what drives the minimum

### 5.1 Sensitivities (version 1, 4 m grid)

![Does the answer depend on the inputs?](figures/a46/fig2_does_the_answer_depend_on_the_inputs.png)

**Figure 2.** What it shows: best start area and 95 % interval for the main case at 1 m and 4 m and for S1 to S4, with the mapped heads and the valley start.

**Table 3. Best start area, nonlinear creep, main misfit.**

| Case | Change | A_min (m2) | Best start area (m2) | 95 % interval (m2) | Upper ÷ lower | ÷ 4 m main | ÷ heads' median | Failed thresholds |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Main, 1 m | none | 721 | 15,307 | 9,766 to 26,461 | 2.71 | 0.59 | 2.47 | 4 of 17 |
| Main, 4 m | grid | 721 | 25,954 | 13,854 to 29,660 | 2.14 | 1 | 4.19 | 3 of 17 |
| S1 | S_c 0.494 | 1,020 | 27,695 | 23,083 to 58,689 | 2.54 | 1.07 | 4.47 | 2 of 17 |
| S2 | S_c 0.640 | 465 | 15,214 | 6,751 to 26,651 | 3.95 | 0.59 | 2.46 | 4 of 17 |
| S3 | k_s 3.95 | 385 | 52,879 | 26,907 to 84,949 | 3.16 | 2.04 | 8.54 | 3 of 17 |
| S4 | D 0.0025, S_c 0.442 | 1,429 | 49,353 | 21,977 to 82,667 | 3.76 | 1.90 | 7.97 | 0 of 17 |

- **Grid.** The 4 m curve has two low points, 595 m2 at 15,000 and 562 m2 at 22,000 to 24,927. At 1 m the lower one is at 15,000 (489 against 529 at 22,000). The factor of 1.70 is which of the two wins.
- **S_c.** Across its 95 % interval the best start area changes by a factor of 1.8. S_c 0.494 had a steady solution on 15 of 17 networks, so S1 counts in F-3.
- **k_s and D.** A k_s 19 % lower, or the Addendum 45 pair D 0.0025 with S_c 0.442, moves the best start area to about 50,000 m2.
- Every case is above the heads' band. The second misfit is steadier: 4,600 to 5,600 m2 in the five 4 m cases.

### 5.2 Channels or hillslopes? (the directive's question when F-2 fails high)

The squared error of each accepted 1 m surface was split over three fixed sets of study-area cells: channel cells of the 15,000 m2 network ("trunk", 10,105 cells), channel cells of the 6,800 m2 network that are not in it ("between", 4,428), and all other cells ("hillslope", 1,998,100).

**Table 4. Mean error (model minus lidar) and the misfit with the mean removed.**

| Threshold (m2) | Start area (m2) | Misfit (m2) | Mean error, all cells (m) | Misfit less mean error squared (m2) | Mean error, trunk (m) | Mean error, between (m) | Share of the misfit on hillslope cells |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,200 | 3,744 | 591.5 | -3.19 | 581.3 | +3.72 | -2.41 | 99.5 % |
| 6,800 | 7,416 | 547.1 | -2.16 | 542.4 | +3.49 | -2.09 | 99.4 % |
| 10,000 | 11,088 | 503.0 | -0.50 | 502.7 | +3.57 | -0.84 | 99.4 % |
| 13,104 | 13,896 | 500.8 | +1.51 | 498.5 | +3.97 | +3.05 | 99.4 % |
| 15,000 | 15,696 | 488.9 | +2.60 | 482.2 | +3.96 | +5.05 | 99.4 % |
| 19,363 | 21,096 | 540.9 | +5.74 | 508.0 | +4.60 | +10.05 | 99.4 % |
| 22,000 | 23,760 | 528.5 | +7.12 | 477.8 | +5.14 | +11.91 | 99.4 % |
| 32,000 | 33,408 | 647.2 | +11.52 | 514.6 | +7.68 | +16.29 | 99.5 % |
| 47,000 | 49,104 | 874.0 | +19.83 | 480.8 | +14.16 | +23.80 | 99.5 % |
| 68,000 | 74,016 | 1,119.8 | +25.49 | 469.9 | +18.04 | +29.26 | 99.5 % |
| 100,000 | 109,008 | 1,404.2 | +30.07 | 500.1 | +22.21 | +34.50 | 99.4 % |

- **Hillslope cells carry over 99 % of the misfit at every threshold.** They are 99.3 % of the cells, and their mean squared error is about that of the whole. Channel cells cannot move the fit.
- **The minimum follows the mean elevation.** The model's surface is 3.2 m too low on average at 3,744 m2, level with the lidar near 11,000 to 12,000 m2, and 30 m too high at 109,008 m2. Shorter networks lift the whole surface.
- **With the mean removed the misfit has no minimum.** From 11,000 m2 up it stays between 470 and 515 m2; its lowest value is at 74,016 m2 (469.9). Below 11,000 m2 it rises to 581.
- The same holds for version 2 and for the 4 m grid (mean error crosses zero at start areas of about 8,000 and 21,000 m2; section 9.5).
- The trunk channels are 3.5 to 4 m too high near the best value, although k_s was measured on this lidar's channels.

## 6. Comparison with the mapped heads (Part C)

![Where do the fitted channels begin?](figures/a46/fig3_where_do_the_fitted_channels_begin.png)

**Figure 3.** What it shows: the network of the lowest-misfit threshold (15,000 m2), its 40 starts in the study area, and the 67 mapped heads on the lidar hillshade.

**Table 5. Mapped heads and valley starts on the 12 m full-site blocks** (largest-area block of the 3 x 3 around each point; 2,000 draws for the interval of the median).

| Where | n | Median area (m2) | Middle half (m2) | 95 % interval of the median (m2) |
| --- | ---: | ---: | --- | --- |
| Mapped heads | 67 | 6,192 | 3,888 to 11,448 | 4,320 to 8,208 |
| Valley start (median 58 m from the divide) | 67 of 67 paths | 1,728 | 1,296 to 2,448 | 1,584 to 2,160 |
| Mapped heads, area x slope^2, upstream maximum | 67 | 1,006 | 692 to 1,308 | 851 to 1,092 |
| Mapped heads, area x slope^2 of the block itself | 67 | 894 | 612 to 1,229 | 728 to 1,083 |

**Table 6. The fitted values beside them.**

| Fit | Fitted | ÷ heads' median | 95 % interval of the ratio | ÷ valley start |
| --- | ---: | ---: | --- | ---: |
| Version 1, main misfit, start area | 15,307 m2 | **2.47** | 1.58 to 4.27 | 8.9 |
| Version 1, second misfit, start area (report only) | 8,970 m2 | 1.45 | 0.87 to 1.82 | 5.2 |
| Version 1, linear creep, start area (no reading) | 1,521 m2 | 0.25 | 0.21 to 0.32 | 0.88 |
| Version 2, threshold against area x slope^2 at the heads | 1,023 m2 | **1.02** | 0.71 to 1.55 | none |
| Version 2, start area (report only) | 6,831 m2 | 1.10 | 0.63 to 1.74 | 4.0 |

- The median of 6,192 m2 is the 3 x 3 rule on the Addendum 21 blocks; the directive quoted about 6,120 m2. All 67 heads moved to a neighboring block under that rule.
- **Version 1 is above the heads, and not near the valley start.** In log terms the fitted start area is nearer the heads (2.47 times) than the valley start (8.9 times).
- **Version 2 lands on the heads' value,** 1.02 times the upstream-maximum median and 1.14 times the block value. The 876 m2 of earlier addenda is the block value on another lattice; against it the ratio is 1.17.
- **Linear creep lands near the valley start** (0.88 times), a by-product with no reading attached.

**Table 7. Placement at 50 m (report only),** scored as in Addendum 35.

| Head set | Starts | Mapped heads hit | Starts within 50 m of a head | F at 50 m |
| --- | ---: | ---: | ---: | ---: |
| Fitted, version 1 (threshold 15,000 m2) | 40 | 8 of 67 | 8 of 40 | 0.15 |
| Fitted, version 2 (threshold 1,081 m2) | 62 | 32 of 67 | 32 of 62 | 0.50 |
| Stored: real landscape | 98 | | | 0.40 |
| Stored: partitioned, nonlinear creep | 45 | | | 0.23 |
| Stored: partitioned, linear creep | 436 | | | 0.21 |
| Stored: mixed, linear creep | 320 | | | 0.11 |

## 7. Readings and expectations

| Reading | Result | Numbers | Planner expected |
| --- | --- | --- | --- |
| **F-1** The elevations pick out a threshold | **holds** | interval 9,766 to 26,461 m2, ratio 2.71 (limit 3); not at an end; neighbors solved | uncertain |
| **F-2** It matches the mapped heads | **fails, high** | 15,307 ÷ 6,192 = 2.47 (band 0.67 to 1.5) | uncertain; if it misses, high |
| **F-3** It does not depend on uncertain inputs | **fails** | 4 m ÷ 1 m = 1.70 (limit 1.25); S3 2.04 (limit 2); S1 1.07, S2 0.59, S4 1.90 | uncertain, S_c the likely cause |
| **F-4** The second version agrees | **holds** | 1,023 ÷ 1,006 = 1.02 (band 0.67 to 1.5) | follows F-2 |

- **F-2 missed high for the reason the planner gave:** at field rates the model's relief is below the lidar's (0.84 at the best value), and longer hillslopes raise it. Section 5.2 shows this is the mean elevation of the hillslopes.
- **F-3 failed, but not through S_c.** The grid and k_s caused it; both S_c cases are within a factor of 2.
- **F-4 did not follow F-2.** It holds while F-2 fails. Version 2's interval in start area (3,891 to 10,792 m2) contains the heads' median; version 1's does not.

What the directive allows the paper to say:

- **F-1 holds, F-2 fails high:** the model wants longer hillslopes than the real ones, and hillslope elevations, not channels, drive it.
- **F-3 fails:** the fitted threshold reflects the chosen rates as much as the landscape. Do not use it as support. This applies to version 2 as well: its sensitivities were not run (the directive asked for version 1 only), so F-4 has no test of its own against k_s, D, S_c or the grid.
- No outcome shows that a threshold beats competition.

## 8. Where it is weak

- **The fit is mostly a fit of mean elevation.** With the mean offset removed there is no minimum above 11,000 m2 (section 5.2). F-1 holds by its written rule, but the elevations fix the threshold only through a broad offset that k_s, D, S_c and the outlet elevations also control. This is why F-3 fails.
- **The dense end of the ladder is missing.** Nonlinear creep has no surface at 1,000 to 2,200 m2 and 4,700 m2 (version 1) and 200 to 440 m2 (version 2). The fit cannot be compared with networks that start below 3,300 m2, which is where the valley start lies.
- **F-4's agreement is weaker than 1.02 suggests.** The version 2 misfit is flat across 650 to 1,400 m2; its lowest misfit is 9 % above version 1's; and the heads' value was known to the planner and Steve beforehand, though not used. On the elevations alone, version 1 at 15,000 m2 fits better than version 2 at the heads' value.
- **The site is not in steady state.** The model is a steady surface at one uplift rate; a 22 m root mean square difference remains at the best value.
- **K comes from the lidar's own channels,** and the trunk channels are still 3.5 to 4 m too high at the best value. S3 shows the fit moves by a factor of 2 for a 19 % change in k_s.
- **Addendum 45's creep law does not follow the shape of the side slopes** (its fit with D free gave 10.8 m for D/U against 71.4 m held). S4 uses the pair it fitted together and moves the answer to 49,000 m2.
- **Flow paths and drainage areas come from the lidar,** on 12 m blocks, so the network is the real one cut at different points; the model never chooses where water goes.
- **Grazing has moved some heads,** and the heads' middle half spans a factor of 2.9 (3,888 to 11,448 m2).
- **The 4 m grid disagrees with the 1 m grid by 1.70,** so the sensitivities, all run at 4 m, are measured against a base that is itself off.
- **Cost.** 159 core-hours against a guard of 100 and a planner's guess of 40 to 60.

## 9. Appendix

### 9.1 Choices made, run ids, cost

Choices (all in the docstring of `a46_common.py`):

- **Values.** U, m, D and K are the repository's unrounded values (D 0.00464286, k_s 4.859088, K 1.33770e-5).
- **Networks.** The 12 m blocks are Addendum 21's full-site grid. A start block has the statistic at or above the threshold and no donor block that does. Its seed is the largest-area 1 m domain cell of the block. On 12 m blocks the Addendum 27 slope rule is one donor step; checked against Addendum 27's stored products (largest slope difference 9e-6).
- **4 m grid.** The 1 m seeds are mapped to the 4 m cell that holds them; the minimum area uses the 4 m grid's D8 area.
- **Solving.** Linear solve at S_c 1e12; first step 1.5 times the largest gradient, then 12 equal steps in log S_c; a failed step is retried at half the step up to 4 times; Newton cap 60. Accepted if converged, or flagged if the relative residual is at most 1e-5 and the mass-balance error at most 1e-4. Two 4 m solves are flagged (main at 2,200; S4 at 6,800); none at 1 m.
- **Misfit.** Main: all study-area cells of the domain, held and channel cells included. Second: each surface minus its own normalized Gaussian mean, sigma 50 m.
- **Gradient.** Median 2 m smoothed gradient on the Addendum 34b interior hillslope cells of the 876 m2 network, the same cells for every threshold.
- **Best value.** Parabola through the lowest misfit and its two neighbors in log threshold, kept between them; start area by linear interpolation in log. Squares of 200 m on the domain lattice (67 squares); 2,000 draws, seed 46.
- **Added thresholds.** Two on each side of the lowest first-pass misfit, at one third and two thirds of the way in log to its neighbors: version 1 at 1 m 11,447, 13,104, 17,043, 19,363; version 2 738, 837, 1,081, 1,230; each 4 m case around its own lowest value.
- **Part C.** Largest-area block of the 3 x 3 around each head. Valley start: the point on each Addendum 42 path at its stored distance V (real landscape, main case).
- **Added, not in the directive.** `a46_drivers.py` (section 5.2), run after Part C to answer the directive's "which misfit drives this". `a46_interim.py` and the interim report, by Steve's request. Legends of Figures 1 and 2 moved below the panels after Part C; no data changed.

Cost and the guard:

| When | Ledger (core-h) | What |
| --- | ---: | --- |
| Directive | guard 100 | planner's guess 40 to 60 |
| 30 Dec, in the session | guard 120 | Steve, after an estimate of about 120 with version 2 |
| 30 Dec, later | guard 150 | Steve, after a revised estimate of about 145 |
| 31 Dec 04:13 | 145.2 | six added thresholds stopped by the start guard (144); closing job refused to write `fit.json` |
| 31 Dec 07:40 | guard 170 | Steve: finish; my estimate 15 to 25 more |
| 31 Dec 11:14 | 159.1 | all solves done; `fit.json` written |

- `sacct` gives 162.8 core-hours over 113 jobs; it counts 20 cancelled jobs and 2 that ran out of time (version 2 at 4,400 and 6,500, finished by their resume jobs).
- The estimates were too low because a 1 m ladder took 2 to 5 core-hours per threshold, not the 2.8 of the Addendum 37 control, and version 2 was run in full.
- Run directory `20261230T230836Z_a46_ttv_fit_threshold`. Jobs: networks 57518282; check 57518479; version 1 first pass 57518466 to 57518478 and resumes 57530862 to 57530920; 4 m 57518542 to 57518551, 57528001, 57528002; version 2 57528252 to 57528281 and resumes 57530951 to 57530964; added thresholds 57530922 to 57530973 and 57569925 to 57569971; close 57569974; Part C 57582477; figures and section 5.2 57582799 (stopped on a wrong check of mine in `a46_drivers.py`), 57582915, and 57583002 for a taller Figure 1; interim 57569991, 57570064.

### 9.2 Part 0: the Addendum 18 tiles with A_crit free and K and D fixed

| Tile | Fixed D (m2/yr) | Fixed K | Fitted A_crit (m2) | 1 % interval (m2) | Misfit (m2) |
| --- | ---: | ---: | ---: | --- | ---: |
| TTV1 (both ends) | 0.00290 | 1.124e-05 | 630 | 597 to 799 | 633.5 |
| TTV2 (D at L_f = 11 m) | 0.00446 | 1.581e-05 | 644 | 585 to 793 | 186.6 |
| TTV2 (D at L_w) | 0.00471 | 1.581e-05 | 771 | 718 to 822 | 172.7 |
| TTV3 | none | | not run (no D for this tile) | | |
| TTV4 | none | | not run (no D for this tile) | | |
| TTV5 (D at L_f = 11 m) | 0.00250 | 2.176e-05 | 403 | 322 to 451 (5 pieces) | 764.1 |
| TTV5 (D at L_w) | 0.00270 | 2.176e-05 | 404 | 380 to 480 | 753.8 |
| TTV6 (both ends) | 0.00199 | 1.244e-05 | 351 | 319 to 390 | 981.2 |
| TTV7 (D at L_f = 11 m) | 0.00310 | 1.079e-05 | 677 | 599 to 758 | 752.8 |
| TTV7 (D at L_w) | 0.00331 | 1.079e-05 | 677 | 635 to 815 | 707.1 |
| TTV8 (D at L_f = 11 m) | 0.00398 | 1.150e-05 | 1,033 | 988 to 1,088 (2 pieces) | 443.7 |
| TTV8 (D at L_w) | 0.00448 | 1.150e-05 | 1,034 | 1,004 to 1,125 (2 pieces) | 397.8 |
| TTV9 (D at L_f = 11 m) | 0.00420 | 1.053e-05 | 1,419 | 1,280 to 1,542 | 595.7 |
| TTV9 (D at L_w) | 0.00625 | 1.053e-05 | 2,829 | 2,308 to 2,918 (4 pieces) | 480.3 |
| TTV11 (D at L_f = 11 m) | 0.00231 | 1.159e-05 | 447 | 420 to 483 (2 pieces) | 855.4 |
| TTV11 (D at L_w) | 0.00256 | 1.159e-05 | 617 | 537 to 677 | 806.3 |
| TTV15 (both ends) | 0.00151 | 1.372e-05 | 199 | 168 to 220 | 744.1 |

### 9.3 Version 1, 1 m

Tables 1 and 2 in section 4.

### 9.4 Version 2 (area x slope^2), 1 m, main case: S_c 0.554, k_s 4.859, K 1.3377e-05, D 0.004643, A_min 721 m2

| Threshold (m2) | Start area (m2) | Starts | Removed by minimum area | Solve | Misfit (m2) | Second misfit (m2) | Relief / lidar | Gradient / lidar | Linear creep: misfit (m2) | second (m2) | relief | gradient |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 1,440 | 389 | 19.2% | failed (last accepted S_c 1.755) | none | none | none | none | 775 | 51.8 | 1.06 | 1.41 |
| 300 | 1,728 | 271 | 10.6% | failed (last accepted S_c 1.667) | none | none | none | none | 951 | 64.1 | 1.17 | 1.49 |
| 440 | 2,160 | 176 | 4.5% | failed (last accepted S_c 1.222) | none | none | none | none | 1,211 | 76.4 | 1.23 | 1.60 |
| 650 | 3,312 | 115 | 1.8% | accepted | 545.9 | 15.41 | 0.83 | 0.99 | 2,023 | 103.0 | 1.34 | 1.80 |
| 738 (added) | 4,176 | 96 | 1.3% | accepted | 539.4 | 15.20 | 0.83 | 0.99 | 2,346 | 114.8 | 1.37 | 1.87 |
| 837 (added) | 4,608 | 85 | 1.0% | accepted | 537.5 | 15.30 | 0.83 | 1.00 | 3,172 | 131.2 | 1.44 | 1.98 |
| 950 | 6,120 | 76 | 0.5% | accepted | 536.2 | 15.77 | 0.84 | 1.01 | 4,273 | 152.8 | 1.52 | 2.11 |
| 1,081 (added) | 7,416 | 62 | 0.4% | accepted | 533.8 | 16.39 | 0.84 | 1.02 | 6,941 | 190.8 | 1.78 | 2.26 |
| 1,230 (added) | 9,144 | 56 | 0.3% | accepted | 565.2 | 17.30 | 0.84 | 1.04 | 10,175 | 218.5 | 1.93 | 2.44 |
| 1,400 | 10,080 | 51 | 0.2% | accepted | 540.1 | 17.05 | 0.85 | 1.05 | 16,553 | 279.8 | 2.24 | 2.69 |
| 2,000 | 12,600 | 36 | 0.3% | accepted | 705.5 | 20.35 | 0.88 | 1.09 | 32,902 | 389.1 | 2.51 | 3.21 |
| 3,000 | 21,168 | 23 | 0.0% | accepted | 845.0 | 20.90 | 0.92 | 1.14 | 74,578 | 550.5 | 3.30 | 3.89 |
| 4,400 | 29,016 | 18 | 0.5% | accepted | 1,326.3 | 24.02 | 1.13 | 1.19 | 240,315 | 910.8 | 6.06 | 5.00 |
| 6,500 | 29,808 | 13 | 1.3% | accepted | 1,747.0 | 23.53 | 1.25 | 1.21 | 423,787 | 1076.0 | 7.63 | 5.64 |

| Creep | Misfit | Lowest ladder threshold (m2) | Best threshold (m2) | Best start area (m2) | 95 % interval (m2) | Upper / lower | Thresholds within 5 % of the lowest (m2) | Their start areas (m2) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| nonlinear | main | 1,081 | 1,023 | 6,831 | 3,891 to 10,792 | 2.77 | 650 to 1,400 | 3,312 to 10,080 |
| nonlinear | second | 738 | 754 | 4,248 | 3,312 to 4,668 | 1.41 | 650 to 950 | 3,312 to 6,120 |
| linear | main | 200 | 200 | 1,440 | 1,440 to 1,440 | 1.00 | 200 to 200 | 1,440 to 1,440 |
| linear | second | 200 | 200 | 1,440 | 1,440 to 1,440 | 1.00 | 200 to 200 | 1,440 to 1,440 |

Neighboring networks that differ by under 2 % of channel cells: none.

### 9.5 Mean error for version 2 and the 4 m main case

| Group | Threshold (m2) | Start area (m2) | Misfit (m2) | Mean error (m) | Misfit less mean error squared (m2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| version 2, 1 m | 650 | 3,312 | 545.9 | -2.52 | 539.5 |
| version 2, 1 m | 738 | 4,176 | 539.4 | -2.42 | 533.5 |
| version 2, 1 m | 837 | 4,608 | 537.5 | -2.00 | 533.5 |
| version 2, 1 m | 950 | 6,120 | 536.2 | -1.50 | 534.0 |
| version 2, 1 m | 1,081 | 7,416 | 533.8 | -0.67 | 533.3 |
| version 2, 1 m | 1,230 | 9,144 | 565.2 | +0.51 | 564.9 |
| version 2, 1 m | 1,400 | 10,080 | 540.1 | +1.75 | 537.0 |
| version 2, 1 m | 2,000 | 12,600 | 705.5 | +5.71 | 672.8 |
| version 2, 1 m | 3,000 | 21,168 | 845.0 | +11.10 | 721.7 |
| version 2, 1 m | 4,400 | 29,016 | 1,326.3 | +19.55 | 944.3 |
| version 2, 1 m | 6,500 | 29,808 | 1,747.0 | +24.93 | 1,125.4 |
| version 1, 4 m | 2,200 | 2,592 | 798.5 | -10.12 | 696.0 |
| version 1, 4 m | 4,700 | 5,616 | 731.1 | -9.63 | 638.4 |
| version 1, 4 m | 6,800 | 7,632 | 700.0 | -8.73 | 623.7 |
| version 1, 4 m | 10,000 | 11,376 | 659.4 | -6.42 | 618.1 |
| version 1, 4 m | 15,000 | 15,984 | 595.4 | -3.13 | 585.6 |
| version 1, 4 m | 17,043 | 18,720 | 610.2 | -1.48 | 608.0 |
| version 1, 4 m | 19,363 | 21,312 | 602.1 | +0.21 | 602.1 |
| version 1, 4 m | 22,000 | 24,264 | 562.7 | +1.45 | 560.6 |
| version 1, 4 m | 24,927 | 27,648 | 562.1 | +3.11 | 552.5 |
| version 1, 4 m | 28,243 | 30,528 | 600.7 | +4.97 | 576.0 |
| version 1, 4 m | 32,000 | 33,552 | 639.9 | +6.30 | 600.3 |
| version 1, 4 m | 47,000 | 49,392 | 805.4 | +15.28 | 571.9 |
| version 1, 4 m | 68,000 | 73,224 | 1,004.5 | +21.45 | 544.5 |
| version 1, 4 m | 100,000 | 109,008 | 1,241.0 | +26.01 | 564.4 |

### 9.6 Version 1, 4 m, main case: S_c 0.554, k_s 4.859, K 1.3377e-05, D 0.004643, A_min 721 m2

| Threshold (m2) | Start area (m2) | Starts | Removed by minimum area | Solve | Misfit (m2) | Second misfit (m2) | Relief / lidar | Gradient / lidar | Linear creep: misfit (m2) | second (m2) | relief | gradient |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,440 | 448 | 31.4% | failed (last accepted S_c 2.149) | none | none | none | none | 747 | 35.8 | 0.88 | 1.29 |
| 1,500 | 2,016 | 301 | 14.9% | failed (last accepted S_c 1.359) | none | none | none | none | 728 | 40.2 | 0.91 | 1.33 |
| 2,200 | 2,592 | 190 | 7.0% | accepted, flagged | 798.5 | 17.92 | 0.75 | 0.95 | 761 | 53.4 | 1.02 | 1.43 |
| 3,200 | 3,888 | 127 | 4.9% | failed (last accepted S_c 0.964) | none | none | none | none | 895 | 70.8 | 1.07 | 1.58 |
| 4,700 | 5,616 | 94 | 2.6% | accepted | 731.1 | 14.52 | 0.76 | 0.97 | 1,259 | 97.2 | 1.17 | 1.75 |
| 6,800 | 7,632 | 74 | 1.8% | accepted | 700.0 | 15.68 | 0.77 | 0.99 | 2,232 | 139.8 | 1.33 | 1.97 |
| 10,000 | 11,376 | 51 | 1.9% | accepted | 659.4 | 17.39 | 0.78 | 1.03 | 5,709 | 211.6 | 1.50 | 2.33 |
| 15,000 | 15,984 | 41 | 1.5% | accepted | 595.4 | 18.88 | 0.81 | 1.07 | 15,161 | 331.1 | 1.83 | 2.83 |
| 17,043 (added) | 18,720 | 36 | 1.2% | accepted | 610.2 | 19.68 | 0.82 | 1.09 | 21,377 | 380.4 | 1.99 | 3.04 |
| 19,363 (added) | 21,312 | 31 | 0.6% | accepted | 602.1 | 20.41 | 0.84 | 1.11 | 28,243 | 437.0 | 2.10 | 3.26 |
| 22,000 | 24,264 | 28 | 0.2% | accepted | 562.7 | 21.06 | 0.86 | 1.12 | 37,791 | 492.6 | 2.50 | 3.48 |
| 24,927 (added) | 27,648 | 24 | 0.4% | accepted | 562.1 | 21.43 | 0.86 | 1.13 | 49,513 | 547.1 | 2.85 | 3.67 |
| 28,243 (added) | 30,528 | 22 | 1.5% | accepted | 600.7 | 21.91 | 0.86 | 1.14 | 66,155 | 611.9 | 3.14 | 3.88 |
| 32,000 | 33,552 | 18 | 0.2% | accepted | 639.9 | 21.78 | 0.86 | 1.15 | 78,835 | 656.8 | 3.15 | 4.05 |
| 47,000 | 49,392 | 11 | 0.5% | accepted | 805.4 | 22.84 | 1.00 | 1.21 | 200,730 | 960.0 | 4.66 | 4.86 |
| 68,000 | 73,224 | 8 | 1.7% | accepted | 1,004.5 | 24.74 | 1.06 | 1.24 | 330,081 | 1232.0 | 5.41 | 5.50 |
| 100,000 | 109,008 | 5 | 0.1% | accepted | 1,241.0 | 26.72 | 1.09 | 1.26 | 440,013 | 1401.6 | 6.08 | 5.90 |

| Creep | Misfit | Lowest ladder threshold (m2) | Best threshold (m2) | Best start area (m2) | 95 % interval (m2) | Upper / lower | Thresholds within 5 % of the lowest (m2) | Their start areas (m2) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| nonlinear | main | 24,927 | 23,464 | 25,954 | 13,854 to 29,660 | 2.14 | 22,000 to 24,927 | 24,264 to 27,648 |
| nonlinear | second | 4,700 | 4,484 | 5,354 | 4,065 to 6,015 | 1.48 | 4,700 to 4,700 | 5,616 to 5,616 |
| linear | main | 1,500 | 1,406 | 1,911 | 1,440 to 2,500 | 1.74 | 1,000 to 2,200 | 1,440 to 2,592 |
| linear | second | 1,000 | 1,000 | 1,440 | 1,440 to 1,440 | 1.00 | 1,000 to 1,000 | 1,440 to 1,440 |

Neighboring networks that differ by under 2 % of channel cells: none.

### 9.7 Version 1, 4 m, S1: S_c 0.494, k_s 4.859, K 1.3377e-05, D 0.004643, A_min 1020 m2

| Threshold (m2) | Start area (m2) | Starts | Removed by minimum area | Solve | Misfit (m2) | Second misfit (m2) | Relief / lidar | Gradient / lidar | Linear creep: misfit (m2) | second (m2) | relief | gradient |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,728 | 390 | 38.7% | failed (last accepted S_c 0.977) | none | none | none | none | 729 | 37.1 | 0.93 | 1.29 |
| 1,500 | 2,160 | 276 | 18.6% | failed (last accepted S_c 1.373) | none | none | none | none | 716 | 41.6 | 0.96 | 1.34 |
| 2,200 | 2,736 | 181 | 8.8% | accepted | 828.4 | 17.76 | 0.74 | 0.91 | 758 | 54.4 | 1.02 | 1.44 |
| 3,200 | 3,888 | 123 | 5.6% | accepted | 793.6 | 14.83 | 0.74 | 0.90 | 898 | 71.8 | 1.07 | 1.58 |
| 4,700 | 5,616 | 92 | 3.2% | accepted | 770.7 | 14.04 | 0.74 | 0.91 | 1,291 | 98.6 | 1.17 | 1.76 |
| 6,800 | 7,632 | 74 | 2.2% | accepted | 743.2 | 14.87 | 0.75 | 0.92 | 2,235 | 140.1 | 1.33 | 1.97 |
| 10,000 | 11,376 | 51 | 2.7% | accepted | 699.5 | 16.16 | 0.76 | 0.96 | 5,853 | 214.6 | 1.52 | 2.35 |
| 15,000 | 15,984 | 41 | 1.7% | accepted | 620.3 | 16.94 | 0.78 | 0.99 | 15,226 | 332.2 | 1.83 | 2.83 |
| 17,043 (added) | 18,720 | 36 | 1.7% | accepted | 619.9 | 17.76 | 0.79 | 1.01 | 22,036 | 385.3 | 2.01 | 3.06 |
| 19,363 (added) | 21,312 | 31 | 0.8% | accepted | 598.4 | 18.36 | 0.81 | 1.02 | 29,005 | 441.3 | 2.10 | 3.28 |
| 22,000 | 24,264 | 28 | 0.3% | accepted | 554.3 | 18.92 | 0.82 | 1.03 | 38,297 | 495.4 | 2.50 | 3.49 |
| 24,927 (added) | 27,504 | 24 | 0.4% | accepted | 538.3 | 19.32 | 0.82 | 1.04 | 49,675 | 548.0 | 2.85 | 3.67 |
| 28,243 (added) | 30,384 | 20 | 1.8% | accepted | 550.4 | 19.78 | 0.83 | 1.05 | 66,447 | 613.2 | 3.15 | 3.89 |
| 32,000 | 33,408 | 17 | 0.3% | accepted | 568.6 | 19.73 | 0.83 | 1.05 | 78,978 | 657.4 | 3.16 | 4.06 |
| 47,000 | 49,392 | 11 | 0.6% | accepted | 591.0 | 21.03 | 0.94 | 1.10 | 200,891 | 960.5 | 4.66 | 4.86 |
| 68,000 | 74,952 | 8 | 1.9% | accepted | 671.5 | 22.80 | 0.99 | 1.13 | 331,297 | 1235.7 | 5.41 | 5.51 |
| 100,000 | 109,008 | 5 | 0.1% | accepted | 804.7 | 24.57 | 1.02 | 1.14 | 440,013 | 1401.6 | 6.08 | 5.90 |

| Creep | Misfit | Lowest ladder threshold (m2) | Best threshold (m2) | Best start area (m2) | 95 % interval (m2) | Upper / lower | Thresholds within 5 % of the lowest (m2) | Their start areas (m2) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| nonlinear | main | 24,927 | 25,144 | 27,695 | 23,083 to 58,689 | 2.54 | 22,000 to 28,243 | 24,264 to 30,384 |
| nonlinear | second | 4,700 | 4,639 | 5,547 | 4,931 to 5,997 | 1.22 | 4,700 to 4,700 | 5,616 to 5,616 |
| linear | main | 1,500 | 1,343 | 2,033 | 1,728 to 2,593 | 1.50 | 1,000 to 1,500 | 1,728 to 2,160 |
| linear | second | 1,000 | 1,000 | 1,728 | 1,728 to 1,728 | 1.00 | 1,000 to 1,000 | 1,728 to 1,728 |

Neighboring networks that differ by under 2 % of channel cells: none.

### 9.8 Version 1, 4 m, S2: S_c 0.64, k_s 4.859, K 1.3377e-05, D 0.004643, A_min 465 m2

| Threshold (m2) | Start area (m2) | Starts | Removed by minimum area | Solve | Misfit (m2) | Second misfit (m2) | Relief / lidar | Gradient / lidar | Linear creep: misfit (m2) | second (m2) | relief | gradient |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,296 | 542 | 21.9% | failed (last accepted S_c 2.140) | none | none | none | none | 753 | 35.4 | 0.86 | 1.30 |
| 1,500 | 1,872 | 325 | 8.9% | failed (last accepted S_c 2.071) | none | none | none | none | 722 | 39.9 | 0.91 | 1.34 |
| 2,200 | 2,592 | 196 | 5.1% | accepted | 767.8 | 18.73 | 0.77 | 1.01 | 757 | 52.7 | 1.02 | 1.43 |
| 3,200 | 3,744 | 129 | 3.5% | failed (last accepted S_c 1.147) | none | none | none | none | 861 | 68.9 | 1.07 | 1.56 |
| 4,700 | 5,472 | 94 | 1.9% | failed (last accepted S_c 0.648) | none | none | none | none | 1,238 | 96.3 | 1.17 | 1.74 |
| 6,800 | 7,560 | 74 | 1.6% | accepted | 657.0 | 17.61 | 0.80 | 1.07 | 2,220 | 139.5 | 1.33 | 1.97 |
| 10,000 | 11,088 | 52 | 1.4% | accepted | 629.0 | 19.97 | 0.81 | 1.12 | 5,689 | 211.1 | 1.50 | 2.33 |
| 11,447 (added) | 12,384 | 50 | 0.9% | accepted | 622.3 | 20.64 | 0.81 | 1.14 | 7,491 | 238.3 | 1.53 | 2.46 |
| 13,104 (added) | 13,896 | 44 | 1.1% | accepted | 605.8 | 21.72 | 0.83 | 1.16 | 10,166 | 277.7 | 1.72 | 2.63 |
| 15,000 | 15,984 | 41 | 1.0% | accepted | 596.8 | 22.18 | 0.85 | 1.18 | 14,856 | 327.2 | 1.83 | 2.82 |
| 17,043 (added) | 18,504 | 36 | 0.9% | accepted | 644.3 | 23.19 | 0.86 | 1.20 | 21,008 | 377.4 | 1.98 | 3.03 |
| 19,363 (added) | 21,456 | 31 | 0.5% | accepted | 666.4 | 24.29 | 0.88 | 1.23 | 27,910 | 435.3 | 2.09 | 3.25 |
| 22,000 | 24,264 | 28 | 0.1% | accepted | 641.4 | 25.07 | 0.91 | 1.24 | 37,663 | 491.9 | 2.50 | 3.47 |
| 32,000 | 33,552 | 18 | 0.2% | accepted | 839.8 | 25.71 | 0.92 | 1.28 | 78,643 | 656.2 | 3.14 | 4.05 |
| 47,000 | 49,392 | 11 | 0.5% | accepted | 1,279.2 | 26.43 | 1.07 | 1.36 | 200,730 | 960.0 | 4.66 | 4.86 |
| 68,000 | 73,224 | 8 | 1.3% | accepted | 1,691.0 | 28.52 | 1.14 | 1.40 | 330,081 | 1231.1 | 5.41 | 5.50 |
| 100,000 | 109,008 | 5 | 0.1% | accepted | 2,107.1 | 30.76 | 1.18 | 1.42 | 440,013 | 1401.6 | 6.08 | 5.90 |

| Creep | Misfit | Lowest ladder threshold (m2) | Best threshold (m2) | Best start area (m2) | 95 % interval (m2) | Upper / lower | Thresholds within 5 % of the lowest (m2) | Their start areas (m2) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| nonlinear | main | 15,000 | 14,301 | 15,214 | 6,751 to 26,651 | 3.95 | 11,447 to 15,000 | 12,384 to 15,984 |
| nonlinear | second | 6,800 | 4,298 | 4,892 | 2,592 to 7,433 | 2.87 | 6,800 to 6,800 | 7,560 to 7,560 |
| linear | main | 1,500 | 1,466 | 1,833 | 1,296 to 2,565 | 1.98 | 1,000 to 2,200 | 1,296 to 2,592 |
| linear | second | 1,000 | 1,000 | 1,296 | 1,296 to 1,296 | 1.00 | 1,000 to 1,000 | 1,296 to 1,296 |

Neighboring networks that differ by under 2 % of channel cells: none.

### 9.9 Version 1, 4 m, S3: S_c 0.554, k_s 3.950, K 1.6456e-05, D 0.004643, A_min 385 m2

| Threshold (m2) | Start area (m2) | Starts | Removed by minimum area | Solve | Misfit (m2) | Second misfit (m2) | Relief / lidar | Gradient / lidar | Linear creep: misfit (m2) | second (m2) | relief | gradient |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,296 | 575 | 17.4% | failed (last accepted S_c 2.367) | none | none | none | none | 1,420 | 28.6 | 0.72 | 1.18 |
| 1,500 | 1,872 | 335 | 7.7% | failed (last accepted S_c 1.184) | none | none | none | none | 1,285 | 34.9 | 0.79 | 1.24 |
| 2,200 | 2,592 | 199 | 4.5% | accepted | 1,694.4 | 15.92 | 0.65 | 0.90 | 1,155 | 49.7 | 0.92 | 1.36 |
| 3,200 | 3,744 | 130 | 3.0% | failed (last accepted S_c 0.933) | none | none | none | none | 1,030 | 67.3 | 0.97 | 1.51 |
| 4,700 | 5,472 | 94 | 1.7% | accepted | 1,567.6 | 14.24 | 0.67 | 0.93 | 1,088 | 95.8 | 1.08 | 1.70 |
| 6,800 | 7,560 | 74 | 1.4% | accepted | 1,481.6 | 15.75 | 0.68 | 0.96 | 1,601 | 139.8 | 1.24 | 1.93 |
| 10,000 | 11,088 | 52 | 1.2% | accepted | 1,338.9 | 17.57 | 0.69 | 1.01 | 4,272 | 211.1 | 1.41 | 2.30 |
| 15,000 | 15,840 | 41 | 0.9% | accepted | 1,139.3 | 19.36 | 0.72 | 1.06 | 12,255 | 328.6 | 1.75 | 2.80 |
| 22,000 | 24,264 | 28 | 0.1% | accepted | 948.7 | 22.07 | 0.78 | 1.11 | 33,345 | 493.5 | 2.43 | 3.45 |
| 32,000 | 33,552 | 18 | 0.1% | accepted | 867.0 | 22.52 | 0.79 | 1.14 | 72,391 | 657.8 | 3.07 | 4.04 |
| 36,375 (added) | 37,944 | 14 | 0.1% | accepted | 823.0 | 22.17 | 0.86 | 1.16 | 102,987 | 751.6 | 3.33 | 4.32 |
| 41,347 (added) | 43,920 | 11 | 0.1% | accepted | 784.7 | 22.32 | 0.91 | 1.19 | 150,707 | 869.5 | 3.99 | 4.66 |
| 47,000 | 49,392 | 11 | 0.5% | accepted | 765.9 | 23.20 | 0.93 | 1.21 | 190,875 | 961.2 | 4.60 | 4.85 |
| 53,158 (added) | 54,432 | 9 | 0.3% | accepted | 759.9 | 23.82 | 0.96 | 1.23 | 228,024 | 1052.1 | 4.93 | 5.05 |
| 60,123 (added) | 63,936 | 9 | 0.2% | accepted | 783.3 | 24.26 | 0.97 | 1.23 | 279,281 | 1148.5 | 5.12 | 5.33 |
| 68,000 | 73,224 | 8 | 1.1% | accepted | 792.9 | 25.09 | 0.99 | 1.24 | 317,740 | 1232.9 | 5.34 | 5.49 |
| 100,000 | 109,008 | 5 | 0.1% | accepted | 918.7 | 27.27 | 1.02 | 1.26 | 425,834 | 1404.1 | 6.02 | 5.88 |

| Creep | Misfit | Lowest ladder threshold (m2) | Best threshold (m2) | Best start area (m2) | 95 % interval (m2) | Upper / lower | Thresholds within 5 % of the lowest (m2) | Their start areas (m2) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| nonlinear | main | 53,158 | 51,243 | 52,879 | 26,907 to 84,949 | 3.16 | 41,347 to 68,000 | 43,920 to 73,224 |
| nonlinear | second | 4,700 | 3,922 | 4,579 | 2,592 to 5,426 | 2.09 | 4,700 to 4,700 | 5,472 to 5,472 |
| linear | main | 3,200 | 3,446 | 4,028 | 3,269 to 4,904 | 1.50 | 3,200 to 3,200 | 3,744 to 3,744 |
| linear | second | 1,000 | 1,000 | 1,296 | 1,296 to 1,296 | 1.00 | 1,000 to 1,000 | 1,296 to 1,296 |

Neighboring networks that differ by under 2 % of channel cells: none.

### 9.10 Version 1, 4 m, S4: S_c 0.442, k_s 4.859, K 1.3377e-05, D 0.002500, A_min 1429 m2

| Threshold (m2) | Start area (m2) | Starts | Removed by minimum area | Solve | Misfit (m2) | Second misfit (m2) | Relief / lidar | Gradient / lidar | Linear creep: misfit (m2) | second (m2) | relief | gradient |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 2,160 | 308 | 46.6% | accepted | 840.7 | 20.78 | 0.75 | 0.96 | 1,334 | 156.7 | 1.28 | 2.08 |
| 1,500 | 2,304 | 239 | 24.4% | accepted | 836.0 | 19.30 | 0.75 | 0.96 | 1,514 | 179.5 | 1.30 | 2.20 |
| 2,200 | 2,808 | 172 | 11.5% | accepted | 819.9 | 17.98 | 0.75 | 0.96 | 2,236 | 245.0 | 1.43 | 2.41 |
| 3,200 | 3,816 | 120 | 7.2% | accepted | 790.7 | 15.45 | 0.75 | 0.96 | 3,779 | 337.3 | 1.53 | 2.74 |
| 4,700 | 5,760 | 90 | 3.9% | accepted | 771.5 | 14.75 | 0.76 | 0.96 | 6,472 | 449.3 | 1.74 | 3.08 |
| 6,800 | 7,632 | 71 | 2.7% | accepted, flagged | 750.6 | 15.57 | 0.76 | 0.97 | 12,135 | 620.2 | 2.04 | 3.52 |
| 10,000 | 11,376 | 51 | 2.9% | accepted | 714.3 | 16.80 | 0.76 | 0.99 | 29,220 | 912.4 | 2.43 | 4.24 |
| 15,000 | 15,984 | 41 | 2.0% | accepted | 642.3 | 17.51 | 0.78 | 1.01 | 69,639 | 1358.5 | 3.01 | 5.19 |
| 22,000 | 24,264 | 28 | 0.3% | accepted | 573.4 | 19.42 | 0.82 | 1.04 | 162,148 | 1948.6 | 4.31 | 6.39 |
| 32,000 | 33,696 | 17 | 0.4% | accepted | 566.0 | 20.13 | 0.82 | 1.05 | 322,082 | 2542.8 | 5.56 | 7.48 |
| 36,375 (added) | 37,872 | 13 | 0.3% | accepted | 557.4 | 20.00 | 0.86 | 1.06 | 441,661 | 2870.8 | 6.03 | 8.00 |
| 41,347 (added) | 43,920 | 11 | 0.1% | accepted | 541.3 | 20.34 | 0.91 | 1.07 | 625,528 | 3294.4 | 7.21 | 8.64 |
| 47,000 | 49,392 | 11 | 0.6% | accepted | 537.2 | 21.16 | 0.93 | 1.08 | 780,660 | 3624.0 | 8.34 | 8.99 |
| 53,158 (added) | 54,576 | 9 | 0.8% | accepted | 541.1 | 22.01 | 0.95 | 1.09 | 931,817 | 3972.0 | 8.98 | 9.41 |
| 60,123 (added) | 63,936 | 9 | 0.4% | accepted | 559.9 | 22.36 | 0.96 | 1.09 | 1,119,931 | 4305.8 | 9.33 | 9.90 |
| 68,000 | 73,296 | 8 | 2.1% | accepted | 563.1 | 22.88 | 0.97 | 1.09 | 1,264,776 | 4615.5 | 9.75 | 10.20 |
| 100,000 | 109,008 | 5 | 0.1% | accepted | 643.4 | 24.61 | 1.00 | 1.10 | 1,655,561 | 5185.6 | 11.00 | 10.90 |

| Creep | Misfit | Lowest ladder threshold (m2) | Best threshold (m2) | Best start area (m2) | 95 % interval (m2) | Upper / lower | Thresholds within 5 % of the lowest (m2) | Their start areas (m2) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| nonlinear | main | 47,000 | 46,959 | 49,353 | 21,977 to 82,667 | 3.76 | 36,375 to 68,000 | 37,872 to 73,296 |
| nonlinear | second | 4,700 | 4,596 | 5,623 | 4,890 to 6,087 | 1.24 | 3,200 to 4,700 | 3,816 to 5,760 |
| linear | main | 1,000 | 1,000 | 2,160 | 2,160 to 2,160 | 1.00 | 1,000 to 1,000 | 2,160 to 2,160 |
| linear | second | 1,000 | 1,000 | 2,160 | 2,160 to 2,160 | 1.00 | 1,000 to 1,000 | 2,160 to 2,160 |

Neighboring networks that differ by under 2 % of channel cells: none.

