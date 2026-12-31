# Tennessee Valley: does the topography alone put the start of channels where they were mapped? Interim look at the fit (Addendum 46)

2026-12-31 08:00 PST. Branch v2.3-tiles. **Interim, by Steve's request in the session of 31 December: the models that are done, while six stopped solves are finished.** Part B is not closed, `fit.json` is not written, and no mapped head has been read. Every number below can still change. Directive `reports/directives/2026-12-30_v2_addendum_46_ttv_fit_threshold_only.md`.

## 1. Summary

- **Where the work stands.** All first-pass thresholds are solved at 1 m (13 by area, 10 by area x slope^2) and all five 4 m cases are complete. Six thresholds added around the two minima at 1 m were stopped by the cost guard and were resubmitted at 07:40 PST today.
- **Main case, 1 m, nonlinear creep:** the misfit is lowest where channels begin at about **16,600 m2** (95 % interval 9,800 to 22,700; upper ÷ lower 2.33). The minimum is shallow: 489 m2 at the lowest point against 501 to 508 m2 from 11,000 to 14,000 m2.
- **F-1, as it stands, does not hold,** only because the lowest point is next to the two unfinished thresholds (17,043 and 19,363 m2). The interval ratio (2.33) is inside the limit of 3 and the best value is not at an end of the ladder. This reading waits for the two solves.
- **F-3, as it stands, fails,** and the unfinished solves are unlikely to change the grid part: the 4 m main case gives 26,000 m2, 1.56 times the 1 m value (limit 1.25). S3 (k_s 3.95) gives 52,900 m2, 2.04 times the 4 m main case (limit 2); S4 gives 1.90 times, S1 1.07, S2 0.59.
- **Area x slope^2 (version 2):** lowest at a threshold of about 1,030 m2, where channels begin at about 6,800 m2 of drainage area (interval 3,300 to 9,500). Four thresholds around it are not finished, and the three lowest thresholds failed.
- **Linear creep (by-product, no reading):** lowest where channels begin at about 1,500 m2. Its lowest misfit (711 m2) is higher than the nonlinear one (489 m2).
- **F-2 and F-4 are not read.** They need the heads, and the heads stay closed until `fit.json` is written.
- Cost so far 145.2 core-hours on the ledger (148.7 by `sacct`, which counts cancelled jobs).

## 2. State

- v2.3-tiles is at `74bb367`, equal to origin (the Addendum 45 report). `/etc/agents/AGENTS.md` and its Slurm file were read first.
- **Check 2.3 passes.** The Addendum 37 control at 1 m and S_c 0.50 is reproduced to 4.1e-6 m root mean square (largest 1.5e-5 m; limit 0.01 m) over 3,145,269 cells.
- **Part 0** is in section 8.2: with A_crit free and K and D fixed, the Addendum 18 tiles gave 199 to 2,829 m2 on 9 tiles with a D (TTV3 and TTV4 had none).
- **Why it stopped overnight.** The guard was 100 core-hours. Steve raised it in the session of 30 December to 120 and then 150 so that version 2 could run. At 145 core-hours on the ledger the guard stopped six added thresholds:

| Version | Threshold (m2) | State at the stop |
| --- | ---: | --- |
| 1, area | 17,043 | last accepted S_c 0.796; one step from 0.554 |
| 1, area | 19,363 | last accepted S_c 1.172; two steps from 0.554 |
| 2, area x slope^2 | 738, 837, 1,081, 1,230 | not started |

- The closing job (57530974, 04:13 PST) refused to write `fit.json` because of these six, so Part C did not run. No a46 script has read a head.
- **Today.** Steve: finish. The start guard is now 170 core-hours on the ledger (my estimate was 15 to 25 more). Jobs 57569925 to 57569971 resume the six solves; the closing job 57569974 follows them and writes `fit.json`, then Part C.
- **What "interim" means here.** `a46_interim.py` computes the fit exactly as the closing job will, from the surfaces measured so far, and writes `<run>/interim/fit_interim.json` (snapshot 07:46 PST). It adds no threshold and reads no head. The figures carry no head band and no valley start.

## 3. The fit at 1 m (main case)

![Which threshold fits the topography best?](figures/a46/interim_fig1_which_threshold_fits_the_topography_best.png)

**Figure 1 (interim).** What it shows: misfit against the drainage area where the model's channels begin, for nonlinear and linear creep; A, all elevations; B, after removing each surface's 50 m mean.

**Table 1. Best values at 1 m.** Start area is the median 12 m block area at the uppermost channel cells left after the minimum area.

| Version | Creep | Misfit | Best threshold (m2) | Best start area (m2) | 95 % interval (m2) | Upper ÷ lower | Lowest misfit (m2) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| 1, area | nonlinear | main | 15,793 | **16,596** | 9,766 to 22,748 | 2.33 | 488.9 |
| 1, area | nonlinear | second | 8,161 | 8,970 | 5,405 to 11,296 | 2.09 | 16.02 |
| 1, area | linear | main | 1,253 | 1,521 | 1,296 to 1,956 | 1.51 | 710.8 |
| 1, area | linear | second | 1,000 (end of ladder) | 1,296 | none | none | 39.8 |
| 2, area x slope^2 | nonlinear | main | 1,034 | 6,829 | 3,312 to 9,518 | 2.87 | 536.2 |
| 2, area x slope^2 | nonlinear | second | 650 (next to a failed solve) | 3,312 | 3,312 to 7,935 | 2.40 | 15.41 |
| 2, area x slope^2 | linear | main | 200 (end of ladder) | 1,440 | none | none | 774.6 |

Observations, version 1:

- **The nonlinear curve is nearly flat from 11,000 to 16,000 m2.** Misfits there are 503.0, 507.6, 500.8 and 488.9 m2. Above the two unfinished thresholds it rises: 528.5 at 23,760 m2 and 647.2 at 33,408 m2. Below, 547.1 at 7,416 m2 and 591.5 at 3,744 m2.
- **In the 2,000 draws** the lowest ladder value was 15,000 m2 in 1,110, 10,000 in 528, 22,000 in 293, and one of the two finished added values (11,447 and 13,104) in 62. No draw had its lowest value at an end of the accepted ladder.
- **The second misfit prefers a smaller area:** 9,000 m2 (5,400 to 11,300). It compares ridges and valleys within 50 m and ignores broad offsets.
- **Nonlinear solves failed at 1,000, 1,500, 2,200 and 4,700 m2** (last accepted S_c 1.31 to 2.96). They have no nonlinear surface and are not filled in. The solve at 3,200 m2, between failures, was accepted.
- **Relief is low and gradient is close.** Near the best value the model's relief is 0.82 to 0.84 of the lidar's and the hillslope gradient 1.03 to 1.07 of it. Relief reaches the lidar's only near 47,000 m2, where the gradient is 1.21.
- **Linear creep at field D** fits best with the densest networks (lowest at 1,500 m2; 711 m2). Its misfit grows without limit as channels shorten (444,000 m2 at the top of the ladder), because nothing caps the slope.

Observations, version 2:

- The three accepted thresholds around the minimum (650, 950, 1,400) differ by under 2 % in misfit (545.9, 536.2, 540.1 m2), and the four thresholds added between them are the ones not finished. In 12 % of draws the lowest value was at the low end of the accepted ladder, next to the failed solves at 200, 300 and 440.
- Its lowest misfit (536 m2) is higher than version 1's (489 m2).
- The same threshold gives very different start areas: 650 m2 starts channels at 3,312 m2 of drainage area, 1,400 m2 at 10,080 m2.

![Where do the fitted channels begin?](figures/a46/interim_fig3_where_do_the_fitted_channels_begin.png)

**Figure 3 (interim).** What it shows: the network of the lowest accepted threshold (15,000 m2, 40 starts in the study area) on the lidar hillshade. The mapped heads are not drawn.

## 4. Sensitivities at 4 m (complete)

![Does the answer depend on the inputs?](figures/a46/interim_fig2_does_the_answer_depend_on_the_inputs.png)

**Figure 2 (interim).** What it shows: best start area and 95 % interval for the main case at 1 m and 4 m and for S1 to S4.

**Table 2. Best start area, nonlinear creep, main misfit.**

| Case | Change | A_min (m2) | Best start area (m2) | 95 % interval (m2) | Upper ÷ lower | ÷ 4 m main | Failed thresholds |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Main, 1 m | none | 721 | 16,596 | 9,766 to 22,748 | 2.33 | 0.64 | 4 (2 unfinished) |
| Main, 4 m | grid | 721 | 25,954 | 13,854 to 29,660 | 2.14 | 1 | 3 |
| S1 | S_c 0.494 | 1,020 | 27,695 | 23,083 to 58,689 | 2.54 | 1.07 | 2 |
| S2 | S_c 0.640 | 465 | 15,214 | 6,751 to 26,651 | 3.95 | 0.59 | 4 |
| S3 | k_s 3.95 | 385 | 52,879 | 26,907 to 84,949 | 3.16 | 2.04 | 3 |
| S4 | D 0.0025, S_c 0.442 | 1,429 | 49,353 | 21,977 to 82,667 | 3.76 | 1.90 | 0 |

- **The 4 m curve has two low points:** 595.4 m2 at 15,000 and 562 m2 at 22,000 to 24,927, with 610.2 and 602.1 between. The 1 m curve has the lower of its two values at 15,000 (488.9 against 528.5 at 22,000). The 4 m ÷ 1 m ratio of 1.56 comes from which of the two wins. The two unfinished 1 m thresholds lie between them.
- **S_c moves the answer by a factor of 1.8** across its 95 % interval (27,700 at 0.494, 15,200 at 0.640). S_c 0.494 had a steady solution on 15 of 17 networks.
- **A lower k_s or a lower D doubles it.** S3 and S4 both put the start of channels near 50,000 m2, with intervals that reach 83,000 to 85,000 m2.
- The second misfit is steadier: 4,600 to 5,600 m2 in all five 4 m cases (1 m: 9,000 m2).

## 5. Readings as they stand (not final)

| Reading | Now | What can still change it |
| --- | --- | --- |
| **F-1** elevations pick out a threshold | does not hold: ratio 2.33 (limit 3), not at an end, but next to unfinished solves | the solves at 17,043 and 19,363 m2. If both are accepted and the lowest point stays where it is, F-1 holds. If either fails, it fails. |
| **F-2** matches the mapped heads | not read | Part C |
| **F-3** does not depend on uncertain inputs | fails: 4 m ÷ 1 m is 1.56 (limit 1.25); S3 is 2.04 (limit 2) | the 1 m best value would have to rise to at least 20,800 m2 for the grid part to pass; S3 would still be outside |
| **F-4** second version agrees | not read | four version 2 solves, then Part C |

The directive (0.6) states that the planner and Steve know the median area at the heads. I have not compared the fit with it here; that is Part C.

## 6. Where it is weak (so far)

- The best value sits in a flat part of the curve, and the two thresholds that would show its upper side are not finished.
- Four of the 13 first-pass thresholds have no nonlinear surface at 1 m, all at the dense end. The fit cannot say whether a dense network would fit better than 489 m2. The linear curve (lowest at the dense end) and the second misfit (lower areas) both point that way.
- The model's relief is 16 to 18 % below the lidar's at the best value, as the planner expected. Longer hillslopes raise relief, so part of the pull to large areas may be relief and not the position of valleys.
- The items of directive section 8.7 (not steady state, K from the lidar's own channels, the creep law, flow paths from the lidar, grazing) all apply and will be written out in the final report.

## 7. What happens next

1. The six solves finish (estimate 15 to 25 core-hours; start guard 170).
2. The closing job writes `fit.json`, read-only, then runs Part C, the final figures and tables.
3. Final report with F-1 to F-4, then stop.

## 8. Appendix

### 8.1 Choices made for this interim look

- `a46_interim.py` is new. `a46_figs.py` and `a46_tables.py` gained an interim mode (file names start with `interim_`; no head, head band or valley start is read or drawn). The final mode is unchanged apart from plain tick labels on Figure 2.
- `a46_common.py`: start guard 144 to 170 core-hours, with the reason and date.
- Interim jobs 57569991 and 57570064 (under 0.1 core-hour together). Run directory `20261230T230836Z_a46_ttv_fit_threshold`.
- All other choices are those listed in the docstring of `a46_common.py`; they go in the final report's appendix.

### 8.2 Part 0: the Addendum 18 tiles with A_crit free and K and D fixed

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

### 8.3 Version 1 (area), 1 m, main case: S_c 0.554, k_s 4.859, K 1.3377e-05, D 0.004643, A_min 721 m2

"(added)" marks thresholds added after the first pass.

| Threshold (m2) | Start area (m2) | Starts | Removed by minimum area | Solve | Misfit (m2) | Second misfit (m2) | Relief / lidar | Gradient / lidar | Linear creep: misfit (m2) | second (m2) | relief | gradient |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,296 | 481 | 20.8% | failed (last accepted S_c 2.395) | none | none | none | none | 714 | 39.8 | 0.88 | 1.34 |
| 1,500 | 1,728 | 288 | 7.3% | failed (last accepted S_c 2.955) | none | none | none | none | 711 | 42.4 | 0.96 | 1.36 |
| 2,200 | 2,592 | 174 | 2.9% | failed (last accepted S_c 1.308) | none | none | none | none | 767 | 51.1 | 1.07 | 1.44 |
| 3,200 | 3,744 | 121 | 1.1% | accepted | 591.5 | 19.66 | 0.80 | 0.97 | 981 | 68.9 | 1.12 | 1.57 |
| 4,700 | 5,328 | 90 | 0.3% | failed (last accepted S_c 2.323) | none | none | none | none | 1,455 | 92.5 | 1.20 | 1.75 |
| 6,800 | 7,416 | 66 | 0.1% | accepted | 547.1 | 16.02 | 0.81 | 0.99 | 2,594 | 133.1 | 1.34 | 1.96 |
| 10,000 | 11,088 | 48 | 0.0% | accepted | 503.0 | 16.06 | 0.82 | 1.03 | 6,117 | 198.7 | 1.53 | 2.32 |
| 11,447 (added) | 12,240 | 46 | 0.1% | accepted | 507.6 | 16.72 | 0.82 | 1.04 | 8,123 | 228.8 | 1.54 | 2.46 |
| 13,104 (added) | 13,896 | 42 | 0.2% | accepted | 500.8 | 19.23 | 0.83 | 1.05 | 10,927 | 269.0 | 1.68 | 2.62 |
| 15,000 | 15,696 | 40 | 0.1% | accepted | 488.9 | 19.45 | 0.84 | 1.07 | 15,606 | 313.9 | 1.88 | 2.82 |
| 17,043 (added) | 18,000 | 34 | 0.1% | not finished | none | none | none | none | 21,690 | 363.0 | 2.03 | 3.05 |
| 19,363 (added) | 21,096 | 30 | 0.1% | not finished | none | none | none | none | 28,643 | 411.7 | 2.15 | 3.27 |
| 22,000 | 23,760 | 26 | 0.1% | accepted | 528.5 | 19.86 | 0.89 | 1.12 | 39,038 | 466.7 | 2.58 | 3.50 |
| 32,000 | 33,408 | 17 | 0.0% | accepted | 647.2 | 20.56 | 0.90 | 1.15 | 78,142 | 616.1 | 3.19 | 4.07 |
| 47,000 | 49,104 | 10 | 0.2% | accepted | 874.0 | 22.59 | 1.02 | 1.21 | 203,098 | 941.3 | 4.64 | 4.84 |
| 68,000 | 74,016 | 7 | 0.0% | accepted | 1,119.8 | 23.78 | 1.09 | 1.24 | 332,183 | 1200.0 | 5.41 | 5.45 |
| 100,000 | 109,008 | 5 | 0.0% | accepted | 1,404.2 | 25.75 | 1.12 | 1.25 | 443,950 | 1383.9 | 6.07 | 5.85 |

| Creep | Misfit | Lowest ladder threshold (m2) | Best threshold (m2) | Best start area (m2) | 95 % interval (m2) | Upper / lower | Thresholds within 5 % of the lowest (m2) | Their start areas (m2) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| nonlinear | main | 15,000 | 15,793 | 16,596 | 9,766 to 22,748 | 2.33 | 10,000 to 15,000 | 11,088 to 15,696 |
| nonlinear | second | 6,800 | 8,161 | 8,970 | 5,405 to 11,296 | 2.09 | 6,800 to 11,447 | 7,416 to 12,240 |
| linear | main | 1,500 | 1,253 | 1,521 | 1,296 to 1,956 | 1.51 | 1,000 to 1,500 | 1,296 to 1,728 |
| linear | second | 1,000 | 1,000 | 1,296 | 1,296 to 1,296 | 1.00 | 1,000 to 1,000 | 1,296 to 1,296 |

Neighboring networks that differ by under 2 % of channel cells: none.

### 8.4 Version 2 (area x slope^2), 1 m, main case: S_c 0.554, k_s 4.859, K 1.3377e-05, D 0.004643, A_min 721 m2

"(added)" marks thresholds added after the first pass.

| Threshold (m2) | Start area (m2) | Starts | Removed by minimum area | Solve | Misfit (m2) | Second misfit (m2) | Relief / lidar | Gradient / lidar | Linear creep: misfit (m2) | second (m2) | relief | gradient |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 1,440 | 389 | 19.2% | failed (last accepted S_c 1.755) | none | none | none | none | 775 | 51.8 | 1.06 | 1.41 |
| 300 | 1,728 | 271 | 10.6% | failed (last accepted S_c 1.667) | none | none | none | none | 951 | 64.1 | 1.17 | 1.49 |
| 440 | 2,160 | 176 | 4.5% | failed (last accepted S_c 1.222) | none | none | none | none | 1,211 | 76.4 | 1.23 | 1.60 |
| 650 | 3,312 | 115 | 1.8% | accepted | 545.9 | 15.41 | 0.83 | 0.99 | 2,023 | 103.0 | 1.34 | 1.80 |
| 738 (added) | 4,176 | 96 | 1.3% | not finished | none | none | none | none | 2,346 | 114.8 | 1.37 | 1.87 |
| 837 (added) | 4,608 | 85 | 1.0% | not finished | none | none | none | none | 3,172 | 131.2 | 1.44 | 1.98 |
| 950 | 6,120 | 76 | 0.5% | accepted | 536.2 | 15.77 | 0.84 | 1.01 | 4,273 | 152.8 | 1.52 | 2.11 |
| 1,081 (added) | 7,416 | 62 | 0.4% | not finished | none | none | none | none | 6,941 | 190.8 | 1.78 | 2.26 |
| 1,230 (added) | 9,144 | 56 | 0.3% | not finished | none | none | none | none | 10,175 | 218.5 | 1.93 | 2.44 |
| 1,400 | 10,080 | 51 | 0.2% | accepted | 540.1 | 17.05 | 0.85 | 1.05 | 16,553 | 279.8 | 2.24 | 2.69 |
| 2,000 | 12,600 | 36 | 0.3% | accepted | 705.5 | 20.35 | 0.88 | 1.09 | 32,902 | 389.1 | 2.51 | 3.21 |
| 3,000 | 21,168 | 23 | 0.0% | accepted | 845.0 | 20.90 | 0.92 | 1.14 | 74,578 | 550.5 | 3.30 | 3.89 |
| 4,400 | 29,016 | 18 | 0.5% | accepted | 1,326.3 | 24.02 | 1.13 | 1.19 | 240,315 | 910.8 | 6.06 | 5.00 |
| 6,500 | 29,808 | 13 | 1.3% | accepted | 1,747.0 | 23.53 | 1.25 | 1.21 | 423,787 | 1076.0 | 7.63 | 5.64 |

| Creep | Misfit | Lowest ladder threshold (m2) | Best threshold (m2) | Best start area (m2) | 95 % interval (m2) | Upper / lower | Thresholds within 5 % of the lowest (m2) | Their start areas (m2) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| nonlinear | main | 950 | 1,034 | 6,829 | 3,312 to 9,518 | 2.87 | 650 to 1,400 | 3,312 to 10,080 |
| nonlinear | second | 650 | 650 | 3,312 | 3,312 to 7,935 | 2.40 | 650 to 950 | 3,312 to 6,120 |
| linear | main | 200 | 200 | 1,440 | 1,440 to 1,440 | 1.00 | 200 to 200 | 1,440 to 1,440 |
| linear | second | 200 | 200 | 1,440 | 1,440 to 1,440 | 1.00 | 200 to 200 | 1,440 to 1,440 |

Neighboring networks that differ by under 2 % of channel cells: none.

### 8.5 Version 1, 4 m, main case: S_c 0.554, k_s 4.859, K 1.3377e-05, D 0.004643, A_min 721 m2

"(added)" marks thresholds added after the first pass.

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

### 8.6 Version 1, 4 m, S1: S_c 0.494, k_s 4.859, K 1.3377e-05, D 0.004643, A_min 1020 m2

"(added)" marks thresholds added after the first pass.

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

### 8.7 Version 1, 4 m, S2: S_c 0.64, k_s 4.859, K 1.3377e-05, D 0.004643, A_min 465 m2

"(added)" marks thresholds added after the first pass.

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

### 8.8 Version 1, 4 m, S3: S_c 0.554, k_s 3.950, K 1.6456e-05, D 0.004643, A_min 385 m2

"(added)" marks thresholds added after the first pass.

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

### 8.9 Version 1, 4 m, S4: S_c 0.442, k_s 4.859, K 1.3377e-05, D 0.002500, A_min 1429 m2

"(added)" marks thresholds added after the first pass.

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

