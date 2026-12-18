# Allegheny Plateau and Gabilan Mesa at field values (Addendum 38): final report

Directive `reports/directives/2026-12-17T0900PST_v2_addendum_38_ap_gm_field_value_figures.md`, as amended by the planner's paste a38-4 (quoted in appendix C). Branch `v2.3-tiles`. Nothing merged, nothing tagged. No package change; no earlier addendum's file or output changed.
Run directory: `$GROUP_HOME/lemcvt_results/20261217T165125Z_a38_ap_gm/`.
Part 0 was delivered at 09:30 PST (commit `d4ad2e3`); its text is kept as appendix D. This version, written 16:30 PST, adds the re-set-up, Parts A and B, and the readings. **This is the final stop of the directive.**

## 1. Summary

1. **The AD model is far from the real landscape at both sites.** Its relief in the study area is 6,277 m against 116 m at the Allegheny Plateau and 2,215 m against 124 m at Gabilan Mesa; its slopes below 10⁴ m² are 12.7 × and 5.8 × the lidar's. Reading S-4 holds.
2. **Both split models are within a factor of 1.5 of the lidar on every measure but one** (crest curvature at the Allegheny Plateau at Perron's D, 0.34 to 0.36 ×, the known D mismatch).
3. **The nonlinear split model is not closer to the lidar than the linear split model below 10⁴ m².** The slope–area factors are 1.35 against 1.16 at the Allegheny Plateau and 1.43 against 1.22 at Gabilan Mesa. Reading S-1 fails at both sites. At Tennessee Valley it was the other way (1.16 against 1.39).
4. **The nonlinear split model's hillslopes are too gentle at both sites:** 0.78 × and 0.81 × the lidar's gradient, outside the 15 % band of reading S-2. The linear split model's are too steep: 1.26 × and 1.33 ×.
5. **With D from the hilltop curvature (0.0033 m²/yr) the Allegheny Plateau nonlinear run meets reading S-2:** gradient 0.91 ×, crest curvature 0.99 ×. Its slope–area factor is 1.16, the same as the linear split model's.
6. **S_c came from the lidar at both sites (0.288 and 0.400), not from the fallback.** Both are close to the lidar's own median hillslope gradient (0.277 and 0.371), and a steady nonlinear surface cannot be steeper than S_c. That is the likely reason for line 4.
7. **The rollover rule of paste a38-4 fails its Tennessee Valley check** (C = 5.1 m² against 876 m²), so both sites use 876 m², the Tennessee Valley field value.
8. **Four of five own-network loops did not settle** (they cycle). The Allegheny Plateau run at D = 0.0033 settled at pass 6.
9. **The planner's expectation that AD's excess is smaller at Gabilan Mesa than at the Allegheny Plateau holds** on every measure.
10. **Cost: 12.6 core-hours in all** (Parts A and B 11.7, against the guard of 80).

## 2. State check

- At the start of Part 0: `v2.3-tiles` = origin at `78beb90`; no job running. Part 0 was pushed as `d4ad2e3`.
- Tiles are AP Tile 1 and GM Tile 2, named in the original paper's Figure 1 caption.
- The Allegheny Plateau grid is the 1 m 3DEP grid on the tile's footprint, not the original PAMAP tile. Gabilan Mesa uses the NCALM 1 m grid.
- Paste a38-4 replaced pastes a38-2 and a38-3. It dropped the head tests (Figure B, reading S-3, the head rows of the table) and set the rules of section 3.
- None of the three stop conditions of paste a38-4 item 7 was met, so the work went on to Parts A and B without a stop.

## 3. The re-set-up (paste a38-4)

### 3.1 The rollover rule and its Tennessee Valley check

![Figure 3 (replaced). Does the slope–area rollover give the head threshold?](figures/a38/fig_S_rollover.png)

**Figure 3 (replaced).** *What it shows:* The 2 m-smoothed lidar's median slope peaks at 35 m² at Tennessee Valley, 112 m² at the Allegheny Plateau and 56 m² at Gabilan Mesa, far below the areas where channels start.

**Table 4 (replaced). The rollover rule.** A_r is the bin mid-area of the largest median slope between 10 and 10⁴ m²; C = A_r × S_r².

| | Tennessee Valley (check) | Allegheny Plateau | Gabilan Mesa |
|---|---|---|---|
| A_r (m²), 2 m-smoothed (68 % from 200 bootstrap draws) | 35 (35 to 35) | 112 (56 to 112) | 56 (56 to 56) |
| S_r | 0.380 | 0.293 | 0.421 |
| **C (m²)** | **5.1** | 9.6 | 10.0 |
| C ÷ 876 m² | 0.0058 | 0.011 | 0.011 |
| unsmoothed 1 m version, not used: A_r (68 %); C | 45 (45 to 71); 5.9 | 282; 20.8 | 45; 8.0 |

- **The check fails on both conditions.** C is 171 times below 876 m² (the pass band was 438 to 1,752 m²), and A_r's range is below 10² m².
- By the paste's rule, **C_site = 876 m² at both sites.** This is Tennessee Valley's field-calibrated value applied elsewhere.
- The rollover marks where hillslopes stop steepening downslope. It sits one to two orders of magnitude upslope of channel heads at all three sites.

### 3.2 Domains

![Figure 1. Allegheny Plateau: which ground does the model domain cover?](figures/a38/fig_S_domain_AP.png)

**Figure 1.** *What it shows:* The Allegheny Plateau domain (blue line) is 1.25 km² around AP Tile 1 (dashed), with five held outlets (yellow); it is unchanged from Part 0.

![Figure 2 (redone). Gabilan Mesa: which ground does the model domain cover?](figures/a38/fig_S_domain_GM.png)

**Figure 2 (redone).** *What it shows:* The new Gabilan Mesa domain is 1.29 km²: the trunk stream's cells inside GM Tile 2 are held at lidar elevations (yellow) and the domain is the whole side basins that drain to it, clear of the lidar's edge.

**Table 1 (redone). The domains.**

| | Allegheny Plateau | Gabilan Mesa (new) | Tennessee Valley |
|---|---|---|---|
| domain cells (1 m) | 1,252,380 | 1,294,002 | 3,145,269 |
| array size (rows × columns) | 1,319 × 1,551 | 1,661 × 1,830 | 1,867 × 2,918 |
| held cells | 5 outlets (1 more nested, not held) and 1 isolated cell | 592 trunk cells and 5 other outlets | 4 outlets |
| share of the tile inside the domain | 0.875 | 0.881 | 0.978 |
| share of the domain outside the tile | 0.30 | 0.32 | 0.36 |
| study area (tile inside the domain), cells | 875,184 | 880,758 | 2,012,633 |
| relief in the domain (m) | 138 | 153 | |
| domain cells on or next to the lidar grid edge | 0 | 0 | |

- **Gabilan Mesa.** The trunk drains 4.80 km² where it leaves the tile and 4.36 km² at its top held cell, where it enters. The 4.36 km² above the tile is left out of the domain. The domain was 5.66 km² in Part 0.
- Stop condition (i) is not met: no domain cell is on or next to the grid edge, and the domain is whole basins under the held trunk (I looked at the map).
- **Allegheny Plateau, one added held cell.** One domain cell at a tile outlet lies on a one-cell-wide flow thread and has no 4-connected neighbor in the domain. The split models' matrix is singular with it. It is held at its lidar elevation with the outlets (appendix A, item 5).

### 3.3 Concavity, k_s and K₀

**Table 2 (redone).** TTV's estimators: θ from the χ–elevation fit on channels with A ≥ 10³ m²; k_s from the pooled χ–elevation estimator at that θ; K₀ = E/k_s.

| | Allegheny Plateau | Gabilan Mesa (new domain) |
|---|---|---|
| E (m/yr) | 5.5 × 10⁻⁵ | 1.47 × 10⁻⁴ |
| **θ (68 %)** | **0.38** (0.00 to 0.38) | **0.30** (0.26 to 0.35) |
| θ by the disorder measure (not used) | 0.37 | 0.31 |
| Perron's θ | 0.37 | 0.35 |
| basins; channel cells in the pooled estimate | 5; 25,395 | 19; 13,557 |
| share of the largest basin in the estimate | 0.99 | 0.55 |
| **k_s (m^2θ) (68 %)** | **4.72** (4.71 to 6.49) | **2.36** (2.27 to 2.44) |
| **K₀ (m^(1−2θ)/yr)** | **1.17 × 10⁻⁵** | **6.22 × 10⁻⁵** |
| Addendum 36 measure of k_s on the lidar (not used); ÷ k_s | 5.19; 1.10 | 1.98; 0.84 |
| cells in that measure; with no drop, left out | 4,431; 978 | 3,896; 298 |
| K₀ at Perron's θ; Perron's K | 1.31 × 10⁻⁵; 1.25 × 10⁻⁵ | 3.56 × 10⁻⁵; 1.0 × 10⁻⁴ |

- Stop condition (ii) is not met: neither θ is at an end of the grid (0.00 to 0.90).
- At the Allegheny Plateau the lower end of θ's interval is still the bottom of the grid, and one basin carries 99 % of the k_s estimate.
- The lidar's own channel steepness ratio by the Addendum 36 measure is 1.10 and 0.84, not 1. Read the models' ratios in section 4 against those.

### 3.4 D and S_c

**Table 3 (Gabilan Mesa redone on the new domain).** D used is Perron's.

| | Allegheny Plateau | Gabilan Mesa |
|---|---|---|
| **D used (Perron et al. 2012), m²/yr** | **0.0100** | **0.0124** |
| crest cells in the study area (segments) | 662 (121) | 4,868 (1,097) |
| D from hilltop curvature (68 %), m²/yr | 0.0033 (0.0030 to 0.0038) | 0.0131 (0.0124 to 0.0138) |
| check ÷ used | 0.33 | 1.05 |
| sensitivity run | nonlinear split at D = 0.0033 | none |

**Table 6 (redone). S_c from the lidar by the E*–R* method,** hillslopes traced from the crest cells to the lidar's network under 876 m².

| | Allegheny Plateau | Gabilan Mesa |
|---|---|---|
| **S_c (68 %)** | **0.288** (0.282 to 0.298) | **0.400** (0.371 to 0.427) |
| crest cells that reach the network | 512 of 662 | 2,957 of 4,868 |
| hillslope length, relief (m) | 205, 44 | 130, 38 |
| E* | 20.5 | 7.0 |
| S_c tracing to cells with A ≥ 10³ m²; A ≥ 10⁴ m² (not used) | 0.312; 0.290 | 0.561; 0.478 |
| minimum channel area (k_s/S_c)^(1/m), m² | 1,570 | 373 |
| lidar network cells under it, removed | 13 | 0 |
| **steady solve reached S_c?** | **yes, no fallback** | **yes, no fallback** |

- The fallback was not needed at either site. My Part 0 expectation that the Allegheny Plateau solve would not reach 0.288 was wrong.
- The lidar network under 876 m² has 4,346 cells and 24 upper ends at the Allegheny Plateau, 5,097 cells and 27 upper ends at Gabilan Mesa.

### 3.5 Field values used

**Table 7 (redone).**

| | U (m/yr) | m | n | K₀ | D (m²/yr) | S_c | C_site (m²) |
|---|---|---|---|---|---|---|---|
| Allegheny Plateau | 5.5 × 10⁻⁵ | 0.38 | 1 | 1.17 × 10⁻⁵ | 0.0100 (sensitivity 0.0033) | 0.288 | 876 |
| Gabilan Mesa | 1.47 × 10⁻⁴ | 0.30 | 1 | 6.22 × 10⁻⁵ | 0.0124 | 0.400 | 876 |

Cost estimate after the re-set-up: about 28 core-hours (three nonlinear loops at 8, the rest under 4), so stop condition (iii) was not met. The actual cost was 11.7.

## 4. Results

### 4.1 The loops

**Table 8. The own-network loops.** A loop stops when under 0.5 % of network cells change (settled), or when a pass's network is within 0.5 % of an earlier pass's (cycle). On a cycle the scored pass is the one in the cycle with the lowest mean squared elevation error against the lidar, as at TTV.

| run | outcome | scored pass | heads by the rule in the domain at that pass | network cells | core-hours |
|---|---|---|---|---|---|
| Allegheny Plateau, linear split | cycle: pass 16 repeats pass 14 exactly | 16 | 85 | 7,660 | 0.04 |
| Allegheny Plateau, nonlinear split | cycle: pass 7 repeats pass 3 | 4 | 11 | 3,509 | 2.40 |
| Allegheny Plateau, nonlinear split, D 0.0033 | **settled at pass 6** (no cell changed) | 6 | 14 | 3,986 | 2.42 |
| Gabilan Mesa, linear split | cycle: pass 16 repeats pass 12 | 14 | 194 | 10,829 | 0.03 |
| Gabilan Mesa, nonlinear split | cycle: pass 10 repeats pass 4 | 5 | 16 | 4,048 | 5.51 |

- Every nonlinear solve converged to the Newton tolerance. At Gabilan Mesa passes 1, 2 and 6 needed a second attempt.
- The linear split model's own network is about twice the lidar's; the nonlinear split model's is smaller than the lidar's (heads are not scored here, per paste a38-4).
- The AD model has no loop. It solved in under a minute at each site.

### 4.2 Allegheny Plateau

**Table 9. Allegheny Plateau.** Ratios are model ÷ lidar. Slope–area factors are at 2 m smoothing (the lidar passes the Addendum 35 check at 2 m and fails it at 1 m). The lidar's values: gradient 0.277, crest curvature 0.0151 1/m (718 cells), relief 116 m.

| surface | channel steepness ratio | hillslope gradient ÷ lidar | crest curvature ÷ lidar | relief in the study area (m) | slope–area factor, A < 10⁴ m² | slope–area factor, A ≥ 10⁴ m² |
|---|---|---|---|---|---|---|
| real landscape | 1.10 | 1 | 1 | 116 | | |
| AD model | 27.2 | 10.8 | too few crests (0 cells) | 6,277 | 12.7 | 46.5 |
| linear split model, own network (pass 16) | 1.06 | 1.26 | 0.36 | 126 | 1.16 | 1.28 |
| linear split model, lidar's network (pass 0) | 1.32 | 1.70 | 0.36 | 213 | 2.02 | 1.22 |
| nonlinear split model, own network (pass 4) | 1.19 | 0.78 | 0.34 (not scored) | 117 | 1.35 | 1.13 |
| nonlinear split model, lidar's network (pass 0) | 1.07 | 0.73 | 0.34 | 102 | 1.38 | 1.23 |
| nonlinear split model, D 0.0033, own network (pass 6) | 1.13 | 0.91 | 0.99 | 119 | 1.16 | 1.22 |
| nonlinear split model, D 0.0033, lidar's network (pass 0) | 1.09 | 0.90 | 0.87 | 112 | 1.16 | 1.22 |

![Figure 4. Allegheny Plateau: which model has the real landscape's slopes at each drainage area?](figures/a38/fig_pub_A_slope_area_AP.png)

**Figure 4.** *What it shows:* At the Allegheny Plateau the AD model's slopes are ten times the lidar's at every area; the linear split model is above the lidar below 10³ m² and the nonlinear split model below it, and all three split curves join the lidar above 10⁴ m².

![Figure 5. Allegheny Plateau: what do the four landscapes look like?](figures/a38/fig_pub_D_landscapes_AP.png)

**Figure 5.** *What it shows:* In a 400 m window the lidar and both split models have 76 to 87 m of relief and the same valley; the AD model has 1,715 m and no valley.

- **AD model.** 49 of 49 slope–area bins are above the lidar. It has no crest cells at all in the study area.
- **Linear split model.** On the lidar's network it is 1.7 × too steep; on its own network 1.26 ×, with twice the lidar's channel cells.
- **Nonlinear split model at Perron's D.** Gradient 0.78 ×. Its slope–area curve is under the lidar's below 10³ m² and has a dip near 500 m² that the lidar does not have (Figure 4). I have not found the cause of the dip.
- **Nonlinear split model at D = 0.0033.** Gradient 0.91 ×, crest curvature 0.99 × (68 % 0.94 to 1.04), slope–area factor 1.16. This is the closest surface to the lidar at this site, and its loop settled.
- Crest curvature at Perron's D is 0.34 to 0.36 × for both split models, as expected from D being 3 × the curvature value.

### 4.3 Gabilan Mesa

**Table 10. Gabilan Mesa.** As Table 9. The lidar passes the Addendum 35 check at 1 m and 2 m. The lidar's values: gradient 0.371, crest curvature 0.0114 1/m (2,748 cells), relief 124 m.

| surface | channel steepness ratio | hillslope gradient ÷ lidar | crest curvature ÷ lidar | relief in the study area (m) | slope–area factor, A < 10⁴ m² | slope–area factor, A ≥ 10⁴ m² |
|---|---|---|---|---|---|---|
| real landscape | 0.84 | 1 | 1 | 124 | | |
| AD model | 15.6 | 5.00 | 1.08 (190 cells) | 2,215 | 5.78 | 22.8 |
| linear split model, own network (pass 14) | 1.00 | 1.33 | 1.04 | 135 | 1.22 | 1.12 |
| linear split model, lidar's network (pass 0) | 1.38 | 2.01 | 1.04 | 388 | 1.96 | 1.19 |
| nonlinear split model, own network (pass 5) | 1.21 | 0.81 | 1.01 | 142 | 1.43 | 1.11 |
| nonlinear split model, lidar's network (pass 0) | 1.12 | 0.78 | 1.01 | 142 | 1.28 | 1.09 |

![Figure 6. Gabilan Mesa: which model has the real landscape's slopes at each drainage area?](figures/a38/fig_pub_A_slope_area_GM.png)

**Figure 6.** *What it shows:* At Gabilan Mesa the AD model's slopes are about five times the lidar's; the linear split model is above the lidar between 30 and 2,000 m², the nonlinear split model is below it under 100 m², and both join the lidar above 10⁴ m².

![Figure 7. Gabilan Mesa: what do the four landscapes look like?](figures/a38/fig_pub_D_landscapes_GM.png)

**Figure 7.** *What it shows:* In a 400 m window the lidar and the linear split model have 117 m of relief and the nonlinear split model 97 m; the AD model has 1,402 m and no valleys. The nonlinear split model lacks the small side valley that the lidar and the linear split model have on the line.

- **AD model.** 48 of 50 bins above the lidar. It does have crests here (190 cells, curvature 1.08 ×), because D is right at this site.
- **Linear split model.** 2.0 × too steep on the lidar's network, 1.33 × on its own.
- **Nonlinear split model.** Gradient 0.81 ×; crest curvature 1.01 ×. The same dip near 400 m² appears in its slope–area curve. Its own-network pass is farther from the lidar on slope against area (1.43) than its pass 0 (1.28).

### 4.4 The three sites together

![Figure 8. Is the result the same at all three sites?](figures/a38/fig_pub_summary_sites.png)

**Figure 8.** *What it shows:* The AD model is 5 to 13 times off at every site; the nonlinear split model is the closest on slopes at Tennessee Valley only, and at the other two sites it sits below the lidar by about as much as the linear split model sits above.

**Table 11. Own-network values at the three sites.** Tennessee Valley's are the stored Addendum 34c and 35 numbers.

| | Tennessee Valley | Allegheny Plateau | Gabilan Mesa |
|---|---|---|---|
| slope–area factor below 10⁴ m²: AD; linear; nonlinear | 7.28; 1.39; 1.16 | 12.7; 1.16; 1.35 (1.16 at D 0.0033) | 5.78; 1.22; 1.43 |
| hillslope gradient ÷ lidar: AD; linear; nonlinear | 9.08; 1.51; 0.96 | 10.8; 1.26; 0.78 (0.91) | 5.00; 1.33; 0.81 |
| crest curvature ÷ lidar: AD; linear; nonlinear | too few; 1.02; 0.94 | too few; 0.36; 0.34 (0.99) | 1.08; 1.04; 1.01 |
| S_c used; lidar's median hillslope gradient | 0.50; 0.373 | 0.288; 0.277 | 0.400; 0.371 |

The answer to the figure's question is: for the AD model yes, for the ranking of the two split models no.

## 5. The readings and the planner's expectations

| reading (as amended by paste a38-4) | Allegheny Plateau | Gabilan Mesa |
|---|---|---|
| **S-1.** Below 10⁴ m² the nonlinear split is closer to the lidar than the linear split, and AD is farthest | **fails** (1.35 against 1.16); AD farthest holds | **fails** (1.43 against 1.22); AD farthest holds |
| **S-2.** Nonlinear gradient within 15 % of the lidar | **fails** (0.78) | **fails** (0.81) |
| **S-2.** Nonlinear crest curvature within 15 % | not scored at Perron's D (0.34); see next row | **holds** (1.01) |
| **S-2 on the D-sensitivity run** (gradient and crest curvature within 15 %) | **holds** (0.91, 0.99) | not run |
| **S-2.** Linear gradient above 1.3 × | **fails narrowly** (1.26; 1.70 on the lidar's network) | **holds** (1.33) |
| **S-3.** | dropped | dropped |
| **S-4.** AD relief and slopes far above the lidar | **holds** (54 × relief, 10.8 × gradient) | **holds** (18 × relief, 5.0 × gradient) |

- **"AD's excess is smaller at Gabilan Mesa than at the Allegheny Plateau": holds.** Relief 18 × against 54 ×, gradient 5.0 against 10.8, slope–area 5.8 against 12.7, channel steepness 15.6 against 27.2.
- **"The loops will not settle": holds for four of five.** The Allegheny Plateau nonlinear run at D = 0.0033 settled.
- **The directive's threshold expectation** was withdrawn in paste a38-4. The replacement rule also failed its check (section 3.1).

**Why the nonlinear split model is too gentle (my reading, not tested).** At Tennessee Valley S_c was 0.50 and the lidar's median hillslope gradient 0.37. Here the E*–R* values of S_c are 0.288 and 0.400, within 4 % and 8 % of the lidar's medians, and the lidar's 84th-percentile gradients (0.39 and 0.52) are above S_c. A steady surface under this law has no slope above S_c, so its median must fall below the lidar's. The test would be a run with S_c raised (for example to the A ≥ 10³ m² tracing values, 0.312 and 0.561); it was not in the directive and I did not run it.

## 6. Where it is weak

- **The threshold is Tennessee Valley's.** No rule tried on the lidar alone reproduces 876 m² at Tennessee Valley, so the networks at both sites rest on a value calibrated elsewhere. S_c depends on it through the network the hillslopes are traced to.
- **S_c is the weakest field value.** Its tracing choice moves it from 0.288 to 0.312 at the Allegheny Plateau and from 0.400 to 0.561 at Gabilan Mesa, and readings S-1 and S-2 plausibly turn on it.
- **Allegheny Plateau channels.** θ's interval runs to the bottom of the grid and one basin carries 99 % of k_s. The ground is visibly reworked (benches, roads), and the grid is 3DEP standing in for the original PAMAP tile.
- **Scored passes are single members of cycles.** I did not measure the spread of the Table 9 and 10 numbers across the passes of each cycle. Pass 0 beside each scored pass gives one other point.
- **Gabilan Mesa's domain departs from Addendum 23:** 592 trunk cells are held at lidar elevations, so the trunk valley floor is given, not modeled.
- **One isolated cell is held at the Allegheny Plateau** to keep the matrix solvable.
- **The dip in the nonlinear slope–area curves near 400 to 500 m²** at both sites is unexplained.
- **Figure 5 and 7 choices are mine:** the 400 m window is picked by a rule (appendix A, item 9), the window is turned so the low ground faces the viewer (looking northeast at the Allegheny Plateau, southeast at Gabilan Mesa), and the box height rule differs from TTV's because the relief here is lower.
- **Failed jobs.** One Part 0 job failed at the figure step (my bug). The first Allegheny Plateau split-model jobs failed on the singular matrix; two resubmissions then exited in seconds because they resumed the failed runs' saved state. I set that state aside and reran. No result comes from a failed run.

## Appendix A. Choices made in the re-set-up and in Parts A and B

Part 0's choices are in appendix D. These are the ones added or changed.

1. **Rollover.** Addendum 35 bins (0.1 decade, at least 50 cells) of the 2 m-smoothed lidar in the study area; A_r = mid-area of the bin with the largest median slope among bins with mid-area from 10 to 10⁴ m²; S_r that median; C = A_r × S_r². Bootstrap: 200 draws, cells resampled within bins. Tennessee Valley's check used its stored bins.
2. **C_site** = 876.3 m² at both sites, by the fail branch of paste a38-4 item 1.
3. **Gabilan Mesa domain (departure from Addendum 23).** Trunk = the D8 path of the 4.8 km² outlet's channel inside the tile, cells with A ≥ 10⁴ m². Those cells are held at lidar elevations. Domain = the trunk plus every cell that drains to a held trunk cell without passing through the trunk above the tile, plus the basins of the other tile outlets by the Addendum 23 rule.
4. **θ, k_s, K₀.** `lemcvt.measure.concavity.fit_chi` with A ≥ 10³ m² (θ on a 0.01 grid from 0.00 to 0.90, 200-draw basin bootstrap); pooled χ–elevation k_s at that θ and area as at TTV (Addendum 34c); K₀ = E/k_s.
5. **Isolated cells.** Domain cells outside the largest 4-connected part of the domain, and not already outlets, are held at lidar elevations with the outlets (`a38_parta.model_domain`). Allegheny Plateau: 1 cell (6 held cells in all). Gabilan Mesa: none.
6. **Models (`a38_parta.py`).** AD: one sparse LU solve of U − K₀ A^m ∂z/∂L + D ∇²z = 0 with the package's AD stencils (the Addendum 36 route). Linear split: Addendum 28's loop; pass 0 on the lidar's network under C_site, then heads by the area × slope² rule (12 m blocks, C_site) on the last surface, traced down the lidar's 1 m D8; up to 20 passes. Nonlinear split: Addendum 32's loop with the minimum-area rule, up to 10 passes, after the continuation of paste a37-2 on the lidar's network (first rung 1.5 × the linear surface's largest gradient, 12 equal steps in log S_c to the target, a failed step halved up to 4 times; all 13 rungs were accepted at both sites). A solve is accepted as at TTV (the package's Newton test, cap 60); a failed pass is retried once through 1.3, 1.2, 1.1, 1.0 × S_c. Guard 14 core-hours per run.
7. **Stopping and scoring.** Settled under 0.5 % of network cells changed; cycle when a pass's network is within 0.5 % of an earlier one's; scored pass on a cycle = lowest mean squared elevation error in the study area among the passes of the cycle.
8. **Measures (`a38_measure.py`).** Channel steepness: Addendum 36 measure on study-area cells with lidar A ≥ 10⁴ m², not held; ratio to the field k_s. Hillslope gradient: median 2 m-smoothed gradient on interior hillslope cells of the study area (not channel under the lidar's network, not held, not next to either, valley floor excluded: 12 m block slope under 0.10 connected to the network). Crest curvature: `a25_common.own_crest_set` on each surface, 11 m window, inside the study area; under 50 cells is "too few". Slope against area: `a35_compute.stage_sa` unchanged; factor = 10^(median |log₁₀ model median − log₁₀ lidar median|) over shared bins.
9. **Figures 5 and 7.** Window: 400 m squares every 40 m wholly inside the domain; candidate lines (sides, diagonals and offsets); kept if the lidar's profile has at least 2 ridges and 2 valleys at 10 m prominence (then 5, then 3); the window with the largest study-area share, then the largest lidar relief on the line. Box height: the smaller of 0.6 × the window side (TTV's rule) and 1.5 × the largest relief among the lidar and the split models; a surface taller than that is compressed and the factor printed. The window is turned by quarter turns so the quadrant with the lowest mean lidar elevation is nearest the viewer; the view angles are TTV's (elevation 32°, azimuth −55°). Shading light comes from the upper left of the drawn array. Color bars are per panel.
10. **Figure 8.** Tennessee Valley's numbers are read from `<A35 run>/sa/sa.json`, `<A34C run>/du71/score/table.json` and `<A34C run>/extras.json`; nothing recomputed.
11. I rendered and looked at every figure in this report (Figures 1 to 8). Figures 5 and 7 were redrawn once after looking: the first Gabilan Mesa view had the valleys hidden behind the high ground.

## Appendix B. Files, jobs, accounting

Scripts: `reports/v2/scripts/a38_common.py`, `a38_part0.py`, `a38_setup.py`, `a38_parta.py`, `a38_measure.py`, `a38_figs.py`. Figures: `reports/v2/figures/a38/`. Outputs: `<run>/setup/`, `<run>/parta/{AP,GM}/`, `<run>/partb/{AP,GM}/`, `<run>/pub/` (PDFs and gray previews, not committed). Job scripts: `$SCRATCH/lemcvt_jobs/a38/`.

| job | what | state | elapsed | CPUs | core-seconds | peak memory (GB) |
|---|---|---|---|---|---|---|
| 56178983 | Part 0 | failed at the figure step | 0:04:42 | 4 | 1,128 | 5.2 |
| 56179516 | Part 0, rerun | completed | 0:04:42 | 4 | 1,128 | 5.2 |
| 56181316 | re-set-up | completed | 0:04:05 | 4 | 980 | 5.8 |
| 56181761 | AP AD and linear split | failed (singular matrix) | 0:01:14 | 1 | 74 | 3.8 |
| 56181762, 56181773 | AP nonlinear, AP nonlinear D 0.0033 | ended at the first solve (singular matrix) | 0:00:58, 0:00:56 | 1 | 114 | 3.3 |
| 56181765 | GM AD and linear split | completed | 0:02:58 | 1 | 178 | 3.8 |
| 56181771 | GM nonlinear | completed | 5:32:55 | 1 | 19,975 | 7.4 |
| 56182401 | AP AD and linear split, rerun | completed | 0:03:10 | 1 | 190 | 3.7 |
| 56182403, 56182404 | AP nonlinear reruns | exited (resumed stale state) | 0:00:22, 0:00:32 | 1 | 54 | 1.1 |
| 56182410 | GM measures and figures, trial | completed | 0:05:02 | 2 | 604 | 2.9 |
| 56184001 | AP nonlinear | completed | 2:26:04 | 1 | 8,764 | 7.2 |
| 56184003 | AP nonlinear, D 0.0033 | completed | 2:27:09 | 1 | 8,829 | 7.0 |
| 56203044 | AP measures and figures | completed | 0:08:22 | 2 | 1,004 | 3.2 |
| 56221504 | measures and figures, both sites, summary | completed | 0:15:06 | 2 | 1,812 | 3.1 |
| 56226707 | Figures 4 to 7 redrawn | completed | 0:03:26 | 2 | 412 | |

Total 45,246 core-seconds = 12.6 core-hours on `serc`: Part 0 0.63, re-set-up 0.27, Parts A and B 11.7 (guard 80). Largest single run 5.5 core-hours (estimate printed 8, limit 16 h). Small reads of stored JSON files and compile checks were run on a login node.

## Appendix C. Paste a38-4, as received

> Paste a38-4: decisions on Part 0. Replaces pastes a38-2 and a38-3 in full. No head tests at AP or GM. Proceed to Part A after the re-set-up below; stop only on the listed conditions.
>
> 0. Scope change. At AP and GM there are no head tests: drop Figure B, reading S-3, and the head-count and median-head rows of Table 1. The figures are Figure A (slope against area) and Figure D (3D landscapes) per site, plus the summary figure across sites. A_crit is a model input only: it sets the split models' channel networks.
>
> 1. A_crit by the slope–area rollover, validated on TTV first. Rule, fixed now: on the lidar's 2 m-smoothed slope–area medians (Addendum 35 bins), A_r = the bin mid-area of the maximum median slope, searching A from 10 to 10^4 m². S_r = the median slope at A_r. C = A_r × S_r². Report the unsmoothed 1 m version beside it (not used), and the 68% range of A_r from a 200-draw bootstrap of cells within bins.
>    - Validate on TTV's stored bins. Pass = C within a factor of two of 876 m² (438 to 1,752 m²) AND the bootstrap range of A_r inside 10^2 to 10^4 m².
>    - If TTV passes: C_site = each site's own rollover C.
>    - If TTV fails: C_site = 876 m² at both sites (TTV-calibrated, applied elsewhere; say so in "where it is weak"). Report the rollover values at AP and GM for the record.
>    - The slope–area break rule of Part 0 is dropped (it fails at TTV, and the break marks the onset of the fluvial relation, downslope of heads).
>
> 2. Gabilan Mesa domain: option (b). Hold the trunk stream's cells inside Tile 2 at lidar elevations (trunk = the channel of the 4.8 km² outlet basin, cells with A ≥ 10^4 m² on that path inside the tile). The domain is the trunk plus the whole side basins whose mouths are on the held trunk or are tile outlets by the Addendum 23 rule. Check: no domain cell on or next to the lidar grid edge; report size, share outside the tile, and a map. Note the departure from Addendum 23 in appendix A.
>
> 3. Concavity and K0, both sites: TTV's estimators. theta from the chi–elevation fit on channels with A ≥ 10^3 m²; k_s from the pooled chi–elevation estimator at that theta and A ≥ 10^3 m²; K0 = E/k_s. Refit GM on the new domain. Report the Addendum 36 measure beside it (not used). The channel steepness ratio in Table 1 stays the Addendum 36 measure, as at TTV.
>
> 4. S_c. Recompute E*–R* on the lidar network under C_site (GM on the new domain). Keep the fallback (lowest reachable S_c on the lidar's network). If the fallback sets S_c, say so beside every nonlinear result at that site: S_c then comes from solvability, not field data. Recompute A_min with the new k_s and S_c.
>
> 5. D. Primary: Perron's D at both sites. One sensitivity at AP only: the nonlinear split model's own-network loop at D = 0.0033 m²/yr (curvature check value), all else equal; Table 1 row and Figure A curve, no extra Figure D.
>
> 6. Readings, amended before any result:
>    - S-1 and S-4 unchanged.
>    - S-2 at AP: the hillslope-law test is the gradient. Crest curvature is scored on the D-sensitivity run; at Perron's D it is reported but not scored, because the crest limit of the nonlinear law is linear (curvature = E/D) and the D mismatch (3×) is known.
>    - S-3: dropped.
>    - Threshold expectation of the directive: withdrawn (failed in Part 0).
>
> 7. Report the re-set-up in a short section 3 of the final report (Tables 1, 2, 6, 7 redone; Figure 2 redone; the TTV rollover check with its pass or fail). Do not stop for it unless:
>    (i) the new GM domain touches the lidar edge or is not whole basins under the held trunk;
>    (ii) theta at A ≥ 10^3 m² sits at an end of the theta grid at either site;
>    (iii) the cost estimate passes 60 core-hours.
>    Guard stays 80 core-hours. Same final STOP.

## Appendix D. Part 0 as delivered at 09:30 PST (superseded where section 3 differs)

Kept for the record. Its figure and table numbers are Part 0's own. Its threshold rule, Gabilan Mesa domain, θ, k_s, K₀ and S_c values were replaced by section 3; its decisions list was answered by paste a38-4.

### P0: 1. Summary

1. **The head-threshold rule fails its check on Tennessee Valley.** On TTV's 2 m-smoothed lidar the rule gives C = 3,318 m², 3.8 × the field threshold of 876 m² (the planner expected within a factor of two) and 7.3 × the self-calibrated 453 m².
2. **The rule's values at the two sites are 915 m² (Allegheny Plateau) and 110 m² (Gabilan Mesa).** At Gabilan Mesa 110 m² puts 631 heads in the 1 km² study area, lined along the valley sides; these are not channel heads. At 876 m² the lidar has 23 heads there. At the Allegheny Plateau both thresholds give 15 heads.
3. **The Gabilan Mesa domain is large and is cut by the edge of the lidar.** A trunk stream crosses GM Tile 2, so the domain is 5.66 km², 84 % of it outside the tile, and it runs along the north edge of the lidar grid for 1.2 km.
4. **The Allegheny Plateau domain is 1.25 km² and the ground in it is visibly reworked** (benches and roads on the valley sides, Figure 1).
5. **Concavity from the lidar is poorly fixed at the Allegheny Plateau:** 0.53 with a 68 % interval of 0.00 to 0.53 (five basins). At Gabilan Mesa it is 0.23 (0.23 to 0.30). Perron et al. have 0.37 and 0.35.
6. **Perron's D agrees with the hilltop curvature at Gabilan Mesa (1.02 ×) and not at the Allegheny Plateau,** where the curvature gives 0.0033 m²/yr against Perron's 0.010.
7. **S_c from the lidar: 0.29 at the Allegheny Plateau, 0.54 at Gabilan Mesa.** 0.29 is the lidar's own typical hillslope gradient there, so a steady nonlinear solve at that value is unlikely to be reachable.
8. **Cost so far 0.6 core-hours. Part A and B estimate: about 35 core-hours** (section 3.6), most of it the Gabilan Mesa nonlinear loop.
9. **Four decisions are needed before Part A** (section 5): the threshold, the Gabilan Mesa domain, the concavity at the Allegheny Plateau, and S_c at the Allegheny Plateau.

### P0: 2. State check

- At the start: `v2.3-tiles` = origin at `78beb90`; no job running.
- The original paper's Figure 1 caption names "AP Tile 1" and "GM Tile 2". Those are the tiles used. No selection by closeness was needed.
- **The Allegheny Plateau grid is not the original tile's.** The original AP tile 1 is PAMAP lidar on 0.975 m cells with elevations in feet. The study area here is the same footprint on the 1 m 3DEP grid (registered as `AP1_3dep` in Addendum 15), read from the full-site 3DEP grid. Gabilan Mesa uses the original NCALM 1 m grid.
- The full-site 1 m grids (filled, D8, area) of Addendum 15 stage B exist for both sites, so the Addendum 23 route applies unchanged.
- TIGER 2024 road files for both counties are in the data store and were used for the hilltop set.
- Where this file and the directive differ, it is listed in appendix A (items 3, 4 and 9).

### P0: 3. Part 0

#### P0-3.1 Domains

![Figure 1. Allegheny Plateau: which ground does the model domain cover?](figures/a38/fig_P0_domain_AP.png)

**Figure 1.** *What it shows:* The Allegheny Plateau domain (blue line) is 1.25 km² around AP Tile 1 (dashed), with five held outlets (yellow); under C = 915 m² the lidar starts 15 channels inside the tile (right).

![Figure 2. Gabilan Mesa: which ground does the model domain cover?](figures/a38/fig_P0_domain_GM.png)

**Figure 2.** *What it shows:* The Gabilan Mesa domain is 5.66 km², most of it the basin of a trunk stream that crosses GM Tile 2 (dashed), and its north side is the edge of the lidar; under C = 110 m² the rule marks 631 heads inside the tile, in rows along the valley sides (right).

**Table 1. The domains.** TTV's Addendum 23 domain is beside them.

| | Allegheny Plateau | Gabilan Mesa | Tennessee Valley |
|---|---|---|---|
| tile | AP Tile 1 (3DEP 1 m) | GM Tile 2 (NCALM 1 m) | M&D study area |
| domain cells (1 m) | 1,252,380 | 5,655,527 | 3,145,269 |
| array size (rows × columns) | 1,319 × 1,551 | 2,529 × 3,819 | 1,867 × 2,918 |
| held outlets (nested, not held) | 5 (1) | 6 (1) | 4 |
| outlet areas (m²) | 1,175,142; 30,261; 21,295; 13,749; 11,933 | 4,804,244; 361,144; 245,936; 175,414; 52,991; 15,798 | |
| share of the tile inside the domain | 0.875 | 0.929 | 0.978 |
| share of the domain outside the tile | 0.30 | 0.84 | 0.36 |
| study area (tile inside the domain), cells | 875,184 | 929,481 | 2,012,633 |
| relief in the domain (m) | 138 | 246 | |
| domain cells beside missing lidar; gap-filled cells | 0; 0 | 0; 0 | |

- **Gabilan Mesa.** The largest outlet drains 4.8 km². Its basin runs northeast out of the tile to the lidar grid's north edge: 1,201 domain cells lie in the grid's second row. Along that 1.2 km the domain's edge is the end of the data, not a divide, and the basin's true area is larger than the grid's. The check for missing lidar reads 0 because the cells past the grid's edge are not in the grid; I found this on the map.
- **Allegheny Plateau.** The hillshade shows contour-parallel benches on the valley sides and several roads (8 TIGER road features cross the box). The largest outlet (1.18 km²) carries nearly the whole domain.
- I rendered and looked at all three figures. The hillshade is `a17_common.hillshade` as corrected on 23 November (light from the northwest); valleys read as valleys in both maps. In Figure 2 the scale-bar label overlaps the bar slightly.

#### P0-3.2 Concavity, k_s and K₀

**Table 2.** θ is the χ–elevation fit on the domain's channels with A ≥ 10⁴ m²; k_s is the Addendum 36 measure at that θ on study-area cells with A ≥ 10⁴ m²; K₀ = E/k_s. Units of k_s and K depend on θ, so K₀ can be compared with Perron's K only in the row computed at Perron's θ.

| | Allegheny Plateau | Gabilan Mesa |
|---|---|---|
| E (m/yr) | 5.5 × 10⁻⁵ | 1.47 × 10⁻⁴ |
| **θ (68 %; 95 %)** | **0.53** (0.00 to 0.53; 0.00 to 0.90) | **0.23** (0.23 to 0.30; 0.23 to 0.41) |
| basins; channel cells in the fit | 5; 6,229 | 6; 27,099 |
| θ from the same fit with A ≥ 10³ m² (not used) | 0.38 | 0.23 |
| θ by the disorder measure (not used) | 0.55 | 0.23 |
| free slope–area regression on the k_s cells (not used) | 0.44 | 0.27 |
| Perron's θ | 0.37 | 0.35 |
| **k_s (m^2θ)** | **26.98** | **0.917** |
| cells in the measure; cells with no drop, left out | 4,431; 978 | 4,487; 518 |
| pooled χ–elevation k_s at θ, A ≥ 10³ and 10⁴ m² (TTV's estimator; not used) | 24.50; 30.63 | 0.886; 0.862 |
| **K₀ (m^(1−2θ)/yr)** | **2.04 × 10⁻⁶** | **1.60 × 10⁻⁴** |
| K₀ by the same measure at Perron's θ | 1.18 × 10⁻⁵ | 4.11 × 10⁻⁵ |
| Perron's K | 1.25 × 10⁻⁵ | 1.0 × 10⁻⁴ |

- Allegheny Plateau: the bootstrap over five basins puts the lower end of both intervals at the bottom of the θ grid, and the best value sits at the upper end of its own 68 % interval. The fit at 10³ m² gives 0.38, close to Perron's 0.37. At Perron's θ the lidar's K₀ is 0.95 × Perron's K.
- Gabilan Mesa: 0.23 is the lower end of its interval. At Perron's θ the lidar's K₀ is 0.41 × Perron's K.
- A fifth of the Allegheny Plateau channel cells (978 of 4,431) and an eighth at Gabilan Mesa have no drop to their receiver on the filled lidar. The Addendum 36 measure leaves them out, which biases k_s upward.
- The directive says "as at TTV" and also names the Addendum 36 measure. TTV's K₀ came from the pooled χ–elevation estimator at A ≥ 10³ m², not from the Addendum 36 measure. I used the Addendum 36 measure as written; the pooled values are in the table (0.91 × and 0.97 × the used k_s).

#### P0-3.3 D

**Table 3.** D used is Perron's. The check is D = E ÷ the median hilltop curvature (Addendum 23's crest set, 11 m window), inside the study area.

| | Allegheny Plateau | Gabilan Mesa |
|---|---|---|
| **D used (Perron et al. 2012), m²/yr** | **0.0100** | **0.0124** |
| crest cells in the study area (segments) | 662 (121) | 2,943 (256) |
| median curvature (1/m) | 0.01676 | 0.01164 |
| D from curvature (68 %), m²/yr | 0.0033 (0.0030 to 0.0038) | 0.0126 (0.0118 to 0.0136) |
| check ÷ used | 0.33 | 1.02 |
| crest cells removed by the 10 m road buffer | 10 | 1,529 |

At the Allegheny Plateau the model's crests at Perron's D will have a third of the lidar's curvature, so I expect the crest-curvature half of reading S-2 to fail there for both split models before any hillslope law is compared. Addendum 17 found the same on this footprint (D from curvature 0.0055 to 0.0067 m²/yr by its own hilltop set).

#### P0-3.4 The head threshold

![Figure 3. Where does the slope turn onto the channel relation?](figures/a38/fig_P0_threshold_rule.png)

**Figure 3.** *What it shows:* The two-segment fit breaks at 52,500 m² at Tennessee Valley, 14,100 m² at the Allegheny Plateau and 1,550 m² at Gabilan Mesa; at Tennessee Valley the rule's line (blue) is 3.8 × above the field threshold (black).

**Table 4. The rule of directive section 1.5.**

| | Tennessee Valley (check) | Allegheny Plateau | Gabilan Mesa |
|---|---|---|---|
| lidar check of Addendum 35 at 1 m; at 2 m | fails; passes | fails; passes | passes; passes |
| break area A_t (m²) | 52,481 | 14,125 | 1,549 |
| lidar median slope at A_t, S_t | 0.251 | 0.254 | 0.267 |
| **C = A_t × S_t² (m²)** | **3,318** | **915** | **110** |
| slope of the two segments (log–log) | −0.03; −0.75 | −0.01; −0.62 | +0.02; −0.36 |
| C with S_t read from the fitted line (not used) | 3,717 | 753 | 175 |
| C from the unsmoothed 1 m bins (not used) | 995 | 125 | 79 |
| C ÷ TTV's field threshold, 876 m² | 3.79 | 1.04 | 0.13 |
| C ÷ TTV's self-calibrated threshold, 453 m² | 7.32 | 2.02 | 0.24 |

- **The validation fails.** The planner's condition (within a factor of two of 876 m² at TTV) is not met by the rule as written.
- At TTV the break falls where the medians drop off the nearly flat part of the curve, at about 5 × 10⁴ m². That is well down the valleys, not at the heads: the field heads' median source area is 4,032 m² (Addendum 35 Table 5).
- The rule is not stable to its inputs. The 1 m bins move C by a factor of 3.3 at TTV and 7.3 at the Allegheny Plateau; the choice of S_t moves it by up to 1.6.
- The rule compares unlike things in any case. Its area and slope are 1 m cell values on a 2 m-smoothed surface; the threshold is applied to 12 m blocks with a 10 m upslope slope.
- The 1 m version happens to land at 1.13 × the field value at TTV. I did not switch to it: it is not the rule that was written, and the 1 m lidar fails the Addendum 35 check at TTV and at the Allegheny Plateau.

#### P0-3.5 The lidar's own heads, and S_c

**Table 5. Heads the area × slope² rule finds on the lidar (12 m blocks), inside the study area.**

| | Allegheny Plateau, C_site 915 m² | Allegheny Plateau, 876 m² | Gabilan Mesa, C_site 110 m² | Gabilan Mesa, 876 m² | Tennessee Valley, 876 m² |
|---|---|---|---|---|---|
| heads in the study area | 15 | 15 | 631 | 23 | 98 |
| heads in the whole domain | 23 | 24 | 3,377 | 148 | |
| heads per km² of study area | 17 | 17 | 679 | 25 | 49 |
| network cells in the study area | 3,747 | 3,790 | 26,676 | 4,722 | |
| median 1 m area at the head's seed cell (m²) | 10,937 | 10,663 | 228 | 3,546 | |

- Fifteen heads is a small sample for Figure B's density and for reading S-3 at the Allegheny Plateau.
- At Gabilan Mesa and 110 m² the heads sit in rows along the valley sides at a spacing of a few tens of meters (Figure 2, right). They mark the side slopes, not channel heads.

**Table 6. S_c from the lidar by the E*–R* method (Addendum 26 section 2.2).** Hillslope length and relief are traced from the crest cells to a network; with no mapped heads, the primary network is the lidar's own under C_site.

| network the hillslopes are traced to | Allegheny Plateau: S_c (68 %) | hillslope length, relief (m) | E* | Gabilan Mesa: S_c (68 %) | hillslope length, relief (m) | E* |
|---|---|---|---|---|---|---|
| **lidar network under C_site (primary)** | **0.288** (0.282 to 0.298) | 206, 45 | 20.5 | **0.539** (0.507 to 0.570) | 80, 21 | 3.3 |
| lidar network under 876 m² | 0.288 (0.282 to 0.298) | 205, 44 | 20.5 | 0.391 (0.364 to 0.418) | 135, 38 | 7.7 |
| cells with A ≥ 10³ m² | 0.312 (0.299 to 0.327) | 102, 24 | 9.6 | 0.549 (0.517 to 0.579) | 92, 31 | 3.8 |
| cells with A ≥ 10⁴ m² | 0.290 (0.280 to 0.302) | 167, 36 | 16.0 | 0.466 (0.441 to 0.489) | 114, 36 | 5.3 |

- Allegheny Plateau: 512 of the 662 crest cells reach the primary network inside the domain. E* of 20 is far onto the part of the curve where relief is set by S_c alone, so the fit returns the mean hillslope gradient (0.23) scaled up a little. The lidar's median gradient at 100 m² is 0.29. A steady surface cannot be steeper than S_c anywhere, so I expect the nonlinear split model not to reach 0.29 on the lidar's network; the directive's fallback (the lowest S_c it can reach) would then set S_c.
- The minimum channel area (k_s/S_c)^(1/m) is 5,234 m² at the Allegheny Plateau and 10 m² at Gabilan Mesa. The first would trim the network; the second trims nothing.
- Gabilan Mesa: S_c depends on the threshold through the network, 0.54 at 110 m² and 0.39 at 876 m².

#### P0-3.6 Field values as they stand, and cost

**Table 7.** Values Part A would use if nothing is changed.

| | U (m/yr) | m | n | K₀ | D (m²/yr) | S_c | C_site (m²) | sensitivity C (m²) |
|---|---|---|---|---|---|---|---|---|
| Allegheny Plateau | 5.5 × 10⁻⁵ | 0.53 | 1 | 2.04 × 10⁻⁶ | 0.0100 | 0.288 | 915 | 876 |
| Gabilan Mesa | 1.47 × 10⁻⁴ | 0.23 | 1 | 1.60 × 10⁻⁴ | 0.0124 | 0.539 | 110 | 876 |

**Cost estimate for Parts A and B, scaled from TTV** (3.15 million cells: nonlinear first solve with the a37-2 ladder 2.8 core-hours, later passes 0.4 to 2.3, about 12 for a 10-pass loop; linear 20-pass loop 0.1; AD solve under 0.1; peak memory 14 GB). I scaled by cells to the power 1.3.

| | cells ÷ TTV | AD | linear loop | nonlinear loop, 10 passes | measures and figures |
|---|---|---|---|---|---|
| Allegheny Plateau | 0.40 | under 0.1 | under 0.1 | about 4 | 1 |
| Gabilan Mesa | 1.80 | 0.2 | 0.3 | about 26 (peak memory about 30 GB) | 2 |

Total about 35 core-hours against the guard of 80. My last two estimates of nonlinear solves were low by factors of 2 to 4 (Addendum 37), and both sites differ from TTV in ways that matter for convergence (S_c near the lidar's own gradients at the Allegheny Plateau; eight times the network at Gabilan Mesa under 110 m²). The Gabilan Mesa nonlinear loop could pass 40 core-hours alone, in which case the directive's rule applies (pass 0 and pass 1 only).

### P0: 4. Where it is weak

- The threshold has no validated basis at either site (section 3.4).
- The Gabilan Mesa domain is not made of whole basins (section 3.1).
- θ at the Allegheny Plateau is one of several values between 0.38 and 0.55 that the same lidar gives, and its interval is not informative.
- k_s leaves out the channel cells with no drop on the filled lidar (22 % and 12 %).
- The 3DEP grid stands in for the original PAMAP tile at the Allegheny Plateau. Addendum 17 measured 3DEP against PAMAP on these footprints (k_s 0.96 ×, hilltop curvature 0.65 ×).
- S_c by E*–R* rests on a network that itself depends on the unvalidated threshold.
- One job failed after computing everything, at the figure step (my bug in the name of a saved array). It was fixed and rerun; the numbers of the two runs are the same.

### P0: 5. Decisions needed before Part A

1. **Threshold.** The rule fails at TTV. Options: (a) use 876 m² at both sites as the primary and drop the rule (my recommendation: it is the only field-calibrated value, it changes nothing at the Allegheny Plateau, and at Gabilan Mesa it gives 23 heads in place of 631); (b) keep the rule's values and carry the failure as a caveat; (c) a different lidar-only rule, to be written and checked on TTV first.
2. **Gabilan Mesa domain.** Options: (a) keep the 5.66 km² domain with the cut north edge as a no-flux edge; (b) hold the trunk stream's cells inside the tile at the lidar's elevations and keep only the side basins that drain to it in the tile, which gives a domain of about the tile's size made of whole basins (my recommendation; it departs from Addendum 23's outlet rule); (c) another GM tile with no trunk.
3. **Concavity at the Allegheny Plateau.** 0.53 as fitted, or Perron's 0.37 (the fit at A ≥ 10³ m² gives 0.38, and at 0.37 the lidar's K₀ is 0.95 × Perron's K).
4. **S_c at the Allegheny Plateau.** Start from 0.288 and take the lowest reachable value, as the directive says, or set it another way. With decision 1(a) nothing changes here (0.288 on both networks).
5. **D at the Allegheny Plateau** stays Perron's 0.010 by the directive; the check says 0.0033. Flagged, no change proposed.

### P0: Appendix A. Choices made

1. Tiles: AP Tile 1 and GM Tile 2, from the Figure 1 caption of the manuscript.
2. Grids: Addendum 15 stage B full-site 1 m grids (`grid_AP`, 3DEP, EPSG:6346; `grid_GM`, NCALM, EPSG:32610). The AP footprint is `AP1_3dep`'s.
3. Domain: `a23_domain.build_domain` with the tile square in place of the M&D polygon. Outlets: tile cells with A ≥ 10⁴ m² whose D8 receiver is outside the tile. The read window starts at the tile plus 1,500 m and doubles until no domain cell is on its edge (3,000 m was needed at Gabilan Mesa). The stored box is the bounding box of the domain and the tile.
4. θ: `lemcvt.measure.concavity.fit_chi` (per-basin χ–elevation lines through the outlet, total squared residual minimized on a 0.01 grid, 200-draw basin bootstrap) on the network with A ≥ 10⁴ m². The directive does not give the area; I used the area of the outlets and of the k_s measure, and report 10³ m² beside it.
5. k_s: cells of the study area with A ≥ 10⁴ m², not held, with a receiver; S the drop to the D8 receiver over the step length; k_s = exp(mean(ln S + θ ln A)); cells with S ≤ 0 left out and counted.
6. D check: Addendum 23's crest set (hilltop set on the A ≥ 10³ m² network, slope at most 0.4, at least 5.5 m from the network, 10 m road buffer from TIGER 2024, convex, no segment filter), 11 m curvature window, 2,000-draw segment bootstrap.
7. Slope against area: `a35_compute` functions unchanged (study area, own filled D8 area, steepest drop to a neighbor, 0.1-decade bins of at least 50 cells, 2 m Gaussian smoothing, the Addendum 35 lidar check).
8. Threshold rule: x = log₁₀ of the bin's mid area, y = log₁₀ of the median slope; continuous two-segment line fitted by least squares for every break on a 0.01 grid leaving at least three bins on each side; the break with the smallest residual is A_t. All bins are used, unweighted.
9. S_t: the binned median interpolated in log–log at A_t (the directive's "lidar median slope at A_t"); the fitted line's value is reported beside it.
10. TTV validation: the same function on the stored bins of Addendum 35 (`sa/sa.json`), nothing recomputed.
11. Heads: `a27_heads.mask_from_surface` at 12 m blocks on the full-site lattice, counted inside the study area.
12. S_c: `a26_erstar.network_result` unchanged; crest cells of item 6 inside the study area; primary network the lidar's under C_site.
13. Every rule above was fixed in `a38_common.py` before the site job ran. The TTV check was run first and its failure was known before the site numbers were read.

### P0: Appendix B. Files, jobs, accounting

Scripts `reports/v2/scripts/a38_common.py`, `a38_part0.py`. Figures `reports/v2/figures/a38/fig_P0_*.png`. Outputs `<run>/ttv_threshold.json`, `<run>/{AP,GM}/{domain.npz, domain.json, part0.json, sa_hist.npz, erstar_pixels.parquet}`. Job script `$SCRATCH/lemcvt_jobs/a38/a38_part0.sbatch`.

| job | what | state | elapsed | CPUs | core-seconds |
|---|---|---|---|---|---|
| 56178983 | Part 0, both sites | failed at the figure step | 0:04:42 | 4 | 1,128 |
| 56179516 | Part 0, both sites, rerun | completed | 0:04:42 | 4 | 1,128 |

Total 0.63 core-hours on `serc` (estimate printed: 2). Peak memory 5.2 GB. The TTV threshold check (a least-squares fit on 58 numbers) and two small reads of the stored arrays were also run on a login node while testing.
