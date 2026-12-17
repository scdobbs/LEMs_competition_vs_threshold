# Allegheny Plateau and Gabilan Mesa at field values (Addendum 38): Part 0, the set-up

Directive `reports/directives/2026-12-17T0900PST_v2_addendum_38_ap_gm_field_value_figures.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. No package change; no earlier addendum's file or output changed.
Run directory: `$GROUP_HOME/lemcvt_results/20261217T165125Z_a38_ap_gm/`.

**This is the Part 0 stop. No model was solved. Sections 4 to 6 of the directive's outline (results, the summary figure, the readings S-1 to S-4) are not written yet.**

## 1. Summary

1. **The head-threshold rule fails its check on Tennessee Valley.** On TTV's 2 m-smoothed lidar the rule gives C = 3,318 m², 3.8 × the field threshold of 876 m² (the planner expected within a factor of two) and 7.3 × the self-calibrated 453 m².
2. **The rule's values at the two sites are 915 m² (Allegheny Plateau) and 110 m² (Gabilan Mesa).** At Gabilan Mesa 110 m² puts 631 heads in the 1 km² study area, lined along the valley sides; these are not channel heads. At 876 m² the lidar has 23 heads there. At the Allegheny Plateau both thresholds give 15 heads.
3. **The Gabilan Mesa domain is large and is cut by the edge of the lidar.** A trunk stream crosses GM Tile 2, so the domain is 5.66 km², 84 % of it outside the tile, and it runs along the north edge of the lidar grid for 1.2 km.
4. **The Allegheny Plateau domain is 1.25 km² and the ground in it is visibly reworked** (benches and roads on the valley sides, Figure 1).
5. **Concavity from the lidar is poorly fixed at the Allegheny Plateau:** 0.53 with a 68 % interval of 0.00 to 0.53 (five basins). At Gabilan Mesa it is 0.23 (0.23 to 0.30). Perron et al. have 0.37 and 0.35.
6. **Perron's D agrees with the hilltop curvature at Gabilan Mesa (1.02 ×) and not at the Allegheny Plateau,** where the curvature gives 0.0033 m²/yr against Perron's 0.010.
7. **S_c from the lidar: 0.29 at the Allegheny Plateau, 0.54 at Gabilan Mesa.** 0.29 is the lidar's own typical hillslope gradient there, so a steady nonlinear solve at that value is unlikely to be reachable.
8. **Cost so far 0.6 core-hours. Part A and B estimate: about 35 core-hours** (section 3.6), most of it the Gabilan Mesa nonlinear loop.
9. **Four decisions are needed before Part A** (section 5): the threshold, the Gabilan Mesa domain, the concavity at the Allegheny Plateau, and S_c at the Allegheny Plateau.

## 2. State check

- At the start: `v2.3-tiles` = origin at `78beb90`; no job running.
- The original paper's Figure 1 caption names "AP Tile 1" and "GM Tile 2". Those are the tiles used. No selection by closeness was needed.
- **The Allegheny Plateau grid is not the original tile's.** The original AP tile 1 is PAMAP lidar on 0.975 m cells with elevations in feet. The study area here is the same footprint on the 1 m 3DEP grid (registered as `AP1_3dep` in Addendum 15), read from the full-site 3DEP grid. Gabilan Mesa uses the original NCALM 1 m grid.
- The full-site 1 m grids (filled, D8, area) of Addendum 15 stage B exist for both sites, so the Addendum 23 route applies unchanged.
- TIGER 2024 road files for both counties are in the data store and were used for the hilltop set.
- Where this file and the directive differ, it is listed in appendix A (items 3, 4 and 9).

## 3. Part 0

### 3.1 Domains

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

### 3.2 Concavity, k_s and K₀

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

### 3.3 D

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

### 3.4 The head threshold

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

### 3.5 The lidar's own heads, and S_c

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

### 3.6 Field values as they stand, and cost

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

## 4. Where it is weak

- The threshold has no validated basis at either site (section 3.4).
- The Gabilan Mesa domain is not made of whole basins (section 3.1).
- θ at the Allegheny Plateau is one of several values between 0.38 and 0.55 that the same lidar gives, and its interval is not informative.
- k_s leaves out the channel cells with no drop on the filled lidar (22 % and 12 %).
- The 3DEP grid stands in for the original PAMAP tile at the Allegheny Plateau. Addendum 17 measured 3DEP against PAMAP on these footprints (k_s 0.96 ×, hilltop curvature 0.65 ×).
- S_c by E*–R* rests on a network that itself depends on the unvalidated threshold.
- One job failed after computing everything, at the figure step (my bug in the name of a saved array). It was fixed and rerun; the numbers of the two runs are the same.

## 5. Decisions needed before Part A

1. **Threshold.** The rule fails at TTV. Options: (a) use 876 m² at both sites as the primary and drop the rule (my recommendation: it is the only field-calibrated value, it changes nothing at the Allegheny Plateau, and at Gabilan Mesa it gives 23 heads in place of 631); (b) keep the rule's values and carry the failure as a caveat; (c) a different lidar-only rule, to be written and checked on TTV first.
2. **Gabilan Mesa domain.** Options: (a) keep the 5.66 km² domain with the cut north edge as a no-flux edge; (b) hold the trunk stream's cells inside the tile at the lidar's elevations and keep only the side basins that drain to it in the tile, which gives a domain of about the tile's size made of whole basins (my recommendation; it departs from Addendum 23's outlet rule); (c) another GM tile with no trunk.
3. **Concavity at the Allegheny Plateau.** 0.53 as fitted, or Perron's 0.37 (the fit at A ≥ 10³ m² gives 0.38, and at 0.37 the lidar's K₀ is 0.95 × Perron's K).
4. **S_c at the Allegheny Plateau.** Start from 0.288 and take the lowest reachable value, as the directive says, or set it another way. With decision 1(a) nothing changes here (0.288 on both networks).
5. **D at the Allegheny Plateau** stays Perron's 0.010 by the directive; the check says 0.0033. Flagged, no change proposed.

## Appendix A. Choices made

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

## Appendix B. Files, jobs, accounting

Scripts `reports/v2/scripts/a38_common.py`, `a38_part0.py`. Figures `reports/v2/figures/a38/fig_P0_*.png`. Outputs `<run>/ttv_threshold.json`, `<run>/{AP,GM}/{domain.npz, domain.json, part0.json, sa_hist.npz, erstar_pixels.parquet}`. Job script `$SCRATCH/lemcvt_jobs/a38/a38_part0.sbatch`.

| job | what | state | elapsed | CPUs | core-seconds |
|---|---|---|---|---|---|
| 56178983 | Part 0, both sites | failed at the figure step | 0:04:42 | 4 | 1,128 |
| 56179516 | Part 0, both sites, rerun | completed | 0:04:42 | 4 | 1,128 |

Total 0.63 core-hours on `serc` (estimate printed: 2). Peak memory 5.2 GB. The TTV threshold check (a least-squares fit on 58 numbers) and two small reads of the stored arrays were also run on a login node while testing.
