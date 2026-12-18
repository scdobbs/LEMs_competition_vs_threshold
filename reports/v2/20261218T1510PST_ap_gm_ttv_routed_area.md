# The routed-area slope–area measure at three sites (Addendum 39, paste a39-2)

Paste a39-2 (quoted in appendix D) continues directive `reports/directives/2026-12-18T0840PST_v2_addendum_39_ap_gm_sc_test_and_dip.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. No package change; no earlier addendum's file or output changed, the Addendum 35 paper figures included.
Run directory: `$GROUP_HOME/lemcvt_results/20261218T163401Z_a39_ap_gm_sc/routed/`. No solves.

## 1. Summary

1. **Under routed-area the dip is gone at all three sites.** Reading R-1 holds: the nonlinear split model's medians at 398 to 631 m² are within 13 % of its neighboring bins everywhere (within 3 % at Tennessee Valley and the Allegheny Plateau).
2. **The lidar's curve does not stay put.** Reading R-2 fails at all three sites: 18, 25 and 31 of the lidar's 37 bin medians below 10⁴ m² move by 5 % or more, by up to 58 % at Gabilan Mesa.
3. **At Tennessee Valley the order holds.** Reading R-3 holds: below 10⁴ m² the factors are 1.18 (nonlinear), 1.52 (linear) and 6.5 (AD).
4. **Allegheny Plateau: the nonlinear factor is now below the linear one** (1.28 against 1.32; it was 1.35 against 1.16). **Gabilan Mesa: it moves toward it but stays above** (1.37 against 1.33; it was 1.43 against 1.22).
5. **Most of the change in order comes from the linear split model getting worse, not the nonlinear one getting better.** The routed-area factors are close to the stored 1 m ones.
6. Figure A is redrawn for the three sites and AP Figure D is redrawn without the gray band. Cost: 0.26 core-hours.

## 2. State check

- At the start: `v2.3-tiles` = origin at `6cf6b0b` (the Addendum 39 report); no job running.
- The measure: drainage area from `fill_and_route` on each surface's own unsmoothed 1 m grid; slope the steepest slope of the 2 m-smoothed surface. The same rule for every surface, the lidar included. Cells, bins and factors as before.
- The script recomputes the 2 m version beside it and stops unless its bins equal the stored ones. They do, for all 15 surfaces.
- Routed-area has the stored 1 m version's area and the stored 2 m version's slope. Its factors below 10⁴ m² sit close to the 1 m ones in most rows.

## 3. Tables

### 3.1 Slope–area factors

Three versions side by side: the current 2 m version (stored), routed-area (new), the 1 m version (stored).

**Table 1. Tennessee Valley.**

| surface | A < 10⁴ m²: 2 m | routed-area | 1 m | A ≥ 10⁴ m²: 2 m | routed-area | 1 m |
|---|---|---|---|---|---|---|
| AD model | 7.28 | **6.53** | 6.23 | 30.41 | **38.48** | 47.81 |
| linear split | 1.39 | **1.52** | 1.54 | 1.26 | **1.32** | 1.37 |
| nonlinear split | 1.16 | **1.18** | 1.25 | 1.25 | **1.30** | 1.35 |

**Table 2. Allegheny Plateau.**

| surface | A < 10⁴ m²: 2 m | routed-area | 1 m | A ≥ 10⁴ m²: 2 m | routed-area | 1 m |
|---|---|---|---|---|---|---|
| AD model | 12.69 | **11.52** | 12.00 | 46.54 | **39.04** | 57.27 |
| linear split | 1.16 | **1.32** | 1.32 | 1.28 | **1.25** | 1.10 |
| nonlinear split | 1.35 | **1.28** | 1.26 | 1.13 | **1.11** | 1.19 |
| nonlinear split, D 0.0033 (row only) | 1.16 | **1.14** | 1.13 | 1.22 | **1.16** | 1.22 |
| nonlinear split, S_c 0.312 test (row only) | 1.33 | **1.28** | 1.23 | 1.21 | **1.17** | 1.21 |

**Table 3. Gabilan Mesa.**

| surface | A < 10⁴ m²: 2 m | routed-area | 1 m | A ≥ 10⁴ m²: 2 m | routed-area | 1 m |
|---|---|---|---|---|---|---|
| AD model | 5.78 | **4.80** | 4.81 | 22.83 | **22.13** | 25.50 |
| linear split | 1.22 | **1.33** | 1.23 | 1.12 | **1.35** | 1.05 |
| nonlinear split | 1.43 | **1.37** | 1.37 | 1.11 | **1.09** | 1.11 |
| nonlinear split, S_c 0.561 test (row only; pass 1, flagged) | 1.21 | **1.32** | 1.31 | 1.11 | **1.10** | 1.11 |

What moved:

- The nonlinear split factor below 10⁴ m² falls a little at the Allegheny Plateau and Gabilan Mesa (1.35 to 1.28, 1.43 to 1.37) and barely changes at Tennessee Valley (1.16 to 1.18).
- The linear split factor below 10⁴ m² rises at every site (1.39 to 1.52, 1.16 to 1.32, 1.22 to 1.33).
- The Allegheny Plateau run at D = 0.0033 stays the closest surface there (1.14).
- The Gabilan Mesa S_c test loses its gain: 1.32 against the linear model's 1.33 and the Addendum 38 nonlinear run's 1.37. Reading T-1 of the first Addendum 39 report still holds by 0.01, as before.

### 3.2 Cells that change bins

Cells whose area is between 200 and 10,000 m² in the current 2 m version, and how many of them fall in a different 0.1-decade bin under routed-area.

**Table 4.**

| site | surface | cells in 200 to 10,000 m² (2 m version) | in another bin under routed-area | share | of those, out of the range | cells in the range under routed-area |
|---|---|---|---|---|---|---|
| Tennessee Valley | real landscape | 77,598 | 76,038 | 98 % | 63,673 | 131,507 |
| | AD model | 1,313,574 | 370,299 | 28 % | 100,273 | 1,268,736 |
| | linear split | 23,991 | 17,522 | 73 % | 14,889 | 17,513 |
| | nonlinear split | 35,524 | 16,157 | 45 % | 13,442 | 29,156 |
| Allegheny Plateau | real landscape | 44,057 | 43,385 | 98 % | 37,515 | 70,012 |
| | AD model | 689,233 | 328,480 | 48 % | 47,295 | 666,637 |
| | linear split | 20,093 | 5,788 | 29 % | 4,717 | 17,316 |
| | nonlinear split | 55,973 | 10,024 | 18 % | 7,934 | 53,664 |
| | nonlinear split, D 0.0033 | 17,124 | 6,347 | 37 % | 5,558 | 15,224 |
| | nonlinear split, S_c test | 44,564 | 7,760 | 17 % | 6,073 | 42,377 |
| Gabilan Mesa | real landscape | 23,681 | 22,875 | 97 % | 19,087 | 43,596 |
| | AD model | 364,288 | 150,179 | 41 % | 60,748 | 346,758 |
| | linear split | 6,403 | 4,753 | 74 % | 3,823 | 4,904 |
| | nonlinear split | 12,766 | 4,525 | 35 % | 3,855 | 10,742 |
| | nonlinear split, S_c test | 8,127 | 4,523 | 56 % | 3,903 | 5,876 |

On the lidar almost every cell in the range changes bins (97 to 98 %), and the range holds 1.6 to 1.8 times as many cells under routed-area. The real surface is rough at 1 m, so routing on it and routing on its smoothed copy give very different areas cell by cell. The smooth nonlinear surfaces change least (17 to 45 %).

### 3.3 The dip bins under routed-area

Count; median slope. The last two columns repeat the stored 2 m version.

**Table 5. Tennessee Valley.**

| drainage area (m²) | lidar | nonlinear split | nonlinear ÷ lidar | lidar, 2 m (stored) | nonlinear split, 2 m (stored) |
|---|---|---|---|---|---|
| 200 to 251 | 24,120; 0.364 | 14,995; 0.365 | 1.00 | 14,740; 0.317 | 16,387; 0.358 |
| 251 to 316 | 21,445; 0.359 | 4,798; 0.384 | 1.07 | 9,751; 0.327 | 5,883; 0.334 |
| 316 to 398 | 18,531; 0.350 | 1,446; 0.376 | 1.08 | 8,970; 0.317 | 2,193; 0.248 |
| 398 to 501 | 14,552; 0.340 | 925; 0.376 | 1.11 | 7,834; 0.313 | 1,890; 0.260 |
| 501 to 631 | 11,285; 0.339 | 772; 0.377 | 1.11 | 6,051; 0.315 | 999; 0.257 |
| 631 to 794 | 8,570; 0.329 | 581; 0.375 | 1.14 | 5,570; 0.316 | 855; 0.295 |
| 794 to 1,000 | 6,973; 0.324 | 595; 0.379 | 1.17 | 4,311; 0.334 | 879; 0.334 |

**Table 6. Allegheny Plateau.**

| drainage area (m²) | lidar | nonlinear split | nonlinear ÷ lidar | lidar, 2 m (stored) | nonlinear split, 2 m (stored) |
|---|---|---|---|---|---|
| 200 to 251 | 10,974; 0.284 | 32,916; 0.222 | 0.78 | 11,656; 0.256 | 33,348; 0.222 |
| 251 to 316 | 9,945; 0.287 | 12,142; 0.221 | 0.77 | 6,505; 0.242 | 12,660; 0.221 |
| 316 to 398 | 9,548; 0.278 | 5,322; 0.227 | 0.82 | 4,926; 0.237 | 5,803; 0.226 |
| 398 to 501 | 7,751; 0.280 | 848; 0.223 | 0.80 | 3,937; 0.237 | 1,136; 0.180 |
| 501 to 631 | 7,408; 0.276 | 230; 0.220 | 0.80 | 3,447; 0.238 | 428; 0.139 |
| 631 to 794 | 5,800; 0.268 | 262; 0.225 | 0.84 | 2,568; 0.229 | 350; 0.143 |
| 794 to 1,000 | 4,432; 0.264 | 192; 0.208 | 0.79 | 2,122; 0.249 | 238; 0.173 |

**Table 7. Gabilan Mesa.**

| drainage area (m²) | lidar | nonlinear split | nonlinear ÷ lidar | lidar, 2 m (stored) | nonlinear split, 2 m (stored) |
|---|---|---|---|---|---|
| 200 to 251 | 9,728; 0.361 | 6,536; 0.329 | 0.91 | 5,904; 0.228 | 7,320; 0.326 |
| 251 to 316 | 7,874; 0.352 | 1,516; 0.331 | 0.94 | 3,433; 0.243 | 1,918; 0.324 |
| 316 to 398 | 6,621; 0.362 | 334; 0.302 | 0.84 | 2,921; 0.288 | 639; 0.164 |
| 398 to 501 | 4,904; 0.341 | 236; 0.283 | 0.83 | 2,157; 0.243 | 309; 0.125 |
| 501 to 631 | 3,765; 0.353 | 224; 0.308 | 0.87 | 1,578; 0.264 | 246; 0.238 |
| 631 to 794 | 2,843; 0.355 | 155; 0.303 | 0.85 | 1,364; 0.296 | 211; 0.267 |
| 794 to 1,000 | 1,902; 0.357 | 139; 0.310 | 0.87 | 1,146; 0.292 | 214; 0.283 |

The nonlinear model's medians are now flat across these bins at each site. The lidar's medians are higher than in the 2 m version in almost every one of them: by 4 to 15 % at Tennessee Valley (the last bin falls by 3 %), 6 to 19 % at the Allegheny Plateau and 20 to 58 % at Gabilan Mesa. So the lidar had its own low valley-bottom cells in these bins under the 2 m version, and they have left too.

## 4. Figures

![Figure A (routed-area). Tennessee Valley: slope against drainage area.](figures/a39/fig_pub_A_slope_area_TTV_routed_area.png)

**Figure A, Tennessee Valley, routed-area.** *What it shows:* With area routed on the unsmoothed surface, the nonlinear split model's curve is flat from 100 to 6,000 m² with no dip, close to the lidar; the linear split model is above both; AD is far above.

![Figure A (routed-area). Allegheny Plateau: slope against drainage area.](figures/a39/fig_pub_A_slope_area_AP_routed_area.png)

**Figure A, Allegheny Plateau, routed-area.** *What it shows:* The nonlinear split model's curve has no dip and runs below the lidar under 3,000 m²; the linear split model runs above it from 30 m².

![Figure A (routed-area). Gabilan Mesa: slope against drainage area.](figures/a39/fig_pub_A_slope_area_GM_routed_area.png)

**Figure A, Gabilan Mesa, routed-area.** *What it shows:* The nonlinear split model's curve has no dip and runs below the lidar under 10⁴ m²; the linear split model runs above it from 30 m².

![Figure D (redrawn, no band). Allegheny Plateau landscapes.](figures/a39/fig_pub_D_landscapes_AP_no_band.png)

**Figure D, Allegheny Plateau, redrawn.** *What it shows:* As Addendum 38 Figure D, with the gray band gone from the left profile panel and the right panel titled "Lidar elevation range, true scale (no vertical exaggeration)".

I rendered all four figures and looked at them.

- Tennessee Valley's figure is drawn by the Addendum 35 paper code and the other two by the Addendum 38 code, each unchanged, reading the routed-area tables. Titles and labels are the same as the originals.
- In the Tennessee Valley figure the direct labels keep their Addendum 35 positions. They still sit by their curves; the "AD" label now touches the underside of the AD line at its left end.
- The Allegheny Plateau figure has no dashed line for the D = 0.0033 run (table row only, as directed). The Addendum 38 original had one.
- Figure D: the stored record matches Addendum 38's on window, surfaces, compression, relief, line and view. Only the band and the title changed.
- All are new files in `figures/a39/`. The first Addendum 39 redraw of Figure D (wide band) is still there under its old name.

## 5. The readings

| reading | outcome | numbers |
|---|---|---|
| R-1: the dip is gone | **holds at every site** | nonlinear split medians at 398 to 501 and 501 to 631 m², over the mean of its 200 to 316 and 794 to 1,000 m² bins: Tennessee Valley 1.00, 1.00; Allegheny Plateau 1.03, 1.01; Gabilan Mesa 0.88, 0.95 |
| R-2: the lidar changes little | **fails at every site** | lidar bin medians below 10⁴ m² that move by 5 % or more: 18, 25 and 31 of 37; median move 4.8 %, 8.1 %, 18.8 %; largest +27 %, +35 %, +58 % |
| R-3: the order holds at Tennessee Valley | **holds** | below 10⁴ m²: nonlinear 1.18, linear 1.52, AD 6.5 |

The planner expected all three to hold; R-2 does not. The planner also expected the nonlinear factor below 10⁴ m² to fall toward or below the linear one at the other two sites. It does: below it at the Allegheny Plateau (1.28 against 1.32), toward it at Gabilan Mesa (1.37 against 1.33, gap 0.05 from 0.21).

The rows-only runs also pass R-1: Allegheny Plateau D = 0.0033 0.87, 0.91; Allegheny Plateau S_c test 1.04, 1.03; Gabilan Mesa S_c test 0.97, 0.97.

Where the lidar moves (R-2):

- **Under 20 m²** the medians rise at every site (up to +27 %, +35 %, +24 %).
- **From 100 to 1,500 m²** they rise again (up to +15 %, +19 %, +58 %).
- **Between about 20 and 100 m²** they change least (within 10 %).
- **Above 2,000 m²** single bins move either way (−29 % at 5,000 m² at the Allegheny Plateau, −33 % at 2,000 m² at Gabilan Mesa).

## 6. Where it is weak

- **R-2 fails, so routed-area is a different measure of the lidar and not only a fix for the models.** The factors in section 3.1 compare each model with a lidar curve that has itself moved. I did not change the measure further.
- **The change in order at the Allegheny Plateau is mostly the linear split model getting worse** (1.16 to 1.32); the nonlinear model improves by 0.07. The same is true at Tennessee Valley (linear 1.39 to 1.52).
- **Gabilan Mesa's linear split factor above 10⁴ m² jumps to 1.35** (1.12 in the 2 m version, 1.05 in the 1 m version). I did not find out why.
- **"The same routing the steady solve uses" is my reading:** each surface is routed on itself with the routine that made the lidar's stored area. The solves use the lidar's area field on every surface. Using that one field for all surfaces would be a third measure; I did not compute it.
- **The slope is from the smoothed surface and the area from the unsmoothed one,** so a cell's slope and area no longer come from the same surface.
- **R-1's reference is the mean of three bin medians** (200 to 251, 251 to 316, 794 to 1,000 m²). Averaging the first two before the third changes the ratios by about 0.01 and no outcome.
- **The dip bins hold few model cells** (139 to 334 at Gabilan Mesa above 316 m²).
- **The Gabilan Mesa S_c test row is pass 1 of a loop that stopped,** as in the first report.

## 7. Appendices

### A. Every choice

1. Area: `a23_common.fill_and_route` on the surface's own unsmoothed 1 m grid with everything outside the domain missing. This is the stored 1 m version's area.
2. Slope: `a35_compute.steepest_slope` of the surface after `gaussian_smooth_nan` with sigma 2 m. This is the stored 2 m version's slope.
3. Cells: the study area inside the domain with a finite area and a smoothed slope above zero. Because the slope test uses the smoothed slope, bin counts differ slightly from the stored 1 m version (for example 10,974 against 10,909 at the Allegheny Plateau lidar, 200 to 251 m²).
4. Bins (0.1 decade, at least 50 cells) and factors: `a35_compute.binned` and `table_numbers`, unchanged.
5. Bin change: counted over cells valid in both versions whose 2 m-version area is at least 200 and under 10,000 m². A cell "changes bins" if its 0.1-decade bin differs.
6. Surfaces: Tennessee Valley from `a35_compute.surfaces` (lidar, AD, linear split pass 20, nonlinear split pass 5). The other sites from `a38_measure.surfaces` (lidar, AD, scored passes of the linear and nonlinear split, D = 0.0033 at the Allegheny Plateau) and the Addendum 39 S_c test (scored pass).
7. R-1: bins 398 to 501 and 501 to 631 m² against the mean of the medians of bins 200 to 251, 251 to 316 and 794 to 1,000 m²; tolerance 15 %.
8. R-2: every lidar bin wholly below 10⁴ m² present in both versions (37 at each site); routed-area median over 2 m median; "less than 5 %" for every bin.
9. R-3: "far above" is not given a number; AD is 4.3 × the linear factor.
10. Figures: the earlier figure functions are called unchanged with their input path, output folder and file name redirected in memory. File names end `_routed_area`; Figure D ends `_no_band`.
11. Figure D: the band is removed after the Addendum 38 code draws it; nothing else is touched but the right panel's title.
12. Tables and readings are printed from the stored JSON by `a39_routed.py --tables`.

### B. Code and run ids

- Code: `reports/v2/scripts/a39_routed.py`, `a39_routed_figs.py`. The job ran from the working tree at `6cf6b0b` with these two scripts not yet committed; they are committed with this report.
- Outputs: `20261218T163401Z_a39_ap_gm_sc/routed/<site>/{sa.json, hist.npz}`, `routed/readings.json`, `pub/figs_A_routed_<site>.json`, `pub/figs_D_AP_no_band.json`.
- Read, not changed: `20261217T165125Z_a38_ap_gm`, `20261210T183455Z_a35_ttv_slope_area_heads_map`, the Tennessee Valley scorecard and Addendum 25 surfaces.

### C. Slurm accounting

Partition `serc`, no `--account`. Estimate printed before submission: about 20 minutes on 2 CPUs, 0.7 core-hours; time limit 40 minutes; guard 2 core-hours.

| job | what | state | elapsed | CPUs | core-hours | peak memory |
|---|---|---|---|---|---|---|
| 56368769 | routed-area tables at three sites, four figures | completed | 0:07:41 | 2 | 0.26 | 3.0 GB |

### D. Paste a39-2

> Paste a39-2 (continues Addendum 39). Same branch, run directory and standing rules as Addendum 39. Code reports/v2/scripts/a39_*.py, figures reports/v2/figures/a39/. Do not change any earlier addendum's files or outputs, including the Addendum 35 paper figures.
>
> Why: your Addendum 39 report showed that the dip near 400 to 500 m² comes from the 2 m smoothing shifting the flow line off the model's one-cell channel thread, so valley-bottom cells get local drainage area but keep the trunk slope. That is a measurement effect, and it sits inside the slope–area factors we quote, including Tennessee Valley's paper Figure A. Fix the measure, then redraw.
>
> 1. New slope–area measure (call it "routed-area").
>    - Drainage area: from steepest-descent routing on the UNSMOOTHED 1 m surface, the same routing the steady solve uses.
>    - Slope: the 2 m-smoothed steepest slope, as now.
>    - Apply the same rule to every surface, the lidar included.
>    - Report how many cells in 200 to 10,000 m² change bins against the current 2 m version, per surface.
>
> 2. Surfaces:
>    - Tennessee Valley: the stored Addendum 35 lidar, AD, linear split and nonlinear split.
>    - Allegheny Plateau and Gabilan Mesa: the stored Addendum 38 lidar, AD, linear split and nonlinear split (scored passes).
>    - Table rows only, no figure: the Allegheny Plateau run at D 0.0033 and the two Addendum 39 S_c test runs.
>
> 3. Table per site: the slope–area factors below and above 10^4 m², in three columns side by side: current 2 m version (stored), routed-area, and 1 m (stored). Repeat the dip bins (200 to 1,000 m², bin medians) for the lidar and the nonlinear split under routed-area.
>
> 4. Figure A redrawn under routed-area for all three sites, in the Addendum 35 style for Tennessee Valley and the Addendum 38 style for the other two. Same titles. Save as new files in figures/a39/; do not overwrite. Render, look and say so.
>
> 5. Figure D, Allegheny Plateau: remove the gray band from the left profile panel. Retitle the right panel "Lidar elevation range, true scale (no vertical exaggeration)". American spelling ("gray"). Nothing else changes. Render, look and say so.
>
> Readings (written now):
> - R-1: under routed-area the dip is gone. At every site, the nonlinear split model's medians at 398 to 631 m² lie within 15 % of the mean of its own 200 to 316 m² and 794 to 1,000 m² bins.
> - R-2: the lidar's curve changes little. Its factor-relevant bin medians below 10^4 m² move by less than 5 %.
> - R-3: at Tennessee Valley the order holds. Below 10^4 m² the nonlinear split's factor stays below the linear split's, and AD stays far above both.
> - Planner's expectation: R-1 to R-3 hold. At the Allegheny Plateau and Gabilan Mesa the nonlinear factor below 10^4 m² falls toward or below the linear one.
> - If R-1 fails, say which cells still make the dip, and do not change the measure further.
>
> Cost: no solves. Print an estimate; guard 2 core-hours.
>
> Report: reports/v2/<YYYYMMDDTHHMM>PST_ap_gm_ttv_routed_area.md. Outline: plain summary (at most 6 lines), state check, the tables, the figures, R-1 to R-3 held or not, where it is weak, appendices (every choice, run ids, Slurm accounting). Stop. Commit on v2.3-tiles; do not merge or tag.
