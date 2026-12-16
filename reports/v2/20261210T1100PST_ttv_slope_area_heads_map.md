# Tennessee Valley: slope against area, and a map of channel heads (Addendum 35, the two paper figures)

Directive `reports/directives/2026-12-10T1030PST_v2_addendum_35_ttv_slope_area_and_heads_map.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. Stored surfaces only; no solve; no package change; no earlier addendum's file changed.
Run directory: `$GROUP_HOME/lemcvt_results/20261210T183455Z_a35_ttv_slope_area_heads_map/`.

The four surfaces are those of the scorecard report's section 3.4, all at K₀ and Heimsath's D/U of 71 m: the real landscape (1 m lidar); the AD model (Addendum 25 surface `AD_f35_25`); the linear split model on its own network, pass 20; the nonlinear split model on its own network, pass 5, S_c 0.50. Neither split model's network loop had settled.

**Added 10 December, 11:10 PST (paste a35-2).** New section 7: a check of the AD heads against the domain edge (Table 3), George's single-map version of the heads figure (`fig_B1_heads_map_george.png`) and his density version of the slope–area figure (`fig_A1_slope_area_density.png`). Stored results only; no solve. Figures A1 and B1 are kept as they were; the 2 × 2 map is now the supplement figure.

**Added 10 December, 11:25 PST (paste a35-3).** New section 8: the slope–area figure with the lidar's median line, the 67 mapped heads and each model's heads on it (`fig_A1_slope_area_heads.png`, Table 4). Stored surfaces only; no solve. The earlier versions are kept.

**Added 10 December, 12:00 PST (paste a35-5).** New section 9: every head read at the head rule's own 12 m scale and drawn as area against slope (`fig_S_heads_area_slope.png`, Table 5). Stored surfaces only; no solve. Two things differ from what the paste expected: the rule-made heads do move under the snap, and the mapped heads read this way plot mostly below the rule's line.

**Added 10 December, 12:10 PST (Steve's request after a35-5).** New section 10: the same figure with Montgomery and Dietrich's field heads as a density map, the medians of the rule-made heads on top, and our mapped heads taken out (`fig_S_heads_area_slope_md_density.png`). No new reading; the Figure S version is kept.

**Added 10 December, 12:25 PST (paste a35-6).** New section 11: the rule-made heads read without the snap, and the AD model's heads under both head rules, on the field heads' density (`fig_S_heads_md_density_final.png` for the paper, `fig_S_heads_md_snap_compare.png` for the supplement, Table 6). Stored surfaces only; no solve.

**Added 10 December, 12:35 PST (Steve's request after a35-6).** New section 12: Figure A1-H with Montgomery and Dietrich's Table 1 field heads in place of the mapped heads (`fig_A1_slope_area_heads_md.png`). Nothing else on the figure changed; no new reading.

**Added 10 December, 12:50 PST (paste a35-7).** New section 13 (the paste says section 12; that number was taken by the field-heads version an hour earlier): the slope–area figure with every element read on the head rule's 12 m blocks (`fig_A1_slope_area_12m.png`, Table 7). Stored surfaces only; no solve. A check, not yet a paper figure. Every earlier figure is kept.

**Added 10 December, 13:00 PST (paste a35-8).** New section 14 (the paste says section 13; that number was taken by paste a35-7): publication versions of the two paper figures (`fig_pub_A_slope_area.png`, `fig_pub_B_field_heads.png`, `fig_pub_AB.png`; vector PDFs in the run directory), one shared style module, and a caption for each. Layout and style only; no number changed. Neither Arial nor Helvetica is installed; the figures use Liberation Sans.

**Added 10 December, 13:30 PST (paste a35-9).** New section 15 (the paste says section 14; that number was taken by paste a35-8): publication versions of the head map (`fig_pub_C_heads_map.png`, a 17.8 cm version and a 2 × 2 supplement) and of the 3D landscapes with one profile (`fig_pub_D_landscapes.png`), in the shared style. Layout and style only; no number changed. On the profile the AD surface sits 6,600 to 6,900 m above the lidar, so the profile's main axis cannot be at true scale; the lowest 250 m is drawn at true scale beside it.

**Added 10 December, 13:50 PST (paste a35-10).** New section 16: Figure D redrawn with the scorecard's terrain colors, each panel on its own elevation range with its own color bar, and the AD surface as it is (no plane removed, height compressed 6.9× to fit). Panel E is unchanged. The earlier version is kept as `fig_pub_D_landscapes_detrended.png`. Layout and style only; no number changed.

**Added 10 December, 14:00 PST (Steve's request after paste a35-10).** Section 17: each surface's 3D elevation field as its own figure, at true vertical scale, nothing compressed.

**Added 16 December, 14:50 PST (paste a35-11).** New section 18: Hergarten's fix with nonlinear creep (Addendum 37's 1 m surface, A_c = 5,000 m², S_c 0.50) added to Figures A, B, C, D and the supplement map, as new files with the suffix `_with_hergarten`. No solve; every earlier figure file is unchanged. Below 10⁴ m² its slope–area medians are within 1.14 × of the lidar's; it has 59 heads, 23 of 67 mapped heads within 50 m, F 0.37; its heads sit on a network it was given (lidar area ≥ A_c), so the head scores are partly by construction.

## 1. Summary

- **SA-1 holds.** Below 10⁴ m² the nonlinear split model's binned median slopes differ from the lidar's by a median factor of 1.16, the linear split model's by 1.39 (table numbers 0.064 and 0.142 in log10).
- **SA-2 holds.** The AD model's median slope is above the lidar's in all 55 shared bins, by a median factor of 7.3 below 10⁴ m² and 30 above it.
- **HM-1 holds.** The static map and the viewer both show 98, 320, 436 and 45 heads (real landscape, AD, linear split, nonlinear split), with the hit rates and accuracies of the directive's section 0.2.
- **The lidar check failed at 1 m**, so Figure A1 uses the surfaces smoothed at 2 m for all four, as the directive prescribes. Both versions of the lidar are in Figure A0, and both sets of table numbers are in Table 1. The readings come out the same either way.
- The viewer is `reports/v2/figures/a35/ttv_heads_map.html`, 12.9 MB. Its own check passes in headless Chromium for the heads and the 50 m matches of all four surfaces.

## 2. State check

- `v2.3-tiles` was 16 commits ahead of `origin/v2.3-tiles` and 0 behind when I started (HEAD `45b668a`). The scorecard report with section 3.4 and the a34c-12 changes is in those commits. The 16 were committed under directives that said commit only; this directive ends with a push, so they go up with this report. The Addendum 2 §5 check on them is clean (appendix C).
- Not mine and left as they were: the uncommitted change to `reports/v2/scripts/a33_figs.py`, the untracked Addenda 30 and 31 files and the untracked report drafts.
- Table 8 of the scorecard report and the stored flow-path distance matrices of all four surfaces were reproduced exactly before anything was drawn (the script stops otherwise).
- One wording point in the directive. HM-1 says the counts "must equal Table 8's check rows". Table 8's check rows are the solved-network heads (434 and 48). The counts of section 0.2 (436 and 45) are Table 8's main rows. I used section 0.2 and the main rows, which is what paste a34c-12 settled.

## 3. Slope against area

### 3.1 The check on the lidar

![Figure A0](figures/a35/fig_A0_lidar_1m_and_2m.png)

**Figure A0.** *What it shows:* At 1 m the real landscape's largest binned median slope (0.41) is in the lowest-area bin, so the hillslope branch does not rise. Smoothed at 2 m the median rises from 0.27 in the lowest-area bin to 0.38 near 35 m² and then falls.

The rule was written into the code before the run: the lidar "rises, peaks and falls" if its largest binned median is not in the lowest-area bin and is at least 1.1 × that bin's median, and the highest-area bin's median is at most 0.5 × the peak. At 1 m the peak is the lowest-area bin (cells with no upslope neighbor, median 0.41), and the medians are flat at 0.35 to 0.36 from 2 to 150 m². The check fails. On the lidar smoothed at 2 m (Gaussian, sigma 2 m, the scorecard's gradient smoothing) the peak is 1.43 × the lowest bin and the last bin is 0.06 × the peak. The check passes. **Figures A1 and A2 use the 2 m-smoothed version of all four surfaces.**

### 3.2 Figure A1

![Figure A1](figures/a35/fig_A1_slope_area.png)

**Figure A1.** *What it shows:* Median slope in bins of drainage area inside the study area, on the surfaces smoothed at 2 m. Below 10⁴ m² the nonlinear split model's medians differ from the real landscape's by a median factor of 1.16, the linear split model's by 1.39 and the AD model's by 7.3; above 10⁴ m² the factors are 1.25, 1.26 and 30.4.

The dashed line is the head rule, S = (876 / A)^½. It meets the lidar's medians near 10⁴ m².

**Observations** (2 m version; medians of 0.1-decade bins).

1. Real landscape. The median slope is 0.27 at 1 m², peaks at 0.38 near 35 m², and stays between 0.21 and 0.33 from 200 m² to 7 × 10⁴ m². It falls from there to 0.024 at 10⁶ m².
2. Nonlinear split model. It rises from 0.25 to 0.39 near 100 m², dips to 0.25 near 350 m², returns to 0.42 near 4,000 m², and then falls along the channel relation. Below 100 m² it runs under the lidar by up to 0.06.
3. Linear split model. It rises from 0.35 to 0.73 near 70 m² (2.0 × the lidar there), drops to 0.38 near 250 m², has a second high of 0.59 near 1,400 m², and joins the nonlinear model's line above 10⁴ m².
4. AD model. Its median is 1.1 to 2.3 below 100 m², climbs to 5.8 near 1,000 m², and stays between 3.6 and 23 above that. It never turns over.
5. Above 10⁴ m² the two split models are nearly the same line. Both are below the lidar from 10⁴ to 10⁵ m² (lidar 0.15 to 0.30, models 0.12 to 0.26) and above it in most bins from 10⁵ m² up (lidar 0.02 to 0.11, models 0.055 to 0.11).

**Table 1. One number per model: the median, over bins present on both the model and the lidar, of |log10(model median slope) − log10(lidar median slope)|.** The same difference as a factor is in parentheses.

| model | 2 m version (used): bins below 10⁴ m² | bins at or above 10⁴ m² | bins where the model's median is above the lidar's | 1 m version: bins below 10⁴ m² | bins at or above 10⁴ m² | bins where the model's median is above the lidar's |
|---|---|---|---|---|---|---|
| AD model | 0.862 (7.28 ×), 37 bins | 1.483 (30.4 ×), 18 bins | 55 of 55 | 0.795 (6.23 ×), 37 bins | 1.679 (47.8 ×), 18 bins | 55 of 55 |
| Linear split model | 0.142 (1.39 ×), 37 bins | 0.099 (1.26 ×), 20 bins | 45 of 57 | 0.188 (1.54 ×), 37 bins | 0.137 (1.37 ×), 20 bins | 43 of 57 |
| Nonlinear split model | 0.064 (1.16 ×), 37 bins | 0.097 (1.25 ×), 21 bins | 25 of 58 | 0.098 (1.25 ×), 37 bins | 0.131 (1.35 ×), 21 bins | 32 of 58 |

The binned values of every surface (cells, 25th percentile, median, 75th percentile, both versions) are in `<run>/figs/table.md` and `<run>/sa/sa.json`.

**Interpretation.**

- The split models' channels are set with K₀, which was read from the lidar's channel profiles, so agreement above 10⁴ m² is partly by construction. The two split models score the same there (1.25 × and 1.26 ×). The test is below 10⁴ m², and there the nonlinear model is closer than the linear one by about a factor of two in the table number.
- The linear model's excess is where its hillslopes are: 1.5 to 2.0 × the lidar between 30 and 150 m². This is the same excess the scorecard measured as a hillslope gradient of 1.51 × the lidar's.
- The nonlinear model's flat top near 0.39 to 0.42 is its slope limit showing through 2 m of smoothing (S_c 0.50).
- Neither split model reproduces the lidar's long plateau from 200 m² to 7 × 10⁴ m². Both begin to fall along the channel relation near 5,000 m², while the lidar holds between 0.21 and 0.30 for another decade of area.

### 3.3 Figure A2

![Figure A2](figures/a35/fig_A2_slope_area_density.png)

**Figure A2.** *What it shows:* Every cell of the study area with a positive slope on the surface smoothed at 2 m, counted in bins of 0.1 decade of area and 0.05 decade of slope; the white points are the medians of the area bins with at least 50 cells, the values drawn in the slope–area figure.

The empty columns at low area are the gaps between whole numbers of 1 m² cells (there is no area between 1 and 2 m²).

## 4. The map of channel heads

### 4.1 Figure B1

![Figure B1](figures/a35/fig_B1_heads_map.png)

**Figure B1.** *What it shows:* Each surface's channel heads and network by the area × slope² rule applied to the surface itself, on the lidar's shaded relief. Within 50 m along the flow paths: real landscape 98 heads, 32 mapped heads hit of 67; AD model 320 heads, 12 mapped heads hit; linear split model 436 heads, 30 mapped heads hit; nonlinear split model 45 heads, 13 mapped heads hit.

**Table 2. The counts on the map and in the viewer against Table 8 of the scorecard report (HM-1).**

| surface | heads, map and viewer | Table 8 | mapped heads hit at 50 m (of 67) | Table 8 | its heads within 50 m of a mapped head | Table 8 | hit rate, accuracy |
|---|---|---|---|---|---|---|---|
| Real landscape | 98 | 98 | 32 | 32 | 34 | 34 | 0.48, 0.35 |
| AD model | 320 | 320 | 12 | 12 | 25 | 25 | 0.18, 0.08 |
| Linear split model | 436 | 436 | 30 | 30 | 59 | 59 | 0.45, 0.14 |
| Nonlinear split model | 45 | 45 | 13 | 13 | 13 | 13 | 0.19, 0.29 |

**Observations.**

1. Real landscape. Its heads sit in the hollows, mostly within one or two hundred meters of a mapped head along the valley.
2. AD model. Its heads are not scattered. Most of them line the western and northern rim of the study area and one ridge in the south, tens of meters apart, with short parallel channels below them. The interior hollows, where most mapped heads are, have few AD heads.
3. Linear split model. Heads fill the hollows and also line the sides of the main valleys, often several to a hollow. It hits nearly as many mapped heads as the real landscape (30 against 32) with 4.4 × as many heads.
4. Nonlinear split model. Its network looks like the real landscape's trunk and first branches, but its channels stop lower: 54 of the 67 mapped heads have no head of this model within 50 m.

### 4.2 The viewer

`reports/v2/figures/a35/ttv_heads_map.html`, 12,890,377 bytes (12.9 MB; limit 25 MB), self-contained.

![Viewer, default view](figures/a35/viewer_default.png)

![Viewer, one mapped head selected](figures/a35/viewer_pick.png)

- Layers: mapped heads; one toggle for each of the four surfaces (its heads, filled within 50 m and open if not, and its network); the study area and domain outline; roads. Only the real landscape is switched on at the start.
- Clicking a mapped head shows, for each surface, the flow-path distance to its nearest head and whether it is hit at 50 m. The table lists the 67 mapped heads with those four distances, sorts on any column, and centers the map on a clicked row.
- Removed: the fitted AD, the D/U 38 m runs, the Addendum 24 finder layers and their controls (threshold, tolerance, variants, crossings, flow lines, valley axes), the snapped and shifted picks, the hollow axes and the profile plot.
- The page does not carry finished heads or networks. It carries each surface's 12 m head statistic and the lidar's 1 m flow directions, and it finds the heads, traces the networks and measures the distances itself. The networks are therefore polylines drawn by the page, not rasters.
- **The page's check passes.** In headless Chromium 120, at 1400 × 900 and at 400 × 800, the page's heads are the same cells as the Python heads for all four surfaces, the counts and 50 m matches are equal (98 / 32 / 34, 320 / 12 / 25, 436 / 30 / 59, 45 / 13 / 13), the network cell counts are equal, and the largest difference in a mapped head's distance is 0.00005 m. No console errors, no network requests. Pan, wheel zoom, the zoom buttons, the click on a head, the table sort and the row click were exercised. Headless Chromium refuses clipboard writes, so the CSV button's copy itself was not verified; the page reported the refusal as designed.
- The page never reads or carries the M&D `channels` or `channel_heads` layers. The outline is the `study_area` polygon.

## 5. The planner's expectations

| expectation | held? | what was found |
|---|---|---|
| The lidar rises to a slope near 0.4 to 0.6 around 10³ m² and then falls | in part | It peaks at 0.38 near 35 m², not near 10³ m², holds between 0.21 and 0.33 to 7 × 10⁴ m² and then falls. At 1 m it does not rise at all. |
| The nonlinear split model follows the lidar on the hillslopes, flattening near its critical slope | yes | Within a factor of 1.16 below 10⁴ m²; flat top at 0.39 to 0.42. It has a dip to 0.25 near 350 m² that the lidar does not have. |
| The linear split model rises higher before turning over | yes | 0.73 near 70 m², 2.0 × the lidar there. |
| AD sits near slope 3 with no clear turnover | in part | No turnover. The level is 1.1 to 2.3 below 100 m² and 3.6 to 23 above 1,000 m², not a constant near 3. |
| In the valleys all three run close together | no | The two split models do (1.25 × and 1.26 × from the lidar). AD is 30 × above. |
| The linear model fills hollows with extra heads | yes | 436 heads, 0.14 accuracy. |
| The nonlinear model leaves many mapped heads without a nearby head | yes | 54 of 67. |
| AD's heads scatter | no | They line the rim of the study area and one southern ridge in rows. |

## 6. Where this is weak

- **Figure A1 is on smoothed surfaces.** The 1 m lidar failed the check, so every surface was smoothed at 2 m before routing and slope. Smoothing changes the models too: the nonlinear model's dip near 350 m² is 0.25 on the smoothed surface and absent at 1 m (0.39 to 0.40 there). The readings do not depend on the choice (Table 1), but the shape of the curves between 200 and 2,000 m² does.
- **The check rule's numbers (1.1 and 0.5) are mine.** The directive gave the shape, not thresholds. The 1 m lidar fails because its peak is the lowest-area bin, which no choice of the two numbers would change.
- **The slope is a one-cell steepest descent.** On the 1 m lidar it is the largest of eight differences of a noisy surface, which biases it upward at small areas. This is the likely reason the 1 m hillslope branch is flat; I did not test it.
- **Both split surfaces are from loops that had not settled** (linear changing 10 to 12 % of network cells a pass, nonlinear 5 %).
- **The AD curve above 10⁵ m² rests on few cells** (51 to 500 a bin) and jumps between 5 and 23.
- **The lidar's own heads score 0.48 and 0.35** under this rule, so the map shows the rule's limits as well as the models'.
- **On the map, networks are drawn over the whole domain but heads only inside the study area.** Channels entering from outside the study area carry no head marker (3 % of the real landscape's network cells inside the study area lie below such heads; about 1 % for the models).
- **The viewer's check compares the page with Python on the same embedded arrays.** It shows the page computes what the Python computes; it is not an independent test of the head rule.

## 7. Paste a35-2: the domain edge, and George's two figures

Stored results of this addendum's run only. Script `reports/v2/scripts/a35b_figs.py`; output `<run>/a35b/`.

### 7.1 Are the AD heads at the domain edge?

**Table 3. Heads inside the study area by their distance to the domain edge.** The distance is straight-line, from the head's 1 m cell to the nearest cell outside the domain. The last row is every cell of the study area, as the share to expect from position alone.

| set | number | within 25 m of the domain edge | within 50 m | within 100 m | median distance to the edge (m) |
|---|---|---|---|---|---|
| AD model heads | 320 | 26 (0.08) | 40 (0.12) | 166 (0.52) | 99 |
| Real landscape heads | 98 | 0 (0.00) | 1 (0.01) | 5 (0.05) | 208 |
| Every cell of the study area (context) | 2,012,633 | 102,162 (0.05) | 221,411 (0.11) | 460,613 (0.23) | 226 |

**Observations.**

1. Half of the AD heads (166 of 320) are within 100 m of the domain edge, against 5 of the real landscape's 98 and 0.23 of the study area's cells.
2. They are not at the edge itself. Within 50 m the AD share (0.12) is the share of all cells (0.11). The excess is between 50 and 100 m: 126 heads, 0.39 of the AD heads, in a band that holds 0.12 of the cells.
3. The real landscape's heads avoid the edge: 1 within 50 m.

**Interpretation.** The rows of AD heads follow the no-flux boundary at a nearly constant distance of 50 to 100 m inside it. That is the pattern of a rule that starts a channel at a fixed distance below a divide, where the divide is the boundary. The rows on the southern ridge and in the east (Figure B1-G) are inside the domain and are not explained by the edge; I did not test what sets them. The added context row is mine.

### 7.2 Figure B1, George's version

![Figure B1-G](figures/a35/fig_B1_heads_map_george.png)

**Figure B1-G.** *What it shows:* The 67 mapped heads, the AD model's 320 heads and the nonlinear split model's 45 heads inside the study area. Within 50 m along the flow paths the AD model hits 12 mapped heads with 25 of its heads near one; the nonlinear split model hits 13 with 13 of its heads near one.

The 2 × 2 map (Figure B1, section 4.1) is kept as the supplement figure. Its panel titles already clear the frames in the committed file (`6d1a31c`); an earlier render in which they overlapped was replaced before the first commit, so the file is not changed here.

### 7.3 Figure A1, George's version

![Figure A1-D](figures/a35/fig_A1_slope_area_density.png)

**Figure A1-D.** *What it shows:* The grey contours are the density of the real landscape's 2,012,512 study-area cells in slope and drainage area; the lines are each model's median slope in bins of area, all on the surfaces smoothed at 2 m. Below 10⁴ m² the nonlinear split model's medians differ from the real landscape's by a median factor of 1.16, the linear split model's by 1.39 and the AD model's by 7.3.

Figure A1 with the points and band (section 3.2) is kept. No number changed.

**Where this version is weak.** A density of cells is dominated by the hillslopes: 98 % of the cells have less than 1,000 m² of area. Above 10⁵ m² no bin holds more than 47 cells, so the lidar's valley branch shows only in the two palest contours and its fall below the split models' lines above 2 × 10⁵ m² cannot be read from this figure. The medians of Figure A1 show it.

**Choices.**

1. The density is the 2D histogram of the 2 m version (0.1 decade of area by 0.05 decade of slope), contoured at 3, 10, 30, 100, 300, 1,000, 3,000, 10,000 and 30,000 cells per bin. The lowest level was added after the first render, in which nothing above 10⁵ m² showed.
2. For drawing only, the three area bins that can hold no whole number of 1 m² cells (between 1 and 4 m²) are filled across from their neighbors, and log10(count + 1) is smoothed over 0.8 bin. The 18 cells outside the histogram's slope range are not in it.
3. The model lines are the binned medians of Figure A1, unchanged. The head-rule line is dropped as asked.
4. Map symbols: mapped heads black circles with a thin white edge; AD heads small red triangles; nonlinear heads green squares with a black edge, drawn over the AD heads and under the mapped heads. Heads are not split into filled and open in this version; the 50 m counts are in the caption.
5. Jobs: 55427721 (40 s) and 55427818 (33 s, the added contour level), 2 CPUs each, 0.04 core-hours.

## 8. Paste a35-3: the heads on the slope–area figure

Script `reports/v2/scripts/a35c_heads_sa.py`; output `<run>/a35c/`. The four 2 m-smoothed surfaces were routed again to read area and slope at the head cells; the stored binned medians were reproduced exactly first.

![Figure A1-H](figures/a35/fig_A1_slope_area_heads.png)

**Figure A1-H.** *What it shows:* On the surfaces smoothed at 2 m: the real landscape's cells (grey) and median slope (black line), each model's median slope (colored lines), the mapped heads (black points; median area 66 m², median slope 0.40), and the median area and slope of each model's own heads with the 25th to 75th percentile (AD 64 m² and 1.36; linear split 87 m² and 1.05; nonlinear split 118 m² and 0.38).

**Table 4. Drainage area and slope at the heads, each read at the head's 1 m cell on the 2 m-smoothed surface named.** The last row is added for comparison and is not on the figure.

| heads | number | drainage area (m²): 25th, median, 75th | slope (m/m): 25th, median, 75th | heads with less than 100 m² of area on that surface |
|---|---|---|---|---|
| Mapped heads, on the lidar | 67 | 25, 66, 206 | 0.32, 0.40, 0.50 | 42 |
| AD model heads, on the AD surface | 320 | 34, 64, 108 | 1.13, 1.36, 3.00 | 234 |
| Linear split model heads, on its surface | 436 | 62, 87, 162 | 0.76, 1.05, 1.31 | 260 |
| Nonlinear split model heads, on its surface | 45 | 90, 118, 156 | 0.33, 0.38, 0.44 | 17 |
| Real landscape's own heads (the rule on the lidar), on the lidar | 98 | 48, 92, 549 | 0.32, 0.41, 0.49 | 53 |

No head has a slope at or below zero, so all 67 mapped heads are drawn.

**Observations.**

1. The mapped heads sit in the densest part of the lidar's cells, at a median slope of 0.40 close to the lidar's median line (0.37 there). Their 1 m areas are small: the median is 66 m², and 42 of the 67 have less than 100 m².
2. The nonlinear split model's heads have nearly the mapped heads' slopes (0.38 against 0.40; quartiles 0.33 to 0.44 against 0.32 to 0.50) at about twice the area (118 against 66 m²).
3. The linear split model's heads are at a median slope of 1.05, 2.6 × the mapped heads', and above its own median line (0.69 at that area).
4. The AD model's heads are at a median slope of 1.36, with a quarter of them above 3.0.
5. The real landscape's own heads under the rule read like the mapped heads in slope (0.41) with a somewhat larger area (92 m²).

**Where this is weak. Read this before using the figure.**

- **The areas at the heads are not source areas.** They are the D8 area of one 1 m cell. On a 1 m grid a hollow's flow is split among several parallel threads, and a head cell holds one thread. Montgomery and Dietrich's source areas for these heads have a median near 7,400 m²; the 1 m cell median here is 66 m². The points therefore show where the head cells fall in the cloud of cells, not the area each head drains. The head rule itself works on 12 m blocks for this reason.
- **A model's head cell is a lidar flow-line cell.** The rule places each head at the largest-area 1 m cell of its 12 m block on the lidar, and the directive asks for the value on the model's own surface. That cell need not be on the model's own flow line. This is the likely reason the linear split model's heads sit above its median line rather than on it; I did not test it.
- **So the horizontal positions of the three model markers are weakly determined** (their quartiles overlap, 34 to 162 m²), while the vertical positions separate the models clearly.

**Choices.**

1. Area and slope at a head are those of its own 1 m cell, with no search window around it.
2. Percentiles are over all of a set's heads; all had a finite area and a positive slope.
3. Whiskers are the 25th and 75th percentiles of area and of slope separately.
4. The lidar median line is broken where a bin was dropped, as in Figure A1; lone bins are drawn as dots.
5. The row for the real landscape's own heads and the count of heads under 100 m² are additions to the table.
6. Job 55428770, 2 CPUs, 3 min 12 s, 0.11 core-hours (estimate 4 min, limit 8 min).

## 9. Paste a35-5: the heads in area–slope space at the head rule's own scale

Script `reports/v2/scripts/a35d_heads_area_slope.py`; output `<run>/a35d/`. Each surface's 12 m blocks were rebuilt with the head rule's own code (`a27_common.md_products`) and reproduce the stored head statistic exactly. Area is the block's drainage area; slope is the rule's slope (over the first 10 m or more up the largest-area donor chain). Their product, area × slope², is the number the rule compares with 876 m².

![Figure S](figures/a35/fig_S_heads_area_slope.png)

**Table 5. Heads read on the 12 m blocks of their own surface, after the snap.**

| heads | number | moved to another block | no flow-path block within 15 m (stays, flagged) | median distance moved (m) | drainage area (m²): 25th, median, 75th | slope (m/m): 25th, median, 75th |
|---|---|---|---|---|---|---|
| Mapped heads, on the lidar | 67 | 16 | 16 | 9.5 | 2,016, 4,032, 7,272 | 0.31, 0.37, 0.45 |
| Mapped heads without the snap (the block each sits in); check, not drawn | 67 | not snapped | not snapped | not snapped | 936, 2,016, 5,544 | 0.32, 0.39, 0.46 |
| Real landscape's own heads (the rule on the lidar), on the lidar | 98 | 20 | 3 | 7.4 | 3,888, 6,048, 9,288 | 0.35, 0.44, 0.53 |
| AD model heads, on the AD surface | 320 | 73 | 246 | 9.2 | 720, 1,008, 1,440 | 1.05, 1.27, 2.85 |
| Linear split model heads, on its surface | 436 | 277 | 121 | 7.8 | 1,728, 2,448, 5,472 | 0.47, 0.90, 1.05 |
| Nonlinear split model heads, on its surface | 45 | 11 | 2 | 8.6 | 5,184, 5,904, 6,480 | 0.40, 0.42, 0.43 |

A head neither moved nor flagged already sits in the flow-path block the snap picks (35 mapped, 75 real-landscape, 1 AD, 38 linear, 32 nonlinear).

**What the figure shows.**

1. The nonlinear split model's heads and the real landscape's own heads have the same median (5,904 m² and 0.42 against 6,048 m² and 0.44). Both sit on the rule's line, inside the cloud of Montgomery and Dietrich's field heads.
2. The linear split model's heads are steeper and smaller (2,448 m² at 0.90), and the AD model's more so (1,008 m² at 1.27). On the AD surface a quarter of the heads sit on 12 m slopes above 2.85.
3. All four medians are on or above the line. That is by construction: these heads are the blocks where the rule is first met.
4. The mapped heads have the same slopes as the real landscape's own heads (0.31 to 0.45 against 0.35 to 0.53) and less area (median 4,032 against 6,048 m²).

**Not as the paste expected.**

1. **The rule-made heads move.** The paste expected none to. The Addendum 24 snap takes the flow path to be the blocks that carry at least 2,000 m². Most model heads sit in blocks below that (only 1 of 320 AD heads and 46 of 436 linear heads are in a flow-path block; 92 of 98 for the real landscape, 39 of 45 for the nonlinear model). A head with such a block beside it within 15 m is pulled onto it: 73 AD heads, 277 linear, 20 real-landscape, 11 nonlinear. Every moved AD and linear head goes to a block with more area (median 288 to 6,624 m² for AD, 1,296 to 4,032 m² for linear). Without the snap the medians are: real landscape 5,112 m² and 0.46; AD 720 m² and 1.27; linear 1,296 m² and 0.99; nonlinear 5,616 m² and 0.43. So the snap doubles the linear model's median area; the order of the four sets is the same either way.
2. **The mapped heads plot mostly below the rule's line.** Of the 64 with a slope, 44 have area × slope² below 876 m² (median 515 m²; 365 m² without the snap). Addendum 31 read the same heads at the largest-area block of the 3 × 3 around each and got a median of 894 m². The nearest block is not the largest-area one, and the reading is that sensitive to it. The label "threshold set from the mapped heads" on the line is the paste's wording; it holds for the largest-area reading, not for this one. 23 of the 64 are inside the field heads' range (805 to 2,977 m²).
3. Three mapped heads have no slope and are not drawn. Each sits in a block with no block upslope of it (area 144 m², one block), and none has a flow-path block within 15 m. They are in the counts and not in the percentiles. The same holds for 2 of the 45 nonlinear heads.

**Choices.**

1. The snap is `a24_common.snap_picks`, unchanged: flow-path blocks carry at least 2,000 m²; among those within 30 m whose along-flow position puts the head beside them, the one nearest measured perpendicular to its flow is taken, if within 15 m.
2. "Moved" means the block read is not the block the head sits in. The distance moved is from the head's 1 m cell to the center of the block read (so it can pass 15 m; the largest is 16.2 m).
3. A head's position is its 1 m cell: the Addendum 28 head cell for a mapped head, the a35 head cell for the others (heads inside the study area).
4. Blocks use the head rule's lattice (offset 9 rows, 7 columns) on each surface with everything outside the domain missing.
5. The field heads and their grey range are drawn as in Addendum 31 (Table 1 of Montgomery and Dietrich; the range is area × slope² between its 5th and 95th percentiles). Only the Table 1 file was read; no layer of `md1989_fig3.gpkg` was opened.
6. Axes follow Addendum 31: slope across, area up.
7. The real landscape's marker is drawn larger and behind the nonlinear model's, because the two medians coincide.
8. The unsnapped medians of the rule-made sets and the counts against 876 m² are in the text because the heads moved; they are not in the table or figure.
9. Jobs 55431354 (28 s) and 55431481 (figure redrawn: slope axis widened to hold the AD whisker, marker sizes, caption count), 2 CPUs each, under 0.03 core-hours together (estimate 3 min, limit 6 min; then 1 min, limit 2 min).

## 10. The field heads as the comparison

Steve asked for the comparison to be Montgomery and Dietrich's field heads alone, as a density map, with each model's median on top and our mapped heads removed, because their Table 1 gives more reliable numbers in area–slope space. Same script (`figure_md`), same stored readings as section 9 (Table 5); nothing was read again.

![Figure S-MD](figures/a35/fig_S_heads_area_slope_md_density.png)

The 63 field heads have median area 7,400 m² (4,800 to 10,350) and median slope 0.47 (0.41 to 0.58).

1. The nonlinear split model's median (5,904 m², 0.42) and the real landscape's own (6,048 m², 0.44) are in the dense middle of the field heads: the density contour through each encloses 36 % and 27 % of the field heads' density.
2. The linear split model's median (2,448 m², 0.90) is at the edge of the field heads: its contour encloses 94 %.
3. The AD model's median (1,008 m², 1.27) is outside them: its contour encloses 99.8 %.

**Choices.**

1. Density: a Gaussian kernel estimate of the 63 heads in log slope and log area (Scott's rule, factor 0.50). The grey steps enclose 25, 50, 75 and 95 % of the estimated density. With 63 points the outer contour's shape is set by a few heads; the heads are drawn as dots so this can be seen.
2. The real landscape's own heads (the rule on the lidar) are kept as the control; they are not mapped heads. The head-rule line is kept, with the label changed to its value, since the mapped heads are no longer on the figure.
3. The medians are the snapped readings of Table 5. Section 9 gives the unsnapped ones; the linear model's unsnapped median (1,296 m², 0.99) is further from the field heads.
4. Axis limits are fixed (slope 0.1 to 4, area 300 to 10⁵ m²); all of the estimated density is inside them.
5. Job 55432923, 2 CPUs, under 0.02 core-hours (estimate 1 min, limit 2 min).

## 11. Paste a35-6: unsnapped heads, and AD under both head rules

Script `reports/v2/scripts/a35e_heads_final.py`; output `<run>/a35e/`. Every head is read at the 12 m block it sits in, on its own surface; for the four earlier sets these are section 9's readings without the snap, reproduced exactly. The Péclet-rule heads (the incision-to-diffusion rule of Addendum 33) were made again with the stored code path; the scorecard's 306 and 360 heads and their stored flow-path distances were reproduced before anything was read.

![Figure S, paper version](figures/a35/fig_S_heads_md_density_final.png)

**Table 6. Heads read at the 12 m block each sits in (no snap), and where each median falls in the field heads' density.**

| heads | number | drainage area (m²): 25th, median, 75th | slope (m/m): 25th, median, 75th | share of the field heads' density enclosed by the contour through the median |
|---|---|---|---|---|
| Real landscape's own heads (area × slope² rule on the lidar) | 98 | 3,600, 5,112, 7,632 | 0.38, 0.46, 0.54 | 35 % |
| Nonlinear split model | 45 | 5,184, 5,616, 6,120 | 0.41, 0.43, 0.44 | 37 % |
| Linear split model | 436 | 1,008, 1,296, 1,728 | 0.90, 0.99, 1.09 | 90 % |
| AD model, area × slope² rule | 320 | 288, 720, 1,008 | 1.05, 1.27, 2.89 | 99.5 % |
| AD model, Péclet rule (calibrated at the mapped heads) | 306 | 864, 1,296, 1,872 | 1.62, 2.03, 3.63 | above 99.9 % |
| Real landscape under the Péclet rule (control, not drawn) | 360 | 432, 576, 864 | 0.31, 0.38, 0.48 | above 99.9 % |

A smaller share means the median is nearer the middle of the field heads (median 7,400 m² and 0.47).

**What it shows.**

1. The nonlinear split model and the real landscape are in the middle of the field heads, as in section 10 (37 % and 35 %).
2. The linear split model is at their steep, small-area edge (1,296 m² at 0.99; 90 %).
3. The AD model is outside the field heads under both rules. The Péclet rule moves its heads to more area (1,296 against 720 m²) but onto steeper ground (2.03 against 1.27), so it is no closer.
4. The control: on the real landscape itself the Péclet rule puts heads at about a tenth of the field heads' area (576 against 7,400 m²) at similar slopes (0.38). So the Péclet rule does not return the field heads' area and slope even on the real surface; the AD model's miss under that rule is not only the model's.

![Figure S, snap comparison](figures/a35/fig_S_heads_md_snap_compare.png)

The snap matters for the linear split model only: its median goes from 2,448 m² and 0.90 (snapped, 94 %) to 1,296 m² and 0.99 (90 %), and its whiskers shrink. The other three medians barely move, and the order of the four sets is the same in both panels.

**Choices.**

1. The Péclet-rule heads use the code of `a33_heads.py` and `a34c_heads.py`: on the AD surface the threshold is R_cal scaled by that surface's own K and D (12.97); on the lidar it is R_cal (569) with the 1 m AD fit's K and D. Heads are those inside the study area.
2. Percentiles are over heads with a slope. Two of the 45 nonlinear heads have none (their block has no block upslope); so the nonlinear 75th percentile of area is 6,120 m² here against 6,048 m² in section 9's text, where those two were kept in the area percentiles.
3. The density and the enclosed shares are computed as in section 10. The area axis now starts at 200 m² (it was 300) so the AD whisker is not cut; the shares did not change at the precision shown.
4. The head-rule line of section 10 is left off both figures: two rules are now shown and the paste does not ask for it.
5. The supplement's left panel is section 10's figure without that line. The legend is at the upper right in both figures.
6. Shares above 99.9 % are written that way, not as 100 %.
7. Jobs 55434439 (26 s) and 55434691 (rerun for the axis and the legend), 2 CPUs each, under 0.04 core-hours together (estimate 4 min, limit 8 min; then 1 min, limit 2 min).

## 12. The slope–area figure with the field heads

Steve asked for a version of `fig_A1_slope_area_heads.png` with Montgomery and Dietrich's Table 1 heads in place of our mapped heads. Script `a35c_heads_sa.py` (`figure(field=True)`); only the black points changed.

![Figure A1-H, field heads](figures/a35/fig_A1_slope_area_heads_md.png)

1. The 63 field heads (median 7,400 m² and 0.47) sit above the real landscape's median slope at their area, along the upper edge of the lidar's cells, where the slope–area curve has turned down.
2. The two split models' median lines pass through the lower part of the field heads between about 3,000 and 15,000 m². The AD model's line is ten times steeper there.

**Where this is weak.** The black points and the model markers are not read the same way. A field head is plotted at its source area and local valley slope as measured in the field. A model marker is still section 8's reading: the 1 m cell of each head on the 2 m-smoothed surface, whose area is not a source area (medians 64 to 118 m²). So the distance between the markers and the field heads on this figure is mostly the difference in reading. The like-for-like comparison is section 11 (Table 6), where the model heads are read on 12 m blocks.

**Choices.**

1. The model markers were left as in Figure A1-H, since the request was to change the heads only. Putting the 12 m-block medians of Table 6 on this figure instead would be a one-line change.
2. Only the Table 1 file was read; no layer of `md1989_fig3.gpkg` was opened.
3. Job 55435030, 2 CPUs, under 0.02 core-hours (estimate 1 min, limit 2 min).

## 13. Paste a35-7: the slope–area figure at the head rule's 12 m scale

Script `reports/v2/scripts/a35f_sa_12m.py`; output `<run>/a35f/`. On each of the four surfaces the head rule's 12 m blocks were built with its own code and reproduce the stored head statistic exactly. Every block whose center is inside the study area was read: 13,975 blocks per surface. A block with no block upslope of it has no slope under the rule and is dropped: 2,963 on the lidar, 417 on the AD surface, 3,178 and 2,308 on the linear and nonlinear split surfaces. Every block of 144 m² is among them, so the smallest area on the figure is 288 m².

![Figure A1, 12 m](figures/a35/fig_A1_slope_area_12m.png)

**Table 7. Table 1's numbers for the 12 m version beside the 2 m version.** The median, over bins present on both the model and the lidar, of |log10(model median slope) − log10(lidar median slope)|; the same difference as a factor in parentheses.

| model | 12 m blocks: bins below 10⁴ m² | bins at or above 10⁴ m² | bins where the model's median is above the lidar's | 2 m version (Table 1): bins below 10⁴ m² | bins at or above 10⁴ m² | bins where the model's median is above the lidar's |
|---|---|---|---|---|---|---|
| AD model | 0.784 (6.09 ×), 15 bins | 1.256 (18.0 ×), 8 bins | 23 of 23 | 0.862 (7.28 ×), 37 bins | 1.483 (30.4 ×), 18 bins | 55 of 55 |
| Linear split model | 0.241 (1.74 ×), 15 bins | 0.086 (1.22 ×), 16 bins | 20 of 31 | 0.142 (1.39 ×), 37 bins | 0.099 (1.26 ×), 20 bins | 45 of 57 |
| Nonlinear split model | 0.058 (1.14 ×), 15 bins | 0.138 (1.37 ×), 16 bins | 15 of 31 | 0.064 (1.16 ×), 37 bins | 0.097 (1.25 ×), 21 bins | 25 of 58 |

**What it shows.**

1. The readings of section 3 hold at 12 m. Below 10⁴ m² the nonlinear split model stays within 1.14 × of the lidar and the linear one is 1.74 × off (SA-1's comparison, same direction, wider gap). The AD model is above the lidar in every shared bin (SA-2's comparison).
2. The lidar's median slope is nearly flat at 12 m: 0.34 at 288 m², 0.38 near 560 m², 0.31 at 9,000 m². The linear split model instead climbs to 0.88 near 2,200 m² before it comes down; that hump is its 1.74 ×.
3. Above 10⁴ m² the nonlinear model reads worse than at 2 m (1.37 × against 1.25 ×). Between 2 × 10⁴ and 7 × 10⁴ m² the lidar's line is made of 26 to 99 blocks a bin and jumps (0.22 to 0.33); both split models run below it there.
4. The field heads sit above the lidar's median slope at their areas, on and above the head-rule line. The real landscape's own heads and the nonlinear model's heads sit among them, at the point where the nonlinear model's line meets the rule line.
5. The linear model's heads (1,296 m², 0.99) sit above that model's own median line (0.72 at that area): its rule-made heads are on the steepest of its small-area blocks. The AD model's heads under both rules lie on the AD line.
6. From about 10⁴ m² up, both split models' lines run along the head-rule line.

**Where this is weak.**

1. With blocks, areas are whole multiples of 144 m². Below 10⁴ m² there are 15 bins where the 2 m version has 37, and the lowest ones hold one or two possible areas each.
2. The grey density is a smoothed estimate. Its small island near 3 × 10⁵ m² and its lower lobe are drawn from few blocks; the black line is the measured thing.
3. About a fifth of the lidar's blocks (the ones with nothing upslope) are not in the figure. They are the crests.

**Choices.**

1. This is numbered section 13 because section 12 already existed.
2. A block is inside the study area if its center cell is inside the study area and the domain.
3. Bins are the 0.1-decade bins of section 3, kept if they hold at least 20 blocks (the paste's value). A line is broken only across a bin that could hold a block area and was dropped; bins that no multiple of 144 m² can fall in are bridged. A lone bin is drawn as a dot.
4. The lidar's density is a Gaussian kernel estimate (Scott's rule) in log area and log slope; the grey steps enclose 25, 50, 75 and 95 % of it. Nothing is drawn below 250 m², the lower edge of the bin holding 288 m².
5. The caption says 144 m² as asked, and adds that such a block has no slope.
6. Head markers are Table 6's readings, unchanged. The control row of Table 6 (the real landscape under the Péclet rule) is not drawn, as the paste lists five sets.
7. The legend is below the panel because eleven entries do not fit inside it.
8. Jobs 55436190 (36 s) and 55436249 (figure redrawn for the 250 m² mask and the caption), 2 CPUs each, under 0.04 core-hours together (estimate 3 min, limit 6 min; then 1 min, limit 2 min).

## 14. Paste a35-8: publication versions of the two paper figures

Style module `reports/v2/scripts/a35_pubstyle.py`; figures `a35g_pub.py`; output `<run>/pub/`. Every value drawn is a stored one: Figure A from `<run>/sa/` (section 3, 2 m version), Figure B from `<run>/a35e/` (Table 6).

![Figures A and B, two columns](figures/a35/fig_pub_AB.png)

Single-column versions: `figures/a35/fig_pub_A_slope_area.png` and `figures/a35/fig_pub_B_field_heads.png` (8.7 cm wide; the combined one is 17.8 cm; all 600 dpi). The vector PDFs are in `$GROUP_HOME/lemcvt_results/20261210T183455Z_a35_ttv_slope_area_heads_map/pub/` and are not committed, because the repository carries no PDFs. Their fonts are embedded as TrueType (checked in the file).

### 14.1 Captions

**Figure A.** **The nonlinear split model reproduces the real landscape's slope–area relation from hillslopes to trunk valleys; the AD model does not.** Median slope against drainage area in 0.1-decade area bins for the 1 m lidar (black) and for the AD (vermillion), linear split (blue) and nonlinear split (green) model surfaces, all at K₀ and D/U = 71 m, inside the Montgomery and Dietrich study area (2.0 × 10⁶ cells of 1 m² per surface). Grey shading is the density of lidar cells, in steps at 3, 30, 300 and 3,000 cells per bin (0.1 decade of area by 0.05 decade of slope). Every surface was smoothed with a 2 m Gaussian before area (D8) and slope (steepest descent) were measured. Bins with fewer than 200 cells are not drawn. The bracket marks the channel range, where the split models' K was set from the lidar's channel profiles, so agreement there is partly by construction. Below 10⁴ m² the nonlinear split model's median is within a factor of 1.16 of the lidar's, the linear split model's within 1.39, and the AD model's is 7.3 times higher.

**Figure B.** **Channel heads of the nonlinear split model plot where field-mapped channel heads do; those of the AD model do not, under either head rule.** Drainage area against local slope at channel heads. Grey shading encloses 50, 75 and 95 % of a kernel density estimate of the 63 field heads of Montgomery and Dietrich (their Table 1; points). Markers are medians and whiskers the 25th to 75th percentiles of the heads that a head rule places on each surface inside the study area: the real landscape (lidar; grey diamond, n = 98), the nonlinear split model (green square, n = 45), the linear split model (blue circle, n = 436) and the AD model (vermillion triangle, n = 320), all under the area × slope² rule at 876 m²; and the AD model under the Péclet rule calibrated at the mapped heads (open triangle, n = 306). Each head is read on the 12 m blocks the head rule uses: the block's drainage area and its slope over at least 10 m upslope. The field heads' values are those measured in the field.

### 14.2 What was done

1. **Font.** Neither Arial nor Helvetica is installed on Sherlock for this account. The figures use Liberation Sans, which is installed and has Arial's letter widths, so the layout will not shift if Arial is substituted. This departs from the paste's fallback (DejaVu Sans); changing `FONTS` in the style module switches it.
2. **Sizes at final size.** Axis labels 7 pt, tick labels 6 pt, direct labels 6.5 pt, panel letters 8 pt bold; nothing is smaller than 6 pt. Axes 0.5 pt, data lines 1.0 pt, whiskers 0.75 pt.
3. **Figure A, colorbar.** Dropped; the four levels are in the caption. At 8.7 cm a colorbar took a tenth of the width.
4. **Figure A, the 200-cell rule.** It drops 16 bins: 3 of the lidar's, 8 of the AD model's, 1 of the linear and 4 of the nonlinear split model's. Eleven are above 10⁵ m². The AD model's other three are at 2.2 × 10⁴, 4.5 × 10⁴ and 7.1 × 10⁴ m²; one nonlinear bin is at 8.9 × 10³ m² (186 cells) and one lidar bin at 8.9 × 10⁴ m² (189 cells). A line runs straight across a dropped bin. The bin at 1 m² is not drawn on any surface. With the rule, the AD line ends at 2.8 × 10⁵ m² and its highest kept median is 6.4, so the slope axis ends at 8.
5. **Figure B, slope axis.** Its ticks are labeled 0.2, 0.5, 1, 2, 5 as plain numbers. The axis spans 1.6 decades and would carry one label as powers of ten.
6. **Figure B, key.** A small key holds the three density steps and the field-head point. Lines and markers are labeled directly in their own color.

### 14.3 The check at final size

I rendered each figure at final size and looked at it, in color and in grayscale (`<run>/pub/*_gray.png`).

- Nothing overlaps: no label touches a line, marker, whisker or point, and the bracket label clears the AD line.
- Every label is readable at 100 %.
- **Grayscale: the three model colors are not distinguishable by tone.** Their gray values are 0.37 (blue), 0.44 (vermillion) and 0.48 (green). In Figure B this does not matter: the shapes and the direct labels carry it. In Figure A the lines are told apart only by their labels and positions, and where the linear and nonlinear lines cross between 2 × 10³ and 10⁴ m² they cannot be told apart in gray. Different dash patterns for the two split models would fix this; the paste did not ask for them, so they are not in.
- The nonlinear model's square partly covers the real landscape's diamond in Figure B, because the two medians nearly coincide. Both remain visible.

**Choices.**

1. This is numbered section 14 because section 13 already existed.
2. Label positions were set by hand after looking at the renders, and are the same in the single and combined versions.
3. Figure B's limits are slope 0.13 to 5 and area 200 to 6 × 10⁴ m² (the paste's "about 0.15"; 0.13 gives the left-hand labels room).
4. The density levels of Figure B are computed on a wider grid than the panel so the enclosed shares do not depend on the axis limits.
5. Figure A's grey steps are powers of ten from 3 cells per bin; the largest smoothed count is 18,800, so four steps cover it.
6. "Real landscape" in Figure B is the real landscape's own heads under the area × slope² rule, as in Table 6.
7. Jobs 55436852, 55436907 and 55437024 (first render, then two redraws for label positions, density levels and whisker caps), 2 CPUs each, under 0.03 core-hours together (estimate 1 min, limit 2 min each).

## 15. Paste a35-9: publication versions of the head map and the 3D landscapes

Script `reports/v2/scripts/a35h_pub_map3d.py`, style `a35_pubstyle.py`; output `<run>/pub/` (`pub_map3d.json` holds every number below). Heads and networks are the stored ones of section 4; the surfaces are the section 3.4 set.

![Figure C](figures/a35/fig_pub_C_heads_map.png)

Figure C at 11.4 cm. The 17.8 cm version is `figures/a35/fig_pub_C_heads_map_wide.png`; the 2 × 2 supplement is below.

![Figure D](figures/a35/fig_pub_D_landscapes.png)

![Supplement: the four head maps](figures/a35/fig_pub_S_heads_map_2x2.png)

The vector PDFs (fonts embedded, 3D panels and hillshades rasterized at 600 dpi inside them) are in `$GROUP_HOME/lemcvt_results/20261210T183455Z_a35_ttv_slope_area_heads_map/pub/` and are not committed.

### 15.1 Captions

**Figure C.** **The AD model places its channel heads in rows along the edge of the study area; the nonlinear split model places them in the hollows, near the mapped heads.** Channel heads in the Montgomery and Dietrich study area (dashed outline), Tennessee Valley, California, on a shaded relief of the 1 m lidar. Black circles: the 67 heads mapped on the lidar. Vermillion triangles: the 320 heads of the AD model. Green squares: the 45 heads of the nonlinear split model. Model heads are where the area × slope² rule (876 m², on 12 m blocks) is first met on each model's own surface, at K₀ and D/U = 71 m. Within 50 m along the flow paths, 12 mapped heads have an AD head and 13 have a nonlinear split head. The square marks the 400 m window of Figure D.

**Figure D.** **At the field's K and D the split models build ridges and valleys of the real landscape's size; the AD model builds a single slope more than 1.6 km high.** (A to D) The same 400 m window of the lidar and of the three model surfaces, seen from the south-east at true vertical scale, colored by height above each panel's lowest point on one color scale. Relief in the window is 169 m (lidar), 114 m (linear split) and 94 m (nonlinear split). The AD surface has 1,658 m of relief in the window; its best-fit plane (gradient 2.97 m m⁻¹, descending toward azimuth 138°) has been removed, which leaves 229 m. Heights above 169 m in B take the top color. (E) Elevation along the line drawn in A (465 m). Left: all four surfaces in meters above the lowest lidar point on the line; the AD surface lies 6,600 to 6,900 m above it. Right: the lowest 250 m with no vertical exaggeration.

**Supplement.** **Each surface's channel heads and network under the same head rule.** (A) the real landscape (lidar), (B) the AD model, (C) the linear split model, (D) the nonlinear split model. Symbols are the surface's heads inside the study area and lines its channel network; black circles are the 67 mapped heads. Each panel gives the number of heads and the number of mapped heads with one of them within 50 m along the flow paths.

### 15.2 The numbers asked for

| surface | relief in the 400 m window (m) | relief along the profile line (m) |
|---|---|---|
| Lidar | 169 | 58 |
| AD | 1,658 (229 after the plane is removed) | 307 |
| Linear split (pass 20) | 114 | 80 |
| Nonlinear split (pass 5) | 94 | 48 |

- **The plane removed from AD:** least squares over the window. Elevation falls 2.00 m per meter eastward and rises 2.20 m per meter northward: a gradient of 2.97 m/m (71.4°) descending toward azimuth 138° (south-east). The residual has 229 m of relief (40 m rms). That is 0.57 of the window, under the paste's 0.6, so it is drawn uncompressed in the same box as the others.
- **The window:** easting 539,680 to 540,080 m, northing 4,190,598 to 4,190,998 m (EPSG:6339), as in the scorecard's Figure 6; view elevation 32°, azimuth −55°, light from the northwest at 45°, as there.
- **The profile line:** from 539,680.5 E, 4,190,598.5 N (the window's south-west corner) to 540,079.5 E, 4,190,837.5 N (on its east edge), 465 m. On the lidar it crosses ridges at 97 and 372 m and valleys at 251 and 416 m, each standing at least 20 m from its neighbors. I chose it from all edge-to-edge lines on a 20 m grid as the one whose weakest ridge is strongest.
- **Head map:** the study area plus 50 m is the whole domain, 1,951 by 1,812 m. At 11.4 cm the scale is 1 : 17,100 and a 3 pt symbol covers 18 m of ground.

### 15.3 What does not follow the paste

1. **Panel E's main axis is not at true scale.** The AD surface is 6,611 to 6,919 m above the lowest lidar point on the line. With no axis break, an axis that holds it compresses the vertical about 18 times, and the lidar and split models are a line along its foot. I kept the paste's datum and its no-break rule, and added the lowest 250 m at true scale as a second axis beside it (the paste's inset, made large enough to read). If you would sooner see the AD profile's shape, the alternative is each surface above its own lowest point on the line; that is a small change.
2. **PyVista and batlow are not installed.** The 3D panels are matplotlib's, lit with its LightSource (checked on a dome: the light is from the northwest), and the color map is cividis.
3. **AD's color saturates.** The shared scale ends at 169 m (the lidar's relief); the top 60 m of the AD residual takes the top color.
4. **Figure C's key is shortened** to "AD heads (320)" and "Nonlinear split heads (45)" so the row fits 11.4 cm.

### 15.4 The check at final size

I rendered each figure at final size and looked at it, in color and in grayscale (`<run>/pub/*_gray.png`).

- **Figure C:** the three symbols are readable and distinct at 3 pt; the muted relief stays behind them. Where an AD row runs along a ridge the triangles touch each other; that is the data. In grayscale the vermillion and the green are the same mid-grey and are told apart by shape only; the mapped heads stay black.
- **Figure D:** the AD panel reads as one smooth trough with no ridges, at the same scale as the others. The panels share one box (234 m tall, to hold the AD residual), so there is white space above the lower surfaces. The profile line on panel A is drawn on top of the surface along its whole length. The true-scale profile reads cleanly; in grayscale the two split-model lines are a similar grey and are told apart by their labels.
- **Supplement:** no label covers a head or the outline after I broke the corner labels into three lines. Networks are widened to 3 m so that they print as thin lines.
- Nothing is smaller than 6 pt.

**Choices.**

1. This is numbered section 15 because section 14 already existed.
2. Hillshade: light from five directions (azimuths 225°, 270°, 315°, 360°, 45°; weights 1, 1.5, 2, 1.5, 1; altitude 60°), stretched between its 0.5th and 99.5th percentiles onto greys 0.62 to 0.98. A first try with four directions at 45° left the south-east-facing slopes flat dark.
3. Symbol sizes in Figure C: mapped heads 3.0 pt, nonlinear squares 2.8 pt, AD triangles 2.6 pt; the same in the 17.8 cm version.
4. Supplement: the real landscape's heads are dark grey diamonds; every panel also carries the mapped heads; scale bar and north arrow in panel A only.
5. The corner counts in the supplement are heads inside the study area and mapped heads hit at 50 m (Table 2).
6. Figure D: a 100 m bar on panel A; one horizontal color bar under the row; panel B's label has the paste's wording with the residual relief added.
7. Jobs 55438224 (2 min 13 s), 55438545 (2 min), 55438746 (1 min 46 s, Figure D only) and 55439158 (maps only), 2 CPUs each, about 0.25 core-hours together (first estimate 8 min, limit 16 min; the redraws were estimated from the first run).

## 16. Paste a35-10: Figure D in terrain colors, AD without detrending

Script `a35h_pub_map3d.py` (`figure_d`, mode "terrain"; the paste a35-9 drawing is mode "detrended"). Same window, view, lighting and panel E as section 15. This replaces Figure D of section 15; that drawing is now `figures/a35/fig_pub_D_landscapes_detrended.png` and is not for the paper.

![Figure D](figures/a35/fig_pub_D_landscapes.png)

**Figure D.** **At the field's K and D the split models build ridges and valleys of the real landscape's size; the AD model builds a single slope more than 1.6 km high.** (A to D) The same 400 m window of the lidar and of the three model surfaces, seen from the south-east and lit from the northwest. Each panel is colored by its own elevation range (color bars in meters). The lidar and the two split models are at true vertical scale; relief in the window is 169 m (lidar), 114 m (linear split) and 94 m (nonlinear split). The AD surface has 1,658 m of relief in the window, and its height is compressed 6.9× to fit. (E) Elevation along the line drawn in A (465 m). Left: all four surfaces in meters above the lowest lidar point on the line; the AD surface lies 6,600 to 6,900 m above it. Right: the lowest 250 m with no vertical exaggeration.

**The numbers asked for.** N = 6.91 (1,658 m drawn as 240 m, which is 0.6 of the window's side). Color-bar ranges:

| panel | color bar, lowest to highest (m) | relief (m) |
|---|---|---|
| A, lidar | 84 to 253 | 169 |
| B, AD | 6,021 to 7,679 | 1,658 |
| C, linear split | 102 to 216 | 114 |
| D, nonlinear split | 102 to 196 | 94 |

**The check at final size.**

- Color: the four panels and their color bars are readable; no tick label is cut and the compression note sits clear of the AD surface. The AD panel reads as one tilted plane crossed by color bands, with no ridges or valleys.
- **Grayscale: elevation cannot be read from the terrain colors.** The map is not ordered in lightness: its middle (yellow) prints lightest and both ends print darker, so in gray a valley floor and a ridge top can have the same tone. The shapes still read from the shading, and the color bars give the ranges, but the color itself carries nothing in a grayscale print. The detrended version (cividis) does not have this problem.
- Panel E is as in section 15.

**Choices.**

1. Color map: matplotlib's `terrain`, as in `a34c_figs.py`, blended with the hillshade in the same way (soft blend). The color bars show the unblended colors.
2. AD's lighting is computed on the compressed surface, as in the scorecard figures, so the shading matches the shape drawn.
3. All four panels still share one box (now 245 m tall, to hold the compressed AD surface), so the three true-scale panels are at the same scale as each other.
4. The 3D panels are about 14 % smaller than in section 15, to make room for a color bar beside each. The figure's size (17.8 by 13.5 cm) and panel E are the same.
5. Each color bar is labeled at its lowest, middle and highest elevation, with "m" above it.
6. The 3D row sits slightly lower than before, since the shared color bar under it is gone.
7. Jobs 55440283 (3 min 41 s, both versions) and 55440575 (redraw for the color-bar labels and the note's position), 2 CPUs each, about 0.25 core-hours together (estimate 4 min, limit 8 min each).

## 17. Each surface as its own 3D figure, nothing compressed

Steve asked for each model's 3D elevation field as an individual figure with nothing compressed. Four files, one per surface, same window, view, lighting and terrain colors as Figure D (section 16). Every file is 8.7 cm wide and draws the 400 m window 6.0 cm across (about 93 m per cm), and the vertical scale equals the horizontal scale in all four, so the four are directly comparable and only the figure heights differ.

| Surface | File | Elevation range (m) | Relief (m) | Relief / window side | Figure height (cm) |
|---|---|---|---|---|---|
| Lidar | `fig_pub_D_single_lidar.png` | 84 to 253 | 169 | 0.42 | 6.4 |
| AD | `fig_pub_D_single_AD.png` | 6,021 to 7,679 | 1,658 | 4.14 | 19.6 |
| Linear split | `fig_pub_D_single_linear_split.png` | 102 to 216 | 114 | 0.29 | 5.8 |
| Nonlinear split | `fig_pub_D_single_nonlinear_split.png` | 102 to 196 | 94 | 0.24 | 5.7 |

![Lidar](figures/a35/fig_pub_D_single_lidar.png)

![AD](figures/a35/fig_pub_D_single_AD.png)

![Linear split](figures/a35/fig_pub_D_single_linear_split.png)

![Nonlinear split](figures/a35/fig_pub_D_single_nonlinear_split.png)

**Caption (all four).** One surface in the 400 m window of Figure D, drawn at true vertical scale. Colors show elevation on the surface's own range (color bar); the bar on the ground is 100 m.

At true scale the AD surface is a single steep face, 1,658 m of relief over 400 m, with its valleys as faint grooves; the other three have relief of 94 to 169 m.

**Choices.**

1. "Individual fields" read as one file per surface; "don't compress anything" read as true vertical scale (vertical exaggeration 1) for all four, with no 0.6 cap and no plane removal.
2. One horizontal scale across the four files (window 6.0 cm corner to corner), so figure height varies with relief. The scale is set by drawing each surface alone, measuring its drawn width in pixels and correcting the zoom.
3. Colors, lighting, view and window as in section 16; each surface on its own color range, since a shared range (84 to 7,679 m) would leave three of the four in one color.
4. Each label carries the relief and "true vertical scale". No panel letters, since these are separate files.
5. Earlier Figure D files are kept unchanged. PDFs and grayscale previews are in the run directory's `pub/` only; the grayscale previews were written but not looked at one by one (same color map as section 16, where elevation is not readable in grayscale).
6. Code `a35i_pub_3d_single.py`; numbers in `pub/pub_3d_single.json`. Job 55441125 failed in 43 s (the starting zoom was 1.54 times too large, which put the AD surface outside the 26 cm measuring square; the starting zoom was corrected); job 55441288 ran in about 2 min on 2 CPUs. Total under 0.1 core-hour.

## 18. Paste a35-11: Hergarten's fix with nonlinear creep added to the paper figures

Scripts `reports/v2/scripts/a35j_hergarten.py` (the measures) and `a35g_pub.py`, `a35h_pub_map3d.py` run with `--with-hergarten` (the figures; without the switch they write the earlier files as before). Style `a35_pubstyle.py`. Output `<run>/hergarten/` and `<run>/pub/`. No solve. No earlier figure file was written or changed.

**The surface.** Addendum 37's 1 m surface for Hergarten's fix with nonlinear creep, A_c = 5,000 m², `solve2/H5000_dx1_last.npz`. The script stops unless the record beside it says: status done, target reached, last step accepted at S_c 0.50 by the direct solver in job 56066561 (paste a37-4), and U, K₀, m and D equal to the Addendum 35 values. All of these hold (U 65 m/Myr, K₀ = U/4.859, m 0.33, D 0.004643 m²/yr, S_c 0.50; 26 Newton iterations, residual 8 × 10⁻¹⁴, 81 cells at the slope limit). The surface lies on the Addendum 35 lattice and is finite on exactly the domain's cells. Its channel cells are the 26,279 domain cells where the lidar's area is at least A_c.

Plain name everywhere: "Hergarten's fix, nonlinear creep". Symbol: reddish purple (#CC79A7), hexagons, solid line.

### 18.1 The numbers

**Slope against area (Figure A).** Same steps as section 3 on the 2 m-smoothed surface (`a35_compute`'s functions; the stored lidar bins were recomputed first and are reproduced exactly).

| surface | below 10⁴ m²: median factor from the lidar | at or above 10⁴ m² | bins where the model's median is above the lidar's |
|---|---|---|---|
| AD model | 7.28 × (37 bins) | 30.4 × (18 bins) | 55 of 55 |
| Linear split model | 1.39 × (37 bins) | 1.26 × (20 bins) | 45 of 57 |
| Nonlinear split model | 1.16 × (37 bins) | 1.25 × (21 bins) | 25 of 58 |
| **Hergarten's fix, nonlinear creep** | **1.14 ×** (37 bins; 0.056 in log10) | **1.26 ×** (21 bins; 0.101) | 36 of 58 |

On the unsmoothed 1 m surface its factors are 1.19 × below and 1.19 × above 10⁴ m² (nonlinear split 1.25 and 1.35). Its line has the dip near 350 to 450 m² that the nonlinear split model has (0.29 against 0.40 at 180 m²). Between 10⁴ and 10⁵ m² it lies above both split models and above the lidar in most bins.

**Heads against the 67 mapped heads (the scorecard's Table 8 form).** Rule and scale as for the other surfaces: area × slope² at 876 m² on 12 m blocks, applied to the surface itself, heads counted inside the study area, distances along the lidar's flow paths. The first four rows are the stored ones.

| surface | heads | hit rate at 50 m (of 67) | accuracy at 50 m | F at 50 m | hit, accuracy, F at 25 m | hit, accuracy, F at 100 m | all-heads misfit (m) | median pair distance (m) |
|---|---|---|---|---|---|---|---|---|
| Real landscape (lidar) | 98 | 0.48 (32) | 0.35 (34) | 0.40 | 0.21, 0.15, 0.18 | 0.64, 0.54, 0.59 | 128 | 81 |
| AD model | 320 | 0.18 (12) | 0.08 (25) | 0.11 | 0.09, 0.02, 0.04 | 0.31, 0.29, 0.30 | 245 | 152 |
| Linear split model | 436 | 0.45 (30) | 0.14 (59) | 0.21 | 0.21, 0.05, 0.08 | 0.72, 0.42, 0.53 | 214 | 117 |
| Nonlinear split model | 45 | 0.19 (13) | 0.29 (13) | 0.23 | 0.10, 0.16, 0.12 | 0.42, 0.64, 0.51 | 232 | 119 |
| **Hergarten's fix, nonlinear creep** | **59** | **0.34 (23)** | **0.41 (24)** | **0.37** | 0.09, 0.10, 0.10 | 0.58, 0.69, 0.63 | 157 | 78 |

The misfit pairs each head of the larger set with its nearest in the other, as in the scorecard: from the mapped heads for the nonlinear split model and Hergarten's fix (fewer than 67 heads), from the surface's heads for the other three.

**Heads read at their 12 m block, unsnapped (Table 6's reading; Figure B).**

| heads | number | drainage area (m²): 25th, median, 75th | slope (m/m): 25th, median, 75th | share of the field heads' density enclosed by the contour through the median |
|---|---|---|---|---|
| Real landscape's own heads | 98 | 3,600, 5,112, 7,632 | 0.38, 0.46, 0.54 | 35 % |
| Nonlinear split model | 45 | 5,184, 5,616, 6,120 | 0.41, 0.43, 0.44 | 37 % |
| Linear split model | 436 | 1,008, 1,296, 1,728 | 0.90, 0.99, 1.09 | 90 % |
| AD model, area × slope² rule | 320 | 288, 720, 1,008 | 1.05, 1.27, 2.89 | 99.5 % |
| AD model, Péclet rule | 306 | 864, 1,296, 1,872 | 1.62, 2.03, 3.63 | above 99.9 % |
| **Hergarten's fix, nonlinear creep** | **59** | **5,904, 6,480, 7,416** | **0.37, 0.40, 0.42** | **36 %** |

All 59 of its heads read at or above A_c = 5,000 m², and 93 % are within a factor of two of it.

**Figure D.** Relief in the 400 m window is 127 m (lidar 169, linear split 114, nonlinear split 94, AD 1,658). Color bar 108 to 234 m. Along the profile line it lies 36 to 75 m above the lowest lidar point, with 39 m of relief on the line (lidar 58, linear split 80, nonlinear split 48, AD 307).

### 18.2 The figures and their captions

New files in `reports/v2/figures/a35/` (600 dpi; PDFs and grayscale previews of the same names in `<run>/pub/`, not committed):

| figure | file | size (cm) |
|---|---|---|
| A and B, two columns | `fig_pub_AB_with_hergarten.png` | 17.8 × 7.6 |
| A alone | `fig_pub_A_slope_area_with_hergarten.png` | 8.7 × 7.4 |
| B alone | `fig_pub_B_field_heads_with_hergarten.png` | 8.7 × 7.4 |
| C | `fig_pub_C_heads_map_with_hergarten.png` | 11.4 × 11.5 |
| C, wide | `fig_pub_C_heads_map_wide_with_hergarten.png` | 17.8 × 17.1 |
| Supplement, 2 × 3 | `fig_pub_S_heads_map_2x3_with_hergarten.png` | 17.8 × 13.0 |
| D | `fig_pub_D_landscapes_with_hergarten.png` | 17.8 × 16.9 |

![Figures A and B with Hergarten's fix](figures/a35/fig_pub_AB_with_hergarten.png)

**Figure A.** As section 14.1, with one line added: Hergarten's fix with nonlinear creep (reddish purple). Below 10⁴ m² its median is within a factor of 1.14 of the lidar's (nonlinear split 1.16, linear split 1.39, AD 7.3 times higher). Hergarten's fix channels where A ≥ A_c on the lidar routing; the split models use their own networks; parameters are identical.

**Figure B.** As section 14.1, with one marker added: Hergarten's fix with nonlinear creep (reddish purple hexagon, n = 59; median 6,480 m² and 0.40). The dashed line is its A_c = 5,000 m². A_c was chosen near the field heads' area, so its match in area is partly by construction. Hergarten's fix channels where A ≥ A_c on the lidar routing; the split models use their own networks; parameters are identical.

![Figure C with Hergarten's fix](figures/a35/fig_pub_C_heads_map_with_hergarten.png)

**Figure C.** As section 15.1, with the 59 heads of Hergarten's fix with nonlinear creep added (reddish purple hexagons). Within 50 m along the flow paths, 23 mapped heads have one of them (AD 12, nonlinear split 13). Hergarten's fix channels where A ≥ A_c on the lidar routing; the split models use their own networks; parameters are identical.

![Supplement, 2 x 3](figures/a35/fig_pub_S_heads_map_2x3_with_hergarten.png)

**Supplement.** Each surface's channel heads and network under the same head rule. (A) the real landscape, (B) the AD model, (C) the linear split model, (D) the nonlinear split model, (E) Hergarten's fix with nonlinear creep. Symbols are the surface's heads inside the study area and lines its network; black circles are the 67 mapped heads. Counts above the panels: 98 heads and 32 of 67; 320 and 12; 436 and 30; 45 and 13; 59 and 23. Hergarten's fix channels where A ≥ A_c on the lidar routing; the split models use their own networks; parameters are identical.

![Figure D with Hergarten's fix](figures/a35/fig_pub_D_landscapes_with_hergarten.png)

**Figure D.** (A to E) The same 400 m window of the lidar, the AD model, the linear split model, the nonlinear split model and Hergarten's fix with nonlinear creep, seen from the south-east and lit from the northwest. Each panel is colored by its own elevation range (color bars in meters). All but AD are at true vertical scale; relief in the window is 169, 114, 94 and 127 m. The AD surface has 1,658 m of relief and its height is compressed 6.9× to fit. (F) Elevation along the line drawn in A (465 m), all five surfaces, in meters above the lowest lidar point on the line. (G) The lowest 250 m of F with no vertical exaggeration. Hergarten's fix channels where A ≥ A_c on the lidar routing; the split models use their own networks; parameters are identical.

### 18.3 Where this is weak

1. **Its heads sit on a network it was given.** Hergarten's fix was solved with channels fixed where the lidar's area is at least 5,000 m². The head rule then finds the upper ends of the valleys that network cut. 45 of its 59 heads are on cells whose lidar area is at least A_c. So its hit rate and accuracy against the mapped heads measure mostly how well "lidar area ≥ 5,000 m²" locates the mapped heads, not something the model produced. The split models make their own networks. The caption sentence says this; the F of 0.37 should not be read as the model beating the split models at finding heads.
2. **Area in Figure B is by construction**, as the caption says. The slope (0.40) is not prescribed.
3. **The nonlinear split model's row uses its minimum-area cut; this row does not.** With the same cut (983 m²) applied to Hergarten's network, it has 49 heads, hit rate 0.34 (23), accuracy 0.47, F 0.40. I used the rule without the cut, as for AD and the linear split model, because the cut belongs to the nonlinear split model.
4. **One A_c, one surface.** A_c = 10,000 m² at 1 m did not reach S_c 0.50 (Addendum 37) and is not here.
5. **The 2 m smoothing favors the smooth model surfaces slightly**: at 1 m the factors below 10⁴ m² are 1.19 (Hergarten) and 1.25 (nonlinear split); the order is the same.

### 18.4 The check at final size

I rendered every figure and looked at each one (A, B and the two-column AB; C at both widths; the supplement; D), and at the grayscale preview of AB.

- **A:** the new line runs between the lidar and the nonlinear split lines below 100 m², so its label could not sit there. It is under the channel bracket with a thin leader to the line. No label touches a line.
- **B:** the hexagon, the nonlinear model's square and the real landscape's diamond overlap, because the three medians nearly coincide; all three stay visible. The label is to the right of the density, in the marker's color, with no leader. The A_c line passes through the real landscape's diamond (5,112 against 5,000 m²).
- **C:** hexagons, squares and triangles are distinct at both widths. At 11.4 cm the key takes two rows.
- **Supplement:** the counts are in a strip above each map (three lines) so they cover nothing; the key is in the sixth cell.
- **D:** five panels in one row were too small and the color-bar labels were cut, so the 3D panels are in two rows (three, then two) and are larger than in section 16 (4.2 cm across, 3.6 cm before). The profile with all five surfaces is in the sixth cell (F) and the true-scale profile is below (G, 9.6 cm wide, 8.0 cm before). AD's compression note moved into its title. In G the nonlinear split label is tilted to fit between its line and the lidar's.
- **Grayscale:** reddish purple prints lighter (0.56) than the other three model colors (0.37 to 0.48), so its line is the palest in A; it still crosses the others near 10⁴ m² and is told apart there by its label only, as noted in section 14.3.
- Nothing is smaller than 6 pt.

**Choices.**

1. This is section 18; the paste did not give a number. The earlier files were not redrawn: without the switch the two figure scripts take the same code path as before.
2. `a35g_pub.py` and `a35h_pub_map3d.py` gained a `--with-hergarten` switch instead of being copied, so the added drawings use the originals' code. `a35_pubstyle.py` gained the color and the marker. Figure D with five panels is a new function (`figure_d5`) with the same window, view, light, color map, shared box and compression rule as `figure_d`.
3. Heads: the rule on the surface itself with no minimum-area cut (weakness 3).
4. Figure B's A_c label is "Hergarten's A_c" as asked; the line is in the model's color.
5. The supplement's file is `fig_pub_S_heads_map_2x3_with_hergarten.png` (the 2 × 2 file keeps its name and content).
6. Figure D's profile panels are lettered F and G (they were both E); the profile's y-axis label is the same in both.
7. Label positions were set by hand after looking at the renders.

**Jobs.** Partition `serc`, 2 CPUs each, 24 GB asked. Guard 3 core-hours; used 0.34.

| job | what | state | elapsed | core-seconds | estimate, limit |
|---|---|---|---|---|---|
| 56098290 | `a35j_hergarten.py` (surface checks, slope–area, heads, distances, readings) | completed | 2 min 34 s | 308 | 4 min, 10 min |
| 56098713 | all figures, first render | completed | 2 min 29 s | 298 | 5 min, 12 min |
| 56099168 | redraw: labels in A and B, supplement titles, Figure D in two rows | completed | 2 min 26 s | 292 | 3 min, 12 min |
| 56099482 | redraw: label in B, Figure D row sizes and profile labels | completed | 2 min 37 s | 314 | 3 min, 12 min |

**The paste, as given (planner, 16 December).** "Paste a35-11 (planner, 16 Dec): add Hergarten's fix with nonlinear creep to the paper figures. No new solves. Surface: Addendum 37's 1 m surface for Hergarten's fix with nonlinear creep, A_c = 5,000 m², S_c 0.50 […]. Plain name in every figure and table: "Hergarten's fix, nonlinear creep". Symbol: Okabe-Ito reddish purple #CC79A7, hexagons, solid line. Keep every A35 figure file as it is. Make new files with the suffix _with_hergarten, using a35_pubstyle.py and the same scripts and measures as the originals. […] Render and look at every figure; say so. Report as a new section of the A35 report, listing the new files and every number above. Guard 3 core-hours; heavy work (1 m arrays) on a compute node. Commit on v2.3-tiles; never merge or tag. Stop."

## Appendix A. Run ids and files

- Run directory `$GROUP_HOME/lemcvt_results/20261210T183455Z_a35_ttv_slope_area_heads_map/` (11 MB): `sa/sa.json`, `sa/hist.npz`, `heads/heads.json`, `heads/heads.npz`, `figs/captions.json`, `figs/table.md`, `viewer/build.json`, `viewer/playwright.json`, `viewer/shots/`.
- Inputs: Addendum 23 domain `20261124T173105Z_a23_ttv_domain_roads_heads_channelization`; AD surface `20261201T175636Z_a25_ttv_independent_D/fits/AD_field_surfaces.npz` (`AD_f35_25`); split surfaces and Table 8 `20261208T203543Z_a34c_ttv_K_D_scorecard/du71/`; lidar head distances `20261207T181354Z_a33_ttv_ad_heads_all_heads`; mapped head cells from the Addendum 28 field record (checksum checked).
- Code: `reports/v2/scripts/a35_common.py`, `a35_compute.py`, `a35_figs.py`, `a35_viewer.py`, `a35_playwright_test.py`; page logic `reports/v2/viewer/a35_page.js` (with `a24_core.js` inlined unchanged).
- Figures: `reports/v2/figures/a35/fig_A0_lidar_1m_and_2m.png`, `fig_A1_slope_area.png`, `fig_A2_slope_area_density.png`, `fig_B1_heads_map.png`, `ttv_heads_map.html`, `viewer_default.png`, `viewer_pick.png`.
- Job scripts and logs: `$SCRATCH/lemcvt_jobs/a35/` (`JOBS.txt` has each printed estimate).

## Appendix B. Slurm accounting

Partition `serc`, 2 CPUs each. Total 0.35 core-hours.

| job | what | state | elapsed | core-seconds | estimate, limit |
|---|---|---|---|---|---|
| 55425412 | `a35_compute.py` (slope–area at 1 m and 2 m, heads, distances, checks) | completed | 6 min 19 s | 758 | 15 min, 30 min |
| 55425624 | figures, viewer, browser test | failed | 1 min 3 s | 126 | 8 min, 16 min |
| 55425864 | the same again | failed | 56 s | 112 | 2 min, 4 min |
| 55426018 | viewer and browser test | completed | 54 s | 108 | 1 min, 2 min |
| 55426122 | viewer and browser test | completed | 48 s | 96 | 1 min, 2 min |
| 55426257 | map figure only | completed | 28 s | 56 | 1 min, 2 min |

The two failures were in my browser test script, not in the page or the figures. The first was a dictionary union in the summary print, which the container's Python 3.8 does not have; the results file had already been written and showed the page's check passing. The second was two faults in the test: on the 400 × 800 screen the click on a mapped head landed below the visible part of the page, and the wheel-zoom test compared against the wrong earlier scale. Each cause was found from the log before resubmitting. Jobs 55426122 and 55426257 were presentation changes (smaller head circles when zoomed out, color swatches, panel spacing of the map figure). Job 55425624 was submitted with a 20 min limit and lowered to 16 min while pending, to keep to twice the estimate.

## Appendix C. Pre-push check (Addendum 2 §5)

Run on every commit not on `origin/v2.3-tiles` (the 16 earlier commits and this addendum's). No file under `papers/`, no PDF, no `working-with-steve.md`, `cry_for_help.txt`, `.env` or `.netrc` is tracked. Largest file: `reports/v2/figures/a35/ttv_heads_map.html`, 12.9 MB (limit 50 MB). No match for `ghp_`, `github_pat_`, `gho_`, `BEGIN .* PRIVATE KEY`, `password=` or `token=` in the diffs.

## Appendix D. Every choice made

Slope against area:

1. Area: D8 area on each surface's own filled 1 m grid, routed with everything outside the domain missing (`a23_common.fill_and_route`). For the lidar this gives the stored full-site area in 97.7 % of domain cells; the rest differ because the stored area was routed on the full site.
2. Slope: the largest drop per unit distance to any of the eight neighbors on the surface as stored (not filled). A neighbor outside the domain is not used.
3. Cells: the study area inside the domain, 2,012,633 cells. Dropped for slope not above zero: 11,790 (lidar, 1 m), 4 (each model, 1 m); 103, 7, 16 and 7 at 2 m.
4. Bins: edges at whole tenths of log10 area. A bin's point is drawn at the middle of the bin in log area.
5. The 10⁴ m² split: a bin counts as below if it lies wholly below 10⁴ m² (directive's value, reported here as asked).
6. The check rule and its two numbers (section 3.1), fixed in `a35_common.py` before the run.
7. The 2 m version: the surface is smoothed (Gaussian, sigma 2 m, missing cells carry no weight), then filled, routed and sloped in the same way. Smoothing makes small pits that the fill removes (996 lidar cells, 74 and 5 for the split models).
8. Figure A1: the grey band and black points are broken where a bin was dropped; a model's lone bin is drawn as a small dot. Axis limits follow the data; nothing is clipped. The "head rule" label's position was set after looking at the render.
9. Figure A0 was added because the directive asks for both lidar versions in the report when the check fails.
10. Figure A2: a 2D histogram (0.1 decade of area by 0.05 decade of slope), one log color scale for the four panels; the slope axis spans the range holding 99.98 % of every surface's cells.
11. SA-1 is decided by the table number for bins below 10⁴ m², as the directive words it, not by a separate count below the lidar's peak. SA-2 is decided on the bins both surfaces have.

Heads map:

12. Heads and scores are recomputed with the stored code paths (`a27_heads.mask_from_surface`, `a32_common.apply_min_area`, `a33_common.FlowDistance`, `a33b_hitrate.rates`) and must equal the stored distance matrices and Table 8.
13. The nonlinear model's heads are the upper ends of its network after the minimum-area cut (983.3 m²), as in paste a34c-12.
14. A mapped head is drawn at the 1 m cell used for the distances (the Addendum 28 head cell), not at the raw pick coordinate.
15. "Filled" means the surface's head is within 50 m of at least one mapped head (the accuracy sense).
16. Networks are drawn for every head of the rule in the domain; head markers only for heads inside the study area (the counted ones).
17. Figure B1: extent is the study area's bounding box plus 50 m; head circles are black in every panel (the scorecard's orange for the nonlinear model is the mapped heads' color); networks blue; ground outside the domain is blank.
18. HM-1 is checked against Table 8's main rows (section 2).

Viewer:

19. The file is at the directive's path under `figures/a35/`; its page script is `reports/v2/viewer/a35_page.js`, beside the earlier page scripts.
20. Viewer colors differ from the paper figures (blue, purple, red, green) so that four surfaces and the orange mapped heads can be told apart when shown together.
21. Only the real landscape is on at the start; the first view fits the study area.
22. The 50 m distance is fixed in the page (no tolerance slider).
23. Added beyond the list: a last table column counting the surfaces that hit each mapped head, and dashed lines from a selected head to its nearest head of each surface shown.
24. The check's tolerance on a distance is 0.01 m; counts, head cells and network cell counts must be equal. The page rounds a distance to single precision before comparing with 50 m, as the Python does.
25. The embedded head statistic is double precision, so the page's head decision is the Python's exactly.
26. Two screenshots from the browser test are copied into `figures/a35/` for this report.
