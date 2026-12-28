# Tennessee Valley: why do the split models have too little relief? Channels or hillslopes? (Addendum 41)

2026-12-28 12:45 PST. Branch v2.3-tiles. Post-processing of stored 1 m surfaces only; nothing was solved. The readings of directive section 5 were fixed before any result.

## 1. Summary

- **Channels first, hillslopes second.** In the Figure D window the model's trunk channels are 18 m too high at the floor and 20 to 58 m too low at their upper ends. The high ground drains to those upper ends, so it inherits a deficit of about 20 m in both models. The nonlinear split adds about 18 m of its own on the hillslopes; the linear split adds about 3 m.
- **R-0 holds.** The four split surfaces agree on the trunk cells to 0.00001 m.
- **R-1 fails as worded.** The median trunk error in the window is +5.5 m, not +10 m. The floor error itself is reproduced: +18.0 m at the lidar's lowest cell, +17.7 m (median) along the main channel in the window.
- **R-2 holds.** Real channel steepness is 0.75 times the models' above 10^5 m2 and 1.33 times at 10^4 to 3 x 10^4 m2.
- **R-3 holds for both own-network models**, narrowly for the nonlinear split: channels carry 0.51 of its median deficit on the window's high ground, and 0.81 of the linear split's.
- **R-4 fails.** The slope limit accounts for a median 2.6 m on the window's high ground (10 m needed).
- **R-5 and R-6 fail.** A fitted concavity lowers the channel error by 8 % (10 % held out); one steepness per basin lowers it by 5 %. By the fixed meaning, the channel error is unexplained.
- Over the whole study area there is no general deficit: the nonlinear split's ridge crests are a median 1.4 m low and the linear split's are 24.7 m high. The deficit is a property of the window.

## 2. State check and the section 1 checks

**State.** v2.3-tiles was at `c1e1d07`, equal to origin. The a40-3 report is committed. No job was running. The `channels` and `channel_heads` layers of `md1989_fig3.gpkg` were not read.

**Trunk cells.** 15,016 cells in the domain are a channel in all four split networks and have a lidar area of at least 10^4 m2; 9,952 are in the study area and 1,057 in the Figure D window. Every trunk cell's receiver is a trunk cell, and all four outlets are trunk cells.

| Outlet basin | Outlet area (km2) | Trunk cells in the domain | in the study area |
|---|---|---|---|
| 1 | 0.76 | 2,998 | 2,801 |
| 2 | 0.03 | 82 | 47 |
| 3 | 1.13 | 5,342 | 510 |
| 4 | 1.23 | 6,594 | 6,594 |

Basin 4 holds 66 % of the study-area trunk cells, under the 70 % that would trigger the split, so no basin was split. Basin 3 lies mostly outside the study area (5 % of its main stem is inside).

**Check 1 passes.** The error is 0.000 m at each of the four held outlets on all four split surfaces.

**Check 2 passes.** The Figure D table is reproduced to 1 m:

| Surface | Lowest (m) | Highest (m) | Relief (m) | Directive table |
|---|---|---|---|---|
| Real landscape (filled lidar) | 83.8 | 252.7 | 168.9 | 84, 253, 169 |
| Linear split, own network | 101.7 | 215.8 | 114.1 | 102, 216, 114 |
| Nonlinear split, own network | 101.7 | 195.9 | 94.2 | 102, 196, 94 |

At the lidar's lowest cell the models are 18.0 m (nonlinear) and 18.1 m (linear) too high. At the lidar's highest cell they are 58.9 m and 41.9 m too low. The window is entirely inside the domain and the study area.

**Check 3: the filling is small on the trunk.** Fill depth (filled minus raw lidar) on the 15,016 trunk cells: median 0.00 m, maximum 1.38 m; 1,043 cells exceed 0.1 m and 14 cells exceed 1 m, in 8 short stretches of 1 or 2 cells. Nine domain cells have no raw lidar value; none is on the trunk. No stretch is in the Figure D window.

| Stretch | Cells | Largest fill (m) | Lidar area (km2) | Basin | Easting, northing (m) |
|---|---|---|---|---|---|
| 1 | 2 | 1.38 | 1.05 | 4 | 540,521.5, 4,189,974.5 |
| 2 | 2 | 1.35 | 1.05 | 4 | 540,515.5, 4,189,978.5 |
| 3 | 2 | 1.24 | 0.46 | 4 | 540,096.5, 4,190,381.5 |
| 4 | 2 | 1.21 | 0.46 | 4 | 540,087.5, 4,190,394.5 |
| 5 | 2 | 1.17 | 0.46 | 4 | 540,105.5, 4,190,363.5 |
| 6 | 1 | 1.12 | 0.06 | 1 | 540,279.5, 4,191,292.5 |
| 7 | 1 | 1.10 | 0.87 | 4 | 540,174.5, 4,190,294.5 |
| 8 | 2 | 1.10 | 0.46 | 4 | 540,086.5, 4,190,397.5 |

**One step, in basin 4.** Stretches 1 and 2 sit behind a barrier across the main channel, 45 to 70 m above the outlet of basin 4 (near 540,530 E, 4,189,965 N). The raw lidar climbs from 41.9 to 46.6 m over about 10 m of channel, stays near 46.8 m for 15 m, then drops to 45.7 m on the upstream side. The filling raises that upstream side to 46.85 m over about 45 m of channel. So the profile has a step of about 5 m that is in the raw lidar, with at most 1.4 m of fill behind it (Figure 1a, Figure 3). The shape is that of an embankment, which fits a road crossing or a pond dam; I could not check which, because the M&D feature layers are barred and the road record was not consulted for this cell. The other stretches make no step.

## 3. Part A: the channels

![Are the model's channels as steep as the real ones?](figures/a41/fig1_are_the_channels_as_steep.png)

**Figure 1.** What it shows: (a) elevation along the flow path through the Figure D window (shaded), from the outlet of basin 4 to the divide, for the lidar and the split models; open markers are the two models' channel heads. (b) Real channel steepness on the raw lidar divided by the models' 4.859, by drainage area; markers are length-weighted medians, bars the middle half.

### A1. The split models share their channel elevations

On the 15,016 trunk cells the largest difference between any two of the four surfaces is 0.0000076 m and the median is 0.0000021 m. Three of the four are identical; the nonlinear control differs by storage precision. Every trunk number below is therefore the same for all four surfaces.

### A2. Where the channels are too high or too low

Observations, error on trunk cells (model minus filled lidar, m):

| Trunk cells | Number | Median | Middle half | Range |
|---|---|---|---|---|
| Study area | 9,952 | +7.2 | -1.0 to +14.0 | -65.0 to +48.1 |
| Basin 1 | 2,801 | +7.0 | +1.4 to +10.3 | -31.0 to +16.6 |
| Basin 2 | 47 | +3.6 | +1.9 to +5.3 | 0.0 to +6.9 |
| Basin 3 (study-area part) | 510 | +9.4 | +5.3 to +13.6 | 0.0 to +21.2 |
| Basin 4 | 6,594 | +7.7 | -10.1 to +15.6 | -65.0 to +48.1 |
| Figure D window, all trunk cells | 1,057 | +5.5 | -11.2 to +18.2 | -52.2 to +21.6 |
| Figure D window, main channel only | 452 | +17.7 | +4.8 to +19.5 | -19.2 to +21.6 |

Along the flow path through the window (basin 4; 2,132 m from outlet to divide; the window spans 1,071 to 1,604 m; the trunk ends at 1,848 m):

| Stretch of trunk | Cells | Median error (m) | Middle half |
|---|---|---|---|
| Below the window | 882 | +12.4 | +4.6 to +14.4 |
| In the window | 452 | +17.7 | +4.8 to +19.5 |
| Above the window | 198 | -37.5 | -48.1 to -28.9 |

The error rises from 0 at the outlet to +21.6 m at 1,224 m, crosses zero near 1,500 m and reaches -58.1 m at the top of the trunk. The same shape appears on the main stems of the three large basins (Figure 3, appendix):

| Main stem | Length (m) | Error at 0, 1/4, 1/2, 3/4 and the top (m) | Largest error (m), at (m) |
|---|---|---|---|
| Basin 1 | 1,789 | 0, +6.0, +13.6, +11.2, +7.2 | +16.6 at 995 |
| Basin 2 | 93 | 0, +3.2, +6.0, +8.9, +12.1 | +12.1 at 93 |
| Basin 3 | 1,649 | 0, +8.8, +18.3, +2.8, -32.9 | +18.8 at 841 |
| Basin 4 | 1,848 | 0, +10.5, +12.2, +14.1, -58.1 | +21.6 at 1,224 |

The window's 1,057 trunk cells include tributaries whose errors are negative, which is why the window median (+5.5 m) is far below the floor error (+18 m).

### A3. How steep the real channels are

401 reaches on the raw lidar in the study area (median reach length 85 to 101 m by bin), concavity fixed at 0.33. Ratio of reach steepness to 4.859, weighted by reach length:

| Lidar area (m2) | Reaches | Channel length used (m) | Median ratio | Middle half |
|---|---|---|---|---|
| 10^4 to 3 x 10^4 | 57 | 5,529 | **1.33** | 1.02 to 1.77 |
| 3 x 10^4 to 10^5 | 34 | 3,329 | **1.41** | 0.97 to 2.22 |
| at least 10^5 | 50 | 4,964 | **0.75** | 0.45 to 1.20 |
| 10^3 to 10^4 (reported, not read) | 260 | 22,983 | 0.79 | 0.53 to 1.06 |

All reaches of at least 10^4 m2 together: 1.23 (0.67 to 1.76). On the filled lidar the three medians are 1.33, 1.41 and 0.73. No reach has a negative slope. Chains shorter than 50 m were left out: 385, 67 and 77 m of channel in the three read bins, and 7,823 m in the unread bin.

By outlet basin (reaches of at least 10^4 m2):

| Basin | Reaches | Median ratio | Middle half | Medians in the three bins (small to large) |
|---|---|---|---|---|
| 1 | 40 | 1.20 | 0.91 to 1.41 | 1.33, 1.30, 0.81 |
| 2 | 1 | 0.27 | one reach | 0.27, none, none |
| 3 (study-area part) | 8 | 0.18 | 0.16 to 0.59 | 0.16, 0.18, 0.43 |
| 4 | 92 | 1.26 | 0.62 to 2.02 | 1.52, 1.77, 0.80 |

Basins 2 and 3 have too few reaches in the study area to read.

### A4. Which description of the channels removes the error

Fits to the filled lidar's elevations on the 9,952 study-area trunk cells, outlets held. No landscape is solved with these values. F0's error equals the models' trunk error (19.45 m), as it must.

| Fit | k_s | m | Parameters | RMS error, in sample (m) | Held out (m) |
|---|---|---|---|---|---|
| F0 (the models) | 4.859 | 0.33 | 0 | 19.45 | 19.45 |
| F1 | 5.046 (1.04 x) | 0.33 | 1 | 19.21 | 21.90 |
| F2 | 50.8 | 0.515 | 2 | 17.64 | 19.77 |
| F3 | 4.54, 1.24, 2.14, 5.24 (0.94, 0.26, 0.44, 1.08 x) | 0.33 | 4 | 18.33 | not asked |
| F4 | 39.2, 7.0, 18.2, 44.2 | 0.501 | 5 | 16.93 | not asked |

Extra parameters always lower the in-sample error, so the in-sample column favors the larger fits by construction. Held out, a single fitted steepness (F1) is worse than the models' own value, and F2 is no better than F0. Fitting to the raw lidar changes no error by more than 0.05 m.

F2 lowers the F1 error by 8.1 % in sample and 9.7 % held out. F3 lowers it by 4.5 % in sample. The error by basin shows why: basin 4 carries it (22.8 m RMS under F0, 20.5 m under the best fit, F4), and inside basin 4 no single steepness and concavity fits both the main stem and its tributaries.

**Heimsath sub-basins and rock type.** Not reported. Neither the sub-basin outlines nor a rock-type layer for Tennessee Valley is in the repo or the run directories. Nothing was digitized.

## 4. Part B: channels or hillslopes?

![Is the relief lost in the channels or on the hillslopes?](figures/a41/fig2_channels_or_hillslopes.png)

**Figure 2.** What it shows: the medians of the three parts of the elevation error (trunk channel, headwater channel, hillslope) for the ridge crests of the study area and for the high ground of the Figure D window, in the two split models on their own networks. Diamonds are the median of the whole error. The headwater-channel medians are zero.

The three parts sum to the error at every cell (asserted in code). Every cell of the domain reaches a trunk cell, so nothing is left out. Medians of the parts do not sum to the median of the whole.

**Medians (m), model minus lidar:**

| Set | Surface | Whole error | Trunk | Headwater channel | Hillslope | Share of paths that enter the channel at a trunk cell |
|---|---|---|---|---|---|---|
| Ridge crests, study area (1,569) | Nonlinear split, own network | -1.4 | +8.5 | 0.0 | -4.3 | 0.61 |
| | Linear split, own network | +24.7 | +8.5 | 0.0 | +24.8 | 0.16 |
| | Nonlinear split control | -0.6 | +8.5 | 0.0 | -0.7 | 0.49 |
| | Linear split control | +67.4 | +8.5 | 0.0 | +68.5 | 0.49 |
| High ground of the window (16,000; lidar above 206.1 m) | Nonlinear split, own network | -38.3 | -19.6 | 0.0 | -18.4 | 0.88 |
| | Linear split, own network | -24.8 | -19.6 | 0.0 | -2.7 | 0.62 |
| | Nonlinear split control | -38.1 | -19.6 | -1.2 | -14.7 | 0.44 |
| | Linear split control | -15.9 | -19.6 | -1.2 | +4.3 | 0.43 |
| Hillslope cells, study area (1,987,278) | Nonlinear split, own network | +3.1 | +6.5 | 0.0 | -1.4 | 0.84 |
| | Linear split, own network | +14.3 | +6.5 | 0.0 | +9.3 | 0.52 |
| | Nonlinear split control | +2.4 | +6.5 | 0.0 | -1.3 | 0.67 |
| | Linear split control | +32.9 | +6.5 | 0.0 | +27.8 | 0.67 |

Trunk cells in the window (trunk part only): median +5.5 m on all four surfaces.

The headwater-channel median is zero because most paths meet their first channel cell at a trunk cell. Its means are small too: -0.6 m (nonlinear) and -3.8 m (linear) on the window's high ground.

**Shares of the squared error** (trunk, headwater channel, hillslope; they sum to 1):

| Set | Nonlinear split, own network | Linear split, own network | Nonlinear control | Linear control |
|---|---|---|---|---|
| Ridge crests | 0.49, 0.03, 0.48 | 0.31, 0.00, 0.69 | 0.36, 0.19, 0.46 | 0.03, -0.02, 0.99 |
| High ground of the window | 0.43, 0.02, 0.55 | 0.67, 0.08, 0.25 | 0.43, 0.10, 0.47 | 0.70, 0.11, 0.19 |
| Hillslope cells | 0.82, 0.03, 0.16 | 0.56, 0.07, 0.37 | 0.79, 0.06, 0.15 | 0.04, -0.02, 0.99 |

**The slope limit (nonlinear split).** Lost relief along the lidar path from each cell to its first model channel cell, in 10 m steps:

| Set | Surface | Lost relief, median (middle half) (m) | Hillslope part, median (m) | Path length, median (m) | Share of path length steeper than 0.50 |
|---|---|---|---|---|---|
| High ground of the window | Nonlinear split, own network | 2.6 (1.0 to 10.4) | -18.4 | 113 | 0.42 |
| | Nonlinear split control | 2.4 (0.7 to 7.1) | -14.7 | 68 | 0.39 |
| Ridge crests | Nonlinear split, own network | 0.0 (0.0 to 0.5) | -4.3 | 193 | 0.06 |
| | Nonlinear split control | 0.0 (0.0 to 0.5) | -0.7 | 159 | 0.06 |

On the lidar, 27 % of study-area hillslope cells are steeper than 0.50 (the directive's "about 25 %"). The nonlinear split sits a median 14.1 m below the linear split on the window's high ground (the 20 m of the directive is the difference of the two maxima).

**What the nonlinear split's hillslope part is.** Between the high-ground cells and their first channel cell, the mean slope along the path is 0.48 on the lidar and 0.29 in the nonlinear split (0.44 in the linear split). The lidar's hillslopes there average close to the limit; the model's steady hillslopes sit well below it. The deficit is therefore spread along the whole path and is mostly not in the stretches where the lidar exceeds 0.50. Over the study-area crests the two mean slopes are closer (0.28 and 0.25).

## 5. Readings and expectations

| Reading | Result | Numbers | Planner's expectation |
|---|---|---|---|
| R-0, shared channels | **Holds** | largest difference 0.0000076 m | held |
| R-1, floor too high (check) | **Fails as worded** | median trunk error in the window +5.5 m in both; +17.7 m on the main channel, +18.0 m at the lowest cell | not held |
| R-2, real channels tilted | **Holds** | 0.75 above 10^5 m2; 1.33 at 10^4 to 3 x 10^4 m2 | downstream half held; headwater half (uncertain) holds |
| R-3, high ground low because of channels | **Holds, nonlinear split:** channels 0.51 of the median deficit (-19.6 of -38.3 m). **Holds, linear split:** 0.81 (-20.0 of -24.8 m) | controls: 0.59 and 1.42 | nonlinear held; linear (uncertain) holds |
| R-4, slope limit matters | **Fails** | median lost relief 2.6 m | not held |
| R-5, concavity explains the channel error | **Fails** | 8.1 % in sample, 9.7 % held out | none |
| R-6, basin differences explain it | **Fails** | 4.5 % in sample (in-sample only, the weaker test) | none |

R-3 was read on the median of the per-cell sum of the trunk and headwater-channel parts. The sum of the two medians gives the same outcome for all four surfaces.

**By the meanings fixed in the directive:**

- R-0 and R-3 hold: the paper may say that the missing relief comes mostly from using one channel steepness and concavity everywhere, not from the partition or the creep law.
- R-4 fails: the slope limit is not stated as a second cause.
- Neither R-5 nor R-6 holds: the channel error is unexplained.
- K, U, m and S_c stay as they are.

**Interpretation (mine, beyond the fixed meanings).** Three points qualify the first statement. For the nonlinear split the channel share is 0.51 of the median and 0.45 of the squared error, so "mostly" rests on the linear split; the nonlinear split's hillslopes carry nearly as much. The R-5 and R-6 results mean that the channels are tilted relative to the model, but that no other single concavity or per-basin steepness repairs them: the misfit is between trunk and tributaries inside basin 4. And the deficit is local to the window: over the study area the nonlinear split's crests are about right and its hillslope cells are a median 3 m high.

## 6. Where it is weak

- K0 was measured on these same channels, so the average steepness matches by construction. What is tested is how the error is distributed.
- The headwater-channel part depends on where each model puts its heads, and neither own-network loop had settled. The controls, which share the lidar's network, give the same trunk part and a headwater part of -1.2 m, so the conclusion does not depend on it.
- The real valley floors hold sediment. No model here deposits any. A filled floor is flatter than a bedrock channel, which is the sign of the downstream result (0.75).
- Relief in a window is a maximum minus a minimum. The window's high ground drains to the steep upper trunk of basin 4, where the trunk error is at its most negative. The study-area medians do not show a deficit.
- R-1 fails only because its statistic pools the main channel with tributaries. I did not change the reading.
- The 0.75 for the largest areas has a wide middle half (0.45 to 1.20) on 50 reaches, nearly all in basins 1 and 4.
- The steepness measure ties each reach to the filled lidar's D8 path. Where the real channel meanders across a flat floor, the 1 m path is longer or shorter than the channel.
- The slope-limit measure uses 10 m steps on the lidar path. It counts only relief above 0.50 and so cannot see that a steady nonlinear hillslope stays well below the limit. The mean path slopes (0.48 against 0.29) are the more telling numbers; they were not a reading.
- The 5 m embankment step near the outlet of basin 4 raises the lidar above it relative to a channel graded to the outlet. It lowers the model's error by about 5 m along all of basin 4 above it, the Figure D window included, and it is inside the largest-area bin of the steepness measure.

## 7. Appendices

### 7.1 Formulas as implemented (`reports/v2/scripts/a41_measure.py`)

- e = Z_model - Z_filled lidar, on the Addendum 23 domain.
- Trunk = (channel in all four networks) and (lidar D8 area >= 10^4 m2).
- chi(c) = chi(receiver) + dL x A(c)^-m, with A in m2 and dL = 1 or 1.414 m. Using the cell's own area reproduces the stored channel elevations to 0.0000076 m; the receiver's area misses by 0.25 m.
- Reach k_s: least-squares slope of raw lidar elevation against chi (m = 0.33) over the reach's cells. Chains follow the largest-area donor, stop where the area more than doubles in one step or the area bin changes, and are cut into max(1, round(L / 100 m)) equal reaches; chains under 50 m are left out. Medians and quartiles are weighted by reach length.
- Fits: z(c) = z(outlet) + k_s x chi_m(c). k_s by least squares through the origin (closed form); m by a grid of 0.05 from 0.05 to 1.20, then a bounded search between the neighbors of the best grid value. Held out: leave one outlet basin out, score it, pool the residuals.
- Parts: c1 = first cell of the model's network at or below x on the lidar's D8; c2 = first trunk cell at or below x. Trunk = e(c2); headwater = e(c1) - e(c2); hillslope = e(x) - e(c1).
- Share of squared error of a part = mean(e x part) / mean(e x e).
- Lost relief = sum over steps of (S - 0.50) x step length where S > 0.50; a step ends at the first cell where the path length since its start reaches 10 m, or at c1; S = lidar drop over the step / step length.
- Mean path slope = sum of (Z(x) - Z(c1)) over the set / sum of path lengths from x to c1.

### 7.2 Choices made

1. Figure D window: rows 580 to 979, columns 520 to 919 of the domain lattice (`a35h_pub_map3d.WINDOW`).
2. "Reproduced to 1 m": lowest, highest and relief each within 1.0 m of the directive's table.
3. Raw lidar: `TTV_1m_mean.tif` of the Addendum 14 run on the domain box. The filled grid is never below it.
4. Outlet basins: cells labeled by the held outlet they drain to. Numbered 1 to 4 in the order of the stored outlet cells.
5. Main stem: from the outlet up the largest-area donor while the cell is a trunk cell.
6. Flow path through the window: through the window's trunk cell of largest area (0.27 km2), down to the outlet and up the largest-area donor to the divide. It does not pass through the lidar's lowest cell, which lies beside the channel (lidar area 19 m2).
7. Filled stretches: 8-connected groups of trunk cells with fill over 1 m.
8. A3 and A4 are measured in the study area. A4 is fitted to the filled lidar, so that F0 equals the models' error; the raw lidar is the sensitivity.
9. Set 4: study-area cells that are a channel in none of the four networks.
10. The window's high ground: the 16,000 cells at or above the 90th percentile of lidar elevation (206.1 m).
11. R-3 statistic: the median of the per-cell channel sum; the sum of medians is beside it.
12. Added, not asked: the share of paths entering the channel at a trunk cell, the mean path slopes, Figure 3, the fits to the raw lidar, the steepness on the filled lidar.
13. The directive is saved as `reports/directives/2026-12-28_v2_addendum_41_ttv_relief_channel_profiles.md`.

### 7.3 Error along the main stems

![Where along the main stems are the model's channels too high?](figures/a41/fig3_error_along_the_main_stems.png)

**Figure 3.** What it shows: the trunk error (model minus filled lidar) against distance upstream along the main stem of each outlet basin.

### 7.4 Held-out fits by basin left out

| Basin left out | F1 k_s | F1 error (m) | F2 k_s, m | F2 error (m) |
|---|---|---|---|---|
| 1 | 5.23 | 13.96 | 39.9, 0.493 | 10.69 |
| 2 | 5.05 | 4.28 | 51.0, 0.516 | 7.37 |
| 3 | 5.06 | 11.82 | 51.0, 0.516 | 11.63 |
| 4 | 4.52 | 25.10 | 54.6, 0.529 | 23.03 |

RMS error by basin, in sample (m): F0 10.0, 4.1, 11.0, 22.8; F1 11.8, 4.3, 11.8, 22.1; F2 8.4, 7.4, 11.6, 20.7; F3 8.7, 0.05, 1.1, 21.8; F4 5.2, 0.05, 2.1, 20.5.

### 7.5 Runs and cost

- Run directory: `$GROUP_HOME/lemcvt_results/20261228T203308Z_a41_ttv_relief/` (`measure.json`, `arrays.npz`, `figs.json`, `pub/`).
- Scripts: `a41_measure.py`, `a41_post.py`. Job directory `$SCRATCH/lemcvt_jobs/a41/`.
- Jobs: 57331276 (1 min 15 s) and 57331481 (1 min 8 s, the same measurement with two diagnostics added and Figure 2's labels moved), 2 CPUs each on `serc`: 0.08 core-hours. Estimate printed first: 6 min, 0.2 core-hours; limit 30 min. The 5 core-hour guard was not approached.
- Inputs: a34c `du71/` (nonlinear pass 5, linear pass 20), a36 `fit/dx1_surfaces.npz`, a37 `solve2/NSmin_dx1_last.npz`, a23 `domain/domain.npz`, a14 `grid_TTV/TTV_1m_mean.tif`.
- No earlier addendum's file was changed. No model was solved, no parameter changed, Figure D was not redrawn.

**Stopped here for Steve.**
