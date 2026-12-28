# Tennessee Valley: how much unchanneled ground does each model leave between the divide and its channels? (Addendum 40, paste a40-3)

2026-12-28 10:35 PST. Branch v2.3-tiles. Post-processing of stored surfaces and stored head sets only; nothing was solved.

## 1. Summary

- **D-0 holds.** The 67 mapped heads sit a median 152 m below the divide, 1.27 times Montgomery and Dietrich's 120 m.
- **D-1 holds.** AD's heads sit a median 34 m below the divide, 0.23 times the real landscape's 147 m.
- **D-2 holds.** The nonlinear split's heads sit a median 128 m below the divide, 0.87 times the real landscape's.
- **D-3 holds.** The linear split's heads sit a median 65 m below the divide, 0.44 times the real landscape's.
- **D-4: the AD part fails, the nonlinear part holds.** Along the 67 mapped hollows AD's channel begins at a median 1.22 times the mapped head's distance, the nonlinear split's at 1.29 times. No surface has a hollow without a channel.
- **D-5 is MIXED.** AD's median goes 34, 34, 24, 24 m at 1, 2, 4, 8 m (1.41 times, toward the divide, under the 1.5 needed); the lidar's changes by 1.02 times.
- D-1 to D-3 are a field check in meters of head areas that were already known (5,112, 5,616, 1,296 and 720 m2), not an independent prediction. D-4 and D-5 had not been seen before.
- By the paste's fixed meanings: the paper may say AD starts channels too close to the divide while the partition with nonlinear creep leaves about the field distance; that claim is about the landscape as a whole, not the mapped hollows; the grid claim stays with channel steepness and relief.

## 2. State check

- v2.3-tiles was at `8184887`, equal to origin, before this work. The a40-2 report (`reports/v2/20261228T1010PST_ttv_split_hollows.md`) is committed.
- Head counts match the paste: real landscape 98, nonlinear split 45, linear split 436, plain AD 320 (AD under the Péclet rule 306). They are the stored Figure B sets (`<A35 run>/a35e/final.npz`). Their median areas are the ones in the paste's label.
- The 1 m check of measure 3 passes: the head rule run again on the 1 m surfaces gives 320 heads for AD and 98 for the lidar.
- The stored channel networks of the lidar, the linear split and AD are reproduced exactly from their stored heads.
- One small difference between paste and repo, reported and not acted on: the paste gives the field middle half as 100 to 170 m; the quartiles of `md1989_table1.csv` (63 heads) are 100 to 160 m. The median is 120 m in both. The figure's band is the paste's.
- The channels and channel_heads layers of `md1989_fig3.gpkg` were not read.

## 3. Results

![How far below the divide do channels begin?](figures/a40/fig5_how_far_below_the_divide.png)

**Figure 1.** What it shows: (a) the distance from the divide to each channel head, for the field survey, the mapped heads, the head rule on the lidar, and the three models; boxes are the middle half, heavy lines the medians, whiskers the 5th to 95th percentiles, and the gray band is the field middle half. (b) The median distance when the same head rule is applied to surfaces at 1, 2, 4 and 8 m grid spacing; bars are the middle half.

**Measure 1. Divide-to-head distance on the lidar's 12 m blocks (longest upslope path).** Meters.

| Heads | Number | Median (middle half) | 5th to 95th percentile | Share under 50 m | Median ÷ real landscape's | (a) largest-area donor path, median (middle half) | (b) own 12 m surface, median (middle half) |
|---|---|---|---|---|---|---|---|
| Montgomery and Dietrich (1989), Table 1 | 63 | 120 (100 to 160) | 62 to 190 | 0.00 | 0.81 | n/a | n/a |
| Mapped heads (67) | 67 | 152 (115 to 186) | 76 to 281 | 0.00 | 1.03 | 140 (104 to 173) | n/a |
| Real landscape (the rule on the lidar) | 98 | 147 (121 to 180) | 84 to 247 | 0.01 | 1.00 | 139 (109 to 167) | 147 (121 to 180) |
| Nonlinear split, own network | 45 | 128 (99 to 171) | 36 to 250 | 0.09 | 0.87 | 114 (94 to 162) | 135 (119 to 149) |
| Linear split, own network | 436 | 65 (36 to 102) | 0 to 200 | 0.34 | 0.44 | 63 (36 to 97) | 80 (65 to 94) |
| Plain AD | 320 | 34 (12 to 75) | 0 to 135 | 0.60 | 0.23 | 34 (12 to 73) | 68 (17 to 87) |
| Plain AD, Péclet head rule (report only) | 306 | 29 (12 to 60) | 0 to 173 | 0.67 | 0.20 | 29 (12 to 60) | 119 (68 to 196) |

**Measure 2. Unchanneled length along the axis of the 67 mapped hollows.** Meters from the divide.

| Surface | Hollows with a channel | No channel | Median length (middle half) | Ratio to the mapped head's distance, median (middle half) | Channel starts over 10 m above the mapped head | within 10 m | over 10 m below |
|---|---|---|---|---|---|---|---|
| Mapped heads (67) (the axis length to the head line) | 67 | 0 | 153 (120 to 192) | 1 | n/a | n/a | n/a |
| Real landscape (the rule on the lidar) | 67 | 0 | 183 (151 to 227) | 1.15 (0.98 to 1.48) | 13 | 13 | 41 |
| Nonlinear split, own network | 67 | 0 | 197 (163 to 263) | 1.29 (1.02 to 1.79) | 11 | 9 | 47 |
| Linear split, own network | 67 | 0 | 140 (110 to 184) | 0.92 (0.70 to 1.26) | 36 | 5 | 26 |
| Plain AD | 67 | 0 | 162 (109 to 251) | 1.22 (0.62 to 1.81) | 28 | 2 | 37 |
| Plain AD, Péclet head rule (report only) | 67 | 0 | 184 (118 to 233) | 1.22 (0.72 to 1.84) | 26 | 3 | 38 |
| Plain AD, incision at least half of uplift (report only) | 67 | 0 | 0 (0 to 0) | 0.00 (0.00 to 0.00) | 67 | 0 | 0 |

**Measure 3. The same head rule on the 1, 2, 4 and 8 m surfaces.** Heads in the study area; distance as measure 1, median (middle half), meters.

| Grid spacing (m) | Plain AD: heads | distance | Nonlinear split control: heads | distance | (rule alone: heads) | (distance) | Lidar: heads | distance |
|---|---|---|---|---|---|---|---|---|
| 1 | 320 | 34 (12 to 75) | 46 | 129 (99 to 197) | 53 | 104 (68 to 162) | 98 | 147 (121 to 180) |
| 2 | 409 | 34 (12 to 68) | 45 | 135 (99 to 180) | 56 | 112 (71 to 165) | 99 | 147 (121 to 182) |
| 4 | 510 | 24 (0 to 53) | 41 | 138 (99 to 174) | 50 | 123 (66 to 172) | 95 | 145 (124 to 182) |
| 8 | 529 | 24 (0 to 51) | 46 | 138 (105 to 173) | 54 | 107 (55 to 168) | 90 | 145 (118 to 182) |

Notes on the tables.

- Measure 1, variant (a). Following the largest-area donor instead of the longest path shortens every distance a little (real landscape 139 m, nonlinear split 114 m, linear split 63 m, AD 34 m). The ratios to the real landscape become 0.82, 0.45 and 0.24, so the three readings do not change.
- Measure 1, variant (b). On each model's own 12 m surface the nonlinear split is 135 m (0.92 times the real landscape's), the linear split 80 m (0.54) and AD 68 m (0.46). AD's distance doubles on its own surface because its own divides are not where the real ones are; D-1 would still hold, by a small margin (0.46 against 0.5).
- Measure 1, AD. 77 of AD's 320 heads (24 %) and 27 of the linear split's 436 are in a block that no other block drains into on the lidar, a distance of 0 m. Six in ten AD heads are under 50 m from the divide; one in a hundred of the real landscape's are.
- Measure 2. The head rule on the lidar itself starts its channel a median 30 m below the mapped head line (183 m against 153 m), 41 of 67 hollows by more than 10 m. Addendum 24 found the same offset (27 to 36 m downslope). So in the mapped hollows this rule does not start channels above the mapped heads for any surface, as the paste noted for the earlier fitted AD surface.
- Measure 2, AD. AD's hollows split into two groups: in 28 its channel starts more than 10 m above the mapped head, in 37 more than 10 m below, in 2 within 10 m. The middle half of its ratio is 0.62 to 1.81, the widest of any surface. AD has many more heads than the real landscape, but they are mostly not on the mapped hollow axes.
- Measure 2, AD under its own rule (report only). Incision is at least half of uplift on 94 % of the 1 m AD surface to within 5 m, so by that rule the channel starts at the divide in all 67 hollows. This rule does not separate channel from hillslope on the AD surface.
- Measure 3. AD's head count rises with grid spacing (320, 409, 510, 529) and its median distance drops by one step of the 12 m block grid (from 33.9 m, two diagonal steps, to 24 m, two straight steps). The lidar's count is steady (98, 99, 95, 90) and its distance does not move. The nonlinear split control stays at 129 to 138 m; its channels were imposed from the lidar, so it is a reference.

## 4. Readings and expectations

| Reading | Rule | Value | Result |
|---|---|---|---|
| D-0 | mapped heads' median within a factor 1.5 of 120 m | 152 m, factor 1.27 | **holds** |
| D-1 | AD's median at most 0.5 times the real landscape's | 34 m against 147 m, 0.23 | **holds** |
| D-2 | nonlinear split's median 0.67 to 1.5 times the real landscape's | 128 m, 0.87 | **holds** |
| D-3 | linear split's median under 0.67 times the real landscape's | 65 m, 0.44 | **holds** |
| D-4, AD part | median ratio at most 0.5 | 1.22 (67 hollows, 0 with no channel) | **fails** |
| D-4, nonlinear part | median ratio 0.67 to 1.5 | 1.29 (67 hollows, 0 with no channel) | **holds** |
| D-5 | AD's largest median at least 1.5 times its smallest, lidar's change under 1.25 times | AD 1.41 times, lidar 1.02 times | **MIXED** |

What the outcomes mean, as fixed in the paste:

- D-1 and D-2 hold: the paper may say AD starts channels too close to the divide while the partition with nonlinear creep leaves about the field distance.
- D-4's AD part fails: the claim is about the landscape as a whole, not the mapped hollows. Do not say AD's channels fill the hollows.
- D-5 is mixed: keep the grid claim to channel steepness and relief.

Planner's expectations:

| Expectation | Held? |
|---|---|
| D-0 to D-3 hold | **held**, all four |
| D-4, nonlinear part holds | **held** (1.29) |
| D-4, AD part uncertain | it fails (1.22); the reason given for the doubt is what happened: the rule starts channels below the mapped heads |
| D-5 holds, AD's heads moving away from the divide as the grid coarsens (moderate confidence) | **not held**: MIXED, and AD's heads move toward the divide (34 m to 24 m), not away |

## 5. Where it is weak

- **Not independent.** D-1 to D-3 restate known head areas as distances. A head with a small area is close to the divide almost by definition.
- **Partly calibrated.** The 876 m2 threshold was read at the mapped heads, so the real landscape's heads are partly fitted to the field. The same rule is applied to every surface.
- **The nonlinear split's floor.** At S_c 0.50 the nonlinear split cannot hold a channel below 983 m2. That helps set its distance. It also makes only 45 heads where the real landscape has 98, so it leaves the right distance with about half the channels.
- **Unsettled loops.** Neither own-network split loop had settled (nonlinear pass 5, linear pass 20).
- **Resolution.** Distances on 12 m blocks are good to about one block. M&D rounded theirs to 10 m. AD's whole change in D-5 is one block step (33.9 m to 24 m), so its 1.41 is as much the block grid as the model; the rising head count (320 to 529) is the steadier sign that the grid changes AD's channels.
- **Mapped-head placement matters for D-0.** The 3 x 3 block search moved all 67 mapped heads to a neighboring block (the largest-area one, usually the next block down the hollow). Read at the block that holds the mapped point, the median is 96 m, not 152 m (0.80 times M&D's; D-0 would still hold). The 1 m axis of measure 2 gives 153 m from the divide to the head line, which agrees with the 3 x 3 reading. Both mapped-head medians are above or below the field 120 m by about a quarter; this is the reach of D-0.
- **Field and lidar distances are not the same measure.** M&D paced the hollow axis on the ground; measure 1 takes the longest D8 path on 12 m blocks, which can run up a side slope past the hollow's own head. The real landscape's 147 m and the mapped heads' 152 m are both above the field 120 m.
- **Measure 2 depends on where the rule's heads fall relative to the mapped axes.** The rule on the lidar itself starts 30 m below the mapped heads. A ratio near 1.2 for every surface but the linear split says more about the rule in these hollows than about the models; the nonlinear part of D-4 holds, but AD's 1.22 and the real landscape's 1.15 are not far apart either.
- **Measure 2 channel cells are routed on the lidar's 1 m D8** for every surface, as the paste requires ("everything downstream of each surface's heads"). A model channel that leaves its head in a different direction on its own surface is not followed.

## 6. Appendices

### A. Every choice made

1. Head sets: the stored Figure B sets, `<A35 run>/a35e/final.npz` (study-area heads). Not rebuilt; measure 3 rebuilds the 1 m ones as the check.
2. The lidar's 12 m block grid: `a27_common.md_products` on the head rule's lattice (offset 9 rows, 7 columns), the grid the rule itself runs on.
3. Distance: sum of center-to-center D8 steps (12 m or 17 m) along the longest upslope path from the head's block to a block with no donor. A head in a block with no donor has distance 0.
4. Model heads and rule-made real-landscape heads: read at the block that holds the head's 1 m cell, no snap. All fall inside the lattice.
5. Mapped heads (version 2): the largest-area block of the 3 x 3 blocks around the block that holds the mapped point (`a27_common.head_cell`). The Figure B code has no mapped-head set, so there was no earlier placement to copy; the own-block reading is given in section 5.
6. Variant (b): each model's own surface, block-averaged on the same lattice and routed by the same function. AD under the Péclet rule uses the AD surface.
7. Measure 2 axis: the a40-1 axis (Addendum 24 smoothed D8, from the head line up to the divide), walked from the divide down, then continued 300 m below the head line on the same smoothed D8 (`a24_common.path_1m`).
8. Measure 2 channel cells: every 1 m cell at or downstream of a surface's heads on the lidar's 1 m D8, using the heads of the whole domain so that a channel entering from outside the study area counts. With study-area heads only, the result changes in 1 hollow for the real landscape, the linear split and AD, and in none for the nonlinear split. For the nonlinear split the stored network after the 983 m2 rule is used.
9. "Within 5 m": the Euclidean distance from the axis cell's center to the nearest channel cell's center is 5 m or less. "Stays so for the next 5 m": every axis point from there through the next 5 m of path length also qualifies. An axis point with less than 5 m of axis left is not accepted.
10. "Channel starts above the mapped head by more than 10 m": unchanneled length less than the axis length to the head line minus 10 m.
11. AD under its own rule: cells of the 1 m plain AD surface where K0 A^m S is at least 0.5 U, from the Addendum 36 operators.
12. Measure 3: 2, 4 and 8 m surfaces brought to the 1 m lattice with `a26_measures.resample_to_1m` (bilinear), then the unchanged head rule; the 1 m surfaces go in as they are. The paste asks for the resampling at 8 m and for all grids to be treated the same; a 1 m surface resampled to 1 m is itself.
13. Measure 3, nonlinear split control: its heads are taken as the nonlinear split's are (rule network, less cells under 983 m2, then the cells no channel cell drains into). The rule alone is reported in the table beside it.
14. D-5 uses the medians of measure 1 (longest path, lidar's 12 m grid) at each spacing.
15. The figure is numbered fig5 so that no earlier Addendum 40 figure is overwritten. Its band is the paste's 100 to 170 m.

### B. Per-hollow table for measure 2

Unchanneled length from the divide along each mapped hollow's axis, meters.

| Hollow | Divide to mapped head line (m) | Real landscape (m) | Nonlinear split (m) | Linear split (m) | AD (m) | AD, Péclet rule (m) | AD, incision at least half of uplift (m) |
|---|---|---|---|---|---|---|---|
| 1 | 189 | 203 | 203 | 123 | 126 | 184 | 0 |
| 2 | 272 | 262 | 262 | 177 | 99 | 184 | 0 |
| 3 | 221 | 323 | 323 | 323 | 73 | 73 | 0 |
| 4 | 93 | 165 | 165 | 135 | 328 | 328 | 0 |
| 5 | 222 | 255 | 300 | 255 | 264 | 175 | 0 |
| 6 | 355 | 355 | 308 | 273 | 235 | 98 | 0 |
| 7 | 173 | 199 | 309 | 181 | 179 | 126 | 0 |
| 8 | 232 | 280 | 254 | 213 | 66 | 66 | 0 |
| 9 | 122 | 134 | 135 | 134 | 135 | 134 | 0 |
| 10 | 276 | 209 | 265 | 156 | 131 | 185 | 23 |
| 11 | 165 | 170 | 162 | 89 | 107 | 176 | 33 |
| 12 | 165 | 170 | 162 | 89 | 107 | 176 | 33 |
| 13 | 139 | 180 | 180 | 123 | 40 | 40 | 38 |
| 14 | 171 | 329 | 329 | 130 | 14 | 329 | 0 |
| 15 | 339 | 212 | 361 | 200 | 122 | 198 | 21 |
| 16 | 133 | 137 | 197 | 148 | 248 | 37 | 0 |
| 17 | 263 | 222 | 187 | 114 | 163 | 187 | 14 |
| 18 | 169 | 151 | 173 | 151 | 128 | 212 | 68 |
| 19 | 215 | 185 | 185 | 123 | 149 | 202 | 32 |
| 20 | 99 | 139 | 205 | 91 | 110 | 184 | 0 |
| 21 | 188 | 182 | 165 | 165 | 0 | 165 | 0 |
| 22 | 189 | 218 | 176 | 174 | 91 | 7 | 0 |
| 23 | 126 | 97 | 226 | 226 | 226 | 32 | 0 |
| 24 | 54 | 48 | 126 | 126 | 126 | 126 | 0 |
| 25 | 105 | 134 | 190 | 134 | 190 | 190 | 0 |
| 26 | 104 | 226 | 226 | 221 | 226 | 226 | 0 |
| 27 | 153 | 167 | 339 | 167 | 47 | 108 | 0 |
| 28 | 97 | 151 | 162 | 151 | 162 | 162 | 0 |
| 29 | 133 | 181 | 345 | 180 | 422 | 422 | 0 |
| 30 | 63 | 100 | 218 | 100 | 295 | 295 | 0 |
| 31 | 114 | 101 | 102 | 85 | 286 | 286 | 0 |
| 32 | 140 | 105 | 217 | 92 | 254 | 304 | 0 |
| 33 | 82 | 122 | 83 | 53 | 170 | 219 | 0 |
| 34 | 174 | 189 | 335 | 175 | 339 | 339 | 0 |
| 35 | 195 | 192 | 198 | 192 | 400 | 400 | 0 |
| 36 | 249 | 252 | 237 | 178 | 441 | 420 | 0 |
| 37 | 154 | 322 | 322 | 235 | 322 | 269 | 0 |
| 38 | 119 | 218 | 150 | 130 | 239 | 218 | 0 |
| 39 | 218 | 271 | 344 | 344 | 322 | 186 | 0 |
| 40 | 206 | 193 | 383 | 185 | 163 | 383 | 0 |
| 41 | 160 | 150 | 136 | 104 | 265 | 356 | 0 |
| 42 | 118 | 119 | 119 | 119 | 267 | 267 | 0 |
| 43 | 99 | 241 | 241 | 241 | 241 | 241 | 0 |
| 44 | 210 | 211 | 319 | 199 | 360 | 220 | 0 |
| 45 | 155 | 155 | 172 | 125 | 290 | 89 | 0 |
| 46 | 112 | 228 | 228 | 183 | 181 | 85 | 0 |
| 47 | 139 | 162 | 205 | 205 | 205 | 205 | 0 |
| 48 | 169 | 146 | 168 | 122 | 281 | 281 | 0 |
| 49 | 126 | 183 | 183 | 113 | 55 | 183 | 0 |
| 50 | 258 | 341 | 359 | 192 | 329 | 329 | 0 |
| 51 | 127 | 158 | 158 | 158 | 158 | 158 | 0 |
| 52 | 279 | 186 | 345 | 345 | 20 | 177 | 0 |
| 53 | 198 | 234 | 246 | 173 | 73 | 246 | 0 |
| 54 | 151 | 291 | 160 | 106 | 121 | 160 | 44 |
| 55 | 133 | 239 | 256 | 90 | 136 | 151 | 34 |
| 56 | 66 | 126 | 110 | 110 | 110 | 110 | 10 |
| 57 | 99 | 195 | 141 | 110 | 141 | 154 | 63 |
| 58 | 187 | 163 | 238 | 140 | 118 | 163 | 38 |
| 59 | 144 | 269 | 180 | 111 | 123 | 193 | 73 |
| 60 | 121 | 136 | 163 | 74 | 74 | 101 | 0 |
| 61 | 115 | 156 | 177 | 157 | 177 | 177 | 0 |
| 62 | 140 | 171 | 114 | 97 | 108 | 108 | 0 |
| 63 | 153 | 186 | 186 | 186 | 186 | 186 | 0 |
| 64 | 129 | 163 | 163 | 81 | 194 | 12 | 0 |
| 65 | 56 | 104 | 109 | 104 | 127 | 104 | 0 |
| 66 | 182 | 136 | 163 | 74 | 74 | 101 | 0 |
| 67 | 176 | 320 | 320 | 108 | 95 | 95 | 0 |

### C. Run ids and cost

- Run directory: `$GROUP_HOME/lemcvt_results/20261228T181956Z_a40c_ttv_divide_to_head/` (`measure.json`, `arrays.npz`, `tables.md`, `per_hollow.md`, `figs.json`, `pub/`).
- Code: `reports/v2/scripts/a40c_measure.py`, `reports/v2/scripts/a40c_post.py`.
- Jobs (serc, 2 CPUs, 24 GB, 30 min limit): 57322873 (measures, 57 s), 57323146 and 57323309 (figure, 23 s each).
- Cost: estimate printed first, 0.2 core-hours; used 0.06 core-hours. Addendum 40 total 0.16 core-hours. The jobs are far shorter than the cluster's recommended job length because the whole task is under a minute of work.
- Inputs: Addendum 35 heads (`20261210T183455Z_a35_ttv_slope_area_heads_map`), Addendum 34 own-network split surfaces (`20261208T203543Z_a34c_ttv_K_D_scorecard`), Addendum 36 plain AD at 1, 2, 4, 8 m, Addendum 37 nonlinear split control at 1, 2, 4, 8 m, Addendum 24 smoothed D8, the a40-1 hollow axes, `md1989_table1.csv`.

### D. The paste, quoted in full

> [2026-12-28 PST] Paste a40-3 (Addendum 40, continued): Tennessee Valley, how much unchanneled ground does each model leave between the divide and its channels?
>
> WHY
> A hollow can only exist where the channel has not reached. Montgomery & Dietrich (1989, Table 1) measured the distance from each channel head up the hollow axis to the drainage divide ("source-basin length"): 63 heads, median 120 m, middle half 100 to 170 m. Measure the same distance for every model. Post-processing only. One stop, at the end.
>
> LABEL: The head AREAS are already known (median 5,112 m2 real landscape, 5,616 nonlinear split, 1,296 linear split, 720 AD), so short AD and linear distances are expected. Say in the summary that readings D-1 to D-3 are a field check in meters, not an independent prediction. D-4 and D-5 have not been seen.
>
> SURFACES AND HEADS (stored; field values U 65 m/Myr, K0 1.338e-5, m 0.33, n 1, D 0.004643 m2/yr, S_c 0.50 where nonlinear)
> - Head sets exactly as the scorecard section 3.4 and paper Figure B, all from the area x slope2 rule (876 m2, 12 m blocks) on each surface itself: real landscape (98), nonlinear split own network (45), linear split own network (436), plain AD (320).
> - Mapped heads: Steve's 67, version 2. Field reference: M&D Table 1 (md1989_table1.csv).
> - Report only: AD under the Peclet head rule (Figure B).
> - For measure 3: plain AD at 1, 2, 4, 8 m (Addendum 36); nonlinear split control at 1, 2, 4, 8 m (Addendum 37); the lidar's own grids at 1, 2, 4, 8 m.
> Check the head counts against the numbers above before going on. If they differ, stop and report. Never read the channels or channel_heads layers of md1989_fig3.gpkg.
>
> MEASURE 1: divide-to-head distance, every head
> - For each head, the longest upslope D8 path from the head's 12 m block to the divide, on the lidar's 12 m block grid. Read every surface's heads on this same real-landscape grid, so the question is "how far below the real divide does this model start its channels?"
> - Place heads exactly as Figure B did: model heads and rule-made real-landscape heads are never snapped; only the mapped heads use the 3 x 3 block search.
> - Report per surface: number of heads, median, middle half, 5th and 95th percentiles, share under 50 m, and the median divided by the real landscape's.
> - Repeat (a) following the largest-area donor upslope instead of the longest path; (b) on each model's own 12 m surface.
>
> MEASURE 2: unchanneled length in the 67 mapped hollows
> - Use the a40-1 axis of each hollow. Walk down from the divide. Unchanneled length = distance to the first axis point with a model channel cell within 5 m that stays so for the next 5 m of axis. Channel cells = everything downstream of each surface's heads, for every surface alike. Extend the axis 300 m below the mapped head on the smoothed D8 path.
> - If no channel is met, count the hollow as "no channel" and leave it out of the medians.
> - Report per surface: median length, the per-hollow ratio to the mapped head's own distance (median, middle half), the count of "no channel", and the count where the channel starts above the mapped head by more than 10 m.
> - Report only: AD under its own rule (incision at least half of uplift).
>
> MEASURE 3: does the grid move the channel heads?
> - Apply the same head rule (876 m2, 12 m blocks) to the 1, 2, 4 and 8 m surfaces of plain AD, the nonlinear split control and the lidar. For 8 m, resample to 1 m (bilinear) before the 12 m block mean; treat all four grids the same way so the step is not a difference between them, and check that the 1 m result still gives the known head counts.
> - Report the number of heads and the measure 1 distance at each grid.
> - The split control's channels were imposed from the lidar, so its result is a reference, not a test.
>
> READINGS (fixed now)
> - D-0, the measure matches the field. Holds if the mapped heads' median distance is within a factor of 1.5 of M&D's 120 m. If it fails, compare models only with the mapped heads and say so.
> - D-1, AD starts its channels too close to the divide. Holds if AD's median is at most 0.5 x the real landscape's.
> - D-2, the nonlinear split leaves the right distance. Holds if its median is 0.67 to 1.5 x the real landscape's.
> - D-3, the linear split does not. Holds if its median is below 0.67 x the real landscape's.
> - D-4, the same inside the mapped hollows (measure 2). AD part holds if its median ratio is at most 0.5. Nonlinear part holds if its median ratio is 0.67 to 1.5. If a surface has "no channel" in more than half the hollows, call its part UNREADABLE and report the count.
> - D-5, the grid moves AD's channel heads. HOLDS if the largest of AD's four medians is at least 1.5 x the smallest and the lidar's own four medians change by less than 1.25 x. DOES NOT if AD's change by 1.25 x or less. Otherwise MIXED.
>
> WHAT EACH OUTCOME MEANS (fixed now)
> - D-1 and D-2 hold: the paper may say that AD starts channels too close to the divide, while the partition with nonlinear creep leaves about the field distance.
> - D-4's AD part fails: the claim is about the landscape as a whole, not the mapped hollows. Do not say that AD's channels fill the hollows.
> - D-1 fails: drop the argument.
> - D-5 holds: the paper may say that grid spacing moves where AD's channels begin. D-5 does not hold or is mixed: keep the grid claim to channel steepness and relief.
>
> PLANNER'S EXPECTATIONS (report each as held or not)
> - D-0 to D-3 hold.
> - D-4: the nonlinear part holds. The AD part is uncertain: on the earlier fitted AD surface this same rule started channels below the mapped heads, not above.
> - D-5 holds, with AD's heads moving away from the divide as the grid coarsens. Moderate confidence.
>
> CAVEATS TO STATE IN THE REPORT
> - The 876 m2 threshold was read at the mapped heads, so the real landscape is partly calibrated. The same rule is applied to every surface.
> - At S_c 0.50 the nonlinear split cannot hold a channel below 983 m2, which helps set its distance. It also makes only 45 heads against 98.
> - Neither own-network split loop had settled.
> - Distances on 12 m blocks are good to about one block. M&D rounded theirs to 10 m.
>
> FIGURE (a35_pubstyle.py; title is a question; caption "What it shows" only, short; new file, do not overwrite)
> "How far below the divide do channels begin?" Panel a: distribution of measure 1 for M&D Table 1, mapped heads, real landscape, nonlinear split, linear split, AD, with the M&D middle half as a band. Panel b: median distance against grid spacing for AD, the split control and the lidar.
> Render and look at it before it goes in.
>
> RULES
> - Same standing rules as a40-1. Confirm v2.3-tiles against origin and that the a40-2 report is committed. Where this paste and the repo disagree, the repo wins: report and stop.
> - Print a cost estimate first. Stop and report at 5 core-hours.
> - Code reports/v2/scripts/a40c_*.py; figure in reports/v2/figures/a40/; run directory $GROUP_HOME/lemcvt_results/*_a40c_ttv_divide_to_head/.
>
> REPORT AND STOP
> reports/v2/<YYYYMMDDTHHMM>PST_ttv_divide_to_head.md: (1) plain summary, at most 8 lines, starting with D-0, then D-1 to D-5; (2) state check; (3) results, one table per measure, one figure; (4) readings and expectations, held or not; (5) where it is weak; (6) appendices: this paste quoted in full, the per-hollow table for measure 2, run ids, cost, every choice made. No em dashes. American spelling. Commit and push on v2.3-tiles. Do not merge or tag.
