# Tennessee Valley: is AD's hollow set by the landscape or by the grid? (Addendum 40, paste a40-1)

Paste a40-1 is quoted in full in appendix A and saved as `reports/directives/2026-12-28_v2_addendum_40_ttv_hollow_zone.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. Post-processing only: no solve was run and no earlier addendum's file was changed. The readings and what they mean were fixed in the paste before any result.

"Positive zone" below always means cells where the five-point Laplacian of the model surface is above zero, on that surface's own grid. W is its width across the valley; L is its length up the valley from the head line.

## 1. Summary

1. **W-1 is MIXED.** At the mapped head AD's positive zone is 1.0, 3.4, 12 and 28 m wide on the 1, 2, 4 and 8 m grids. That is 1.0, 1.7, 3.0 and 3.6 cells. The width grows faster than the grid (median exponent p = 1.53, 49 hollows), so it is not physical, but it is more than 2 cells wide at 4 and 8 m, so the fixed rule does not call it grid-set either.
2. **L-1 is UNREADABLE.** At 1 m the zone reaches the divide in 47 of 67 hollows; it fills the valley above the head. The count falls to 27, 20 and 11 at 2, 4 and 8 m, and the median length falls from 133 to 66 m (ratio 2.0).
3. **F-1 fails.** At 1 m, 27 % of upper-hollow cells are positive against 30 % of hillslope cells outside the traced hollows (ratio 0.89; it needed 2). **F-2 fails:** 1.0 m against a traced width of 37 m.
4. **The one-cell width at 1 m comes largely from the routing.** On the smoothed lidar's own flow lines the same model gives 7.4 m at 1 m and 20, 21, 32 m on the coarser grids (p = 0.34). Report only, not read.
5. **One expectation did not hold.** The nonlinear split control has a positive Laplacian on 43 to 44 % of upper-hollow hillslope cells on every grid, against 12 to 13 % outside the traced hollows. The linear split has none.
6. The real landscape through the 11 m window: 19 m wide at the head, reaching the divide in 42 of 67 hollows, 1.56 times more common in the upper hollows than outside.
7. By the paste's fixed meaning, a mixed and an unreadable reading support no claim either way. Leaving out hollow 28 changes nothing. Cost: 0.05 core-hours.

## 2. State check

- `v2.3-tiles` at `c59cb99`, equal to `origin/v2.3-tiles` after a fetch.
- The three Addendum 39 reports are committed (`20261218T1105PST_ap_gm_sc_test_dip.md`, `20261218T1510PST_ap_gm_ttv_routed_area.md`, `20261218T1525PST_figure_A_1m.md`).
- No job was running.
- Every surface the paste names was stored. The plain AD surfaces are stored in double precision on all four grids (`fit/dx<d>_plain.npy`), so none was re-solved.
- The paste and the repo did not disagree on anything.

## 3. Results

### 3.1 The identity

On the plain AD surfaces, "Laplacian > 0" and "incision > U" pick the same cells on every grid: no cell disagrees out of 3,136,813 (1 m), 764,033 (2 m), 190,347 (4 m) and 47,237 (8 m) counted cells. The largest residual of the steady equation is 1.4e-8 of U. Held (outlet) cells (4, 4, 4, 5) and domain-edge cells (8,456, 4,142, 1,968, 966) are left out.

### 3.2 Plain AD at field values, by grid (primary)

Median (middle half) over all 67 hollows, zeros included. Traced hollow width on the same transects: 37.3 m (28.0 to 50.0) on transect 1 and 44.7 m (35.4 to 56.6) on transect 2. Median distance from the head line to the divide along the axis: 153 m (120 to 192).

**Table 1. Plain AD at field values.**

| Grid spacing (m) | W, transect 1 (m) | in cells | W = 0 (count) | W, transect 2 (m) | in cells | W = 0 (count) | L (m) | L ÷ distance to the divide | Reach the divide (of 67) | L, 4 m distance (m) | Reach the divide, 4 m | Positive share, upper hollows | Positive share, hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.00 (0.10 to 2.00) | 1.00 (0.10 to 2.00) | 16 | 1.00 (0.15 to 1.75) | 1.00 (0.15 to 1.75) | 15 | 133 (98 to 179) | 1.00 (0.69 to 1.00) | 47 | 112 (50 to 157) | 33 | 0.265 | 0.299 | 0.89 |
| 2 | 3.40 (2.00 to 6.55) | 1.70 (1.00 to 3.28) | 9 | 2.80 (2.00 to 7.10) | 1.40 (1.00 to 3.55) | 11 | 104 (39 to 153) | 0.68 (0.26 to 1.00) | 27 | 85 (8 to 133) | 19 | 0.353 | 0.348 | 1.02 |
| 4 | 12.00 (4.33 to 24.00) | 3.00 (1.08 to 6.00) | 11 | 9.60 (1.78 to 22.60) | 2.40 (0.44 to 5.65) | 14 | 98 (33 to 145) | 0.59 (0.26 to 0.99) | 20 | 49 (6 to 102) | 7 | 0.411 | 0.358 | 1.15 |
| 8 | 28.45 (11.95 to 49.60) | 3.56 (1.49 to 6.20) | 8 | 22.65 (9.93 to 40.20) | 2.83 (1.24 to 5.03) | 12 | 66 (22 to 125) | 0.50 (0.15 to 0.70) | 11 | 38 (1 to 102) | 6 | 0.460 | 0.326 | 1.41 |

Grid exponent p of W (hollows with W > 0 on all four grids): transect 1 median 1.53 (1.29 to 1.89), 49 hollows; transect 2 1.42 (1.15 to 1.80), 44 hollows. The 1 to 2 m step alone: transect 1 1.58 (1.00 to 3.03), 51 hollows; transect 2 1.03 (0.97 to 2.87), 49 hollows.

What the table says:

- **Width.** From 1 to 8 m the grid spacing grows 8 times and the width grows 28 times. A physical width would stay the same; a width of one cell would grow 8 times. It does neither: the zone is one cell wide at 1 m and three to four cells wide at 4 and 8 m.
- **Length.** At 1 m the zone runs to the divide in most hollows. On coarser grids it stops sooner. With the 4 m distance the fall is steeper (112 to 38 m).
- **Where it sits.** At 1 m the zone is slightly less common in the upper hollows than on the hillslope outside them. The ratio rises with grid spacing to 1.41 at 8 m.
- **Open slopes.** The share of positive cells among cells with a drainage area under 100 m² is 0.22, 0.23, 0.15 and 0.04 at 1, 2, 4 and 8 m. Above 1,000 m² it is 0.82 to 0.99 on every grid (appendix B).

Without hollow 28 (66 hollows): W on transect 1 is 1.00, 3.23, 12.00, 27.10 m (1.00, 1.61, 3.00, 3.39 cells); p 1.54 (48 hollows); 46, 26, 19, 10 reach the divide; share ratio 0.89 at 1 m. The readings are the same.

![Does AD's hollow keep its size as the grid changes?](figures/a40/fig1_hollow_size_vs_grid.png)

**Figure 1.** *What it shows:* (a) The width of AD's positive zone rises from one cell at 1 m to about 28 m at 8 m, steeper than the one-cell line, and stays under the traced width. (b) Its length above the head line falls from 133 to 66 m as the grid coarsens. Whiskers that end at the bottom of panel a reach 0.1 m.

![Where does AD put its hollows?](figures/a40/fig2_where_AD_puts_hollows.png)

**Figure 2.** *What it shows:* At 1 m AD's positive cells are one-cell threads fanning over the slopes and the traced hollows alike; on coarser grids the threads merge into bands several cells wide. The 300 m window holds 8 mapped heads, the most of any window.

### 3.3 The split controls, hillslope cells only (measure 7)

**Table 2. Share of hillslope cells with a positive five-point Laplacian.**

| Grid spacing (m) | Nonlinear split, upper hollows | Nonlinear split, hillslope outside the traced hollows | Nonlinear split, all hillslope cells | Linear split, upper hollows | Linear split, all hillslope cells |
|---|---|---|---|---|---|
| 1 | 0.436 | 0.129 | 0.202 | 0 | 0 |
| 2 | 0.429 | 0.128 | 0.200 | 0 | 0 |
| 4 | 0.434 | 0.126 | 0.186 | 0 | 0 |
| 8 | 0.442 | 0.123 | 0.181 | 0 | 0 |

- **Nonlinear split.** About 44 % of upper-hollow hillslope cells are positive, 3.4 times the share outside the traced hollows, and the numbers do not move with the grid. The planner expected almost none.
- **Linear split.** The Laplacian is -U/D = -0.014 per meter on every hillslope cell, so none is positive. The stored surfaces confirm it: the median is -0.014 and no cell is positive on any grid.
- This was measured as shares only. The nonlinear split's W and L were not asked for and were not measured.

### 3.4 Routing check (report only, not read)

The Addendum 36 report section 10 runs are stored (row S1: plain AD on the smoothed lidar, same K0, D and U). They used the D8 drainage areas of the smoothed lidar's own routing, and so does the largest-area cell here.

**Table 3. Plain AD on the smoothed lidar's own D8.**

| Grid spacing (m) | W, transect 1 (m) | in cells | W = 0 (count) | L (m) | Reach the divide (of 67) | Positive share, upper hollows | hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|---|
| 1 | 7.35 (1.00 to 29.65) | 7.35 | 11 | 85 (29 to 137) | 21 | 0.357 | 0.374 | 0.95 |
| 2 | 19.80 (2.38 to 47.00) | 9.90 | 10 | 94 (31 to 134) | 21 | 0.399 | 0.391 | 1.02 |
| 4 | 21.15 (9.90 to 53.03) | 5.29 | 9 | 88 (28 to 135) | 16 | 0.423 | 0.375 | 1.13 |
| 8 | 32.15 (12.53 to 52.00) | 4.02 | 6 | 66 (24 to 127) | 9 | 0.469 | 0.330 | 1.42 |

p on transect 1: 0.34 (0.06 to 1.31), 51 hollows; the 1 to 2 m step alone 0.79 (0.13 to 2.48), 52 hollows.

With smooth flow lines the zone at 1 m is 7 cells wide, not one, and the width changes far less with the grid (4.4 times from 1 to 8 m, against 28 times). So the one-cell width in Table 1 comes largely from the thread-like flow lines that D8 makes on the rough 1 m lidar. The length does not reach the divide in most hollows here (21 of 67 at 1 m), and the zone still does not pick out the hollows (ratio 0.95 at 1 m).

### 3.5 Fitted AD surfaces (report only, not read)

K and D change with the grid (K 8.6, 5.2, 3.4, 2.3 times K0; D 0.00091, 0.00101, 0.00126, 0.00140 m²/yr at 1, 2, 4, 8 m).

| Grid spacing (m) | W, transect 1 (m) | in cells | L (m) | Reach the divide (of 67) | Share ratio |
|---|---|---|---|---|---|
| 1 | 1.35 (1.00 to 2.03) | 1.35 | 153 (120 to 192) | 67 | 1.11 |
| 2 | 4.00 (2.15 to 6.43) | 2.00 | 152 (116 to 192) | 60 | 1.30 |
| 4 | 16.00 (8.45 to 22.18) | 4.00 | 124 (90 to 163) | 27 | 1.57 |
| 8 | 25.75 (16.00 to 40.25) | 3.22 | 86 (49 to 146) | 7 | 1.81 |

p on transect 1: 1.48 (1.16 to 1.75), 65 hollows. The pattern is the same as at field values.

### 3.6 The real landscape, 11 m curvature window (measure 6, descriptive)

These are not comparable with Tables 1 to 3: the window sets a minimum width of its own.

| Surface (all measured on the 1 m lattice) | W, transect 1 (m) | W = 0 (count) | L (m) | Reach the divide (of 67) | Positive share, upper hollows | hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|
| Real landscape (1 m lidar) | 18.7 (10.2 to 29.0) | 7 | 133 (98 to 172) | 42 | 0.566 | 0.362 | 1.56 |
| AD solved at 1 m | 7.65 (0.00 to 35.17) | 30 | 36 (0 to 111) | 14 | 0.318 | 0.369 | 0.86 |
| AD solved at 2 m | 16.00 (0.00 to 40.88) | 19 | 76 (17 to 129) | 18 | 0.384 | 0.405 | 0.95 |
| AD solved at 4 m | 22.00 (8.53 to 44.55) | 15 | 85 (29 to 133) | 16 | 0.431 | 0.386 | 1.12 |
| AD solved at 8 m | 32.50 (12.38 to 48.83) | 14 | 93 (34 to 136) | 13 | 0.468 | 0.341 | 1.37 |

Through the same window the real landscape's concave zone is about 19 m wide at the head (half the traced width) and reaches the divide in 42 of 67 hollows. The AD surface solved at 1 m shows no concave zone at the largest-area cell in 30 of 67 hollows.

## 4. Readings and expectations

**Readings (fixed rules, transect 1 primary).**

| Reading | Result | Numbers |
|---|---|---|
| W-1, width | MIXED | p = 1.53 (needs 0.7 or more for grid-set: met). Median W = 1.00, 1.70, 3.00, 3.56 cells (needs 2 or fewer on all four for grid-set: not met at 4 and 8 m). Not physical: p is far above 0.3 and W is under 3 cells at 1 and 2 m. Transect 2: MIXED (p 1.42; 1.00, 1.40, 2.40, 2.83 cells). |
| L-1, length | UNREADABLE | 47 of 67 reach the divide at 1 m (more than half). The zone fills the valley above the head. Beside it: grid medians 133, 104, 98, 66 m, ratio 2.00. With the 4 m distance: 33 of 67 reach the divide at 1 m (under half), ratio 2.90, which the rule would call grid-set. |
| F-1, does the zone pick out the hollows? | Fails | Ratio 0.89 at 1 m (1.02, 1.15, 1.41 at 2, 4, 8 m). |
| F-2, field width? | Fails | 1.00 m against 37.3 m on transect 1; 1.00 m against 44.7 m on transect 2. |

**What it means, by the paste's fixed list.** "Anything mixed or unreadable: report the numbers and make no claim either way." Both primary readings fall there. The numbers do not support withdrawing the claim (the width is not physical by any of the rule's parts), and they do not meet the rule for calling the transition a grid artifact.

**Planner's expectations.**

| Expectation | Held? |
|---|---|
| W-1 grid-set, about 1 to 2 cells wide on every grid | Not held. 1 to 1.7 cells at 1 and 2 m, 3 to 3.6 cells at 4 and 8 m; MIXED. |
| L-1 unreadable | Held (47 of 67 at 1 m). |
| F-1 fails | Held (0.89). |
| F-2 fails | Held (1.0 m against 37 m). |
| Nonlinear split control has almost no positive cells in the upper hollows | Not held. 43 to 44 % on every grid, against 12 to 13 % outside the traced hollows. |

**Caveats the paste asked for.**

- Flow lines are fixed from each grid's lidar, so the zone's position is partly inherited from the real landscape. That favors AD on F-1, and F-1 still fails at 1 m. The same holds for the split controls: their channel network is the lidar's, so the place where their hillslopes turn concave is partly inherited too.
- D8 sends flow down one-cell lines. The routing check (section 3.4) shows that this matters: on the smoothed lidar's flow lines the zone is 7 cells wide at 1 m, not one.
- No model here stores sediment. At steady state every cell lowers at U, so a positive Laplacian is not a colluvial deposit.

## 5. Where it is weak

1. **W-1 turns on one clause.** The exponent says the width is set by the grid; the "2 cells or fewer on all four grids" clause is what makes the reading MIXED. I applied the rule as written.
2. **The transect often picks a neighbor.** The largest-area cell is more than 15 m from the transect's center in 23, 20, 22 and 24 of 67 hollows at 1, 2, 4 and 8 m, so W is sometimes measured on the next valley or a larger channel. Taking the largest-area cell within 15 m instead (my addition, not a reading) gives 1.00, 1.25, 2.74 and 3.09 cells: still MIXED.
3. **W = 0 is common** (16, 9, 11, 8 of 67 on transect 1). In those hollows the largest-area cell itself has incision at or below U. They are in the medians and not in p.
4. **The 60 m limit cuts wide runs.** The run reaches the end of transect 1 in 1, 4, 8 and 13 hollows at 1, 2, 4 and 8 m, so W at 8 m is a lower bound for those.
5. **The axis is the longest path, not always the hollow's center line.** In 1 hollow it does not pass through the traced polygon, and transect 2 does not cross the traced polygon at the axis in 3.
6. **L depends on the search distance.** With 8 m the reading is unreadable; with 4 m it would be grid-set. The 8 m distance is the fixed one.
7. **The routing check and the fitted surfaces are stored in single precision.** On the primary surfaces the single-precision copy flips the sign of the Laplacian on 1.1 % of cells at 1 m (0.17 %, 0.02 %, 0.01 % at 2, 4, 8 m). Table 3's 1 m row carries that noise.
8. **The plain AD surface at field values is not a realistic landscape** (Addendum 36: channel steepness 20 times the reference at 1 m). The fitted surfaces show the same pattern, but they are report only.
9. **The nonlinear split result is a share, not a size.** I did not measure its W, L or grid exponent, so it does not yet say that the nonlinear split has a hollow of the field width.
10. **Figure 2's window is one of 329** tied at 8 heads; it is the first in row order, not a chosen one.
11. "Hillslope outside the traced hollows" is limited to the study area, where the hollows were traced.

## 6. Appendices

### A. Paste a40-1, quoted in full

> [2026-12-28 PST] Paste a40-1 (Addendum 40): Tennessee Valley, is AD's hollow set by the landscape or by the grid?
>
> WHY
> The JGR-ES associate editor says the co-located AD model has a natural hillslope-to-channel transition (the hollow): a zone of positive Laplacian upslope of the channel head. If that zone is physical, its size should not depend on grid spacing. Measure its WIDTH across the valley and its LENGTH along the valley at 1, 2, 4 and 8 m, and compare both with the mapped hollows. Post-processing only. One stop, at the end. Readings are fixed below, before any result.
>
> SURFACES (reuse stored ones, no new parameters)
> - Primary: plain AD at field values on the 1, 2, 4, 8 m grids (Addendum 36 Part A, run 20261211T181538Z_a36_ttv_published_AD_fixes). U 65 m/Myr, K0 1.338e-5, m 0.33, n 1, D 0.004643 m2/yr. If a surface was not stored, re-solve it with a36_fit.py unchanged and say so.
> - Reference: nonlinear split control on the same grids (Addendum 37 run, lidar network less cells under A_min), hillslope cells only.
> - Report only, do not read: the fitted AD surfaces (Addendum 23 at 1 m; Addendum 26 Part B at 2, 4, 8 m). Their K and D change with the grid, so a physical length could change too.
> - Routing check, report only: the plain AD runs of the Addendum 36 report section 10 (smoothed lidar), if stored. State which drainage areas they used.
> - Field data: Steve's 67 heads (version 2) and 67 traced hollows; head lines and upper hollows (U_L) from Addendum 29. Never read the channels or channel_heads layers of md1989_fig3.gpkg.
>
> DEFINITION
> On each surface's own grid, compute the Laplacian with the model's five-point stencil. "Positive zone" = cells with Laplacian > 0. On a steady AD surface this equals incision > U. Check that identity in code and report the share of cells that disagree. Leave out outlet cells and cells on the domain edge.
>
> FIXED LOCATIONS (set once from the 1 m lidar, used on every grid)
> - Axis of each hollow: route D8 on the Addendum 24 smoothed lidar (sigma 6 m); take the longest path that reaches the head line, up to the divide.
> - Transect 1: the head line direction through the mapped head, extended to 60 m each side.
> - Transect 2: perpendicular to the axis, halfway between the head line and the upper end of the traced hollow, also 60 m each side.
>
> MEASURES, per hollow and per grid
> 1. Width W on each transect: the length in meters of the unbroken positive run that contains the transect's largest-area cell on that grid. If that cell is not positive, W = 0; count these. Report W in meters and in cells (W / grid spacing).
> 2. Length L: distance along the axis from the head line up to the highest point reached by an unbroken positive zone. A point on the axis counts as positive if a positive cell lies within 8 m of it, on every grid; gaps up to 8 m are allowed. Report L in meters and as a share of the distance from the head line to the divide. Count hollows where L is at least 0.9 of that distance ("reaches the divide").
>    Because 8 m is generous on the 1 m grid, repeat L with a 4 m distance as a sensitivity.
> 3. Where the zone sits: the share of cells that are positive in the upper hollows (U_L), and in hillslope outside all traced hollows (leave out cells with lidar 12 m-block drainage area of at least 6,000 m2). Report the ratio of the two shares.
> 4. Traced hollow width on the same transects (transect 1 should give a median near 37 m).
> 5. Grid exponent p for W: slope of log W against log grid spacing over the four grids, per hollow, using hollows with W > 0 on all four. Report the median, middle half and number used. Also report the 1 to 2 m step alone, because W cannot be smaller than about one cell and that pushes p up on coarse grids.
> 6. Real landscape, descriptive: W and L on the 1 m lidar with the 11 m curvature window used for crest curvature. For a like-for-like comparison, resample the four AD surfaces to 1 m (bilinear) and measure them the same way. Do not mix these with measures 1 to 5: the window sets a minimum width of its own.
> 7. Nonlinear split control: share of upper-hollow hillslope cells with a positive Laplacian on each grid. Also state what the linear split gives (Laplacian = -U/D on every hillslope cell, so none).
> Give medians, middle halves and counts out of 67. Repeat the main results without hollow 28.
>
> READINGS (fixed now; transect 1 is primary, transect 2 is reported beside it)
> - W-1, width. GRID-SET if median p >= 0.7 and median W <= 2 cells on all four grids. PHYSICAL if median p <= 0.3 and median W >= 3 cells at 1 and 2 m. Otherwise MIXED.
> - L-1, length. Use the ratio of the largest to the smallest of the four grid medians. PHYSICAL if <= 1.25; GRID-SET if >= 2; otherwise MIXED. If more than half the hollows reach the divide on any grid, call L-1 UNREADABLE instead and say the zone fills the valley above the head.
> - F-1, does AD's zone pick out the hollows? Holds if the share ratio of measure 3 is at least 2 at 1 m.
> - F-2, does AD's zone have the field width? Holds if median W at 1 m is within a factor of 1.5 of the median traced width on the same transect.
>
> WHAT EACH OUTCOME MEANS (fixed now)
> - Width and length both grid-set: AD's transition is a grid artifact. The AE's point supports a partition.
> - Width grid-set, length physical: concede that AD carries a real length along the valley, but its hollow is only as wide as a cell.
> - Width physical: the AE is right on this point. Withdraw the claim that the grid sets AD's transition.
> - Anything mixed or unreadable: report the numbers and make no claim either way.
> - F-1 and F-2 are separate: a grid-independent zone can still be in the wrong place or the wrong size.
>
> PLANNER'S EXPECTATIONS (report each as held or not)
> - W-1 grid-set, about 1 to 2 cells wide on every grid.
> - L-1 unreadable: at field values the zone reaches the divide in most hollows. Low confidence.
> - F-1 fails: positive cells are common on open slopes too. F-2 fails: far narrower than 37 m.
> - The nonlinear split control has almost no positive cells in the upper hollows. This is a limit of our model and must be stated plainly.
>
> CAVEATS TO STATE IN THE REPORT
> - Flow lines are fixed from each grid's lidar, so the zone's position is partly inherited from the real landscape. That favors AD on F-1.
> - D8 sends flow down one-cell lines, so a one-cell width may come partly from the router. Say what the routing check shows, or that it could not be run.
> - No model here stores sediment. At steady state every cell lowers at U, so a positive Laplacian is not a colluvial deposit.
>
> FIGURES (a35_pubstyle.py; titles are questions; captions "What it shows" only, short)
> 1. "Does AD's hollow keep its size as the grid changes?" Left: W against grid spacing (log axes), median and middle half, with a one-cell line and the traced width. Right: L against grid spacing, with the median distance to the divide.
> 2. "Where does AD put its hollows?" One 300 m window on the 1 m hillshade, four panels (1, 2, 4, 8 m): positive cells, traced hollows, mapped heads, transect 1. Pick the window with the most mapped heads. Do not choose it by how the result looks.
> Render and look at both before they go in.
>
> RULES
> - Before starting: confirm v2.3-tiles against origin, the Addendum 39 reports committed, no job running. Where this paste and the repo disagree, the repo wins: report and stop.
> - serc, no --account; nothing heavy on login nodes. Print a cost estimate first. Stop and report at 10 core-hours.
> - Code reports/v2/scripts/a40_*.py; figures reports/v2/figures/a40/; run directory $GROUP_HOME/lemcvt_results/*_a40_ttv_hollow_zone/. Do not change any earlier addendum's files.
> - Never commit papers/, PDFs, manuscripts, rasters, point clouds, working-with-steve.md, cry_for_help.txt or the geology map.
>
> REPORT AND STOP
> reports/v2/<YYYYMMDDTHHMM>PST_ttv_hollow_zone.md: (1) plain summary, at most 8 lines, starting with W-1 and L-1; (2) state check; (3) results, one table by grid, two figures; (4) readings and expectations, held or not; (5) where it is weak; (6) appendices: this paste quoted in full, the per-hollow table, run ids, cost, every choice made. No em dashes. American spelling. Commit and push on v2.3-tiles. Do not merge or tag.

### B. Full tables

#### all 67 hollows

Traced hollow width: transect 1 median 37.3 (28.0 to 50.0) m; transect 2 44.7 (35.4 to 56.6) m (Addendum 28 fill width, median 37.3 m). Distance from the head line to the divide along the axis: 153 (120 to 192) m; to the upper end of the traced hollow: 65 (39 to 101) m. Transect 1 runs through the traced polygon at the head in 66 hollows; transect 2 at the axis in 64; the axis passes through the traced polygon in 66.

**Plain AD at field values (primary). Median (middle half).**

| Grid spacing (m) | W, transect 1 (m) | in cells | W = 0 (count) | W, transect 2 (m) | in cells | W = 0 (count) | L (m) | L ÷ distance to the divide | Reach the divide (count) | L, 4 m distance (m) | Reach the divide, 4 m (count) | Positive share, upper hollows | Positive share, hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.00 (0.10 to 2.00) | 1.00 (0.10 to 2.00) | 16 | 1.00 (0.15 to 1.75) | 1.00 (0.15 to 1.75) | 15 | 133 (98 to 179) | 1.00 (0.69 to 1.00) | 47 | 112 (50 to 157) | 33 | 0.265 | 0.299 | 0.89 |
| 2 | 3.40 (2.00 to 6.55) | 1.70 (1.00 to 3.28) | 9 | 2.80 (2.00 to 7.10) | 1.40 (1.00 to 3.55) | 11 | 104 (39 to 153) | 0.68 (0.26 to 1.00) | 27 | 85 (8 to 133) | 19 | 0.353 | 0.348 | 1.02 |
| 4 | 12.00 (4.33 to 24.00) | 3.00 (1.08 to 6.00) | 11 | 9.60 (1.78 to 22.60) | 2.40 (0.44 to 5.65) | 14 | 98 (33 to 145) | 0.59 (0.26 to 0.99) | 20 | 49 (6 to 102) | 7 | 0.411 | 0.358 | 1.15 |
| 8 | 28.45 (11.95 to 49.60) | 3.56 (1.49 to 6.20) | 8 | 22.65 (9.93 to 40.20) | 2.83 (1.24 to 5.03) | 12 | 66 (22 to 125) | 0.50 (0.15 to 0.70) | 11 | 38 (1 to 102) | 6 | 0.460 | 0.326 | 1.41 |

Grid exponent p of W: transect 1 median 1.53 (1.29 to 1.89), n = 49; transect 2 1.42 (1.15 to 1.80), n = 44. The 1 to 2 m step alone: transect 1 1.58 (1.00 to 3.03), n = 51; transect 2 1.03 (0.97 to 2.87), n = 49.

Readings by the fixed rules: W-1 (transect 1) MIXED; W-1 on transect 2 MIXED; L-1 UNREADABLE (ratio of grid medians 2.00; with the 4 m distance GRID-SET, 2.90); F-1 fails (ratio 0.89 at 1 m); F-2 fails (W 1.00 m against 37.3 m; transect 2: fails, 1.00 m against 44.7 m).

**Sensitivity of W (not a reading): the largest-area cell taken within 15 m of the transect's center.** Median (middle half), in cells.

| Grid spacing (m) | Transect 1 (m) | in cells | Transect 2 (m) | in cells | Largest-area cell over 15 m from the center, transect 1 (count) | transect 2 (count) | Run reaches the transect's end, transect 1 (count) | transect 2 (count) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.00 (0.00 to 2.00) | 1.00 (0.00 to 2.00) | 1.00 (0.00 to 1.43) | 1.00 (0.00 to 1.43) | 23 | 25 | 1 | 0 |
| 2 | 2.50 (0.53 to 7.33) | 1.25 (0.26 to 3.66) | 3.20 (1.30 to 8.50) | 1.60 (0.65 to 4.25) | 20 | 26 | 4 | 3 |
| 4 | 10.95 (4.05 to 26.00) | 2.74 (1.01 to 6.50) | 8.50 (0.00 to 23.30) | 2.12 (0.00 to 5.83) | 22 | 23 | 8 | 10 |
| 8 | 24.70 (9.10 to 54.08) | 3.09 (1.14 to 6.76) | 22.65 (4.17 to 46.78) | 2.83 (0.52 to 5.85) | 24 | 23 | 13 | 13 |

**Split controls, hillslope cells only (measure 7).** Share of cells with a positive five-point Laplacian.

| Grid spacing (m) | Nonlinear split, upper hollows | Nonlinear split, hillslope outside | Nonlinear split, all hillslope cells | Linear split, upper hollows | Linear split, all hillslope cells |
|---|---|---|---|---|---|
| 1 | 0.4361 | 0.1289 | 0.2023 | 0.0000 | 0.0000 |
| 2 | 0.4290 | 0.1285 | 0.2002 | 0.0000 | 0.0000 |
| 4 | 0.4338 | 0.1261 | 0.1857 | 0.0000 | 0.0000 |
| 8 | 0.4420 | 0.1225 | 0.1813 | 0.0000 | 0.0000 |

**Report only, not read: the fitted AD surfaces (Addendum 23 at 1 m; Addendum 26 Part B at 2, 4, 8 m).**

| Grid spacing (m) | W, transect 1 (m) | in cells | W = 0 (count) | W, transect 2 (m) | in cells | W = 0 (count) | L (m) | L ÷ distance to the divide | Reach the divide (count) | L, 4 m distance (m) | Reach the divide, 4 m (count) | Positive share, upper hollows | Positive share, hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.35 (1.00 to 2.03) | 1.35 (1.00 to 2.03) | 1 | 1.40 (1.00 to 2.08) | 1.40 (1.00 to 2.08) | 0 | 153 (120 to 192) | 1.00 (1.00 to 1.00) | 67 | 153 (117 to 192) | 60 | 0.372 | 0.334 | 1.11 |
| 2 | 4.00 (2.15 to 6.43) | 2.00 (1.07 to 3.21) | 0 | 4.00 (2.00 to 7.60) | 2.00 (1.00 to 3.80) | 1 | 152 (116 to 192) | 1.00 (1.00 to 1.00) | 60 | 129 (91 to 171) | 36 | 0.508 | 0.391 | 1.30 |
| 4 | 16.00 (8.45 to 22.18) | 4.00 (2.11 to 5.54) | 1 | 13.55 (8.03 to 30.80) | 3.39 (2.01 to 7.70) | 2 | 124 (90 to 163) | 0.88 (0.66 to 0.95) | 27 | 72 (29 to 127) | 3 | 0.633 | 0.403 | 1.57 |
| 8 | 25.75 (16.00 to 40.25) | 3.22 (2.00 to 5.03) | 0 | 38.00 (16.75 to 51.48) | 4.75 (2.09 to 6.43) | 1 | 86 (49 to 146) | 0.63 (0.38 to 0.80) | 7 | 66 (18 to 98) | 2 | 0.696 | 0.384 | 1.81 |

Grid exponent p of W: transect 1 median 1.48 (1.16 to 1.75), n = 65; transect 2 1.54 (1.16 to 1.90), n = 64. The 1 to 2 m step alone: transect 1 1.58 (0.44 to 2.56), n = 66; transect 2 1.03 (0.76 to 2.13), n = 66.

**Routing check, report only: plain AD on the smoothed lidar's own D8 (Addendum 36 report section 10, row S1).**

| Grid spacing (m) | W, transect 1 (m) | in cells | W = 0 (count) | W, transect 2 (m) | in cells | W = 0 (count) | L (m) | L ÷ distance to the divide | Reach the divide (count) | L, 4 m distance (m) | Reach the divide, 4 m (count) | Positive share, upper hollows | Positive share, hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.35 (1.00 to 29.65) | 7.35 (1.00 to 29.65) | 11 | 5.65 (0.40 to 37.03) | 5.65 (0.40 to 37.03) | 16 | 85 (29 to 137) | 0.59 (0.23 to 1.00) | 21 | 81 (20 to 127) | 17 | 0.357 | 0.374 | 0.95 |
| 2 | 19.80 (2.38 to 47.00) | 9.90 (1.19 to 23.50) | 10 | 14.05 (1.98 to 44.38) | 7.03 (0.99 to 22.19) | 13 | 94 (31 to 134) | 0.60 (0.23 to 0.98) | 21 | 89 (24 to 126) | 14 | 0.399 | 0.391 | 1.02 |
| 4 | 21.15 (9.90 to 53.03) | 5.29 (2.48 to 13.26) | 9 | 18.40 (2.90 to 48.68) | 4.60 (0.73 to 12.17) | 14 | 88 (28 to 135) | 0.56 (0.22 to 0.82) | 16 | 70 (18 to 124) | 9 | 0.423 | 0.375 | 1.13 |
| 8 | 32.15 (12.53 to 52.00) | 4.02 (1.57 to 6.50) | 6 | 31.10 (8.23 to 48.05) | 3.89 (1.03 to 6.01) | 8 | 66 (24 to 127) | 0.50 (0.18 to 0.70) | 9 | 50 (8 to 105) | 4 | 0.469 | 0.330 | 1.42 |

Grid exponent p of W: transect 1 median 0.34 (0.06 to 1.31), n = 51; transect 2 0.33 (0.04 to 1.24), n = 44. The 1 to 2 m step alone: transect 1 0.79 (0.13 to 2.48), n = 52; transect 2 0.40 (0.00 to 1.68), n = 48.

**Measure 6, descriptive: 11 m curvature window on the 1 m lattice.** W cannot be narrower than the window allows; do not compare with the table above. "In cells" is in 1 m cells.

Real landscape (1 m lidar): W transect 1 18.7 (10.2 to 29.0) m (7 zero); transect 2 16.0 (8.6 to 22.1) m (12 zero); L 133 (98 to 172) m, 0.94 (0.82 to 1.00) of the distance to the divide, 42 reach the divide; positive share in the upper hollows 0.566, outside 0.362, ratio 1.56.

**Plain AD surfaces brought to 1 m (bilinear), same window. First column: the grid the surface was solved on.**

| Grid spacing (m) | W, transect 1 (m) | in cells | W = 0 (count) | W, transect 2 (m) | in cells | W = 0 (count) | L (m) | L ÷ distance to the divide | Reach the divide (count) | L, 4 m distance (m) | Reach the divide, 4 m (count) | Positive share, upper hollows | Positive share, hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.65 (0.00 to 35.17) | 7.65 (0.00 to 35.17) | 30 | 0.00 (0.00 to 19.10) | 0.00 (0.00 to 19.10) | 38 | 36 (0 to 111) | 0.24 (0.00 to 0.76) | 14 | 11 (0 to 96) | 6 | 0.318 | 0.369 | 0.86 |
| 2 | 16.00 (0.00 to 40.88) | 16.00 (0.00 to 40.88) | 19 | 11.15 (0.00 to 36.65) | 11.15 (0.00 to 36.65) | 26 | 76 (17 to 129) | 0.47 (0.15 to 0.93) | 18 | 36 (2 to 111) | 9 | 0.384 | 0.405 | 0.95 |
| 4 | 22.00 (8.53 to 44.55) | 22.00 (8.53 to 44.55) | 15 | 15.55 (0.00 to 38.50) | 15.55 (0.00 to 38.50) | 22 | 85 (29 to 133) | 0.55 (0.24 to 0.87) | 16 | 55 (8 to 119) | 8 | 0.431 | 0.386 | 1.12 |
| 8 | 32.50 (12.38 to 48.83) | 32.50 (12.38 to 48.83) | 14 | 19.50 (9.18 to 42.38) | 19.50 (9.18 to 42.38) | 13 | 93 (34 to 136) | 0.58 (0.28 to 0.77) | 13 | 78 (23 to 125) | 10 | 0.468 | 0.341 | 1.37 |

Grid exponent p of W: transect 1 median 0.12 (-0.07 to 0.41), n = 35; transect 2 0.07 (-0.01 to 0.41), n = 27. The 1 to 2 m step alone: transect 1 0.23 (-0.01 to 0.70), n = 35; transect 2 0.22 (0.02 to 0.74), n = 27.

#### 66 hollows, without hollow 28

Traced hollow width: transect 1 median 37.7 (28.0 to 50.1) m; transect 2 44.7 (35.3 to 57.5) m (Addendum 28 fill width, median 37.6 m). Distance from the head line to the divide along the axis: 154 (121 to 194) m; to the upper end of the traced hollow: 66 (38 to 102) m. Transect 1 runs through the traced polygon at the head in 65 hollows; transect 2 at the axis in 64; the axis passes through the traced polygon in 65.

**Plain AD at field values (primary). Median (middle half).**

| Grid spacing (m) | W, transect 1 (m) | in cells | W = 0 (count) | W, transect 2 (m) | in cells | W = 0 (count) | L (m) | L ÷ distance to the divide | Reach the divide (count) | L, 4 m distance (m) | Reach the divide, 4 m (count) | Positive share, upper hollows | Positive share, hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.00 (0.08 to 2.00) | 1.00 (0.08 to 2.00) | 16 | 1.00 (0.15 to 1.64) | 1.00 (0.15 to 1.64) | 15 | 133 (100 to 181) | 1.00 (0.69 to 1.00) | 46 | 113 (48 to 158) | 32 | 0.266 | 0.299 | 0.89 |
| 2 | 3.23 (2.00 to 6.65) | 1.61 (1.00 to 3.33) | 9 | 2.80 (2.00 to 7.55) | 1.40 (1.00 to 3.77) | 11 | 104 (37 to 153) | 0.66 (0.26 to 1.00) | 26 | 85 (8 to 133) | 18 | 0.353 | 0.348 | 1.02 |
| 4 | 12.00 (4.26 to 23.11) | 3.00 (1.07 to 5.78) | 11 | 9.05 (1.61 to 22.58) | 2.26 (0.40 to 5.64) | 14 | 98 (29 to 146) | 0.59 (0.26 to 0.99) | 19 | 49 (5 to 103) | 6 | 0.410 | 0.358 | 1.14 |
| 8 | 27.10 (11.62 to 49.95) | 3.39 (1.45 to 6.24) | 8 | 22.65 (9.21 to 40.23) | 2.83 (1.15 to 5.03) | 12 | 66 (21 to 125) | 0.49 (0.15 to 0.68) | 10 | 38 (0 to 102) | 5 | 0.460 | 0.326 | 1.41 |

Grid exponent p of W: transect 1 median 1.54 (1.29 to 1.91), n = 48; transect 2 1.39 (1.14 to 1.80), n = 43. The 1 to 2 m step alone: transect 1 1.78 (1.00 to 3.04), n = 50; transect 2 1.03 (0.96 to 2.91), n = 48.

Readings by the fixed rules: W-1 (transect 1) MIXED; W-1 on transect 2 MIXED; L-1 UNREADABLE (ratio of grid medians 2.01; with the 4 m distance GRID-SET, 2.95); F-1 fails (ratio 0.89 at 1 m); F-2 fails (W 1.00 m against 37.7 m; transect 2: fails, 1.00 m against 44.7 m).

**Sensitivity of W (not a reading): the largest-area cell taken within 15 m of the transect's center.** Median (middle half), in cells.

| Grid spacing (m) | Transect 1 (m) | in cells | Transect 2 (m) | in cells | Largest-area cell over 15 m from the center, transect 1 (count) | transect 2 (count) | Run reaches the transect's end, transect 1 (count) | transect 2 (count) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.00 (0.00 to 2.00) | 1.00 (0.00 to 2.00) | 1.00 (0.00 to 1.44) | 1.00 (0.00 to 1.44) | 22 | 24 | 1 | 0 |
| 2 | 2.50 (0.44 to 7.61) | 1.25 (0.22 to 3.81) | 3.18 (1.25 to 8.75) | 1.59 (0.63 to 4.38) | 19 | 25 | 4 | 3 |
| 4 | 11.12 (4.03 to 27.00) | 2.78 (1.01 to 6.75) | 8.40 (0.00 to 22.60) | 2.10 (0.00 to 5.65) | 21 | 22 | 8 | 9 |
| 8 | 24.60 (8.97 to 52.26) | 3.08 (1.12 to 6.53) | 22.65 (2.26 to 45.75) | 2.83 (0.28 to 5.72) | 23 | 22 | 13 | 12 |

**Split controls, hillslope cells only (measure 7).** Share of cells with a positive five-point Laplacian.

| Grid spacing (m) | Nonlinear split, upper hollows | Nonlinear split, hillslope outside | Nonlinear split, all hillslope cells | Linear split, upper hollows | Linear split, all hillslope cells |
|---|---|---|---|---|---|
| 1 | 0.4378 | 0.1289 | 0.2023 | 0.0000 | 0.0000 |
| 2 | 0.4304 | 0.1285 | 0.2002 | 0.0000 | 0.0000 |
| 4 | 0.4348 | 0.1261 | 0.1857 | 0.0000 | 0.0000 |
| 8 | 0.4429 | 0.1225 | 0.1813 | 0.0000 | 0.0000 |

**Report only, not read: the fitted AD surfaces (Addendum 23 at 1 m; Addendum 26 Part B at 2, 4, 8 m).**

| Grid spacing (m) | W, transect 1 (m) | in cells | W = 0 (count) | W, transect 2 (m) | in cells | W = 0 (count) | L (m) | L ÷ distance to the divide | Reach the divide (count) | L, 4 m distance (m) | Reach the divide, 4 m (count) | Positive share, upper hollows | Positive share, hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.30 (1.00 to 2.04) | 1.30 (1.00 to 2.04) | 1 | 1.40 (1.00 to 2.11) | 1.40 (1.00 to 2.11) | 0 | 154 (121 to 194) | 1.00 (1.00 to 1.00) | 66 | 153 (118 to 194) | 59 | 0.372 | 0.334 | 1.11 |
| 2 | 4.00 (2.15 to 6.46) | 2.00 (1.07 to 3.23) | 0 | 3.95 (2.00 to 7.80) | 1.98 (1.00 to 3.90) | 1 | 152 (118 to 193) | 1.00 (1.00 to 1.00) | 59 | 131 (92 to 171) | 36 | 0.509 | 0.391 | 1.30 |
| 4 | 16.00 (8.40 to 22.41) | 4.00 (2.10 to 5.60) | 1 | 13.53 (8.01 to 31.40) | 3.38 (2.00 to 7.85) | 2 | 127 (91 to 164) | 0.88 (0.68 to 0.95) | 27 | 73 (31 to 128) | 3 | 0.635 | 0.403 | 1.58 |
| 8 | 26.48 (16.00 to 40.38) | 3.31 (2.00 to 5.05) | 0 | 38.25 (16.55 to 51.91) | 4.78 (2.07 to 6.49) | 1 | 87 (50 to 146) | 0.64 (0.37 to 0.80) | 7 | 68 (18 to 100) | 2 | 0.698 | 0.384 | 1.82 |

Grid exponent p of W: transect 1 median 1.49 (1.17 to 1.75), n = 64; transect 2 1.56 (1.16 to 1.91), n = 63. The 1 to 2 m step alone: transect 1 1.58 (0.42 to 2.58), n = 65; transect 2 1.03 (0.75 to 2.17), n = 65.

**Routing check, report only: plain AD on the smoothed lidar's own D8 (Addendum 36 report section 10, row S1).**

| Grid spacing (m) | W, transect 1 (m) | in cells | W = 0 (count) | W, transect 2 (m) | in cells | W = 0 (count) | L (m) | L ÷ distance to the divide | Reach the divide (count) | L, 4 m distance (m) | Reach the divide, 4 m (count) | Positive share, upper hollows | Positive share, hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6.68 (1.00 to 27.73) | 6.68 (1.00 to 27.73) | 11 | 4.23 (0.33 to 37.44) | 4.23 (0.33 to 37.44) | 16 | 95 (28 to 138) | 0.58 (0.22 to 1.00) | 21 | 91 (20 to 128) | 17 | 0.357 | 0.374 | 0.95 |
| 2 | 18.90 (2.21 to 47.50) | 9.45 (1.11 to 23.75) | 10 | 14.03 (1.96 to 44.94) | 7.01 (0.98 to 22.47) | 13 | 98 (31 to 134) | 0.59 (0.23 to 0.98) | 20 | 93 (24 to 127) | 13 | 0.398 | 0.391 | 1.02 |
| 4 | 20.95 (9.38 to 53.19) | 5.24 (2.34 to 13.30) | 9 | 18.23 (2.88 to 49.74) | 4.56 (0.72 to 12.43) | 14 | 83 (28 to 135) | 0.55 (0.22 to 0.77) | 15 | 67 (17 to 126) | 8 | 0.422 | 0.375 | 1.13 |
| 8 | 32.08 (11.74 to 52.85) | 4.01 (1.47 to 6.61) | 6 | 28.80 (8.11 to 48.08) | 3.60 (1.01 to 6.01) | 8 | 66 (24 to 127) | 0.50 (0.18 to 0.68) | 8 | 48 (8 to 106) | 4 | 0.468 | 0.330 | 1.42 |

Grid exponent p of W: transect 1 median 0.35 (0.07 to 1.32), n = 50; transect 2 0.32 (0.04 to 1.24), n = 43. The 1 to 2 m step alone: transect 1 0.84 (0.14 to 2.51), n = 51; transect 2 0.38 (0.00 to 1.44), n = 47.

**Measure 6, descriptive: 11 m curvature window on the 1 m lattice.** W cannot be narrower than the window allows; do not compare with the table above. "In cells" is in 1 m cells.

Real landscape (1 m lidar): W transect 1 18.6 (10.1 to 29.0) m (7 zero); transect 2 15.6 (8.4 to 22.2) m (12 zero); L 134 (103 to 173) m, 0.94 (0.83 to 1.00) of the distance to the divide, 42 reach the divide; positive share in the upper hollows 0.566, outside 0.362, ratio 1.56.

**Plain AD surfaces brought to 1 m (bilinear), same window. First column: the grid the surface was solved on.**

| Grid spacing (m) | W, transect 1 (m) | in cells | W = 0 (count) | W, transect 2 (m) | in cells | W = 0 (count) | L (m) | L ÷ distance to the divide | Reach the divide (count) | L, 4 m distance (m) | Reach the divide, 4 m (count) | Positive share, upper hollows | Positive share, hillslope outside | Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6.50 (0.00 to 35.96) | 6.50 (0.00 to 35.96) | 30 | 0.00 (0.00 to 19.15) | 0.00 (0.00 to 19.15) | 38 | 36 (0 to 112) | 0.25 (0.00 to 0.77) | 14 | 13 (0 to 96) | 6 | 0.319 | 0.369 | 0.86 |
| 2 | 15.53 (0.00 to 37.90) | 15.53 (0.00 to 37.90) | 19 | 11.07 (0.00 to 38.38) | 11.07 (0.00 to 38.38) | 26 | 74 (15 to 129) | 0.47 (0.14 to 0.94) | 18 | 36 (2 to 112) | 9 | 0.383 | 0.405 | 0.94 |
| 4 | 22.00 (7.84 to 43.75) | 22.00 (7.84 to 43.75) | 15 | 15.43 (0.00 to 37.66) | 15.43 (0.00 to 37.66) | 22 | 82 (27 to 133) | 0.55 (0.23 to 0.86) | 15 | 54 (7 to 121) | 7 | 0.430 | 0.386 | 1.11 |
| 8 | 32.50 (11.49 to 49.24) | 32.50 (11.49 to 49.24) | 14 | 19.40 (8.81 to 42.71) | 19.40 (8.81 to 42.71) | 13 | 88 (32 to 138) | 0.58 (0.27 to 0.75) | 12 | 77 (23 to 126) | 9 | 0.467 | 0.341 | 1.37 |

Grid exponent p of W: transect 1 median 0.10 (-0.07 to 0.38), n = 34; transect 2 0.06 (-0.03 to 0.37), n = 26. The 1 to 2 m step alone: transect 1 0.22 (-0.02 to 0.59), n = 34; transect 2 0.22 (0.01 to 0.66), n = 26.

#### Checks

| Grid spacing (m) | Cells counted | Held cells left out | Edge cells left out | Laplacian > 0 against incision > U: cells that disagree | Share | Largest residual ÷ U | Sign changed by the float32 copy (share) |
|---|---|---|---|---|---|---|---|
| 1 | 3,136,813 | 4 | 8,456 | 0 | 0.0e+00 | 1.4e-08 | 1.1e-02 |
| 2 | 764,033 | 4 | 4,142 | 0 | 0.0e+00 | 4.4e-10 | 1.7e-03 |
| 4 | 190,347 | 4 | 1,968 | 0 | 0.0e+00 | 6.4e-11 | 2.2e-04 |
| 8 | 47,237 | 5 | 966 | 0 | 0.0e+00 | 4.7e-12 | 1.3e-04 |

Share of counted cells with a positive Laplacian on the plain AD surface, by the grid's own drainage area:

| Grid spacing (m) | All cells | Under 100 m² | 100 to 1,000 m² | 1,000 to 10,000 m² | Over 10,000 m² |
|---|---|---|---|---|---|
| 1 | 0.276 | 0.219 | 0.664 | 0.819 | 0.920 |
| 2 | 0.335 | 0.231 | 0.602 | 0.827 | 0.938 |
| 4 | 0.368 | 0.151 | 0.498 | 0.823 | 0.972 |
| 8 | 0.376 | 0.035 | 0.322 | 0.839 | 0.993 |

### C. Per-hollow table (plain AD at field values)

| Hollow | Distance to divide (m) | Traced width T1 (m) | Traced width T2 (m) | W T1 at 1, 2, 4, 8 m (m) | p (T1) | W T2 at 1, 2, 4, 8 m (m) | L at 1, 2, 4, 8 m (m) | L with 4 m distance (m) |
|---|---|---|---|---|---|---|---|---|
| 1 | 189 | 53.7 | 32.7 | 3.25, 3.05, 12.60, 42.90 | 1.32 | 1.00, 4.00, 8.00, 40.25 | 189, 189, 142, 122 | 189, 148, 122, 95 |
| 2 | 272 | 64.8 | 81.0 | 2.00, 8.00, 12.00, 32.00 | 1.26 | 1.00, 4.00, 32.00, 24.00 | 272, 272, 272, 146 | 272, 272, 39, 38 |
| 3 | 221 | 51.6 | 63.4 | 1.00, 8.00, 28.00, 16.00 | 1.38 | 10.00, 12.00, 24.00, 24.00 | 221, 221, 221, 0 | 221, 221, 36, 0 |
| 4 | 93 | 44.6 | 44.6 | 2.00, 2.95, 18.95, 6.95 | 0.81 | 1.40, 2.80, 1.45, 16.85 | 93, 93, 55, 41 | 93, 93, 49, 24 |
| 5 | 222 | 25.0 | 30.9 | 0.00, 0.00, 8.55, 0.00 | none | 1.45, 2.80, 0.00, 0.00 | 222, 222, 157, 37 | 222, 179, 96, 0 |
| 6 | 355 | 49.9 | 35.4 | 1.40, 6.75, 11.30, 56.55 | 1.68 | 0.15, 3.20, 8.50, 61.50 | 355, 345, 291, 291 | 345, 330, 265, 124 |
| 7 | 173 | 28.2 | 36.0 | 0.15, 2.50, 0.00, 0.00 | none | 0.75, 1.20, 6.15, 12.85 | 173, 173, 58, 57 | 173, 54, 52, 38 |
| 8 | 232 | 31.5 | 46.6 | 0.25, 2.50, 2.65, 14.35 | 1.76 | 1.10, 0.15, 7.55, 17.30 | 232, 205, 186, 149 | 229, 197, 182, 132 |
| 9 | 122 | 34.1 | 49.4 | 1.00, 4.00, 20.45, 28.45 | 1.68 | 1.00, 0.00, 0.00, 0.00 | 122, 9, 0, 0 | 9, 5, 0, 0 |
| 10 | 276 | 45.1 | 39.2 | 0.95, 7.90, 18.30, 24.70 | 1.53 | 1.05, 2.10, 8.30, 16.60 | 163, 169, 154, 148 | 159, 164, 150, 143 |
| 11 | 165 | 28.0 | 38.4 | 0.45, 4.65, 15.95, 23.60 | 1.89 | 0.15, 1.10, 2.10, 25.60 | 113, 103, 105, 106 | 3, 0, 1, 100 |
| 12 | 165 | 47.8 | 61.1 | 1.00, 4.00, 8.00, 32.00 | 1.60 | 2.80, 11.30, 17.00, 22.65 | 113, 103, 105, 106 | 3, 0, 1, 100 |
| 13 | 139 | 55.3 | 43.8 | 0.20, 0.20, 17.20, 25.75 | 2.75 | 1.40, 2.85, 0.00, 0.00 | 33, 35, 22, 25 | 18, 18, 16, 18 |
| 14 | 171 | 17.4 | 27.8 | 0.40, 1.80, 43.80, 43.80 | 2.49 | 1.40, 2.85, 11.30, 11.35 | 163, 97, 99, 106 | 101, 92, 93, 102 |
| 15 | 339 | 11.2 | 29.9 | 1.00, 2.00, 12.00, 85.95 | 2.19 | 0.15, 10.25, 46.10, 56.80 | 271, 257, 240, 243 | 254, 253, 233, 232 |
| 16 | 133 | 10.3 | 19.8 | 0.30, 3.05, 20.00, 25.35 | 2.19 | 1.40, 2.80, 5.65, 24.05 | 133, 133, 133, 124 | 133, 133, 116, 119 |
| 17 | 263 | 34.6 | 80.0 | 2.00, 8.00, 12.00, 48.05 | 1.43 | 1.70, 4.05, 9.90, 14.90 | 183, 179, 155, 128 | 119, 116, 150, 119 |
| 18 | 169 | 57.4 | 68.4 | 1.10, 2.15, 17.15, 33.70 | 1.78 | 1.00, 2.00, 16.00, 32.00 | 33, 29, 26, 25 | 29, 24, 19, 20 |
| 19 | 215 | 28.0 | 45.1 | 1.40, 2.85, 11.35, 22.65 | 1.40 | 1.45, 1.40, 9.90, 22.65 | 139, 136, 139, 126 | 109, 131, 100, 121 |
| 20 | 99 | 47.0 | 67.3 | 1.00, 4.00, 8.00, 16.00 | 1.30 | 0.00, 0.00, 7.80, 0.00 | 15, 17, 15, 13 | 11, 8, 10, 2 |
| 21 | 188 | 53.2 | 52.0 | 0.00, 0.00, 10.95, 57.80 | none | 0.50, 6.00, 12.00, 32.05 | 188, 121, 111, 111 | 188, 99, 100, 81 |
| 22 | 189 | 51.2 | 51.6 | 0.00, 4.00, 24.00, 24.00 | none | 0.00, 6.00, 16.00, 40.00 | 188, 154, 148, 144 | 152, 139, 144, 135 |
| 23 | 126 | 3.5 | 12.2 | 0.25, 4.20, 4.20, 41.55 | 2.21 | 0.00, 2.00, 12.00, 24.00 | 126, 126, 123, 114 | 112, 113, 49, 0 |
| 24 | 54 | 33.6 | 34.4 | 0.00, 2.00, 11.30, 11.30 | none | 2.85, 5.65, 22.60, 22.60 | 54, 20, 18, 16 | 3, 3, 1, 0 |
| 25 | 105 | 44.5 | 45.1 | 2.80, 6.35, 17.70, 22.60 | 1.05 | 1.00, 0.00, 8.00, 16.00 | 105, 105, 105, 0 | 105, 105, 51, 0 |
| 26 | 104 | 32.1 | 32.1 | 2.00, 4.00, 12.00, 16.00 | 1.06 | 2.00, 4.00, 12.00, 16.00 | 104, 104, 85, 38 | 104, 0, 0, 0 |
| 27 | 153 | 20.2 | 38.5 | 1.15, 9.85, 18.65, 57.20 | 1.78 | 1.00, 8.00, 8.00, 63.50 | 153, 151, 153, 20 | 141, 0, 0, 16 |
| 28 | 97 | 26.6 | 48.8 | 2.00, 6.00, 28.00, 40.00 | 1.52 | 2.15, 5.00, 36.55, 39.10 | 97, 97, 97, 97 | 97, 97, 97, 97 |
| 29 | 133 | 51.6 | 43.9 | 2.00, 2.00, 44.00, 64.00 | 1.95 | 3.05, 2.05, 12.20, 39.10 | 133, 133, 131, 66 | 133, 133, 100, 47 |
| 30 | 63 | 14.0 | 19.6 | 0.00, 4.05, 0.00, 0.00 | none | 4.25, 4.15, 46.55, 40.90 | 63, 0, 63, 0 | 0, 0, 0, 0 |
| 31 | 114 | 27.4 | 44.7 | 0.30, 4.35, 6.50, 50.30 | 2.27 | 0.30, 11.10, 11.10, 39.95 | 114, 111, 108, 107 | 114, 107, 104, 102 |
| 32 | 140 | 34.8 | 60.6 | 1.25, 0.35, 9.80, 14.10 | 1.53 | 1.40, 42.40, 39.60, 33.95 | 140, 85, 79, 79 | 95, 61, 75, 74 |
| 33 | 82 | 27.6 | 40.5 | 0.00, 0.00, 0.00, 0.75 | none | 0.00, 0.00, 0.00, 0.00 | 3, 0, 0, 7 | 0, 0, 0, 0 |
| 34 | 174 | 60.6 | 61.4 | 1.25, 3.70, 51.20, 60.00 | 2.05 | 1.80, 34.80, 55.65, 46.40 | 174, 131, 135, 122 | 126, 126, 131, 102 |
| 35 | 195 | 50.8 | 54.8 | 18.55, 41.75, 78.20, 74.25 | 0.69 | 1.00, 28.00, 104.00, 88.00 | 195, 195, 195, 180 | 195, 195, 186, 176 |
| 36 | 249 | 63.7 | 63.7 | 4.25, 8.55, 74.00, 79.30 | 1.58 | 10.80, 19.50, 21.65, 102.70 | 249, 249, 249, 196 | 249, 249, 198, 192 |
| 37 | 154 | 78.2 | 69.1 | 0.00, 0.00, 0.00, 52.80 | none | 4.25, 70.70, 67.90, 70.70 | 154, 90, 91, 79 | 154, 85, 72, 70 |
| 38 | 119 | 76.8 | 27.1 | 0.00, 0.00, 0.00, 0.00 | none | 1.00, 2.00, 0.00, 0.00 | 19, 8, 0, 0 | 0, 0, 0, 0 |
| 39 | 218 | 46.0 | 43.8 | 1.00, 2.00, 36.00, 8.00 | 1.32 | 1.05, 2.10, 25.30, 8.45 | 218, 57, 57, 32 | 55, 53, 52, 27 |
| 40 | 206 | 35.0 | 68.4 | 0.00, 0.00, 0.00, 0.00 | none | 2.85, 2.80, 0.00, 0.00 | 27, 24, 18, 16 | 8, 8, 7, 0 |
| 41 | 160 | 38.0 | 76.5 | 0.25, 8.40, 16.85, 33.70 | 2.22 | 1.15, 46.45, 59.05, 47.15 | 160, 43, 40, 43 | 160, 38, 34, 16 |
| 42 | 118 | 15.0 | 58.4 | 3.05, 18.20, 33.80, 48.60 | 1.29 | 0.00, 4.00, 22.50, 22.50 | 118, 20, 7, 10 | 118, 3, 3, 6 |
| 43 | 99 | 52.2 | 53.0 | 0.00, 0.00, 0.00, 0.00 | none | 0.00, 0.00, 0.00, 0.00 | 99, 0, 0, 0 | 0, 0, 0, 0 |
| 44 | 210 | 50.1 | 40.7 | 0.00, 5.45, 5.45, 0.00 | none | 2.80, 0.00, 0.00, 0.00 | 210, 47, 6, 7 | 45, 23, 0, 0 |
| 45 | 155 | 45.6 | 44.1 | 1.00, 2.00, 40.00, 48.00 | 2.11 | 0.00, 2.00, 36.00, 40.00 | 155, 78, 47, 30 | 155, 31, 26, 26 |
| 46 | 112 | 53.7 | 54.4 | 1.35, 15.50, 37.05, 48.90 | 1.68 | 0.00, 0.00, 0.00, 0.00 | 112, 112, 59, 64 | 112, 57, 54, 45 |
| 47 | 139 | 40.3 | 43.1 | 1.00, 22.00, 24.00, 4.50 | 0.66 | 16.95, 24.05, 22.60, 22.65 | 139, 139, 139, 139 | 139, 139, 16, 139 |
| 48 | 169 | 31.3 | 43.2 | 18.00, 99.35, 52.00, 96.00 | 0.63 | 7.85, 75.50, 110.30, 103.05 | 169, 169, 169, 169 | 169, 169, 169, 160 |
| 49 | 126 | 34.1 | 46.5 | 0.00, 0.00, 0.00, 8.25 | none | 0.00, 0.00, 0.00, 0.00 | 126, 17, 13, 0 | 72, 10, 0, 0 |
| 50 | 258 | 45.8 | 51.5 | 3.00, 16.00, 20.00, 24.00 | 0.93 | 1.05, 2.20, 0.00, 56.15 | 258, 258, 258, 124 | 258, 258, 117, 73 |
| 51 | 127 | 37.3 | 41.0 | 0.00, 2.20, 1.15, 5.55 | none | 0.00, 0.00, 0.00, 5.55 | 127, 0, 0, 0 | 127, 0, 0, 0 |
| 52 | 279 | 27.2 | 33.9 | 1.05, 0.10, 0.00, 8.55 | none | 0.00, 4.25, 0.00, 8.50 | 279, 20, 16, 51 | 259, 6, 4, 47 |
| 53 | 198 | 11.8 | 24.5 | 2.00, 2.00, 4.00, 56.00 | 1.54 | 1.00, 2.00, 8.00, 32.00 | 129, 95, 98, 91 | 107, 85, 24, 85 |
| 54 | 151 | 33.1 | 45.2 | 0.00, 2.00, 8.00, 32.00 | none | 1.00, 2.00, 8.00, 40.00 | 84, 72, 72, 63 | 15, 37, 35, 17 |
| 55 | 133 | 10.0 | 32.1 | 1.45, 2.70, 5.70, 31.00 | 1.43 | 1.10, 2.15, 12.35, 17.30 | 94, 90, 78, 76 | 89, 87, 7, 23 |
| 56 | 66 | 16.8 | 25.8 | 2.80, 0.05, 5.65, 31.05 | 1.72 | 1.25, 6.20, 9.60, 16.35 | 29, 22, 17, 28 | 23, 6, 13, 16 |
| 57 | 99 | 39.5 | 53.5 | 1.10, 2.25, 4.45, 12.60 | 1.15 | 4.25, 2.80, 5.65, 11.35 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| 58 | 187 | 39.4 | 67.2 | 0.05, 5.60, 19.85, 22.60 | 2.83 | 0.85, 2.70, 4.15, 16.70 | 115, 107, 105, 102 | 111, 99, 101, 98 |
| 59 | 144 | 46.0 | 48.9 | 1.00, 2.05, 4.10, 24.50 | 1.48 | 0.00, 0.00, 0.35, 0.35 | 65, 61, 56, 55 | 61, 30, 50, 50 |
| 60 | 121 | 41.5 | 83.2 | 0.00, 4.55, 0.00, 0.00 | none | 0.00, 10.85, 0.00, 62.70 | 121, 108, 91, 66 | 58, 39, 15, 19 |
| 61 | 115 | 29.8 | 33.0 | 0.00, 0.00, 0.00, 0.95 | none | 0.00, 2.80, 5.65, 0.00 | 40, 0, 0, 0 | 30, 0, 0, 0 |
| 62 | 140 | 30.5 | 35.3 | 4.40, 33.90, 59.25, 56.55 | 1.19 | 1.00, 18.10, 52.25, 80.45 | 140, 139, 140, 139 | 133, 133, 136, 122 |
| 63 | 153 | 42.4 | 42.9 | 2.00, 4.00, 105.95, 101.95 | 2.17 | 1.00, 2.50, 94.50, 120.00 | 153, 153, 153, 153 | 153, 153, 153, 72 |
| 64 | 129 | 37.1 | 63.3 | 27.00, 44.00, 72.00, 80.00 | 0.54 | 1.20, 0.55, 13.50, 3.60 | 129, 129, 129, 129 | 129, 129, 100, 128 |
| 65 | 56 | 5.1 | 15.4 | 2.00, 3.40, 5.05, 55.35 | 1.49 | 2.00, 9.00, 8.05, 40.15 | 56, 56, 56, 39 | 56, 56, 9, 34 |
| 66 | 182 | 30.2 | 46.6 | 1.00, 2.00, 4.00, 32.15 | 1.60 | 0.00, 0.00, 0.35, 56.90 | 182, 170, 153, 127 | 119, 100, 76, 35 |
| 67 | 176 | 64.9 | 77.4 | 4.10, 42.95, 66.65, 68.70 | 1.28 | 2.00, 8.00, 86.50, 66.50 | 176, 176, 176, 175 | 176, 176, 176, 132 |

### D. Run ids and cost

- Run directory: `$GROUP_HOME/lemcvt_results/20261228T172857Z_a40_ttv_hollow_zone/` (`measure/measure.json`, `measure/masks.npz`, `measure/geom.npz`, `post/tables.json`, `post/tables.md`, `post/per_hollow.md`, `post/figs.json`, `pub/` for the PDFs and grayscale previews).
- Read only: `20261211T181538Z_a36_ttv_published_AD_fixes` (plain AD, linear split, section 10 runs), `20261214T185437Z_a37_ttv_hergarten_nonlinear` (nonlinear split control, S_c 0.50), `20261124T173105Z_a23_...` and `20261201T202633Z_a26_...` (grids, fitted AD), `20261130T224654Z_a24_...` (smoothed D8), `20261203T010403Z_a28_...` (heads, traced hollows, head line directions), `20261203T172250Z_a29_...` (head line cells, U_L).
- Jobs on serc, no `--account`: 57319506 (measures, 58 s on 2 CPUs), 57319734 (tables and figures, 42 s on 1 CPU), 57319853 (Figure 1 redrawn after a look: two labels overlapped, 28 s on 1 CPU). Total 186 CPU-seconds = 0.05 core-hours. Printed estimate: 0.7 core-hours. The jobs were much shorter than the cluster's advice for a job's length; the work was that small.
- Code: `reports/v2/scripts/a40_measure.py`, `a40_post.py`. Job scripts in `$SCRATCH/lemcvt_jobs/a40/`.
- Both figures were rendered and looked at before going in. Font: Liberation Sans (Arial not installed).

### E. Every choice made

1. Head line: the Addendum 28 fill-width line (its direction through the version 2 mapped head); its cells are the Addendum 29 line cells. Upper hollows: the Addendum 29 U_L cells.
2. Axis: on the stored Addendum 24 D8 of the 1 m lidar smoothed at sigma 6 m, the cell with the longest D8 path to a head line cell (a path stops at the first line cell it meets). The axis is that path. "The divide" is its first cell. Distances are cell center to cell center.
3. Upper end of the traced hollow: the farthest axis cell inside the traced polygon. Transect 2 goes through the axis point at half that distance, perpendicular to the chord between the axis points 10 m below and 10 m above it.
4. Transects are sampled every 0.05 m; a sample takes the value of the grid cell that holds it. W is 0.05 m times the number of samples in the run. On a transect that crosses cells diagonally one cell can give up to 1.41 cells of width.
5. Largest-area cell: by the grid's own D8 area, among the cells that are not left out. For the routing check: the smoothed lidar's own D8 area. For measure 6: the 1 m lidar's area.
6. A cell outside the domain, held, or on the domain edge is not positive and breaks a run. Domain edge: a domain cell with a 4-neighbor outside the domain.
7. Medians of W and L are over all 67 hollows, zeros included. p uses hollows with W > 0 on all four grids; the 1 to 2 m step uses hollows with W > 0 on both.
8. L: going up from the head line, positive axis points are joined while the gap from the last one (or from the head line) is at most 8 m. In the 4 m sensitivity only the distance to a positive cell changes; the gap stays 8 m. Distance is to the cell's center.
9. Shares (measure 3 and 7) are counted over 1 m cells; a 1 m cell takes the value of the grid cell that holds its center. For AD the upper-hollow share is over all counted cells; for the split controls over hillslope cells only (not on the network, not held, not on the edge).
10. Hillslope outside the traced hollows: 1 m cells in the domain and the study area, outside all 67 traced polygons, whose 12 m block (the Addendum 27 block-mean lattice of the domain lidar, D8) has an area under 6,000 m².
11. Nonlinear split control: the Addendum 37 NSmin surfaces at S_c 0.50 (second ladder at 1 m, first ladder at 2, 4, 8 m); its network is the 876 m² rule network less cells under 983 m². Linear split: the Addendum 36 stored surfaces, the 876 m² rule network.
12. Measure 6: the package's least-squares quadratic total curvature, half-width 5 cells (11 m), positive where above zero; cells without a full window inside the domain are left out. Coarse AD surfaces are brought to 1 m with the Addendum 26 bilinear routine.
13. Fitted AD: the Addendum 23 surface at 1 m and the Addendum 26 Part B surfaces at 2, 4, 8 m, as stored.
14. W-1's "median W" is the median over all 67 hollows in cells; F-2 uses the same median in meters.
15. Figure 2 window: 300 m by 300 m windows wholly inside the domain on the 1 m lattice; the most mapped heads; first in row order among ties.
16. Added, not asked for: the within-15 m sensitivity of W; the positive share by drainage area; the single-precision check; the linear split measured from its stored surfaces as well as stated.
17. Figure 1 draws values under 0.4 m at the bottom of the log axis (the lower quartiles at 1 m are 0.10 and 0.15 m).
