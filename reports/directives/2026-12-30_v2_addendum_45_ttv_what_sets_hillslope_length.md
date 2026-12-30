# [2026-12-30 14:30 PST] Addendum 45: do creep and a channel threshold together predict where channels begin at Tennessee Valley?

Lidar and mapped channel heads only. **No landscape model and no new solve.** One stop, at the end. Readings are fixed in section 6, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 Why

The paper (Dobbs & Hilley) asks what sets hillslope length in soil-mantled landscapes. The idea tested here:

- Creep sets how steep the ground is at each distance from the divide.
- A channel starts where drainage area x slope^2 reaches a threshold C.
- Hillslope length is the distance at which the creep-built slope first meets that threshold.

So far this rests on S_c = 0.50, which was the lowest value with a steady solution and not a measurement, and on a threshold taken from the same heads it was compared with. This addendum measures S_c away from the hollows and tests the threshold on heads that did not set it.

The rival idea is competition: length follows from D/K. With n = 1 its criterion (a Peclet number) contains area and distance but **not slope**. The threshold contains slope. That difference is what Part C tests.

### 0.2 Read, in order

1. The Addendum 42 report `reports/v2/20261228T1800PST_...` (sections 2, 3.2, 7.1, 7.2, 7.5): the 67 paths, the 12 m block measures, the per-hollow table.
2. The Addendum 27 report, section 3 (the 12 m head measurement and `md_products` in `a27_common.py`).
3. The Addendum 26 report, the E*-R* section (its S_c estimate).
4. The Addendum 25 report, the crest pixel set.
5. This file.

### 0.3 Values, held throughout

U = 65 m/Myr; D = 0.004643 m2/yr; D/U = 71.4 m; K = 1.338e-5; m = 0.33; n = 1. Nothing here is refitted except where section 2 says so.

### 0.4 Already known, so not a blind test

State this in the report.

- From the lidar: C = 876 m2 is the median area x slope^2 at the 67 heads; median divide-to-head distance H = 152 m; area and slope at every head are in the Addendum 42 table.
- From Montgomery and Dietrich (1989, "M&D") Table 1 (63 heads), the planner ran a split-half check on 30 Dec. Area x slope^2 beat area alone by 0.064 in mean |ln error| of distance (95 % interval 0.012 to 0.121). Median error was a factor of 1.20 against 1.22, so the expected difference is small.

S_c on the side slopes (Part A) has not been seen. **Finish Part A, write it to `partA_sc.json` with a time stamp, and only then compute Parts B and C.** Do not change Part A afterward.

### 0.5 Standing rules

- `serc`, no `--account`; nothing heavy on login nodes. Read `/etc/agents/AGENTS.md` and its policy files first.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds, `working-with-steve.md`, `cry_for_help.txt` or the geology map.
- Never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. Steve's 67 heads and 67 hollows in `data/ttv/` are the field data.
- Code `reports/v2/scripts/a45_*.py`; figures `reports/v2/figures/a45/`; run directory `*_a45_ttv_hillslope_length/`. Change no earlier file.
- Confirm `v2.3-tiles` against `origin`. Where this file and the repo disagree, the repo wins: report and stop. Commit and push on `v2.3-tiles`. Never merge or tag.

## 1. Check first

On the lidar's 12 m blocks, with the Addendum 42 code and paths, reproduce: 67 usable paths; median H 152 m; median head area 6,048 m2. If any differs, stop and report.

## 2. Part A: measure S_c away from the hollows

**Blocks used.** 12 m blocks inside the M&D study area that are all of these:

- outside the full catchment above every mapped head, and outside every mapped hollow polygon;
- not on or next to (one block) a channel, where channels are everything downstream of Steve's 67 heads on the lidar's D8 path;
- not on a road (the Addendum 23 road mask);
- nearly planar: D-infinity specific catchment area divided by the longest upslope distance L is between 0.67 and 1.5;
- L at least 24 m.

Report how many blocks each condition removes and map the ones that remain. If fewer than 100 remain, or they fall in fewer than 5 separate hillslopes, stop after Part A and report.

**Slope.** The same slope measure as at the heads (`md_products`).

**Fit.** Steady creep on a planar slope: S / (1 - (S/S_c)^2) = L U / D.

- **A1 (primary):** D/U held at 71.4 m, S_c fitted by minimizing the median |ln(S observed / S predicted)|.
- **A2:** the linear law S = L U / D, nothing fitted. Same error measure.
- **A3 (report only):** both D/U and S_c fitted.

Search S_c from 0.3 to 3. Interval: 2,000 bootstrap draws of whole hillslopes (group blocks by the channel link they drain to), seed 45. A best value at an edge of the search counts as not measured.

Report beside it, without using it: the Addendum 26 E*-R* value and the 0.50 used in the paper.

## 3. Part B: does creep give the right slope and distance?

Use S_c from A1. Follow each of the 67 paths from the divide.

1. **Slope, no threshold.** Compare the slope predicted by creep at each mapped head's distance H with the slope measured there. Also at 48, 72 and 96 m from the divide, on paths where the head lies farther down.
2. **Distance.** Predicted head = the first point on the path where A S_pred^2 reaches C. A is the path's measured area; S_pred comes from creep at that distance; C is the median area x slope^2 at the **training** heads (section 5). Do this for linear creep and for nonlinear creep.

**What this can and cannot show.** S_pred depends only on distance, so one creep law cannot explain why one hollow is longer than another except through its area. Part B tests the typical length, not the hollow-by-hollow pattern.

**Sensitivities:** S_c at both ends of its 95 % interval; D/U = 38.5 m (D = 0.0025); and flux A/W in place of L, with W the width of Steve's hollow polygon at the head, because hollows gather soil from the sides and the planar law ignores that.

## 4. Part C: does slope matter to where channels begin?

Four rules, each with **one** constant from the training heads, all on measured lidar area and slope:

| Rule | Channel starts at the first point where | Idea |
| --- | --- | --- |
| R0 | distance = constant | no process |
| R1 | A = constant | area only |
| R2 | upstream maximum of A S^2 = constant | threshold |
| R3 | K A^m L / D = constant | competition (Peclet) |

The constant is the median of that quantity at the training heads. Competition gets a fitted constant too, so the comparison is fair.

**Added check, not a pass or fail:** rank correlation between H and the mean slope over the first 48 m from the divide, with 10,000 shuffles. This slope is measured at the same place in every hollow, so it avoids the bias from slopes flattening downhill.

## 5. Training, testing and error

- **Main split:** 2,000 random halves of the 67 heads, seed 45.
- **Spatial split:** 8 groups of neighboring heads (k-means on coordinates, seed 45), leaving one group out at a time. Neighboring hollows are alike, so this is the harder test.
- **Error:** |ln(H predicted / H)| for each held-out head, averaged over the splits in which it was held out. Report the mean, the median as a factor, the signed median, and the median error in meters.
- **A rule that is never reached** by the end of the path (150 m below the head) takes the path's end; report how many.
- **Comparing two rules:** mean difference in error, with a 95 % interval from 5,000 draws of heads (main split) or of groups (spatial split).

## 6. Readings (written now)

| Reading | Holds if |
| --- | --- |
| **T-1** S_c can be measured | upper ÷ lower end of its 95 % interval is at most 1.5, **and** A1's error is below A2's |
| **T-2** creep gives the slope at heads | median predicted ÷ measured slope is 0.8 to 1.25 (nonlinear) |
| **T-3** creep plus threshold gives the length | median predicted ÷ measured distance is 0.8 to 1.25 (nonlinear), under both splits |
| **T-4** slope matters | R2's error is below R1's **and** below R3's, with both 95 % intervals above zero, under both splits |
| **T-5** it explains hollow-to-hollow differences | nonlinear creep plus threshold beats R0, interval above zero, main split |

Report linear creep beside T-2 and T-3.

**What each outcome allows the paper to say**

- **T-1, T-2, T-3 and T-4 hold:** at Tennessee Valley, hillslope length is consistent with a creep-built slope meeting an area-slope threshold, and slope carries information that a competition length does not.
- **T-4 holds, T-2 or T-3 fails:** the threshold is supported, but our creep law does not predict the length. Drop the claim that creep and the threshold jointly predict it.
- **T-4 fails:** these heads cannot separate a threshold from competition. The paper must not say that they do.
- **T-1 fails:** S_c is not known independently. Report T-2 and T-3 at 0.50 as illustration only.
- **Only T-5 fails:** the idea describes the typical hillslope, not each one.

No outcome shows what sets the value of C, or that competition is wrong in general.

**Planner's expectations:** T-1 uncertain. T-2 and T-3 uncertain and close to the limits. T-4 holds for the main split and is uncertain for the spatial split. T-5 fails.

## 7. Figures

`a35_pubstyle.py`, PNAS widths. Render and look at every one. Titles are questions; captions "What it shows" only, short. No em dashes. American spelling.

1. **Do the side slopes level off?** Slope against distance from the divide on the Part A blocks (binned medians, middle halves), with the linear law and the fitted nonlinear law with its interval. Inset: map of the blocks used.
2. **Where does a creep-built slope meet the threshold?** Slope against distance: the threshold curve, both creep curves with the measured S_c and its interval, the 67 mapped heads, and the crossings.
3. **Which rule best places heads it has not seen?** Error for R0 to R3 and the two creep predictions, both splits, with intervals.

## 8. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_what_sets_hillslope_length.md`: (1) summary, at most 8 lines, with T-1 to T-5; (2) state check and section 1; (3) Part A; (4) Part B; (5) Part C; (6) readings and expectations; (7) where it is weak, including that the site is not in steady state and that grazing moved some heads; (8) appendix: per-hollow table, every choice made, run ids. Keep observations apart from interpretation.

Save this directive as `reports/directives/2026-12-30_v2_addendum_45_ttv_what_sets_hillslope_length.md`. Expected cost: under 2 core-hours. **Guard: stop at 10 core-hours.**

**Stop.** Do not add other rules or refit anything to improve a reading, and do not edit the paper.
