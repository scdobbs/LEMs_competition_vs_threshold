# [2026-12-30 15:10 PST] Addendum 46: does the topography alone put the start of channels where they were mapped?

Give the partitioned model the Tennessee Valley lidar and field-based rates. Fit **one** number, the channel threshold, to the elevations. Only then compare it with the channel heads mapped in the field. One stop, at the end. Readings are fixed in section 6, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) asks how channel incision and soil creep should be combined in landscape models, and what sets the length of hillslopes. It compares:

- **Mixed model** ("AD" in older files): stream-power incision and creep in every cell.
- **Partitioned model** ("split" in older files): incision in channel cells, creep on all other cells. Creep is linear or nonlinear (Roering et al. 1999).

Tennessee Valley (TTV) is the test site because Montgomery and Dietrich (1989, "M&D") mapped its channel heads. Steve Dobbs picked 67 of them on their map, registered to the 2019 lidar.

You run the science. Steve reviews your report with a separate planner, who wrote this file. Directives arrive as numbered addenda.

### 0.2 Why this test

In the current paper the threshold was measured **at** the mapped heads and given to the model, so the heads cannot also test it. Steve's original plan was the reverse: hold K and D at field values, let the elevations choose the threshold, and compare it with the heads afterward. The heads then never enter the model.

It has not been done cleanly:

- **Addendum 18** did it on 1 km tiles with pinned edges, linear creep, and a D that was later replaced.
- **Addendum 18, with K, D and the area threshold all free:** 27,000 to 89,000 m2 on 9 of 11 tiles.
- **Addendum 23, with K, D and an area x slope^2 threshold free:** 823 m2, against 876 m2 at the heads. D came out about 8 times the field value, and the misfit barely changed (408 against 416 m2).

Addendum 45 (30 Dec) then found that area alone places unseen heads as well as area x slope^2 does. So **area alone is the main test here** and area x slope^2 is the second version.

### 0.3 Read, in order

1. `reports/v2/20261230T1500PST_ttv_what_sets_hillslope_length.md` (Addendum 45): S_c and its limits.
2. The Addendum 37 report `reports/v2/20261214T2215PST_ttv_hergarten_nonlinear.md`, section 3.1, appendix A and the nonlinear split control: the solver and the continuation ladder. Then `docs/numerics_changes.md`, entries N11, N14, N15.
3. The Addendum 23 report, section 2 and Appendix E: the domain, the area rule, and how a 12 m threshold seeds a 1 m network.
4. The Addendum 32 directive: the minimum channel area and the rule for accepting a solve.
5. The Addendum 36 report: the 1, 2, 4 and 8 m grids.
6. The Addendum 18 report `reports/v2/20261119T2100PST_expanded_fits.md`, section 5.2 variants (for Part 0).
7. This file.

### 0.4 Paths (under `$GROUP_HOME/lemcvt_results/`)

| What | Where |
| --- | --- |
| Domain, study area, lidar, lidar network | `20261124T173105Z_a23_ttv_domain_roads_heads_channelization/` |
| TTV full-site 1 m grids | `20261118T160326Z_a15_stage_b/grid_TTV/` |
| Coarser grids and their surfaces | `20261211T181538Z_a36_ttv_published_AD_fixes/` |
| Nonlinear partitioned control | the Addendum 37 run directory, named in its report |
| Addendum 18 fits | `20261119T143945Z_a18_expanded_fits/` |
| Paths from divide to head | `20261228T231908Z_a42_ttv_competition/` |
| Addendum 45 run | `20261230T223522Z_a45_ttv_hillslope_length/` |
| Steve's heads | `data/ttv/`, version 2 (67 rows) |

### 0.5 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; time limits at most 2 times a printed estimate; nothing heavy on login nodes. Read `/etc/agents/AGENTS.md` and its policy files first.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds, `working-with-steve.md`, `cry_for_help.txt` or the geology map.
- Never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. The `study_area` polygon is fine.
- Code `reports/v2/scripts/a46_*.py`; figures `reports/v2/figures/a46/`; run directory `*_a46_ttv_fit_threshold/`. Change no earlier file. No package change is expected; if one is needed, stop and report.
- Before starting: confirm `v2.3-tiles` against `origin`, that the Addendum 45 report is committed, and that no job is running. Where this file and the repo disagree, the repo wins: report and stop.
- Commit and push on `v2.3-tiles`. Never merge or tag.

### 0.6 What is already known, so this is not a blind test

Say this in the report. The planner and Steve know the median area at the heads (about 6,120 m2 on the 12 m full-site blocks), the 876 m2 value, and the earlier fits in 0.2. **You must not use any of them in Parts A or B.** The S_c below was measured away from the heads, but the heads were used to choose which ground to leave out.

## 1. Part 0: look up the old version (no new run)

From the Addendum 18 run, give for every TTV tile that has it: the variant with A_crit free and K and D fixed ("P1"), its fitted A_crit, 1 % interval, misfit, and the D used. One small table. If it cannot be found, say so and go on.

## 2. Part A: set-up

### 2.1 The model, held throughout

- Partitioned model, nonlinear creep in flux form, tangent clip, on the Addendum 23 domain at 1 m. Outlets held; other edges no-flux.
- U = 65 m/Myr; K = 1.338e-5 (k_s = 4.859); m = 0.33; n = 1; D = 0.004643 m2/yr.
- **S_c = 0.554** (Addendum 45, 95 % interval 0.494 to 0.640).
- Only the threshold changes from run to run.

### 2.2 From a threshold to a channel network

1. Drainage area comes from the **lidar's** 12 m blocks on the full-site lattice (D8), as in Addendum 23. It does not change with the model, so there is no network loop.
2. A channel starts at the first block along each flow path where area reaches the threshold. Seed the 1 m network at that block's largest-area 1 m cell. Everything downstream on the lidar's 1 m D8 is channel.
3. **Minimum channel area:** a channel cell whose 1 m D8 area is under A_min = (k_s / S_c)^(1/m) becomes hillslope. Assert A_min = 721 m2 (within 2) at S_c 0.554.

**Important.** On the 1 m grid, flow in hollows splits into threads, so 1 m areas near channel starts are far smaller than 12 m areas. Step 3 can therefore move many channel starts downstream. So for every threshold report:

- the threshold set, A_crit;
- **the start area, A_start:** the median 12 m block area at the uppermost channel cells that remain after step 3, inside the study area. This is where the model's channels really begin, and it is what is compared with the heads;
- the number of starts and channel cells, and the share of cells that step 3 removed.

### 2.3 Check first

Reproduce the Addendum 37 nonlinear partitioned control at 1 m and S_c 0.50 on its own network. The new surface must match the stored one to 0.01 m root mean square. If not, stop and report.

## 3. Part B: the fit

### 3.1 Thresholds

- **Version 1, area (main):** 1,000; 1,500; 2,200; 3,200; 4,700; 6,800; 10,000; 15,000; 22,000; 32,000; 47,000; 68,000; 100,000 m2.
- **Version 2, area x slope^2** (12 m blocks, the Addendum 27 slope rule, upstream maximum): 200; 300; 440; 650; 950; 1,400; 2,000; 3,000; 4,400; 6,500 m2.

After the first pass, add two thresholds on each side of the lowest misfit, evenly spaced in log between it and its neighbors. If two neighboring thresholds give networks that differ by under 2 % of channel cells, say that the fit cannot tell them apart.

### 3.2 Solving

- For each threshold, solve the linear version first, then lower S_c by continuation: start at 1.5 times the largest gradient, at least 12 geometric steps, halve a failed step up to 4 times.
- Accept a solve by the Addendum 32 rule: converged; or flagged if the relative residual is at most 1e-5 and the mass-balance error at most 1e-4. Otherwise it failed.
- Report failures. Do not fill them in or replace them with a higher S_c.
- **Keep the linear surfaces.** Their misfit curve is a free by-product: it is the original manuscript's version, at field D. Report it beside the main result, with no reading.

### 3.3 Misfit

- **Main:** mean squared elevation difference from the 1 m lidar, over all cells inside the study area.
- **Second, report only:** the same after subtracting from each surface its own Gaussian mean (sigma 50 m). It compares local ridges and valleys and ignores broad offsets.
- For every threshold also give relief and hillslope gradient, each divided by the lidar's.

### 3.4 Best value and how firm it is

- Best threshold: the lowest point of a parabola through the lowest misfit and its two neighbors, in log threshold. Convert it to A_start by interpolation.
- **Interval:** cut the study area into 200 m squares. Draw the squares with replacement 2,000 times (seed 46), sum the squared errors, and find the best threshold each time. Give the 95 % interval in A_start.
- Also give the range of thresholds whose misfit is within 5 % of the lowest.

### 3.5 Sensitivities (version 1 only)

Run these on the Addendum 36 **4 m** grid, using the same 12 m thresholds and seeding. Repeat the main case at 4 m first.

| Case | Change |
| --- | --- |
| S1, S2 | S_c 0.494 and 0.640 |
| S3 | k_s 3.95, so K = 1.646e-5 (the lidar's channels above 10^5 m2, away from the heads) |
| S4 | D = 0.0025 m2/yr with S_c 0.442 (the pair Addendum 45 fitted together) |

Compute A_min anew for each. S_c 0.494 may have no steady solution on some networks; if so, report the lowest S_c accepted and leave that case out of F-3.

**When Part B is done, write `fit.json` with a time stamp and make it read-only. Change nothing in it afterward.**

## 4. Part C: compare with the heads

Only now read Steve's heads.

1. Median 12 m area at the 67 heads, middle half and 95 % bootstrap interval, on the same full-site blocks (largest-area block of the 3 x 3 around each head).
2. The same at the **valley start**, where the ground turns concave (Addendum 42, median 58 m from the divide). Elevations record valleys, not channel heads, so the fit might pick this point instead.
3. The fitted A_start beside both.
4. For version 2, the fitted threshold beside the median area x slope^2 at the heads, measured the same way.
5. Placement, report only: the starts of the best network against the 67 heads, scored as in Addendum 35 (F at 50 m), beside the stored values.

## 5. Cost

Time one threshold at 4 m and one at 1 m, then print an estimate. The planner's rough guess is 40 to 60 core-hours. **Guard: stop and report at 100 core-hours.** If the estimate is higher, run version 1 in full, drop version 2, and say so. Make every job resumable.

## 6. Readings (written now)

| Reading | Holds if |
| --- | --- |
| **F-1** The elevations pick out a threshold | upper ÷ lower end of the 95 % interval in A_start is at most 3, **and** the best value is not at either end of the ladder or next to a failed solve |
| **F-2** It matches the mapped heads | fitted A_start ÷ median area at the heads is 0.67 to 1.5 |
| **F-3** It does not depend on uncertain inputs | in every completed sensitivity, A_start is within a factor of 2 of the 4 m main case, **and** the 4 m main case is within a factor of 1.25 of the 1 m one |
| **F-4** The second version agrees | fitted area x slope^2 ÷ its median at the heads is 0.67 to 1.5 |

**What each outcome allows the paper to say**

- **F-1, F-2 and F-3 hold:** with field-based rates, the topography alone places the start of channels at about the drainage area where they were mapped. This is independent support for the position of the boundary.
- **F-1 fails:** the elevations do not fix the threshold. A match under F-2 then means little, and the earlier 823 against 876 m2 agreement needs the same caution.
- **F-1 holds, F-2 fails low:** the topography puts the boundary above the heads. Say whether it is nearer the valley start.
- **F-1 holds, F-2 fails high:** the model wants longer hillslopes than the real ones. Report which misfit (channels or hillslopes) drives this.
- **F-3 fails:** the fitted threshold reflects the chosen rates as much as the landscape. Do not use it as support.

**No outcome shows that a threshold beats competition.** The model assumes a boundary and finds its best position.

**Planner's expectations:** F-1 uncertain. F-2 uncertain; if it misses, more likely high, because at field rates the partitioned model's relief is below the lidar's and longer hillslopes would raise it. F-3 uncertain, with S_c the most likely cause of failure. F-4 follows F-2.

## 7. Figures

`a35_pubstyle.py`, PNAS widths. Render and look at every figure. Titles are questions; captions "What it shows" only, short. No em dashes. American spelling. Use the names "real landscape", "partitioned, nonlinear creep" and "partitioned, linear creep"; do not write "AD" or "split".

1. **Which threshold fits the topography best?** Misfit against A_start (log axis), main and second misfit, nonlinear and linear creep, with the best value and its interval. Draw the mapped heads' median and middle half as a band, and mark the valley start.
2. **Does the answer depend on the inputs?** Best A_start and its interval for the main case, the 4 m repeat and S1 to S4, with the heads' band.
3. **Where do the fitted channels begin?** Map of the study area on the lidar hillshade: the best network, its starts, and the 67 mapped heads.

## 8. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_fit_threshold_only.md`:

1. Summary, at most 8 lines, with F-1 to F-4.
2. State check, Part 0 and the check of 2.3.
3. The fit: a table with every threshold (A_crit, A_start, starts, share removed by the minimum area, solve status, both misfits, relief and gradient ratios), then the best value and interval.
4. Sensitivities.
5. Comparison with the heads.
6. Readings and expectations.
7. Where it is weak. Include: the site is not in steady state; K comes from the lidar's own channels; Addendum 45's creep law does not follow the shape of the side slopes; flow paths come from the lidar; grazing has moved some heads.
8. Appendix: every choice made, run ids, cost.

Observations apart from interpretation. Simple words first.

Save this directive as `reports/directives/2026-12-30_v2_addendum_46_ttv_fit_threshold_only.md`.

**Stop.** Do not fit K, D or S_c, do not add thresholds after reading the heads, and do not edit the paper.
