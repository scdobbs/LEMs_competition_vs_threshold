# [2027-01-01 15:55 PST] Addendum 48: does the topography at Coos Bay recover the channel threshold measured there?

The Tennessee Valley test of Addenda 46 and 47, repeated at a second site. Fix creep, critical slope and channel steepness. Change only the partitioned model's area x slope^2 threshold. See which value best matches the lidar, then compare it with the channel heads Montgomery and Dietrich measured at Coos Bay. No channel head enters the model. One stop, at the end. Readings are fixed in section 5, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) asks what sets the length scales of soil-mantled landscapes. Its **partitioned model** ("split" in older files) has river incision on channel cells and soil creep on all other cells. Channels start where area x slope^2 passes a threshold.

Montgomery and Dietrich ("M&D") measured area and slope at channel heads at two sites we have lidar for: Tennessee Valley, California (TTV), and Coos Bay, Oregon (CB).

You run the science. Steve Dobbs reviews your report with a separate planner, who wrote this file.

### 0.2 What was found at Tennessee Valley

1 m grid, nonlinear creep, steepness from all channels ("case A"):

| Score | Best threshold (m2) | 95 % interval |
| --- | ---: | --- |
| Local misfit (ridge and valley shape) | 754 | 484 to 841 |
| All elevations | 1,023 | 481 to 1,561 |

Field range at TTV: 500 to 4,000 m2, median 1,500. The upper limit is firm. The lower limit is weaker: it rests partly on the local score, which was chosen after results were seen. **Here both scores are fixed in advance.**

### 0.3 The field numbers at Coos Bay

M&D (1988, Nature 336, 232-234, Fig. 1a) plotted source area against valley gradient for 71 channel heads. There is no table, so the planner read the points off the figure:

| Area x slope^2 (m2) | Value |
| --- | ---: |
| Median | 923 |
| Middle half | 679 to 1,303 |
| Range | 310 to 1,973 |

- **The field range used in the readings is 300 to 2,000 m2.** This covers every digitized head.
- The reading gave 76 points, not 71, because some dots overlap and were split. Treat the numbers as approximate.
- File: `coos_bay_heads_md1988_fig1a_digitized.csv` (Steve attaches it). Columns: gradient, source area, area x slope^2. It has **no locations**.

### 0.4 This is not a blind test

Say so in the report. You, Steve and the planner know the field numbers. What is unknown is the misfit curve.

### 0.5 Read, in order

1. The Addendum 47 directive, its third interim report (2027-01-01 13:00 PST) and its local scoring report (14:00 PST).
2. `a46_common.py` (every choice is in its docstring), the other `a46_*.py`, `a47_local.py`, and the Addendum 47 solve scripts.
3. The Coos Bay step 1 report, `20261230T1345PST_coos_bay_step1_lidar_steepness.md`, and its run directory: lidar, grid, domain, roads, steepness.
4. The Addendum 46 final report, section 4 (the 4 m repeats).
5. This file.

### 0.6 Another agent may still be working here

Addendum 47 may have a job running and uncommitted files in the shared checkout.

- Read its files and surfaces; **do not change, move, commit or delete them, and do not touch its jobs.** Uncommitted Addendum 47 files are expected and are not a reason to stop.
- Commit only your own files, naming each path. Never `git add -A`, stash, reset or rebase. If a push is rejected because the branch moved, stop and tell Steve.
- **An earlier draft was also numbered 48** ("mixed model, fixed K and D", 14:50 PST). It was withdrawn and never run. Ignore it if you find it.

### 0.7 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; time limits at most 2 times a printed estimate; nothing heavy on login nodes. Read `/etc/agents/AGENTS.md` and its policy files first.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds, `working-with-steve.md`, `cry_for_help.txt` or the geology map.
- Never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`, or Steve's 67 mapped heads at TTV.
- Code `reports/v2/scripts/a48_*.py`; figures `reports/v2/figures/a48/`; run directory `*_a48_coos_bay_recover_threshold/`. Change no earlier file. If the package itself needs a change, stop and report.
- Where this file and the repo disagree, the repo wins: report and stop.
- Commit and push on `v2.3-tiles`. Never merge or tag.

## 1. The model at Coos Bay

Partitioned model, nonlinear creep, as in Addendum 46 version 2: same equations, 12 m blocks, slope rule, upstream maximum, seeding, minimum channel area, held outlets and no-flux edges. Domain: the 5.15 km2 domain of the step 1 report.

| Input | Value | Where it comes from |
| --- | --- | --- |
| U | 100 m/Myr | Roering et al. (1999), who take 0.1 +/- 0.03 mm/yr from cosmogenic dating |
| D (rock-equivalent) | 0.0016 m2/yr, so **D/U = 16 m** | Roering et al. (1999), basin MR1: soil diffusivity 0.0032, divided by their rock to soil density ratio of 2.0 |
| **S_c** | **1.25** | the same calibration, basin MR1 |
| m, n | 0.33, 1 | as at TTV |
| **k_s** | **7.05** (K = 1.418e-5) | step 1 report: lidar channels, same code and area cut as TTV case A |
| Minimum channel area | 189 m2 | (k_s / S_c)^(1/m). Assert within 2 |

**What to understand about these inputs**

- **A steady landscape depends only on D/U, S_c and k_s.** U alone sets nothing. Measured erosion rates are about 70 m/Myr from dated hollows (Reneau and Dietrich, 1991) and 117 m/Myr from stream sediment at the site (Heimsath et al., 2001). Roering et al. fitted D for 100 m/Myr, between the two, so their U and D belong together. **Do not combine a different U with this D:** if U were 117, the fitted D would rise with it and D/U would stay at 16 m.
- **D/U and S_c come from a published calibration near Coos Bay that left out hollows, valleys and channels.** They were not tuned to this test, and no channel head was used. At TTV we had to measure S_c ourselves. Heimsath et al. (2001, p. 542) use the same pair, 0.0032 m2/yr and 1.25, at the same site, with a soil to rock density ratio of 0.5.
- **Do not use the older diffusivity of 0.005 m2/yr** (50 cm2/yr, quoted by Heimsath et al., 2001). It belongs to the linear creep law.
- **An independent check:** Perron et al. (2009, supplement) give a hilltop Laplacian of -0.071 per m at Mettman Ridge, which means D/U of about 14 m. This agrees with 16 m.

**Check the location.** Heimsath et al. (2001, Fig. 1) show the study area on a small map. The planner reads it as roughly 43.46 N, 124.03 W, which is not where the step 1 search began (43.43 N, 124.17 W). Give the center of the step 1 domain and how the map was registered, and say whether the domain covers or adjoins their area. Report it; stop only if the domain is not on Mettman Ridge.

Before solving, confirm from the step 1 report that 7.05 used channels of at least 10^3 m2 and m = 0.33, and give the large-channel value (at least 10^5 m2) for section 3.3.

## 2. Part A: does the test work on a 4 m grid?

**Coos Bay is run at 4 m, not 1 m.** The lidar has about 0.15 ground points per m2 under the forest, so a 1 m grid would mostly be interpolation. TTV was scored at 1 m. So first show that the 4 m test gives the TTV answer.

1. On the Addendum 36 4 m grid, run TTV case A (Addendum 47 values, S_c 0.554) at: 200, 300, 440, 650, 950, 1,400, 2,000, 3,000, 4,400, 6,500 m2.
2. Score as in section 3.2.

**The 4 m test passes if** the best threshold is within a factor of 1.5 of the 1 m value on each score (503 to 1,131 m2 on local misfit; 682 to 1,535 m2 on all elevations), **and** the misfit at 4,400 m2 is at least 10 % above the lowest on both.

Also report whether local misfit at 300 m2 is at least 10 % above the lowest, as it was at 1 m. **If it is not, a 4 m grid cannot show a lower limit, and C-3 below is "untested" whatever Coos Bay gives.**

**If the 4 m test fails, stop and report. Do not run Coos Bay.**

## 3. Part B: Coos Bay

### 3.1 Thresholds (m2)

100, 140, 200, 300, 440, 650, 950, 1,400, 2,000, 3,000, 4,400, 6,500. Then two more on each side of the lowest local misfit, evenly spaced in log.

- **Watch the low end.** Channels cannot start below the minimum area, so the lowest thresholds may give nearly the same network. Report the number of channel cells for each. If a threshold's network differs from the next higher one by under 2 % of channel cells, the two are **the same test** and cannot count separately.
- Solve by the Addendum 46 route from high thresholds down. Where it fails, use the route that worked in Addendum 47. Check once that both routes give the same surface (0.01 m root mean square).
- Accept a solve by the Addendum 32 rule: converged; or flagged if the relative residual is at most 1e-5 **and** the mass-balance error at most 1e-4. A failed threshold is untested, never a bad fit.

### 3.2 Scoring (both sites, fixed now)

Model against the same 4 m lidar. Cells: at TTV the study area; at CB every domain cell that is not held.

| Score | What it is | Role |
| --- | --- | --- |
| **Local misfit** | each surface minus its own 50 m Gaussian mean, model minus lidar, squared and averaged. Exactly as in `a47_local.py` | **primary** |
| **All elevations** | mean squared elevation difference | reported beside it, always |

- Best value by parabola in log threshold. 95 % interval from 200 m squares, 2,000 draws, seed 48, the same draws for every threshold at a site.
- For each threshold also give: starts, median start area and slope, channel cells, mean elevation error, relief and hillslope gradient divided by the lidar's.
- **Report only, no reading:** local misfit again with Gaussian widths of 30 and 80 m, at both sites. The 50 m width has never been varied, and Coos Bay's hillslopes are shorter.
- **Report only:** the one-vote-per-channel count of `a47_local.py`, with groups under 12 m of channel length dropped.

### 3.3 Sensitivities (Coos Bay, 4 m, report only)

Thresholds 200, 300, 440, 650, 950, 1,400, 2,000, 3,000 m2.

| Case | Change |
| --- | --- |
| S1 | D/U 22.5 m with S_c 1.35: Roering et al.'s basin MR3, the pair farthest from MR1 |
| S2 | k_s from the large channels only (at least 10^5 m2) |

Recompute the minimum channel area for each.

**When Part B is done, write `fit.json` with a time stamp and make it read-only. Only then open the heads file.**

## 4. Cost

Everything is at 4 m. Time the first two solves at each site and print an estimate. The planner's rough guess is 10 to 20 core-hours. **Guard: stop and report at 40.** Make every job resumable. Do not run 1 m grids.

## 5. Readings (written now)

"Worse" means misfit at least 10 % above the lowest **and** a 95 % interval of the difference that excludes zero.

| Reading | Holds if |
| --- | --- |
| **C-1** The topography gives the field threshold | the best value is between 300 and 2,000 m2 |
| **C-2** It rejects values above the field range | the nearest solved threshold above 2,000 m2 is worse |
| **C-3** It rejects values below the field range | the nearest solved threshold below 300 m2 is worse, and its network differs from that at 300 m2 by at least 2 % of channel cells |

- Read each on local misfit, with the all-elevations answer beside it. If they disagree, say so in the summary.
- **C-1 alone is weak evidence.** The field range covers 45 % of the ladder in log terms, so a best value would land inside it by luck nearly half the time. It needs C-2, C-3 or both beside it.
- C-3 is **untested** if the 4 m grid could not show a lower limit at TTV, if nothing below 300 m2 solves, or if the networks are the same.
- Report, with no reading: best value divided by 923, and the CB best value divided by the TTV 4 m best value (the field medians give 0.62).

**What each outcome allows the paper to say**

- **All three hold:** at two sites with different climate, rock and relief, topography alone recovers the channel threshold measured in the field.
- **C-1 and C-2 hold, C-3 fails or is untested:** at both sites the topography puts the threshold in the field range and sets an upper limit. It does not set a lower limit at Coos Bay.
- **C-1 holds alone:** consistent with the field, but not a test passed. Say no more than that.
- **C-1 fails:** the result does not carry over to Coos Bay. Report it plainly. Debris flows are a possible reason, **not** a reason to set the result aside: that risk was known before the run.

**No outcome shows that a threshold beats competition**, or that the threshold differs between the sites. The TTV curve is shallow between the two field medians (1.04 times the lowest local misfit at 950 m2, 1.12 at 1,400), and the two field ranges overlap.

**Planner's expectations:** the 4 m test passes at TTV. C-1 uncertain. C-2 likely. C-3 probably untested or failed, because the minimum channel area is close to where it would act.

## 6. The figure (one)

**Does the topography recover the field threshold at two sites?** `a35_pubstyle.py`, PNAS one-column width, two stacked panels sharing one log axis, area x slope^2 threshold (m2).

- **Top, Tennessee Valley; bottom, Coos Bay.** Local misfit divided by its lowest value at 4 m, with the best value and its interval. All elevations as a thinner line.
- Shade each site's own field range (500 to 4,000; 300 to 2,000) and mark its field median (1,500; 923).
- In the Coos Bay panel, show the digitized heads as a row of small dots along the bottom.
- Mark failed thresholds on the axis, labeled "no solution".

One supplementary map: Coos Bay lidar hillshade with the channel network at the best threshold.

Title is a question; caption "What it shows" only, short. No em dashes. American spelling. Do not write "AD" or "split". Render both and look at them.

## 7. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_coos_bay_recover_field_threshold.md`, short:

1. Summary, at most 6 lines: did the 4 m test pass, and C-1 to C-3.
2. The figure.
3. Part A table, 4 m beside 1 m.
4. Coos Bay table: every threshold, both scores, solve status, and the quantities in 3.2.
5. Gaussian widths, votes and sensitivities.
6. Readings and expectations, held or not.
7. Where it is weak. Include: not blind; the heads were read off a figure and have no locations, so they may lie outside the domain; 86 % of the channel links here are steeper than 0.10, where debris flows may do the cutting, so stream power may be the wrong law; M&D tied 19 of the 71 heads to small landslide scars; flow paths and k_s come from the lidar being fitted; 12 m blocks are coarse for heads this small (about 9 % drain under 5 blocks); logging roads; the site may not be in steady state.
8. Appendix: every choice made, run ids, cost.

Observations apart from interpretation. Simple words first.

Save this directive as `reports/directives/2027-01-01_v2_addendum_48_coos_bay_recover_field_threshold.md`.

**Stop.** Do not fit D, S_c or k_s, do not change the field range, do not add sites, and do not edit the paper.
