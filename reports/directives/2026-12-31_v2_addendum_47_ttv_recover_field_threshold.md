# [2026-12-31 12:25 PST] Addendum 47: does the topography alone recover the channel threshold measured in the field?

One test, one figure. Fit the partitioned model's area x slope^2 threshold to the Tennessee Valley lidar, with everything else fixed and no channel head used. Then compare it with the numbers Montgomery and Dietrich published. Two things are new: the runs below 500 m2 that failed in Addendum 46, and the same curve with a channel steepness measured away from the heads. One stop, at the end. Readings are fixed in section 5, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) asks what sets the length of hillslopes. Its **partitioned model** ("split" in older files) has river incision on channel cells and soil creep on all other cells. A threshold decides where channels begin.

Tennessee Valley (TTV) is the test site because Montgomery and Dietrich ("M&D") mapped its channel heads. M&D (1992) argue that channel heads lie between area x slope^2 = 500 and 4,000 m2 (their Eqs. 3 and 4), and tie the limit of landscape dissection to the **lower** bound.

You run the science. Steve Dobbs reviews your report with a separate planner, who wrote this file.

### 0.2 What Addendum 46 found

With nonlinear creep at 1 m, all elevations, steepness 4.859:

| Threshold (m2) | Misfit ÷ lowest |
| --- | --- |
| 200, 300, 440 | **no solution found** |
| 650 to 1,400 | 1.00 to 1.06 |
| 2,000 | 1.32 |
| 3,000 | 1.58 |
| 4,400 | 2.48 |
| 6,500 | 3.27 |

- Best value 1,023 m2, 95 % interval 710 to 1,561.
- **The gap:** the fit gets worse above M&D's range, but nobody knows what it does below it.
- The threshold on area **alone** doubled when steepness went from 4.859 to 3.95 (4 m grid). Area x slope^2 was never tested that way.

### 0.3 The field numbers to compare with

- M&D (1992): 500 to 4,000 m2. These use total drainage area. **Do not divide by a contour width.**
- M&D (1989), Table 1, 63 heads, area x slope^2 computed from their area and slope: median 1,500; middle half 1,052 to 2,184; range 590 to 3,481 m2.

**Steve's 67 mapped heads are not used anywhere in this addendum,** because their registration is uncertain. Do not read them.

### 0.4 This is not a blind test

Say so in the report. The planner, Steve and you know the field numbers and the Addendum 46 result, so the best value at steepness 4.859 is not news. What is unknown is the left side of the curve and the whole curve at steepness 3.95.

### 0.5 Read, in order

1. The Addendum 46 report, `reports/v2/20261231T1130PST_ttv_fit_threshold_only.md`, sections 3, 4, 5.2, 9.1 and 9.4, and its directive.
2. `a46_common.py` (every choice is in its docstring) and the other `a46_*.py`.
3. `docs/numerics_changes.md`, entries N11, N14, N15; the Addendum 32 directive (rule for accepting a solve).
4. This file.

Addendum 46 run: `$GROUP_HOME/lemcvt_results/20261230T230836Z_a46_ttv_fit_threshold/`. Domain, lidar and grids: as listed in its directive, section 0.4.

### 0.6 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; time limits at most 2 times a printed estimate; nothing heavy on login nodes. Read `/etc/agents/AGENTS.md` and its policy files first.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds, `working-with-steve.md`, `cry_for_help.txt` or the geology map.
- Never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. The `study_area` polygon is fine.
- Code `reports/v2/scripts/a47_*.py`; figure `reports/v2/figures/a47/`; run directory `*_a47_ttv_recover_threshold/`. Change no earlier file. If the package itself needs a change, stop and report.
- Before starting: confirm `v2.3-tiles` against `origin`, that the Addendum 46 report is committed, and that no job is running. Where this file and the repo disagree, the repo wins: report and stop.
- Commit and push on `v2.3-tiles`. Never merge or tag.

## 1. The model, held throughout

Exactly Addendum 46, version 2 (area x slope^2), 1 m grid: same domain, 12 m blocks, slope rule, seeding, minimum channel area, misfit cells and bootstrap squares.

| Input | Value | Where it comes from |
| --- | --- | --- |
| U | 65 m/Myr | Heimsath et al. (1999), stream sediment |
| D | 0.004643 m2/yr (D/U = 71.4 m) | Heimsath's 0.0025, scaled by 65/35 to keep his D/U |
| S_c | 0.554 | side slopes away from hollows (Addendum 45) |
| m, n | 0.33, 1 | as before |
| **k_s, case A** | **4.859** (K = 1.338e-5, A_min 721 m2) | lidar, the domain's channel network |
| **k_s, case B** | **3.95** (K = 1.646e-5, A_min 385 m2) | lidar, channels above 10^5 m2 only, away from the heads |

Only the threshold changes within a case. **Nothing is tuned, and no other sensitivity is run.** Confirm from the repo how 4.859 and 3.95 were each measured, including which channels went in, and state it in one sentence each.

**Check first:** re-solve case A at 950 m2. It must match the Addendum 46 surface to 0.01 m root mean square. If not, stop and report. Reuse the other Addendum 46 case A surfaces; do not re-solve them.

## 2. Part A: why did the runs below 500 m2 fail?

Do this before spending time on solves. It is cheap.

Channel elevations are known before the hillslopes are solved, because they are integrated up from the outlets. Nonlinear creep cannot hold a slope above S_c. So if two channel cells differ in height by more than S_c times the distance between them, **no steady hillslope can join them**, whatever the solver does.

1. For every threshold in section 3 and both cases, find channel cells that break this rule: run a shortest-path pass over the domain from all channel cells, starting at each cell's elevation and adding S_c x step length. A channel cell breaks the rule if the result is lower than its own elevation. (8-neighbor paths are never shorter than the true distance, so a cell flagged this way is a real violation.)
2. Report the number of such cells, the largest excess height, and how far apart the offending pairs are: under 5 m, 5 to 12 m, over 12 m.
3. Say which explanation fits each failed threshold:
   - **Threads:** pairs under 5 m apart. Parallel 1 m flow threads in one hollow carry different elevations. This is an artifact of the grid.
   - **Real:** pairs over 12 m apart, across a divide. The model has no steady landscape at that threshold.
   - **Solver:** no violations. A solution is not ruled out and the solver missed it.

Do not change the network to remove violations. Report them.

## 3. Part B: the runs

### 3.1 Thresholds (m2)

- **Case A, new only:** 550, 440, 360, 300, 250, 200.
- **Case B, all:** 200, 300, 440, 650, 950, 1,400, 2,000, 3,000, 4,400, 6,500. Then two more on each side of the lowest misfit, evenly spaced in log. If the lowest is at 6,500, add 9,500 and 14,000 first.

Order: case B from 650 up; then case A downward from 550; then case B below 650.

### 3.2 Getting the low thresholds to solve

The old route lowered S_c from the linear solution separately for each threshold. Try these in order, on case A at 440 m2 first, and keep the first that works:

1. **Start from the neighbor.** Begin from the accepted surface at the next higher threshold, already at S_c 0.554. Set the new channel cells to their known elevations. If it fails, insert thresholds halfway in log between the two, up to 3 times.
2. **Step in time.** Add a time-step term and march to steady state, letting the step grow as the residual falls. The final surface must satisfy the steady equation without that term.
3. **The old route with smaller steps:** 24 steps in S_c, a failed step halved up to 6 times.

- **The rule for accepting a solve does not change** (converged; or flagged if the relative residual is at most 1e-5 and the mass-balance error at most 1e-4).
- Check that the route does not matter: solve case A at 650 m2 the new way and compare with the Addendum 46 surface (0.01 m root mean square). If it differs, stop and report.
- A failed threshold is **untested**. It is never counted as a bad fit, and no value is filled in.

### 3.3 What to score

- **Main:** mean squared elevation difference from the lidar over all study-area cells, as in Addendum 46.
- **Second:** the same with the mean elevation error removed (misfit minus mean error squared). Broad height errors come from steepness and outlet elevations, not from where channels begin. This measure was chosen after seeing Addendum 46, so it never replaces the main one.
- For each threshold also give: number of starts, median start area, mean elevation error, relief and hillslope gradient divided by the lidar's.
- Best value by parabola in log threshold. The 95 % interval from the 200 m squares, 2,000 draws, seed 46, with the same draws for every threshold and both cases.
- **The good-fit range:** all thresholds, interpolated in log, with misfit within 10 % of the lowest. Neighboring runs in Addendum 46 already scatter by up to 6 %, so smaller differences mean nothing.
- For the nearest solved thresholds outside M&D's range on each side, the 95 % interval of (misfit there minus lowest misfit), from the same draws.

**When Part B is done, write `fit.json` with a time stamp and make it read-only.** Then compare with section 0.3.

## 4. Cost

Addendum 46 needed 2 to 5 core-hours per threshold at 1 m, and there are about 20 here, plus solver trials. Planner's rough guess: 60 to 110 core-hours. Time the first two solves and print an estimate. **Guard: stop and report at 130.** If the estimate is higher, finish case A below 500 m2 first, then case B at 440 to 4,400 m2. Make every job resumable.

## 5. Readings (written now)

| Reading | Holds if |
| --- | --- |
| **R-1** The topography gives the field threshold | the best value lies between 500 and 4,000 m2, in case A **and** in case B |
| **R-2** It rejects values above the field range | case A **and** case B: at the nearest solved threshold above 4,000 m2, misfit is at least 10 % above the lowest and the 95 % interval of the difference excludes zero |
| **R-3** It rejects values below the field range | the same at any solved threshold below 500 m2, in case A **and** in case B, with every lower solved threshold also at least 10 % worse |

- Read each on the main score. Give the second score's answer beside it.
- If no threshold below 500 m2 solves in a case, **R-3 is untested, not failed and not passed.** If Part A shows that the failures are real (no steady landscape can exist), say so separately; that is a different result from a bad fit.
- Report, with no reading: best value ÷ 1,500 for each case.
- Case A already meets R-1 and R-2 from Addendum 46. The new information is R-3 and all of case B.

**What each outcome allows the paper to say**

- **All three hold:** given only topography, creep properties and channel steepness, the model recovers the channel-initiation threshold measured in the field.
- **R-1 and R-2 hold, R-3 fails:** the topography sets an upper limit that agrees with the field, but does not rule out channels starting higher up.
- **R-1 and R-2 hold, R-3 untested:** the same sentence, plus "values below 500 m2 could not be tested".
- **R-1 fails in case B:** the match depends on which steepness is used. Do not claim an independent recovery.
- **Only the second score passes:** report both. The paper may describe it, but not as the main result.

**No outcome shows that a threshold beats competition.** The model assumes a boundary and finds its best position.

**Planner's expectations:** case A stays as it is. R-3 is uncertain: the curve is nearly flat down to 650 m2, so the rise below 500 may be under 10 %. Case B is the real risk: lower steepness makes the whole surface too low, and higher thresholds make up for that, so its best value may move up on the main score. The second score should move less.

## 6. The figure (one)

**Does the topography recover the field threshold?** `a35_pubstyle.py`, PNAS one-column width, two stacked panels with one shared log axis, area x slope^2 threshold (m2), 170 to 9,000.

- **Top:** misfit ÷ lowest misfit for case A and case B, each with its best value and interval. Mark failed thresholds on the axis, labeled "no solution".
- **Bottom:** the 63 field heads from M&D (1989), Table 1, as dots, with the median and middle half. Take them from the paper; check n = 63, median 1,500, range 590 to 3,481.
- Shade 500 to 4,000 m2 in both panels.
- The second score goes in a small supplementary copy of the top panel, not in this figure.

Label the cases "steepness from all channels" and "steepness from large channels only", if section 1 confirms that this is what they are. Title is a question; caption "What it shows" only, short. No em dashes. American spelling. Do not write "AD" or "split". Render it and look at it.

## 7. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_recover_field_threshold.md`, short:

1. Summary, at most 6 lines, with R-1 to R-3.
2. The figure.
3. One table: every threshold in both cases, with solve status and the quantities in 3.3.
4. Why the low thresholds failed in Addendum 46 (Part A), and what fixed them, if anything did.
5. Readings and expectations, held or not.
6. Where it is weak. Include: not blind; both steepness values come from the lidar being fitted; flow paths come from the lidar, so the model finds how far up existing hollows channels begin, not where hollows are; the site is not in steady state; M&D measured slope in the field while the model uses 12 m blocks; linear creep does not give this match.
7. Appendix: every choice made, run ids, cost.

Observations apart from interpretation. Simple words first.

Save this directive as `reports/directives/2026-12-31_v2_addendum_47_ttv_recover_field_threshold.md`.

**Stop.** Do not fit K, D or S_c, do not add cases, do not read Steve's heads, and do not edit the paper.
