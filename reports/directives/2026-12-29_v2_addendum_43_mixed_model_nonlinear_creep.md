# [2026-12-29 10:00 PST] Addendum 43: does the mixed model fail under either creep law?

Addendum 42 ran the mixed model with nonlinear creep at Tennessee Valley. Its channel steepness barely changes with grid spacing, which looks like convergence. The planner's reading is that it is not: the channels are held at the critical slope, and the soil that incision cannot remove creeps down the channel instead. This addendum tests that reading, repeats the run at the two other sites, and finds where this model starts its channels. One stop, at the end. Readings are in section 6. Section 0.3 lists what was already seen when they were written.

**This directive replaces pastes a42-2 and its follow-up.** If you find either, do not run it.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) compares two ways of combining channel incision and hillslope creep on a grid:

- **Mixed model (AD):** stream-power incision and creep act in every cell.
- **Split model:** stream power on channel cells, creep on all others. A field threshold, area x slope squared, decides which is which.

Creep is either **linear** (flux = D S) or **nonlinear** (flux = D S / (1 - (S/S_c)^2), Roering et al. 1999), which cannot hold a slope above S_c.

The paper argues that a boundary between channels and hillslopes is required. Until now the mixed model was run almost only with linear creep. A reviewer can say that its failure comes from the creep law and not from the mixing. This addendum answers that.

### 0.2 The idea being tested

At steady state, the soil reaching a channel from its hillslopes is fixed by mass balance, whatever creep law carries it. In the mixed model that soil enters a channel one cell wide, so the load per unit of channel area grows as 1/dx.

- **Linear creep:** the channel steepens until incision removes the load. Steepness grows without limit on finer grids.
- **Nonlinear creep:** the channel steepens until it nears S_c. Incision then cannot grow, and the rest of the load moves along the channel by creep. Steepness levels off near S_c / (k_s A^-m), but the share removed by incision keeps falling.

### 0.3 What is already known (seen before the readings were written)

Tennessee Valley (TTV), field values:

| Grid (m) | Steepness / expected, linear | Steepness / expected, nonlinear | Share of U x area removed by incision, nonlinear | Relief, nonlinear; lidar (m) |
| --- | --- | --- | --- | --- |
| 8 | 4.55 | 2.44 | 0.41 | 744; 271 |
| 4 | 7.37 | 2.45 | 0.28 | 751; 272 |
| 2 | 12.3 | 2.60 | 0.19 | 764; 273 |
| 1 | 19.9 | not seen | not seen | not seen |

So the 1 m nonlinear run is the only new test of grid dependence at TTV. Nothing has been seen for the mixed model with nonlinear creep at the Allegheny Plateau (AP) or Gabilan Mesa (GM), or for its channel heads anywhere.

Addendum 38 values at AP and GM (1 m): linear mixed relief 6,277 m against 116 m (AP) and 2,215 m against 124 m (GM); hillslope gradient 10.8 and 5.0 times the lidar's.

### 0.4 What is settled (do not reopen)

- **TTV:** U 65 m/Myr, K0 1.338e-5, m 0.33, n 1, D 0.004643 m2/yr, S_c 0.50, k_s 4.859; the Addendum 23 domain, outlets and no-flux edges; routing fixed from the lidar on each grid (Addendum 36).
- **AP and GM:** everything in the Addendum 38 report: domains, held cells, U, m, K0, Perron's D, and S_c of 0.288 (AP) and 0.400 (GM). Read K0, m and the domains from the stored configuration, not from this file. Do not use the Addendum 39 test values of S_c or the AP run at D = 0.0033.
- **Head rule:** area x slope squared of at least 876 m2 on 12 m blocks, unsnapped.
- **Addendum 42 wording.** Its summary says "two limits". The planner does not adopt that outcome: the mapped heads may have moved in the Holocene (Montgomery and Dietrich 1992, p. 828), so they are not a steady-state target. Do not repeat it.
- **Barred:** never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`.

### 0.5 Read, in order

1. `reports/v2/20261228T1800PST_ttv_competition_or_threshold.md` (Addendum 42), sections 4 and 7.
2. The Addendum 38 report `reports/v2/20261217T0930PST_ap_gm_field_values.md` and its appendix C (paste a38-4).
3. The Addendum 37 report `reports/v2/20261214T2215PST_ttv_hergarten_nonlinear.md` (solver, continuation).
4. The Addendum 35 report `reports/v2/20261210T1100PST_ttv_slope_area_heads_map.md`, the part on Figure B, and the paste a40-3 report `reports/v2/20261228T1035PST_ttv_divide_to_head.md`.
5. This file.

### 0.6 Where things are (under `$GROUP_HOME/lemcvt_results/`)

| What | Path |
| --- | --- |
| Mixed model, nonlinear creep, TTV, 8, 4, 2 m (1 m when done) | `20261228T231908Z_a42_ttv_competition/solve/` |
| Mixed model, linear creep, TTV, 1 to 8 m | `20261211T181538Z_a36_ttv_published_AD_fixes/fit/dx<d>_plain.npy` |
| AP and GM surfaces, domains, parameters | `20261217T165125Z_a38_ap_gm/` |
| TTV split models on their own networks | `20261208T203543Z_a34c_ttv_K_D_scorecard/du71/` |
| Figure B inputs | `20261210T183455Z_a35_ttv_slope_area_heads_map/` |

Scripts to reuse by import (`reports/v2/scripts/`): `a42_common.py`, `a42_solve.py`, `a37_common.py`, `a36_common.py` (steepness), `a38_parta.py`, `a38_measure.py`, `a40c_measure.py`, `a35_pubstyle.py`.

### 0.7 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; no submission over 300 core-hours; time limits at most 2 x a printed estimate; nothing heavy on login nodes. Read `/etc/agents/AGENTS.md` and its Slurm, storage and policy files first.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds, `working-with-steve.md`, `cry_for_help.txt` or the geology map.
- Code `reports/v2/scripts/a43_*.py`; figures `reports/v2/figures/a43/`; run directory `*_a43_mixed_nonlinear/`. Do not change any earlier addendum's files or figures. No package change.
- **Before starting:** confirm `v2.3-tiles` against `origin`; the Addendum 42 report must be committed. Where this file and the repo disagree, the repo wins: report and stop.
- Commit and push on `v2.3-tiles`. Never merge or tag.

### 0.8 The Addendum 42 job at 1 m

Job 57352463 (TTV, nonlinear creep, 1 m) was running when Addendum 42 was reported. Check it with `sacct` first. It is the one job allowed to be running when you start. **Do not cancel it.**

- Finished and accepted at S_c 0.50: use it.
- Still running: do Parts B and C, then check again. If it is still running at the end, report without it and mark the 1 m readings PENDING.
- Failed or stopped at its cost guard: report the lowest S_c accepted, mark the 1 m readings UNREADABLE, and do not resubmit.

### 0.9 How Steve wants results reported

Simple first. Plain names ("mixed model, nonlinear creep", "real landscape"); codes only in appendices. Figure titles are questions; captions "What it shows" only, short. `a35_pubstyle.py`. Render and look at every figure. Observations separate from interpretation. No em dashes. American spelling.

## 1. Measures (the same at every site)

**1. Incision share.** Sum of K0 A^m S dx^2 over the free cells, divided by U x (area of the free cells). Must reproduce 0.41, 0.28 and 0.19 at TTV to 0.01. If not, stop and report.

**2. Mass closure.** Incision plus creep into the held cells must equal U x area to 1e-6 relative. Report it for every surface.

**3. Creep export along channels, E.** For each free cell with a D8 area of at least 10^4 m2:

E = 1 - (sum of K0 A^m S dx^2 over the cell and all cells upstream of it) / (U A)

This is the share of everything eroded upstream that leaves that cell's catchment by creep. It needs no flux across faces, and it also works at GM, where the trunk stream is held. Report the median and middle half over these cells. A model's divides can differ from the lidar's, so soil can cross a catchment edge and E can fall below 0 or above 1. Report the share of cells where it does.

**4. Channels at the slope limit.** Share of cells with area of at least 10^4 m2 whose slope is over 0.95 S_c (nonlinear creep only).

**5. Slope-limit prediction.** The median of S_c / (k_s A^-m) over the same cells, with k_s = U/K0. This is the steepness ratio if every channel cell sat at S_c. **Compute and print it for each site and grid before reading any steepness at AP and GM.**

**6. Relief, hillslope gradient and channel steepness,** as Addendum 42 Table 7: relief in the study area and gradient divided by the same grid's lidar, steepness divided by the expected value. Give the lidar's own steepness ratio beside them. Leave held cells out.

**A caution on the split models.** Report E only for the mixed model. In a split model creep along a channel is zero by construction, because soil is taken away as soon as it enters the channel. Say this once in the report. Do not present it as a result, and do not compare incision shares between the mixed and split models.

## 2. Part A: Tennessee Valley, stored surfaces

Measures 1 to 6 for the mixed model with linear and with nonlinear creep at 8, 4, 2 and 1 m. No new solve.

## 3. Part B: Allegheny Plateau and Gabilan Mesa

1. **Grids.** Build the 8 and 4 m grids from the 1 m domain the way Addendum 36 did at TTV: area and routing from the lidar on each grid, held cells carried over. Show one map per site of the held cells on the 4 m grid and check it by eye.
2. **Linear creep:** steady solves at 8 and 4 m. The stored 1 m surface is the third grid.
3. **Solver check,** once per site at 8 m: S_c = 1e12 must reproduce the linear surface to 1e-8 relative.
4. **Nonlinear creep:** 8 m, then 4 m, at the site's S_c. Continuation from 1.5 x the largest gradient of the linear surface, at least 12 geometric steps, halving a failed step up to 4 times, Addendum 32 acceptance rule. Then 2 m (linear and nonlinear) if the printed estimate for it is under 5 core-hours per site.
5. **If S_c cannot be reached,** stop that grid and report the lowest accepted S_c. Do not change K0, D or U, and do not use a fallback value.
6. Measures 1 to 6 for each surface. Beside them, the stored Addendum 38 values for both split models at 1 m, labeled as 1 m.

## 4. Part C: where does the mixed model with nonlinear creep start its channels? (TTV only)

1. Apply the head rule to each stored surface (8, 4, 2 m, and 1 m if done), exactly as `a40c_measure.py` did for the linear mixed model on the coarser grids. First reproduce that model's stored medians (34, 34, 24, 24 m at 1, 2, 4, 8 m).
2. Report for each: number of heads, median area, median slope, median distance from the divide with middle halves, and F at 50 m.
3. Put them beside the stored rows:

| Surface (1 m) | Heads | Median area (m2) | Median slope | Median distance (m) | F at 50 m |
| --- | --- | --- | --- | --- | --- |
| Real landscape | 98 | 5,112 | 0.46 | 147 | 0.40 |
| Nonlinear split | 45 | 5,616 | 0.43 | 128 | 0.23 |
| Linear split | 436 | 1,296 | 0.99 | 65 | 0.21 |
| Mixed, linear creep | 320 | 720 | 1.27 | 34 | 0.11 |

4. Say where the new median falls in the Figure B density of field heads: inside 50 %, 75 %, 95 %, or outside.

## 5. Figures

1. **"Does nonlinear creep make the mixed model independent of the grid?"** TTV, two panels against grid spacing, linear and nonlinear creep: (a) channel steepness divided by expected, with the slope-limit prediction as a thin line; (b) median E with middle halves.
2. **"Does the mixed model fail at all three sites under both creep laws?"** Three small panels (relief, hillslope gradient, channel steepness, each divided by the lidar or expected value, log axis), one row per site. Mixed model with linear and nonlinear creep on the same grid (4 m), and the two split models (1 m, stored). State the grids in the caption.
3. **"Where do the models start their channels?"** Figure B redrawn as a new file, with two additions: the mixed model with nonlinear creep on its finest grid, and the line area x slope squared = 876 m2. Say in the caption that the line was calibrated to the mapped heads, so heads found by the rule fall near it by construction.

## 6. Readings (written now)

- **G-1 (TTV, 1 m), incision keeps losing.** The incision share at 1 m is at most 0.15 (0.19 at 2 m).
- **G-2 (TTV, 1 m), steepness stays level.** Steepness at 1 m is within 15 % of the 2 m value (2.21 to 2.99).
- **G-3 (AP and GM), the load moves to creep.** With nonlinear creep, median E rises from 8 to 4 m by at least 0.05. Read each site separately.
- **G-4 (AP and GM), the form is wrong.** With nonlinear creep at 4 m, relief is at least 1.5 times the lidar's **and** channel steepness is at least 1.5 times expected. Read each site separately and name which half fails, if one does.
- **G-5 (all sites), the slope limit sets the steepness.** With nonlinear creep at 4 m, steepness is 0.75 to 1.1 times the slope-limit prediction. The TTV steepness was seen before this was written, so only AP and GM test it.
- **H-1 (heads):** no pass or fail. The field heads may have moved in the Holocene.

If S_c was not reached at a site, G-3, G-4 and G-5 are UNREADABLE there.

**What each outcome means (fixed now):**

- **G-1 and G-2 hold:** steady steepness is not convergence. The paper may say that nonlinear creep hides the grid dependence and does not remove it.
- **G-1 fails:** the incision share may be leveling off. Do not make that claim; report the four values.
- **G-2 fails:** steepness does depend on the grid under nonlinear creep at 1 m. Report how, and drop the word "level".
- **G-3 and G-4 hold at both sites:** the paper may say that the mixed model fails at three sites under either creep law.
- **G-4 fails at a site:** the three-site claim is limited to linear creep, and that site is named.
- **G-4 holds but G-3 fails at a site:** the form is wrong there, but the explanation in section 0.2 is not supported there.
- **G-5 fails:** the slope limit is not a full explanation of the steepness. Keep the numbers and drop the explanation for that site.
- **Heads inside the 75 % density:** Figure B does not separate the mixed model from the split model once both use nonlinear creep. The paper must not use channel heads as evidence for the partition. The figure can still show the threshold and the effect of the creep law.
- **Heads outside the 95 % density:** Figure B separates the two at the same creep law.
- **Heads between 75 % and 95 %:** say so and make no claim either way.

**Planner's expectations (report each as held or not):** G-1 and G-2 hold. G-3 holds at both sites. G-4 is likely at AP and uncertain at GM, because the excess with linear creep is smaller there. G-5 is uncertain. The heads fall inside the 75 % density, which would weaken Figure B as evidence for the partition.

## 7. Caveats to state in the report

- The nonlinear law is used here inside channels, where it was never meant to apply. That is the mixed model's own assumption, and the point of the test.
- S_c at TTV is the lowest value with a steady solution, not a field measurement. At AP and GM it comes from the E*-R* method and lies close to the lidar's median gradient. The steepness plateau scales with S_c.
- At AP, Perron's D is three times the value from hilltop curvature.
- All surfaces are steady states, and routing is fixed from the lidar.
- AP and GM are compared at 8 and 4 m, while the split models there are stored at 1 m.

## 8. Cost

Part A and Part C are post-processing, under 1 core-hour. Part B at 8 and 4 m should be under 2 core-hours, judging by TTV (0.02 and 0.21); 2 m took 2.2 at TTV. Print an estimate after each site's 8 m run. **Guard: stop and report at 20 core-hours, not counting job 57352463.**

## 9. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_mixed_model_nonlinear_creep.md`:

1. Plain summary, at most 8 lines: does the mixed model fail under either creep law, then G-1 to G-5 and where the heads fall.
2. State check, the 1 m job's status, and the reproduction checks of sections 1 and 4.
3. Part A with Figure 1.
4. Part B with Figure 2 and one table per site.
5. Part C with Figure 3.
6. Readings and expectations, held or not.
7. Where it is weak.
8. Appendices: formulas as implemented, run ids, cost by `sacct`, every choice made.

Save this directive as `reports/directives/2026-12-29_v2_addendum_43_mixed_model_nonlinear_creep.md`.

**Stop.** Do not tune K, D, U or S_c, do not edit the paper's figures or text, and do not merge or tag.
