# [2026-12-02 09:20 PST] Addendum 27: Tennessee Valley, the independent channel-head test, with four checks left from Addendum 26

This addendum follows Addendum 26 and its report `reports/v2/20261202T0930PST_ttv_nonlinear_and_AD_spacing.md`. Continue on branch `v2.3-tiles`. One stop, at the end. Readings are written in §7, before any result.

**Scope, in one sentence:** Tennessee Valley (TTV) only, on the Addendum 23 domain, scored inside the M&D study area, every model on the 1 m lidar. Part A is four short checks left open by Addendum 26. Part B is the channel-head test: each model chooses where its channels start, and those points are compared, hollow by hollow, with the 64 field-mapped heads.

## 0. Orientation (you are a new agent instance)

### 0.1 The project in five lines

The paper (Dobbs & Hilley) compares two ways of combining channel incision and hillslope creep on a grid:
- the **AD model**: co-located advection–diffusion, where stream-power incision and linear diffusion act in every cell;
- the **split model**: threshold-partitioned, with stream power where a channel rule holds and diffusion elsewhere.

TTV is the test site because Montgomery & Dietrich (1989, 1992; "M&D") mapped its channel heads in the field. Steve picked 64 of those heads on M&D's map registered to the 2019 lidar. Those picks are the independent truth this addendum tests against.

### 0.2 What is settled (do not reopen)

- **Domain and fits (Addendum 23).** One domain: the basins above the four points where flow leaves the M&D polygon with A ≥ 10⁴ m². The four outlets are held; every other edge is a no-flux divide. Misfit is the mean squared elevation error inside the polygon.
  - AD fitted: K = 8.58 × K₀, D = 0.00091 m²/yr, misfit 611.6 m².
  - Split model with the M&D area × slope² rule (876 m²): K = 0.89 × K₀, D = 0.0198, misfit 416.0.
- **Head finding (Addenda 23–24).** No head finder on the lidar locates individual heads.
  - Real heads scatter around any single threshold. In M&D Table 1, area × tan²(slope) has a middle half of 1,052 to 2,184 m².
  - The 12 m method starts channels a median 27 to 36 m below the mapped heads, because its threshold was calibrated on a neighbourhood maximum and applied along the flow path.
  - Routing and registration are not the cause (picks sit a median 9 m from the 12 m flow lines; 2 of 64 are in the wrong hollow).
  - The Addendum 23 report calls its pick statistic "the 3 × 3 block"; the code used the pick's cell and its four edge neighbours. Do not repeat the error.
- **Diffusivity (Addenda 25–26).**
  - The field D is 0.0025 m²/yr (Heimsath et al. 1999; 0.0032 with measured densities).
  - Linear hillslopes cannot use it.
  - With flux-form nonlinear hillslopes (Roering et al. 1999; package change N15), the split model at the field D and the measured K₀ misfits 550.6 m² at S_c = 0.561. That S_c is the lowest with a steady solution, and only S_c was fitted.
- **Grid spacing (Addendum 26).** AD's fitted K falls from 8.58 × K₀ at 1 m to 2.26 × at 8 m, as its channel-cell load falls as 1/Δx. The split model's K stays at 0.78–0.89 × K₀.
- **Barred.** Never use the channel layer auto-traced from the scanned M&D map (`md1989_fig3.gpkg`, layer `channels`, and its `channel_heads` layer) in any calculation or figure. It mixes contours with channels. The `study_area` polygon is fine.

### 0.3 Read, in order

1. The Addendum 26, 25, 24 and 23 reports (`reports/v2/`), all of each; then the Addendum 21 report, sections 1–3 (the 12 m statistic and the 876 m² rule).
2. Their directives in `reports/directives/`.
3. Scripts:
   - `reports/v2/scripts/a23_{common,fit,measures}.py`, `a24_{common,parta}.py`, `a25_{common,measures}.py`, `a26_{common,nonlinear,grids,fit_grid}.py`;
   - `src/lemcvt/models/common.py` (`extract_grid_data`, N14);
   - `src/lemcvt/models/nonlinear_newton.py` (N11, N15);
   - `src/lemcvt/optimize/v2.py` (`PartitionedProfiler`).
4. `docs/numerics_changes.md` (N14, N15).
5. This file.

### 0.4 Where things are

| what | path |
| --- | --- |
| Addendum 23 run (domain, polygon, outlets, crest pixels, 876 m² network and its 137 12 m head cells, AD and split fits and surfaces) | `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/` |
| Addendum 24 run (per-pick hollow profiles, smoothed 1 m paths, the viewer build) | `$GROUP_HOME/lemcvt_results/20261130T224654Z_a24_ttv_head_finder_diagnostics/` |
| Addendum 25 run (field-value runs, crest and steepness measures) | `$GROUP_HOME/lemcvt_results/20261201T175636Z_a25_ttv_independent_D/` |
| Addendum 26 run (nonlinear surfaces A1–A3, every evaluation's surface; 2, 4, 8 m grids and fits) | `$GROUP_HOME/lemcvt_results/20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing/` |
| Addendum 21 run (full-site 12 m statistics) | `$GROUP_HOME/lemcvt_results/20261123T184712Z_a21_ttv_channel_head_test/` |
| TTV full-site 1 m grids (filled, flow direction, area; EPSG:6339) | `$GROUP_HOME/lemcvt_results/20261118T160326Z_a15_stage_b/grid_TTV/` |
| M&D Table 1 (63 heads: tan θ, source area, source-basin length) | `$GROUP_HOME/lemcvt_results/20261118T185206Z_a16_tile_finish/md_georef/md1989_table1.csv` |
| Steve's 64 picks (check the sha256 in code: ac87de3d…e702b6) | `data/ttv/ttv_heads_manual_steve_20261119.csv` |
| The interactive viewer of Addendum 24 | `reports/v2/viewer/a24_ttv_heads.html` (+ `a24_core.js`, `a24_page.js`) |

### 0.5 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs.
- No submission over 300 core-hours; time limits at most 2 × a printed estimate.
- No heavy work on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters or point clouds.
- Read `/etc/agents/AGENTS.md` and its Slurm, storage and policy topic files first.
- **Code:**
  - new code in `reports/v2/scripts/a27_*.py`, figures in `reports/v2/figures/a27/`;
  - no package change is expected. If one is needed: tests, the full suite on `serc`, the Addendum 18 regression gate, and an entry in `docs/numerics_changes.md`.
- **Before starting:**
  - confirm `v2.3-tiles` against `origin`;
  - confirm no job is running;
  - run the tests on `serc` (the node-dependent Addendum 7 failure is known; report it, do not fix it).

  Where this addendum and the repo disagree, the repo wins: report and stop.

### 0.6 How Steve wants results reported

Steve reads every report and figure himself.

- **Names and wording.** Plain names throughout ("AD model", "split model", "mapped heads (Steve's picks)"); internal codes only in appendix tables.
- **Figure titles** are questions.
- **Captions** in two parts: "How to read" and "What it shows".
- **Numbers** go in captions and tables, not on plots.
- **Axes** are linear unless a log axis is stated.
- **"Better" direction.** Show which way is better.
- **Maps** on the 1 m hillshade with roads, a scale bar and a north arrow.
- **Rendering.** Render and look at every figure before it goes in, fix any overlap, and say that you did.
- **Report** observations separately from interpretation.
- **Uncertainty.** Say plainly where the evidence is weak.

## 1. Why this addendum exists

The central test of TTV, and the one Steve cares most about, is whether each model starts its channels where the field heads are. So far that has not been tested independently:
- the split model's channels have always been copied from the real topography (the 876 m² cells of the lidar's 12 m statistic);
- the 823 m² free-threshold result of Addendum 23 is the elevations and the picks agreeing on the same 12 m statistic, not a test of where the model puts heads.

Part B makes each model's channel heads its own prediction and compares them with the picks directly. No head finder is needed on the lidar, because the picks are the field truth.

Part A closes four checks Addendum 26 left open. They are short and do not change Part B.

## 2. Part A: four checks left from Addendum 26

### A1. Does K stay at K₀ with nonlinear hillslopes?

- **The gap:** Addendum 26 run A4 was stopped by the solver.
- **Repeat it with continuation in K:**
  - at S_c = 0.561 and 0.724 (U = 65, D = 0.0025);
  - step K/K₀ by 5 % from 1.0 down to 0.70 and up to 1.40;
  - start each step from the previous converged surface;
  - halve the step after any non-converged evaluation, at most twice.
- **Report:** misfit against K/K₀ and the best K/K₀ by a parabola through the three best converged points.

### A2. Is the S_c floor robust?

- **Rerun** the evaluations that did not converge, from the nearest higher converged surface with S_c steps of 2 %:
  - A1: 0.665 and 0.611;
  - A2: 0.665, 0.611 and 0.561;
  - A3: 0.665 and 0.611.
- **Report** the lowest S_c with a steady solution and its misfit, under interior clip rules of 0.5 %, 1 % and 2 %.

### A3. Is the crest match a window effect?

- **Re-measure** crest curvature on the lidar and on the A1–A3 best surfaces in two ways:
  - Heimsath et al.'s 5 m Laplacian (Addendum 25 method b);
  - each surface's own crest set (Addendum 25 E item 7).
- **Also measure** the linear split model at the field D with U = 35 (the Addendum 25 surface that matched the lidar's crests), in the same two ways. This tests whether its match depended on the 11 m window.

### A4. Split D against spacing, normalised

Re-state Addendum 26 G-2 against each grid's own relief D and crest D. Compute both on that grid's block-mean lidar with the Addendum 23 methods (crest pixels from that grid's own hilltop rule, traced to the mapped-head network). Report split D ÷ relief D and AD D ÷ crest D at 1, 2, 4 and 8 m.

**Cost of Part A:** expected at most 30 core-hours (A1 and A2 are nonlinear evaluations at about 15 minutes each on 2 CPUs). Print the estimate first.

## 3. Part B, step 1: which grid scale reproduces M&D's own head measurements?

12 m was chosen in Addendum 21 because the median 12 m area at the picks (7,200 m²) matched M&D's 7,400 m². That is one statistic, not a test of the scale. This step chooses the scale on the whole distribution.

**Grids.** Block-mean the full-site 1 m lidar to 3, 4, 6, 8, 10, 12, 16, 20 and 24 m. Fill each and route D8 over the full site.

**At each pick, on each grid, M&D's measurement as closely as the grid allows:**
- **Head cell.** The cell on the grid's flow line nearest the pick: the cell with the largest area within one cell of the pick's cell.
- **Area A.** The D8 area of that cell.
- **Slope S.** The slope of the unchanneled valley immediately above the head:
  - start from the head cell;
  - walk upslope along the largest-area donor for the first step reaching at least 10 m of path;
  - S is the elevation difference over the path length.

  As a sensitivity, use 20 m.

**Compare with M&D Table 1** (their area and Brunton tan θ at 63 heads):
1. the median area ÷ Table 1's (7,400 m²);
2. the interquartile ratio of area (75th ÷ 25th) ÷ Table 1's;
3. the exponent b of log A = log a − b log S (ordinary least squares on log A, 2,000-draw bootstrap over picks) against M&D eq. 10's b = 1.65;
4. the median A·S² against Table 1's A·tan²θ median (1,500 m²).

**Scale rule, written now.**
- Score each scale as |log₁₀(median ratio)| + |log₁₀(interquartile ratio ÷ Table 1's)| + |b − 1.65| / 1.65.
- The chosen scale is the one with the lowest score.
- Report every scale's score and the four items. Report whether 12 m is within 10 % of the best score.

Steve's picks are not M&D's 63 heads, and the lidar is not a Brunton compass. State that this is a calibration of our measurement to theirs, not an identity.

**From this step:**
- the chosen scale b*;
- the head statistic C* = the median A·S² at the picks at b*;
- this measurement (b*, head cell, 10 m slope), called **the M&D-style measurement** below.

## 4. Part B, step 2: where does each model start its channels?

### 4.1 The hollow axes

For each of the 64 picks, the hollow axis is a line of 1 m cells:
- the 1 m D8 path through the pick on the lidar smoothed with σ = 6 m (Addendum 24's path);
- extended upslope from the pick to the divide by the largest-area donor on that smoothed surface;
- extended downslope 300 m.

The same axis is used for every model, so every model is read along the same line on the ground. Report the axis length above the pick: the pick's source-basin length L, to compare with M&D Table 1's L (median 120 m).

### 4.2 Each model's channel start along an axis

Walk each axis from the divide downslope. A model's **channel start** is the first axis cell where the model's channel condition holds and keeps holding for the next 5 m of axis.

| model | surface | channel condition |
| --- | --- | --- |
| **AD model, fitted** (primary AD) | Addendum 23 AD surface | incision carries at least half the lowering: K A^m S ≥ 0.5 U, with A the model's own routing area (the lidar 1 m D8, as the model was solved) and S the downslope gradient of the AD surface along its D8. Sensitivities: 0.25 U and 0.75 U |
| AD model at 2, 4 and 8 m | Addendum 26 Part B AD surfaces, read along the axis resampled to that grid | the same, with that grid's K, A and S |
| **Split model, self-consistent** (primary split) | built in §4.3 | the cell is in its own channel mask |
| Split model, as fitted (reference only) | Addendum 23 split surface | the cell is in the 876 m² mask (copied from the lidar; not a prediction) |
| Nonlinear split model, one pass | §4.3 applied once to the Addendum 26 A1 surface | the cell is in the mask derived from that surface |
| Real landscape, 12 m method (reference only) | Addendum 24 base case | the Addendum 24 crossing at 876 m² |

**Record per axis:**
- the signed distance from the pick to the channel start (positive = upslope of the pick, the channel starts too high);
- "starts at the divide" if the condition holds at the first axis cell;
- "no channel" if it never holds within 300 m below the pick.

### 4.3 The self-consistent split model

Make the split model's channels come from its own surface:

1. Start from the Addendum 23 fitted split surface.
2. On the model surface: block-mean to b*, fill, route D8, compute A·S² with the M&D-style slope rule of §3, take the upstream maximum, and mark a head where it first reaches C*. This is the Addendum 21 head rule, applied to the model's surface at the chosen scale.
3. Seed each head cell's largest-area 1 m cell (on the lidar 1 m D8 the model is solved on), take everything downstream, and that is the new channel mask.
4. Re-fit K and D on the new mask (closed form, as Addendum 25 E item 2) and solve.
5. Repeat from step 2.

**Stop** when fewer than 0.5 % of mask cells change between iterations, or after 20 iterations.

**Report:**
- the number of iterations;
- the mask size, K ÷ K₀, D and the misfit at each iteration;
- whether it converged, cycled (name the cycle length) or drifted.

If it cycles, use the iteration with the lowest misfit within the last cycle and say so. If it drifts towards no channels or channels everywhere, stop, report, and use no self-consistent result in §5.

The **nonlinear one pass** applies steps 2 and 3 once to the Addendum 26 A1 surface (S_c = 0.561), with no refit. It is a sensitivity, because each nonlinear solve costs about 15 minutes.

## 5. Part B, step 3: the comparisons

**5.1 Signed distance along the hollow.** For each model of §4.2, over the 64 axes:
- the median, interquartile range and mean of the signed distance;
- the share within 25 m and within 50 m;
- the sign test (upslope against downslope);
- the counts of "starts at the divide" and "no channel".

Beside them, the M&D Table 1 ideal of Addendum 24: median |offset| 21.7 m, 0.57 within 25 m, 0.92 within 50 m.

**5.2 Area × slope² at each model's channel starts.** At each model's channel start on each axis, compute A·S² **on the lidar** with the M&D-style measurement. Compute the same at the 64 picks. Report for each set:
- the median and interquartile range;
- the median ÷ the picks' median;
- the two-sample Kolmogorov–Smirnov distance to the picks' distribution, with its p-value (n = 64 each; descriptive);
- the share inside M&D's (1992) range of 500 to 4,000 m².

This is the "if the model starts its channel here, what would M&D have measured at that spot?" comparison.

**5.3 Source-basin length.** The along-axis distance from the divide to each model's channel start, against the picks' L and M&D Table 1's L (median 120 m, middle half 100–170 m). This is a field quantity of M&D's that needs no area or slope.

**5.4 The viewer.** Add one layer per model to the Addendum 24 viewer:
- each model's channel start on each axis (one marker shape per model);
- the hollow axes as a thin line.

Keep it self-contained, 12 MB or less, with the built-in check still passing. Rebuild it as `reports/v2/viewer/a27_ttv_heads.html`. Test it in the Addendum 24 Playwright container, as before.

**Cost of Part B:** expected at most 30 core-hours. The grids of §3 and the self-consistent iterations (closed-form fits and 12 m-scale statistics) are cheap. The nonlinear one pass is one statistic step, no solve. Print the estimate first.

## 6. Figures (rules of §0.6)

1. **Which grid scale reproduces M&D's head measurements?** The score against block size, and beside it the four items against block size, with Table 1's values marked.
2. **Area against slope at the heads:** log A against log S at b* for the picks, M&D Table 1 and M&D eq. 10. Log axes, stated.
3. **Does the split model's own channel network settle?** Mask size, misfit and K ÷ K₀ against iteration.
4. **How far up or down its hollow does each model start its channel?** One strip or box per model of signed distance, the ±25 m band shaded, the Table 1 ideal's spread drawn beside, the "starts at the divide" and "no channel" counts in the caption.
5. **The main figure: what would M&D have measured where each model starts its channels?** Histograms of A·S² (log x, stated):
   - the picks, as an outline;
   - M&D Table 1, as a second outline;
   - one filled histogram per model, in panels sharing the x axis;
   - the 500–4,000 m² band shaded.
6. **Source-basin length per model** against the picks' and Table 1's.
7. **A map:** three 400 m × 400 m windows on the 1 m hillshade showing the picks, the axes and each model's channel start.
8. **Part A:** misfit against K/K₀ (A1); the S_c floor under three clip rules (A2); crest curvature by three methods (A3); D ratios against spacing (A4). One figure each, or one four-panel figure.

## 7. Readings (written now)

**C-K, K with nonlinear hillslopes.** Holds if the best K/K₀ at S_c = 0.561 is within 0.8–1.25.

**C-W, the crest match is a window effect.** Holds if the A1 surface's crest curvature by Heimsath's 5 m method or on its own crest set is at least 1.5 × its 11 m reading at the lidar's crest pixels.

**S-1, the chosen scale.** Report b*, its score and whether 12 m is within 10 % of it. No pass or fail.

**H-1, a model starts its channels where the field does.** Holds for a model if, over the 64 axes:
- its median |signed distance| is at most 1.5 × the Table 1 ideal (33 m);
- its share within 50 m is at least 0.6;
- fewer than 10 of the 64 axes are "starts at the divide" or "no channel".

**H-2, the split model places heads better than the AD model.** Holds if the self-consistent split model's median |signed distance| is smaller than the fitted AD model's, **and** its A·S² median (§5.2) is closer to the picks' on the log scale.

**H-3, the A·S² distributions.** For each model, report whether its §5.2 median is within 0.67–1.5 × the picks'. Descriptive; no single verdict.

**Planner's expectations, written now:**
- **Scale:** b* lies between 8 and 16 m.
- **AD:** starts its channels upslope of the picks (positive median), in many hollows near the divide. Its A·S² at the starts sits well below the picks'. At coarser spacings its channel starts move downslope.
- **The self-consistent split model:**
  - converges or settles into a short cycle;
  - starts channels within tens of metres of the picks, with a small downslope bias;
  - its A·S² distribution overlaps the picks'.
- **H-2** holds.

Report each as held or not.

## 8. Report and STOP

One report, `reports/v2/<YYYYMMDDTHHMM>PST_ttv_head_test.md`, figures in `reports/v2/figures/a27/`, the viewer in `reports/v2/viewer/`. Outline:

1. Plain-language summary (at most 10 lines), starting with H-1 for each model and H-2.
2. The state check and anything in the repo that differed from this addendum.
3. Part A: C-K, the S_c floor, C-W, the normalised spacing ratios.
4. The grid scale (S-1) and the M&D-style measurement.
5. The self-consistent split model: convergence.
6. Channel starts: signed distance, A·S² histograms, source-basin length; H-1 to H-3.
7. The viewer: how to open it, the built-in check, the screenshots.
8. The planner's expectations, held or not.
9. What the evidence supports and where it is weak (observation separated from interpretation).
10. Decisions needed.
11. Appendices:
    - rules and verdicts;
    - the per-pick table: axis length, each model's signed distance, A·S² at each start;
    - run ids;
    - Slurm accounting;
    - every choice made in applying this directive.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
