# [2026-12-02 17:00 PST] Addendum 28: Tennessee Valley, the colluvial-hollow bracket test, with a self-consistent nonlinear split model and a second AD channel rule

This addendum follows Addendum 27 and its report `reports/v2/20261202T1315PST_ttv_head_test.md`. Continue on branch `v2.3-tiles`. One stop, at the end. Readings are written in §8, before any result.

**Scope, in one sentence:** Tennessee Valley (TTV) only, on the Addendum 23 domain, every model on the 1 m lidar. Each model chooses where its channels start, and those starts are scored hollow by hollow against a field bracket: Steve's mapped channel head above, and the downslope end of M&D's mapped colluvial deposit below.

## 0. Orientation (you are a new agent instance)

### 0.1 The project in five lines

The paper (Dobbs & Hilley) compares two ways of combining channel incision and hillslope creep on a grid:
- the **AD model**: co-located advection–diffusion, where stream-power incision and linear diffusion act in every cell;
- the **split model**: threshold-partitioned, with stream power where a channel rule holds and diffusion elsewhere.

TTV is the test site because Montgomery & Dietrich (1989, 1992; "M&D") mapped its channel heads and colluvial deposits in the field. Steve picked the heads, and has now traced the colluvial deposits, on M&D's Fig. 3 registered to the 2019 lidar. Those are the independent field data this addendum tests against.

### 0.2 What is settled (do not reopen)

- **Domain and fits (Addendum 23).** One domain: the basins above the four points where flow leaves the M&D polygon with A ≥ 10⁴ m². The four outlets are held; every other edge is a no-flux divide. Misfit is the mean squared elevation error inside the polygon.
  - AD fitted: K = 8.58 × K₀, D = 0.00091 m²/yr, misfit 611.6 m².
  - Split model with the M&D area × slope² rule (876 m²): K = 0.89 × K₀, D = 0.0198, misfit 416.0.
  - U = 65 m/Myr, K₀ = U / k_s with k_s = 4.859 (K₀ = 1.338 × 10⁻⁵), m = 0.33.
- **Diffusivity (Addenda 25–27).**
  - The field D is 0.0025 m²/yr (Heimsath et al. 1999). Linear hillslopes cannot use it in either model.
  - The split model with flux-form nonlinear hillslopes (Roering et al. 1999; package changes N11, N15) fits at the field D and K = K₀ with only S_c fitted: misfit 550.6 m² at S_c = 0.561, the lowest S_c with a steady solution (Addendum 26 A1). With the start that carries the hillslopes along (Addendum 27 Appendix E), K stays at 0.92–1.00 × K₀ (C-K).
  - The lowest steady S_c is 0.55–0.64 depending on the clip rule (Addendum 27 A2).
- **Grid spacing (Addenda 26–27).** AD's fitted K falls from 8.58 × K₀ at 1 m to 2.26 × at 8 m; AD's D is not identified. The split model's K is stable; its D rises with spacing (open, not addressed here).
- **The head measurement (Addendum 27 §3, S-1).** The M&D-style measurement: block-mean the lidar (or a model surface) to b* = 12 m, fill, route D8; head cell = the largest-area cell within one cell of the point; A = its D8 area; S = the slope over the first ≥ 10 m of path up the largest-area donor chain. The head statistic is **C* = 876.3 m²**. Keep C* fixed in this addendum; do not recompute it from the new heads file, so the model rule is identical to Addendum 27's.
- **The Addendum 27 head test.**
  - AD's channel condition (K A^m S ≥ 0.5 U) holds on about 70 % of cells; its channels start at the divide in 55–62 of 64 hollows at every spacing.
  - The linear self-consistent split model (K and D re-fitted each pass) did not settle in 20 iterations (about 15 % of the mask changing each pass) and started its channels a median 107 m below the picks.
  - The lidar read through the same rule starts channels a median 26 m below the picks.
  - The Addendum 27 hollow axes stop short of the divide (median 65 m above the picks). **This addendum does not use those axes** (§3).
- **Barred.** Never use the channel layer auto-traced from the scanned M&D map (`md1989_fig3.gpkg`, layers `channels` and `channel_heads`) in any calculation, figure or viewer. It mixes contours with channels. The `study_area` polygon is fine. Steve's hand-traced hollows (§2) are a different product and are the data of this addendum.

### 0.3 Read, in order

1. The Addendum 27 report, all of it; then the Addendum 26 report, sections 1–4 and Appendix E; then the Addendum 24 report, section 5 (the smoothed 1 m paths).
2. Their directives in `reports/directives/`.
3. Scripts: `reports/v2/scripts/a27_{common,heads,nonlinear,viewer}.py`, `a26_{common,nonlinear}.py`, `a24_{common,parta}.py`, `a23_{common,fit}.py`; `src/lemcvt/models/nonlinear_newton.py` (N11, N15); `src/lemcvt/models/common.py` (N14).
4. `docs/numerics_changes.md` (N14, N15).
5. M&D (1989), pages 1907–1910 and Figs. 1, 3 and 9, if `papers/` holds it (do not commit it). The point that matters: **channel heads sit within colluvial deposits**, and the channels below them run down through the fill; M&D read heads at the downslope end of a deposit as the position before a recent headward advance.
6. This file.

### 0.4 Where things are

| what | path |
| --- | --- |
| Addendum 27 run (axes, self-consistent split iterations and masks, channel starts, viewer build) | `$GROUP_HOME/lemcvt_results/20261202T172144Z_a27_ttv_head_test/` |
| Addendum 26 run (nonlinear surfaces A1–A3; 2, 4, 8 m AD fits) | `$GROUP_HOME/lemcvt_results/20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing/` |
| Addendum 24 run (smoothed 1 m paths and the σ = 6 m surface) | `$GROUP_HOME/lemcvt_results/20261130T224654Z_a24_ttv_head_finder_diagnostics/` |
| Addendum 23 run (domain, polygon, outlets, 876 m² network, AD and split fits and surfaces) | `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/` |
| TTV full-site 1 m grids (EPSG:6339) | `$GROUP_HOME/lemcvt_results/20261118T160326Z_a15_stage_b/grid_TTV/` |
| M&D Table 1 (63 heads) | `$GROUP_HOME/lemcvt_results/20261118T185206Z_a16_tile_finish/md_georef/md1989_table1.csv` |
| The Addendum 27 viewer | `reports/v2/viewer/a27_ttv_heads.html` (+ `a27_page.js`, `a24_core.js`) |
| **New: Steve's heads, version 2** | §2 |
| **New: Steve's colluvial hollows** | §2 |

### 0.5 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs.
- No submission over 300 core-hours; time limits at most 2 × a printed estimate.
- No heavy work on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters or point clouds.
- Read `/etc/agents/AGENTS.md` and its Slurm, storage and policy topic files first.
- **Code:** new code in `reports/v2/scripts/a28_*.py`, figures in `reports/v2/figures/a28/`, viewer `reports/v2/viewer/a28_ttv_hollows.html`. No package change is expected. If one is needed: tests, the full suite on `serc`, the Addendum 18 regression gate, and an entry in `docs/numerics_changes.md`.
- **Before starting:** confirm `v2.3-tiles` against `origin`; confirm no job is running; run the tests on `serc` (the node-dependent Addendum 7 failure is known; report it, do not fix it). Where this addendum and the repo disagree, the repo wins: report and stop.

### 0.6 How Steve wants results reported

Steve reads every report and figure himself.
- Plain names throughout ("AD model", "split model", "mapped heads (Steve's picks)", "colluvial hollows (Steve's tracing of M&D Fig. 3)"); internal codes only in appendix tables.
- Figure titles are questions. Captions in two parts: "How to read" and "What it shows". Numbers in captions and tables, not on plots. Axes linear unless a log axis is stated. Show which way is better.
- Maps on the 1 m hillshade with roads, a scale bar and a north arrow.
- Render and look at every figure before it goes in, fix any overlap, and say that you did.
- Observations separate from interpretation. Say plainly where the evidence is weak.

## 1. Why this addendum exists

Addendum 27 scored each model's channel start against a single point, the mapped head, along hollow axes that stop short of the divide. Two things change that.

1. **The field target is a bracket, not a point.** M&D (1989) mapped channel heads *within* colluvial deposits; the channel runs down through the fill below the head. Steve traced the deposits: all 67 heads lie inside their deposit (one by 0.6 m outside), each deposit reaching a median of about 98 m above its head and roughly 43 m below it (planner's estimate along the line from the farthest vertex through the head; middle half 23–59 m; you measure it properly in §3). M&D read deposits whose head is at the downslope end as the position before a recent headward advance (late-Holocene wetting or grazing; unresolved). A steady-state model has no reason to reproduce that advance. So, per hollow:
   - **upslope of the head**: unchanneled valley; a model channel here is too high;
   - **between the head and the deposit's downslope end (the toe)**: defensible for a steady-state model;
   - **below the toe**: the model's channel has retreated past the fill.
2. **The two remaining candidates have not been tested.** The linear split model's retreat may come from linear diffusion smoothing its hollows. The split model with nonlinear hillslopes at the field D, K₀ and S_c held fixed, left to find its own channels, has not been run. And AD's result depends on one channel rule (incision ≥ 0.5 U); a second rule closes that objection.

## 2. The new field data

Steve will give you two files. Commit both (they are small text files):

| file in the repo | sha256 (check in code; stop if it differs) | content |
| --- | --- | --- |
| `data/ttv/ttv_heads_manual_steve_20261203.csv` | `566a9317a8d69d6890625bf6ebf0d383477174f70b7894ff01b5c654da068d78` | 67 heads: `pick_id, x_epsg6339, y_epsg6339, origin, uncertain, note` |
| `data/ttv/ttv_hollows_manual_steve_20261203.csv` | `091cbadbd5c56883fc184c9bb9d7582bfc2aeeb24c60a043c588eeccc63e8b13` | 67 polygons, one per head: `pick_id, …, wkt_epsg6339` (POLYGON, EPSG:6339) |

- Steve's file names are `ttv_heads_manual_20261203T0049.csv` and `ttv_hollows_manual_20261203T0049.csv`; rename on commit, check the hash on the bytes as received.
- **Heads, version 2** against version 1 (`data/ttv/ttv_heads_manual_steve_20261119.csv`, sha256 ac87de3d…e702b6): heads 1–64 keep their ids; head 18 moved about 25 m, head 30 about 4 m; heads 65, 66 and 67 are new. Version 2 is used everywhere in this addendum. Report the version 1 → 2 differences in a table.
- **Hollows**: traced by Steve on M&D Fig. 3 (stippled colluvial deposits) placed by the Addendum 15 affine (13 control points, RMS 9.5 m). Use only the WKT polygon and `pick_id`; recompute every derived number yourself. The tracing tool's own columns (area, lengths) are for cross-checking only.
- Rasterise each polygon onto the 1 m lidar grid (cell centre inside the polygon). Treat a head within 2 m of its polygon as inside (head 65 is 0.6 m outside).

## 3. The field bracket in each hollow (no model yet)

All routing in this section and §5 is on the **1 m lidar D8 that the models are solved on** (the Addenda 23–27 routing), except the head's downslope reference path, which is the Addendum 24 path on the lidar smoothed with σ = 6 m. Lateral tolerance between the two: 5 m, as in Addendum 27.

For each of the 67 heads:
1. **Head cell.** The cell with the largest 1 m D8 area within 5 m of the head.
2. **Downslope reference path.** The Addendum 24 smoothed path from the head cell, 300 m downslope.
3. **Toe.** Walk the downslope path from the head; the toe is the last path cell before the path first leaves the polygon. **Toe distance** T = path length from the head to the toe. If the path re-enters the polygon within 30 m, report it and still use the first exit. If the path leaves within 2 m, T = 0 (head at the deposit's lower end).
4. **Upper hollow.** The polygon cells whose 1 m D8 path passes within 5 m of the head cell before leaving the polygon. **Lower fill** = the rest of the polygon.
5. **Upslope extent** of the hollow: the largest D8 flow length from an upper-hollow cell to the head cell.
6. **Fill width at the head.** The length of the polygon's intersection with the line through the head perpendicular to the downslope path's first 20 m.

**Report**, per hollow and as medians with middle halves: polygon area; upper-hollow and lower-fill areas; upslope extent; T; fill width at the head; the Addendum 27 axis length above the pick for heads 1–64. Compare the fill width with M&D Table 1's width of colluvial fill at the channel head (63 heads; median 30 m, middle half 20–45 m; the fourth column of the Table 1 csv if present, otherwise transcribe it from the paper and say so).

## 4. The models

| code (appendix only) | plain name | surface | channel condition (a cell "is channel") | status |
| --- | --- | --- | --- | --- |
| AD1 | **AD model, rule 1** | Addendum 23 AD surface (1 m) | K A^m S ≥ 0.5 U, as Addendum 27 (A = lidar 1 m D8 area, S = downslope gradient of the AD surface along its D8). Sensitivities 0.25 U and 0.75 U | rescore |
| AD1_dx2/4/8 | AD model, rule 1, at 2, 4, 8 m | Addendum 26 Part B surfaces | the same with that grid's K, A, S; read on the 1 m grid by nearest coarse cell | rescore, sensitivity |
| AD2 | **AD model, rule 2** | Addendum 23 AD surface (1 m) | incision exceeds the model's own diffusion term: K A^m S > \|D ∇²z\|, with ∇²z the same five-point Laplacian the model is solved with, on the AD surface. Sensitivity: K A^m S > 2 \|D ∇²z\| | **new** |
| SC | **Linear split model, self-consistent** (K, D re-fitted each pass) | Addendum 27 iteration 20 mask | in the mask | rescore |
| SCF | **Linear split model, self-consistent, K and D held** | §4.1, linear | in the mask | **new** |
| NSC | **Nonlinear split model, self-consistent** (D, K, S_c held) | §4.1, nonlinear | in the mask | **new, primary** |
| NL1 | Nonlinear split model, one pass | Addendum 27 NL1 mask | in the mask | rescore, reference |
| PF_C | Split model as fitted (channels copied from the lidar) | Addendum 23 876 m² mask | in the mask | rescore, reference only |
| OBS | **Real landscape through the same rule** | the lidar | the mask the §4.1 head rule gives on the lidar itself (Addendum 27 "obs_rule") | rescore, **reference that must pass** |

AD2 is written now, before any result, and is not tuned afterwards. The planner expects it to behave like AD1.

### 4.1 The self-consistent runs

Each iteration, as Addendum 27 §4.3, except that **nothing is re-fitted**:
1. On the current model surface: block-mean to 12 m (full-site lattice), fill, route D8, compute A·S² with the M&D-style slope rule, take the upstream maximum, and mark a head where it first reaches C* = 876.3 m².
2. Seed each head at the largest-area 1 m cell of its block; everything downstream on the lidar 1 m D8 is the new channel mask.
3. Solve the model on the new mask with the parameters held:
   - **SCF (linear):** K = 0.893 × K₀, D = 0.0198 m²/yr (the Addendum 23 fit), U = 65 m/Myr.
   - **NSC (nonlinear):** U = 65 m/Myr, D = 0.0025 m²/yr, K = K₀, S_c = 0.561, flux form, tangent clip (N15), the domain options (outlets, no-flux), start = the previous iteration's converged surface carried as in Addendum 27's C-K variant. **If an iteration has no steady solution at 0.561**, raise S_c in 2 % steps from 0.561 until one converges, at most 10 steps; record the S_c used. If none converges within 10 steps, stop the run and report.
4. Start from the Addendum 23 split mask (iteration 0) for SCF, and from the Addendum 26 A1 surface and its mask for NSC.
5. Stop when fewer than 0.5 % of mask cells change between iterations, or after 20 iterations. Check for cycles (a network within 0.5 % of any earlier one).

**Report per iteration:** heads, mask cells, share changed, S_c used (NSC), misfit inside the M&D polygon, and the median signed position of §5 over the 67 hollows.

**Which iteration is scored:** converged → the last; cycle → the lowest-misfit member of the last cycle; neither → the last iteration, flagged, with the §5 classes also reported for every iteration from 2 on (a strip of class shares against iteration). This rule is fixed now.

**Cost:** SCF is closed-form solves, minutes. NSC is about 15 minutes per solve on 2 CPUs; 20 iterations with occasional S_c steps is expected at 15–40 core-hours. Print the estimate first. Guard: stop NSC and report if it passes 120 core-hours.

## 5. The bracket test

For each model and each hollow:

1. **Downslope start d.** Walk the downslope reference path from the head. d = the path distance to the first cell where a model channel cell lies within 5 m laterally and keeps doing so for the next 5 m of path. d = 0 if that holds at the head. "No channel" if it never holds within 300 m.
2. **Upslope extent u.** Among upper-hollow cells that are channel and whose entire 1 m D8 path to within 5 m of the head cell is channel (a connected channel reaching the head), u = the largest D8 flow length to the head cell. u = 0 if there are none.
3. **Signed position p** (metres; positive = upslope of the head): p = +u if u > 10 m, otherwise p = −d.
4. **Class**, with a 10 m tolerance for the scan's placement error (RMS 9.5 m):

| class | plain name | rule |
| --- | --- | --- |
| 1 | **too high**: channel extends up into the unchanneled hollow | p > +10 m |
| 2 | **at the mapped head** | −10 ≤ p ≤ +10 m |
| 3 | **within the fill**: between the head and the deposit's toe | −(T + 10) ≤ p < −10 m |
| 4 | **retreated**: below the toe, or no channel within 300 m | p < −(T + 10) m, or no channel |

Where T + 10 < 10 (T = 0), class 3 is empty for that hollow; say how many such hollows there are.

**Also report per model:**
- the counts and shares of the four classes over the 67 hollows; median and middle half of p; median of p ÷ T over hollows with T ≥ 10 m;
- for AD1 and AD2, the share of upper-hollow cells that are channel (AD's condition is cell-wise, so this shows how much of the unchanneled valley it fills);
- A·S² at each model's start position, measured **on the lidar** with the M&D-style measurement (the Addendum 27 §5.2 comparison, repeated with 67 heads): median, middle half, median ÷ the heads' median, share in M&D's 500–4,000 m², two-sample Kolmogorov–Smirnov distance to the heads' (descriptive).

**Sensitivities (report, do not re-read):** tolerance 5 m and 15 m instead of 10 m; lateral tolerance 2.5 m and 10 m; heads 1–64 only (so the Addendum 27 numbers can be compared directly).

## 6. The viewer

Rebuild the Addendum 27 viewer as `reports/v2/viewer/a28_ttv_hollows.html`:
- add the 67 hollow polygons (outline), the upper hollow shaded lightly, each toe marked, and the downslope reference paths;
- per model, the position p as a marker on the path (or at the upslope-extent cell when p > 10 m), coloured by class;
- the head panel shows T, u, d, p and the class for every model;
- keep heads 65–67; drop the Addendum 27 hollow axes from the default view (layer off);
- self-contained, at most 12 MB, no M&D scan image and no barred layer (assert in the build that the string `md1989` is absent), the built-in check still passing; test in the Playwright container as before, with screenshots looked at.

## 7. Figures (rules of §0.6)

1. **Where are the field brackets?** Map: three 400 m × 400 m windows on the 1 m hillshade with the hollow polygons, heads, toes and downslope paths.
2. **Do the traced hollows look like M&D's deposits?** Fill width at the head against M&D Table 1's widths (two strips or histograms); T and upslope extent per hollow; the Addendum 27 axis length beside the upslope extent.
3. **The main figure: where does each model start its channels relative to the field bracket?** One horizontal stacked bar per model of the four class shares (too high, at the head, within the fill, retreated), the reference row (real landscape through the same rule) on top, a line at 0.6 for classes 2 + 3.
4. **How far is each start from the head, against how far the fill reaches?** One panel per primary model: −p against T per hollow, with the regions of the four classes shaded and labelled; linear axes.
5. **Does the nonlinear split model's own channel network settle?** NSC and SCF: mask size, misfit, S_c used, and the class shares against iteration.
6. **What would M&D have measured where each model starts its channels?** The Addendum 27 figure 5 repeated with 67 heads and the new models; log x stated.

## 8. Readings (written now)

**B-0, the test can see a pass.** Holds if the real landscape through the same rule (OBS) has at least 0.6 of hollows in classes 2 + 3. If B-0 fails, B-1 to B-3 are still reported but called uninformative in the summary.

**B-1, a model starts its channels inside the field bracket.** Holds for a model if at least 0.6 of the 67 hollows are in classes 2 + 3 **and** fewer than 10 are in class 1. Read for AD1, AD2, SC, SCF and NSC; report for the rest.

**B-2, nonlinear hillslopes hold the heads better than linear.** Holds if NSC's share in classes 2 + 3 exceeds SCF's by at least 0.2 (absolute) **and** NSC's median p is closer to the bracket (smaller median distance outside [−(T + 10), +10]).

**B-3, NSC settles.** Converged, or a cycle of at most 3 iterations. Report which.

**F-1, the traced hollows match M&D's deposits.** Holds if the median fill width at the head is within 0.67–1.5 × Table 1's (30 m). Descriptive; it qualifies, but does not gate, B-0 to B-3.

**Planner's expectations, written now:**
- F-1 holds; T has a median of 30–60 m; upslope extent exceeds the Addendum 27 axis length in most hollows.
- B-0 holds, with OBS mostly in class 3.
- AD1 and AD2 fail B-1, mostly class 1, with most of each upper hollow channel.
- SC and SCF fail B-1, mostly class 4. SCF does not settle either.
- NSC: no expectation on B-1; B-3 more likely than for the linear runs.

Report each as held or not.

## 9. Report and STOP

One report, `reports/v2/<YYYYMMDDTHHMM>PST_ttv_hollow_bracket_test.md`, figures in `reports/v2/figures/a28/`, the viewer in `reports/v2/viewer/`. Outline:

1. Plain-language summary (at most 10 lines), starting with B-0, then B-1 for each primary model, then B-2.
2. The state check, the data commit (hashes, version 1 → 2 head differences), and anything in the repo that differed from this addendum.
3. The field bracket (§3, F-1).
4. The self-consistent runs: SCF and NSC per iteration (B-3).
5. The bracket test (§5): class shares, p, the AD upper-hollow shares, A·S²; B-0 to B-2; sensitivities.
6. The viewer: how to open it, the built-in check, the screenshots.
7. The planner's expectations, held or not.
8. What the evidence supports and where it is weak (observation separated from interpretation).
9. Decisions needed.
10. Appendices: rules and verdicts; the per-hollow table (T, upslope extent, fill width, and p and class for every model); run ids; Slurm accounting; every choice made in applying this directive.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
