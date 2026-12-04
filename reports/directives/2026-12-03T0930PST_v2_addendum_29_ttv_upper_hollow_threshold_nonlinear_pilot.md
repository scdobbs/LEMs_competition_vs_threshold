# [2026-12-03 09:30 PST] Addendum 29: Tennessee Valley, the upper hollow measured to a line, the "too high" reading and the hollow-by-hollow comparison, a self-calibrated threshold, and a nonlinear solver pilot

This addendum follows Addendum 28 and its report `reports/v2/20261203T0100PST_ttv_hollow_bracket_test.md`. Continue on branch `v2.3-tiles`. One stop, at the end. Readings are written in §7, before any result.

**Scope, in one sentence:** Tennessee Valley (TTV) only, on the Addendum 23 domain, every model on the 1 m lidar: rebuild the upper hollow so that it captures the whole bowl above each head, re-score the channel starts with "too high" as the reading and a hollow-by-hollow comparison against the real landscape, add a threshold calibrated by the same procedure the head rule uses, and run a bounded pilot that tells whether the nonlinear split model's Addendum 28 stop was a solver limit or a property of the model.

## 0. Orientation (you are a new agent instance)

### 0.1 The project in five lines

The paper (Dobbs & Hilley) compares two ways of combining channel incision and hillslope creep on a grid:
- the **AD model**: co-located advection and diffusion, where stream-power incision and linear diffusion act in every cell;
- the **split model**: threshold-partitioned, with stream power where a channel rule holds and diffusion elsewhere.

TTV is the test site because Montgomery & Dietrich (1989, 1992; "M&D") mapped its channel heads and colluvial deposits in the field. Steve picked the heads (67, version 2) and traced the colluvial deposits (67 polygons) on M&D's Fig. 3 registered to the 2019 lidar. Those are the independent field data.

### 0.2 What is settled (do not reopen)

- **Domain and fits (Addendum 23).** One domain: the basins above the four points where flow leaves the M&D polygon with A ≥ 10⁴ m². The four outlets are held; every other edge is a no-flux divide. Misfit is the mean squared elevation error inside the polygon.
  - AD fitted: K = 8.58 × K₀, D = 0.00091 m²/yr, misfit 611.6 m².
  - Split model with the M&D area × slope² rule (876 m²): K = 0.893 × K₀, D = 0.0198 m²/yr, misfit 416.0 m².
  - U = 65 m/Myr, K₀ = U / k_s with k_s = 4.859 (K₀ = 1.338 × 10⁻⁵), m = 0.33.
- **Nonlinear split model (Addenda 26 and 27).** On the lidar's channel network, flux form (Roering et al. 1999; package changes N11, N15), field D = 0.0025 m²/yr, K = K₀, S_c = 0.561321 fitted (the lowest S_c with a steady solution): misfit 550.6 m², 0.89 % of interior hillslope cells at the slope clip.
- **The head measurement and rule (Addendum 27 §3 and §4.3).** Block-mean to 12 m (full-site lattice), fill, route D8, A·S² with the M&D-style slope rule, upstream maximum; a head where the upstream maximum first reaches C* = 876.3 m²; seed at the largest-area 1 m cell of the block; everything downstream on the lidar 1 m D8 is channel.
- **Addendum 28 results.**
  - The field bracket: F-1 holds (fill width at the head median 37 m against Table 1's 30 m). The toe lies a median 33 m below the head; under 10 m in 15 hollows.
  - B-0 failed: the real landscape through the same rule is inside the bracket in 32 of 67 hollows (0.48). The rule's own offset (median 24 m below the head) is about as long as the bracket, so "within the fill" and "retreated" cannot be told apart. **The bracket classes 2 to 4 are descriptive from now on.**
  - AD is too high in 67 of 67 hollows at every spacing and share tried.
  - **AD rule 2 is rule 1** on a steady AD surface (E = U + D∇²z, so K A^m S > |D∇²z| reduces to E > U/2 wherever ∇²z < 0). **Drop it.** Do not compute, plot or tabulate it again; one sentence in the report says why.
  - The linear self-consistent split model with K and D held (SCF) did not settle in 20 passes; its iteration-20 network is scored.
  - The nonlinear self-consistent run stopped at pass 1: on its own first-pass network no S_c from 0.561 to 0.684 gave Newton convergence with at most 1 % of interior cells at the clip (2.9 to 4.4 %); the 0.573 solve converged at exactly the 25-iteration cap. The added variant stopped at pass 2 (no convergence in 25 iterations at any of 11 S_c values).
- **Barred.** Never use the channel layer auto-traced from the scanned M&D map (`md1989_fig3.gpkg`, layers `channels` and `channel_heads`) in any calculation, figure or viewer. The `study_area` polygon is fine. Steve's heads and hollows are fine.

### 0.3 Read, in order

1. The Addendum 28 report, all of it; then the Addendum 27 report §3 to §5; the Addendum 26 report §1 to §4 and Appendix E; the Addendum 24 report, the section on the self-calibrated threshold (C_self).
2. Their directives in `reports/directives/`.
3. Scripts: `reports/v2/scripts/a28_{common,bracket,selfcons,figs,viewer}.py`, `a27_{common,heads,nonlinear}.py`, `a26_{common,nonlinear}.py`, `a24_{common,parta}.py`; `src/lemcvt/models/nonlinear_newton.py` (N11, N15).
4. `docs/numerics_changes.md` (N14, N15).
5. This file.

### 0.4 Where things are

| what | path |
| --- | --- |
| Addendum 28 run (field bracket, per-hollow table, SCF networks, NSC and NSCL solves and networks, viewer build) | `$GROUP_HOME/lemcvt_results/20261203T010403Z_a28_ttv_hollow_bracket_test/` |
| Addendum 27 run (stored masks: reference, NL1, PF_C, SC; AD and split surfaces) | `$GROUP_HOME/lemcvt_results/20261202T172144Z_a27_ttv_head_test/` |
| Addendum 26 run (nonlinear surface A1 at S_c 0.561321; 2, 4, 8 m AD fits) | `$GROUP_HOME/lemcvt_results/20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing/` |
| Addendum 24 run (smoothed 1 m paths; C_self of the 12 m variants) | `$GROUP_HOME/lemcvt_results/20261130T224654Z_a24_ttv_head_finder_diagnostics/` |
| Addendum 23 run (domain, polygon, outlets) | `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/` |
| TTV full-site 1 m grids (EPSG:6339) | `$GROUP_HOME/lemcvt_results/20261118T160326Z_a15_stage_b/grid_TTV/` |
| Steve's heads, version 2 (sha256 566a9317…068d78) | `data/ttv/ttv_heads_manual_steve_20261203.csv` |
| Steve's colluvial hollows (sha256 091cbadb…3e8b13) | `data/ttv/ttv_hollows_manual_steve_20261203.csv` |
| The Addendum 28 viewer | `reports/v2/viewer/a28_ttv_hollows.html` (+ `a28_page.js`, `a24_core.js`) |

### 0.5 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs.
- No submission over 300 core-hours; time limits at most 2 × a printed estimate.
- No heavy work on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters or point clouds.
- Read `/etc/agents/AGENTS.md` and its Slurm, storage and policy topic files first.
- **Code:** new code in `reports/v2/scripts/a29_*.py`, figures in `reports/v2/figures/a29/`, viewer `reports/v2/viewer/a29_ttv_hollows.html`. No package change is expected. Raising the Newton iteration cap (§5) must be an argument, not a changed default. If a package change is needed: tests, the full suite on `serc`, the Addendum 18 regression gate, and an entry in `docs/numerics_changes.md`.
- **Before starting:** confirm `v2.3-tiles` against `origin` (expected head `78c3974`, the Addendum 28 commit, or later); confirm no job is running; run the tests on `serc` (the node-dependent Addendum 7 failure is known; report it, do not fix it). Check both data hashes in code. Where this addendum and the repo disagree, the repo wins: report and stop.

### 0.6 How Steve wants results reported

Steve reads every report and figure himself.
- Plain names throughout ("AD model", "split model", "real landscape through the same rule", "mapped heads (Steve's picks)", "colluvial hollows (Steve's tracing of M&D Fig. 3)"); internal codes only in appendix tables.
- Figure titles are questions. Captions in two parts: "How to read" and "What it shows". Numbers in captions and tables, not on plots. Axes linear unless a log axis is stated. Show which way is better.
- Maps on the 1 m hillshade with roads, a scale bar and a north arrow.
- Render and look at every figure before it goes in, fix any overlap, and say that you did. A caption must describe only what the figure contains.
- Observations separate from interpretation. Say plainly where the evidence is weak.

## 1. Why this addendum exists

1. **The upper hollow was a strip.** Addendum 28 counted a hollow cell as "upper" only if its 1 m D8 path passed within 5 m of the single head cell. In a broad hollow the 1 m flow lines run side by side and meet the valley axis in many places, so the measure caught a median 29 % of each polygon (middle half 13 to 50 %), under 10 % in 16 hollows, and 3 % in the largest (head 28: 759 of 22,358 m²). The upper hollow is where "too high" is detected: a model channel running up the bowl on a flow line that missed the strip was scored by where it met the downslope path, as "at the head" or lower. So the strip can only **under-count "too high"** for the split models and the real landscape. The Addendum 28 report §3 said it mattered only for the upper-hollow channel shares; that is not right, and the report of this addendum corrects it.
2. **"Too high" is now the reading,** because it is the one class that survived every sensitivity. It therefore has to be measured on the whole bowl.
3. **The hollow-by-hollow comparison against the real landscape cancels the rule's own errors.** The planner's reading of the Addendum 28 per-hollow table: AD starts a median 107 m above the real landscape's start in the same hollow (0 of 67 within 10 m); the linear split model with K and D held a median 8 m below (30 of 67 within 10 m); the nonlinear one-pass network a median 0 m (22 of 67 within 10 m). This addendum computes it properly.
4. **The rule has a fixable bias and an unfixable scatter.** C* = 876.3 m² was measured at the picks one way (the 1 m head point); the rule applies it another way (the first 12 m block whose upstream maximum reaches it, seeded at the block's downstream edge). At the real landscape's starts the M&D-style value is 1,269 m², 1.42 × the heads'. A threshold calibrated by the rule's own procedure should remove most of the 24 m median offset. It cannot remove the scatter: A·S² only about doubles over 100 m of hollow, and the heads' own values span a factor of two, so one threshold places single heads to about ±50 m at best.
5. **The nonlinear stop may be a solver limit.** What was not tried in Addendum 28: more Newton iterations, continuation downward in S_c from a high value, and the run's own first- and second-pass networks with both. Where the clipped cells sit is also unknown.

## 2. The upper hollow, measured to a line

For each of the 67 hollows, keep Addendum 28's head cell, downslope reference path and toe (do not recompute them).

1. **Head line.** The line through the mapped head perpendicular to the downslope path's direction over its first 20 m (the Addendum 28 fill-width line). Clip it to the polygon and keep the piece that contains the head (or, for a head within 2 m outside its polygon, the piece nearest to it). Rasterise it on the 1 m grid as the set of cells the segment passes through (supercover). Its length is the fill width at the head.
2. **Upper hollow, flow version (primary): U_L.** Polygon cells, not on the head line, whose 1 m lidar D8 path reaches a head-line cell before it leaves the polygon. **Lower fill** = the rest of the polygon.
3. **Upper hollow, geometric version (check): U_G.** The polygon cells on the upslope side of the head line (positive dot product with the reversed path direction, measured from the line's midpoint), in the connected piece that touches the line.
4. **Upslope extent:** the largest 1 m D8 flow length from a U_L cell to the head line.
5. **Report**, per hollow and as medians with middle halves: polygon area; U_L, U_G and the Addendum 28 strip, each as m² and as a share of the polygon; the U_L ÷ U_G ratio; the upslope extent against Addendum 28's. **List every hollow** where U_L ÷ U_G is below 0.5 or above 2, or where U_L is under 10 % of the polygon, with one line each on why (for example: the polygon extends beside the hollow; the line misses the axis; flow leaves the polygon sideways). Show head 28 in Figure 1 whatever its numbers.

The strip of Addendum 28 is reported only for comparison.

## 3. The re-scored channel starts

### 3.1 Models and networks

| code (appendix only) | plain name | channel cells | status |
| --- | --- | --- | --- |
| OBS | **Real landscape through the same rule** | the rule on the lidar | rescore; also at C_self (§4) |
| AD1 | **AD model** (incision at least half of uplift) | Addendum 27 rule on the Addendum 23 AD surface | rescore |
| AD1_dx2/4/8 | AD model at 2, 4, 8 m | Addendum 26 Part B surfaces | rescore, sensitivity |
| SC | Linear split model, self-consistent, K and D re-fitted | Addendum 27 iteration 20 | rescore |
| SCF | **Linear split model, self-consistent, K and D held** | Addendum 28 iteration 20 | rescore; also at C_self (§4) |
| NL1 | **Nonlinear split model, one pass** | the Addendum 27 / 28 pass-1 network (22,427 cells) | rescore; also at C_self (§4) |
| PF_C | Split model as fitted (the lidar's network) | Addendum 23 876 m² mask | rescore, reference |

AD rule 2 is dropped (§0.2).

### 3.2 Position and class

As Addendum 28 §5, with the upslope part changed:

1. **Downslope start d:** unchanged (the first path distance where a channel cell lies within 5 m laterally and keeps doing so for 5 m of path; "no channel" if never within 300 m).
2. **Upslope extent u:** among U_L cells that are channel and whose entire 1 m D8 path to the head line is channel (a connected channel reaching the line), u = the largest D8 flow length to the head line. u = 0 if none.
3. **Signed position p:** p = +u if u > 10 m, otherwise p = −d.
4. **Classes** unchanged: 1 too high (p > +10), 2 at the head (±10), 3 within the fill (to T + 10 below), 4 retreated (below that, or no channel).
5. **Geometric check:** repeat item 2 with U_G in place of U_L (the D8 path from the cell must still reach the head line through channel cells). Report the class-1 counts both ways.

Report per model: the four class counts, median and middle half of p, and, for AD only, the share of U_L cells that are channel.

### 3.3 The hollow-by-hollow comparison (descriptive)

For each model and each hollow, **Δ = p(model) − p(real landscape through the same rule)**, in metres, positive when the model starts higher. A hollow where either has no channel within 300 m is counted separately and left out of the statistics.

Report per model: median and middle half of Δ; the counts with |Δ| ≤ 10 m, Δ > +10 m, Δ < −10 m; and the same with the 5 m and 15 m tolerances. Do this at C* (all models) and at C_self (OBS, SCF, NL1; §4).

Caveat to state in the report: p is a flow length above the head line when the channel reaches up into the hollow and a path distance below it otherwise, so Δ mixes the two where one start is above the line and the other below.

## 4. The self-calibrated threshold

1. **C_self.** For each of the 67 mapped heads, take the value the head rule actually compares with the threshold: the upstream maximum of A·S² (12 m block-mean, full-site lattice, fill, D8, the M&D-style slope rule, exactly the code of the rule) at the 12 m block that contains the Addendum 28 head cell. C_self is the median over the 67 heads. Report it with its middle half and compare it with Addendum 24's C_self for the same variant (about 627 m² with 64 picks). If the two differ by more than 15 %, say why before going on.
2. **Re-run at C_self, no re-fitting:**
   - **OBS:** the rule on the lidar at C_self.
   - **NL1:** the rule at C_self on the Addendum 26 A1 surface (no solve; this is the pass-1 network at C_self).
   - **SCF:** the linear self-consistent loop with K and D held (Addendum 28 §4.1), every pass at C_self, from the Addendum 23 mask; the same stop, cycle and scoring rules. Minutes.
3. Score each with §3 (U_L) and report the classes, p and Δ against OBS at C_self.

C* = 876.3 m² stays the primary threshold. C_self is a sensitivity that separates the rule's bias from its scatter.

## 5. The nonlinear solver pilot

The aim is one question: on the networks the nonlinear split model finds on its own surface, is there a steady solution near the fitted S_c that Addendum 28's protocol missed, and if not, at what S_c does one appear and where are the clipped cells?

**Networks (fixed; no self-consistent loop in this addendum):**
- **N0:** the lidar's network (control; Addendum 26 A1, 0.89 % at 0.561).
- **N1:** the pass-1 network (22,427 cells, 110 heads; Addendum 28 NSC and NSCL pass 1).
- **N2:** the pass-2 network of the added variant (24,635 cells, 178 heads; Addendum 28 NSCL pass 2).

**Held:** U = 65 m/Myr, D = 0.0025 m²/yr, K = K₀, flux form, tangent clip (N15), the domain options. Only S_c varies.

**Protocol, per network (one job each, in parallel):**
1. **Downward continuation:** S_c = 1.00, 0.90, 0.80, 0.75, 0.70, 0.65, 0.62, 0.60, 0.58, 0.561321. The first solve starts from the Addendum 26 A1 surface with the network's channel cells carried as in Addendum 28 §F.12; each later solve starts from the previous converged surface. **Newton cap 60 iterations** (an argument). If a solve does not converge, record it and start the next from the last converged surface.
2. **Cap check (N1 only):** S_c = 0.561321 and 0.5725 from the Addendum 28 carried start with the cap at 60, to see whether the 25-iteration cap was binding.
3. **Per solve, record:** S_c; start; converged or not; Newton iterations; mass-balance error; the share of interior hillslope cells at the clip; misfit inside the M&D polygon; wall time.
4. **S_c,1%** for each network: the lowest S_c on the ladder that converged with at most 1 % of interior hillslope cells at the clip. If it falls between ladder values, do not interpolate; report the bracketing pair.
5. **Where the clipped cells are.** For each network, at the lowest converged S_c and at S_c,1% (if different), classify every clipped interior cell as: in U_L; in the lower fill; in the rest of the traced polygons' 20 m buffer; within 20 m of a channel cell outside those; elsewhere. Report counts, shares, and the enrichment ratio (share of clipped cells ÷ share of interior hillslope area) for each class. Also report the share of clipped cells in hollows where N1 or N2 **removed** channel cells relative to N0 (the hollows that lost channel in the self-consistent step), against the share in other hollows.

**Cost.** Addendum 28: about 450 s for a warm-started solve that converges in 6 iterations, about 1,900 s for 25 iterations, on 1 CPU. Up to 12 solves per network; with the cap at 60 a non-converging solve takes about 75 minutes. Worst case about 3 × 12 × 1.25 h = 45 core-hours; expected 8 to 15. **Print the estimate first. Guard: stop and report at 50 core-hours in total.**

## 6. Figures (rules of §0.6)

1. **Does the new upper hollow capture the bowl above each head?** Map: three 300 m × 300 m windows on the 1 m hillshade, one centred on head 28 and two on the hollows with the largest gain from the strip to U_L. Polygon outline; head line; the Addendum 28 strip, U_L and U_G as three distinct fills or hatches; heads, toes, downslope paths. Beside it: U_L share of the polygon against the strip share, one dot per hollow, 1:1 line.
2. **The main figure: how often does each model start its channels too high?** One horizontal stacked bar per model of the four classes (as Addendum 28 Figure 3) with the new upper hollow, the real landscape on top; mark the class-1 share as the reading and say in the caption that classes 2 to 4 are descriptive. A second, narrow column: class-1 count with U_G.
3. **Where does each model start relative to the real landscape in the same hollow?** One strip or histogram of Δ per model, at C* (and at C_self for OBS, SCF, NL1 as a second colour), with the ±10 m band shaded; linear axis.
4. **What does the self-calibrated threshold change?** The real landscape's p at C* and at C_self, as two strips or histograms, with the medians and middle halves marked; the class bars for OBS, SCF and NL1 at both thresholds.
5. **Is there a steady nonlinear solution on the model's own network?** For N0, N1 and N2: the share of interior hillslope cells at the clip against S_c (linear axes), the 1 % line, converged solves filled and non-converged open; misfit against S_c in a second panel.
6. **Where are the clipped cells?** Map: two windows on the hillshade with the N1 clipped cells at its lowest converged S_c, the traced polygons, U_L, and N0 and N1 channel cells (gained, lost, kept in three colours); beside it, the enrichment ratios of §5.5 as bars.

## 7. Readings (written now)

**H-1, a model starts its channels too high.** Holds for a model if its class-1 share with U_L exceeds the real landscape's class-1 share by at least 0.3 (absolute). Read for AD1, SCF and NL1; report for the rest. **Robust** if it also holds with U_G and at the 5 m and 15 m tolerances.

**P-1, a model starts where the real landscape does (descriptive).** Report, per model, the median Δ and the count with |Δ| ≤ 10 m. No pass mark: the rule's scatter (§1.4) sets what is achievable, and the real landscape is the reference.

**C-1, the rule's bias is removable.** Holds if, at C_self, the real landscape's median p lies within ±10 m of the mapped head.

**C-2, the rule's scatter is not.** Holds if, at C_self, the middle half of the real landscape's p still spans at least 30 m.

**N-1, the Addendum 28 stop was a solver limit.** Holds if on N1 a solve converges with at most 1 % of cells at the clip at some S_c ≤ 0.62 (within 10 % of the fitted 0.561). If N-1 fails, report S_c,1% for N1 and N2 (or that none was reached by 1.00).

**N-2, the clipped cells sit in the hollows.** Holds if, on N1 at its lowest converged S_c, the enrichment ratio of clipped cells in U_L plus the lower fill is at least 2. Descriptive; no interpretation is drawn from it in this addendum.

**Planner's expectations, written now:**
- U_L is a median of at least 0.5 of each polygon; U_L and U_G agree within a factor of 2 in most hollows; head 28's polygon partly drains past the head on flow lines the strip missed.
- With U_L, the class-1 count rises for OBS, SCF, NL1 and PF_C by a few hollows each; AD stays at 67.
- H-1 holds for AD (robust); it does not hold for SCF or NL1.
- P-1: AD a median of about 100 m above the real landscape; SCF within about 10 m of it at the median; NL1 about 0.
- C_self is near Addendum 24's (about 600 to 700 m²). C-1 holds and C-2 holds.
- N-1: no expectation stated with confidence. A weak guess: N1 reaches 1 % only above 0.7. N-2 holds.

Report each as held or not.

## 8. The viewer

Rebuild the Addendum 28 viewer as `reports/v2/viewer/a29_ttv_hollows.html`:
- add the head lines, U_L (light fill, default on) and U_G (outline, default off); keep the Addendum 28 strip as a layer, default off;
- the channel positions with the new classes per model, a switch between C* and C_self (OBS, SCF, NL1);
- the N1 clipped cells at its lowest converged S_c, and the N0 to N1 gained and lost channel cells (layers, default off);
- the head panel adds U_L, U_G and the strip areas, and Δ for every model;
- AD rule 2 removed;
- self-contained, at most 14 MB, no M&D scan image and no barred layer (assert that `md1989` is absent and that the `md_channels` and `md_heads` arrays are empty); the built-in check still passing; test in the Playwright container, screenshots looked at.

## 9. Report and STOP

One report, `reports/v2/<YYYYMMDDTHHMM>PST_ttv_upper_hollow_threshold_nonlinear_pilot.md`, figures in `reports/v2/figures/a29/`, the viewer in `reports/v2/viewer/`. Outline:

1. Plain-language summary (at most 10 lines), starting with H-1 for each primary model, then P-1, then C-1 and C-2, then N-1 and N-2.
2. The state check, and anything in the repo that differed from this addendum.
3. The upper hollow (§2): the comparison with the strip, the listed hollows, head 28. One sentence correcting the Addendum 28 report §3 claim about what the strip affected.
4. The re-scored starts (§3): classes, p, H-1 with its robustness, and the hollow-by-hollow comparison (P-1).
5. The self-calibrated threshold (§4): C_self, the OBS, SCF and NL1 results, C-1 and C-2.
6. The nonlinear pilot (§5): every solve in one table per network, S_c,1%, the clip locations, N-1 and N-2.
7. The viewer: how to open it, the built-in check, the screenshots.
8. The planner's expectations, held or not.
9. What the evidence supports and where it is weak (observation separated from interpretation).
10. Decisions needed.
11. Appendices: rules and verdicts; the per-hollow table (polygon, strip, U_L, U_G areas, T, upslope extent, and p, class and Δ for every model at C* and, where run, at C_self); run ids; Slurm accounting; every choice made in applying this directive.

**Housekeeping in this commit:** fix the Addendum 28 Figure 5 caption so that it describes only what the figure contains (regenerate that figure only; do not change any Addendum 28 number).

**Stop.** Do not continue any self-consistent nonlinear loop. Do not merge or tag. Push after the Addendum 2 §5 check.
