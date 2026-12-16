# Tennessee Valley: Hergarten's fix with nonlinear creep (Addendum 37)

Directive `reports/directives/2026-12-14T1045PST_v2_addendum_37_ttv_hergarten_nonlinear_creep.md`, and the planner's paste a37-2 of 14 December (quoted in appendix E). Branch `v2.3-tiles`. Nothing merged, nothing tagged. No package change; no earlier addendum's file changed.
Run directory: `$GROUP_HOME/lemcvt_results/20261214T185437Z_a37_ttv_hergarten_nonlinear/`.

**Added 16 December (paste a37-3): section 6 has the resumed 1 m run for A_c = 5,000 m², updated Tables 1 and 3 and Figures 1 and 2, and the steepness ratio by drainage-area bin. The resumed run stopped at S_c 0.665, not 0.50. Sections 1 to 5 and the appendices are as delivered on 14 December.**

**Added 16 December, later (paste a37-4): section 7 has the 1 m run for A_c = 5,000 m² finished at S_c 0.50, with Tables 1, 3 and 7a and Figures 1 and 2 again. F-2 and F-5 both hold for it; F-2 by a margin of 0.002. Section 7 replaces the 1 m statements of sections 1 to 6 for A_c = 5,000 m²; those sections are left as delivered.**

One site, one parameter set (U = 65 m/Myr, K₀ = U/4.859, m = 0.33, n = 1, D = 0.004643 m²/yr, S_c = 0.50), grids of 1, 2, 4 and 8 m. "Ratio" is the channel steepness of the model surface divided by U/K₀, on study-area cells with A ≥ 10⁴ m², as in Addendum 36.

## 1. Summary

1. **The question is not answered at 1 m.** Both 1 m solves of Hergarten's fix with nonlinear creep were stopped by the 40 core-hour cost limit part way down to S_c = 0.50 (at 1.17 for A_c = 5,000 m², at 1.84 for 10,000 m²). Every step they took was accepted. This is a cost stop, not a property of the model.
2. **At 2, 4 and 8 m it solves to S_c = 0.50 and the hillslopes are right.** The hillslope gradient is 1.01 to 1.02 × the lidar's (linear version: 1.91 to 1.93 ×), with almost no cells at the slope limit.
3. **Its channels are steeper than the linear version's.** Ratio 1.15, 1.20, 1.27 at 2, 4, 8 m for A_c = 5,000 m², against 0.97, 1.02, 1.10 with linear diffusion. The change with grid size is about the same (1.11 × against 1.13 × from 2 to 8 m); the level is 0.17 to 0.18 higher.
4. **No stop of the first run survives the new continuation ladder.** Every grid that stopped on the first ladder and was rerun reached 0.50. Nothing in this report may be read as a model that cannot be solved.
5. **The control (nonlinear split model) solves on all four grids and passes both readings:** ratio 1.01 to 1.04, gradient 0.95 × and crest curvature 0.96 × the lidar's at 1 m.
6. **Cost: 37.4 core-hours.** Finishing the two 1 m solves needs about 25 to 35 more (section 5).

## 2. State check

- At the start: `v2.3-tiles` = origin at `4c475bf`; the Addendum 36 report with the a36-5 cleanup is committed; no job running.
- **Directive 1.1: the package's Newton solver cannot do this as it is.** It holds every channel cell at a fixed elevation and has no incision term on an unknown cell. Its Newton loop only needs an object with a residual and a Jacobian, so a subclass in the script (`a37_common.make_incision_system`) takes every cell that is not a held outlet as unknown and adds the linear incision operator to the matrix and the right-hand side. The creep stencil, the slope stencil, the tangent clip, the line search and the stopping test are the package's, unchanged. No package change.
- **Tests (appendix B), all passed:** the linear limit at 8 m (1e-14 of relief) and at 1 m (9e-13); the 1-D profile with no incision (2.7e-8 at 4,000 nodes, second order); the mass check (4e-16).
- **Solver check asked by paste a37-2, passed:** the scorecard's section 3.4 nonlinear split model, restarted at 1 m from its stored surface at S_c 0.50, converged in 2 Newton iterations (relative residual 1.8e-7 to 9e-16; the surface moved 1.5e-5 m, the float32 rounding of the stored file).
- A_min = (k_s/S_c)^(1/m) = 983.3 m²; both A_c are above it.

## 3. Results

### 3.1 What was run, and the two ladders

The first run followed the directive's ladder (S_c = 2.0, 1.0, 0.7, 0.6, 0.55, 0.50). It stopped on most grids. Paste a37-2 judged those stops to be about the setup: the linear starting surfaces have gradients far above 2, so the first step was already inside the slope limit. Table 6 confirms it: the largest gradient on the starting surfaces is 4 to 26, and its 99.9th percentile is 2.7 to 5.4.

The second run used the ladder of paste a37-2: a first step at 1.5 × the starting surface's largest gradient, then 12 equal steps in log S_c to 0.50, with a failed step retried at half the step up to 4 times. The control became the nonlinear split model on the lidar's network less its cells under A_min; the control on the network as it is was dropped.

Table 5 gives the last accepted S_c for each run and grid under both ladders.

**Table 5.**

| run | δ (m) | last accepted S_c, first ladder | last accepted S_c, a37-2 ladder | first rung of the a37-2 ladder | solves (not accepted) on the a37-2 ladder | Newton iterations | wall time (s) |
|---|---|---|---|---|---|---|---|
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | not run | 1.17 (stopped by the cost guard) | 15.242 | 10 (0) | 91 | 28,812 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | 2 (stopped) | 0.50 | 14.178 | 15 (1) | 165 | 7,820 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | 1 (stopped) | 0.50 | 8.696 | 13 (0) | 120 | 716 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 8 | 0.50 | not run |  |  |  |  |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1 | not run | 1.84 (stopped by the cost guard) | 25.012 | 9 (0) | 79 | 21,924 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | 2 (stopped) | 0.50 | 18.587 | 17 (2) | 201 | 8,989 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 4 | 0.50 | not run |  |  |  |  |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 8 | 0.50 | not run |  |  |  |  |
| Nonlinear split model on the lidar's network as it is (dropped) | 1 | none (stopped) | dropped |  |  |  |  |
| Nonlinear split model on the lidar's network as it is (dropped) | 2 | 0.50 | dropped |  |  |  |  |
| Nonlinear split model on the lidar's network as it is (dropped) | 4 | 2 (stopped) | dropped |  |  |  |  |
| Nonlinear split model on the lidar's network as it is (dropped) | 8 | 0.7 (stopped) | dropped |  |  |  |  |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | none (stopped) | 0.50 | 38.275 | 13 (0) | 132 | 10,120 |
| Nonlinear split model on the lidar's network less its cells under A_min | 2 | 0.50 | not run |  |  |  |  |
| Nonlinear split model on the lidar's network less its cells under A_min | 4 | 0.50 | not run |  |  |  |  |
| Nonlinear split model on the lidar's network less its cells under A_min | 8 | 0.50 | not run |  |  |  |  |

- Every grid that stopped on the first ladder and was rerun reached 0.50 on the second (Hergarten at 4 m and 2 m, the control at 1 m).
- On the second ladder, 3 solves of 77 were not accepted, all at 2 m; each passed after one halving.
- The two 1 m Hergarten solves were stopped by the cost limit with 3 and 4 steps of the ladder left. They had not failed a step.

### 3.2 Table 1 and Figure 1: channels

**Table 1.**

| run | role | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | F-2 | within the lidar's spread (0.92 to 1.12) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | crest curvature ÷ lidar at 1 m | F-5 | cells at the clip at 1 m, excluding those beside a channel or held cell (all cells) | last accepted S_c where a grid stopped early |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | primary | 0.93 (S_c 1.17) | 1.15 | 1.20 | 1.27 | 1.36 | fails (not all grids at S_c 0.50) | no | 281 | 1.49 | 1.01 | fails (at S_c 1.17) | 0.00 % (0.00 %) | 1 m: 1.17 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | sensitivity | 0.88 (S_c 1.84) | 1.04 | 1.11 | 1.14 | 1.30 | fails (not all grids at S_c 0.50) | no | 313 | 1.90 | 1.01 | fails (at S_c 1.84) | 0.00 % (0.00 %) | 1 m: 1.84 |
| Nonlinear split model on the lidar's network less its cells under A_min | control | 1.02 | 1.02 | 1.04 | 1.01 | 1.02 | holds | yes | 220 | 0.95 | 0.96 | holds | 0.82 % (0.86 %) |  |
| Plain AD | reused from Addendum 36, not rerun | 19.9 | 12.3 | 7.37 | 4.55 | 4.37 | fails | no | 7,980 | 9.08 | too few crests (16 cells) | fails |  |  |
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | reused from Addendum 36, not rerun | 0.92 | 0.97 | 1.02 | 1.10 | 1.19 | holds | no | 333 | 1.94 | 1.02 | fails |  |  |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | reused from Addendum 36, not rerun | 0.90 | 0.96 | 1.04 | 1.08 | 1.20 | fails | no | 413 | 2.44 | 1.02 | fails |  |  |
| Linear split model on the lidar's network | reused from Addendum 36, not rerun | 1.08 | 1.10 | 1.16 | 1.14 | 1.07 | holds | no | 402 | 2.01 | 1.02 | fails |  |  |
| Real landscape (lidar) | reference | 0.99 | 0.92 | 1.04 | 1.12 | 1.21 |  |  | 273 | 1.00 | 1.00 |  |  |  |

Table 1 notes. F-2: the ratio varies by less than 20 % from 1 to 8 m and is within 20 % of 1 at 1 m. F-5: gradient and crest curvature both within 10 % of the lidar's at 1 m. A value with "(S_c ...)" is from a surface that stopped at that S_c, not at 0.50; the F-2 and F-5 entries on those rows are printed by the rule but are not verdicts on the model. The linear rows are Addendum 36's stored surfaces, not rerun. The nonlinear split control is not cell for cell with Addendum 36's linear split control: it leaves out the network cells under A_min (347 of 20,995 at 1 m).

![Figure 1](figures/a37/fig1_steepness_vs_grid.png)

**Figure 1.** *What it shows:* With nonlinear creep, Hergarten's fix at A_c = 5,000 m² gives ratios of 1.15, 1.20 and 1.27 at 2, 4 and 8 m, above its linear version (0.97, 1.02, 1.10) by about 0.17 at each grid. The 1 m point (gray) is from a surface stopped at S_c 1.17 and is not a result at S_c 0.50. The nonlinear split model stays at 1.01 to 1.04.

- **A_c = 5,000 m², 2 to 8 m:** 1.15, 1.20, 1.27. Largest ÷ smallest 1.11. All three are above the lidar's own spread (0.92 to 1.12); 4 m sits at the edge of the 20 % band and 8 m is outside it.
- **A_c = 10,000 m², 2 to 8 m:** 1.04, 1.11, 1.14. Largest ÷ smallest 1.10. All inside the 20 % band.
- **Linear version, 2 to 8 m:** 0.97, 1.02, 1.10 (1.13) and 0.96, 1.04, 1.08 (1.12).
- So on the three grids that finished, nonlinear creep does not change how the ratio moves with grid size; it raises the level, more at 5,000 m² than at 10,000 m². I have not found why.
- **F-2 cannot be judged**, because it needs the 1 m value at S_c 0.50.
- On the split network's cells only, and by the median, the same pattern holds (Table 2).

**Table 2.**

| run | on the split network's cells only: 1 m | 2 m | 4 m | 8 m | median of S·A^m ÷ k_s: 1 m | 2 m | 4 m | 8 m | cells with S ≤ 0 dropped: 1 m | 2 m | 4 m | 8 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 0.95 | 1.22 | 1.30 | 1.36 | 1.04 | 1.39 | 1.41 | 1.45 | 99 of 12,125 | 66 of 5,747 | 12 of 2,775 | 1 of 1,369 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 0.87 | 1.09 | 1.16 | 1.22 | 0.91 | 1.25 | 1.29 | 1.33 | 83 of 12,125 | 80 of 5,747 | 11 of 2,775 | 1 of 1,369 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 178 of 12,125 | 134 of 5,747 | 55 of 2,775 | 16 of 1,369 |
| Plain AD | 20.4 | 12.9 | 7.81 | 4.83 | 18.7 | 11.9 | 7.02 | 4.19 | 910 of 12,125 | 266 of 5,747 | 29 of 2,775 | 0 of 1,369 |
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | 0.93 | 1.03 | 1.08 | 1.14 | 1.02 | 1.09 | 1.13 | 1.17 | 76 of 12,125 | 35 of 5,747 | 5 of 2,775 | 0 of 1,369 |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | 0.90 | 0.99 | 1.06 | 1.12 | 0.95 | 1.03 | 1.09 | 1.09 | 64 of 12,125 | 39 of 5,747 | 2 of 2,775 | 0 of 1,369 |
| Linear split model on the lidar's network | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 180 of 12,125 | 155 of 5,747 | 55 of 2,775 | 19 of 1,369 |

### 3.3 Figure 2 and Table 3: hillslopes

![Figure 2](figures/a37/fig2_hillslopes.png)

**Figure 2.** *What it shows:* At 1 m the nonlinear split model has 0.95 × the lidar's hillslope gradient and 0.96 × its crest curvature, inside the 10 % box. The linear models have the crest curvature right and about twice the gradient. Hergarten's fix with nonlinear creep (gray) is from a surface stopped at S_c 1.17, where its gradient is 1.49 ×.

**Table 3.**

| run | hillslope gradient ÷ lidar: 1 m | 2 m | 4 m | 8 m | study-area cells with A ≥ A_c: 1 m | 2 m | 4 m | 8 m | at the clip, excluding cells beside a channel or held cell (all cells): 1 m | 2 m | 4 m | 8 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1.49 (S_c 1.17) | 1.01 | 1.01 | 1.02 | 0.82 % | 1.55 % | 3.10 % | 5.95 % | 0.00 % (0.00 %) | 0.0020 % (0.0021 %) | 0.00 % (0.00 %) | 0.00 % (0.00 %) |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1.90 (S_c 1.84) | 1.03 | 1.03 | 1.04 | 0.60 % | 1.15 % | 2.20 % | 4.37 % | 0.00 % (0.00 %) | 0.0003 % (0.0003 %) | 0.00 % (0.00 %) | 0.00 % (0.00 %) |
| Nonlinear split model on the lidar's network less its cells under A_min | 0.95 | 0.95 | 0.94 | 0.94 |  |  |  |  | 0.82 % (0.86 %) | 1.38 % (1.45 %) | 0.13 % (0.21 %) | 0.07 % (0.15 %) |
| Plain AD | 9.08 | 5.90 | 3.65 | 2.21 |  |  |  |  |  |  |  |  |
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | 1.94 | 1.93 | 1.91 | 1.91 | 0.82 % | 1.55 % | 3.10 % | 5.95 % |  |  |  |  |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | 2.44 | 2.42 | 2.42 | 2.37 | 0.60 % | 1.15 % | 2.20 % | 4.37 % |  |  |  |  |
| Linear split model on the lidar's network | 2.01 | 2.01 | 2.00 | 1.96 |  |  |  |  |  |  |  |  |

- **At 2, 4 and 8 m, at S_c 0.50,** Hergarten's fix with nonlinear creep has a hillslope gradient of 1.01 to 1.02 × the lidar's (A_c = 5,000 m²) and 1.03 to 1.04 × (10,000 m²). The control has 0.94 to 0.95 ×. These use the coarse-grid route (the surface brought to the 1 m lattice and divided by the same grid's lidar treated alike). Crest curvature is measured only at 1 m.
- **At 1 m it is unfinished.** At S_c 1.17 the gradient is 1.49 ×, down from the linear version's 1.94 ×, and still falling with S_c. Crest curvature is 1.01 ×.
- **Relief.** At 2 to 8 m: 265 to 269 m (A_c = 5,000 m²) and 238 to 248 m (10,000 m²); lidar 271 to 273 m; control 215 to 216 m. At 1 m the control has 220 m.
- **Cells at the slope limit.** Hergarten's fix with nonlinear creep: none at 4 and 8 m, 0.002 % at 2 m. Control: 0.07 %, 0.13 %, 1.38 %, 0.82 % at 8, 4, 2, 1 m (excluding cells beside a channel or held cell). The control at 2 m is over the 1 % line.
- **F-5:** holds for the control. Cannot be judged for Hergarten's fix with nonlinear creep.

## 4. The planner's expectations

1. **Converges at A_c = 5,000 m² with a ratio near the linear version's (0.92 to 1.10): not shown, and the second half does not hold on the grids that finished.** From 2 to 8 m the ratio changes by 1.11 ×, like the linear version, but it is 1.15 to 1.27, not 0.97 to 1.10. No 1 m value.
2. **Hillslope gradient moves to near the control's, and F-5 is met if the control meets it: holds on the coarse grids, open at 1 m.** At 2 to 8 m the gradient is 1.01 to 1.02 × against the control's 0.94 to 0.95 ×. The control meets F-5. The 1 m test was not reached.
3. **Nearly the same surface as the control at 1 m: open at 1 m; on the coarse grids the gradient agrees and the relief does not.** At 2 m the gradients are within 7 % of each other, but the relief is 267 m against 216 m (24 % apart).
4. **The 1 m solve is the hardest: holds for cost, not shown for convergence.** No 1 m step failed. The time per Newton iteration rose from about 160 s at the top of the ladder to 540 s at S_c 1.17, because the linear solver needed more inner iterations as slopes neared S_c. No grid stopped for a reason of the model, so there are no clipped-cell locations to report.

## 5. Where it is weak

- **The main question has no 1 m answer.** F-2 and F-5 both need it. Steps left: 0.88, 0.66, 0.50 for A_c = 5,000 m²; 1.33, 0.96, 0.69, 0.50 for 10,000 m². The last steps took 1.1 to 2.4 hours each and were getting slower, so I estimate 10 to 15 core-hours for 5,000 m² and 15 to 20 for 10,000 m². The runs restart from their last accepted surfaces.
- **The 0.17 offset in the ratio is not explained.** It could be a property of the model (creep taking a different share of the load on cells near A_c) or of the measure on these surfaces. I did not test either.
- **My first estimate of the cost was wrong by a factor of about 4 for the 1 m Hergarten solves.** I scaled from the split model's 76 s per iteration; the system with incision takes about 350 s with the direct solver. The first round also spent 9 core-hours on 1 m jobs that paste a37-2 then set aside.
- **The 1 m Hergarten solves used a different linear solver** (the package's GMRES option) than every other solve. At 2 m the two gave the same surface to 2e-11 m, and the acceptance test is on the true residual, but it was not compared at 1 m.
- **The control is not the one the directive named.** It leaves out network cells under A_min, so it is not cell for cell with Addendum 36's linear split control. Paste a37-2 made this the control.
- **The control at 2 m has 1.38 % of cells at the slope limit,** over the 1 % line of directive 1.2, though Newton converged.
- **Coarse-grid gradients go through a resampling to 1 m.** They are comparable across models on one grid; I would not lean on the second decimal.
- **The steepness measure itself moves by 21 % across grids on the lidar** (0.99, 0.92, 1.04, 1.12), as in Addendum 36.

## 6. Paste a37-3: the 1 m run resumed, and steepness by drainage-area bin (16 December)

Paste a37-3 is quoted in 6.6. Nothing above this section was changed. The updated figures are new files (`fig1_steepness_vs_grid_a37_3.png`, `fig2_hillslopes_a37_3.png`); the 14 December figures are untouched.

### 6.1 Summary

1. **The 1 m run did not reach S_c 0.50.** It stopped at S_c 0.665 when the 20 core-hour guard ended the job, part way through the solve at 0.50. So the 1 m point is still not a result at S_c 0.50, and it stays gray in the figures.
2. **One step failed at 1 m and passed after one halving.** The step from 0.884 to 0.665 failed in the line search; 0.884 to 0.766 and then 0.766 to 0.665 were accepted. No stop here is a property of the model.
3. **At S_c 0.665 the 1 m ratio is 1.00** (it was 0.93 at S_c 1.17; the linear version is 0.92). The hillslope gradient is 1.18 × the lidar's (1.49 × at S_c 1.17) and the crest curvature 0.98 ×.
4. **F-2 and F-5 still cannot be judged.** Printed by the rule at S_c 0.665, both fail (6.3).
5. **The area bins show the pattern Hergarten describes.** At A_c = 5,000 m², on every grid, the nonlinear runs are below the linear ones in the lowest bin (by 0.11 to 0.26) and above them in the three higher bins (by 0.06 to 0.25).
6. **Cost: 20.0 core-hours for the solve, 0.25 for the measures.** About half of the 20 produced no accepted surface (6.5).

### 6.2 Item 1: the resumed solve

Estimate printed before the run: 14 to 18 core-hours, with a note that a stop by the guard before 0.50 was possible. It was too low.

**Table 8. Steps of the resumed 1 m run (A_c = 5,000 m², job 55951661).**

| S_c step | from | rung aimed at (step halvings) | verdict | Newton stop | iterations | iterations with GMRES at its cap | relative residual | mass-balance error | cells at the clip | wall time (h) | core-hours used at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8837 | 1.175 | 0.8837 (0) | accepted | tolerance | 20 | 13 | 8.4e-13 | +7.7e-12 | none | 3.39 | 3.42 |
| 0.6647 | 0.8837 | 0.6647 (0) | failed | line search failed | 36 | 13 | 3.4e-02 | −6.8e-03 | none | 5.32 | 8.74 |
| 0.7664 | 0.8837 | 0.6647 (1) | accepted | tolerance | 16 | 11 | 1.5e-11 | −1.4e-10 | none | 2.59 | 11.33 |
| 0.6647 | 0.7664 | 0.6647 (0) | accepted | tolerance | 22 | 17 | 2.9e-11 | −3.0e-10 | none | 3.86 | 15.19 |
| 0.50 | 0.6647 | 0.50 (0) | not finished: the job reached its 20 h limit after 4.8 h in this solve | | | | | | | 4.8 | 20.0 |

- **The guard worked as two rules.** A solve started only if the item's use plus the time of the previous solve was under 20 core-hours; the job's time limit was 20 h on one CPU. The solve at 0.50 started at 15.19 (15.19 + 3.86 = 19.05) and was cut off by the time limit.
- **The failed step.** From 0.884 straight to 0.665 the line search shortened its step in 30 of 36 iterations, down to 1e-4, and stopped at a relative residual of 3.4e-2. The same rung at 2 m was accepted in 18 iterations. With the step halved, both halves converged with full Newton steps throughout.
- **The linear solver is at its cap most of the time.** GMRES ran to its limit of 600 inner iterations in 41 of the 58 Newton iterations of the three accepted steps. Those steps are inexact, but the acceptance test is on the true residual, and all three converged to tolerance.
- **Time per Newton iteration** is now 580 to 630 s. That is slower than the 350 s I noted for the direct solver on this system (section 5). GMRES was the faster choice at large S_c; it no longer is.
- **The cut-off solve left no record.** The process could not write its end state, so I set the record's status, last accepted S_c and time by hand (`solve2/H5000_dx1.json`, field `item_guard`). The surface at 0.665 was saved when it was accepted.

### 6.3 Item 2: Tables 1 and 3 and Figures 1 and 2 again

Only the first row changed. The other rows are repeated from section 3 so the table reads alone.

**Table 1 (updated).**

| run | role | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | F-2 | within the lidar's spread (0.92 to 1.12) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | crest curvature ÷ lidar at 1 m | F-5 | cells at the clip at 1 m, excluding those beside a channel or held cell (all cells) | last accepted S_c where a grid stopped early |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | primary | 1.00 (S_c 0.665) | 1.15 | 1.20 | 1.27 | 1.27 | fails (not all grids at S_c 0.50) | no | 263 | 1.18 | 0.98 | fails (at S_c 0.665) | 0.00 % (0.00 %) | 1 m: 0.665 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | sensitivity (1 m not resumed) | 0.88 (S_c 1.84) | 1.04 | 1.11 | 1.14 | 1.30 | fails (not all grids at S_c 0.50) | no | 313 | 1.90 | 1.01 | fails (at S_c 1.84) | 0.00 % (0.00 %) | 1 m: 1.84 |
| Nonlinear split model on the lidar's network less its cells under A_min | control | 1.02 | 1.02 | 1.04 | 1.01 | 1.02 | holds | yes | 220 | 0.95 | 0.96 | holds | 0.82 % (0.86 %) |  |
| Plain AD | reused from Addendum 36, not rerun | 19.9 | 12.3 | 7.37 | 4.55 | 4.37 | fails | no | 7,980 | 9.08 | too few crests (16 cells) | fails |  |  |
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | reused from Addendum 36, not rerun | 0.92 | 0.97 | 1.02 | 1.10 | 1.19 | holds | no | 333 | 1.94 | 1.02 | fails |  |  |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | reused from Addendum 36, not rerun | 0.90 | 0.96 | 1.04 | 1.08 | 1.20 | fails | no | 413 | 2.44 | 1.02 | fails |  |  |
| Linear split model on the lidar's network | reused from Addendum 36, not rerun | 1.08 | 1.10 | 1.16 | 1.14 | 1.07 | holds | no | 402 | 2.01 | 1.02 | fails |  |  |
| Real landscape (lidar) | reference | 0.99 | 0.92 | 1.04 | 1.12 | 1.21 |  |  | 273 | 1.00 | 1.00 |  |  |  |

![Figure 1, updated](figures/a37/fig1_steepness_vs_grid_a37_3.png)

**Figure 1 (updated).** *What it shows:* The 1 m point of Hergarten's fix with nonlinear creep (gray) is now 1.00, from a surface stopped at S_c 0.665. It is still not a result at S_c 0.50. The other points are unchanged.

**Table 3 (updated).**

| run | hillslope gradient ÷ lidar: 1 m | 2 m | 4 m | 8 m | study-area cells with A ≥ A_c: 1 m | 2 m | 4 m | 8 m | at the clip, excluding cells beside a channel or held cell (all cells): 1 m | 2 m | 4 m | 8 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1.18 (S_c 0.665) | 1.01 | 1.01 | 1.02 | 0.82 % | 1.55 % | 3.10 % | 5.95 % | 0.00 % (0.00 %) | 0.0020 % (0.0021 %) | 0.00 % (0.00 %) | 0.00 % (0.00 %) |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1.90 (S_c 1.84) | 1.03 | 1.03 | 1.04 | 0.60 % | 1.15 % | 2.20 % | 4.37 % | 0.00 % (0.00 %) | 0.0003 % (0.0003 %) | 0.00 % (0.00 %) | 0.00 % (0.00 %) |
| Nonlinear split model on the lidar's network less its cells under A_min | 0.95 | 0.95 | 0.94 | 0.94 |  |  |  |  | 0.82 % (0.86 %) | 1.38 % (1.45 %) | 0.13 % (0.21 %) | 0.07 % (0.15 %) |
| Plain AD | 9.08 | 5.90 | 3.65 | 2.21 |  |  |  |  |  |  |  |  |
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | 1.94 | 1.93 | 1.91 | 1.91 | 0.82 % | 1.55 % | 3.10 % | 5.95 % |  |  |  |  |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | 2.44 | 2.42 | 2.42 | 2.37 | 0.60 % | 1.15 % | 2.20 % | 4.37 % |  |  |  |  |
| Linear split model on the lidar's network | 2.01 | 2.01 | 2.00 | 1.96 |  |  |  |  |  |  |  |  |

![Figure 2, updated](figures/a37/fig2_hillslopes_a37_3.png)

**Figure 2 (updated).** *What it shows:* At S_c 0.665 Hergarten's fix with nonlinear creep (gray) has 1.18 × the lidar's hillslope gradient and 0.98 × its crest curvature at 1 m. It was at 1.49 × and 1.01 × when stopped at S_c 1.17. It is outside the 10 % box on gradient.

**F-2 for this run: cannot be judged; fails as printed.** With the 1 m value at S_c 0.665, largest ÷ smallest is 1.27 (limit 1.20); the 1 m value itself is within 20 % of 1.

- The 1 m ratio rose from 0.93 to 1.00 as S_c fell from 1.17 to 0.665. I have no 1 m value below 0.665.
- For F-2 to hold with the 8 m value at 1.27, the 1 m value at S_c 0.50 would have to be 1.06 or more.
- On the split network's cells only the 1 m ratio is 1.02, and by the median 1.14 (2 m: 1.22 and 1.39).

**F-5 for this run: cannot be judged; fails as printed.** At S_c 0.665 the gradient is 1.18 × (outside 10 %) and the crest curvature 0.98 × (inside; 68 % range 0.90 to 0.99, 1,218 crest cells).

- The gradient is still falling with S_c: 1.94 × (linear), 1.49 × (S_c 1.17), 1.18 × (S_c 0.665). At 2, 4 and 8 m it is 1.01 to 1.02 × at S_c 0.50.
- Relief at 1 m is 263 m (lidar 273 m; 2 to 8 m: 265 to 269 m). Against the control at 1 m: relief 1.19 ×, gradient 1.24 ×, crest curvature 1.03 ×, with the control at S_c 0.50 and this run at 0.665.
- No cell is at the slope limit; the largest slope is 0.984 S_c.

### 6.4 Item 3: steepness ratio by drainage-area bin

No new solve. The form is Table 1's (the mean of ln S + m ln A at m = 0.33, divided by U/K₀; study-area cells that are not held; cells with S ≤ 0 dropped), on cells with A ≥ A_c, in four bins of drainage area. The lower edge of a bin is included and the upper edge is not. The three upper bins pooled give Table 1's ratio exactly; the script checks this. Grids are included where the nonlinear run reached S_c 0.50, plus the 1 m run of item 1 at S_c 0.665. A_c = 10,000 m² at 1 m is left out (stopped at S_c 1.84).

**Table 7a. A_c = 5,000 m².**

| δ (m) | creep law | 5,000 to 10,000 m² | 10,000 to 30,000 m² | 30,000 to 100,000 m² | 100,000 m² and over | all cells with A ≥ 10,000 m² (Table 1) | cells per bin (cells with S ≤ 0 dropped) |
|---|---|---|---|---|---|---|---|
| 1 | linear diffusion | 1.20 | 0.99 | 0.93 | 0.83 | 0.92 | 4,328 (56); 5,011 (56); 2,864 (19); 4,250 (1) |
| 1 | nonlinear creep (S_c 0.665) | 1.09 | 1.10 | 0.99 | 0.89 | 1.00 | 4,328 (65); 5,011 (79); 2,864 (47); 4,250 (1) |
| 1 | nonlinear − linear | −0.11 | +0.11 | +0.07 | +0.06 | +0.08 | |
| 2 | linear diffusion | 1.37 | 0.98 | 1.03 | 0.93 | 0.97 | 2,032 (11); 2,502 (33); 1,292 (2); 1,953 (0) |
| 2 | nonlinear creep | 1.12 | 1.14 | 1.24 | 1.10 | 1.15 | 2,032 (11); 2,502 (50); 1,292 (16); 1,953 (0) |
| 2 | nonlinear − linear | −0.24 | +0.17 | +0.21 | +0.17 | +0.18 | |
| 4 | linear diffusion | 1.22 | 1.03 | 1.06 | 0.98 | 1.02 | 1,134 (4); 1,249 (4); 682 (1); 844 (0) |
| 4 | nonlinear creep | 1.03 | 1.16 | 1.30 | 1.18 | 1.20 | 1,134 (9); 1,249 (11); 682 (1); 844 (0) |
| 4 | nonlinear − linear | −0.19 | +0.13 | +0.23 | +0.20 | +0.18 | |
| 8 | linear diffusion | 1.44 | 1.07 | 1.14 | 1.11 | 1.10 | 498 (1); 665 (0); 307 (0); 397 (0) |
| 8 | nonlinear creep | 1.18 | 1.19 | 1.38 | 1.33 | 1.27 | 498 (2); 665 (1); 307 (0); 397 (0) |
| 8 | nonlinear − linear | −0.26 | +0.11 | +0.25 | +0.22 | +0.17 | |

**Table 7b. A_c = 10,000 m².** The bin from A_c to 10,000 m² has no cells, because A_c is 10,000 m².

| δ (m) | creep law | 10,000 to 30,000 m² | 30,000 to 100,000 m² | 100,000 m² and over | all cells with A ≥ 10,000 m² (Table 1) | cells per bin (cells with S ≤ 0 dropped) |
|---|---|---|---|---|---|---|
| 2 | linear diffusion | 1.16 | 0.92 | 0.79 | 0.96 | 2,502 (35); 1,292 (4); 1,953 (0) |
| 2 | nonlinear creep | 1.18 | 1.10 | 0.85 | 1.04 | 2,502 (59); 1,292 (20); 1,953 (1) |
| 2 | nonlinear − linear | +0.02 | +0.18 | +0.06 | +0.07 | |
| 4 | linear diffusion | 1.25 | 0.95 | 0.84 | 1.04 | 1,249 (2); 682 (0); 844 (0) |
| 4 | nonlinear creep | 1.25 | 1.14 | 0.91 | 1.11 | 1,249 (10); 682 (1); 844 (0) |
| 4 | nonlinear − linear | −0.01 | +0.18 | +0.07 | +0.07 | |
| 8 | linear diffusion | 1.22 | 1.01 | 0.92 | 1.08 | 665 (0); 307 (0); 397 (0) |
| 8 | nonlinear creep | 1.20 | 1.21 | 1.00 | 1.14 | 665 (1); 307 (0); 397 (0) |
| 8 | nonlinear − linear | −0.02 | +0.20 | +0.08 | +0.06 | |

What the bins show:

- **A_c = 5,000 m², 2 to 8 m (both at S_c 0.50): the predicted pattern, on every grid.** In the lowest bin the nonlinear runs are below the linear ones by 0.19 to 0.26. In the three higher bins they are above by 0.11 to 0.25.
- **A_c = 5,000 m², 1 m (nonlinear at S_c 0.665): the same signs, smaller.** −0.11 in the lowest bin; +0.06 to +0.11 above it.
- **A_c = 10,000 m²: the lowest bin does not exist, so the first half of the prediction cannot be read.** In the bin next above A_c (10,000 to 30,000 m²) the two versions agree (−0.02 to +0.02). In the higher bins the nonlinear runs are above by 0.06 to 0.20.
- **In both cases the bin just above A_c is where the nonlinear run gains least or loses,** and the gain is larger farther down the network. That is the sense of Hergarten's remark (2020, p. 374).
- **"Flattened" here means against the linear version, not below 1.** In the lowest bin the linear runs are at 1.20 to 1.44 and the nonlinear ones at 1.03 to 1.18.
- **The offset in Table 1 is the higher bins' gain.** Table 1 uses cells with A ≥ 10,000 m², which leaves out the lowest bin at A_c = 5,000 m². Its offset of 0.17 to 0.18 (2 to 8 m) is the pooled value of the three higher bins.
- **The bins are not a test of cause.** As the paste directs, I did not test further. The table does not show that small channels carry less of the load, only that their steepness moved the way the remark says.

### 6.5 Where it is weak

- **Still no 1 m answer at S_c 0.50.** One rung is left (0.665 to 0.50). At 2 m that rung needed one halving.
- **My estimate was wrong again.** I printed 14 to 18 core-hours for three rungs; 20 bought two. I scaled Newton iterations from 2 m by 1.2; at 1 m the rungs took 20, 16 + 22 and (unfinished) against 15, 18 and 22 + 9 + 10, and one attempt failed.
- **About half the 20 core-hours left no accepted surface:** 5.3 h in the failed step from 0.884 to 0.665, and 4.8 h in the solve at 0.50 that the time limit cut off.
- **To finish, I would change the linear solver, and that needs your word.** The paste said the same GMRES. GMRES now hits its cap in most iterations and takes about 600 s per Newton iteration; the direct solver took about 350 s on this system. My estimate for the last rung with GMRES is 8 to 15 core-hours (one halving, 20 to 25 iterations per half, or more if the first try fails as at 2 m). With the direct solver it might be 5 to 9. I have not timed the direct solver at this S_c, and my two earlier estimates here were both low.
- **The 1 m bin values are at S_c 0.665,** beside 2 to 8 m values at 0.50. They agree in sign with the other grids but should not be compared in size.
- **Only the last accepted surface of each run is kept.** So I cannot give the 1 m ratio or gradient at the steps between S_c 1.17 and 0.665, or the 2 m values at S_c 0.665 for a like-for-like comparison.
- **The run record's end state was written by hand** (6.2).
- **Hergarten's page 374 is cited from the paste.** I did not open the paper.

### 6.6 Paste a37-3, choices and run record

Paste a37-3, as received:

> Paste a37-3 (planner, 15 Dec): finish A37 at 1 m for A_c = 5,000 m², plus one free diagnostic.
>
> 1. Resume Hergarten's fix with nonlinear creep, A_c = 5,000 m², 1 m, from its last accepted surface (S_c 1.175), on the same a37-2 ladder (remaining rungs 0.88, 0.66, 0.50, with halving), same GMRES solver and acceptance rule. New guard: 20 core-hours for this item. Print the estimate first. Do not resume A_c = 10,000 m² at 1 m.
> 2. When it reaches 0.50 (or stops), remeasure and update Table 1, Table 3, Figure 1 and Figure 2: the 1 m point becomes a result, no longer gray. Give F-2 and F-5 for this run.
> 3. Diagnostic, no new solves: for Hergarten's fix with linear diffusion and with nonlinear creep (both A_c, every grid that reached S_c 0.50, and the 1 m run from item 1), report the channel steepness ratio in drainage-area bins on cells with A >= A_c: A_c to 1e4, 1e4 to 3e4, 3e4 to 1e5, >= 1e5 m² (cell counts too). Same fixed-concavity form as Table 1. Context: Hergarten (2020, p. 374, Discussion) says diffusion reaching into the fluvial domain flattens small channels, which are then less efficient, so larger rivers steepen to compensate. If that explains the 0.17 offset, the nonlinear runs should sit below the linear ones in the lowest bin and above them in the higher bins. Report what the bins show; do not test further.
> 4. Report as section 6 of the A37 report; earlier sections unchanged except a pointer line at the top. Commit on v2.3-tiles; never merge or tag. Stop.

Choices:

1. **The guard (item 1).** Its own ledger for this item. A solve starts only if the item's use plus the previous solve's time is under 20 core-hours; the job's time limit is 20 h on one CPU, so the item cannot bill more than 20. The measures job is counted apart (0.25 core-hours).
2. **The 1 m point stays gray (item 2).** The paste's "no longer gray" was for a run that reached 0.50. This one did not.
3. **New figure files and a new table file** (suffix `_a37_3`), so that sections 1 to 5 still show what was delivered. The 14 December records of the 1 m run and its measures are kept in `solve2/before_a37_3/`, `measure/before_a37_3/` and `post/before_a37_3/`.
4. **Bin edges (item 3):** lower edge included, upper edge excluded. For A_c = 10,000 m² the first bin is empty.
5. **Grids in the bins:** a linear row is shown only where its nonlinear pair is shown.
6. **A value in a bin needs at least 3 cells with S > 0.** Every bin shown has at least 307.

Scripts: `a37_solve.py` (options `--item-guard`, `--ledger-sub`), `a37_common.py` (ledger directory as an argument), `a37_measure.py` (ledger directory from the environment), `a37_post.py` (optional output suffix), and the new `a37_bins.py`. Job scripts `a37_3_H5000_1m.sbatch` and `a37_3_post.sbatch` in `$SCRATCH/lemcvt_jobs/a37/`. Records: `<run>/solve2/H5000_dx1.json` and `_last.npz`, `<run>/measure/dx1.json`, `<run>/post/tables_a37_3.*`, `<run>/post/bins.json` and `bins.md`, `<run>/ledger_a37_3/`.

| job | what | state | elapsed | CPUs | core-seconds |
|---|---|---|---|---|---|
| 55951661 | 1 m resume, A_c 5,000 | ended by its time limit (the guard) | 20:00:11 | 1 | 72,011 |
| 55951766 | 1 m measures, tables, figures, bins | completed | 0:07:26 | 2 | 892 |

Total 72,903 core-seconds = 20.3 core-hours by `sacct`; with the 37.4 of 14 December, Addendum 37 has used 57.7. On a login node (seconds each): a trial of the bin script on the 8 and 4 m grids, and the tables and figures made again after the record's end state was set.

## 7. Paste a37-4: the 1 m run finished at S_c 0.50 (16 December)

Paste a37-4 is quoted in 7.5. Sections 1 to 6 are unchanged. The updated figures are new files (suffix `_a37_4`).

### 7.1 Summary

1. **The 1 m run reached S_c 0.50.** The step from 0.665 was accepted on the first try with the direct solver: 26 Newton iterations, 3.4 core-hours of the 15 allowed. The 1 m point is now a result.
2. **F-2 holds, by a hair.** The ratio is 1.06, 1.15, 1.20, 1.27 at 1, 2, 4, 8 m. Largest ÷ smallest is 1.198 against the limit of 1.20.
3. **F-5 holds.** At 1 m the hillslope gradient is 1.01 × the lidar's and the crest curvature 0.92 ×.
4. **The grid dependence is the linear version's; the level is higher.** Largest ÷ smallest is 1.20 against 1.19 for linear diffusion. The ratio is above the linear version's by 0.14 at 1 m and 0.17 to 0.18 at 2 to 8 m.
5. **The area bins at 1 m now match the coarser grids:** −0.20 in the lowest bin, +0.12 to +0.18 in the higher ones.
6. **Cost: 3.6 core-hours** (solve 3.4, measures 0.2). Addendum 37 in total: 61.3.

### 7.2 The solve

Estimate printed before the run: 3 to 4 core-hours if the step was accepted directly, 7 to 14.5 if it failed first and passed in two halves. It was accepted directly.

**Table 9. The last step of the 1 m run (A_c = 5,000 m², job 56066561).**

| S_c step | from | linear solver | verdict | Newton stop | iterations | relative residual | mass-balance error | cells at the clip, excluding those beside a channel or held cell (all cells) | largest slope ÷ S_c | wall time (h) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.50 | 0.6647 | direct | accepted | tolerance | 26 | 8.3e-14 | +6.7e-16 | 79 of 3,067,335 (81 of 3,145,265) | 1.016 | 3.35 |

- **Newton.** The line search shortened the step in 13 of the first 17 iterations (down to 0.008) and took full steps in the last 9.
- **Time per Newton iteration: 465 s** with the direct solver, against 580 to 630 s for GMRES at its cap in section 6. So 1.3 × faster here, not the near 2 × I first suggested.
- **Memory:** 25.5 GB peak of the 31.25 GB asked.
- **The whole 1 m run:** 15 solves, one not accepted (0.884 to 0.665, passed after one halving), 211 Newton iterations, 26.5 hours of solve time over three jobs. Steps down to 0.665 used GMRES; the last used the direct solver. Each step's solver is in the record.
- **81 cells are at the slope limit** (slope above 0.99 S_c), where the creep law follows its tangent. That is 0.0026 % of cells, far under the 1 % line.

### 7.3 Tables 1, 3 and 7a and Figures 1 and 2 again

Only the first row of Tables 1 and 3 changed since section 6.

**Table 1 (final).**

| run | role | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | F-2 | within the lidar's spread (0.92 to 1.12) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | crest curvature ÷ lidar at 1 m | F-5 | cells at the clip at 1 m, excluding those beside a channel or held cell (all cells) | last accepted S_c where a grid stopped early |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | primary | 1.06 | 1.15 | 1.20 | 1.27 | 1.20 | holds | no | 260 | 1.01 | 0.92 | holds | 0.0026 % (0.0026 %) |  |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | sensitivity (1 m not resumed) | 0.88 (S_c 1.84) | 1.04 | 1.11 | 1.14 | 1.30 | fails (not all grids at S_c 0.50) | no | 313 | 1.90 | 1.01 | fails (at S_c 1.84) | 0.00 % (0.00 %) | 1 m: 1.84 |
| Nonlinear split model on the lidar's network less its cells under A_min | control | 1.02 | 1.02 | 1.04 | 1.01 | 1.02 | holds | yes | 220 | 0.95 | 0.96 | holds | 0.82 % (0.86 %) |  |
| Plain AD | reused from Addendum 36, not rerun | 19.9 | 12.3 | 7.37 | 4.55 | 4.37 | fails | no | 7,980 | 9.08 | too few crests (16 cells) | fails |  |  |
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | reused from Addendum 36, not rerun | 0.92 | 0.97 | 1.02 | 1.10 | 1.19 | holds | no | 333 | 1.94 | 1.02 | fails |  |  |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | reused from Addendum 36, not rerun | 0.90 | 0.96 | 1.04 | 1.08 | 1.20 | fails | no | 413 | 2.44 | 1.02 | fails |  |  |
| Linear split model on the lidar's network | reused from Addendum 36, not rerun | 1.08 | 1.10 | 1.16 | 1.14 | 1.07 | holds | no | 402 | 2.01 | 1.02 | fails |  |  |
| Real landscape (lidar) | reference | 0.99 | 0.92 | 1.04 | 1.12 | 1.21 |  |  | 273 | 1.00 | 1.00 |  |  |  |

![Figure 1, final](figures/a37/fig1_steepness_vs_grid_a37_4.png)

**Figure 1 (final).** *What it shows:* With nonlinear creep, Hergarten's fix at A_c = 5,000 m² gives ratios of 1.06, 1.15, 1.20 and 1.27 from 1 to 8 m, all at S_c 0.50. The line runs beside its linear version's (0.92 to 1.10), higher by 0.14 to 0.18. The nonlinear split model stays at 1.01 to 1.04.

**F-2 for this run: holds, with almost no margin.**

- **Variation:** largest ÷ smallest is 1.268 ÷ 1.058 = 1.198. The limit is 1.20. The linear version has 1.19.
- **At 1 m:** 1.06, within 20 % of 1.
- **How firm:** a change of 0.002 in the 1 m or 8 m value would turn it. The measure itself moves by 21 % across grids on the lidar. I would read this as "the same grid dependence as the linear version", not as a clear pass.
- **Level:** the 4 m value is at the edge of the 20 % band around 1 (1.1996) and the 8 m value is outside it (1.27). The four values are not within the lidar's own spread (0.92 to 1.12).
- **Other forms (Table 2's columns):** on the split network's cells only, 1.09, 1.22, 1.30, 1.36 (1.25 ×); by the median, 1.26, 1.39, 1.41, 1.45 (1.15 ×). Cells with S ≤ 0 dropped at 1 m: 133 of 12,125.

**Table 3 (final).**

| run | hillslope gradient ÷ lidar: 1 m | 2 m | 4 m | 8 m | study-area cells with A ≥ A_c: 1 m | 2 m | 4 m | 8 m | at the clip, excluding cells beside a channel or held cell (all cells): 1 m | 2 m | 4 m | 8 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1.01 | 1.01 | 1.01 | 1.02 | 0.82 % | 1.55 % | 3.10 % | 5.95 % | 0.0026 % (0.0026 %) | 0.0020 % (0.0021 %) | 0.00 % (0.00 %) | 0.00 % (0.00 %) |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1.90 (S_c 1.84) | 1.03 | 1.03 | 1.04 | 0.60 % | 1.15 % | 2.20 % | 4.37 % | 0.00 % (0.00 %) | 0.0003 % (0.0003 %) | 0.00 % (0.00 %) | 0.00 % (0.00 %) |
| Nonlinear split model on the lidar's network less its cells under A_min | 0.95 | 0.95 | 0.94 | 0.94 |  |  |  |  | 0.82 % (0.86 %) | 1.38 % (1.45 %) | 0.13 % (0.21 %) | 0.07 % (0.15 %) |
| Plain AD | 9.08 | 5.90 | 3.65 | 2.21 |  |  |  |  |  |  |  |  |
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | 1.94 | 1.93 | 1.91 | 1.91 | 0.82 % | 1.55 % | 3.10 % | 5.95 % |  |  |  |  |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | 2.44 | 2.42 | 2.42 | 2.37 | 0.60 % | 1.15 % | 2.20 % | 4.37 % |  |  |  |  |
| Linear split model on the lidar's network | 2.01 | 2.01 | 2.00 | 1.96 |  |  |  |  |  |  |  |  |

![Figure 2, final](figures/a37/fig2_hillslopes_a37_4.png)

**Figure 2 (final).** *What it shows:* At 1 m and S_c 0.50, Hergarten's fix with nonlinear creep has 1.01 × the lidar's hillslope gradient and 0.92 × its crest curvature, inside the 10 % box with the nonlinear split model. The linear models have about twice the gradient.

**F-5 for this run: holds.**

- **Gradient:** 1.01 × the lidar's (linear version 1.94 ×; 1.18 × at S_c 0.665). The same value as at 2, 4 and 8 m.
- **Crest curvature:** 0.92 ×, inside 10 % by 0.02. Its 68 % range is 0.72 to 0.96 (1,216 crest cells), so the range reaches well outside the box on the low side. It was 0.98 × at S_c 0.665.
- **Relief:** 260 m (lidar 273 m; 2 to 8 m: 265 to 269 m).
- **Against the control at 1 m, both at S_c 0.50:** gradient 1.07 ×, crest curvature 0.97 ×, relief 1.18 × (260 m against 220 m).

**Table 7a (final). A_c = 5,000 m².** The 1 m rows are new; 2 to 8 m are as in section 6.

| δ (m) | creep law | 5,000 to 10,000 m² | 10,000 to 30,000 m² | 30,000 to 100,000 m² | 100,000 m² and over | all cells with A ≥ 10,000 m² (Table 1) | cells per bin (cells with S ≤ 0 dropped) |
|---|---|---|---|---|---|---|---|
| 1 | linear diffusion | 1.20 | 0.99 | 0.93 | 0.83 | 0.92 | 4,328 (56); 5,011 (56); 2,864 (19); 4,250 (1) |
| 1 | nonlinear creep | 1.00 | 1.13 | 1.11 | 0.95 | 1.06 | 4,328 (58); 5,011 (71); 2,864 (60); 4,250 (2) |
| 1 | nonlinear − linear | −0.20 | +0.14 | +0.18 | +0.12 | +0.14 | |
| 2 | linear diffusion | 1.37 | 0.98 | 1.03 | 0.93 | 0.97 | 2,032 (11); 2,502 (33); 1,292 (2); 1,953 (0) |
| 2 | nonlinear creep | 1.12 | 1.14 | 1.24 | 1.10 | 1.15 | 2,032 (11); 2,502 (50); 1,292 (16); 1,953 (0) |
| 2 | nonlinear − linear | −0.24 | +0.17 | +0.21 | +0.17 | +0.18 | |
| 4 | linear diffusion | 1.22 | 1.03 | 1.06 | 0.98 | 1.02 | 1,134 (4); 1,249 (4); 682 (1); 844 (0) |
| 4 | nonlinear creep | 1.03 | 1.16 | 1.30 | 1.18 | 1.20 | 1,134 (9); 1,249 (11); 682 (1); 844 (0) |
| 4 | nonlinear − linear | −0.19 | +0.13 | +0.23 | +0.20 | +0.18 | |
| 8 | linear diffusion | 1.44 | 1.07 | 1.14 | 1.11 | 1.10 | 498 (1); 665 (0); 307 (0); 397 (0) |
| 8 | nonlinear creep | 1.18 | 1.19 | 1.38 | 1.33 | 1.27 | 498 (2); 665 (1); 307 (0); 397 (0) |
| 8 | nonlinear − linear | −0.26 | +0.11 | +0.25 | +0.22 | +0.17 | |

- **The pattern of section 6.4 now holds on all four grids at S_c 0.50.** Lowest bin: −0.19 to −0.26. Higher bins: +0.11 to +0.25.
- **The 1 m differences grew as S_c fell** from 0.665 to 0.50: −0.11 to −0.20 in the lowest bin, and +0.06 to +0.11 up to +0.12 to +0.18 in the higher bins.
- Table 7b (A_c = 10,000 m²) is unchanged.

### 7.4 The planner's expectations at 1 m, and where it is weak

The four expectations of section 4, now with the 1 m result for A_c = 5,000 m²:

1. **Converges with a ratio near the linear version's (0.92 to 1.10): the first half holds by F-2, barely; the second half does not.** The ratio changes by 1.20 × from 1 to 8 m, as the linear version does (1.19 ×), but it is 1.06 to 1.27.
2. **Hillslope gradient near the control's, and F-5 met: holds.** Gradient 1.01 × against the control's 0.95 ×; both meet F-5.
3. **Nearly the same surface as the control at 1 m: holds for gradient and crest curvature, not for relief.** 1.07 × and 0.97 × the control's; relief 1.18 ×.
4. **The 1 m solve is the hardest: holds.** 26.5 hours of solve time and the only failed step of this model on the second ladder at 1 m; 2 m took 2.2 hours.

Where it is weak:

- **F-2 holds by 0.002.** See 7.3. The verdict would not survive a small change in the measure.
- **The crest curvature is inside the box by 0.02,** with a wide range on the low side.
- **The ratio still rises with grid size,** by about 6 % per doubling (the linear version: the same). Hergarten's fix removes plain AD's strong dependence (4.4 × from 1 to 8 m); it does not make the ratio flat here, with either creep law.
- **A_c = 10,000 m² has no 1 m result** (stopped at S_c 1.84; the paste of 15 December said not to resume it). Its F-2 is not judged.
- **The 1 m run used two linear solvers,** GMRES down to S_c 0.665 and the direct solver for the last step. Every accepted step met the same test on the true residual, so the surface at 0.50 does not depend on the earlier steps' solver beyond being their starting point.
- **My time figure for the direct solver was loose.** I said about 350 s per iteration in section 6.5; before this run I corrected it to 350 to 500 s. It was 465 s.
- **Sections 1 to 6 still carry the earlier 1 m statements** (stopped at S_c 1.17, then 0.665). They are left as delivered; this section is the current one.

### 7.5 Paste a37-4, choices and run record

Paste a37-4, as received:

> Paste a37-4 (planner, 16 Dec): finish the last 1 m step.
> Resume Hergarten's fix with nonlinear creep, A_c = 5,000 m², 1 m, from the accepted S_c 0.665 surface, to S_c 0.50 with halving as before. Use the direct solver (your proposal). Guard: 15 core-hours; print the estimate first. Then remeasure and update Tables 1, 3 and 7a and Figures 1 and 2 (the 1 m point is a result only if it reaches 0.50). Report as section 7. Commit on v2.3-tiles; never merge or tag. Stop.

Choices:

1. **The guard:** as in section 6.6, with its own ledger and a job time limit of 15 h on one CPU.
2. **Memory request 32,000 MB,** so that one CPU is billed. The direct solver's peak on 14 December was 26.1 GB; I checked the job's use once after it started (25.4 GB).
3. **The solve script now writes what it is about to solve before each solve,** and records each step's linear solver. Neither changes a result.
4. **New figure and table files** (suffix `_a37_4`). The section 6 records are kept in `solve2/before_a37_4/`, `measure/before_a37_4/` and `post/before_a37_4/`.

Job scripts `a37_4_H5000_1m.sbatch` and `a37_4_post.sbatch` in `$SCRATCH/lemcvt_jobs/a37/`. Records: `<run>/solve2/H5000_dx1.json` and `_last.npz`, `<run>/measure/dx1.json`, `<run>/post/tables_a37_4.*`, `<run>/post/bins.json` and `bins.md`, `<run>/ledger_a37_4/`.

| job | what | state | elapsed | CPUs | core-seconds |
|---|---|---|---|---|---|
| 56066561 | 1 m, last step, direct solver | completed | 3:23:20 | 1 | 12,200 |
| 56066562 | 1 m measures, tables, figures, bins | completed | 0:07:15 | 2 | 870 |

Total 13,070 core-seconds = 3.6 core-hours by `sacct`. Addendum 37 in total: 37.4 + 20.3 + 3.6 = 61.3 core-hours.

## Appendix A. Formulas as implemented

- **Model.** Steady state, on every cell that is not a held outlet, of 0 = U + ∇·(D ∇z / (1 − (|∇z|/S_c)²)) − c_i (z_i − z_recv(i)) / dL_i, with c_i = K₀ A_i^m √(2A_c)/δ where A_i ≥ A_c and 0 elsewhere. Receivers, areas, held outlets and no-flux faces are Addendum 36's (`a36_common.load_grid`, `Operators`, `coefficients`).
- **Creep.** The package's flux form: on a face between cells i and n the diffusivity is the mean of the two cells' D_eff, with D_eff = D / (1 − (s/S_c)²) and s the cell-center slope from the package's stencil. Tangent clip: above s/S_c = 0.99 the law continues along its tangent (package change N15).
- **Newton.** The package's `newton_solve`: full Jacobian, Armijo backtracking, converged at relative residual ≤ 1e-10 and largest update ≤ 1e-6 m. Cap 60 iterations per step.
- **Acceptance (Addendum 32 rule).** Accepted if Newton converged; accepted and flagged if not converged but relative residual ≤ 1e-5 and |mass error| ≤ 1e-4; otherwise failed. No step in this addendum was flagged.
- **Mass error.** (Total incision + creep flux into held cells) ÷ (U × area of the unknown cells) − 1. For the control: creep flux into channel and held cells ÷ (U × hillslope area) − 1.
- **Cells at the limit.** s/S_c > 0.99. "Excluding" leaves out channel cells (A ≥ A_c, or the network), held cells, and their 4-neighbors.
- **A_min.** (k_s/S_c)^(1/m) = (4.8591/0.5)^(1/0.33) = 983.3 m².
- **First ladder.** S_c = 2.0, 1.0, 0.7, 0.6, 0.55, 0.50, each from the last accepted surface; a failed step stops the grid.
- **Second ladder (paste a37-2).** S_c,0 = 1.5 × the largest gradient of the starting surface over all unknown cells (the solver's slope stencil); then S_c,k = S_c,0 (0.50/S_c,0)^(k/12), k = 1 to 12. A solve that is not accepted is retried at half the step in log S_c from the last accepted surface, up to 4 halvings.
- **Measures.** Channel steepness ratio, its median form and its on-network form: `a36_common.steepness`, unchanged. Hillslope gradient and crest curvature: the scorecard's section 3.4 method (`a34b_measure.hillslope_set`, `a25_common.gradient_sigma`, `a25_common.own_crest_set`; fewer than 50 crest cells gives no curvature value). The 1 m lidar values were checked against the scorecard's stored ones.

## Appendix B. Tests

| test | result | limit |
|---|---|---|
| Linear limit, 8 m (S_c = 10¹², Newton from the lidar, against Addendum 36's solve) | 9.9e-15 of relief | 1e-8 |
| Linear limit, 1 m | 9.0e-13 of relief (4.7e-10 m of 519 m); 2 Newton iterations | 1e-8 |
| 1-D profile, no incision, against the analytic Roering profile | 1.7e-6, 4.3e-7, 1.1e-7, 2.7e-8 at 500, 1,000, 2,000, 4,000 nodes | 1e-6 at the finest |
| Mass check, 8 m, S_c 2.0 | 4.4e-16 | 1e-8 |
| Solver check (paste a37-2 item 5), 1 m | converged in 2 iterations, by the scorecard loop's own call and by this addendum's model object | at most 5 iterations |
| Linear-solver timing, 2 m, first two steps | GMRES against direct: same surface to 2.3e-11 m; 17 s against 44 s per Newton iteration | none set |

The stored Addendum 36 surfaces are float32; the float64 solves made here differ from them by 1.5e-5 m (8 m) and 3.1e-5 m (1 m).

## Appendix C. Run record

Scripts: `reports/v2/scripts/a37_common.py`, `a37_tests.py`, `a37_solve.py`, `a37_solver_check.py`, `a37_measure.py`, `a37_post.py`. Job scripts in `$SCRATCH/lemcvt_jobs/a37/`. Records: `<run>/solve/` (first ladder), `<run>/solve2/` (second ladder), `<run>/start/` (starting gradients), `<run>/tests/`, `<run>/lintime_direct/` and `lintime_gmres/`, `<run>/measure/`, `<run>/post/`.

**Last printed state of the two cancelled 1 m solves (paste a37-2 item 1).** After 2 h 14 min each, neither had finished its first step at S_c 2.0. Both had printed only the linear start: residual 1.2e-13 and 1.0e-13 in the nonlinear system at S_c 10¹², 3.1e-5 m from Addendum 36's stored surface; 26,279 and 19,149 cells with A ≥ A_c.

**Table 6. Starting surfaces (paste a37-2 item 2).**

| starting surface | δ (m) | largest gradient, all cells | 99.9th percentile, all cells | largest, excluding cells beside a channel or held cell | 99.9th percentile, excluding |
|---|---|---|---|---|---|
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | 1 | 10.161 | 3.425 | 8.332 | 3.339 |
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | 2 | 9.452 | 3.482 | 7.208 | 3.333 |
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | 4 | 5.797 | 3.029 | 4.421 | 2.778 |
| Hergarten's fix with linear diffusion, A_c = 5,000 m² | 8 | 4.029 | 2.682 | 3.088 | 2.359 |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | 1 | 16.675 | 4.744 | 12.590 | 4.616 |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | 2 | 12.391 | 4.682 | 9.329 | 4.404 |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | 4 | 8.869 | 4.393 | 6.542 | 3.988 |
| Hergarten's fix with linear diffusion, A_c = 10,000 m² | 8 | 6.126 | 3.997 | 4.540 | 3.394 |
| Linear split model on the lidar's network as it is (dropped control's start) | 1 | 25.469 | 5.389 | 19.473 | 5.270 |
| Linear split model on the lidar's network as it is (dropped control's start) | 2 | 13.271 | 4.346 | 9.132 | 4.074 |
| Linear split model on the lidar's network as it is (dropped control's start) | 4 | 9.569 | 4.171 | 6.593 | 3.699 |
| Linear split model on the lidar's network as it is (dropped control's start) | 8 | 6.630 | 3.877 | 4.580 | 3.168 |
| Linear split model on the lidar's network less its cells under A_min | 1 | 25.517 | 5.419 | 19.508 | 5.293 |
| Linear split model on the lidar's network less its cells under A_min | 2 | 13.970 | 4.546 | 9.589 | 4.299 |
| Linear split model on the lidar's network less its cells under A_min | 4 | 10.012 | 4.357 | 6.870 | 3.881 |
| Linear split model on the lidar's network less its cells under A_min | 8 | 6.671 | 3.971 | 4.606 | 3.224 |

**Table 4. Every continuation step of the surfaces measured.**

| run | δ (m) | ladder | S_c step | rung aimed at (step halvings) | verdict | Newton stop | iterations | relative residual | mass-balance error | at the clip, excluding (all) | wall time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | a37-2 | 15.24 | 15.24 (0) | accepted | tolerance | 5 | 1.0e-13 | -2.0e-15 | 0.00 % (0.00 %) | 779 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | a37-2 | 11.46 | 11.46 (0) | accepted | tolerance | 5 | 1.0e-13 | +2.7e-15 | 0.00 % (0.00 %) | 927 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | a37-2 | 8.624 | 8.624 (0) | accepted | tolerance | 5 | 1.0e-13 | -6.7e-16 | 0.00 % (0.00 %) | 863 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | a37-2 | 6.487 | 6.487 (0) | accepted | tolerance | 9 | 1.0e-13 | -4.3e-15 | 0.00 % (0.00 %) | 1,825 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | a37-2 | 4.879 | 4.879 (0) | accepted | tolerance | 10 | 1.0e-13 | +2.7e-15 | 0.00 % (0.00 %) | 2,356 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | a37-2 | 3.67 | 3.67 (0) | accepted | tolerance | 10 | 1.0e-13 | +1.6e-15 | 0.00 % (0.00 %) | 2,719 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | a37-2 | 2.761 | 2.761 (0) | accepted | tolerance | 10 | 1.1e-13 | -2.6e-15 | 0.00 % (0.00 %) | 3,115 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | a37-2 | 2.076 | 2.076 (0) | accepted | tolerance | 10 | 1.1e-13 | +2.0e-15 | 0.00 % (0.00 %) | 3,486 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | a37-2 | 1.562 | 1.562 (0) | accepted | tolerance | 11 | 1.2e-13 | -2.1e-13 | 0.00 % (0.00 %) | 4,044 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1 | a37-2 | 1.175 | 1.175 (0) | accepted | tolerance | 16 | 1.9e-13 | +6.2e-13 | 0.00 % (0.00 %) | 8,697 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 14.18 | 14.18 (0) | accepted | tolerance | 5 | 7.4e-14 | -2.7e-15 | 0.00 % (0.00 %) | 236 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 10.73 | 10.73 (0) | accepted | tolerance | 4 | 7.6e-14 | +1.6e-15 | 0.00 % (0.00 %) | 190 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 8.119 | 8.119 (0) | accepted | tolerance | 5 | 7.6e-14 | -3.1e-15 | 0.00 % (0.00 %) | 236 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 6.144 | 6.144 (0) | accepted | tolerance | 9 | 7.7e-14 | -2.6e-15 | 0.00 % (0.00 %) | 425 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 4.649 | 4.649 (0) | accepted | tolerance | 10 | 7.7e-14 | +6.7e-16 | 0.00 % (0.00 %) | 472 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 3.518 | 3.518 (0) | accepted | tolerance | 10 | 7.8e-14 | +2.2e-16 | 0.00 % (0.00 %) | 471 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 2.662 | 2.662 (0) | accepted | tolerance | 10 | 8.0e-14 | +4.4e-16 | 0.00 % (0.00 %) | 467 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 2.015 | 2.015 (0) | accepted | tolerance | 10 | 8.4e-14 | -2.4e-15 | 0.00 % (0.00 %) | 472 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 1.525 | 1.525 (0) | accepted | tolerance | 15 | 9.0e-14 | -2.6e-15 | 0.00 % (0.00 %) | 711 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 1.154 | 1.154 (0) | accepted | tolerance | 13 | 1.0e-13 | -3.2e-15 | 0.00 % (0.00 %) | 615 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 0.8731 | 0.8731 (0) | accepted | tolerance | 15 | 1.2e-13 | -2.9e-15 | 0.00 % (0.00 %) | 709 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 0.6607 | 0.6607 (0) | accepted | tolerance | 18 | 1.6e-13 | +1.3e-15 | 0.00 % (0.00 %) | 855 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 0.5 | 0.5 (0) | failed | line search failed | 22 | 8.4e-02 | +6.5e-06 | 0.0020 % (0.0026 %) | 1,061 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 0.5748 | 0.5 (1) | accepted | tolerance | 9 | 1.6e-13 | +2.4e-15 | 0.00 % (0.00 %) | 426 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 2 | a37-2 | 0.5 | 0.5 (0) | accepted | tolerance | 10 | 8.4e-14 | +6.7e-16 | 0.0020 % (0.0021 %) | 473 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 8.696 | 8.696 (0) | accepted | tolerance | 5 | 2.8e-14 | +6.7e-16 | 0.00 % (0.00 %) | 30 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 6.854 | 6.854 (0) | accepted | tolerance | 4 | 2.9e-14 | -6.7e-16 | 0.00 % (0.00 %) | 24 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 5.403 | 5.403 (0) | accepted | tolerance | 5 | 2.9e-14 | -4.4e-16 | 0.00 % (0.00 %) | 30 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 4.258 | 4.258 (0) | accepted | tolerance | 6 | 2.9e-14 | +0.0e+00 | 0.00 % (0.00 %) | 36 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 3.356 | 3.356 (0) | accepted | tolerance | 7 | 3.0e-14 | -1.9e-15 | 0.00 % (0.00 %) | 42 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 2.646 | 2.646 (0) | accepted | tolerance | 9 | 3.0e-14 | +4.4e-16 | 0.00 % (0.00 %) | 53 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 2.085 | 2.085 (0) | accepted | tolerance | 10 | 3.2e-14 | -5.6e-16 | 0.00 % (0.00 %) | 60 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 1.644 | 1.644 (0) | accepted | tolerance | 10 | 3.3e-14 | +2.2e-16 | 0.00 % (0.00 %) | 59 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 1.295 | 1.295 (0) | accepted | tolerance | 10 | 3.6e-14 | +2.2e-16 | 0.00 % (0.00 %) | 59 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 1.021 | 1.021 (0) | accepted | tolerance | 10 | 4.1e-14 | +0.0e+00 | 0.00 % (0.00 %) | 59 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 0.8048 | 0.8048 (0) | accepted | tolerance | 10 | 4.8e-14 | +0.0e+00 | 0.00 % (0.00 %) | 60 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 0.6344 | 0.6344 (0) | accepted | tolerance | 13 | 6.1e-14 | +2.9e-15 | 0.00 % (0.00 %) | 78 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 4 | a37-2 | 0.5 | 0.5 (0) | accepted | tolerance | 21 | 8.3e-14 | +2.2e-15 | 0.00 % (0.00 %) | 126 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 8 | first | 2 |  | accepted | tolerance | 12 | 1.8e-14 | +4.4e-16 | 0.00 % (0.00 %) | 8 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 8 | first | 1 |  | accepted | tolerance | 23 | 2.2e-14 | +2.2e-16 | 0.00 % (0.00 %) | 16 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 8 | first | 0.7 |  | accepted | tolerance | 12 | 2.9e-14 | +1.6e-15 | 0.00 % (0.00 %) | 9 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 8 | first | 0.6 |  | accepted | tolerance | 9 | 3.4e-14 | +6.7e-16 | 0.00 % (0.00 %) | 6 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 8 | first | 0.55 |  | accepted | tolerance | 8 | 3.8e-14 | -1.0e-15 | 0.00 % (0.00 %) | 6 |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 8 | first | 0.5 |  | accepted | tolerance | 8 | 4.3e-14 | +1.1e-15 | 0.00 % (0.00 %) | 6 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1 | a37-2 | 25.01 | 25.01 (0) | accepted | tolerance | 4 | 8.2e-14 | +2.7e-15 | 0.00 % (0.00 %) | 506 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1 | a37-2 | 18.05 | 18.05 (0) | accepted | tolerance | 5 | 8.1e-14 | +0.0e+00 | 0.00 % (0.00 %) | 779 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1 | a37-2 | 13.03 | 13.03 (0) | accepted | tolerance | 7 | 8.2e-14 | -7.7e-15 | 0.00 % (0.00 %) | 1,170 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1 | a37-2 | 9.405 | 9.405 (0) | accepted | tolerance | 10 | 8.2e-14 | -2.3e-15 | 0.00 % (0.00 %) | 1,867 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1 | a37-2 | 6.788 | 6.788 (0) | accepted | tolerance | 10 | 8.2e-14 | -2.9e-15 | 0.00 % (0.00 %) | 2,319 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1 | a37-2 | 4.9 | 4.9 (0) | accepted | tolerance | 10 | 8.1e-14 | -3.4e-15 | 0.00 % (0.00 %) | 2,688 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1 | a37-2 | 3.536 | 3.536 (0) | accepted | tolerance | 10 | 8.2e-14 | +1.8e-15 | 0.00 % (0.00 %) | 2,945 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1 | a37-2 | 2.552 | 2.552 (0) | accepted | tolerance | 11 | 8.4e-14 | -6.7e-16 | 0.00 % (0.00 %) | 4,213 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1 | a37-2 | 1.842 | 1.842 (0) | accepted | tolerance | 12 | 8.9e-14 | +8.2e-15 | 0.00 % (0.00 %) | 5,437 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 18.59 | 18.59 (0) | accepted | tolerance | 5 | 5.7e-14 | -4.4e-16 | 0.00 % (0.00 %) | 222 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 13.75 | 13.75 (0) | accepted | tolerance | 5 | 5.8e-14 | +2.0e-15 | 0.00 % (0.00 %) | 222 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 10.17 | 10.17 (0) | accepted | tolerance | 6 | 5.9e-14 | +1.3e-15 | 0.00 % (0.00 %) | 267 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 7.527 | 7.527 (0) | accepted | tolerance | 9 | 5.9e-14 | +8.9e-16 | 0.00 % (0.00 %) | 400 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 5.569 | 5.569 (0) | accepted | tolerance | 10 | 5.9e-14 | -4.4e-16 | 0.00 % (0.00 %) | 444 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 4.12 | 4.12 (0) | accepted | tolerance | 11 | 5.9e-14 | +2.2e-16 | 0.00 % (0.00 %) | 491 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 3.048 | 3.048 (0) | accepted | tolerance | 10 | 6.0e-14 | -2.1e-15 | 0.00 % (0.00 %) | 446 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 2.255 | 2.255 (0) | accepted | tolerance | 10 | 6.2e-14 | +3.6e-15 | 0.00 % (0.00 %) | 446 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 1.669 | 1.669 (0) | accepted | tolerance | 15 | 6.6e-14 | +2.9e-15 | 0.00 % (0.00 %) | 665 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 1.235 | 1.235 (0) | failed | line search failed | 3 | 3.1e+01 | +2.2e-09 | 0.37 % (0.47 %) | 137 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 1.435 | 1.235 (1) | accepted | tolerance | 9 | 7.0e-14 | +4.4e-16 | 0.00 % (0.00 %) | 401 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 1.235 | 1.235 (0) | accepted | tolerance | 9 | 7.5e-14 | -2.3e-15 | 0.00 % (0.00 %) | 401 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 0.9134 | 0.9134 (0) | accepted | tolerance | 16 | 1.1e-13 | +6.7e-16 | 0.00 % (0.00 %) | 713 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 0.6758 | 0.6758 (0) | accepted | tolerance | 19 | 1.2e-13 | +1.8e-15 | 0.00 % (0.00 %) | 851 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 0.5 | 0.5 (0) | failed | line search failed | 37 | 4.4e-02 | +4.2e-08 | 0.0004 % (0.0004 %) | 1,684 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 0.5813 | 0.5 (1) | accepted | tolerance | 14 | 1.4e-13 | +6.0e-15 | 0.00 % (0.00 %) | 623 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 2 | a37-2 | 0.5 | 0.5 (0) | accepted | tolerance | 13 | 1.3e-13 | +5.3e-15 | 0.0003 % (0.0003 %) | 578 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 4 | first | 2 |  | accepted | tolerance | 16 | 2.5e-14 | -5.6e-16 | 0.00 % (0.00 %) | 94 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 4 | first | 1 |  | accepted | tolerance | 19 | 3.3e-14 | +1.1e-15 | 0.00 % (0.00 %) | 113 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 4 | first | 0.7 |  | accepted | tolerance | 28 | 4.4e-14 | -6.7e-16 | 0.00 % (0.00 %) | 166 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 4 | first | 0.6 |  | accepted | tolerance | 12 | 5.2e-14 | -2.0e-15 | 0.00 % (0.00 %) | 71 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 4 | first | 0.55 |  | accepted | tolerance | 8 | 5.8e-14 | -5.6e-16 | 0.00 % (0.00 %) | 47 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 4 | first | 0.5 |  | accepted | tolerance | 10 | 6.7e-14 | +6.7e-16 | 0.00 % (0.00 %) | 59 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 8 | first | 2 |  | accepted | tolerance | 13 | 1.4e-14 | -5.6e-16 | 0.00 % (0.00 %) | 9 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 8 | first | 1 |  | accepted | tolerance | 28 | 1.8e-14 | -3.3e-16 | 0.00 % (0.00 %) | 20 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 8 | first | 0.7 |  | accepted | tolerance | 17 | 2.3e-14 | +0.0e+00 | 0.00 % (0.00 %) | 12 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 8 | first | 0.6 |  | accepted | tolerance | 13 | 2.7e-14 | -1.0e-15 | 0.00 % (0.00 %) | 9 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 8 | first | 0.55 |  | accepted | tolerance | 8 | 3.1e-14 | +6.7e-16 | 0.00 % (0.00 %) | 6 |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 8 | first | 0.5 |  | accepted | tolerance | 8 | 3.6e-14 | +8.9e-16 | 0.00 % (0.00 %) | 6 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 38.27 | 38.27 (0) | accepted | tolerance | 5 | 5.8e-15 | -6.6e-15 | 0.00 % (0.00 %) | 381 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 26.66 | 26.66 (0) | accepted | tolerance | 5 | 6.0e-15 | -4.1e-15 | 0.00 % (0.00 %) | 383 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 18.57 | 18.57 (0) | accepted | tolerance | 9 | 6.1e-15 | -2.7e-15 | 0.00 % (0.00 %) | 686 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 12.94 | 12.94 (0) | accepted | tolerance | 10 | 6.1e-15 | +1.8e-15 | 0.00 % (0.00 %) | 761 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 9.014 | 9.014 (0) | accepted | tolerance | 10 | 6.0e-15 | -3.6e-15 | 0.00 % (0.00 %) | 758 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 6.28 | 6.28 (0) | accepted | tolerance | 10 | 5.7e-15 | -3.1e-15 | 0.00 % (0.00 %) | 760 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 4.375 | 4.375 (0) | accepted | tolerance | 10 | 5.3e-15 | -3.3e-15 | 0.00 % (0.00 %) | 763 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 3.048 | 3.048 (0) | accepted | tolerance | 11 | 4.5e-15 | -3.8e-15 | 0.00 % (0.0001 %) | 836 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 2.123 | 2.123 (0) | accepted | tolerance | 11 | 3.8e-15 | -1.7e-15 | 0.00 % (0.0003 %) | 841 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 1.479 | 1.479 (0) | accepted | tolerance | 12 | 1.4e-15 | +4.4e-15 | 0.0007 % (0.0017 %) | 926 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 1.03 | 1.03 (0) | accepted | tolerance | 11 | 7.0e-16 | +3.0e-14 | 0.01 % (0.02 %) | 851 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 0.7177 | 0.7177 (0) | accepted | tolerance | 13 | 8.4e-16 | +1.2e-13 | 0.22 % (0.24 %) | 1,010 |
| Nonlinear split model on the lidar's network less its cells under A_min | 1 | a37-2 | 0.5 | 0.5 (0) | accepted | tolerance | 15 | 9.6e-16 | +2.5e-13 | 0.82 % (0.86 %) | 1,164 |
| Nonlinear split model on the lidar's network less its cells under A_min | 2 | first | 2 |  | accepted | tolerance | 16 | 2.3e-15 | -1.1e-15 | 0.00 % (0.0001 %) | 167 |
| Nonlinear split model on the lidar's network less its cells under A_min | 2 | first | 1 |  | accepted | tolerance | 12 | 4.2e-16 | +6.7e-16 | 0.0059 % (0.01 %) | 125 |
| Nonlinear split model on the lidar's network less its cells under A_min | 2 | first | 0.7 |  | accepted | tolerance | 11 | 4.2e-16 | +7.7e-14 | 0.20 % (0.22 %) | 114 |
| Nonlinear split model on the lidar's network less its cells under A_min | 2 | first | 0.6 |  | accepted | tolerance | 9 | 4.9e-16 | +4.6e-14 | 0.36 % (0.40 %) | 94 |
| Nonlinear split model on the lidar's network less its cells under A_min | 2 | first | 0.55 |  | accepted | tolerance | 9 | 5.6e-16 | +1.9e-13 | 0.67 % (0.72 %) | 94 |
| Nonlinear split model on the lidar's network less its cells under A_min | 2 | first | 0.5 |  | accepted | tolerance | 9 | 5.5e-16 | +1.1e-14 | 1.38 % (1.45 %) | 94 |
| Nonlinear split model on the lidar's network less its cells under A_min | 4 | first | 2 |  | accepted | tolerance | 13 | 2.2e-15 | -1.4e-15 | 0.00 % (0.00 %) | 22 |
| Nonlinear split model on the lidar's network less its cells under A_min | 4 | first | 1 |  | accepted | tolerance | 12 | 7.2e-16 | +4.9e-15 | 0.0022 % (0.01 %) | 21 |
| Nonlinear split model on the lidar's network less its cells under A_min | 4 | first | 0.7 |  | accepted | tolerance | 11 | 5.0e-16 | -4.5e-14 | 0.0033 % (0.03 %) | 19 |
| Nonlinear split model on the lidar's network less its cells under A_min | 4 | first | 0.6 |  | accepted | tolerance | 9 | 5.0e-16 | -5.9e-14 | 0.03 % (0.08 %) | 15 |
| Nonlinear split model on the lidar's network less its cells under A_min | 4 | first | 0.55 |  | accepted | tolerance | 8 | 4.3e-16 | -7.6e-14 | 0.08 % (0.14 %) | 14 |
| Nonlinear split model on the lidar's network less its cells under A_min | 4 | first | 0.5 |  | accepted | tolerance | 8 | 5.7e-16 | +2.2e-14 | 0.13 % (0.21 %) | 14 |
| Nonlinear split model on the lidar's network less its cells under A_min | 8 | first | 2 |  | accepted | tolerance | 13 | 1.6e-15 | +6.7e-16 | 0.00 % (0.00 %) | 4 |
| Nonlinear split model on the lidar's network less its cells under A_min | 8 | first | 1 |  | accepted | tolerance | 12 | 8.7e-17 | +7.1e-15 | 0.00 % (0.0087 %) | 3 |
| Nonlinear split model on the lidar's network less its cells under A_min | 8 | first | 0.7 |  | accepted | tolerance | 11 | 7.1e-17 | -2.2e-15 | 0.0072 % (0.02 %) | 3 |
| Nonlinear split model on the lidar's network less its cells under A_min | 8 | first | 0.6 |  | accepted | tolerance | 9 | 3.5e-16 | +7.1e-15 | 0.01 % (0.05 %) | 3 |
| Nonlinear split model on the lidar's network less its cells under A_min | 8 | first | 0.55 |  | accepted | tolerance | 8 | 1.7e-16 | +2.6e-14 | 0.04 % (0.08 %) | 2 |
| Nonlinear split model on the lidar's network less its cells under A_min | 8 | first | 0.5 |  | accepted | tolerance | 8 | 4.3e-16 | -6.8e-14 | 0.07 % (0.15 %) | 2 |

First-ladder steps of the grids that were rerun, and of the dropped control, are in `<run>/solve/*.json`.

## Appendix D. Slurm accounting

All on `serc`, 1 task. Core-seconds are `sacct`'s CPUTimeRAW.

| job | what | state | elapsed | CPUs billed | core-seconds |
|---|---|---|---|---|---|
| 55847200 | tests and all models at 8 m, estimate | completed | 0:05:21 | 1 | 321 |
| 55848251 | first ladder, A_c 5,000, 4 and 2 m | completed | 0:32:57 | 1 | 1,977 |
| 55848253 | first ladder, A_c 10,000, 4 and 2 m | completed | 0:52:52 | 1 | 3,172 |
| 55848255 | first ladder, both controls, 4 and 2 m | completed | 0:28:27 | 1 | 1,707 |
| 55848259 | first ladder, A_c 5,000, 1 m, with the 1 m linear test | cancelled (a37-2) | 2:14:18 | 2 | 16,116 |
| 55848262 | first ladder, A_c 10,000, 1 m | cancelled (a37-2) | 2:14:18 | 2 | 16,116 |
| 55848283 | first ladder, control on the network as it is, 1 m | completed | 0:39:56 | 2 | 4,792 |
| 55848286 | first ladder, control less cells under A_min, 1 m | completed | 1:10:37 | 2 | 8,474 |
| 55859472 | starting gradients and solver check | completed | 0:11:09 | 1 | 669 |
| 55859475 | second ladder, A_c 5,000, 4 and 2 m | completed | 2:23:09 | 1 | 8,589 |
| 55859478 | second ladder, A_c 10,000, 2 m | completed | 2:30:32 | 1 | 9,032 |
| 55859480 | linear-solver timing, 2 m | completed | 0:10:06 | 1 | 606 |
| 55859483 | second ladder, control, 1 m | completed | 2:49:41 | 1 | 10,181 |
| 55861775 | second ladder, A_c 5,000, 1 m | completed (stopped by the guard) | 8:02:42 | 1 | 28,962 |
| 55861778 | second ladder, A_c 10,000, 1 m | completed (stopped by the guard) | 6:07:50 | 1 | 22,070 |
| 55861782 | trial of the measures script | failed (2 m record not yet written) | 0:06:14 | 2 | 748 |
| 55862564 | measures, tables, figures | completed | 0:08:29 | 2 | 1,018 |

Total 134,550 core-seconds = 37.4 core-hours. First round 14.6; second round 22.7. A job cancelled before it started (55848382) used nothing. Peak memory at 1 m: 14.2 GB (control), 12.7 GB (Hergarten with GMRES).

Not in the table: early in the session I ran the 8 m tests and one 8 m solve once on a login node while debugging (seconds each). The figures and tables were regenerated on a login node after a layout change (seconds).

## Appendix E. Choices made

Paste a37-2, as received:

> Paste a37-2 (planner, 14 Dec): A37 continuation fix. The stops so far are not read as results.
>
> The planner's ladder was wrong: it started at S_c = 2.0, but the linear starting surfaces have slopes near 2 at hillslope bases, so the first step is already at the clip. It also started every model from Hergarten's linear surface, including the control. The control's failure at 1 m, where the scorecard's section 3.4 nonlinear split model solved to 0.50, shows these stops are about setup, not the models.
>
> 1. Cancel the two running 1 m Hergarten solves (scancel by job id). Report their last printed state.
> 2. Report, for every starting surface and grid: the largest |∇z| and its 99.9th percentile, overall and excluding cells beside a channel or boundary cell.
> 3. New ladder, for every run: start at S_c0 = 1.5 × that grid's largest |∇z| (all cells), then step geometrically to 0.50 in at least 12 steps. On a failed line search, halve the step and retry, up to 4 halvings, before stopping. Keep the Addendum 32 acceptance rule.
> 4. Starting surfaces: Hergarten runs from Addendum 36's A5 linear surface (same A_c); the control from the linear split surface on net_C less the cells under A_min (your addition; this is now the control, and "net_C as is" is dropped).
> 5. Solver check before the reruns: restart the scorecard section 3.4 nonlinear split model at 1 m from its stored S_c 0.50 surface and confirm it converges in a few Newton steps. If it does not, stop and report; the solver or its settings changed.
> 6. Rerun every grid that did not reach 0.50, cheapest first (8 m, 4 m, 2 m, then 1 m). Keep the 40 core-hour guard, including what is spent so far; print the estimate first.
> 7. In the report, give for each run and grid the last accepted S_c under both ladders, and say whether any stop survives the new ladder. Only a stop that survives it, with the control solved on the same grid, may be read as a property of the model.

One correction to the paste's second paragraph: in the first run the control did not start from Hergarten's linear surface. It started from the linear split surface on its own network (the package's solve at S_c = 10¹²). The low first step was the fault in both.

Choices, with the directive or paste item each one applies:

1. **Solver (1.1).** A script-side subclass of the package's system class; no package change.
2. **Linear start (1.2).** Addendum 36's linear solve made again in float64; the stored float32 surface is only a check.
3. **Newton cap 60 per step,** as in Addendum 32.
4. **"Excluding cells beside a channel or boundary cell":** channel cells, held cells and their 4-neighbors are left out. Domain-edge cells with a no-flux face are not left out.
5. **Control without the minimum-area rule first, then with it.** The directive's control (network as it is) stopped at S_c 0.7 at 8 m in the first run; I added the variant less the cells under A_min. Paste a37-2 made the variant the control.
6. **Second ladder: 13 solves.** The first step at S_c,0 and 12 geometric steps.
7. **Halving applies to any solve that is not accepted,** not only a failed line search (none hit the cap in practice). After an accepted part-step the full step is tried again and the halving count starts over.
8. **Halving the very first step:** the linear start is counted as S_c = 16 × S_c,0. Not needed in practice.
9. **Solver check passes at 5 Newton iterations or fewer.** It took 2.
10. **Grids rerun:** those that had not reached 0.50 for the three kept models. Grids that reached 0.50 on the first ladder were not rerun (A_c 5,000 at 8 m; A_c 10,000 at 8 and 4 m; the control at 8, 4, 2 m), and their first-ladder surfaces are the ones measured.
11. **Order.** Coarse reruns and the 1 m control started together after the solver check; the 1 m Hergarten runs started after the timing test, both at once. I did not hold A_c 10,000 back behind 5,000; had I done so, 5,000 would have gone further before the guard.
12. **GMRES for the 1 m Hergarten solves** (added, 0.2 core-hours for the timing test). The package's own option: Newton's linear system solved by GMRES, preconditioned with the factorization of the Jacobian restricted to the creep matrix's pattern. Coarse grids and the control used the direct solver.
13. **Cost guard.** Counted by `sacct`, including the first round. No step starts once 34 core-hours are used, so that steps in flight and the measures fit under 40. The 1 m jobs asked for 32,000 MB so that one CPU is billed (32 GB bills two on `serc`).
14. **Coarse-grid gradient (directive 2):** the scorecard's route for coarse surfaces, bilinear resampling to the 1 m lattice, divided by the same grid's lidar treated alike.
15. **Figure 1 has a second panel** without plain AD, on a linear axis, because the runs near 1 cannot be told apart on the axis that holds plain AD.
16. **Surfaces stopped before 0.50 are shown in gray** and labeled with their S_c; they are in Table 1 with the S_c beside the value.
