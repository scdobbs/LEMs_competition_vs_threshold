# [2026-12-01 12:25 PST] Addendum 26: Tennessee Valley, nonlinear hillslopes at the field diffusivity, and the AD fit against grid spacing

This addendum follows Addendum 25 and its report `reports/v2/20261201T1145PST_ttv_independent_D.md`. Continue on branch `v2.3-tiles`. One stop, at the end. Readings are written in §6, before any result.

**Scope, in one sentence:** the Addendum 23 domain, misfit inside the M&D study area. Part A is the split model with Roering-type nonlinear hillslopes, D held at the independent field value and only the critical slope S_c fitted. Part B is the AD and split fits repeated at 2, 4 and 8 m grid spacing. Parts A and B are independent and may run in parallel.

## 0. Why this addendum exists

Addendum 25 found:
- **Neither linear model works at the field diffusivity.**
  - The split model's linear hillslopes at D = 0.0025 m²/yr are about 8 × too high.
  - The AD model at K₀ and the field D stands kilometres above the lidar, because its channel cells cannot carry the hillslope sediment.
- **The real hillslopes have sharp crests (0.0139 m⁻¹) over flanks with a median curvature of 0.0032 m⁻¹.** A linear model has one curvature everywhere. Sharp crests over gentle flanks are the signature of transport that rises faster than linearly with slope (Roering et al. 1999, 2007).

Two questions follow:
1. **Part A:** with nonlinear hillslope transport, does the split model reproduce TTV with the independent field D and the measured K₀, fitting only S_c?
2. **Part B:** Addendum 25 explains AD's need for K ≫ K₀ by the hillslope sediment each 1 m channel cell must remove. That load per unit area depends on the cell width. Do the AD model's fitted K and D therefore change with grid spacing, while the split model's do not?

## 1. Orientation

- **Read, in order:**
  1. the Addendum 25 report, all of it;
  2. the Addendum 9 and 10 reports and `docs/numerics_changes.md` (N10, N11: the flux-form nonlinear model and its Newton solver; the centre-form model is non-standard and must not be used);
  3. the Addendum 8 E*–R* method (`src/lemcvt/analyses/er_star.py` and its directive §2);
  4. the Addendum 23 report section 2 (the grid table) and decisions 2.1 and 5 of its Appendix E (the domain and the 12 m-seeded networks);
  5. this file.
- **Paths:**
  - Addendum 25 run: `$GROUP_HOME/lemcvt_results/20261201T175636Z_a25_ttv_independent_D/`;
  - Addendum 23 run: `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/`;
  - TTV full-site 1 m grids: `$GROUP_HOME/lemcvt_results/20261118T160326Z_a15_stage_b/grid_TTV/`.
- **Standing rules:**
  - `serc`, no `--account`; at most 300 concurrent CPUs;
  - no submission over 300 core-hours; limits at most 2 × the estimate;
  - no heavy work on login nodes;
  - never commit `papers/`, PDFs, manuscripts, rasters or point clouds;
  - never use the auto-traced M&D channel layer.
- **Code:**
  - new code in `reports/v2/scripts/a26_*.py`, figures in `reports/v2/figures/a26/`;
  - a package change is allowed only where Part A needs it (§2.1), with tests, the full suite on `serc`, the Addendum 18 regression gate, and an entry in `docs/numerics_changes.md`.
- **Before starting:**
  - branch state; no job running;
  - the tests on `serc` (the known node-dependent Addendum 7 failure is reported, not fixed).

  Where this addendum and the repo disagree, the repo wins; report and stop.

## 2. Part A: nonlinear hillslopes at the field diffusivity

### 2.1 The model and the solver

- **Model.** The split model with the M&D area × slope² rule (876 m², the Addendum 23 12 m-seeded network):
  - channel cells: stream power, as before;
  - hillslope cells: the flux form ∇·q = U with q = −D ∇z / (1 − (|∇z| / S_c)²) (Roering et al. 1999), solved with the Addendum 9 Newton solver.

  No centre-form model anywhere.
- **First, find out what exists.** Does the Addendum 9/10 flux-form solver accept the Addendum 23 domain route (`extract_grid_data(..., outlets=, noflux_outside=)`, N14), with no-flux faces in the divergence of the nonlinear flux? Report what you find before any run.
  - If it does, use it unchanged.
  - If it does not, extend it and add tests. Required tests:
    - a 1-D steady nonlinear hillslope against its analytic profile (Roering et al. 2007; tolerance 10⁻⁶ relative);
    - the linear limit (S_c → ∞) reproducing the linear split solution on the domain to 10⁻⁸ relative;
    - a mass check: the total hillslope flux into channel and outlet cells equals U × the hillslope area to 10⁻⁸ relative;
    - the mirror-symmetric no-flux strip of `tests/test_domain.py`, repeated with nonlinear flux.
- **Steady solutions only.** A cell whose gradient reaches S_c has no steady solution. Use the Addendum 10 convergence rule: converged if fewer than 1 % of hillslope cells are clipped, excluding cells beside a channel or boundary cell. Report the clipped share both ways for every evaluation.

### 2.2 An independent S_c from the lidar (E*–R*)

Before any model run, estimate S_c from the lidar alone with the Addendum 8 E*–R* method (Roering et al. 2007; Hurst et al. 2012):
- crest pixels: the Addendum 23 set inside the polygon;
- hillslope length L_H and relief R traced to the mapped-head network (Addendum 23);
- C_ht at 11 m;
- fit S_c by least squares of log R* against the steady nonlinear curve, with the segment bootstrap (68 %).

Verify the curve numerically before use, as Addendum 8 §2.1 required. Report:
- S_c with its interval;
- the median S̄ / (C_ht L_H), the linear-limit test (1 = linear, below 1 = nonlinear);
- the E*–R* plot.

This S_c depends on neither U nor D.

### 2.3 Runs

D is always the field value. K is fixed at K₀ unless stated. Only S_c is fitted.

| run | U (m/Myr) | D (m²/yr) | K | fitted |
| --- | --- | --- | --- | --- |
| **A1 (primary)** | 65 | 0.0025 | K₀ | S_c |
| A2 | 65 | 0.0032 | K₀ | S_c |
| A3 | 35 | 0.0025 | K₀(35) = 35 / k_s | S_c |
| A4 | 65 | 0.0025 | fitted | S_c, K |
| A5 | 65 | 0.0025 | K₀ | none: S_c from §2.2 |

- **S_c grid:** 20 values log-spaced from 0.4 to 2.0, plus the §2.2 value; refine around the minimum.
- **Pilot first:** time 5 evaluations of A1 and print the core-hour estimate before submitting the rest.
- **Cost guard:** if the estimate for Part A exceeds 150 core-hours, drop A2 and A4, re-estimate, and stop and report if it is still over 150.
- **Stop rule:** if more than 30 % of a run's evaluations end not converged (as opposed to "no steady solution"), stop that run and report.

### 2.4 What to report for each run

- Misfit inside the polygon (m²), ÷ the linear split best fit (416.0), ÷ the AD best fit (611.6); whole-domain misfit beside it.
- The fitted S_c, against the §2.2 E*–R* value.
- Crest curvature (method a, the lidar's crest pixels) ÷ the lidar's.
- Median hillslope gradient ÷ the lidar's.
- Mean hillslope residual.
- The Addendum 25 figure 5 relation (median curvature against gradient) on the best surface, beside the lidar's.

## 3. Part B: AD and split fits against grid spacing

### 3.1 Grids

- Block-mean the full-site 1 m lidar to 2, 4 and 8 m.
- Fill the pits and route D8 on each grid over the full site.
- Build each grid's domain by the Addendum 23 rule: the basins above the cells where flow leaves the M&D polygon with at least 10⁴ m².
- Report each domain's area and its overlap with the 1 m domain.
- The 1 m results of Addendum 23 are the fourth spacing; do not recompute them.

### 3.2 Fits on each grid

- **AD model:** K and D fitted, exactly as Addendum 23 (profile over r = K/D, closed-form U/D, bounded Brent refinement).
- **Split model, M&D area × slope² rule:** K and D fitted (closed form, as Addendum 25 §E item 2). The channel network on each grid: for each 12 m head cell of the full-site 876 m² rule, seed the cell of that grid holding the 12 m cell's seed point, then take everything downstream.
- **U** = 65 m/Myr.
- **Misfit:** inside the polygon, on each grid's own cells.
- **K₀:** the reference is the 1 m value (1.338 × 10⁻⁵), the field measurement. As a sensitivity, also report k_s re-measured by χ–z on each grid (A ≥ 10³ m², m = 0.33).

### 3.3 What to report, per spacing (1, 2, 4, 8 m)

- **AD:** K ÷ K₀, D, misfit, and the r = K/D at the optimum.
- **Split:** K ÷ K₀, D, D ÷ the relief D, misfit.
- **AD's crest curvature** (method a) at the lidar's crest pixels, on each grid's surface resampled to 1 m.
- **AD channel steepness against the lidar's:** the median ratio on the 10⁴ m² network, as the earlier divergence test.
- **The AD channel-cell load:** the median diffusive influx into channel cells per unit cell area, against spacing.

Pilot the 2 m AD profile first and print the estimate.

## 4. Housekeeping

Re-render Addendum 25 figure 4 so that the two field-value panels are readable. Use a per-panel hillshade with its own z-scaling, stated in the caption, or a 20 m contour overlay. No other change to the Addendum 25 outputs.

## 5. Figures

The rules of Addenda 22 to 25 hold:
- titles as questions;
- captions in two parts;
- plain names, no undefined shorthand;
- numbers in captions;
- every figure rendered and looked at before it goes in.

Required:
1. **Is TTV's hillslope transport nonlinear?** The lidar's E*–R* plot with the linear line, the fitted nonlinear curve, bin medians and interquartile ranges.
2. **Does the split model with nonlinear hillslopes fit at the field D?** Misfit against S_c for A1 to A3, with:
   - horizontal lines at the linear split best fit, the AD best fit and the plane baseline;
   - a vertical line at the E*–R* S_c;
   - "lower is better" marked.
3. **Which surfaces have the real crests and slopes?** Addendum 25 figure 1 with the Part A best surfaces added.
4. **Does curvature fall with gradient on the nonlinear surface?** Addendum 25 figure 5 with the A1 best surface added.
5. **Do the fitted parameters depend on grid spacing?** K ÷ K₀ (left) and D (right) against spacing (1, 2, 4, 8 m) for AD and split.
   - Left panel: band 0.5–2 shaded.
   - Right panel: the field D, the crest D and the relief D marked.
   - Log axes allowed, stated.
6. **Misfit against grid spacing** for both models.

## 6. Readings (written now)

**N-1, the split model works at the field D with nonlinear hillslopes.** Holds if run A1 (U = 65, D = 0.0025, K = K₀, S_c fitted) has a misfit at most 1.5 × the linear split best fit (≤ 624 m²) with a converged solution. Report A2, A3 and A5 beside it.

**N-2, a plausible S_c.** Holds if the A1 S_c is within a factor 1.5 of the E*–R* S_c of §2.2. If it holds only for S_c below 0.8, say so plainly: earlier GM work found that only implausibly low S_c brought D down.

**N-3, crests and slopes.** For each Part A best surface: crest curvature within 0.67–1.5 × the lidar's and median gradient within 0.8–1.25 × (Addendum 25 D-2 and D-3).

**G-1, AD depends on grid spacing.** Holds if the AD fitted K ÷ K₀ changes by more than a factor 2 between 1 and 8 m.

**G-2, the split model does not.** Holds if the split model's fitted K ÷ K₀ and D each stay within 0.8–1.25 × their 1 m values at 2, 4 and 8 m.

**Planner's expectations, written now:**
- **E*–R*:** the lidar's median S̄ / (C_ht L_H) is well below 1, given that crests are 4.3 × the flanks' curvature.
- **A1:** misfit falls well below the linear field-value run (16,150 m²), because S_c lowers the flank relief. Crests stay about 1.9 × the lidar's at U = 65, since crest curvature is set by U/D whatever S_c is.
- **A3 (U = 35):** crests close to the lidar's; misfit no worse than A1.
- **S_c:** below the commonly quoted 1.25, possibly well below.
- **AD:** fitted K ÷ K₀ falls as spacing grows, because the hillslope load per unit area of a channel cell falls as the cell widens.
- **Split model:** K ÷ K₀ and D nearly unchanged with spacing.

Report each as held or not.

## 7. Report and STOP

One report, `reports/v2/<YYYYMMDDTHHMM>PST_ttv_nonlinear_and_AD_spacing.md`, figures in `reports/v2/figures/a26/`. Outline:

1. Plain-language summary (at most 10 lines), starting with N-1 and G-1.
2. The solver: what existed, what changed, the tests and the regression gate.
3. E*–R* on the lidar.
4. Part A runs: misfit, S_c, crests and slopes; N-1 to N-3.
5. Part B: parameters and misfit against spacing; G-1 and G-2.
6. The planner's expectations, held or not.
7. What the evidence supports, and where it is weak (observation separated from interpretation).
8. Decisions needed.
9. Appendices: rules and verdicts, tables, run ids, Slurm accounting, the state check and every choice made in applying this directive.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
