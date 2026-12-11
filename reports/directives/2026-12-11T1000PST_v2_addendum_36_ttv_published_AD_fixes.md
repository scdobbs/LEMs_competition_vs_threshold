# [2026-12-11 10:00 PST] Addendum 36: Tennessee Valley, the published fixes to the AD model

Apply each published fix for the AD model's resolution dependence on Tennessee Valley, and show for each one either its failure or that it works only by splitting cells into hillslope and channel (an implicit partition). Keep it simple: one site, one parameter set, a short grid-size sweep, one table and two figures. One stop, at the end. Readings are written in section 5, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) argues that the co-located AD model (stream-power incision and linear diffusion in every cell) is resolution-dependent: at a channel cell the Laplacian is taken across the valley, so it scales as 1/δ and channel steepness grows as the grid is refined. The partitioned (split) model, with incision on channel cells and creep elsewhere, avoids this. The reviewers say published fixes already make AD converge. This addendum tests those fixes on Tennessee Valley (TTV).

Each fix is expected to fail in one of three ways:
- **(a) breaks at lidar scale:** it assumes channels narrower than a pixel, or reduces to no change at δ = 1 m;
- **(b) implicit partition:** it only works by labeling cells as hillslope or channel and treating them differently;
- **(c) leaves the divergence:** the channel-cell Laplacian still scales as 1/δ.

The literature review behind this is the Game Plan section "Literature review, 11 Dec 2026".

### 0.2 What is settled (do not reopen)

- **Parameters (one set for every run):** U = 65 m/Myr; K₀ from the lidar's channel profiles (k_s = 4.859, K₀ = U/k_s); m = 0.33, n = 1; D = 0.004643 m²/yr (Heimsath's D/U of 71 m at 65 m/Myr). These are the scorecard's field values; the AD surface at these values is Addendum 25's `AD_f35_25`.
- **Domain:** the Addendum 23 domain (the basins draining the M&D study area), with the lidar's outlets held fixed and no flux across the rest of the edge. Measure inside the M&D study area.
- **Barred:** never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. The `study_area` polygon is fine.

### 0.3 Read, in order

1. The Addendum 25 report and `a25_fit.py` (how the AD steady surface is built and solved).
2. The manuscript supplement's resolution sweep (the tile workflow resampled to coarser grids) and its scripts, for the resampling and the channel-steepness fit.
3. The scorecard report, sections 3 and 3.4, for the measures.
4. This file.

### 0.4 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; no submission over 300 core-hours; time limits at most 2 × a printed estimate; nothing heavy on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters or point clouds.
- Code `reports/v2/scripts/a36_*.py`, figures `reports/v2/figures/a36/`, run directory `*_a36_ttv_published_AD_fixes/`. Do not change any earlier addendum's files.
- **Before starting:** confirm `v2.3-tiles` against `origin`; the Addendum 35 report must be committed. Where this file and the repo disagree, the repo wins: report and stop.

### 0.5 How Steve wants results reported

Simple first. Figure titles are questions; captions "What it shows" only, short. No em dashes. American spelling. Every choice goes in the report's appendix.

## 1. The common set-up

**Grids:** δ = 1, 2, 4 and 8 m. Make the coarser grids from the 1 m lidar by block means; route D8 on each grid's own filled surface; hold the outlets at the lidar's elevations.

**Each run:** the steady state of the modified AD equation at the parameters of section 0.2, on each grid. With routing fixed from the lidar of that grid, every fix in Part A keeps the steady problem linear, so solve it directly as Addendum 25 does (sparse linear solve). State the routing choice.

**Measures, for every run:**
1. **Channel steepness ratio:** k_s of the model surface divided by U/K₀, fitted by slope–area regression on cells with A ≥ 10⁴ m² inside the study area, with the concavity fixed at m = 0.33. (The split model gives 1 by construction.)
2. **At δ = 1 m only:** relief in the study area, and the scorecard's hillslope gradient ÷ lidar.
3. **For fixes that label cells (A4, A5):** the share of study-area cells treated as channel at each δ, and a 1 m map of those cells beside the split model's own channel network (the scorecard section 3.4 nonlinear network, or the lidar network if simpler; say which).

**Controls, on the same grids:** plain AD (no fix), and the linear split model at the same parameters (Reviewer 1 asked for the split model's k_s against δ). Report the split model's k_s ratio at each δ.

## 2. Part A: the fixes, in order

Do them in this order and report each as it finishes.

**A1. Howard (1994) / Perron et al. (2008) width factor.** Multiply incision by w/δ with w = 1 m, as Perron et al. set it (their k₄ = 1 m, b = 0). Expected: identical to plain AD at δ = 1 m (check to machine precision), and changing with δ elsewhere.

**A2. Perron et al. (2009) area smoothing.** Smooth the drainage-area grid with a square moving average before computing incision, as in their supplement. Filter widths of 5, 10 and 20 m (the nearest odd number of cells at each δ; at δ = 8 m, 5 m is one cell, so report it as no filter). Report k_s against δ for each filter width.

**A3. Specific drainage area (Bonetti et al. 2020, as tested by Litwin et al. 2025).** Use area per unit contour width, a = A/δ, in the incision term and hold K·δ^m constant across grids, with the reference at δ = 1 m. If the repo or `papers/` holds Bonetti et al. (2020), follow its exact form and say so; otherwise use this form and flag it. Expected: identical to plain AD at δ = 1 m.

**A4. Pelletier (2010).** Label each cell by the ratio f of its drainage area computed at δ to that computed at δ/2 (the δ/2 grid by bilinear interpolation, subsampled back by the maximum over each 2 × 2 block, as he does). Valley where f < 1.2, hillslope otherwise. Hillslope flow width w = δ; valley width w = cA^½ with c = 0.01 (his Walnut Gulch value; also c = 0.005 as a sensitivity). Incision on A/w; diffusion multiplied by δ/w in valley cells. Report the labeled-valley map and how many valley cells have w > δ at each grid (where his assumption w ≤ δ fails).

**A5. Hergarten (2020).** Incision multiplied by √(2A_c)/δ and applied only where A ≥ A_c; diffusion everywhere (his Eq. 16 and his test set-up). A_c = 5,000 m² (near the 12 m head areas of Addendum 35, Table 6), with 1,000 and 10,000 m² as sensitivities. Report the factor's value at each δ, and the map of cells with A ≥ A_c beside the split network.

## 3. Part B: SPACE with diffusion across grids (the one result we cannot predict)

Litwin et al. (2025) found that SPACE coupled with linear diffusion (separate sediment and bedrock erodibility, with redeposition; Shobe et al. 2017, in Landlab) weakens or removes the extra channel steepening, but only at 30 m. Test whether that holds across grids.

- Landlab `SpaceLargeScaleEroder` (or `Space`) plus `LinearDiffuser`, on the same domain at δ = 2, 4 and 8 m (and 1 m only if the pilot shows it is affordable), at the section 0.2 parameters for bedrock; sediment parameters from Litwin et al.'s reference case, listed in the report.
- Run forward to steady state (mean |∂z/∂t| below 1 % of U), starting from the plain AD steady surface of each grid.
- Measure the channel steepness ratio as in section 1.
- **Pilot first:** one grid (δ = 4 m) for a short run; print a cost estimate for the rest. **Stop and report before submitting if the estimate passes 40 core-hours.**

Davy & Lague (2009) is not run here. If SPACE does not settle the question, it is the next step.

## 4. Outputs

- **Table 1.** One row per run (plain AD, A1, A2 per filter, A3, A4 per c, A5 per A_c, SPACE, linear split): channel steepness ratio at each δ; the change from plain AD at δ = 1 m; relief and gradient ratio at 1 m; share of cells labeled channel (A4, A5); and a one-word verdict: "no change at 1 m", "converges with a length scale", "partition", "diverges" or "converges".
- **Figure 1.** Does any fix make AD's channel steepness independent of grid size? Channel steepness ratio against δ (log axes), one line per fix, plain AD and the split model as references.
- **Figure 2.** Which cells do the fixes treat as channel? 1 m maps, side by side: Pelletier's valley cells (c = 0.01), Hergarten's A ≥ A_c cells (A_c = 5,000 m²), and the split model's channel network.
- Use the shared publication style (`a35_pubstyle.py`) for both figures.

## 5. Readings (written now)

- **F-1 (A1, A3):** at δ = 1 m the run equals plain AD to within solver tolerance.
- **F-2 (any fix):** "converges" means the channel steepness ratio varies by less than 20 % from δ = 1 to 8 m **and** lies within 20 % of 1 at δ = 1 m.
- **F-3 (A4, A5):** "partition" means the fix assigns channel treatment by a per-cell label (an area ratio or a threshold area). Report the overlap of the labeled cells with the split model's channel cells (share of split-network cells labeled channel, and share of labeled cells on the split network).
- **F-4 (Part B):** SPACE "converges" by F-2.

**Planner's expectations:** A1 and A3 give no change at 1 m and diverge like plain AD across grids. A2 converges only when the filter is wider than a few cells, by imposing its own length scale. A4 and A5 come closer to convergence, but by labeling cells, and their labeled cells overlap the split network heavily; A4's valley cells mostly have w > δ at 1 m. SPACE reduces the steepening but does not remove its dependence on δ, because diffusion still delivers sediment to the channel cell at a rate set by δ.

## 6. Cost

Part A: about 4 grids × 11 runs of a sparse linear solve, plus routing; expected under 20 core-hours. Print an estimate first. **Guard: stop and report at 40 core-hours for Part A.** Part B as in section 3.

## 7. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_published_AD_fixes.md`. Outline: (1) plain summary, at most 10 lines: one line per fix with its verdict; (2) state check; (3) Part A, fix by fix, with Table 1 and Figures 1 and 2; (4) Part B; (5) the planner's expectations, held or not; (6) where it is weak; (7) appendices: every formula as implemented, run ids, Slurm accounting, every choice made.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
