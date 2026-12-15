# [2026-12-14 10:45 PST] Addendum 37: Tennessee Valley, Hergarten's (2020) rescaling with nonlinear creep

Run Hergarten's (2020) fix (A5 of Addendum 36) with nonlinear (Roering-type) creep in place of linear diffusion, on the same grids, parameters and measures as Addendum 36. One question: does adding nonlinear creep to a published partition give channels that converge with grid size **and** hillslopes that match the real ones? Keep it simple: one new model on four grids, one control, one table, two figures. One stop, at the end. Readings are written in section 5, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) argues that the co-located AD model (stream-power incision and linear diffusion in every cell) is resolution-dependent, and that partitioning channels from hillslopes, with nonlinear creep on the hillslopes, is required. Tennessee Valley (TTV) is the field test: Montgomery & Dietrich (1989, 1992) mapped the channel heads; Heimsath et al. (1999) measured D.

Addendum 36 tested five published fixes to AD's resolution dependence. Only Hergarten (2020) worked: incision multiplied by √(2A_c)/δ and applied only where A ≥ A_c, diffusion everywhere (his Eq. 16). At A_c = 5,000 m² the channel steepness ratio was 0.92, 0.97, 1.02, 1.10 at 1, 2, 4, 8 m. It works because it is a partition (A ≥ A_c labels the channels). But with linear diffusion its hillslopes are too steep: hillslope gradient 1.94 × the lidar's at 1 m, close to the linear split model's 2.01 ×. Only the nonlinear split model matches the real hillslopes (gradient 0.96 ×, crest curvature 0.94 × the lidar's, on its own network).

Hergarten derives his rescaling for a generic hillslope process; linear diffusion is only his example. So swapping in nonlinear creep stays within his fix. Reviewer 2 is Hergarten. This run shows whether the hillslope result holds under his published partition as well as ours.

### 0.2 What is settled (do not reopen)

- **Parameters (one set, as Addendum 36 and the scorecard section 3.4):** U = 65 m/Myr; K₀ = U/4.859 = 1.338 × 10⁻⁵; m = 0.33, n = 1; D = 0.004643 m²/yr (Heimsath's D/U of 71 m); S_c = 0.50 (the scorecard section 3.4 nonlinear split value at this D).
- **Grids, domain, routing and measure:** exactly Addendum 36 Part A (section 7, appendix A of its report): the Addendum 26 grids at δ = 1, 2, 4, 8 m; D8 receivers and areas fixed from each grid's own filled lidar; outlets held at the lidar's elevations; no flux across the rest of the domain edge; five-point stencil; the channel steepness ratio on study-area cells with A ≥ 10⁴ m². Do **not** use Addendum 36 section 9 or 10's smoothed surfaces.
- **Hergarten's form:** incision K₀ A^m S × √(2A_c)/δ where A ≥ A_c, zero elsewhere; creep active in every cell (his p. 374: "fluvial erosion acts only at sites where A ≥ A_c, while diffusion is active everywhere"). This is A5 of Addendum 36 with the creep law changed and nothing else.
- **Nonlinear creep:** the flux form q = −D ∇z / (1 − (|∇z|/S_c)²) (Roering et al. 1999), as implemented for the nonlinear split model (package changes N11, N15; the Addendum 9 and 10 Newton solver; tangent clip). No center-form model anywhere.
- **Barred:** never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. The `study_area` polygon is fine.

### 0.3 Read, in order

1. The Addendum 36 report (`reports/v2/20261211T1100PST_ttv_published_AD_fixes.md`): sections 1, 3.6, 3.7, 6 and appendices A to C. Reuse its scripts (`a36_common.py`, `a36_fit.py`) for grids, routing and measures.
2. `docs/numerics_changes.md` entries N11 and N15, and the Addendum 26 and 32 directives and reports on the nonlinear split solver (Newton, tangent clip, convergence and acceptance rules, the minimum channel area).
3. The scorecard report (`reports/v2/20261208T1245PST_ttv_K_D_scorecard.md`), section 3.4, for the hillslope gradient and crest curvature measures.
4. This file.

### 0.4 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; no submission over 300 core-hours; time limits at most 2 × a printed estimate; nothing heavy on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds, `working-with-steve.md`, `cry_for_help.txt` or the geology map.
- Code `reports/v2/scripts/a37_*.py`, figures `reports/v2/figures/a37/`, run directory `$GROUP_HOME/lemcvt_results/*_a37_ttv_hergarten_nonlinear/`. Do not change any earlier addendum's files.
- A package change is allowed only if section 1.1 needs it, with tests, the full suite on `serc`, and an entry in `docs/numerics_changes.md`.
- **Before starting:** confirm `v2.3-tiles` against `origin`; the Addendum 36 report (sections 1 to 10, with the a36-5 cleanup if it was done) must be committed. No job running. Where this file and the repo disagree, the repo wins: report and stop.
- Commit on `v2.3-tiles`. Never merge or tag.

### 0.5 How Steve wants results reported

Simple first. Plain names ("Hergarten's fix with nonlinear creep", "nonlinear split model"); codes only in appendices. Figure titles are questions; captions "What it shows" only, short. No em dashes. American spelling. Use `a35_pubstyle.py`. Every choice goes in the report's appendix.

## 1. The model and the solver

### 1.1 First, find out what exists

The nonlinear split solver applies nonlinear flux on hillslope cells and stream power on channel cells. This model needs nonlinear flux on **every** cell, with the incision term added on cells where A ≥ A_c. Before any run, report:

- Can the existing flux-form Newton solver take nonlinear flux on all cells plus a linear incision term (fixed D8 receivers, coefficient K₀ A^m √(2A_c)/δ) on a cell subset, on the Addendum 23 domain with its no-flux faces?
- If yes, use it unchanged. If no, extend it, with these tests:
  - **Linear limit:** S_c → ∞ reproduces Addendum 36's A5 surface (A_c = 5,000 m²) at 8 m and 1 m to 10⁻⁸ relative.
  - **No-incision limit:** with no cell above A_c, the solve reproduces a 1-D steady nonlinear hillslope against its analytic profile (Roering et al. 2007) to 10⁻⁶ relative.
  - **Mass check:** at steady state, total incision plus outlet flux equals U × the domain area to 10⁻⁸ relative.

### 1.2 The steady solve

- **Start** from Addendum 36's A5 linear surface on each grid. Reach S_c = 0.50 by continuation: S_c = 2.0, 1.0, 0.7, 0.6, 0.55, 0.50, each step from the last accepted surface.
- **Acceptance (Addendum 32 rule):** accepted if Newton converges to the package tolerance; accepted and flagged if not converged but relative residual ≤ 1 × 10⁻⁵ and mass-balance error ≤ 1 × 10⁻⁴; otherwise stop that grid and report the last accepted S_c.
- **Clipping:** report the share of cells at the tangent clip, both over all cells and excluding cells beside a channel (A ≥ A_c) or boundary cell. Under 1 % (excluding those) is converged, as Addendum 10.
- **Minimum channel area:** with K₀, U and S_c fixed, A_min = (k_s/S_c)^(1/m) = 983 m². Assert this in code. A_c must be at least A_min (5,000 and 10,000 m² are); A_c = 1,000 m² is not run.

### 1.3 Runs

| Run | Grids | Role |
| --- | --- | --- |
| Hergarten's fix with nonlinear creep, A_c = 5,000 m² | 1, 2, 4, 8 m | Primary |
| Hergarten's fix with nonlinear creep, A_c = 10,000 m² | 1, 2, 4, 8 m | Sensitivity (A36 put 10,000 m² on the edge of the 20 % test) |
| Nonlinear split model on `net_C` (the 876 m² lidar network, as Addendum 36's linear split control) | 1, 2, 4, 8 m | Control |
| Plain AD, Hergarten's fix with linear diffusion (both A_c), linear split | 1, 2, 4, 8 m | Reused from Addendum 36, not rerun |

The nonlinear split control is on `net_C`, not the section 3.4 own network, so that it matches Addendum 36's linear split control cell for cell. Say so in the report.

## 2. Measures, for every run

1. **Channel steepness ratio** at each δ, exactly as Addendum 36 (fixed concavity 0.33, mean-log form; also the median form and the "on the split network's cells only" form, as its Table 2).
2. **At δ = 1 m:** relief in the study area; hillslope gradient ÷ lidar and crest (hilltop) curvature ÷ lidar, by the scorecard section 3.4 method.
3. **At every δ:** hillslope gradient ÷ lidar on each grid's own lidar, if the scorecard method applies at that spacing; if it does not, say why and give 1 m only.
4. **Cells:** the share of study-area cells with A ≥ A_c at each δ (as Addendum 36), and the clipped shares from section 1.2.

## 3. Outputs

- **Table 1.** One row per run of section 1.3 (reused rows marked): steady channel ratio at 1, 2, 4, 8 m; largest ÷ smallest; F-2; relief, gradient ratio and curvature ratio at 1 m; clipped share; last accepted S_c if any grid stopped early.
- **Figure 1.** "Does Hergarten's fix converge with nonlinear creep?" Channel steepness ratio against δ (log axes): Hergarten's fix with linear and with nonlinear creep (A_c = 5,000 m²), linear and nonlinear split, plain AD, and the lidar's own values as reference.
- **Figure 2.** "Which models get the hillslopes right?" Hillslope gradient ÷ lidar against crest curvature ÷ lidar at 1 m, one point per model (plain AD, Hergarten linear, Hergarten nonlinear, linear split, nonlinear split), with the lidar at (1, 1).

## 4. Cost

Each solve is a Newton iteration on up to about 2 million cells at 1 m, six continuation steps per grid, three new models. Time the 8 m grid first and print an estimate for the rest. **Guard: stop and report at 40 core-hours.**

## 5. Readings (written now)

- **F-2 (convergence):** as Addendum 36: the ratio varies by less than 20 % from 1 to 8 m and is within 20 % of 1 at 1 m. In the report also say whether it lies within the lidar's own spread (0.92 to 1.12).
- **F-5 (hillslopes):** "matches the real hillslopes" means hillslope gradient and crest curvature both within 10 % of the lidar's at 1 m.

**Planner's expectations:**
1. Hergarten's fix with nonlinear creep still converges at A_c = 5,000 m² (F-2 holds), with a ratio near Addendum 36's linear version (0.92 to 1.10).
2. Its hillslopes move from 1.94 × the lidar's gradient to near the nonlinear split control's, and it meets F-5 if the control does.
3. It and the nonlinear split control give nearly the same surface at 1 m (relief and both hillslope measures within 10 % of each other), as the linear pair did in Addendum 36 (333 m against 402 m; 1.94 × against 2.01 ×).
4. The 1 m solve is the hardest to converge, because creep delivers more hillslope material to channel cells as slopes near S_c. If any grid stops before S_c = 0.50, that is a result, not a failure: report the last accepted S_c and the clipped cells' locations.

## 6. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_hergarten_nonlinear.md`. Outline: (1) plain summary, at most 8 lines; (2) state check, including what section 1.1 found; (3) results with Table 1 and Figures 1 and 2; (4) the planner's expectations, held or not; (5) where it is weak; (6) appendices: every formula as implemented, tests, run ids, Slurm accounting, every choice made.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
