# [2026-12-04 08:30 PST] Addendum 32: Tennessee Valley, the nonlinear split model on its own channel network, with a minimum channel area

One self-consistent run of the nonlinear split model, scored against the real landscape. One stop, at the end. Readings are written in §5, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) compares the **AD model** (incision and diffusion in every cell) with the **split model** (stream-power incision on channel cells, hillslope creep elsewhere) at Tennessee Valley (TTV), where Montgomery & Dietrich (1989, 1992; "M&D") mapped channel heads in the field. Steve picked 67 heads and traced 67 colluvial hollows on M&D's Fig. 3, registered to the 2019 lidar. The open question this addendum answers: does the nonlinear split model, with field D and K₀, still work when it finds its own channel network, and where does it put its heads?

### 0.2 What is settled (do not reopen)

- **Fits (Addenda 23, 26).** U = 65 m/Myr, K₀ = 1.338 × 10⁻⁵ (k_s = 4.859), m = 0.33. Nonlinear split model on the lidar's network: D = 0.0025 m²/yr, K = K₀, S_c = 0.561321, flux form, tangent clip (N15), misfit 550.6 m², 0.89 % of interior hillslope cells at the slope limit.
- **Head rule (Addendum 27 §4.3).** 12 m block means, full-site lattice, fill, D8, A·S² with the M&D-style slope rule, upstream maximum; a channel starts where it first reaches **876.3 m²**; seed at the largest-area 1 m cell of the block; trace downstream on the lidar's 1 m D8.
- **Scoring (Addendum 29).** Upper hollow, flow version (U_L); position p; classes; "too high"; Δ against the real landscape through the same rule, hollow by hollow. The real landscape: too high in 16 of 67, median p −23 m. The 1605 clip check's valley-floor rule (12 m block slope under 0.10, in a 4-connected patch touching a lidar channel cell).
- **The three quick checks of 3 Dec** (`reports/v2/20261203T1605PST_ttv_clip_location_check.md`, `…1615PST_ttv_steep_channel_check.md`, `…1840PST_ttv_trimmed_network_solve.md`):
  - A channel cell's stream-power bed slope S0 = 4.859 A^−0.33 exceeds S_c where its 1 m D8 area is under **A_min = (k_s / S_c)^(1/m) = 692.5 m²**. Every such cell on the model's own first-pass network was a gained cell (1,263).
  - With those cells made hillslope, the share of interior hillslope cells at the limit inside the study area fell from 2.46 % to 0.75 % (control 0.66 %). The remaining excess is valley floor, which the trim did not change.
  - That solve did not converge: Newton stalled at a relative residual of 3.7 × 10⁻⁶ (mass-balance error 4 × 10⁻⁵); two starts agreed on the clipped cells to 95 of about 39,750.
- **The 1 % rule is no longer a stop rule.** The share at the slope limit is reported, split hillslope and valley floor, inside the study area and over the domain.
- **Dropped:** AD rule 2; the bracket classes as a pass mark; the M&D Fig. 5 zone map.
- **Barred:** never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. The `study_area` polygon is fine.

### 0.3 Read, in order

1. The three quick-check reports of 3 Dec, then the Addendum 29 report §4 and §6, then the Addendum 28 report §4.
2. Scripts: `a29d_trimmed_solve.py`, `a29c_steep_channel.py`, `a29b_clip_location.py`, `a29_pilot.py`, `a29_common.py`, `a28_selfcons.py` (the loop, its stop and cycle rules, the smooth correction for new channel cells).
3. This file.

### 0.4 Paths

| what | where |
| --- | --- |
| Addendum 29 run (pilot surfaces, `clipcheck/`, `steepcheck/`, `trim/`) | `$GROUP_HOME/lemcvt_results/20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot/` |
| Addendum 28 run (loop code paths, networks) | `$GROUP_HOME/lemcvt_results/20261203T010403Z_a28_ttv_hollow_bracket_test/` |
| Addendum 26 run (surface A1 at S_c 0.561321) | `$GROUP_HOME/lemcvt_results/20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing/` |
| Addendum 23 run (domain, lidar network mask) | `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/` |
| Steve's heads and hollows | `data/ttv/` (hashes checked in code, as Addendum 29) |

### 0.5 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; no submission over 300 core-hours; time limits at most 2 × a printed estimate; nothing heavy on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds or a geology map.
- Code in `reports/v2/scripts/a32_*.py`, figures in `reports/v2/figures/a32/`, a run directory `*_a32_ttv_nonlinear_selfconsistent/`. No package change is expected; the Newton cap is an argument.
- **Before starting:** confirm `v2.3-tiles` against `origin`. The Addendum 29 report and the three quick checks must be committed; if any is not, commit them first, unchanged, as their own commits. Confirm no job is running. Run the tests on `serc`. Where this file and the repo disagree, the repo wins: report and stop.

### 0.6 How Steve wants results reported

Plain names ("nonlinear split model, self-consistent", "real landscape through the same rule"); codes only in appendices. Figure titles are questions; captions "How to read" and "What it shows"; numbers in captions, not on plots; say which way is better; maps on the 1 m hillshade with scale bar and north arrow. Render and look at every figure and say so. Observations separate from interpretation. No em dashes.

## 1. Why

The nonlinear split model fits TTV with field values on the lidar's channels, but has never been run on a network it finds itself. Addendum 28's loop stopped at pass 1 under the 1 % rule. The 3 Dec checks traced most of the excess to channel cells steeper than S_c. Such a channel cannot exist beside hillslopes whose slope cannot exceed S_c. With K₀, U and S_c fixed, that gives a minimum channel area, which the head rule did not respect.

## 2. The run

**Model, held throughout:** nonlinear split model, flux form, tangent clip, U, D = 0.0025 m²/yr, K = K₀, S_c = 0.561321, Addendum 23 domain options. Nothing is re-fitted.

**Minimum-area rule (new):** A_min = (k_s / S_c)^(1/0.33), computed in code and asserted to be 692.5 ± 1 m². On every network the model is solved on, any channel cell whose 1 m lidar D8 area is under A_min becomes hillslope. This applies to all channel cells, kept or gained. Report at pass 0 how many cells of the lidar's network it removes (the 1615 check found 196).

**Loop:**
1. **Pass 0:** the lidar's network (Addendum 23 mask, 20,995 cells) with the minimum-area rule applied. Solve from the Addendum 26 A1 surface.
2. **Each pass:** apply the head rule at 876.3 m² to the model's current surface, trace downstream on the lidar's 1 m D8, apply the minimum-area rule, then solve. Start from the previous pass's surface with Addendum 28's smooth correction for new channel cells; cells that leave the network start at their current elevation.
3. **Solve acceptance:** Newton, cap 60. A solve that converges by the package's tolerance is accepted. A solve that does not converge is **accepted and flagged** if its relative residual is at most 1 × 10⁻⁵ and its mass-balance error at most 1 × 10⁻⁴ (the 1840 trimmed solve met both). Otherwise, retry once from the last accepted surface stepped through S_c 0.65, 0.60, 0.58, 0.561321; if that also fails, stop and report.
4. **Stop:** settled when under 0.5 % of network cells change in a pass; a cycle is a network within 0.5 % of an earlier one; at most 20 passes. The scored pass is as Addendum 28 (the last if settled, the lowest-misfit pass of the last cycle if cycling, else the last, flagged).

**Record per pass:** heads, channel cells, cells removed by the minimum-area rule, share changed, Newton outcome (converged / accepted and flagged / failed), iterations, relative residual, mass-balance error, misfit inside the M&D study area, and the share of interior cells at the slope limit, split hillslope / valley floor, inside the study area and over the domain.

**Cost:** Addendum 29 warm-started solves took 500 to 650 s when they converged; a stalled solve took up to about 75 min. Print an estimate first. Guard: stop and report at 40 core-hours. Make the job resumable.

## 3. Scoring (on the scored pass)

1. The Addendum 29 scoring with U_L at 876.3 m²: classes, p, too high, and Δ against the real landscape through the same rule, hollow by hollow, with the counts within 5, 10 and 15 m. Rows beside it, from stored output: real landscape, AD model, linear split model (self-consistent, K and D held), nonlinear split model (one pass).
2. The Addendum 31 area–slope band count for the new model's starts (read on the lidar, Addendum 31's rule), beside the existing rows.
3. The 1 m D8 area at each of its channel heads (median, middle half), beside Steve's heads' head-cell area (Addendum 28: median 729 m²).

## 4. Figures (rules of §0.6)

1. **Does the nonlinear model's own network settle?** Per pass: channel cells, share changed (with the 0.5 % line), misfit, and the share at the slope limit inside the study area (hillslope and floor as two lines, the control's values marked).
2. **Where does each model start relative to the real landscape in the same hollow?** As Addendum 29 Figure 3, with the new row added.
3. **Where are its channels and the cells at the limit?** Map of the domain: the scored network (kept, gained, removed by the minimum-area rule), cells at the limit (hillslope / floor), study area outlined.
4. **Do its heads fall where the field heads do?** The Addendum 31 area–slope plot with a panel for the new model.

## 5. Readings (written now)

- **L-1, the network settles:** the run settles or cycles (period at most 3) within 20 passes.
- **L-2, the hillslopes stay off the limit:** at the scored pass, inside the study area, interior hillslope cells at the limit are at most 1.0 % of interior hillslope cells (control 0.66 %). Valley floor reported beside it, no pass mark.
- **L-3, too high:** H-1 of Addendum 29 (too-high share at least 0.3 above the real landscape's). Expected not to hold.
- **P-2 (descriptive):** median Δ against the real landscape and the count within 10 m, beside the linear self-consistent (−8 m, 30) and nonlinear one-pass (+1 m, 18) rows.

**Planner's expectations:** the minimum-area rule removes under 300 cells at pass 0; L-1 does not hold (the linear loop never settled), but the network size and classes stabilise within about 5 passes; L-2 holds; L-3 does not hold; median Δ within ±15 m of the real landscape, a little lower than the one-pass model because the rule removes the steepest tips; some solves accepted and flagged.

## 6. Report and stop

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_nonlinear_selfconsistent.md`. Outline:

1. Plain summary, at most 10 lines: L-1, L-2, L-3, P-2.
2. State check, including the commits of §0.5.
3. The run: the per-pass table, every solve's outcome, which solves were accepted and flagged.
4. Scoring (§3) with the comparison rows.
5. The planner's expectations, held or not.
6. What the evidence supports and where it is weak (observation separated from interpretation).
7. Decisions needed.
8. Appendices: rules and verdicts, the per-hollow table, run ids, Slurm accounting, every choice made.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
