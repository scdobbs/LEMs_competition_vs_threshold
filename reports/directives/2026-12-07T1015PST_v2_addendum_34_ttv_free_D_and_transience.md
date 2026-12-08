# [2026-12-07 10:15 PST] Addendum 34: Tennessee Valley, does the nonlinear model recover D, and is the hillslope form transience?

Two parts: a 2D fit of the nonlinear split model with D free, and a 1D test of whether a transient linear hillslope looks like the nonlinear steady state. One stop, at the end. Readings are written in §4, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) compares the **AD model** (incision and diffusion in every cell) with the **split model** (stream-power incision on channel cells, hillslope creep elsewhere) at Tennessee Valley (TTV). The nonlinear split model fits the elevations with Heimsath et al.'s (1999) field D = 0.0025 m²/yr and K₀, fitting only the critical slope S_c. **D was held, so that shows consistency, not recovery.** This addendum asks two questions:

1. **Does the model recover D?** Fit D instead of holding it.
2. **Is the nonlinear fit really transience?** (George Hilley, 4 Dec.) Tennessee Valley hillslopes are planar and less convex than linear diffusion gives at steady state. That could be nonlinear transport at steady state, or linear transport adjusting to a recent rise in channel lowering. The two may make similar forms.

**Why the two belong together.** At steady state the topography constrains only D/U (and K/U), not D. Heimsath's D came from ridgetop lowering (about 35 m/Myr) and crest curvature; the model uses U = 65 m/Myr from the channels. The model's own crests are 1.7 × too sharp at 65 m/Myr and match at 35 m/Myr. So a recovered D must be read at a stated rate, and which rate the hillslopes reflect is George's transience question.

### 0.2 What is settled (do not reopen)

- **Fits (Addenda 23, 26).** U = 65 m/Myr, K₀ = 1.338 × 10⁻⁵ (k_s = 4.859), m = 0.33. Nonlinear split model on the lidar's network: flux form, tangent clip (N15), D = 0.0025 m²/yr, K = K₀, S_c = 0.561321 (the lowest S_c with at most 1 % of interior hillslope cells at the slope limit), misfit 550.6 m². Misfit is the mean squared elevation error inside the M&D study area.
- **Solver (Addenda 29, 32).** Stepping S_c down from 1.0, each solve starting from the last converged one, with a Newton cap of 60, is what converges. Solves that stop on the line search say little about whether a solution exists.
- **Crest curvature (Addendum 27, part A, panel A3).** On the model's own crests the nonlinear model at 65 m/Myr is 1.7 × too sharp; at 35 m/Myr it matches (0.97 ×).
- **Barred:** never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. The `study_area` polygon is fine.

### 0.3 Read, in order

1. The Addendum 26 report (the nonlinear fit, Appendix E); the Addendum 27 report part A (crest curvature); the Addendum 29 report §6 (the pilot ladder); the Addendum 25 report (Heimsath's D, hilltop cells); the Addendum 32 report §3.
2. Scripts: `a26_nonlinear.py`, `a29_pilot.py`, `a32_loop.py`, `src/lemcvt/models/nonlinear_newton.py`, `partitioned_nonlinear.py`.
3. This file.

### 0.4 Paths

| what | where |
| --- | --- |
| Addendum 26 run (surface A1, the fit) | `$GROUP_HOME/lemcvt_results/20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing/` |
| Addendum 29 run (pilot solves on the lidar's network) | `$GROUP_HOME/lemcvt_results/20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot/` |
| Addendum 23 run (domain, lidar network) | `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/` |
| Addendum 25 run (hilltop cells, curvature) | its run directory, as given in the Addendum 25 report |

### 0.5 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; no submission over 300 core-hours; time limits at most 2 × a printed estimate; nothing heavy on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters or point clouds.
- Code `reports/v2/scripts/a34_*.py`, figures `reports/v2/figures/a34/`, run directory `*_a34_ttv_free_D_transience/`. Addendum 33 and its two follow-ups (hit rate, registration jitter) are finished and committed; do not change their files. No package change is expected; the Newton cap is an argument.
- **Before starting:** confirm `v2.3-tiles` against `origin`; the Addendum 32 and 33 reports must be committed. Run the tests on `serc`. Where this file and the repo disagree, the repo wins: report and stop.

### 0.6 How Steve wants results reported

As Addendum 33 §0.6. No em dashes.

## 1. Part A: the nonlinear split model with D free

**Setup.** The lidar's network (Addendum 23 mask, no minimum-area rule, for continuity with the Addendum 26 fit). U = 65 m/Myr, K = K₀, flux form, tangent clip, Addendum 23 domain options.

**D ladder:** 0.0010, 0.0015, 0.0020, 0.0025, 0.0030, 0.0035, 0.0040, 0.0050, 0.0065, 0.0080, 0.0100 m²/yr. One job per D, in parallel.

**At each D, the S_c ladder:** 1.00, 0.90, 0.80, 0.75, 0.70, 0.65, 0.62, 0.60, 0.58, 0.56, 0.54, 0.52, 0.50, 0.48, 0.45, stepping down; each solve starts from the last converged solve at that D (the first from the Addendum 26 A1 surface); Newton cap 60. Record every solve: converged or not, iterations, mass-balance error, misfit inside the study area, and the share of interior hillslope cells at the slope limit inside the study area. **Hillslope** here excludes valley floor by the rule of `a29b_clip_location.py` (12 m block slope under 0.10, in a patch touching a lidar channel cell), as in Addendum 32. Also record the share by Addendum 26's original rule (all interior hillslope cells over the whole domain).

**Check before the ladder is read:** at D = 0.0025, Addendum 26's rule must give S_c 0.561321 back (0.89 % at the limit, misfit 550.6 m²). If it does not, report and stop. Report also what S_c,1% gives at D = 0.0025 under this addendum's rule, so the two rules can be compared.

**Fitted S_c at each D, two ways:**
- **S_c,1%** (primary, as the original fit): the lowest S_c on the ladder with a converged solve and at most 1 % of interior hillslope cells at the limit inside the study area. Its misfit is the D profile.
- **S_c,best:** the converged solve with the lowest misfit regardless of the limit share; report its share.

**Report:**
1. **The misfit profile:** misfit at S_c,1% against D (and against S_c,best), with the best D and the range of D whose misfit is within 5 % of the minimum.
2. **D/U** at the best D, and the D it implies at U = 35 m/Myr (best D × 35 / 65).
3. **Crests:** at the best D, the model's crest curvature on its own crests against the lidar's (the Addendum 27 part A method).
4. **K check:** at the best D and its S_c,1%, re-fit K with D and S_c held; report K / K₀.

**Cost.** Addendum 29 solves took 500 to 2,500 s each; up to 15 solves per D, 11 values of D. Print an estimate; expected 15 to 30 core-hours. **Guard: stop and report at 60 core-hours.** Make every job resumable.

## 2. Part B: transient linear hillslope against nonlinear steady state (George)

**1D model.** A hillslope from a divide (no flux) to a channel (prescribed lowering), length L, 1 m spacing, uplift relative to base level.

**Profiles to compare:**
- **Nonlinear steady state:** flux D S / (1 − (S / S_c)²) with D = 0.0025 m²/yr, S_c = 0.561321, U = 65 m/Myr; also with Part A's best D and S_c,1% if Part A finishes first.
- **Transient linear:** linear flux D S with D = 0.0025 m²/yr. Start from the linear steady profile at 35 m/Myr (the ridgetop rate). At t = 0 raise the channel lowering to 65 m/Myr and run forward until the profile is within 1 % of its new steady state. Save the profile every 5 kyr.

**L.** The median ridge-to-channel length on the lidar inside the study area, measured by the Part B profile rule below; also 0.5 × and 2 × that length.

**Comparison.** Relief-normalised profiles (z / relief against x / L). For each saved transient time, the RMS difference from the nonlinear steady profile, as a share of relief. Also the slope over the lower half, and the curvature at the crest × D against the crest lowering rate.

**If the best match over time differs from the nonlinear steady form by more than 2 % of relief (reading T-1), compare with the lidar:**
- **Profiles:** from Addendum 25's hilltop cells inside the study area, follow the lidar's 1 m D8 steepest descent to the first channel cell of the lidar's network; keep profiles 40 to 200 m long that do not cross a road; draw 30 at random with a fixed seed.
- **Fit each profile** with the nonlinear steady form (D/U and S_c free) and with the transient linear form (time since the rate change free; D and both rates fixed); report the RMS of each, in metres and as a share of relief, and which fits better.

**Cost.** Minutes on 2 CPUs.

## 3. Figures (rules of §0.6)

1. **Do the elevations pick out a D?** Misfit at S_c,1% against D (log axis, stated), with Heimsath's 0.0025 and 0.0025 × 65 / 35 marked; S_c,1% against D in a second panel; the limit share at S_c,best in a third.
2. **Does a transient linear hillslope look like a nonlinear steady one?** Relief-normalised profiles: the nonlinear steady state, the transient at several times, the linear steady state at 35 and at 65 m/Myr; beside them, the RMS difference against time.
3. **Which form do Tennessee Valley hillslopes follow?** (Only if T-1 holds.) Map of the 30 profiles on the hillshade, and per profile the RMS of the two fits.

## 4. Readings (written now)

- **D-1, D is identified:** the range of D whose misfit at S_c,1% is within 5 % of the minimum spans at most a factor of 2.
- **D-2 (descriptive, both reported):** the best D at U = 65 m/Myr lies within a factor of 1.5 of (a) 0.0025 m²/yr, Heimsath's D taken at the channel rate, or (b) 0.0046 m²/yr, Heimsath's D scaled to the channel rate (0.0025 × 65 / 35).
- **T-1, the forms differ:** no saved time of the transient linear profile comes within 2 % of relief (RMS) of the nonlinear steady profile, at the median L.
- **T-2 (descriptive, only if T-1 holds):** the number of the 30 lidar profiles fitted better by each form.

**Planner's expectations:** D-1 holds, but only loosely, with misfit falling as D rises toward the best value; the best D is near 0.004 to 0.005, so D-2(b) holds and D-2(a) does not (the crests are 1.7 × too sharp at 0.0025 and 65 m/Myr); S_c,1% falls as D rises; K stays within 10 % of K₀. T-1 holds, because a transient linear hillslope keeps its old crest curvature while its lower slope steepens, which the nonlinear steady form does not do. In T-2 most profiles favour the transient form, consistent with the crests matching the ridgetop rate.

## 5. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_free_D_transience.md`. Outline: (1) plain summary, at most 10 lines: D-1, D-2, T-1, T-2; (2) state check; (3) Part A: every solve in one table per D, the misfit profile, D/U, crests, K; (4) Part B: the 1D comparison, then the lidar profiles if run; (5) the planner's expectations, held or not; (6) what the evidence supports and where it is weak; (7) decisions needed; (8) appendices: rules and verdicts, run ids, Slurm accounting, every choice made.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
