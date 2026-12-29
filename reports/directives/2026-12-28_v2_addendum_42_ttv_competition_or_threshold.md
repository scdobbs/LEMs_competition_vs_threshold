# [2026-12-28 15:30 PST] Addendum 42: Tennessee Valley, does competition between creep and incision set where channels begin?

Montgomery and Dietrich (1992) argued that a threshold sets where channels begin. They also said that their data "do not refute" the competing idea of Smith and Bretherton (1972), that the limit falls where water erosion outpaces creep. We now have what they lacked: an independent soil diffusivity, 1 m lidar, and a model of the competition. Test it at field values. Part A uses stored surfaces and cheap linear solves. Part B adds nonlinear creep to the mixed model. One stop, at the end. Readings are in section 5, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) compares two ways of combining channel incision and hillslope creep on a grid:

- **Mixed model (AD):** stream-power incision and creep act in every cell. This is the standard model of competition.
- **Split model:** stream power on channel cells, creep on all others. A field threshold (area x slope squared) decides which is which.

Tennessee Valley (TTV) is the test site. Montgomery & Dietrich (1989, 1992; "M&D") mapped its channel heads, and Heimsath et al. (1999) constrain its diffusivity.

### 0.2 The two hypotheses, and what each predicts

- **Competition:** the landscape turns from convex to concave where incision begins to outpace creep. At steady state the mixed model obeys KA^mS = U + D x Laplacian(z), so this turn is also where KA^mS = U. The scale is l_c = (D/K)^(1/(2m+1)), which does not depend on the grid.
- **Threshold:** channels begin only where flow exceeds a limit, farther downslope. Between the turn and the channel head, stream power predicts incision but no channel forms.

**Two different points must be kept apart:**

- **Valley start (V):** the convex-to-concave turn. M&D (1992, p. 829) name this as the point competition should predict, and Perron et al. (2009) tested competition against valley *spacing*, not channel heads.
- **Channel head (H):** where a channel with banks begins. M&D mapped this.

Competition could set V while a threshold sets H. The test must allow for that.

### 0.3 What is already known (seen before this was written)

- l_c at field values (K0 = 1.338e-5, D = 0.004643, m = 0.33) is 33.9 m. With D from 0.0025 to 0.0059 it is 23 to 39 m.
- The mapped heads lie a median 152 m from the divide on the lidar, and 120 m in M&D Table 1.
- The mixed model's own heads lie a median 34 m from the divide, but that uses the area x slope squared rule on a surface 9 times too steep. Its agreement with l_c may be a coincidence, so it is not used here as evidence.
- At M&D's 63 field heads (their Table 1 areas and slopes), K0 A^m S is 1.23 to 2.75 times U, median 1.8. At the same slopes, K0 A^m S would reach U at a median 17% of the head's area (about 1,200 against 7,400 m2).
- That excess would be balanced by creep if the hollows had a Laplacian near 0.011 per m (0.8 U/D). Whether they do is not known. This is the strongest argument for competition, and Part A tests it.

### 0.4 What is settled (do not reopen)

- U 65 m/Myr, K0 1.338e-5, m 0.33, n 1, D 0.004643 m2/yr, S_c 0.50. The Addendum 23 domain, outlets and no-flux edges.
- Flow routing is fixed from the lidar on each grid, as in Addendum 36.
- The 67 mapped heads and hollows in `data/ttv/`.
- **Barred:** never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. The `study_area` polygon is fine.

### 0.5 Where things are (under `$GROUP_HOME/lemcvt_results/`)

| What | Path |
| --- | --- |
| Mixed model at field values, 1, 2, 4, 8 m | `20261211T181538Z_a36_ttv_published_AD_fixes/` |
| Split models on their own networks (nonlinear pass 5, linear pass 20) | `20261208T203543Z_a34c_ttv_K_D_scorecard/du71/` |
| Nonlinear-creep-in-every-cell solver and its tests | Addendum 37 code; run `20261214T185437Z_a37_ttv_hergarten_nonlinear/` |
| Domain, study area, lidar grids | `20261124T173105Z_a23_ttv_domain_roads_heads_channelization/` |
| Divide-to-head paths (longest upslope path, 12 m blocks) | `reports/v2/scripts/a40c_measure.py` |

Read first: the Addendum 40 paste a40-3 report (`20261228T1035PST_ttv_divide_to_head.md`), the Addendum 37 report (solver and continuation), this file.

### 0.6 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; time limits at most 2 x a printed estimate; nothing heavy on login nodes. Read `/etc/agents/AGENTS.md` first.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds, `working-with-steve.md`, `cry_for_help.txt` or the geology map.
- Code `reports/v2/scripts/a42_*.py`; figures `reports/v2/figures/a42/`; run directory `*_a42_ttv_competition/`. Do not change any earlier addendum's files.
- **Before starting:** confirm `v2.3-tiles` against `origin`; the paste a41-2 report (`20261228T1420PST_ttv_loop_passes.md`) must be committed; no job running. Where this file and the repo disagree, the repo wins: report and stop.
- Commit and push on `v2.3-tiles`. Never merge or tag.

### 0.7 How Steve wants results reported

Simple first. Plain names ("mixed model", "real landscape", "nonlinear split model"). Figure titles are questions; captions "What it shows" only, short. `a35_pubstyle.py`. Render and look at every figure. Observations separate from interpretation. No em dashes. American spelling.

## 1. One set of paths, one measure

**Paths.** For each of the 67 mapped heads, take the path from the divide to the head and 150 m beyond it, down the lidar's flow path. Above the head this is the longest upslope path of `a40c_measure.py`, joined through block centers. Use the same 67 paths on every surface, and say how many are usable.

**Curvature.** Smooth every surface with the same Gaussian, sigma 8 m, then take the 9-point Laplacian on a 4 m grid. Sensitivities: sigma 4 and 12 m. Grids coarser than 4 m keep their own spacing.

**Valley start V.** The distance from the divide to the first point where the Laplacian is positive and stays positive for at least 24 m of path. Record "none" where that never happens within the path. Sensitivity: 12 m and 48 m.

**Predicted incision ratio.** I/U = K0 A^m S / U along each path on the lidar, with area and M&D-style slope from the 12 m blocks (the Addendum 27 statistic). First check: the median area at the mapped heads must be within a factor of 1.5 of 7,400 m2. If not, stop and report.

**Creep supply.** C/U = D x Laplacian / U on the lidar along the same paths, on 12 m blocks so that all three terms share one surface. Also with nonlinear creep (flux form, S_c 0.50) where slope is below 0.45; report the share of path left out.

## 2. Part A: stored surfaces and linear solves

1. **V on every surface:** real landscape; mixed model at 1, 2, 4 and 8 m; nonlinear split model. The linear split has no concave hillslope by construction, so report it as "none".
2. **Mixed model at two other diffusivities:** new linear solves at 4 m with D = 0.0025 and 0.0059. Report V against l_c for the three values of D.
3. **V against H, hollow by hollow,** on the real landscape: medians, middle halves, and H minus V.
4. **The balance in the hollows.** On the real landscape, for path points between V and H, report medians of I/U, C/U and the balance B = I / (U + C). B near 1 means creep supply can hold the hollow without a channel, as competition requires. B well above 1 means stream power predicts net incision where none has made a channel. Give B at the mapped head, over the last 50 m above it, and over the first 50 m below it.

## 3. Part B: the mixed model with nonlinear creep

Same equation, with creep flux D S / (1 - (S/S_c)^2) in every cell. This is the best case for competition, because nonlinear creep moves more soil on steep slopes and pushes the balance point downslope.

- **Solver:** the Addendum 37 solver with incision on every cell and no correction factor. Before use, check that S_c to infinity reproduces the stored linear mixed surface at 8 m to 1e-8 relative.
- **Continuation:** start S_c at 1.5 x the largest gradient of the linear surface, at least 12 geometric steps to 0.50, halving a failed step up to 4 times. Addendum 32 acceptance rule.
- **Order:** 8 m, then 4 m, then 2 m. Run 1 m only if the 2 m run finishes under 10 core-hours.
- **If S_c 0.50 cannot be reached** on a grid, stop that grid and report the lowest accepted S_c. Do not change K, D or U to get there. The mixed model needs very steep channels, so there may be no steady landscape at 0.50. That would itself be a result.
- **Report per grid:** S_c reached, solver status, share of cells at the slope limit, V, relief, hillslope gradient / lidar, and channel steepness / expected.

## 4. Figures

1. **"Where does each surface turn from convex to concave?"** Distance from the divide, one row per surface: median and middle half of V. Mapped heads (H) and l_c (23 to 39 m) as bands.
2. **"Does creep balance incision in the hollows?"** Medians of I/U and (U + C)/U along the paths on the real landscape, against distance from the mapped head (negative is upslope), with middle halves.
3. **"What do the paths look like?"** One 400 m window on the hillshade: paths, V on the real landscape, V on the mixed model, mapped heads.

## 5. Readings (written now)

"Matches" means the ratio of the two medians is between 0.67 and 1.5. The main case is sigma 8 m and 24 m of path. Report how each reading changes under the sensitivities.

- **C-1, the prediction is stable.** V on the linear mixed model differs by less than 25% among the 2, 4 and 8 m grids, and grows with D.
- **C-2, competition sets valleys.** V on the real landscape matches V on the linear mixed model (4 m grid).
- **C-3, competition sets channels.** V on the linear mixed model matches H on the real landscape.
- **C-4, nonlinear creep rescues it.** V on the nonlinear mixed model matches H, on the finest grid that reached S_c 0.50. If none did, UNREADABLE, and report what was reached.
- **C-5, creep holds the hollows.** Median B over the last 50 m above the mapped heads is between 0.8 and 1.25.
- **C-6, something changes at the head.** Median B over the 50 m below the mapped heads differs from the 50 m above by more than the middle half of B above them.

**What each outcome means (fixed now):**

- **C-2 holds, C-3 and C-4 fail:** two limits. Competition sets where valleys begin, and channels need something more, consistent with a threshold.
- **C-2, C-3 and C-4 all fail:** at field rates, competition sets neither valleys nor channels at this site.
- **C-3 or C-4 holds:** competition can explain the channel heads. The paper must not claim that a threshold is required. If only C-4 holds, the creep law is what sets the scale.
- **C-4 unreadable:** competition is tested with linear creep only. Say so wherever the result is used.
- **C-5 holds:** the hollows are in balance as competition requires, so do not claim that stream power predicts channels where none exist.
- **C-5 fails with B above 1.25:** predicted incision exceeds uplift and creep supply together where no channel exists, which is evidence for a limit on incision.
- **In every case:** this tests competition at field rates at one site. It does not prove a threshold, because no threshold is measured here.

**Planner's expectations:** C-1 holds. C-2 uncertain. C-3 fails. C-4 uncertain: a hand estimate gives 55 to 118 m, depending on how the nonlinear diffusivity is defined. C-5 uncertain. C-6 no expectation. Report each as held or not.

## 6. Caveats to state in the report

- K0 comes from channels and is applied upslope of them. That is the competition hypothesis, but it is also an extrapolation.
- Ridges lower at about 35 m/Myr and basins at 65, so the site is not in steady state.
- M&D report that Holocene infilling and recent grazing have moved some channel heads. They argue the present positions are close to the long-term ones.
- Routing is fixed from the lidar, so no model chooses where its valleys run, only how far up they reach.
- The Laplacian on lidar is noisy. The median matters, not single paths.

## 7. Cost

Part A under 3 core-hours. Part B is unknown: print an estimate after the 8 m run. **Guard: stop and report at 60 core-hours in total.**

## 8. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_competition_or_threshold.md`:

1. Plain summary, at most 8 lines: which outcome of section 5, then C-1 to C-6.
2. State check and the area check of section 1.
3. Part A, with Figures 1 to 3.
4. Part B.
5. Readings and expectations, held or not, with the sensitivities.
6. Where it is weak.
7. Appendices: formulas as implemented, per-hollow table, run ids, cost, every choice made.

Save this directive as `reports/directives/2026-12-28_v2_addendum_42_ttv_competition_or_threshold.md`.

**Stop.** Do not add an erosion threshold to the mixed model, fit any parameter, or edit the paper's figures. Do not merge or tag.
