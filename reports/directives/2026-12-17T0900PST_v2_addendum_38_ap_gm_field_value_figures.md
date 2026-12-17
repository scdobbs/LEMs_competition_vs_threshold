# [2026-12-17 09:00 PST] Addendum 38: Allegheny Plateau and Gabilan Mesa, the Tennessee Valley test repeated as supporting evidence

Repeat the Tennessee Valley (TTV) field-value comparison at the Allegheny Plateau (AP) and Gabilan Mesa (GM): the same four surfaces (real landscape, AD, linear split, nonlinear split), the same parameters-from-the-field approach, the same measures, and the same three paper figures (slope against area, area against slope at heads, 3D landscapes). TTV is the main result because Montgomery and Dietrich mapped its channel heads; AP and GM show that the result is not special to TTV. Keep it simple: one domain per site, field values, no fitting except where TTV also fitted. Two stops: after Part 0 (set-up, for the planner to check) and at the end. Readings are written in section 6, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) argues that the co-located AD model (stream-power incision and linear diffusion in every cell) is structurally flawed and resolution-dependent, and that partitioning channels from hillslopes is required, with nonlinear creep on the hillslopes. At TTV, at field values (K₀ from the lidar's channel profiles, D from Heimsath et al. 1999), on one surface set:

- AD's slopes are 7.3 × the lidar's below 10⁴ m² and its relief is kilometers too high;
- both split models match the channels (partly by construction, since K₀ comes from the lidar);
- only the nonlinear split model matches the hillslopes (gradient 0.96 ×, crest curvature 0.94 × the lidar's) and puts its heads where the field heads are;
- the linear split model's hillslopes are 1.5 to 2 × too steep.

AP and GM were the original paper's sites (five 1 km² tiles each, Perron et al. 2012 parameters). They have no mapped channel heads, so they cannot repeat the head test against field data. They can repeat everything else, and the heads can be compared with the real landscape's own heads under the same rule.

### 0.2 What is settled (do not reopen)

- **The TTV method** (Addenda 23 to 35, scorecard report section 3.4): one domain of whole basins with held outlets and no-flux divides; steady solves at field values; the split models on networks found by the area × slope² head rule on 12 m blocks; the nonlinear split model in flux form with the tangent clip and the minimum channel area A_min = (k_s/S_c)^(1/m); the measures and figure styles of Addendum 35 (`a35_pubstyle.py`).
- **Continuation for the nonlinear solves** (Addendum 37, paste a37-2): start S_c at 1.5 × the starting surface's largest gradient, step geometrically to the target in at least 12 steps, halve a failed step up to 4 times, Addendum 32 acceptance rule. Do not use a fixed ladder starting at 2.0.
- **Published site values** (Perron et al. 2012), for reference and for D:

| Site | Erosion rate E (m/yr) | D (m²/yr) | K (m^(1−2m)/yr) | Concavity θ |
| --- | --- | --- | --- | --- |
| Allegheny Plateau | 5.5 × 10⁻⁵ | 1.0 × 10⁻² | 1.25 × 10⁻⁵ | 0.37 |
| Gabilan Mesa | 1.47 × 10⁻⁴ | 1.24 × 10⁻² | 1.0 × 10⁻⁴ | 0.35 |

### 0.3 Read, in order

1. The scorecard report (`reports/v2/20261208T1245PST_ttv_K_D_scorecard.md`), sections 3 and 3.4, and its Table 8.
2. The Addendum 35 report (`reports/v2/20261210T1100PST_ttv_slope_area_heads_map.md`), sections 3, 11, 14, 15, 16: every measure and figure to repeat.
3. The Addendum 23 report section 2 and Appendix E (how the TTV domain was built), and the Addendum 27, 28 and 32 directives (head rule, own-network loop, minimum area).
4. The Addendum 37 report, section 3.1 and appendix A (continuation ladder, solver).
5. The Addendum 13 to 18 reports and data paths for the AP and GM 1 m lidar and the original tiles (`$LEMCVT_DATA`).
6. This file.

### 0.4 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; no submission over 300 core-hours; time limits at most 2 × a printed estimate; nothing heavy on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds, `working-with-steve.md`, `cry_for_help.txt` or the geology map.
- Code `reports/v2/scripts/a38_*.py`, figures `reports/v2/figures/a38/`, run directory `$GROUP_HOME/lemcvt_results/*_a38_ap_gm/`. Reuse the TTV scripts by import or by a site switch; do not change any earlier addendum's files or outputs.
- No package change unless Part 0 shows one is needed; then tests, the full suite on `serc`, and an entry in `docs/numerics_changes.md`.
- **Before starting:** confirm `v2.3-tiles` against `origin`; no job running. Where this file and the repo disagree, the repo wins: report and stop.
- Commit on `v2.3-tiles`. Never merge or tag.

### 0.5 How Steve wants results reported

Simple first. Plain names ("real landscape", "AD model", "linear split model", "nonlinear split model"); codes only in appendices. Figure titles are questions; captions "What it shows" only, short. No em dashes. American spelling. Render and look at every figure and say so. Every choice goes in an appendix.

## 1. Part 0: set-up for each site (then STOP for the planner)

Do this for AP and for GM, and report before any solve.

1. **Domain.** Start from the tile shown for the site in the original paper's main-text figure (if unclear, the tile whose measured k_s, θ and hilltop curvature are closest to the site values, the original selection criterion; say which). Build a domain the Addendum 23 way: the whole basins above the points where flow leaves the tile with A ≥ 10⁴ m², those outlets held at the lidar's elevations, every other edge a no-flux divide. Measure inside the tile ("study area"). Report the domain's size in cells, the outlets, and a hillshade map with the tile and domain outlines.
2. **Concavity and K₀ from the lidar, as at TTV.** θ from a chi–elevation fit on the domain's channels; then k_s at that fixed θ by the Addendum 36 measure (study-area cells with A ≥ 10⁴ m²); m = θ, n = 1; K₀ = U/k_s with U = E. Report θ, k_s and K₀, beside Perron's θ and K for reference.
3. **D:** Perron et al.'s site value (the independent field value, as Heimsath's D is at TTV). Also report D from the domain's own 1 m hilltop curvature, D = E/(−∇²z_h), as a check, not used.
4. **S_c for the nonlinear split model.** Estimate it from the lidar alone with the Addendum 26 §2.2 E*–R* method (Roering et al. 2007). Report it with its interval. If the nonlinear split model cannot reach a steady solution at that S_c on the lidar's network, use the lowest S_c that it can reach, as at TTV, and say so.
5. **Head threshold.** There are no mapped heads, so the threshold cannot be field-calibrated. Use this rule, which needs only the lidar: on the lidar's 2 m-smoothed slope–area medians (Addendum 35 section 3), find the area A_t where the median slope turns onto the channel relation (two-segment fit in log space, the break point); set C_site = A_t × S_t², with S_t the lidar median slope at A_t. **Validate the rule on TTV first:** compute C the same way on TTV's lidar and report it against TTV's field threshold (876 m²) and its self-calibrated value (453 m²). Use TTV's 876 m² as a sensitivity at both sites.
6. **Domain checks:** the lidar's own heads under C_site (count, map), and the cost estimate for Part A.

**STOP and report Part 0.** The planner will confirm the domain, parameters and threshold before any solve.

## 2. Part A: the four surfaces at each site (after the planner's go)

All at the site's field values (U = E, K₀, m, D, S_c) on the site's domain at 1 m. Nothing fitted except S_c where section 1.4 says so.

1. **Real landscape:** the 1 m lidar.
2. **AD model:** steady solve at K₀ and D (Addendum 25's method).
3. **Linear split model on its own network:** the Addendum 28 own-network loop at C_site, from the lidar's network; stop when under 0.5 % of network cells change in a pass, at a cycle, or at 20 passes. Score the last pass (or the cycle rule of Addendum 28) and report whether it settled.
4. **Nonlinear split model on its own network:** the Addendum 32 loop with the minimum-area rule, at C_site; same stop rules, at most 10 passes; continuation as in section 0.2 for the first solve. Score as in item 3.

For each loop also keep pass 0 (the lidar's network) and report its measures beside the scored pass, so a reader can see how much the network loop moves the result.

## 3. Part B: measures and figures (per site)

**Table 1 per site** (one row per surface, as the scorecard's section 3.4 and Table 8): channel steepness ratio (Addendum 36 measure); hillslope gradient ÷ lidar and crest curvature ÷ lidar (scorecard method); relief in the study area; number of heads under C_site; median head area and slope read at the 12 m block, unsnapped (Addendum 35 Table 6). Add the slope–area factors of Addendum 35 Table 1 (below and above 10⁴ m², 2 m version, with the lidar check of section 3.1).

**Figures** (Addendum 35 publication versions and style, one set per site, file suffix `_AP` and `_GM`):

- **Figure A, slope against area:** "How steep is the landscape at each drainage area?" Exactly the Addendum 35 Figure A method (2 m smoothing, lidar density, 200-cell rule, channel bracket). Run the lidar check of section 3.1 first; if a site's lidar fails it at 2 m too, report and draw both.
- **Figure B, area against slope at channel heads:** "Where do the models start their channels?" There are no field heads, so the grey density is the **real landscape's own heads under C_site** (kernel estimate as Addendum 35 section 10), with each model's median and quartiles on top, all read at the 12 m block, unsnapped. Draw C_site as a thin dashed line. Caption must say the reference is the lidar's own heads under the same rule, not field-mapped heads.
- **Figure D, 3D landscapes:** "What do the landscapes look like?" Exactly Addendum 35 section 16 (terrain colors, each panel its own range and color bar, AD not detrended but compressed to fit with its factor stated, view and light as at TTV), in a 400 m window inside the study area chosen the Addendum 35 way (a window crossing at least two ridges and valleys), with panel E (profile, chosen as there: the edge-to-edge line whose weakest ridge is strongest; the lowest 250 m at true scale beside it). If a site's relief makes 400 m a poor window, choose the window size so it crosses two ridges and say so.
- **One combined summary figure across the three sites** (TTV numbers from the stored A35 results, not recomputed): "Is the result the same at all three sites?" For each site, the slope–area factor below 10⁴ m², hillslope gradient ÷ lidar and crest curvature ÷ lidar, by model. Simple grouped markers; no new measure.

## 4. Cost

Part 0: minutes. Part A: per site one AD solve and two loops (each pass a linear solve or a nonlinear Newton continuation); scale from TTV's timings by domain size. Print an estimate after Part 0. **Guard: stop and report at 80 core-hours for Part A and B together.** If a nonlinear loop alone would pass 40 core-hours, run pass 0 and pass 1 only, score pass 1, and report.

## 5. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ap_gm_field_values.md`. Outline: (1) plain summary, at most 10 lines; (2) state check; (3) Part 0 per site, including the TTV validation of the threshold rule; (4) results per site: Table 1, Figures A, B, D; (5) the summary figure across sites; (6) the planner's expectations, held or not; (7) where it is weak; (8) appendices: every formula and choice, run ids, Slurm accounting.

**Stop** after Part 0 and at the end. Do not merge or tag. Push after the Addendum 2 §5 check.

## 6. Readings (written now)

- **S-1 (slope against area):** below 10⁴ m², the nonlinear split model is closer to the lidar than the linear split model, and AD is the farthest, at each site.
- **S-2 (hillslopes):** the nonlinear split model's hillslope gradient and crest curvature are within 15 % of the lidar's; the linear split model's gradient is more than 1.3 × the lidar's.
- **S-3 (heads):** the nonlinear split model's median head is the closest of the three models to the real landscape's own median head (in log area and log slope); AD's is the farthest.
- **S-4 (AD):** AD's relief and slopes are far above the lidar's at field values, as at TTV.

**Planner's expectations:** all four readings hold at both sites, with AD's excess smaller at GM than at AP if GM's higher erosion rate and lower Péclet number reduce the hillslope load per channel cell. The loops will not settle, as at TTV. The threshold rule of section 1.5 will give a TTV value within a factor of two of 876 m²; if it does not, that is reported before any AP or GM result is read.
