# [2026-12-01 09:35 PST] Addendum 25: Tennessee Valley, testing both models against the independent field diffusivity

This addendum follows Addendum 24 and its report `reports/v2/20261130T1700PST_ttv_head_finder_diagnostics.md`. Continue on branch `v2.3-tiles`. One stop, at the end. Readings are written in §6, before any result.

**Scope, in one sentence:** the Addendum 23 domain, misfit scored inside the M&D study area, every model on the 1 m lidar; two new nothing-fitted runs per model and a handful of sensitivities, crest sharpness and hillslope steepness measured on every surface, a misfit-against-D profile for both models, and a misfit baseline. No package code change is expected.

## 0. Why this addendum exists

The split model's fitted D (0.0198 m²/yr) matches the "relief D" (0.0200), but the relief D is computed from the same topography the model fits, so that match is close to circular. The only diffusivity independent of our lidar is the field value used by Heimsath et al. (1999, Geomorphology 27, 151–172): a regional soil diffusivity of 50 cm²/yr from rates of hollow infilling (Reneau 1988), converted to rock-equivalent with a soil-to-rock density ratio of 0.5 (their choice; 0.0025 m²/yr) or 0.64 (their measured densities, 1.4 and 2.2 g/cm³; 0.0032 m²/yr). They validated it on four convex noses, with curvature on 5 m grids and slopes under 25°.

On that value:
- the lidar's crests pass: crest curvature 0.0141 m⁻¹ × 0.0025 m²/yr = 35 m/Myr, the cosmogenic ridge mean (median 27);
- the split model's fitted D is 7.9 × the field D and AD's is 0.36 ×.

A steady linear model has curvature U/D on every hillslope cell, so each fitted model predicts how sharp the crests are. Steve's question for this addendum: **which model is consistent with the independently measured diffusivity, and how far is each from the real crests and hillslopes?**

AD has never been run at field values. The Addendum 21 split run at the field D ("nothing fitted, physical D") was on tiles with pinned edges; it is repeated here on the domain.

## 1. Orientation

- **Read, in order:**
  1. the Addendum 23 report, sections 2, 3 and 6;
  2. the Addendum 21 report's fixed-step section (the physical-D run and its crest reading);
  3. the Addendum 24 report, section 1;
  4. `reports/v2/scripts/a23_{common,fit,measures}.py`;
  5. this file.
- **Paths:**
  - Addendum 23 run (domain, polygon, roads, the five fitted surfaces, the AD profile `fits/AD_profile.parquet`, the crest pixel set): `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/`;
  - TTV full-site 1 m grids: `$GROUP_HOME/lemcvt_results/20261118T160326Z_a15_stage_b/grid_TTV/`.
- **Standing rules:** `serc`, no `--account`; at most 300 concurrent CPUs; no submission over 300 core-hours; limits at most 2 × the estimate; no heavy work on login nodes; never commit `papers/`, PDFs, manuscripts, rasters or point clouds.
- **Do not use** the channel layer auto-traced from the scanned M&D map (`md1989_fig3.gpkg`, layer `channels`) in any calculation or figure, from this addendum on. It mixes contours with channels. The `study_area` polygon is unaffected.
- **Code:** new code in `reports/v2/scripts/a25_*.py`, figures in `reports/v2/figures/a25/`. If a package change turns out to be needed, stop and report before making it.
- **Before starting:** branch state, no job running, `ruff` on new scripts. Where this addendum and the repo disagree, the repo wins; report and stop.

## 2. Decisions (planner, 2026-12-01, approved by Steve)

### 2.1 Fixed values

| quantity | value | source |
| --- | --- | --- |
| U (primary) | 65 m/Myr | Heimsath et al. 1999, sub-basin 1 stream sediment |
| U (sensitivity) | 35 m/Myr | Heimsath et al. 1999, mean of the nine soil-mantled samples in Table 1 (median 27) |
| K₀ | U / k_s, k_s = 4.859 (domain, Addendum 23) | χ–z on the domain's 1 m network |
| field D (primary) | 0.0025 m²/yr | 50 cm²/yr × 0.5 |
| field D (sensitivity) | 0.0032 m²/yr | 50 cm²/yr × 1.4 / 2.2 |
| m | 0.33 | as before |
| split rule | area × slope² ≥ 876 m² on the full-site 12 m lattice | Addendum 21 |

K₀ scales with U (K₀ = U / k_s), so a change of U leaves the channel solution unchanged and changes only U/D on the hillslopes. State this in the report.

### 2.2 New runs (nothing fitted)

| plain name | model | K | D | rule |
| --- | --- | --- | --- | --- |
| **AD model, field values** | AD | K₀ | field D | – |
| **Split model, field values** | split, M&D area × slope² rule | K₀ | field D | 876 m² |

Each at U = 65 and 35 m/Myr and D = 0.0025 and 0.0032 m²/yr: 4 runs per model, 8 in all. The primary pair is U = 65, D = 0.0025. Domain, outlets, no-flux divides and scoring are exactly as Addendum 23.

### 2.3 Misfit against D, both models

- **Split model, M&D area × slope² rule:** misfit inside the polygon against D, with K re-fitted at each D: 40 values of D log-spaced from 0.0005 to 0.05 m²/yr, plus the field D (0.0025, 0.0032), the crest D (0.0046) and the relief D (0.0200).
- **AD model:** the same 44 values of D, with K re-fitted at each D. If the Addendum 23 AD profile over r = K/D already gives this curve exactly, reuse it and say so; otherwise compute it.
- Report the K that each D needs (K ÷ K₀).
- Time the first ten evaluations of each model and print the estimate before submitting the rest.

### 2.4 Crest sharpness and hillslope steepness on every surface

Surfaces:
- the real landscape (lidar);
- the five Addendum 23 surfaces (AD model; split model with the M&D area × slope² rule, the M&D area rule, nothing fitted, and the area × slope² rule fitted);
- the eight new field-value runs.

Two measures each, inside the polygon:

1. **Crest curvature.** Evaluated at the lidar's crest pixels (the Addendum 23 set: 1,569 pixels inside the polygon) on each surface, two ways:
   - **(a)** the Addendum 23 estimator: least-squares quadratic over an 11 m window;
   - **(b)** Heimsath et al.'s method: 5 m block mean of the surface, then their eight-neighbour Laplacian (their eq. 6: [2(E₂ + E₄ + E₆ + E₈) + (E₁ + E₃ + E₇ + E₉) − 12 E₅] ÷ (4 b²), b = 5 m) at the 5 m cell holding each crest pixel.

   Report the median and the 68 % segment-bootstrap interval, and the ratio to the lidar. As a sensitivity, repeat (a) on each surface's own crest pixels: the Addendum 19/23 hilltop rules on that surface's own 1 m D8.
2. **Hillslope steepness.** The median gradient over hillslope cells inside the polygon, on each surface smoothed with a Gaussian of σ = 2 m. Hillslope cells are those with lidar drainage area below 10³ m² and more than 10 m from a crest pixel. Report the ratio to the lidar.

Also report, for each fitted or fixed linear run, the curvature it should have, U/D. Compare it with the measured (a), to check that the crest measure reads the model correctly. For AD, also report the median incision rate K A^m S on the crest pixels, since it lowers AD crest curvature below U/D.

### 2.5 Misfit baseline

Misfit inside the polygon for:
- a least-squares plane fitted to the lidar inside the polygon;
- the lidar smoothed with a Gaussian of σ = 50 m.

Report each beside the Addendum 23 AD misfit (611.6 m²) and the best split misfit (408.4 m²), so the model ratios have a scale. The smoothed surface is a reference, not a model.

## 3. Part A: measures on the existing surfaces (no stop)
1. §2.5 baseline.
2. §2.4 on the lidar and the five Addendum 23 surfaces, with the U/D check.

## 4. Part B: new runs and profiles
1. §2.2 field-value runs (8).
2. §2.3 misfit against D for both models.
3. §2.4 on the eight new surfaces.

**Cost:** expected at most 30 core-hours. The two D profiles dominate, at about 115 s per AD factorisation (Addendum 23). No submission over 300.

## 5. Figures

The rules of Addenda 22 to 24 hold:
- plain words, no undefined shorthand;
- titles as questions;
- captions in two parts ("How to read" / "What it shows");
- numbers in captions, not on the plot;
- every figure rendered and looked at before it goes in.

Required:
1. **Which surfaces have the real landscape's crests and slopes?** Crest curvature (method a) on the x axis against hillslope steepness on the y axis, one marker per surface, the lidar as a large star, a shaded box at 0.67–1.5 × the lidar's crest curvature and 0.8–1.25 × its steepness. Field-value runs open, fitted runs filled. Log x axis allowed here, stated in the caption.
2. **How does each model's misfit change with D?** Misfit inside the polygon against D (log x), one line per model. Vertical lines labelled "field D (Heimsath et al. 1999)", "crest D" and "relief D". Lower is better (arrow).
3. **What K does each model need at each D?** K ÷ K₀ against D (log x), one line per model, the band 0.5–2 shaded.
4. **What do the crests look like?** 1 m hillshades of one 300 m × 300 m window with clear crests, for the lidar, the split model fitted, the AD model fitted, the split model at field values and the AD model at field values, with the crest pixels marked. Same window and lighting in every panel.

## 6. Readings (written now)

**D-1, consistent with the field D.** A model is consistent with the independent diffusivity if its field-value run (U = 65, D = 0.0025) has a misfit at most 1.5 × that model's own best fit (AD 611.6; split, M&D area × slope² rule, 416.0). Report the ratio for both models and all four field-value runs.

**D-2, crests.** A surface has the real crests if its crest curvature (method a) is within 0.67–1.5 × the lidar's. Report method b beside it.

**D-3, hillslopes.** A surface has the real hillslope steepness if its median gradient is within 0.8–1.25 × the lidar's.

**Planner's expectation, written now:**
- **Fitted split model:** steepness near the lidar's; crests about 0.2–0.3 × the lidar's (U/D = 0.0033 m⁻¹).
- **Fitted AD model:** crests sharper than the lidar's, by up to 5 × (U/D = 0.071 m⁻¹, less where incision acts on crest cells).
- **Split model at field values (U = 65):** crests about 1.8 × the lidar's (U/D = 0.026 m⁻¹); hillslopes too steep and too high; misfit well above 1.5 × its best fit, as Addendum 21 found on the tiles.
- **AD model at field values:** no expectation is written; this is the run that has never been made.
- **At U = 35 m/Myr and D = 0.0025:** U/D = 0.014 m⁻¹, so the split model's crests should come close to the lidar's while its hillslope relief stays too high.

Report each as held or not.

## 7. Report and STOP

One report, `reports/v2/<YYYYMMDDTHHMM>PST_ttv_independent_D.md`, figures in `reports/v2/figures/a25/`. Outline:

1. Plain-language summary (at most 10 lines), starting with the D-1 verdict for each model.
2. The fixed values (§2.1) and the plain names of every surface.
3. The misfit baseline.
4. The field-value runs: misfit, ÷ own best fit, ÷ AD best fit; reading D-1.
5. Misfit and K against D for both models.
6. Crest sharpness and hillslope steepness on every surface; readings D-2 and D-3; the U/D check.
7. The planner's expectation, held or not.
8. What the evidence supports, and where it is weak (observation separated from interpretation).
9. Decisions needed.
10. Appendices: rules and verdicts, per-surface tables, run ids, Slurm accounting, the state check and every choice made in applying this directive.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
