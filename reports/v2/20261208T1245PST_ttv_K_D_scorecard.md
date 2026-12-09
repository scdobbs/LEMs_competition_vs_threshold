# Tennessee Valley: which model gets K, crest shape and slope right at once? (K and D scorecard, Addendum 34 follow-up 2)

Follows `reports/v2/20261208T1200PST_ttv_K_D_recovery.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. No solve, no package change.
Input: `$GROUP_HOME/lemcvt_results/20261208T192125Z_a34b_ttv_K_D_recovery/measures.json`. Run directory for the added measurements: `$GROUP_HOME/lemcvt_results/20261208T203543Z_a34c_ttv_K_D_scorecard/`.

**Revised 8 December, 13:00 PST (paste a34c-2).** The scorecard's shaded bars are now the 68 % uncertainty of the field value, not the spread of cells; each model marker has its own 68 % interval; a ratio is a match when the two overlap. The first version's bars (the lidar's 10th to 90th percentile) are kept in the tables as context. Figure 2 is unchanged.

**Revised again, 13:15 PST (paste item 5).** Two nonlinear rows added: the K-fitted surface of Addendum 34, and a row with D matched to crests, interpolated between the runs at D 0.004 and 0.005. Rows are ordered with each model's fitted rows first.

**Revised again, 13:25 PST (paste item 6).** Every held row now uses the same field values: K₀ and Heimsath's D/U of 71 m (D = 0.0046 m²/yr at 65 m/Myr). A stored AD surface at those values was found and measured, so no solve was needed and none was run. The two rows at Heimsath's D unscaled (D/U 38 m) are kept and labelled context. The stored nonlinear runs at D 0.004 and 0.005 are now in the table only.

**Revised again, 13:30 PST (paste a34c-3).** Figure 1 is now a simple scorecard: the three models at K₀ and Heimsath's D/U of 71 m, with crest sharpness and hillslope gradient only. Every fitted row and the other nonlinear D rows moved to Table 2. The ten-row figure is kept for the record as `figures/a34c/fig1_scorecard_full.png` (section 3.1). No number changed.

**Revised again, 13:35 PST (paste a34c-4).** Figure 1 is now two panels, ridge crests and hillslope steepness, with one dot per model and its value beside it. The intervals, the field bars and the interpolation are in Table 1 and the notes, not on the figure. The three-row figure is kept as `figures/a34c/fig1_scorecard_3rows.png` (section 3.1). New captions are "What it shows" only; the kept figures and Figure 2 keep the captions they had. No number changed.

**Revised again, 13:45 PST (paste a34c-5).** Each scorecard row now carries a shaded relief of the model's surface in one 400 m window. Figure 1 is the three models at the field's K and D; a new Figure 3 is the fitted models. The two-panel figure is kept as `figures/a34c/fig1_scorecard_2panels.png` (section 3.1). Stored surfaces only; no number changed.

**Revised again, 14:00 PST (3D views).** The landscape panels of Figures 1 and 3 are now oblique 3D views coloured by elevation, in the manner of Figure 4 of the manuscript, so that the AD surface at the field's K and D can be seen. The shaded-relief versions are kept as `fig1_scorecard_hillshade.png` and `fig3_scorecard_fitted_hillshade.png`. Same window, stored surfaces only; no number changed.

**Revised again, 14:20 PST (paste a34c-6).** Both scorecards gain a third dot panel, the channel-head F score, and explicit panel labels; all three panels share one log axis from 0.1 to 10. Only the AD rows could be scored: every split surface on the scorecards was solved on the lidar's channel network. Section 3.2 has the head table and the check of the AD surface at the field values. Stored surfaces only; no solve.

**Revised again, 14:45 PST (paste a34c-9).** The channel-head panel is taken off both scorecards again: Figures 1 and 3 are the 3D views with hilltop curvature and hillslope gradient only. The companion figure for channel heads is the hit-rate figure of 7 December (Figure 4, section 3.2), with a short caption. Table 3 stays as a record. No solve was run; pastes a34c-7 and a34c-8 were cancelled before anything was done under them.

**Added 9 December, 03:45 PST (paste a34c-10 and its addendum).** New section 3.3: the head test for the two split models at K₀ and D/U 71 m, each on its own channel network, with a new figure (Figure 5, `figures/a34c/fig4_heads_DU71.png`). Solves were run for this (12.9 core-hours). The linear loop did not settle in 20 passes; the nonlinear loop converged on passes 0 to 5 and stopped at pass 6. The mass-balance tolerance was not used. The scorecards and the figure of 7 December are unchanged.

**Added 9 December, 08:45 PST (paste a34c-11).** New section 3.4: the hillslope test and the head test on one set of surfaces, all at K₀ and D/U 71 m, with the split models on their own networks (Figures 6 and 7, Table 8). Stored surfaces only; no solve. The line under Figure 4's caption is corrected: the earlier linear split point is at D/U 304 m, not 38 m. Figures 1 to 5 are not redrawn, except that Figure 4 carries the corrected line.

Names used here. **Crest sharpness**: the 11 m curvature of ridge crests, median over the surface's own crest cells inside the M&D study area. **Hillslope gradient**: the gradient of the surface smoothed at 2 m, median over interior hillslope cells inside the study area, valley floor excluded. **K₀**: the channel coefficient from the lidar's channel profiles. **Heimsath's D**: 0.0025 m²/yr, measured where ridgetops lower at 35 m/Myr, so D/U = 71 m. **Match**: the model's 68 % interval overlaps the field value's 68 % interval.

## 1. Summary

1. **At the same field values (K₀, D/U 71 m) no model matches on all three.** What each one misses is different, and gradient is the ratio that separates them:

   | model, K₀ and D/U 71 m held | crest sharpness ÷ the lidar's | hillslope gradient ÷ the lidar's |
   |---|---|---|
   | AD model | not measurable (16 crest cells against the lidar's 1,654) | 9.08 (8.59 to 9.61) |
   | Linear split model | 1.02 (1.02 to 1.02), match | 2.01 (1.94 to 2.08) |
   | Nonlinear split model (interpolated) | 0.96 (0.80 to 0.98), match | 0.95 (0.94 to 0.96) |

   The field bars are 0.96 to 1.05 for crests and 0.97 to 1.03 for gradient. K matches in all three by construction.
2. **The nonlinear split model is the closest: its gradient misses the bar by 0.01.** Its interval ends at 0.96 and the bar starts at 0.97. The row is interpolated between the stored runs at D 0.004 and 0.005, 67 % of the way, so a solve at D 0.0046 could land on either side.
3. **The AD model at the field values has almost no ridge crests and slopes 9 × the lidar's.** A stored Addendum 25 surface is this case exactly (section 3, row 3), so no solve was needed. Moving from D/U 38 m to 71 m changes little: gradient 10.1 to 9.08, crest cells 3 to 16.
4. **The linear split model at the field values has the lidar's crests and slopes 2.0 × the lidar's.** Unchanged from the earlier versions.
5. **The stored nonlinear run at D = 0.004 (D/U 62 m) still matches on all three,** crests 1.10 (1.00 to 1.13), gradient 0.98 (0.97 to 0.99), K held. It is not a field value, so it is in Table 2 only and not on a figure. No figure row matches on all three.
6. **With D matched to crests (D/U 69 m, interpolated) the gradient also just misses:** 0.96 (0.95 to 0.97).
7. **The nonlinear model with K fitted matches on nothing.** At D = 0.003, K is 0.93 × K₀ (bar 0.97 to 1.03), crests 1.45 × (1.27 to 1.49), gradient 1.08 × (1.07 to 1.08).
8. **The fitted AD and fitted linear split models match on nothing** (AD: K 8.6 × at 1 m and 2.3 × at 8 m, crests 4.2 and 2.8 ×, gradient 0.69 and 0.85 ×; linear split: K 0.89 ×, crests 0.24 ×, gradient 0.76 ×).
9. **The field values are known to about 3 to 5 %** by these intervals: K 0.97 to 1.03, crest sharpness 0.96 to 1.05, gradient 0.97 to 1.03. Those are uncertainties of a median; the landscape's own cell-to-cell spread is far wider (crest 0.21 to 2.00, gradient 0.51 to 1.67).
10. **D/U (Figure 2, unchanged).** The nonlinear model's crests match the lidar's at D/U = 69 m, against Heimsath's 71 m.
11. **Channel heads at K₀ and D/U 71 m, each model on its own network (section 3.3, 9 December).** The linear split model finds 0.42 of the 67 mapped heads within 50 m, but only 0.13 of its 434 heads are near one. The nonlinear split model finds 0.24, with 0.33 of its 48 heads near one. The real landscape under the same rule: 0.48 and 0.35. Neither loop settled; the nonlinear loop converged on passes 0 to 5 and stopped at pass 6. On its own network the linear model's gradient falls from 2.01 to 1.51 × the lidar's; the nonlinear model's curvature and gradient stay at 0.94 and 0.96.
12. **One set of surfaces for both tests (section 3.4, 9 December; heads scored like for like after paste a34c-12).** At K₀ and D/U 71 m, with each split model on its own network, the nonlinear split model has 0.94 × the lidar's hilltop curvature and 0.96 × its gradient, and a head F score at 50 m of 0.23. The linear split model has 1.02 ×, 1.51 × and F 0.21. The AD model has too few crests to measure, 9.08 × the gradient and F 0.11. The real landscape under the same head rule scores F 0.40. Neither split loop had settled.

## 2. The bars and the rule

**The shaded field bars, all at 68 %, each divided by the field value.**

| ratio | what the bar is | interval | as a ratio |
|---|---|---|---|
| K | basin bootstrap of the channel-profile steepness k_s (Addendum 23; 4 basins), with K₀ = U / k_s | k_s 4.702 to 5.010 around 4.859 | 0.97 to 1.03 |
| Crest sharpness | segment bootstrap of the lidar's median crest curvature (2,000 resamples of 311 ridge segments, 1,654 crest cells) | 0.01317 to 0.01451 around 0.01378 1/m | 0.96 to 1.05 |
| Hillslope gradient | block bootstrap of the lidar's median hillslope gradient | 0.3636 to 0.3835 around 0.3733 | 0.97 to 1.03 |

**The block.** A square of 150 m on the 1 m lattice, about one hillslope: the lidar's median ridge-to-channel length is 143 m (Addendum 34). The 1,893,004 hillslope cells fall in 114 blocks (median 21,390 cells per block, smallest 21, a full block 22,500). One resample draws 114 blocks with replacement and takes the median of the pooled cells; 2,000 resamples, the same draws for the lidar and for every model surface; the interval is the 16th to 84th percentile of the resampled medians. The block and the method were written in `a34c_boot.py` before the job ran.

**The model intervals.** Crest: each surface's own segment-bootstrap interval from the a34b measures file. Gradient: the same block bootstrap on each surface. Both are divided by the lidar's median. K: the stored fits carry no 68 % interval, so K markers have no line.

**The rule.** A ratio is a match when the model's interval overlaps the field bar; for K, when the value is inside the bar. The uncertainty of the lidar's median is in the bar and not also in the model's interval.

## 3. Figure 1: the scorecard

![Figure 1. With the field's K and D, which model looks like the real landscape?](figures/a34c/fig1_scorecard.png)

*What it shows.* With K₀ and Heimsath's D/U of 71 m, only the nonlinear split model is near the lidar on both (hilltop curvature 0.96×, hillslope gradient 0.95×). The linear split model has the curvature (1.02×) but 2.0× the gradient; the AD model has too few ridge crests to measure and 9.1× the gradient.

![Figure 3. When K and D are fitted, can any model look like the real landscape?](figures/a34c/fig3_scorecard_fitted.png)

*What it shows.* No fitted model matches the lidar on both: the AD model's hilltop curvature is 4.2× (1 m) and 2.8× (8 m) the lidar's with K 8.6 and 2.3 × the field's, and the linear split model's is 0.24×. The nonlinear split model with K fitted is the nearest (curvature 1.45×, gradient 1.08×).

**The window.** The same 400 m square in every row of both figures, wholly inside the M&D study area: easting 539,680 to 540,080 m, northing 4,190,598 to 4,190,998 m (EPSG:6339, NAD83(2011) UTM zone 10N); rows 580 to 979 and columns 520 to 919 of the 1 m domain lattice. I chose it by eye from the lidar's relief, out of six candidates, for its several ridges and hollows and the heads of the channels that meet near its centre.

**The oblique views.** Each panel is the window seen from the south-east (32° above the horizon), shaded with the sun from the northwest (azimuth 315°, altitude 45°) and coloured by its own elevation range, which the small colour bar gives in metres. Heights are true to scale, with no vertical exaggeration, in every panel but one: where the relief is more than 0.6 of the window's side the height is compressed to 0.6 and the panel says by how much. The 50 m bar is on the lidar panel only.

No M&D channel layer is drawn or read; only the study-area polygon was used, to check the window is inside it.

Notes on the landscape panels.

- **The AD panel in Figure 1 is one smooth ramp.** At the field's K and D the AD surface in this window climbs from 6,021 to 7,679 m, 1,658 m of relief against the lidar's 169 m, with no ridges or hollows on it. Its height is drawn compressed 6.9 × to fit; the other panels are at true scale. In the shaded-relief version the same panel was black, because the whole slope faces away from the light.
- **Colour is each panel's own elevation range,** as in the manuscript's figure, so the same colour is not the same elevation from row to row; the colour bars carry the numbers.
- **The nonlinear split panel in Figure 1 is the stored run at D 0.005 (D/U 77 m),** the stored run nearest 71 m; its dots are the values interpolated to 71 m, as before. The row label says so.
- **The linear split panel in Figure 1 is the stored 35 m/Myr surface,** which is the same surface as D/U 71 m at 65 m/Myr (the notes to Table 2).
- **The AD panel fitted at 8 m in Figure 3 is drawn on its own 8 m grid,** not resampled; its dots are the values measured after interpolation to 1 m (Table 2).
- **The nonlinear split row in Figure 3** is labelled "K fitted, D set at 0.003 (elevations can't pick D)"; its panel is the stored surface at K = 0.95 K₀, the one nearest the fitted 0.934 K₀.
- **Panel labels and axis.** The dot panels are "Hilltop curvature, ∇²z at crests" and "Hillslope gradient, |∇z|", on a log axis from 0.5 to 10. The fitted linear split model's curvature (0.24×) is below the axis and is drawn as an arrow at the left edge with the value.
- **The lidar row's dots** sit on 1 by definition and carry no value label.

What is not on the figure:

- **The nonlinear split values are interpolated,** 67 % of the way in log D between the stored runs at D 0.004 and 0.005 (Table 2 has both). No stored run sits at D/U 71 m.
- **The 68 % intervals** are in Table 1. By the overlap rule the linear and nonlinear crests match the lidar's, and no model's steepness does; the nonlinear model's interval ends at 0.96 against a field bar that starts at 0.97.
- **"Too few ridge crests to measure"** in the AD row: the crest rule finds 16 crest cells in 3 segments on the AD surface against the lidar's 1,654 in 311.

**Table 1. The three rows of Figure 1,** each at K₀ and Heimsath's D/U of 71 m (D = 0.0046 m²/yr at 65 m/Myr), with each model's 68 % interval in brackets. Closer to 1 is better.

| model | D (m²/yr) | D/U at 65 m/Myr (m) | K ÷ K₀ | crest sharpness ÷ the lidar's (68 %) | hillslope gradient ÷ the lidar's (68 %) | matches on | all three match |
|---|---|---|---|---|---|---|---|
| AD model, K₀ and Heimsath's D/U held (D 0.0046, D/U 71 m) | 0.004643 (held) | 71 | 1.00 (held) | 0.96 from 16 crest cells, not a measurement | 9.08 (8.59 to 9.61) | K | no |
| Linear split model, K₀ and Heimsath's D/U held (D 0.0046, D/U 71 m) | 0.004643 (held) | 71 | 1.00 (held) | 1.02 (1.02 to 1.02) | 2.01 (1.94 to 2.08) | K, crest | no |
| Nonlinear split model, K₀ and Heimsath's D/U held (interpolated between D 0.004 and 0.005) (D 0.0046, D/U 71 m) | 0.004643 (held, interpolated) | 71 | 1.00 (held) | 0.96 (0.80 to 0.98) | 0.95 (0.94 to 0.96) | K, crest | no |
| The field value's 68 % uncertainty (the shaded bars) | | | 0.97 to 1.03 | 0.96 to 1.05 | 0.97 to 1.03 | | |
| For context, not on the figure: the lidar's 10th to 90th percentile ÷ its median | | | | 0.21 to 2.00 | 0.51 to 1.67 | | |

**Table 2. The rows not on Figure 1:** every fitted row and the other nonlinear D rows, with K ÷ K₀ and the D and D/U fitted or set. The two AD and nonlinear rows at Heimsath's D unscaled (D/U 38 m) are here as context.

| model | D (m²/yr) | D/U at 65 m/Myr (m) | K ÷ K₀ | crest sharpness ÷ the lidar's (68 %) | hillslope gradient ÷ the lidar's (68 %) | matches on | all three match |
|---|---|---|---|---|---|---|---|
| AD model, K and D fitted at 1 m | 0.0009081 (fitted) | 14 | 8.58 (fitted) | 4.21 (3.94 to 4.30) | 0.69 (0.69 to 0.70) | none | no |
| AD model, K and D fitted at 8 m | 0.001405 (fitted) | 22 | 2.26 (fitted) | 2.82 (2.76 to 2.88) | 0.85 (0.85 to 0.86) | none | no |
| AD model, context: Heimsath's D, unscaled | 0.0025 (held) | 38 | 1.00 (held) | 4,471 from 3 crest cells, not a measurement | 10.1 (9.66 to 10.5) | K | no |
| Linear split model, K and D fitted | 0.01976 (fitted) | 304 | 0.89 (fitted) | 0.24 (0.24 to 0.24) | 0.76 (0.74 to 0.78) | none | no |
| Nonlinear split model, K fitted, D held, D 0.003 | 0.003 (held) | 46 | 0.93 (fitted) | 1.45 (1.27 to 1.49) | 1.08 (1.07 to 1.08) | none | no |
| Nonlinear split model, D matched to crests (interpolated between D 0.004 and 0.005), D 0.0045 | 0.004455 (matched to crests, interpolated) | 69 | 1.00 (held) | 1.00 (0.86 to 1.02) | 0.96 (0.95 to 0.97) | K, crest | no |
| Nonlinear split model, context: Heimsath's D, unscaled (the Addendum 26 fit), D 0.0025 | 0.0025 (held) | 38 | 1.00 (held) | 1.73 (1.55 to 1.78) | 1.17 (1.16 to 1.17) | K | no |
| Nonlinear split model, stored run used in the interpolation, D 0.004 (table only) | 0.004 (held) | 62 | 1.00 (held) | 1.10 (1.00 to 1.13) | 0.98 (0.97 to 0.99) | K, crest, gradient | yes |
| Nonlinear split model, stored run used in the interpolation, D 0.005 (table only) | 0.005 (held) | 77 | 1.00 (held) | 0.89 (0.71 to 0.91) | 0.93 (0.92 to 0.94) | K | no |

### 3.2 Channel heads: the companion figure, and Table 3 as a record

![Figure 4. Does each model put its channel heads where the field heads are, and no more of them?](figures/a33b/fig1_hit_rate_accuracy.png)

*What it shows.* Within 50 m, the split models find 0.33 to 0.40 of the 67 mapped heads with 0.36 to 0.38 of their own heads near one, close to the real landscape under the same rule (0.48 and 0.35). No AD rule does both: the share-of-uplift rule finds every mapped head only by making 260,634 heads (0.03 of them near one), and the other two find 0.00 and 0.19 with 0.00 and 0.05 of their heads near one.

Head runs: the nonlinear split points use Heimsath's D unscaled (D/U 38 m); the linear split point uses its fitted K and D (D/U 304 m). Runs at D/U 71 m are in the scorecard report, sections 3.3 and 3.4.

(Line corrected 9 December, paste a34c-11. It read "Head runs use Heimsath's D unscaled (D/U 38 m); runs at D/U 71 m to follow", which was wrong for the linear split point.)

The figure is the one of `reports/v2/20261207T1345PST_ttv_heads_hit_rate_accuracy.md`, unchanged but for its caption. The scorecards themselves carry no channel-head panel.

**The F score (record of paste a34c-6).** F = 2 × hit × accuracy / (hit + accuracy), with hit rate and accuracy exactly as in the hit-rate test and **a cutoff of 50 m** of flow-path distance on the lidar's 1 m flow directions (25 m and 100 m as sensitivities). F ÷ real divides by the real landscape's F under the same head rule. Under the AD model's incision-to-diffusion rule the real landscape itself scores F 0.10, against 0.40 under area × slope², so a ratio near 1 for an AD row means only that it does as well as the real landscape under a rule that finds few heads on either.

**Rows not scored.** Every split surface on the two scorecards was solved on the lidar's channel network (20,995 cells), so by the directive none is scored: the linear split at the field values (Addendum 25), the nonlinear split ladder runs and the K-fitted run (Addendum 34), and the fitted linear split (Addendum 23). Only two split surfaces carry their own network, and both are at K₀ and D = 0.0025 at 65 m/Myr (D/U 38 m), not at the scorecards' parameters: the linear self-consistent surface of Addendum 28 (F 0.39, 0.96 × real) and the nonlinear surface of Addendum 32 with the minimum-area rule, two passes (F 0.35, 0.88 × real). They are in Table 3 and in Figure 4.

**What scoring the split rows would cost.** It needs self-consistent solves, which I did not run. From the records of the earlier runs, not from a pilot: the nonlinear loop of Addendum 32 printed 12.7 h on 1 CPU for 21 passes and stopped at pass 2 when the solve failed; the whole of Addendum 28, with the linear loop, used 9.2 core-hours. Four rows (linear and nonlinear at the field values, fitted linear, K-fitted nonlinear) would be roughly 30 to 45 core-hours, and the nonlinear loops may stop early as before. I would print a proper estimate from a one-pass pilot before submitting.

**Table 3. Channel heads, every row and every AD rule.** Counts in brackets: mapped heads hit, of 67, and the surface's heads near a mapped head. "None" under F ÷ real marks the reference rows themselves.

| surface and head rule | heads inside the study area | hit rate at 50 m (of 67) | accuracy at 50 m | F at 50 m | real landscape under the same rule | F ÷ real at 50 m | F ÷ real at 25 m | F ÷ real at 100 m | network |
|---|---|---|---|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 876 m² | 98 | 0.48 (32) | 0.35 (34) | 0.402 | itself (F 0.40) | 1.00 | 1.00 | 1.00 | the lidar itself |
| Real landscape, incision-to-diffusion rule calibrated at the mapped heads | 360 | 0.27 (18) | 0.06 (21) | 0.096 | itself (F none) | none | none | none | the lidar itself |
| AD model at K₀ and Heimsath's D/U, incision-to-diffusion rule (calibrated with its own K and D) | 306 | 0.16 (11) | 0.08 (24) | 0.106 | Real landscape, incision-to-diffusion rule calibrated at the mapped heads (F 0.10) | 1.11 | 1.22 | 1.06 | does not apply (head rule on the surface) |
| AD model at K₀ and Heimsath's D/U, share-of-uplift rule (incision at least half of uplift) | 249,018 | 1.00 (67) | 0.03 (8,155) | 0.063 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.16 | 0.09 | 0.41 | does not apply (head rule on the surface) |
| AD model at K₀ and Heimsath's D/U, area × slope² rule at 876 m² | 320 | 0.18 (12) | 0.08 (25) | 0.109 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.27 | 0.20 | 0.51 | does not apply (head rule on the surface) |
| AD model at K₀ and Heimsath's D/U, incision-to-diffusion rule at the heads' 25th percentile | 313 | 0.19 (13) | 0.07 (22) | 0.103 | Real landscape, incision-to-diffusion rule at the heads' 25th percentile (F 0.07) | 1.46 | 3.63 | 0.84 | does not apply (head rule on the surface) |
| AD model at K₀ and Heimsath's D/U, incision-to-diffusion rule at the heads' 75th percentile | 289 | 0.18 (12) | 0.08 (22) | 0.107 | Real landscape, incision-to-diffusion rule at the heads' 75th percentile (F 0.06) | 1.75 | 0.58 | 1.35 | does not apply (head rule on the surface) |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | 346 | 0.19 (13) | 0.05 (16) | 0.075 | Real landscape, incision-to-diffusion rule calibrated at the mapped heads (F 0.10) | 0.78 | 0.65 | 0.79 | does not apply (head rule on the surface) |
| AD model, share-of-uplift rule (incision at least half of uplift) | 260,634 | 1.00 (67) | 0.03 (8,982) | 0.067 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.17 | 0.09 | 0.45 | does not apply (head rule on the surface) |
| AD model, area × slope² rule at 876 m² | 75 | 0.00 (0) | 0.00 (0) | 0.000 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.00 | 0.00 | 0.25 | does not apply (head rule on the surface) |
| AD model, incision-to-diffusion rule at the heads' 25th percentile | 784 | 0.39 (26) | 0.05 (37) | 0.084 | Real landscape, incision-to-diffusion rule at the heads' 25th percentile (F 0.07) | 1.19 | 2.50 | 0.92 | does not apply (head rule on the surface) |
| AD model, incision-to-diffusion rule at the heads' 75th percentile | 165 | 0.09 (6) | 0.04 (7) | 0.058 | Real landscape, incision-to-diffusion rule at the heads' 75th percentile (F 0.06) | 0.94 | 0.70 | 0.67 | does not apply (head rule on the surface) |
| AD model fitted at 8 m, incision-to-diffusion rule (calibrated with its own K and D) | 338 | 0.30 (20) | 0.08 (26) | 0.122 | Real landscape, incision-to-diffusion rule calibrated at the mapped heads (F 0.10) | 1.28 | 0.77 | 0.98 | does not apply (head rule on the surface) |
| AD model fitted at 8 m, share-of-uplift rule | 438,089 | 1.00 (67) | 0.04 (17,862) | 0.078 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.19 | 0.11 | 0.49 | does not apply (head rule on the surface) |
| AD model fitted at 8 m, incision-to-diffusion rule at the heads' 25th percentile | 827 | 0.39 (26) | 0.04 (34) | 0.074 | Real landscape, incision-to-diffusion rule at the heads' 25th percentile (F 0.07) | 1.05 | 1.39 | 0.89 | does not apply (head rule on the surface) |
| AD model fitted at 8 m, incision-to-diffusion rule at the heads' 75th percentile | 152 | 0.18 (12) | 0.08 (12) | 0.110 | Real landscape, incision-to-diffusion rule at the heads' 75th percentile (F 0.06) | 1.79 | 0.50 | 0.94 | does not apply (head rule on the surface) |
| AD model fitted at 2 m, incision-to-diffusion rule (calibrated with its own K and D) | 318 | 0.15 (10) | 0.03 (11) | 0.056 | Real landscape, incision-to-diffusion rule calibrated at the mapped heads (F 0.10) | 0.59 | 0.42 | 0.81 | does not apply (head rule on the surface) |
| AD model fitted at 2 m, share-of-uplift rule | 409,820 | 1.00 (67) | 0.04 (16,409) | 0.077 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.19 | 0.11 | 0.48 | does not apply (head rule on the surface) |
| AD model fitted at 4 m, incision-to-diffusion rule (calibrated with its own K and D) | 357 | 0.19 (13) | 0.04 (15) | 0.069 | Real landscape, incision-to-diffusion rule calibrated at the mapped heads (F 0.10) | 0.72 | 0.38 | 0.90 | does not apply (head rule on the surface) |
| AD model fitted at 4 m, share-of-uplift rule | 424,820 | 1.00 (67) | 0.04 (17,549) | 0.079 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.20 | 0.11 | 0.49 | does not apply (head rule on the surface) |
| Linear split model, self-consistent, K and D held | 89 | 0.40 (27) | 0.37 (33) | 0.386 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.96 | 0.69 | 0.78 | its own (self-consistent, Addendum 28) |
| Nonlinear split model, one pass, with the minimum-area rule | 63 | 0.33 (22) | 0.38 (24) | 0.353 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.88 | 0.91 | 1.03 | its own (Addendum 32, minimum-area rule) |
| Nonlinear split model, one pass | 72 | 0.34 (23) | 0.36 (26) | 0.352 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.88 | 0.97 | 1.00 | the lidar's (one pass; head rule applied to the surface) |
| Real landscape, area × slope² rule at 453 m² | 229 | 0.48 (32) | 0.18 (41) | 0.260 | Real landscape, area × slope² rule at 876 m² (F 0.40) | 0.65 | 0.71 | 0.90 | the lidar itself |
| Real landscape, incision-to-diffusion rule at the heads' 25th percentile | 818 | 0.37 (25) | 0.04 (32) | 0.071 | itself (F none) | none | none | none | the lidar itself |
| Real landscape, incision-to-diffusion rule at the heads' 75th percentile | 151 | 0.09 (6) | 0.05 (7) | 0.061 | itself (F none) | none | none | none | the lidar itself |
| AD model, area × slope² rule at 453 m² | 150 | 0.13 (9) | 0.05 (8) | 0.076 | Real landscape, area × slope² rule at 453 m² (F 0.26) | 0.29 | 0.37 | 0.58 | does not apply (head rule on the surface) |
| AD model fitted at 2 m, incision-to-diffusion rule at the heads' 25th percentile | 729 | 0.37 (25) | 0.04 (29) | 0.072 | Real landscape, incision-to-diffusion rule at the heads' 25th percentile (F 0.07) | 1.02 | 1.78 | 0.87 | does not apply (head rule on the surface) |
| AD model fitted at 2 m, incision-to-diffusion rule at the heads' 75th percentile | 135 | 0.07 (5) | 0.04 (5) | 0.050 | Real landscape, incision-to-diffusion rule at the heads' 75th percentile (F 0.06) | 0.81 | 0.54 | 0.90 | does not apply (head rule on the surface) |
| AD model fitted at 4 m, incision-to-diffusion rule at the heads' 25th percentile | 832 | 0.37 (25) | 0.04 (35) | 0.076 | Real landscape, incision-to-diffusion rule at the heads' 25th percentile (F 0.07) | 1.07 | 2.54 | 0.84 | does not apply (head rule on the surface) |
| AD model fitted at 4 m, incision-to-diffusion rule at the heads' 75th percentile | 158 | 0.15 (10) | 0.07 (11) | 0.095 | Real landscape, incision-to-diffusion rule at the heads' 75th percentile (F 0.06) | 1.55 | 0.73 | 1.03 | does not apply (head rule on the surface) |

The share-of-uplift rule has no real-landscape counterpart; as in Addendum 33 it is set against the real landscape under area × slope².

Observations.

- **AD at the field values, its best rule:** hit rate 0.16, accuracy 0.08, F 0.11, which is 1.11 × the real landscape's F under that rule (1.22 at 25 m, 1.06 at 100 m).
- **The same surface under the other AD rules:** share of uplift F 0.06 (249,018 heads; 0.16 × real), area × slope² F 0.11 (320 heads against the lidar's 98; 0.27 × real).
- **Fitted AD:** F 0.07 at 1 m (0.78 × real) and 0.12 at 8 m (1.28 × real) under the incision-to-diffusion rule.
- **No AD row under any rule has F above 0.12.** The split surfaces with their own network score 0.35 and 0.39, and the real landscape under area × slope² scores 0.40.
- **The ratio depends on the percentile used for the calibration:** for AD at the field values it is 1.46 at the heads' 25th percentile and 1.75 at the 75th, with F between 0.10 and 0.11 throughout; the real landscape's F under those rules is 0.07 and 0.06.

**The AD surface at the field values: base level and boundaries (item 5).** It has the same base level and the same boundaries as the other runs.

- **Same solver set-up.** Addendum 25 built it with the same AD model object as the fitted AD run: the lidar's outlets held fixed, no flux across the rest of the domain edge.
- **Same outlets.** At the 4 fixed outlet cells its elevation equals the lidar's exactly (largest difference 0.0 m); the outlet elevations run from 36.9 to 47.3 m. The fitted AD surface and the linear split surface at the field values agree with the lidar at the same cells in the same way.
- **Same cells.** It is defined on exactly the lidar's domain cells (3,145,269), with none missing.
- **Relief.** Its lowest point is the lowest outlet, 36.9 m, and its highest point is 8,021 m: 7,984 m of relief over the domain and 7,980 m inside the study area. The lidar's are 281 m and 273 m; the fitted AD surface's 307 m and 233 m; the linear split surface's at the field values 769 m and 402 m.
- **Where the top is.** The highest cell is 1,566 m in a straight line from the nearest outlet, where the lidar stands at 314 m. A rise of about 8,000 m over that distance is a mean gradient near 5, of the same order as the measured median hillslope gradient (9.1 × the lidar's 0.37, about 3.4).
- **So the 6,021 to 7,679 m in the window is the model, not a boundary fault.** Its recorded misfit to the lidar's elevations inside the study area is 36,391,431 m², a root of about 6,033 m.

### 3.3 Channel heads at the field's K and D/U of 71 m, each model on its own network (paste a34c-10, 9 December)

The head test of 7 December is redone here for the two split models at the scorecard's parameters: K₀ and Heimsath's D scaled to 65 m/Myr (D = 0.004643 m²/yr, D/U 71 m). Each model is solved on the channel network it finds on its own surface, by the loops of Addenda 28 and 32. The scorecards (Figures 1 and 3) are not changed.

![Figure 5](figures/a34c/fig4_heads_DU71.png)

**Figure 5.** *What it shows:* At K₀ and D/U 71 m, each on its own channel network, the linear split model finds 0.42 of the 67 mapped heads within 50 m with 0.13 of its 434 heads near one, and the nonlinear split model 0.24 with 0.33 of its 48 (real landscape under the same rule: 0.48 and 0.35); their all-heads misfits are 211 m and 228 m against the real landscape's 128 m. The lighter points are the earlier split-model runs (linear at its fitted K and D, D/U 304 m; nonlinear at D/U 38 m), and the AD model and the real landscape are as before.

The file is `figures/a34c/fig4_heads_DU71.png`. The figure of 7 December (`figures/a33b/fig1_hit_rate_accuracy.png`, Figure 4) is not touched.

**Observations.**

1. Linear split model. The loop ran its 20 passes and did not settle: 10 to 12 % of network cells still change at every pass from pass 8 on, and the misfit alternates between about 835 and 857 m². Pass 20 is scored and flagged, as Addendum 28's linear loop was. Its network is about twice the lidar's (39,451 cells against 20,995), with 434 heads inside the study area against the real landscape's 98 under the same rule and the 67 mapped.
2. With that many heads the linear split model finds 0.42 of the mapped heads within 50 m (28 of 67), close to the real landscape's 0.48, but only 0.13 of its own heads are near a mapped one (0.35 for the real landscape). Its all-heads misfit is 211 m against 128 m.
3. Nonlinear split model. The minimum area is (k_s / S_c)^(1/m) = (4.8591 / 0.50)^(1/0.33) = 983.3 m² (692.5 m² at S_c 0.561). Passes 0 to 5 all converged in full (relative residual about 1e-15, mass balance about 1e-13), passes 0 and 1 only through the retry. The share of cells changed fell from 28 % to 5.1 % but did not reach 0.5 %. At pass 6 (11.2 % changed) the first solve and the retry both failed. The loop stopped there; pass 5 is scored, the last converged pass, flagged as not settled.
4. The tolerance of the a34c-10 addendum was not used on any pass. At pass 6 neither S_c 0.50 solve was inside it: the first had a relative residual of 2.2e-5 (limit 1e-5; mass balance +5.5e-4), the retry's last 3.1e-5 with mass balance +3.6e-2. So there is no accepted-and-flagged surface, and the report on where the mass-balance error sits does not apply. The code for it is in `a34d_score.py` and was not exercised.
5. The nonlinear model's network at pass 5 has 18,230 cells and 48 heads inside the study area. It finds 0.24 of the mapped heads within 50 m (16 of 67) and 0.33 of its heads are near one (16 of 48). At D/U 38 m the one-pass rows found 0.33 to 0.34 with 0.36 to 0.38. Its all-heads misfit is 228 m (168 m at D/U 38 m).
6. Hillslope cells at the slope limit inside the study area at pass 5: 0.32 %. The controls: 0.66 % for the lidar's network at D 0.0025 and S_c 0.561 (Addendum 32's control), and 0.98 to 0.99 % for the stored runs on the lidar's network at D 0.004 and 0.005 with S_c 0.50 (Addendum 34).
7. Heads the rule finds on the scored surface itself (the network a next pass would use) give nearly the same scores: linear 0.45 and 0.14, nonlinear 0.19 and 0.29 (last two rows of Table 4). The networks differ from the scored ones by 10.5 % and 11.2 % of cells.

**Table 4. Heads against the 67 mapped heads (the a33b test, unchanged: area × slope² rule at 876 m², flow-path distance, heads inside the study area).** Bold is the primary distance, 50 m.

| surface and rule | heads inside the study area | hit rate at 25 m (mapped heads hit, of 67) | hit rate at 50 m | hit rate at 100 m | accuracy at 25 m (its heads near a mapped head) | accuracy at 50 m | accuracy at 100 m | all-heads misfit, root of H (m) | median pair distance (m) |
|---|---|---|---|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 876 m² | 98 | 0.21 (14) | **0.48** (32) | 0.64 (43) | 0.15 (15) | **0.35** (34) | 0.54 (53) | 128 | 81 |
| Linear split model on its own network, K₀ and D/U 71 m | 434 | 0.19 (13) | **0.42** (28) | 0.70 (47) | 0.04 (19) | **0.13** (56) | 0.41 (178) | 211 | 118 |
| Nonlinear split model on its own network (minimum-area rule), K₀ and D/U 71 m, S_c 0.50 | 48 | 0.12 (8) | **0.24** (16) | 0.42 (28) | 0.17 (8) | **0.33** (16) | 0.67 (32) | 228 | 119 |
| Linear split model, self-consistent, K and D held | 89 | 0.12 (8) | **0.40** (27) | 0.45 (30) | 0.12 (11) | **0.37** (33) | 0.47 (42) | 203 | 105 |
| Nonlinear split model, one pass | 72 | 0.16 (11) | **0.34** (23) | 0.55 (37) | 0.18 (13) | **0.36** (26) | 0.62 (45) | 168 | 71 |
| Nonlinear split model, one pass, with the minimum-area rule | 63 | 0.15 (10) | **0.33** (22) | 0.55 (37) | 0.17 (11) | **0.38** (24) | 0.67 (42) | 168 | 90 |
| AD model, share-of-uplift rule (incision at least half of uplift) | 260,634 | 1.00 (67) | **1.00** (67) | 1.00 (67) | 0.01 (2,147) | **0.03** (8,982) | 0.15 (39,355) | 283 | 194 |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | 346 | 0.07 (5) | **0.19** (13) | 0.51 (34) | 0.01 (5) | **0.05** (16) | 0.15 (53) | 274 | 200 |
| AD model, area × slope² rule at 876 m² | 75 | 0.00 (0) | **0.00** (0) | 0.10 (7) | 0.00 (0) | **0.00** (0) | 0.24 (18) | 211 | 162 |
| Linear split model, K₀ and D/U 71 m: heads the rule finds on the scored surface | 436 | 0.21 (14) | **0.45** (30) | 0.72 (48) | 0.05 (21) | **0.14** (59) | 0.42 (181) | 214 | 117 |
| Nonlinear split model, K₀ and D/U 71 m: heads the rule finds on the scored surface (minimum-area rule) | 45 | 0.10 (7) | **0.19** (13) | 0.42 (28) | 0.16 (7) | **0.29** (13) | 0.64 (29) | 232 | 119 |

**Table 5. Hilltop curvature and hillslope gradient ÷ lidar on the two new surfaces, against the same model on the lidar's network (Table 1).**

| model at K₀ and D/U 71 m | on the lidar's network: curvature, gradient | on its own network: curvature, gradient | crest cells (segments), own network |
|---|---|---|---|
| Linear split | 1.02, 2.01 | 1.02, 1.51 (pass 20) | 1,440 (15) |
| Nonlinear split, S_c 0.50 | 0.96, 0.95 (interpolated between D 0.004 and 0.005) | 0.94, 0.96 (pass 5) | 1,447 (11) |

The gradient is the median over the scorecard's hillslope cells, which are defined with the lidar's network, so on an own-network surface some of those cells are channel cells.

**Table 6. The linear loop (selected passes; all 20 are in `du71/LS71.json`).**

| pass | heads by the rule (whole domain) | network cells | share of cells changed | misfit to the lidar (m²) |
|---|---|---|---|---|
| start (lidar's network) | | 20,995 | | 3,431 |
| 1 | 1,379 | 66,877 | 223.8% | 1023 |
| 2 | 852 | 48,644 | 49.7% | 867 |
| 3 | 676 | 42,260 | 33.4% | 858 |
| 4 | 698 | 41,811 | 26.1% | 846 |
| 5 | 659 | 40,054 | 18.1% | 837 |
| 10 | 676 | 40,559 | 10.6% | 854 |
| 15 | 669 | 39,295 | 10.9% | 833 |
| 18 | 678 | 40,162 | 11.7% | 857 |
| 19 | 666 | 38,822 | 10.8% | 833 |
| 20 | 653 | 39,451 | 10.4% | 857 |

**Table 7. The nonlinear loop.**

| pass | heads by the rule | cells removed by the minimum area | network cells (upper ends) | share of cells changed | solve | misfit to the lidar (m²) | hillslope cells at the slope limit, study area | core-hours |
|---|---|---|---|---|---|---|---|---|
| 0 | lidar network | 347 | 20,648 (109) |  | first solve failed, retry converged | 549.8 | 0.46% | 2.10 |
| 1 | 86 | 964 | 17,677 (70) | 28.0% | first solve failed, retry converged | 548.3 | 0.32% | 2.27 |
| 2 | 97 | 855 | 18,257 (72) | 9.5% | converged on the first solve | 548.2 | 0.35% | 0.60 |
| 3 | 98 | 900 | 18,008 (75) | 6.0% | converged on the first solve | 542.2 | 0.27% | 0.78 |
| 4 | 91 | 726 | 18,297 (71) | 6.6% | converged on the first solve | 545.9 | 0.31% | 0.36 |
| 5 | 94 | 732 | 18,230 (73) | 5.1% | converged on the first solve | 546.5 | 0.32% | 0.60 |
| 6 (stopped) | 97 | | 18,810 | 11.2% | first solve and retry both failed, neither inside the tolerance | | | 5.13 |

**Interpretation.**

- A self-consistent network moves the linear split model's gradient (2.01 to 1.51 × the lidar's) because the model doubles its channel network and so shortens its hillslopes. Its curvature does not move (1.02), as expected for a model whose crest curvature is U/D. The cost is on the head test: four in five of its heads are spurious at 50 m.
- The nonlinear split model's curvature and gradient are unchanged by the self-consistent network to within 0.02. Its head scores are lower than at D/U 38 m, mostly in hit rate: it makes fewer heads (48 against 63 to 72), with a larger minimum area (983 against 692 m²).
- Neither loop settled, so both rows describe a network that is still moving by 5 to 12 % of cells a pass. The next-network rows of Table 4 show the scores are not sensitive to which of the last two networks is used.

### 3.4 One set of surfaces for both tests (paste a34c-11, 9 December)

Both tests are run here on the same three model surfaces, all at K₀ and D/U 71 m, and on the lidar. No solve was run; every surface was already stored.

| surface | what it is | status |
|---|---|---|
| Real landscape | the lidar | |
| AD model | Addendum 25 surface `AD_f35_25`, which is the AD steady surface at K₀ and D/U 71 m (not the fitted AD) | steady |
| Linear split model | pass 20 of its own-network loop (section 3.3) | **loop not settled** |
| Nonlinear split model | pass 5 of its own-network loop, S_c 0.50 (section 3.3) | **loop not settled** |

![Figure 6. With the field's K and D and its own channel network, which model looks like the real landscape?](figures/a34c/fig6_scorecard_one_surface.png)

**Figure 6.** *What it shows:* At K₀ and D/U 71 m, the nonlinear split model on its own channel network has 0.94× the lidar's hilltop curvature and 0.96× its hillslope gradient; the linear split model on its own network has 1.02× and 1.51×. The AD model has too few ridge crests to measure and 9.1× the gradient. Neither split model's network had settled.

![Figure 7. Which model puts its channel heads where the mapped heads are?](figures/a34c/fig7_heads_one_surface.png)

**Figure 7.** *What it shows:* With every surface scored the same way (the area × slope² rule applied to the surface itself, K₀ and D/U 71 m), F at 50 m is 0.40 for the real landscape, 0.23 for the nonlinear split model, 0.21 for the linear split model and 0.11 for the AD model. The split models' networks had not settled.

**Changed by paste a34c-12 (9 December).** Figure 7 and the main rows of Table 8 now score every surface the same way: the heads are those the area × slope² rule at 876 m² finds on the surface itself. Before, the split models' heads were those of the network the scored pass was solved on (F 0.28 nonlinear, 0.20 linear); those are now the check rows, and the first Figure 7 is kept as `figures/a34c/fig7_heads_one_surface_solved_network.png`. For the nonlinear model the rule's heads are still cut by its minimum-area rule (983 m²), as its own network is; that is the one step the other three surfaces do not have.

**Table 8. One row per surface.** Curvature and gradient are divided by the lidar's, with 68 % intervals by the scorecard's bootstraps. Heads are those the area × slope² rule at 876 m² finds on the surface itself, counted inside the study area. Hit rate is the share of the 67 mapped heads with one of the surface's heads within the distance; accuracy is the share of the surface's heads within that distance of a mapped head; F = 2 × hit × accuracy ÷ (hit + accuracy).

| surface | hilltop curvature ÷ lidar (68 %) | hillslope gradient ÷ lidar (68 %) | heads made | hit rate at 50 m (of 67) | accuracy at 50 m | F at 50 m |
|---|---|---|---|---|---|---|
| Real landscape (lidar) | 1.00 (0.96 to 1.05) | 1.00 (0.97 to 1.03) | 98 | 0.48 (32) | 0.35 (34) | 0.40 |
| AD model | too few crests to measure (16 cells) | 9.08 (8.59 to 9.61) | 320 | 0.18 (12) | 0.08 (25) | 0.11 |
| Linear split model, own network, pass 20 (loop not settled) | 1.02 (1.02 to 1.02) | 1.51 (1.49 to 1.54) | 436 | 0.45 (30) | 0.14 (59) | 0.21 |
| Nonlinear split model, own network, pass 5 (loop not settled) | 0.94 (0.88 to 0.97) | 0.96 (0.95 to 0.97) | 45 | 0.19 (13) | 0.29 (13) | 0.23 |

The same rows, table-only columns. Each 25 m and 100 m cell is hit rate, accuracy, F.

| surface | check: gradient ÷ lidar with the surface's own channel cells left out | at 25 m | at 100 m | all-heads misfit (m) | median pair distance (m) |
|---|---|---|---|---|---|
| Real landscape (lidar) | 1.00 | 0.21, 0.15, 0.18 | 0.64, 0.54, 0.59 | 128 | 81 |
| AD model | 9.14 | 0.09, 0.02, 0.04 | 0.31, 0.29, 0.30 | 245 | 152 |
| Linear split model, own network | 1.51 | 0.21, 0.05, 0.08 | 0.72, 0.42, 0.53 | 214 | 117 |
| Nonlinear split model, own network | 0.96 | 0.10, 0.16, 0.12 | 0.42, 0.64, 0.51 | 232 | 119 |
| Check: linear split, heads of the network pass 20 was solved on (434 heads; 0.42, 0.13, F 0.20 at 50 m) | | 0.19, 0.04, 0.07 | 0.70, 0.41, 0.52 | 211 | 118 |
| Check: nonlinear split, heads of the network pass 5 was solved on (48 heads; 0.24, 0.33, F 0.28 at 50 m) | | 0.12, 0.17, 0.14 | 0.42, 0.67, 0.51 | 228 | 119 |

**Observations.**

1. Against the field bars (curvature 0.96 to 1.05, gradient 0.97 to 1.03): the nonlinear split model's curvature interval overlaps the bar; its gradient interval ends at 0.969 and the bar starts at 0.974, a miss of 0.005. The linear split model's curvature is inside the bar and its gradient is not. The AD model has no curvature value and its gradient is not close.
2. F at 50 m: real landscape 0.40, nonlinear split 0.23, linear split 0.21, AD 0.11. The two split models are 0.02 apart at 50 m and at 100 m (0.51 and 0.53); the real landscape is at 0.59 at 100 m. At 25 m: 0.18, 0.12, 0.08, 0.04.
3. The AD model at the field values makes 320 heads. Its all-heads misfit, computed here for the first time, is 245 m with a median pair distance of 152 m, the largest of the four (real landscape 128 m and 81 m).
4. The two split models reach their F differently. The linear model finds more mapped heads (0.45) with few of its 436 heads near one (0.14). The nonlinear model finds fewer (0.19) with 0.29 of its 45 heads near one.
5. Leaving a surface's own channel cells out of the hillslope cells does not move the gradient: 1.513 to 1.509 for the linear model (30,001 of 1,893,004 cells left out), 0.9614 to 0.9615 for the nonlinear model (2,927 left out), 9.08 to 9.14 for AD (41,678 left out). The caveat raised in section 3.3 does not change any number at two decimals.
6. Scoring the heads of the network the pass was solved on, in place of the heads the rule finds on the scored surface (the check rows), moves F by 0.01 for the linear model (0.21 to 0.20) and by 0.05 for the nonlinear model (0.23 to 0.28). The order of the four does not change, but the gap between the two split models goes from 0.02 to 0.08.

**Interpretation.**

- On one set of surfaces the nonlinear split model is the nearest to the real landscape on all three measures, and it does not match on all three: its gradient misses the bar narrowly, and its F is about 0.6 of the real landscape's. On heads alone it is not separated from the linear split model (0.23 against 0.21).
- No model reaches the real landscape's F, and the real landscape's own F is only 0.40 under this rule. The head test has a low ceiling, and the choice of which network's heads to score moves the nonlinear model's F by 0.05 (observation 6), more than the 0.02 that separates the two split models.
- Both split rows are from loops that had not settled. The linear network was still changing by 10 to 12 % of cells a pass, and the nonlinear by 5 %; the numbers describe those passes, not a steady state.

### 3.1 Earlier versions of Figure 1, kept for the record

![The two-panel scorecard, dots only.](figures/a34c/fig1_scorecard_2panels.png)

*What it shows.* With K₀ and Heimsath's D/U of 71 m, only the nonlinear split model is near the lidar on both (crests 0.96×, steepness 0.95×). The linear split model has the crests (1.02×) but hillslopes 2.0× as steep; the AD model forms no ridges and is 9.1× as steep.

![The three-row scorecard, with 68 % intervals and field bars.](figures/a34c/fig1_scorecard_3rows.png)

*How to read.* Each row is a model at the field's K₀ and Heimsath's D/U (71 m). Circle: crest sharpness over the lidar's. Triangle: hillslope gradient over the lidar's. 1 is a match; right is too sharp or steep.

*What it shows.* Hillslopes: AD 9.08 × the lidar's, linear split 2.01 ×, nonlinear split 0.95 ×. Crests: linear split 1.02 ×, nonlinear split 0.96 ×; the AD surface has 16 crest cells, too few to measure.

![The ten-row scorecard. Which model gets K, crest shape and slope right at once?](figures/a34c/fig1_scorecard_full.png)

*How to read.* One row per model, labelled with its D and the D/U that implies at 65 m/Myr. Each row has three markers on one logarithmic axis, each the model's value divided by the field's, so 1 (the black line) is a match and a marker to the right is too high. Blue square: the channel coefficient K over K₀, the value read from the lidar's channel profiles. Red circle: crest sharpness, the median curvature of the model's own ridge crests over the lidar's. Orange triangle: the median hillslope gradient on the model's own hillslopes over the lidar's. A filled marker means the parameter behind it was fitted (K for the square; D for the circle and the triangle); a hollow marker means it was held at the stated value. Each model's fitted rows come first, then its held rows. Held rows use the same field values for every model: K₀ and Heimsath's D/U of 71 m, which is D = 0.0046 m²/yr at 65 m/Myr; the rows marked context use Heimsath's D unscaled (D/U 38 m). What D was fitted to differs by model: the AD and linear split models' D was fitted to the elevations; the nonlinear split model's D, in the row "D matched to crests", was set so that its crest sharpness equals the lidar's, so that row's crest marker is on 1 by construction. That row and the nonlinear held row are not stored surfaces: their values are interpolated between the runs at D 0.004 and 0.005, and their markers are pale. In the row "K fitted, D held" the nonlinear model's K was fitted to the elevations at D 0.003, the ladder value with the lowest elevation misfit, with D not fitted further. The shaded bar behind each marker is how well the field value itself is known, at 68 %: for K, the bootstrap over the channel basins of the profile steepness; for crest sharpness, the bootstrap over ridge segments of the lidar's median; for gradient, a bootstrap over 150 m square blocks of hillslope of the lidar's median. The line through a crest or gradient marker is the model's own 68 % interval by the same method; most are shorter than the marker is wide. K markers have no line because no interval was stored with the fits. A ratio counts as a match when the model's interval overlaps the shaded bar (for K, when the marker is inside it). An arrow at the edge is a value off the axis, with the value beside it. Where a surface has fewer than 50 crest cells there is no crest marker, and the row says so.

*What it shows.* The shaded bars: K 0.97 to 1.03; crest sharpness 0.96 to 1.05; hillslope gradient 0.97 to 1.03. By row, with the model's 68 % interval in brackets: AD model, K and D fitted at 1 m: K 8.58, crest 4.21 (3.94 to 4.30), gradient 0.69 (0.69 to 0.70); AD model, K and D fitted at 8 m: K 2.26, crest 2.82 (2.76 to 2.88), gradient 0.85 (0.85 to 0.86); AD model, K₀ and Heimsath's D/U held (D 0.0046, D/U 71 m): K 1.00 (held), crest not measurable, gradient 9.08 (8.59 to 9.61); AD model, context: Heimsath's D, unscaled: K 1.00 (held), crest not measurable, gradient 10.1 (9.66 to 10.5); Linear split model, K and D fitted: K 0.89, crest 0.24 (0.24 to 0.24), gradient 0.76 (0.74 to 0.78); Linear split model, K₀ and Heimsath's D/U held (D 0.0046, D/U 71 m): K 1.00 (held), crest 1.02 (1.02 to 1.02), gradient 2.01 (1.94 to 2.08); Nonlinear split model, K fitted, D held, D 0.003: K 0.93, crest 1.45 (1.27 to 1.49), gradient 1.08 (1.07 to 1.08); Nonlinear split model, D matched to crests (interpolated between D 0.004 and 0.005), D 0.0045: K 1.00 (held), crest 1.00 (0.86 to 1.02), gradient 0.96 (0.95 to 0.97); Nonlinear split model, K₀ and Heimsath's D/U held (interpolated between D 0.004 and 0.005) (D 0.0046, D/U 71 m): K 1.00 (held), crest 0.96 (0.80 to 0.98), gradient 0.95 (0.94 to 0.96); Nonlinear split model, context: Heimsath's D, unscaled (the Addendum 26 fit), D 0.0025: K 1.00 (held), crest 1.73 (1.55 to 1.78), gradient 1.17 (1.16 to 1.17). No row matches on all three ratios. Matches by row: AD model, K and D fitted at 1 m: none; AD model, K and D fitted at 8 m: none; AD model, K₀ and Heimsath's D/U held (D 0.0046, D/U 71 m): K; AD model, context: Heimsath's D, unscaled: K; Linear split model, K and D fitted: none; Linear split model, K₀ and Heimsath's D/U held (D 0.0046, D/U 71 m): K, crest; Nonlinear split model, K fitted, D held, D 0.003: none; Nonlinear split model, D matched to crests (interpolated between D 0.004 and 0.005), D 0.0045: K, crest; Nonlinear split model, K₀ and Heimsath's D/U held (interpolated between D 0.004 and 0.005) (D 0.0046, D/U 71 m): K, crest; Nonlinear split model, context: Heimsath's D, unscaled (the Addendum 26 fit), D 0.0025: K. A K marker on 1 that is hollow matches by construction, because K was set to K₀. Rows without all three ratios: AD model, K₀ and Heimsath's D/U held (D 0.0046, D/U 71 m): no crest ratio, because its surface has only 16 crest cells against the lidar's 1,654; AD model, context: Heimsath's D, unscaled: no crest ratio, because its surface has only 3 crest cells against the lidar's 1,654.

Row numbers in the notes below are the rows of this ten-row figure, top to bottom, then the two table-only runs.

Notes on the rows.

- **Row 3, AD model at K₀ and D/U 71 m:** a stored surface exists, so nothing was solved. It is Addendum 25's `AD_f35_25` (U 35 m/Myr, D 0.0025, K₀ = 35 / k_s). The scaling holds for the AD model: Addendum 25 builds the AD steady surface as h(r) + (U/D) g(r) with r = K/D (`a25_fit.py`, the field stage), so the surface depends only on K/D and U/D. Both are the same at U 65, D 0.004643, K₀ = 65 / k_s; `a34c_measure.py` asserts both equalities from the stored record to 1 part in 10¹². It was measured by the a34b method (own crests, same hillslope cells) and its gradient interval by the same block bootstrap.
- **Rows 3 and 4, AD crests:** the crest rule finds 16 crest cells in 3 segments on row 3's surface and 3 cells on row 4's, against the lidar's 1,654 in 311 segments. The medians over those cells (0.96 × and 4,471 × the lidar's) are in the table but are not measurements of crest sharpness. I set a floor of 50 crest cells for drawing a crest marker or counting a match; by the plain rule row 3's 0.96 would have counted as a crest match, which would mislead. The floor is my choice, made after seeing the 16.
- **Row 4, AD at Heimsath's D unscaled (D/U 38 m):** the earlier row 3, kept as context.
- **Row 6, linear split model at K₀ and D/U 71 m:** Addendum 25's stored surface `SP_f35_25`, the same steady surface because the linear split model's steady state depends only on U/K and U/D; both asserted from the stored record. Its crest curvature is 1.0001 × U/D, as it should be.
- **Row 7, nonlinear split model with K fitted:** the fitted K is 0.934 × K₀, the vertex of Addendum 34's parabola; the stored surface nearest to it, at K = 0.95 K₀, is the one measured. D = 0.003 and S_c = 0.52 were held, so its crest and gradient markers are hollow.
- **Row 8, nonlinear split model with D matched to crests:** not a stored surface. D = 0.0045 is where the crest ratio is 1 by linear interpolation in log D between the runs at D 0.004 and 0.005; the gradient ratio and both intervals' ends are interpolated the same way, 48 % of the way. Markers are pale.
- **Row 9, nonlinear split model at K₀ and D/U 71 m:** not a stored surface either. The same interpolation at D = 0.004643, 67 % of the way from 0.004 to 0.005. S_c is 0.50 in both runs (the 1 % rule). A solve at D = 0.0046 would replace it. Rows 8 and 9 are two readings of nearly the same point (D/U 69 and 71 m), and I kept both because the directive allowed either.
- **Row 10, nonlinear at Heimsath's D unscaled (D/U 38 m, the Addendum 26 fit, S_c 0.561):** context.
- **Rows 11 and 12, the stored runs at D 0.004 and 0.005:** table only. They are the two ends of the interpolation.
- **What D was fitted to:** the AD and linear split models' D was fitted to the elevations; the nonlinear model's D in row 8 was set by crest shape. No nonlinear row has D fitted to elevations as a free parameter: Addendum 34 found the elevations do not pick out a D.
- **Row 2, AD at 8 m:** measured after interpolation to 1 m. The same treatment moves the lidar's crest value by up to 13 % (the a34b report); that error is not in the row's interval and does not change its verdict.

## 4. Figure 2: D/U (unchanged)

![Figure 2. Does the model's D/U match Heimsath's?](figures/a34c/fig2_D_over_U.png)

*How to read.* Each red point is one run of the nonlinear split model. Across: the run's D divided by the lowering rate it was run at, 65 m/Myr, in metres. Up: the curvature of the model's own ridge crests divided by the lidar's, on a logarithmic axis; on the black line the model's crests are as sharp as the real ones, above it they are too sharp. The green line is the D/U of Heimsath's field measurements, 0.0025 m²/yr with ridgetops lowering at 35 m/Myr. The black cross is where the red line meets 1.

*What it shows.* The model's crests match the lidar's at D/U = 69 m, between the runs at 62 m (ratio 1.10) and 77 m (0.89); Heimsath's value is 71 m, so the model's is 0.96 × Heimsath's. Hillslope shape fixes only D/U, not D. The same D/U gives D of about 0.0024 m²/yr if the hillslopes lower at 35 m/Myr and about 0.0045 m²/yr if they lower at 65 m/Myr; which rate is right is not settled. By run (D/U in m: ratio): 23: 2.68, 31: 2.07, 38: 1.70, 46: 1.44, 54: 1.25, 62: 1.10, 77: 0.89, 100: 0.69, 123: 0.57, 154: 0.46.

## 5. Context: the a34b box and the lidar's own spread

**How the a34b right-panel box was defined.** Its two sides were different kinds of interval. Across (crest curvature): the 68 % segment-bootstrap interval of the median, 0.96 to 1.05 × the median. Up (gradient): the 16th to 84th percentile across the 1,890,131 hillslope cells, 0.62 to 1.51 × the median, which is the spread of the cells and not the uncertainty of the median. So that box was narrow across and tall up by definition.

**The lidar's own spread, 10th to 90th percentile divided by the median.** Not drawn on the figure.

| measure | over | n | median | 10th | 90th | 10th ÷ median | 90th ÷ median |
|---|---|---|---|---|---|---|---|
| Crest sharpness (1/m) | crest cells | 1,654 | 0.01378 | 0.00288 | 0.02752 | 0.21 | 2.00 |
| Crest sharpness (1/m), one value per ridge segment | segment medians | 311 | 0.00963 | 0.00184 | 0.02069 | 0.19 | 2.15 |
| Hillslope gradient | hillslope cells | 1,890,131 | 0.373 | 0.192 | 0.625 | 0.51 | 1.67 |

## 6. Where this is weak

- **The held nonlinear row is interpolated, and its miss is 0.01.** The stored run at D 0.004 matches on all three and the one at D 0.005 matches on K only; D/U 71 m lies between them. Whether the nonlinear model matches at the field values needs one solve at D 0.0046, which I did not run.
- **The 50-cell floor for a crest measurement was set after seeing the AD surfaces.** It changes one verdict: the AD row at the field values would otherwise read "K, crest".
- **K is fitted on one nonlinear row only** (0.93 × K₀, outside the 0.97 to 1.03 bar), and that row has D = 0.003, not the crest-matched D. No stored surface has both K fitted and D near 0.0045.
- **The K bar rests on 4 basins** and leaves out the uncertainty of U.
- **The intervals are sampling uncertainty only.** They do not include the choice of crest rule, window, smoothing scale or block size. Another block size would change the gradient bar.
- **The model crest intervals are lopsided** (for example 0.89 with 0.71 to 0.91): the nonlinear model's crests fall in 16 to 19 segments against the lidar's 311, so the bootstrap has few segments to draw from.

- Section 3.3: neither own-network loop settled. The linear row is pass 20 of a loop still changing 10 % of cells a pass; the nonlinear row is pass 5, after which no solve was accepted. The nonlinear loop's history depends on the start (the stored surface at D 0.0050) and on the retry ladder, which is my choice.
- Section 3.3: the earlier linear split point on Figures 4 and 5 is the Addendum 28 run at the fitted K (0.89 × K₀) and D = 0.0198 m²/yr, which is D/U 304 m, not 38 m. Only the two nonlinear points are at D/U 38 m. The line under Figure 4's caption said otherwise; it was corrected on 9 December (paste a34c-11).
- Section 3.4: both split rows are unsettled passes, as in section 3.3. The head F scores rest on 45 heads for the nonlinear model, so one head moves its accuracy by 0.02. After paste a34c-12 every surface's heads are the rule's on the surface itself; the nonlinear model's are also cut by its minimum-area rule.

## 7. Figures checked

I rendered and looked at the three figures of this revision. Figures 1 and 3: 3D views, two dot panels with the new labels, no head panel, no labels overlapping; the fitted linear split curvature is an arrow with its value; the Figure 3 nonlinear row reads "K fitted, D set at 0.003 (elevations can't pick D)". Figure 4 (the hit-rate figure): points, bars and labels as on 7 December, with the caption now three lines; its vertical axis label on the left panel still runs close to the horizontal one at the corner, as it did before, and I left the figure otherwise as it is. Captions are "What it shows" only. The shaded-relief versions and the other kept figures were not redrawn. Figure 2 is as before.

Figure 5 (`fig4_heads_DU71.png`) was rendered twice and looked at. First render: the two new labels' leader lines crossed the other points and the legend covered the lowest bar's marker; labels and legend were moved. Second render: every point, line and label is readable; the legend touches the end of the real landscape's bar without hiding its value.

Section 3.4: I rendered Figures 6 and 7 once each and looked at both. Figure 6: four rows, 3D views, both dot panels, values beside the dots, the two split rows marked "loop not settled", nothing overlapping. Figure 7: four points, each with its name and F, no overlaps. After paste a34c-12 I redrew Figure 7 and looked at it again: four points on axes 0 to 0.6, each labelled with name, F and number of heads, no overlaps. I also looked at the redrawn Figure 4: points and bars as before, with the corrected third caption line.

## 8. Choices made

- **Axis of the dot panels:** restored to 0.5 to 10, as it was before the head panel; the wider 0.1 to 10 axis was asked for only so that head scores below 1 could be read.
- **The hit-rate figure's script** (`a33b_hitrate.py`) was changed in its caption text only, as paste a34c-9 asks; it recomputes the same table from the stored distances and checks the stored misfit as before.
- **Split rows without their own network are left unscored,** as directed, although Addendum 33 did score one such surface (the nonlinear one-pass row) by applying the head rule to it; that row is in Table 3 with its network named.
- **3D views:** I had no code for the manuscript's Figure 4 insets, so I matched their look from the figure itself (oblique view, terrain colours by elevation, shading). I kept the 400 m window of the previous paste; the manuscript showed whole tiles. I chose true vertical scale so that steepness can be compared by eye between rows, and compressed only the one surface that would not fit.
- **Value labels on the two-panel figure:** one decimal from 2.0 up, two below, so 1.02 and 0.96 can be told apart.
- **AD crest marker on the three-row figure:** the paste asks for two markers per row. The AD surface has 16 crest cells, under my floor of 50, so its row has one marker and a note. Drawing its 0.96 would read as a match.
- **Row labels on the three-row figure** carry the model name only; D/U 71 m is in the caption and Table 1.
- **Hollow markers (ten-row figure only):** the K marker is hollow when K was held; the crest and gradient markers are hollow when D was held, because D is the parameter behind both.
- **Lanes:** the three ratios of a row sit on three levels of the row, each over its own bar.
- **K has no model interval,** so its rule is the value inside the bar.
- **The same bootstrap draws** are used for every surface, but the match rule is the plain overlap asked for, not a paired difference.

Paste a34c-10 (section 3.3):

- Start of the linear loop: the stored steady surface at these values on the lidar's network (Addendum 25 `SP_f35_25`) and the lidar's network. Start of the nonlinear loop: the stored Addendum 34 surface at D 0.0050, S_c 0.50 (the nearest stored D).
- Nonlinear retry ladder: S_c 0.65, 0.60, 0.55, 0.50 (Addendum 32 used 0.65, 0.60, 0.58 and its held value).
- The pilot ran pass 1 of the linear loop, and passes 0 and 1 of the nonlinear loop (pass 0 is on the lidar's network, so pass 1 is the first on its own).
- The linear loop was submitted before the nonlinear pilot had printed its estimate: it costs 0.1 core-hours, and the nonlinear loop's 40 core-hour guard kept the total under 60 whatever the pilot found.
- Heads of a surface are the heads of the network its scored pass was solved on (Addendum 33's choice); the heads the rule finds on the scored surface are added to Table 4.
- Tolerance addendum: "the usual limit" for the residual is read as the Addendum 32 flag limit, relative residual at most 1e-5. The candidates are the first solve and the retry's last solve, both at S_c 0.50.
- `a34d_nl_loop.py` is a copy of `a32_loop.py` with the changes written out; no Addendum 28, 32 or 33 file was changed.
- Old points on Figure 5 are labelled with their real values (the linear one D/U 304 m).

Paste a34c-11 (section 3.4):

- First version: split-model heads were those of the network the scored pass was solved on, as in section 3.3. Paste a34c-12 replaced that with the rule applied to each surface itself, so Figure 7's split points now differ from Figure 5's; the solved-network heads are the check rows of Table 8.
- "Own channel cells excluded": the cells of the surface's own network and the four cells next to each are taken out of the scorecard's hillslope cells. For the split models the network is the one the scored pass was solved on; for AD, which has no network of its own, it is the one the head rule traces on its surface.
- AD's curvature keeps the 50-crest-cell floor, so Figure 6 says "too few ridge crests to measure".
- Figure 4's file was redrawn to carry the corrected line; nothing else on it changed. Figures 1, 3 and 5 were not written.
- Figure 7's axes run 0 to 0.6 (paste a34c-12; 0 to 1 in the kept first version).

## 9. Files and jobs

- Scripts: `reports/v2/scripts/a34c_heads.py` (the head scores and the AD surface check), `reports/v2/scripts/a34c_tiles.py` (cuts the stored surfaces to the study-area box for the relief panels), `reports/v2/scripts/a34c_measure.py` (the lidar's spread, rows 3 and 6), `a34c_boot.py` (the block bootstrap), `a34c_figs.py` (all eight figures, the table).
- Figures: `reports/v2/figures/a34c/fig1_scorecard.png` and `fig3_scorecard_fitted.png` (with 3D views), `fig1_scorecard_hillshade.png` and `fig3_scorecard_fitted_hillshade.png` (the same with shaded relief), `reports/v2/figures/a33b/fig1_hit_rate_accuracy.png` (Figure 4), `fig1_scorecard_2panels.png`, `fig1_scorecard_3rows.png`, `fig1_scorecard_full.png` (ten rows), `fig2_D_over_U.png`.
- Jobs on `serc`, 2 CPUs each, all completed: 55192144 `a34c_measure` (1 min 52 s), 55194267 and 55195269 `a34c_boot` (35 s each; the second added the K-fitted surface and reproduced the first nine intervals). 55195881 `a34c_item6` (2 min 53 s: the measure script again with the AD surface added, then the bootstrap with it added). 55197649 `a34c_tiles` (24 s: loads eight stored surfaces and cuts them, nothing measured). 55198039, 55198127 and 55198344 `a34c_figs` (about 1 min each: the figure script, run as a job because the 3D drawing is heavier; the second and third were layout changes), 55199925 `a34c_heads` (41 s: the head rules on the AD surface at the field values and F for every row), 55200206 and 55200455 `a34c_figs` (about 1 min each: the head panel, then its labels). Two further figure jobs, 55199343 and 55199522, drew a true-scale version that was reverted. 55201925 `a34c_three_figs` (1 min 10 s: the hit-rate figure with its new caption, then the scorecards without the head panel), 55202105 and 55202310 `a34c_figs` (about 1 min each: one word in the Figure 3 caption; the first of the two redrew it unchanged because my text patch had not applied). Before the 3D views the figures were drawn from the stored numbers and that small file in a few seconds on the login node.
- Nothing reads the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`.

Paste a34c-10: scripts `a34d_loops.py` (linear loop, pilot), `a34d_nl_loop.py` (nonlinear loop with the tolerance), `a34d_score.py` (heads, Table 5, Figure 5). Output in `<run directory>/du71/`. Jobs (serc, 1 CPU for the loops, 2 for scoring): 55203126 pilot (3 h 40 min, ended by its time limit during the pass 1 retry; estimate 1.8 h, the retry solves were slower than Addendum 32's; the loop resumed from its stored solves and lost about 45 min), 55209572 linear loop (7 min), 55218772 nonlinear loop (9 h 2 min of a 44 h limit), 55260611 scoring (failed in 12 s on an unset shell variable in the job file, fixed), 55260681 scoring (2 min), 55260782 figure only (15 s). 12.9 core-hours in all, 11.8 of them nonlinear solves, against the 60 allowed.

Paste a34c-11: script `a34e_one_surface.py` (Table 8, Figures 6 and 7); `a33b_hitrate.py` changed in its caption line only. Output in `<run directory>/du71/one_surface/`. Job 55276018 on serc, 2 CPUs, 1 min 3 s (estimate 5 min, limit 20 min), completed. The stored bootstrap intervals of the lidar and the AD surface were reproduced before the two new ones were computed.

Paste a34c-12: Figure 7 and the table file redrawn from the stored `one_surface/table.json` with `a34e_one_surface.py --fig-b-only` (a few seconds, no job; no surface was read). Figure 6 was not written.
