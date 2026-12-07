# Tennessee Valley: a field-calibrated head rule for the AD model, and a head misfit over all heads (Addendum 33)

Directive: `reports/directives/2026-12-07T1015PST_v2_addendum_33_ttv_ad_head_rules_all_heads_misfit.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. Post-processing on stored surfaces; no model solve; no package change.
Run directory: `$GROUP_HOME/lemcvt_results/20261207T181354Z_a33_ttv_ad_heads_all_heads/`.

Names used here. **Mapped heads**: Steve's 67 picks from M&D's Fig. 3. **Real landscape**: the lidar read through the same head rule as a model. **Area × slope² rule**: the head rule of Addendum 27, a channel starts where the upstream maximum of area × slope² on 12 m blocks first reaches 876 m². **Share-of-uplift rule**: the AD model's rule so far, channel where incision is at least half of uplift. **Incision-to-diffusion rule**: the new rule; the same procedure as the area × slope² rule with the ratio R = K A^m S / (D |∇²z|) in place of area × slope², and the threshold R_cal calibrated at the mapped heads. **Too high**: a connected channel runs more than 10 m above the head line. **p**: position in metres from the mapped head, positive upslope. **Δ**: a model's p less the real landscape's p under the same rule, in the same hollow. **All-heads misfit H**: the mean squared flow-path distance between paired heads (section 5); its root is in metres.

## 1. Summary

1. **R-1, the calibration works on the real landscape: does not hold.** Under the incision-to-diffusion rule the real landscape's median start is 23 m above the mapped heads (within 15 m needed), and it is too high in 40 of 67 hollows. Under the area × slope² rule it is 23 m below and too high in 16.
2. **R-2, AD is too high even under a calibrated rule: does not hold.** Under the incision-to-diffusion rule the AD model at 1 m is too high in 30 of 67 hollows, fewer than the real landscape under the same rule (40): −0.15 in share against the +0.3 needed. At 2, 4 and 8 m and at the 25th and 75th percentiles the difference is between −0.15 and +0.07.
3. **R-3, AD under the split models' rule: does not hold, and the AD model errs the other way.** Under the area × slope² rule at 876 m² the AD model is too high in 5 of 67 hollows (real landscape 16). It retreats instead: 58 of 67 starts are below the fill, the median start is 135 m below the mapped head and 101 m below the real landscape's, and 10 of 67 are within 10 m of the real landscape's.
4. **M-1, all-heads misfit: does not hold, on both clauses.** AD's H is 4.9 × the real landscape's under the share-of-uplift rule and 2.7 × under the area × slope² rule, but 1.0 × under the incision-to-diffusion rule (2 × needed). The split models' H is 1.7 × (both nonlinear rows) and 2.5 × (linear) the real landscape's (at most 1.5 × needed).
5. **The calibrated threshold is R_cal = 569** (middle half 202 to 1,335), from 63 of 67 heads. On a steady AD surface that is incision at 99.8 % of uplift: the calibration moves the share-of-uplift rule from 50 % to the point where curvature passes through zero.
6. **Why the calibrated rule does not separate AD from the real landscape (interpretation).** The rule is poor on the real landscape itself: it makes 360 heads inside the study area where 67 were mapped, and its all-heads misfit (root 273 m) is twice that of the area × slope² rule (128 m). At 90 % of the mapped heads the calibrated value is set by a block upslope of the head, where the 12 m curvature is near zero. A rule that fires at near-planar blocks behaves the same on the lidar and on the AD surface.
7. **The AD model makes very many heads under its own rule**, as expected: 260,634 inside the study area (the channel condition holds on 70 % of the domain's cells). Every mapped head has one within a few metres; the misfit counts the other 260,000.
8. **The strongest statement the all-heads misfit supports:** under the rule the split models use, the AD model's heads are 2.7 × as far from the mapped heads as the real landscape's (root 211 m against 128 m); the split models are 1.7 to 2.5 × (168 to 203 m). The order is real landscape, nonlinear split, linear split, AD, but the gaps are smaller than the readings asked for.
9. **Cost and state.** 0.25 core-hours. The stored Addendum 29, 31 and 32 rows were reproduced exactly before any new row was measured.

## 2. State check

- `v2.3-tiles` equalled `origin/v2.3-tiles` at `226f518` (the Addendum 32 report, committed). No job of mine was queued or running at the start.
- The start-of-work test job (55037226) passed on `serc`: ruff clean, mypy clean, 293 tests passed. The compute job was submitted to run only after it.
- I saw no Addendum 34 job, script or output during the work and touched none; my commit holds only Addendum 33 files. The untracked Addendum 30 and 31 files are left as they were.
- Nothing reads the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`.
- **Where the repo and the directive differed:** nothing that stops the work. The AD fit at 1 m is K = 8.58 × K₀ and D = 0.00091 m²/yr as the directive says (asserted). The head blocks reproduce Addendum 29's self-calibrated threshold of 453 m² for area × slope² (asserted), so the calibration reads the same blocks.

## 3. The calibration

R is computed on the head rule's own grid: 12 m block means of the lidar on the full-site lattice, filled, D8 area, the M&D-style slope, and ∇²z by the 5-point stencil on the filled 12 m surface, with the AD model's 1 m K and D. The rule uses the upstream maximum of R.

**Table 1. The upstream maximum of R at the mapped heads, on the lidar.** The last column is exact only on a steady AD surface, where incision = uplift + D∇²z.

| quantity | value | the share of uplift it corresponds to on a steady AD surface, R / (1 + R) |
|---|---|---|
| 5th percentile | 79.5 | 98.76 % |
| 25th percentile | 202 | 99.51 % |
| **R_cal (median)** | 569 | 99.82 % |
| 75th percentile | 1,335 | 99.93 % |
| 95th percentile | 8,052 | 99.99 % |

- **Heads left out:** 26, 27, 30 and 47, the same four that Addendum 29 lost for area × slope². Their 12 m block has no donor block, so the rule's slope is undefined there. No head has an infinite value, and no block inside the study area has a curvature of exactly zero.
- **Where the value comes from.** At 57 of the 63 heads (90 %) the upstream maximum is larger than R at the head's own block; the median ratio of the two is 15. R at the head blocks themselves has a median of 34. The curvature at the head blocks is concave at 55 heads and convex at 12.
- **Over the study area.** Of 13,975 blocks, 4 % have R at or above R_cal themselves and 20 % have an upstream maximum at or above it. The median R at a block is 44.

**Table 2. The same calibration with the K and D fitted at each spacing.** On the lidar R scales with K ÷ D, so R_cal scales with it and the real landscape's network under the rule is the same at every spacing.

| AD model fitted at | K ÷ K₀ | D (m²/yr) | R_cal with this K and D | upstream maximum of R on the model's own surface at the mapped heads: median (middle half) | R_cal ÷ that median | share of head blocks where the model's own value reaches R_cal |
|---|---|---|---|---|---|---|
| 1 m | 8.58 | 0.00091 | 569 | 254 (65 to 1,071) | 2.24 | 0.38 |
| 2 m | 5.18 | 0.00101 | 308 | 145 (53.5 to 441) | 2.13 | 0.38 |
| 4 m | 3.36 | 0.00126 | 161 | 73.9 (22.7 to 234) | 2.18 | 0.31 |
| 8 m | 2.26 | 0.00140 | 96.7 | 71.2 (25.2 to 218) | 1.36 | 0.42 |

**Figure 1. Where do the mapped heads sit in incision-to-diffusion ratio?**

![Figure 1. Where do the mapped heads sit in incision-to-diffusion ratio?](figures/a33/fig1_ratio_at_mapped_heads.png)

*How to read.* The ratio R compares the AD model's incision term with its diffusion term at a place, both computed on the head rule's 12 m lidar blocks with the AD model's fitted K and D; a large R means incision dominates. Top: the upstream maximum of R at the block of each mapped head (orange bars; black ticks are the single heads). Bottom: the same quantity at every 12 m block inside the study area (grey), and R at the block itself (black outline). The solid vertical line is the calibrated threshold R_cal, the median over the mapped heads; dashed lines are the 25th and 75th percentiles and dotted lines the 5th and 95th. A channel starts where the upstream maximum first reaches R_cal. The axis is logarithmic. Neither direction is better: the figure shows where the calibration sits.

*What it shows.* R_cal = 569 (middle half 202 to 1.34e+03; 5th to 95th percentile 79.5 to 8.05e+03) from 63 of 67 heads; heads with no value: 26, 27, 30, 47. Of the 13,975 blocks inside the study area, 20 % have an upstream maximum at or above R_cal; the median upstream maximum is 139 and the median R at a block 44.3; 2,966 blocks have no R (no donor or an edge) and 0 have zero curvature. On the AD model's own 1 m surface the upstream maximum at the same head blocks has a median of 254, so R_cal is 2.24 times it.

## 4. The AD model under the new rules

Every row is scored as in Addendum 29 (upper hollow, flow version; classes at a 10 m tolerance) and Addendum 31 (the band count). For the incision-to-diffusion rule the reference is the real landscape under that rule at the same percentile; for the area × slope² rule it is the real landscape at 876 m² (for the too-high count at 453 m², the real landscape at 453 m²).

**Table 3. Classes.** The first and second rows are the two references.

| surface and rule | too high | at the mapped head | within the fill | retreated | median p (m) | middle half of p | no channel within 300 m | too-high share less the real landscape's under the same rule (5 m / 10 m / 15 m tolerance) |
|---|---|---|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 876 m² | **16** | 10 | 19 | 22 | -23 | -49 to +0 | 0 | – |
| Real landscape, incision-to-diffusion rule calibrated at the mapped heads | **40** | 5 | 11 | 11 | +23 | -34 to +80 | 0 | – |
| AD model, share-of-uplift rule (incision at least half of uplift) | **66** | 1 | 0 | 0 | +80 | +57 to +120 | 0 | +0.73 / **+0.75** / +0.79 (against: Real landscape, area × slope² rule at 876 m², 16 of 67) |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | **30** | 9 | 10 | 18 | +0 | -40 to +62 | 0 | -0.16 / **-0.15** / -0.13 (against: Real landscape, incision-to-diffusion rule calibrated at the mapped heads, 40 of 67) |
| AD model, area × slope² rule at 876 m² | **5** | 1 | 3 | 58 | -135 | -178 to -75 | 0 | -0.19 / **-0.16** / -0.12 (against: Real landscape, area × slope² rule at 876 m², 16 of 67) |
| Linear split model, self-consistent, K and D held | **7** | 4 | 20 | 36 | -52 | -106 to -20 | 0 | -0.16 / **-0.13** / -0.10 (against: Real landscape, area × slope² rule at 876 m², 16 of 67) |
| Nonlinear split model, one pass | **20** | 12 | 16 | 19 | -13 | -59 to +19 | 0 | +0.09 / **+0.06** / +0.07 (against: Real landscape, area × slope² rule at 876 m², 16 of 67) |
| Nonlinear split model, one pass, with the minimum-area rule | **18** | 11 | 17 | 21 | -18 | -62 to +14 | 0 | +0.04 / **+0.03** / +0.04 (against: Real landscape, area × slope² rule at 876 m², 16 of 67) |

**Table 4. Δ against the real landscape under the same rule, hollow by hollow.**

| surface and rule | compared with | hollows compared (left out) | median Δ (m) | middle half | within 5 m / higher / lower | within 10 m / higher / lower | within 15 m / higher / lower | one start above the head line, the other not |
|---|---|---|---|---|---|---|---|---|
| AD model, share-of-uplift rule (incision at least half of uplift) | Real landscape, area × slope² rule at 876 m² | 67 (0) | +107 | +83 to +138 | 0 / 67 / 0 | 0 / 67 / 0 | 0 / 67 / 0 | 50 |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | Real landscape, incision-to-diffusion rule calibrated at the mapped heads | 67 (0) | -9 | -51 to +10 | 14 / 18 / 35 | 17 / 17 / 33 | 21 / 15 / 31 | 20 |
| AD model, area × slope² rule at 876 m² | Real landscape, area × slope² rule at 876 m² | 67 (0) | -101 | -163 to -30 | 9 / 5 / 53 | 10 / 5 / 52 | 10 / 5 / 52 | 19 |
| Linear split model, self-consistent, K and D held | Real landscape, area × slope² rule at 876 m² | 67 (0) | -8 | -59 to +0 | 26 / 6 / 35 | 30 / 5 / 32 | 34 / 3 / 30 | 11 |
| Nonlinear split model, one pass | Real landscape, area × slope² rule at 876 m² | 67 (0) | +1 | -16 to +35 | 17 / 32 / 18 | 18 / 31 / 18 | 23 / 27 / 17 | 16 |
| Nonlinear split model, one pass, with the minimum-area rule | Real landscape, area × slope² rule at 876 m² | 67 (0) | +0 | -17 to +28 | 19 / 29 / 19 | 19 / 29 / 19 | 26 / 23 / 18 | 16 |

**Table 5. Sensitivities: classes.**

| surface and rule | too high | at the mapped head | within the fill | retreated | median p (m) | middle half of p | no channel within 300 m | too-high share less the real landscape's under the same rule (5 m / 10 m / 15 m tolerance) |
|---|---|---|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 453 m² | **30** | 15 | 13 | 9 | +0 | -16 to +42 | 0 | +0.22 / **+0.21** / +0.22 (against: Real landscape, area × slope² rule at 876 m², 16 of 67) |
| Real landscape, incision-to-diffusion rule at the heads' 25th percentile | **51** | 4 | 7 | 5 | +50 | +16 to +92 | 0 | – |
| Real landscape, incision-to-diffusion rule at the heads' 75th percentile | **19** | 6 | 12 | 30 | -45 | -87 to +25 | 0 | – |
| AD model, incision-to-diffusion rule at the heads' 25th percentile | **48** | 7 | 5 | 7 | +50 | +0 to +76 | 0 | -0.01 / **-0.04** / -0.04 (against: Real landscape, incision-to-diffusion rule at the heads' 25th percentile, 51 of 67) |
| AD model, incision-to-diffusion rule at the heads' 75th percentile | **20** | 7 | 7 | 33 | -39 | -87 to +24 | 0 | -0.03 / **+0.01** / +0.00 (against: Real landscape, incision-to-diffusion rule at the heads' 75th percentile, 19 of 67) |
| AD model, area × slope² rule at 453 m² | **14** | 5 | 13 | 35 | -55 | -98 to -4 | 0 | -0.27 / **-0.24** / -0.22 (against: Real landscape, area × slope² rule at 453 m², 30 of 67) |
| AD model fitted at 2 m, share-of-uplift rule | **67** | 0 | 0 | 0 | +60 | +42 to +78 | 0 | +0.73 / **+0.76** / +0.79 (against: Real landscape, area × slope² rule at 876 m², 16 of 67) |
| AD model fitted at 2 m, incision-to-diffusion rule (calibrated with its own K and D) | **30** | 6 | 12 | 19 | -1 | -53 to +64 | 0 | -0.09 / **-0.15** / -0.13 (against: Real landscape, incision-to-diffusion rule calibrated at the mapped heads, 40 of 67) |
| AD model fitted at 2 m, incision-to-diffusion rule at the heads' 25th percentile | **47** | 5 | 6 | 9 | +34 | -2 to +84 | 0 | -0.06 / **-0.06** / -0.09 (against: Real landscape, incision-to-diffusion rule at the heads' 25th percentile, 51 of 67) |
| AD model fitted at 2 m, incision-to-diffusion rule at the heads' 75th percentile | **14** | 3 | 18 | 32 | -50 | -100 to -9 | 0 | -0.09 / **-0.07** / -0.09 (against: Real landscape, incision-to-diffusion rule at the heads' 75th percentile, 19 of 67) |
| AD model fitted at 4 m, share-of-uplift rule | **67** | 0 | 0 | 0 | +75 | +51 to +106 | 0 | +0.73 / **+0.76** / +0.79 (against: Real landscape, area × slope² rule at 876 m², 16 of 67) |
| AD model fitted at 4 m, incision-to-diffusion rule (calibrated with its own K and D) | **35** | 7 | 13 | 12 | +12 | -33 to +56 | 0 | -0.07 / **-0.07** / -0.09 (against: Real landscape, incision-to-diffusion rule calibrated at the mapped heads, 40 of 67) |
| AD model fitted at 4 m, incision-to-diffusion rule at the heads' 25th percentile | **51** | 7 | 5 | 4 | +45 | +11 to +85 | 0 | +0.00 / **+0.00** / -0.01 (against: Real landscape, incision-to-diffusion rule at the heads' 25th percentile, 51 of 67) |
| AD model fitted at 4 m, incision-to-diffusion rule at the heads' 75th percentile | **19** | 8 | 9 | 31 | -36 | -81 to +12 | 0 | +0.00 / **+0.00** / -0.04 (against: Real landscape, incision-to-diffusion rule at the heads' 75th percentile, 19 of 67) |
| AD model fitted at 8 m, share-of-uplift rule | **67** | 0 | 0 | 0 | +80 | +60 to +116 | 0 | +0.73 / **+0.76** / +0.79 (against: Real landscape, area × slope² rule at 876 m², 16 of 67) |
| AD model fitted at 8 m, incision-to-diffusion rule (calibrated with its own K and D) | **34** | 11 | 10 | 12 | +12 | -23 to +74 | 0 | -0.09 / **-0.09** / -0.07 (against: Real landscape, incision-to-diffusion rule calibrated at the mapped heads, 40 of 67) |
| AD model fitted at 8 m, incision-to-diffusion rule at the heads' 25th percentile | **48** | 4 | 10 | 5 | +49 | -2 to +88 | 0 | -0.03 / **-0.04** / -0.09 (against: Real landscape, incision-to-diffusion rule at the heads' 25th percentile, 51 of 67) |
| AD model fitted at 8 m, incision-to-diffusion rule at the heads' 75th percentile | **24** | 8 | 11 | 24 | -16 | -63 to +55 | 0 | +0.06 / **+0.07** / +0.07 (against: Real landscape, incision-to-diffusion rule at the heads' 75th percentile, 19 of 67) |

**Table 6. Sensitivities: Δ.**

| surface and rule | compared with | hollows compared (left out) | median Δ (m) | middle half | within 5 m / higher / lower | within 10 m / higher / lower | within 15 m / higher / lower | one start above the head line, the other not |
|---|---|---|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 453 m² | Real landscape, area × slope² rule at 876 m² | 67 (0) | +26 | +7 to +36 | 15 / 51 / 1 | 17 / 49 / 1 | 20 / 46 / 1 | 16 |
| AD model, incision-to-diffusion rule at the heads' 25th percentile | Real landscape, incision-to-diffusion rule at the heads' 25th percentile | 67 (0) | -2 | -32 to +10 | 13 / 23 / 31 | 19 / 17 / 31 | 25 / 13 / 29 | 13 |
| AD model, incision-to-diffusion rule at the heads' 75th percentile | Real landscape, incision-to-diffusion rule at the heads' 75th percentile | 67 (0) | +0 | -42 to +40 | 16 / 22 / 29 | 17 / 22 / 28 | 19 / 21 / 27 | 21 |
| AD model, area × slope² rule at 453 m² | Real landscape, area × slope² rule at 876 m² | 67 (0) | -21 | -62 to +0 | 16 / 12 / 39 | 17 / 12 / 38 | 19 / 12 / 36 | 20 |
| AD model fitted at 2 m, share-of-uplift rule | Real landscape, area × slope² rule at 876 m² | 67 (0) | +81 | +58 to +112 | 0 / 65 / 2 | 1 / 64 / 2 | 3 / 63 / 1 | 51 |
| AD model fitted at 2 m, incision-to-diffusion rule (calibrated with its own K and D) | Real landscape, incision-to-diffusion rule calibrated at the mapped heads | 67 (0) | -5 | -54 to +4 | 18 / 15 / 34 | 21 / 14 / 32 | 24 / 14 / 29 | 18 |
| AD model fitted at 2 m, incision-to-diffusion rule at the heads' 25th percentile | Real landscape, incision-to-diffusion rule at the heads' 25th percentile | 67 (0) | -6 | -31 to +7 | 14 / 19 / 34 | 20 / 16 / 31 | 27 / 13 / 27 | 16 |
| AD model fitted at 2 m, incision-to-diffusion rule at the heads' 75th percentile | Real landscape, incision-to-diffusion rule at the heads' 75th percentile | 67 (0) | -1 | -55 to +19 | 18 / 18 / 31 | 21 / 18 / 28 | 22 / 18 / 27 | 11 |
| AD model fitted at 4 m, share-of-uplift rule | Real landscape, area × slope² rule at 876 m² | 67 (0) | +97 | +77 to +131 | 0 / 66 / 1 | 0 / 66 / 1 | 0 / 66 / 1 | 51 |
| AD model fitted at 4 m, incision-to-diffusion rule (calibrated with its own K and D) | Real landscape, incision-to-diffusion rule calibrated at the mapped heads | 67 (0) | +0 | -45 to +20 | 15 / 23 / 29 | 17 / 22 / 28 | 23 / 18 / 26 | 19 |
| AD model fitted at 4 m, incision-to-diffusion rule at the heads' 25th percentile | Real landscape, incision-to-diffusion rule at the heads' 25th percentile | 67 (0) | +0 | -19 to +11 | 19 / 21 / 27 | 24 / 18 / 25 | 30 / 14 / 23 | 8 |
| AD model fitted at 4 m, incision-to-diffusion rule at the heads' 75th percentile | Real landscape, incision-to-diffusion rule at the heads' 75th percentile | 67 (0) | +0 | -43 to +35 | 17 / 22 / 28 | 19 / 22 / 26 | 21 / 22 / 24 | 22 |
| AD model fitted at 8 m, share-of-uplift rule | Real landscape, area × slope² rule at 876 m² | 67 (0) | +108 | +85 to +137 | 0 / 67 / 0 | 0 / 67 / 0 | 0 / 67 / 0 | 51 |
| AD model fitted at 8 m, incision-to-diffusion rule (calibrated with its own K and D) | Real landscape, incision-to-diffusion rule calibrated at the mapped heads | 67 (0) | +0 | -46 to +30 | 13 / 27 / 27 | 15 / 25 / 27 | 22 / 20 / 25 | 22 |
| AD model fitted at 8 m, incision-to-diffusion rule at the heads' 25th percentile | Real landscape, incision-to-diffusion rule at the heads' 25th percentile | 67 (0) | +0 | -19 to +12 | 18 / 23 / 26 | 27 / 18 / 22 | 31 / 16 / 20 | 9 |
| AD model fitted at 8 m, incision-to-diffusion rule at the heads' 75th percentile | Real landscape, incision-to-diffusion rule at the heads' 75th percentile | 67 (0) | +0 | -49 to +105 | 13 / 28 / 26 | 13 / 28 / 26 | 16 / 27 / 24 | 23 |

**Figure 2. Where does each model start relative to the real landscape in the same hollow?**

![Figure 2. Where does each model start relative to the real landscape in the same hollow?](figures/a33/fig2_delta_vs_real_landscape.png)

*How to read.* One row per model and head rule, one dot per hollow: how far the model's channel start is from the start that the same rule finds on the real lidar in the same hollow, so that the rule's own error cancels. Positive (right) means the model starts higher up the hollow. The thick bar under each row is the middle half and the black tick the median; the green band is within 10 m, which is best. The AD model has three rows: its share-of-uplift rule (channel where incision is at least half of uplift; compared with the real landscape under the area × slope² rule at 876 m², as in Addendum 29), the incision-to-diffusion rule calibrated at the mapped heads (compared with the real landscape under that same rule), and the split models' area × slope² rule at 876 m² (compared with the real landscape at 876 m²). The split-model rows use the area × slope² rule at 876 m². The axis is linear; values beyond ±300 m are drawn at its edge. A start is a flow length above the head line when the channel reaches up into the hollow and a distance down the path otherwise, so Δ mixes the two where one start is above the line and the other below.

*What it shows.* AD model, share-of-uplift rule: median +107 m (middle half +83 to +138), 0 of 67 within 10 m, 67 higher, 0 lower; AD model, incision-to-diffusion rule: median -9 m (middle half -51 to +10), 17 of 67 within 10 m, 17 higher, 33 lower; AD model, area × slope² rule (876 m²): median -101 m (middle half -163 to -30), 10 of 67 within 10 m, 5 higher, 52 lower; Linear split model, self-consistent, K and D held: median -8 m (middle half -59 to +0), 30 of 67 within 10 m, 5 higher, 32 lower; Nonlinear split model, one pass: median +1 m (middle half -16 to +35), 18 of 67 within 10 m, 31 higher, 18 lower; Nonlinear split model, one pass, with the minimum-area rule: median +0 m (middle half -17 to +28), 19 of 67 within 10 m, 29 higher, 19 lower. Hollows where either surface has no channel within 300 m are left out (the counts say how many remain).

**Table 7. Area and slope at the channel starts (Addendum 31's rule, read on the lidar).**

| points | inside M&D's Table 1 band | below it | above it | inside the same-width band centred on the mapped heads | below it | above it | zero slope (under 0.005) | no channel within 300 m |
|---|---|---|---|---|---|---|---|---|
| Mapped heads (Steve's picks) | 37 (0.55) | 28 | 2 | 48 (0.72) | 13 | 6 | 0 | 0 |
| Real landscape, area × slope² rule at 876 m² | 51 (0.76) | 9 | 7 | 46 (0.69) | 3 | 18 | 1 | 0 |
| Real landscape, incision-to-diffusion rule calibrated at the mapped heads | 17 (0.25) | 44 | 6 | 22 (0.33) | 32 | 13 | 0 | 0 |
| AD model, share-of-uplift rule (incision at least half of uplift) | 2 (0.03) | 65 | 0 | 5 (0.07) | 62 | 0 | 0 | 0 |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | 23 (0.34) | 38 | 6 | 25 (0.37) | 26 | 16 | 1 | 0 |
| AD model, area × slope² rule at 876 m² | 22 (0.33) | 18 | 27 | 19 (0.28) | 10 | 38 | 1 | 0 |
| Linear split model, self-consistent, K and D held | 42 (0.63) | 10 | 15 | 33 (0.49) | 4 | 30 | 1 | 0 |
| Nonlinear split model, one pass | 39 (0.58) | 21 | 7 | 40 (0.60) | 11 | 16 | 1 | 0 |
| Nonlinear split model, one pass, with the minimum-area rule | 41 (0.61) | 18 | 8 | 42 (0.63) | 8 | 17 | 1 | 0 |
| Real landscape, area × slope² rule at 453 m² | 35 (0.52) | 27 | 5 | 51 (0.76) | 6 | 10 | 0 | 0 |
| AD model, area × slope² rule at 453 m² | 37 (0.55) | 15 | 15 | 25 (0.37) | 12 | 30 | 1 | 0 |

**Figure 3. Do AD's heads fall where the field heads do under a fair rule?**

![Figure 3. Do AD's heads fall where the field heads do under a fair rule?](figures/a33/fig3_area_slope.png)

*How to read.* Each panel plots drainage area (up) against local slope (across) at channel heads, as M&D's (1992) Fig. 4 does; both axes are logarithmic. The same background is in every panel: grey dots are the 63 field heads of M&D's (1989) Table 1; the grey band is the range they define (lines of constant area × slope² through Table 1's 5th and 95th percentiles); orange open circles are the 67 mapped heads read on the 12 m lidar blocks. Filled coloured dots are the panel's own channel starts, one per hollow, read the same way on the lidar. Top row: the real landscape under the two rules. Bottom row: the AD model under its share-of-uplift rule, under the incision-to-diffusion rule calibrated at the mapped heads, and under the split models' area × slope² rule. Dots among the orange circles are starts where the field heads are, which is better; dots below and to the left are starts with too little area for their slope (too far upslope). Starts on a flat of the filled surface (slope under 0.005) are drawn as triangles at the left edge (real landscape, area × slope² rule (876 m²) 1; AD model, incision-to-diffusion rule (new) 1; AD model, area × slope² rule at 876 m² (new) 1).

*What it shows.* Inside M&D's Table 1 band (805 to 2,977 m²): mapped heads alone 37 of 67 (28 below, 2 above); real landscape, area × slope² rule (876 m²) 51 of 67 (9 below, 7 above); real landscape, incision-to-diffusion rule (new) 17 of 67 (44 below, 6 above); AD model, share-of-uplift rule 2 of 67 (65 below, 0 above); AD model, incision-to-diffusion rule (new) 23 of 67 (38 below, 6 above); AD model, area × slope² rule at 876 m² (new) 22 of 67 (18 below, 27 above). Inside the band of the same width centred on the mapped heads' median (465 to 1,719 m²): mapped heads alone 48 (13 below, 6 above); real landscape, area × slope² rule (876 m²) 46 (3 below, 18 above); real landscape, incision-to-diffusion rule (new) 22 (32 below, 13 above); AD model, share-of-uplift rule 5 (62 below, 0 above); AD model, incision-to-diffusion rule (new) 25 (26 below, 16 above); AD model, area × slope² rule at 876 m² (new) 19 (10 below, 38 above).

Observations:

1. **Under the incision-to-diffusion rule the AD model and the real landscape look alike.** Too high 30 against 40; median p 0 m against +23 m; median Δ −9 m with 17 hollows within 10 m, 17 higher and 33 lower. The same holds at 2, 4 and 8 m (too high 30, 35, 34) and at the percentiles (48 against 51 at the 25th; 20 against 19 at the 75th).
2. **The rule's threshold matters far more than the surface.** On the real landscape, moving from the 25th to the 75th percentile of the heads moves the too-high count from 51 to 19 and the median p from +50 m to −45 m. The AD model follows it: 48 to 20, +50 m to −39 m.
3. **Under the incision-to-diffusion rule the starts sit low in area for their slope on both surfaces.** Inside M&D's Table 1 band: real landscape 17 of 67 (44 below), AD model 23 (38 below). Under the area × slope² rule the real landscape has 51 inside.
4. **Under the area × slope² rule the AD model's starts are far downstream.** 58 of 67 retreated; median Δ −101 m; 52 hollows lower than the real landscape by more than 10 m. In the area and slope plot 27 starts are above the Table 1 band (too much area for their slope) and 22 inside. At 453 m² it is still retreated in 35 and too high in 14 (real landscape at 453 m²: 30).
5. **The share-of-uplift row is unchanged from Addendum 29:** too high in 66 of 67, median Δ +107 m, 2 of 67 starts inside the Table 1 band.
6. **On the AD model's own surface the upstream maximum of R at the mapped heads has a median of 254**, so R_cal is 2.2 times it (2.1, 2.2 and 1.4 at 2, 4 and 8 m). The model's own value reaches R_cal at 38 % of the head blocks.

## 5. The all-heads misfit

A surface's heads are the seeds of the rule that made its network, inside the M&D study area. For the share-of-uplift rule, and for the minimum-area row, they are the upper ends of the channel cells on the lidar's 1 m D8. The mapped heads are the 67 Addendum 28 head cells. The distance between two heads is measured along the lidar's 1 m flow paths: down from each to the first cell their paths share. The larger set is the source; every source head is paired with its nearest head of the other set. H is the mean squared distance over the pairs.

**Table 8. All-heads misfit.** Lower is better. "Distinct partners used" is how many heads of the other set are the nearest to at least one source head.

| surface and rule | heads inside the study area | source set | pairs | source heads without a partner | H (m²) | root of H (m) | median distance (middle half) (m) | distinct partners used | other direction: root / median (m) |
|---|---|---|---|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 876 m² | 98 | its own heads | 98 | 0 | 16,390 | **128** | 81 (39 to 146) | 54 | 121 / 52 (0 without a partner) |
| Real landscape, area × slope² rule at 453 m² | 229 | its own heads | 229 | 0 | 27,953 | **167** | 121 (65 to 193) | 64 | 82 / 52 (0 without a partner) |
| Real landscape, incision-to-diffusion rule calibrated at the mapped heads | 360 | its own heads | 360 | 0 | 74,756 | **273** | 181 (121 to 307) | 61 | 104 / 85 (0 without a partner) |
| AD model, share-of-uplift rule (incision at least half of uplift) | 260,634 | its own heads | 260,541 | 93 | 79,902 | **283** | 194 (128 to 302) | 67 | 5 / 4 (0 without a partner) |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | 346 | its own heads | 346 | 0 | 75,131 | **274** | 200 (130 to 296) | 61 | 127 / 98 (0 without a partner) |
| AD model, area × slope² rule at 876 m² | 75 | its own heads | 75 | 0 | 44,645 | **211** | 162 (103 to 203) | 25 | 248 / 207 (0 without a partner) |
| AD model fitted at 2 m, share-of-uplift rule | 409,820 | its own heads | 409,657 | 163 | 73,637 | **271** | 189 (123 to 290) | 67 | 3 / 2 (0 without a partner) |
| AD model fitted at 4 m, share-of-uplift rule | 424,820 | its own heads | 424,647 | 173 | 72,917 | **270** | 187 (122 to 287) | 67 | 3 / 2 (0 without a partner) |
| AD model fitted at 8 m, share-of-uplift rule | 438,089 | its own heads | 437,936 | 153 | 73,251 | **271** | 188 (123 to 289) | 67 | 4 / 2 (0 without a partner) |
| AD model fitted at 2 m, incision-to-diffusion rule (calibrated with its own K and D) | 318 | its own heads | 318 | 0 | 69,504 | **264** | 188 (120 to 293) | 60 | 119 / 94 (0 without a partner) |
| AD model fitted at 4 m, incision-to-diffusion rule (calibrated with its own K and D) | 357 | its own heads | 357 | 0 | 73,890 | **272** | 193 (124 to 282) | 61 | 113 / 89 (0 without a partner) |
| AD model fitted at 8 m, incision-to-diffusion rule (calibrated with its own K and D) | 338 | its own heads | 338 | 0 | 57,461 | **240** | 176 (119 to 261) | 64 | 99 / 79 (0 without a partner) |
| Linear split model, self-consistent, K and D held | 89 | its own heads | 89 | 0 | 41,377 | **203** | 105 (39 to 246) | 40 | 190 / 123 (0 without a partner) |
| Nonlinear split model, one pass | 72 | its own heads | 72 | 0 | 28,115 | **168** | 71 (31 to 161) | 49 | 157 / 79 (0 without a partner) |
| Nonlinear split model, one pass, with the minimum-area rule | 63 | the mapped heads | 67 | 0 | 28,156 | **168** | 90 (36 to 201) | 48 | 153 / 64 (0 without a partner) |

**Table 9. M-1.**

| surface and rule | H (m²) | the real landscape's H under the same rule (m²) | ratio | needed | met |
|---|---|---|---|---|---|
| AD model, share-of-uplift rule (incision at least half of uplift) | 79,902 | 16,390 (Real landscape, area × slope² rule at 876 m²) | **4.88** | at least 2 | yes |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | 75,131 | 74,756 (Real landscape, incision-to-diffusion rule calibrated at the mapped heads) | **1.01** | at least 2 | no |
| AD model, area × slope² rule at 876 m² | 44,645 | 16,390 (Real landscape, area × slope² rule at 876 m²) | **2.72** | at least 2 | yes |
| AD model fitted at 2 m, share-of-uplift rule | 73,637 | 16,390 (Real landscape, area × slope² rule at 876 m²) | **4.49** | at least 2 | yes |
| AD model fitted at 4 m, share-of-uplift rule | 72,917 | 16,390 (Real landscape, area × slope² rule at 876 m²) | **4.45** | at least 2 | yes |
| AD model fitted at 8 m, share-of-uplift rule | 73,251 | 16,390 (Real landscape, area × slope² rule at 876 m²) | **4.47** | at least 2 | yes |
| AD model fitted at 2 m, incision-to-diffusion rule (calibrated with its own K and D) | 69,504 | 74,756 (Real landscape, incision-to-diffusion rule calibrated at the mapped heads) | **0.93** | at least 2 | no |
| AD model fitted at 4 m, incision-to-diffusion rule (calibrated with its own K and D) | 73,890 | 74,756 (Real landscape, incision-to-diffusion rule calibrated at the mapped heads) | **0.99** | at least 2 | no |
| AD model fitted at 8 m, incision-to-diffusion rule (calibrated with its own K and D) | 57,461 | 74,756 (Real landscape, incision-to-diffusion rule calibrated at the mapped heads) | **0.77** | at least 2 | no |
| Linear split model, self-consistent, K and D held | 41,377 | 16,390 (Real landscape, area × slope² rule at 876 m²) | **2.52** | at most 1.5 | no |
| Nonlinear split model, one pass | 28,115 | 16,390 (Real landscape, area × slope² rule at 876 m²) | **1.72** | at most 1.5 | no |
| Nonlinear split model, one pass, with the minimum-area rule | 28,156 | 16,390 (Real landscape, area × slope² rule at 876 m²) | **1.72** | at most 1.5 | no |

**Table 10. Sensitivities.**

| surface and rule | heads inside the study area | source set | pairs | source heads without a partner | H (m²) | root of H (m) | median distance (middle half) (m) | distinct partners used | other direction: root / median (m) |
|---|---|---|---|---|---|---|---|---|---|
| Real landscape, incision-to-diffusion rule at the heads' 25th percentile | 818 | its own heads | 818 | 0 | 73,893 | **272** | 180 (119 to 288) | 65 | 79 / 63 (0 without a partner) |
| Real landscape, incision-to-diffusion rule at the heads' 75th percentile | 151 | its own heads | 151 | 0 | 71,032 | **267** | 184 (126 to 289) | 50 | 171 / 152 (0 without a partner) |
| AD model, incision-to-diffusion rule at the heads' 25th percentile | 784 | its own heads | 783 | 1 | 69,575 | **264** | 189 (124 to 283) | 66 | 77 / 60 (0 without a partner) |
| AD model, incision-to-diffusion rule at the heads' 75th percentile | 165 | its own heads | 165 | 0 | 78,096 | **279** | 190 (134 to 307) | 50 | 170 / 142 (0 without a partner) |
| AD model, area × slope² rule at 453 m² | 150 | its own heads | 150 | 0 | 65,421 | **256** | 173 (99 to 311) | 44 | 187 / 122 (0 without a partner) |

**Table 11. Check: the same with every network's heads taken as the upper ends of its channel cells** (instead of the rule's seeds).

| surface and rule | heads inside the study area | source set | pairs | source heads without a partner | H (m²) | root of H (m) | median distance (middle half) (m) | distinct partners used | other direction: root / median (m) |
|---|---|---|---|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 876 m² | 85 | its own heads | 85 | 0 | 16,717 | **129** | 85 (40 to 158) | 54 | 126 / 54 (0 without a partner) |
| Real landscape, area × slope² rule at 453 m² | 186 | its own heads | 186 | 0 | 28,731 | **170** | 121 (67 to 191) | 64 | 87 / 53 (0 without a partner) |
| Real landscape, incision-to-diffusion rule calibrated at the mapped heads | 334 | its own heads | 334 | 0 | 73,479 | **271** | 178 (121 to 298) | 61 | 107 / 85 (0 without a partner) |
| AD model, share-of-uplift rule (incision at least half of uplift) | 260,634 | its own heads | 260,541 | 93 | 79,902 | **283** | 194 (128 to 302) | 67 | 5 / 4 (0 without a partner) |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | 308 | its own heads | 308 | 0 | 74,046 | **272** | 194 (130 to 295) | 61 | 131 / 111 (0 without a partner) |
| AD model, area × slope² rule at 876 m² | 51 | the mapped heads | 67 | 0 | 63,305 | **252** | 207 (158 to 289) | 25 | 192 / 156 (0 without a partner) |
| AD model fitted at 2 m, share-of-uplift rule | 409,820 | its own heads | 409,657 | 163 | 73,637 | **271** | 189 (123 to 290) | 67 | 3 / 2 (0 without a partner) |
| AD model fitted at 4 m, share-of-uplift rule | 424,820 | its own heads | 424,647 | 173 | 72,917 | **270** | 187 (122 to 287) | 67 | 3 / 2 (0 without a partner) |
| AD model fitted at 8 m, share-of-uplift rule | 438,089 | its own heads | 437,936 | 153 | 73,251 | **271** | 188 (123 to 289) | 67 | 4 / 2 (0 without a partner) |
| AD model fitted at 2 m, incision-to-diffusion rule (calibrated with its own K and D) | 286 | its own heads | 286 | 0 | 69,569 | **264** | 191 (119 to 293) | 60 | 127 / 100 (0 without a partner) |
| AD model fitted at 4 m, incision-to-diffusion rule (calibrated with its own K and D) | 318 | its own heads | 318 | 0 | 70,394 | **265** | 192 (123 to 279) | 61 | 118 / 91 (0 without a partner) |
| AD model fitted at 8 m, incision-to-diffusion rule (calibrated with its own K and D) | 299 | its own heads | 299 | 0 | 56,910 | **239** | 176 (120 to 256) | 64 | 105 / 89 (0 without a partner) |
| Linear split model, self-consistent, K and D held | 58 | the mapped heads | 67 | 0 | 45,108 | **212** | 136 (40 to 256) | 41 | 174 / 58 (0 without a partner) |
| Nonlinear split model, one pass | 67 | its own heads | 67 | 0 | 27,394 | **166** | 73 (36 to 158) | 48 | 160 / 79 (0 without a partner) |
| Nonlinear split model, one pass, with the minimum-area rule | 63 | the mapped heads | 67 | 0 | 28,156 | **168** | 90 (36 to 201) | 48 | 153 / 64 (0 without a partner) |

**Figure 4. How far is each surface's set of heads from the mapped heads?**

![Figure 4. How far is each surface's set of heads from the mapped heads?](figures/a33/fig4_all_heads_misfit.png)

*How to read.* One bar per surface and head rule, the real landscape on top. Left: every head of the larger set (the surface's heads or the 67 mapped heads) is paired with the nearest head of the other set, the distance measured along the lidar's flow paths (down from each head to where their paths first meet); the bar is the root of the mean squared distance over the pairs and the black diamond the median distance. Lower is better. The green dashed line is the real landscape under the area × slope² rule at 876 m². Right: how many heads the surface and rule make inside the M&D study area, on a logarithmic axis; the dashed line is the 67 mapped heads. A surface that makes far more heads than were mapped pays for each of them in the left panel, because its heads are then the set that is paired. Heads are the seeds of the rule; for the share-of-uplift rule and for the minimum-area row they are the upper ends of the channel cells.

*What it shows.* Real landscape, area × slope² rule (876 m²): 98 heads, paired from its own heads, 98 pairs (0 without a partner), root 128 m, median 81 m (other direction: root 121 m); Real landscape, area × slope² rule (453 m²): 229 heads, paired from its own heads, 229 pairs (0 without a partner), root 167 m, median 121 m (other direction: root 82 m); Real landscape, incision-to-diffusion rule: 360 heads, paired from its own heads, 360 pairs (0 without a partner), root 273 m, median 181 m (other direction: root 104 m); AD model, share-of-uplift rule: 260,634 heads, paired from its own heads, 260,541 pairs (93 without a partner), root 283 m, median 194 m (other direction: root 5 m); AD model, incision-to-diffusion rule: 346 heads, paired from its own heads, 346 pairs (0 without a partner), root 274 m, median 200 m (other direction: root 127 m); AD model, area × slope² rule (876 m²): 75 heads, paired from its own heads, 75 pairs (0 without a partner), root 211 m, median 162 m (other direction: root 248 m); AD model at 2 m, share-of-uplift rule: 409,820 heads, paired from its own heads, 409,657 pairs (163 without a partner), root 271 m, median 189 m (other direction: root 3 m); AD model at 4 m, share-of-uplift rule: 424,820 heads, paired from its own heads, 424,647 pairs (173 without a partner), root 270 m, median 187 m (other direction: root 3 m); AD model at 8 m, share-of-uplift rule: 438,089 heads, paired from its own heads, 437,936 pairs (153 without a partner), root 271 m, median 188 m (other direction: root 4 m); AD model at 2 m, incision-to-diffusion rule: 318 heads, paired from its own heads, 318 pairs (0 without a partner), root 264 m, median 188 m (other direction: root 119 m); AD model at 4 m, incision-to-diffusion rule: 357 heads, paired from its own heads, 357 pairs (0 without a partner), root 272 m, median 193 m (other direction: root 113 m); AD model at 8 m, incision-to-diffusion rule: 338 heads, paired from its own heads, 338 pairs (0 without a partner), root 240 m, median 176 m (other direction: root 99 m); Linear split model, self-consistent, K and D held: 89 heads, paired from its own heads, 89 pairs (0 without a partner), root 203 m, median 105 m (other direction: root 190 m); Nonlinear split model, one pass: 72 heads, paired from its own heads, 72 pairs (0 without a partner), root 168 m, median 71 m (other direction: root 157 m); Nonlinear split model, one pass, with the minimum-area rule: 63 heads, paired from the mapped heads, 67 pairs (0 without a partner), root 168 m, median 90 m (other direction: root 153 m).

**Figure 5. What do the heads look like?**

![Figure 5. What do the heads look like?](figures/a33/fig5_heads_two_windows.png)

*How to read.* Two 400 m windows of the 1 m lidar hillshade (light from the upper left, north up), one per row: the two windows that hold the most mapped heads. Orange rings are the mapped heads in every panel. Left: the heads the two rules find on the real landscape. Middle: the AD model's heads under its share-of-uplift rule (small red dots, the upper end of every connected set of channel cells). Right: the AD model's heads under the incision-to-diffusion rule calibrated at the mapped heads (blue squares) and under the area × slope² rule (purple triangles). Heads close to the orange rings, and few heads elsewhere, is better. Only heads inside the M&D study area (black line) are drawn and counted.

*What it shows.* Window 1: 10 mapped heads; real landscape 21 heads under the area × slope² rule and 30 under the incision-to-diffusion rule; AD model 21,300 under the share-of-uplift rule, 37 under the incision-to-diffusion rule and 2 under the area × slope² rule. Window 2: 9 mapped heads; real landscape 8 heads under the area × slope² rule and 32 under the incision-to-diffusion rule; AD model 16,692 under the share-of-uplift rule, 18 under the incision-to-diffusion rule and 28 under the area × slope² rule.

Observations:

1. **The real landscape itself is 128 m (root) from the mapped heads**, with a median pair distance of 81 m. It has 98 heads inside the study area for 67 mapped, and its heads use 54 of the 67 mapped heads as partners.
2. **Order under the area × slope² rule:** real landscape 128 m; the two nonlinear split rows 168 m; linear split 203 m; AD model 211 m. In medians: 81, 71 and 90, 105, 162 m. The nonlinear one-pass model's median (71 m) is below the real landscape's.
3. **The AD model under the area × slope² rule pairs with only 25 of the 67 mapped heads**; in the other direction (each mapped head to its nearest AD head) the root is 248 m, the largest in the table.
4. **Under the share-of-uplift rule the AD model has 260,634 heads** inside the study area (410,000 to 440,000 at 2, 4 and 8 m). Root 283 m, median 194 m. In the other direction the root is 5 m: every mapped head has an AD head beside it. 93 of its heads have no partner (their flow paths leave the domain without meeting a mapped head's path).
5. **Under the incision-to-diffusion rule the real landscape (273 m) and the AD model (274 m) are the same**, and both are about as far as the share-of-uplift row. The percentiles do not change this (264 to 279 m).
6. **A root near 270 m with a median near 190 m is what many heads spread over the slopes give.** The three AD rows with hundreds or hundreds of thousands of heads, and the real landscape under the incision-to-diffusion rule, all fall at 240 to 283 m.
7. **Seeds against upper ends** (Table 11) changes little except for the AD model under the area × slope² rule (root 211 m with 75 seeds; 252 m with 51 upper ends, the mapped heads then being the source) and the linear split model (203 to 212 m). In Figure 5, window 2, that rule's seeds on the AD surface line up along a valley: they are blocks beside a channel that is already traced, not separate heads.
8. **On the maps** the incision-to-diffusion rule's heads are scattered over the slopes on both surfaces, not gathered at the hollows.

## 6. The planner's expectations

| expectation | result | held |
|---|---|---|
| R_cal is several times larger than R on AD's own surface near the mapped heads | 2.2 times the median (1.4 at 8 m) | partly: larger, by about 2 |
| R-1 holds | median p +23 m; too high 40 of 67 | no |
| R-2 holds at every spacing and percentile | holds at none: −0.15 at 1 m; −0.15 to +0.07 elsewhere | no |
| R-3 holds | too high 5 of 67 against 16; the AD model retreats instead (Δ −101 m) | no |
| AD makes far more heads than were mapped, so its H is much larger than its one-per-hollow scores suggested | 260,634 heads under its own rule; H 4.9 × the real landscape's | yes for that rule; under the area × slope² rule it makes 75 |
| M-1 holds | AD clause fails for the incision-to-diffusion rule (0.8 to 1.0 ×); split clause fails (1.7, 1.7, 2.5 ×) | no |

## 7. What the evidence supports and where it is weak

**Supported by the observations.**

1. Under its own share-of-uplift rule the AD model puts a channel almost everywhere; this is unchanged, and the all-heads misfit now counts it (4.9 ×).
2. Under the split models' rule the AD model does not start its channels where the field heads are: too far downstream in most hollows, 2.7 × the real landscape's all-heads misfit, and its starts are off M&D's band on the high-area side.
3. The incision-to-diffusion rule calibrated at the mapped heads does not separate the AD model from the real landscape, at any spacing or percentile.
4. The split models are closer to the mapped heads than the AD model under the shared rule, but not within 1.5 × of the real landscape.

**Interpretation.**

1. **The calibrated rule fails as a head rule before it reaches the AD model.** R-1 is the test of the rule, and it fails: on the real landscape the rule is too high in 40 of 67 hollows and makes five times the mapped number of heads. So R-2 failing is not evidence that the AD model's heads are in the right place. It is evidence that this rule cannot tell.
2. **Why, as far as these numbers show.** R has curvature in the denominator, so it is largest where the 12 m surface is nearly planar, on any slope with area above it. The rule takes the upstream maximum, so one such block upslope sets the value for everything below it; at 90 % of the heads the calibrated value comes from upslope. On a steady AD surface R_cal corresponds to incision at 99.8 % of uplift, which is again the place where curvature changes sign. The AD surface was fitted to this topography, so its 12 m curvature changes sign in about the same places as the lidar's. I did not test this by a separate measure of where curvature changes sign; it is the reading that fits Tables 1 to 6 and Figure 5.
3. **R-3 as written tests the wrong direction.** The AD surface is smoother than the lidar near the heads, so area × slope² reaches 876 m² only far down the valley. "Too high" cannot see that; Δ and the all-heads misfit do.
4. **The all-heads misfit is dominated by head count and by the tail.** The real landscape's own 128 m is large against the 10 m tolerances of the per-hollow scoring, because flow-path distance between heads in neighbouring hollows runs down to their confluence and back. Ratios near 1.7 between surfaces with 63 to 98 heads rest on a few tens of far pairs.

**Where this is weak.**

- The incision-to-diffusion rule was applied as the directive defines it (absolute curvature, upstream maximum, 12 m). A version that uses only concave blocks, or R at the block instead of its upstream maximum, could behave differently; neither was run.
- The 12 m quantities are not the 1 m model terms: K A^m S on 12 m blocks with 12 m D8 area is not the AD model's incision, so "99.8 % of uplift" is exact only for an ideal steady surface.
- The AD surfaces at 2, 4 and 8 m were put on the 1 m box cell by cell before the 12 m rule; at 8 m a 12 m block averages unequal parts of coarse cells.
- For the share-of-uplift rule there is no real-landscape counterpart, so its M-1 ratio uses the real landscape at 876 m².
- The pairing rule switches source set at 67 heads; the minimum-area row (63 heads) is paired from the mapped heads and its neighbours from the model's heads. Table 8 gives both directions for every row.
- Seeds are not always separate heads (observation 7 of section 5); Table 11 is the check.
- Four mapped heads have no calibration value.

## 8. Decisions needed

1. **Whether the incision-to-diffusion rule goes in the paper, and as what.** As defined it does not work on the real landscape, so it cannot be offered as AD's fairest rule. Options: (a) report it as tried, with R-1 failing, and keep the share-of-uplift and area × slope² rows; (b) try one variant chosen on physical grounds before any result, for instance R at concave blocks only. I recommend (a) unless George has a specific variant in mind; this is his request and his call.
2. **How to word the AD result under the split models' rule.** The planned reading ("too high") does not hold; the finding is that AD's heads are too far downstream (median 101 m below the real landscape's, 2.7 × the all-heads misfit). I recommend stating it that way and replacing R-3's test with Δ and the all-heads misfit.
3. **Whether the all-heads misfit is a headline number.** It orders the surfaces sensibly under one rule, but the real landscape's own value is 128 m and the split models miss the 1.5 × mark. If it is kept, say which head definition (seeds or upper ends) and which statistic (root or median) is primary; they do not change the order.
4. **The AD share-of-uplift head count.** 260,634 heads is the upper end of every connected patch of channel cells, most of them single cells. Say if a minimum patch size should be applied before it is quoted.
5. **Addenda 30 and 31** are still untracked in the working tree.

## 9. Appendices

### A. Rules and verdicts

Fixed in `a33_common.py` before any result.

| reading | rule | value | verdict |
|---|---|---|---|
| **R-1** | under the incision-to-diffusion rule the real landscape's median p is within ±15 m | +23 m (at the 25th percentile +50 m; at the 75th −45 m) | **does not hold** |
| **R-2** | under that rule at 1 m, AD's too-high share exceeds the real landscape's by at least 0.3 | 30 against 40 of 67: −0.15 (−0.16 and −0.13 at 5 and 15 m tolerance) | **does not hold** |
| R-2 at 2, 4, 8 m | same | −0.15, −0.07, −0.09 | does not hold |
| R-2 at the 25th and 75th percentiles (1 m) | same | −0.04, +0.01 | does not hold |
| **R-3** | the same test with the area × slope² rule at 876 m² | 5 against 16 of 67: −0.16 (at 453 m²: 14 against 30, −0.24) | **does not hold** |
| **M-1**, AD clause | AD's H at least 2 × the real landscape's under the same rule, every rule | share of uplift 4.9 (4.5 at 2, 4, 8 m); area × slope² 2.7; incision-to-diffusion 1.0 (0.9, 1.0, 0.8) | **does not hold** (fails for the incision-to-diffusion rule) |
| **M-1**, split clause | H at most 1.5 × the real landscape's at 876 m² | linear 2.5; nonlinear one pass 1.7; with the minimum-area rule 1.7 | **does not hold** |

### B. Figures

All five were rendered and looked at. Changed after the first render, presentation only: Figure 4 (axis labels of the two panels overlapped); Figure 5 (the share-of-uplift heads hid everything, so they have their own column and smaller dots, and the mapped heads have a white edge; then more space between the rows). No number changed. Files in `reports/v2/figures/a33/`.

### C. Per-hollow table

| hollow | upstream maximum of R at the head block (lidar) | real landscape p, area × slope² rule (m) | real landscape p, incision-to-diffusion rule | AD model p, share-of-uplift rule (class; Δ) | AD model p, incision-to-diffusion rule (class; Δ) | AD model p, area × slope² rule (class; Δ) |
|---|---|---|---|---|---|---|
| 1 | 179 | -11 | +81 | +125 (too high; +136) | -39 (within the fill; -119) | -199 (retreated; -188) |
| 2 | 569 | +28 | +142 | +151 (too high; +124) | +85 (too high; -57) | -189 (retreated; -217) |
| 3 | 1,125 | -5 | +90 | +125 (too high; +130) | +71 (too high; -20) | -182 (retreated; -177) |
| 4 | 40.1 | -81 | -44 | +58 (too high; +139) | -12 (within the fill; +32) | -240 (retreated; -159) |
| 5 | 344 | -33 | -77 | +76 (too high; +108) | +74 (too high; +152) | -77 (retreated; -45) |
| 6 | 14,984 | +0 | +140 | +150 (too high; +150) | +137 (too high; -3) | -70 (within the fill; -70) |
| 7 | 820 | -23 | +91 | +104 (too high; +126) | +0 (at the head; -91) | -133 (retreated; -110) |
| 8 | 79.6 | -46 | +26 | +171 (too high; +217) | +132 (too high; +107) | -143 (retreated; -97) |
| 9 | 286 | -20 | -20 | +50 (too high; +70) | -20 (within the fill; +0) | -52 (retreated; -32) |
| 10 | 877 | +66 | +20 | +159 (too high; +93) | +140 (too high; +120) | -140 (retreated; -206) |
| 11 | 2,069 | -13 | +0 | +43 (too high; +56) | -13 (within the fill; -13) | -139 (retreated; -127) |
| 12 | 841 | -9 | +22 | +58 (too high; +67) | +22 (too high; +0) | -137 (retreated; -128) |
| 13 | 278 | -36 | -32 | +66 (too high; +102) | +62 (too high; +93) | -186 (retreated; -150) |
| 14 | 9,874 | -154 | -113 | +26 (too high; +180) | -154 (retreated; -41) | -182 (retreated; -28) |
| 15 | 8,155 | +140 | +192 | +205 (too high; +65) | +187 (too high; -5) | -73 (retreated; -213) |
| 16 | 1,344 | -62 | +45 | +46 (too high; +108) | -3 (at the head; -48) | -71 (retreated; -8) |
| 17 | 7,123 | +43 | +141 | +180 (too high; +136) | +144 (too high; +3) | -46 (retreated; -89) |
| 18 | 1,327 | +23 | +110 | +114 (too high; +90) | +59 (too high; -51) | -187 (retreated; -210) |
| 19 | 234 | +44 | +91 | +151 (too high; +107) | -82 (retreated; -173) | -89 (retreated; -132) |
| 20 | 1,815 | -33 | +38 | +80 (too high; +113) | +35 (too high; -4) | -110 (retreated; -77) |
| 21 | 6,172 | +0 | +136 | +138 (too high; +138) | +62 (too high; -74) | -129 (retreated; -129) |
| 22 | 79.5 | +22 | -75 | +70 (too high; +48) | +25 (too high; +100) | -131 (retreated; -153) |
| 23 | 503 | +34 | -90 | +68 (too high; +34) | +0 (at the head; +90) | -96 (retreated; -130) |
| 24 | 152 | -38 | -38 | +40 (too high; +78) | -38 (retreated; +0) | -60 (retreated; -21) |
| 25 | 61.6 | -27 | +31 | +68 (too high; +95) | -21 (within the fill; -52) | -82 (retreated; -55) |
| 26 | – | -108 | -65 | +32 (too high; +140) | -108 (retreated; -43) | -108 (retreated; +0) |
| 27 | – | -36 | +23 | +79 (too high; +116) | -36 (retreated; -60) | -178 (retreated; -142) |
| 28 | 320 | -55 | -55 | +85 (too high; +140) | -55 (retreated; +0) | -55 (retreated; +0) |
| 29 | 157 | -32 | -82 | +27 (too high; +59) | -82 (retreated; +0) | -272 (retreated; -240) |
| 30 | – | -32 | -45 | +48 (too high; +80) | -45 (retreated; +0) | -227 (retreated; -195) |
| 31 | 81.5 | +13 | +15 | +63 (too high; +50) | +15 (too high; +0) | -165 (retreated; -178) |
| 32 | 346 | +33 | +97 | +102 (too high; +68) | +79 (too high; -19) | -163 (retreated; -197) |
| 33 | 334 | -43 | -20 | +62 (too high; +106) | -7 (at the head; +13) | -137 (retreated; -94) |
| 34 | 2,350 | -7 | +41 | +99 (too high; +107) | +98 (too high; +57) | -165 (retreated; -158) |
| 35 | 23,887 | +13 | +106 | +108 (too high; +95) | +87 (too high; -19) | -198 (retreated; -211) |
| 36 | 753 | -20 | +81 | +123 (too high; +143) | +53 (too high; -29) | -112 (retreated; -92) |
| 37 | 549 | -133 | -48 | +81 (too high; +215) | -11 (within the fill; +37) | -133 (retreated; +0) |
| 38 | 1,308 | -93 | +23 | +45 (too high; +138) | +32 (too high; +8) | -164 (retreated; -71) |
| 39 | 613 | -9 | +34 | +51 (too high; +60) | -70 (retreated; -104) | -161 (retreated; -152) |
| 40 | 768 | +0 | +67 | +93 (too high; +93) | +89 (too high; +22) | -173 (retreated; -173) |
| 41 | 780 | -14 | +0 | +119 (too high; +133) | -88 (retreated; -88) | +118 (too high; +133) |
| 42 | 39.4 | -4 | -4 | +35 (too high; +40) | -4 (at the head; +0) | -4 (at the head; +0) |
| 43 | 359 | -52 | +14 | +63 (too high; +115) | -73 (within the fill; -87) | -153 (within the fill; -101) |
| 44 | 301 | +0 | +45 | +81 (too high; +81) | -85 (retreated; -131) | -137 (retreated; -137) |
| 45 | 149 | +38 | +16 | +121 (too high; +83) | +91 (too high; +75) | -135 (retreated; -173) |
| 46 | 85.5 | -105 | -45 | +88 (too high; +193) | -105 (retreated; -60) | -105 (retreated; +0) |
| 47 | – | -21 | +29 | +62 (too high; +83) | -21 (within the fill; -50) | -55 (retreated; -34) |
| 48 | 196 | +20 | -37 | +76 (too high; +56) | +72 (too high; +109) | +76 (too high; +56) |
| 49 | 1,083 | -57 | +48 | +105 (too high; +162) | -57 (retreated; -104) | -57 (retreated; +0) |
| 50 | 905 | -33 | +148 | +150 (too high; +183) | -82 (retreated; -230) | -94 (retreated; -61) |
| 51 | 2,379 | -32 | +45 | +52 (too high; +84) | +12 (too high; -33) | -32 (within the fill; +0) |
| 52 | 1,247 | +90 | +89 | +189 (too high; +99) | -62 (retreated; -150) | -62 (retreated; -152) |
| 53 | 4,311 | -46 | +0 | +62 (too high; +108) | +0 (at the head; +0) | -104 (retreated; -58) |
| 54 | 1,606 | -130 | +128 | +129 (too high; +259) | +100 (too high; -27) | -176 (retreated; -46) |
| 55 | 1,603 | -104 | +83 | +104 (too high; +208) | +47 (too high; -36) | -180 (retreated; -77) |
| 56 | 150 | -53 | -49 | +38 (too high; +91) | -49 (retreated; +0) | -216 (retreated; -163) |
| 57 | 139 | -93 | -7 | +56 (too high; +148) | -7 (at the head; +0) | -256 (retreated; -163) |
| 58 | 278 | +20 | +39 | +150 (too high; +130) | +29 (too high; -10) | -102 (retreated; -122) |
| 59 | 389 | -121 | -12 | +51 (too high; +173) | -21 (within the fill; -9) | -178 (retreated; -57) |
| 60 | 3,026 | -13 | +79 | +93 (too high; +106) | +64 (too high; -15) | -251 (retreated; -238) |
| 61 | 123 | -32 | -59 | +62 (too high; +94) | +29 (too high; +87) | -195 (retreated; -163) |
| 62 | 594 | -28 | +39 | +75 (too high; +103) | +0 (at the head; -39) | +69 (too high; +97) |
| 63 | 593 | -24 | +14 | +50 (too high; +74) | +25 (too high; +12) | +49 (too high; +73) |
| 64 | 381 | -8 | -11 | +99 (too high; +107) | -65 (retreated; -54) | +86 (too high; +94) |
| 65 | 128 | -85 | -85 | +0 (at the head; +85) | -41 (retreated; +44) | -85 (retreated; +0) |
| 66 | 3,966 | +13 | +79 | +104 (too high; +91) | -1 (at the head; -81) | -191 (retreated; -204) |
| 67 | 207 | -139 | -66 | +140 (too high; +279) | -37 (within the fill; +29) | -139 (retreated; +0) |

### D. Head counts per surface

| surface and rule | threshold | heads the rule finds (domain) | heads inside the study area | upper ends of the channel set (domain) | channel cells (domain) |
|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 876 m² | 876 | 131 | 98 | 114 | 20,472 |
| Real landscape, area × slope² rule at 453 m² | 453 | 312 | 229 | 257 | 31,507 |
| Real landscape, incision-to-diffusion rule calibrated at the mapped heads | 569 | 610 | 360 | 548 | 58,407 |
| Real landscape, incision-to-diffusion rule at the heads' 25th percentile | 202 | 1,297 | 818 | 1,078 | 89,694 |
| Real landscape, incision-to-diffusion rule at the heads' 75th percentile | 1,335 | 274 | 151 | 255 | 37,037 |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | 569 | 544 | 346 | 479 | 51,486 |
| AD model, incision-to-diffusion rule at the heads' 25th percentile | 202 | 1,239 | 784 | 992 | 81,792 |
| AD model, incision-to-diffusion rule at the heads' 75th percentile | 1,335 | 259 | 165 | 237 | 32,981 |
| AD model fitted at 2 m, incision-to-diffusion rule (calibrated with its own K and D) | 308 | 478 | 318 | 420 | 46,480 |
| AD model fitted at 2 m, incision-to-diffusion rule at the heads' 25th percentile | 109 | 1,103 | 729 | 897 | 76,606 |
| AD model fitted at 2 m, incision-to-diffusion rule at the heads' 75th percentile | 724 | 212 | 135 | 192 | 28,296 |
| AD model fitted at 4 m, incision-to-diffusion rule (calibrated with its own K and D) | 161 | 526 | 357 | 469 | 49,721 |
| AD model fitted at 4 m, incision-to-diffusion rule at the heads' 25th percentile | 57 | 1,253 | 832 | 991 | 80,793 |
| AD model fitted at 4 m, incision-to-diffusion rule at the heads' 75th percentile | 378 | 228 | 158 | 210 | 31,745 |
| AD model fitted at 8 m, incision-to-diffusion rule (calibrated with its own K and D) | 96.7 | 509 | 338 | 449 | 48,207 |
| AD model fitted at 8 m, incision-to-diffusion rule at the heads' 25th percentile | 34.3 | 1,208 | 827 | 975 | 81,591 |
| AD model fitted at 8 m, incision-to-diffusion rule at the heads' 75th percentile | 227 | 229 | 152 | 216 | 32,497 |
| AD model, area × slope² rule at 876 m² | 876 | 138 | 75 | 91 | 19,059 |
| AD model, area × slope² rule at 453 m² | 453 | 258 | 150 | 168 | 27,683 |
| Nonlinear split model, one pass | 876 | 110 | 72 | 102 | 22,427 |
| Linear split model, self-consistent, K and D held | 876 | 153 | 89 | 104 | 19,836 |
| Nonlinear split model, one pass, with the minimum-area rule | 876 | – | 63 | 94 | 21,143 |
| AD model, share-of-uplift rule (incision at least half of uplift) | 0.5 | – | 260,634 | 410,918 | 2,191,723 |
| AD model fitted at 2 m, share-of-uplift rule | 0.5 | – | 409,820 | 629,553 | 2,466,889 |
| AD model fitted at 4 m, share-of-uplift rule | 0.5 | – | 424,820 | 650,112 | 2,650,031 |
| AD model fitted at 8 m, share-of-uplift rule | 0.5 | – | 438,089 | 668,525 | 2,771,300 |

### E. Run ids and files

- This addendum: `20261207T181354Z_a33_ttv_ad_heads_all_heads` (`heads/` `rules.json` the calibration and network records; `ratio.npz` R and its upstream maximum on the 12 m grid; `masks.npz`, `seeds.npz` every network and its heads; `score.json`, `per_hollow.parquet`; `points.parquet`, `bands.json`; `misfit.json`, `dist_<row>.npy` the distance of every head to every mapped head; `post/` `tables.md`, `captions.json`).
- Read from earlier runs: Addendum 32 (pass-1 network), 31 (band table), 29 (scoring, upper hollows, 453 m²), 28 (head cells, paths, stored networks, the linear loop's pass surfaces), 27 (head rule, lidar 12 m blocks), 26 (AD at 2, 4, 8 m; nonlinear surface), 23 (domain, AD at 1 m).
- Scripts: `reports/v2/scripts/a33_common.py`, `a33_heads.py`, `a33_figs.py`, `a33_tables.py`.

### F. Slurm accounting

All on `serc`, no account flag, 2 CPUs at a time.

| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |
|---|---|---|---|---|---|---|---|---|
| 55037226 | a33_tests_start | COMPLETED | 00:04:27 | 01:00:00 | 2 | 0.148 | 1.2 GB | ruff, mypy, full test suite |
| 55037811 | a33_heads | COMPLETED | 00:01:16 | 00:20:00 | 2 | 0.042 | 3.1 GB | calibration, networks, scoring, band count, all-heads misfit (estimate 10 min) |
| 55037998 | a33_post | COMPLETED | 00:00:30 | 00:08:00 | 2 | 0.017 | 0.8 GB | five figures and the tables (estimate 3 min) |
| 55038430 | a33_figs45 | COMPLETED | 00:00:33 | 00:04:00 | 2 | 0.018 | 1.3 GB | Figures 4 and 5 again |
| 55038954 | a33_fig5 | COMPLETED | 00:00:32 | 00:04:00 | 2 | 0.018 | – | Figure 5 again (row spacing) |

Core-hours: **0.24**. My estimates were several times too long: the computation took 76 s against an estimated 10 min. One small read of the stored calibration record (67 rows) ran on a login node.

### G. Every choice made

Items 1 to 12 were fixed in the code before any result; 13 to 15 after looking at figures or results, and change no reading.

1. **Curvature**: the 5-point stencil on the filled 12 m surface (the surface the rule's area and slope come from), not on the unfilled block means.
2. **Blocks without R**: no donor block (the slope rule is undefined), or a missing 4-neighbour. They never start a channel and pass the upstream maximum through.
3. **Non-positive slope** counts as zero, as for area × slope². **Zero curvature** gives R = +∞ (none occurred inside the study area).
4. **R_cal**: the median of the upstream maximum at the block holding each Addendum 28 head cell; the 25th and 75th percentiles of the same values for the sensitivities.
5. **Other spacings**: R_cal × (K ÷ D at that spacing) ÷ (K ÷ D at 1 m), which is the recalibration the directive asks for, since R on the lidar is proportional to K ÷ D. The real landscape's network under the rule is then the same at every spacing.
6. **AD surfaces at 2, 4, 8 m**: put on the 1 m box cell by cell, then the same 12 m rule.
7. **References**: each incision-to-diffusion row against the real landscape under that rule at the same percentile. The area × slope² row at 453 m²: too-high count against the real landscape at 453 m², Δ against the real landscape at 876 m² as the directive says.
8. **Heads for the misfit**: the rule's seeds inside the study area; for the share-of-uplift rule and the minimum-area row, the upper ends of the channel cells. The linear split model's seeds were recomputed from the stored surface of pass 19 and reproduce its stored network exactly (asserted), as do the real landscape's and the nonlinear one-pass model's.
9. **Mapped heads for the misfit**: the Addendum 28 head cells (the largest-area cell beside each pick), so that they lie on the flow paths.
10. **Flow-path distance**: paths end where they leave the domain; a head on the other's path is at the path length between them.
11. **Pairing**: the larger set is the source; with equal numbers, the model's heads. Each source head makes one pair with its nearest partner; a partner can be used many times.
12. **M-1 for the share-of-uplift rule**: against the real landscape at 876 m².
13. **The share of uplift that a value of R corresponds to** (Table 1), R ÷ (1 + R), was added when the size of R_cal was seen.
14. **The check of where the calibrated value comes from** (section 3: upstream or at the block, sign of curvature) was added after the results.
15. **Figure 5's windows**: the two non-overlapping 400 m windows on a 100 m lattice that hold the most mapped heads (10 and 9), chosen by that rule in the code.
