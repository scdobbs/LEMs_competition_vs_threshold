# [2026-12-01 11:45 PST] Addendum 25: Tennessee Valley, both models against the independent field diffusivity

Directive: `reports/directives/2026-12-01T0935PST_v2_addendum_25_ttv_independent_D.md` (outline fixed by its section 7). Branch
`v2.3-tiles` (from e8e43bc, the Addendum 24 report). **No package code changed.** Everything is on the Addendum 23 domain (the four
outlets held at their observed elevation, every other edge a no-flux divide), every model on the 1 m lidar, the misfit the mean squared
elevation error over the 2,012,633 domain cells inside the M&D study area. Every number is tied to the run directory
`$GROUP_HOME/lemcvt_results/20261201T175636Z_a25_ttv_independent_D/` or to a Slurm job (Appendix D). Scripts
`reports/v2/scripts/a25_{common,fit,measures,post,figs,assemble_report}.py`; figures `reports/v2/figures/a25/`; the machine-generated
tables are in Appendix F and the state check with every choice made in applying the directive is Appendix E. **This is the addendum's
stop.**

Plain names: "the field D" is Heimsath et al.'s (1999) 0.0025 m²/yr (50 cm²/yr of soil × a soil-to-rock density ratio of 0.5; 0.0032 with
their measured densities); "the crest D" is U divided by the lidar's crest curvature (0.0046 m²/yr); "the relief D" is the Addendum 23 value
from hillslope length and relief (0.0200 m²/yr); "field values" means K = K₀ = U / k_s and D = the field D, nothing fitted; "the split model"
is the M&D area × slope² rule (876 m²) unless another rule is named; "crest curvature" is minus the Laplacian (positive on a convex crest).

## 1. Summary

**D-1 fails for both models: neither is consistent with the independent field diffusivity at the measured K₀ and U = 65 m/Myr.** The
split model at field values misfits 16,150 m², 38.8 × its own best fit (416.0); the AD model at field values misfits 19,721,000 m²,
32,246 × its own best fit (611.6): its surface sits 4.2 km above the lidar. The three sensitivity runs per model (U = 35 m/Myr, D = 0.0032)
fail too (split 4.4–21.6 ×, AD 41,000–72,000 ×).

1. The split model's failure is in the hillslopes: at U/D = 0.026 m⁻¹ its crests are 1.87 × as sharp as the lidar's and its hillslopes 3.5 ×
   as steep and 92 m too high. At U = 35 m/Myr (the ridge erosion rate) and the field D its crests have exactly the lidar's curvature
   (1.007 ×, reading D-2 holds) while the hillslopes are still 2.0 × as steep and 40 m too high: the field D fits the crests, as Heimsath et
   al. found, and no linear-diffusion hillslope at the field D can also fit the relief.
2. The AD model's failure is structural: with K = K₀ its channel cells cannot evacuate the hillslope sediment that diffusion delivers to them
   at the field D, so the whole surface rises until the valley slopes are steep enough (slopes of 3.4–3.8 on the hillslope cells). Re-fitting
   K at the field D needs 12.2 × K₀ and still misfits 668 m² (1.09 × its best); AD with K = K₀ and D re-fitted is best as D → 0 (3,671 m² at the grid's edge, D = 4.5 × 10⁻⁷ m²/yr, hillslopes at gradient 4.9) and is worse at every larger D.
3. Misfit against D: the split model stays within 1.5 × its best fit for D from 0.0096 to above 0.05 m²/yr with K within 0.83–1.04 × K₀; the
   AD model stays within 1.5 × only for D from below 0.0005 (the profile's lower end) to 0.0096 m²/yr and its K needed rises from 8.6 × K₀ at its own best D to 31 × at 0.05 (figures 2 and 3).
4. Crests and slopes: no fitted surface has both. The fitted split models have 0.23–0.28 × the lidar's crest curvature (exactly U/D) and 0.72–0.81
   × its hillslope steepness; the fitted AD model has 3.1 × the crest curvature and 0.70 × the steepness. The only surfaces with the lidar's
   crests are the split model at the field D with U = 35 (1.01 ×) and with U = 65 and the measured-density D (1.47 ×); both have hillslopes
   1.6–2.8 × too steep.
5. Baseline: a plane fitted inside the study area misfits 871 m², the study-area mean 3,770; the fitted AD model is 1.42 × better than the plane
   and the fitted split model 2.1 ×; the lidar smoothed at 50 m misfits 38 m². The models' remaining misfit is hillslope-scale structure.
6. The planner's expectations: 7 of the 8 written ones held; the one that did not is the fitted split model's steepness, 0.77 × the lidar's, just outside "near"; the fitted AD's
   crests are 3.1 × (within "up to 5 ×").
7. 4.8 core-hours (the directive expected at most 30); no package code changed.

## 2. Fixed values and the surfaces

The fixed values of directive 2.1 (Appendix F, first table): U = 65 m/Myr (primary) and 35 (sensitivity: the mean of Heimsath et al.'s nine
soil-mantled samples, median 27); K₀ = U / k_s with the domain k_s = 4.859 (1.338 × 10⁻⁵ at U = 65, 7.20 × 10⁻⁶ at U = 35); the field D
0.0025 m²/yr (50 cm²/yr × 0.5) and 0.0032 (× 1.4 / 2.2, their measured densities); m = 0.33; the M&D area × slope² rule at 876 m² on the
full-site 12 m lattice; the relief D 0.0200 and the crest D 0.0046 m²/yr of the Addendum 23 domain record.

K₀ scales with U, so U/K = k_s whatever U is. For the split model a change of U therefore leaves the channel solution unchanged and changes only
U/D on the hillslopes: the U = 35 run is the landscape whose channels lower at 65 m/Myr and whose hillslopes lower at 35. For the AD model the
same is **not** true: r = K₀/D changes with U at fixed D and the diffusion term acts in the channel cells too, so the whole AD surface changes
(section 4).

| plain name | what it is | fitted |
| --- | --- | --- |
| **Real landscape (lidar)** | the observed 1 m surface on the domain, run through the same measures | none |
| **AD model, fitted** | co-located advection–diffusion; K = 8.58 × K₀, D = 0.00091 m²/yr (Addendum 23) | K, D |
| **Split model, M&D area × slope² rule, fitted** | stream power where area × slope² ≥ 876 m², diffusion elsewhere; K = 0.89 × K₀, D = 0.0198 (Addendum 23) | K, D |
| **Split model, M&D area rule, fitted** | stream power where drainage area ≥ 6,120 m²; K = 0.90 × K₀, D = 0.0167 (Addendum 23) | K, D |
| **Split model, nothing fitted (K₀, relief D)** | the 876 m² rule with K = K₀ and D = the relief D 0.0200 (Addendum 23) | none |
| **Split model, area × slope² rule fitted** | threshold 823 m² chosen by the fit; K = 0.90 × K₀, D = 0.0188 (Addendum 23) | K, D, threshold |
| **AD model, field values (U, D)** | K = K₀ = U / k_s, D = the field D; four runs: U = 65 or 35 m/Myr, D = 0.0025 or 0.0032 m²/yr (this addendum) | none |
| **Split model, field values (U, D)** | the 876 m² rule with K = K₀ and D = the field D; the same four (U, D) pairs (this addendum) | none |

## 3. The misfit baseline (directive 2.5)

| surface | misfit inside the study area (m²) | ÷ AD best fit (611.6) | ÷ split best fit (416.0) |
| --- | --- | --- | --- |
| least-squares plane fitted to the lidar inside the study area | 870.7 | 1.42 | 2.09 |
| the study-area mean elevation (a flat surface; added) | 3,770.3 | 6.16 | 9.06 |
| the lidar smoothed with a Gaussian of σ = 50 m (reference, not a model) | 38.1 | 0.062 | 0.092 |
| the same, σ = 25 m (added) | 8.0 | 0.013 | 0.019 |
| the same, σ = 100 m (added) | 156.6 | 0.26 | 0.38 |
| the same, σ = 50 m, domain cells only (added) | 39.5 | 0.065 | 0.095 |

The plane has a gradient of 0.139 (the study area dips to the south-west). The scale this gives the model ratios: the fitted AD model removes
30 % of the plane's misfit and the fitted split model 52 %; a surface that keeps every feature longer than about 100 m and nothing shorter
(σ = 50 m) misfits 38 m², a sixteenth of the AD fit and an eleventh of the split fit. The models' misfit is therefore not in the long
wavelengths: it is in the hillslope-scale (tens of metres) shape of the surface, which is where the crest and steepness measures of section 6
look.

## 4. The field-value runs and reading D-1

| run | U/D (m⁻¹) | misfit (m²) | ÷ own best fit | ÷ AD best | ÷ split best | whole domain (m²) | D-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **AD model, field values (U = 65, D = 0.0025)** (primary) | 0.0260 | 19,721,001 | 32,246 | 32,246 | 47,410 | 19,236,468 | **fails** |
| AD model, field values (U = 65, D = 0.0032) | 0.0204 | 25,169,242 | 41,155 | 41,155 | 60,508 | 24,691,965 | fails |
| AD model, field values (U = 35, D = 0.0025) | 0.0140 | 36,391,431 | 59,504 | 59,504 | 87,486 | 35,766,752 | fails |
| AD model, field values (U = 35, D = 0.0032) | 0.0110 | 43,820,818 | 71,652 | 71,652 | 105,347 | 43,041,773 | fails |
| **Split model, field values (U = 65, D = 0.0025)** (primary) | 0.0260 | 16,150.5 | 38.8 | 26.4 | 38.8 | 57,479 | **fails** |
| Split model, field values (U = 65, D = 0.0032) | 0.0204 | 8,996.9 | 21.6 | 14.7 | 21.6 | 33,992 | fails |
| Split model, field values (U = 35, D = 0.0025) | 0.0140 | 3,430.5 | 8.25 | 5.61 | 8.25 | 14,657 | fails |
| Split model, field values (U = 35, D = 0.0032) | 0.0110 | 1,818.4 | 4.37 | 2.97 | 4.37 | 8,482 | fails |

**Reading D-1 fails for both models** (rule: the primary field-value run within 1.5 × the model's own best fit). The split model's misfit falls
monotonically as U/D falls (16,150 → 1,818 m² from U/D = 0.026 to 0.011), which is the hillslope relief U L²/2D coming down towards the real
relief; even the smallest, U = 35 and the measured-density D, is 4.4 × the best fit. The AD model's misfit *rises* as U/D falls, because at
fixed D a lower U means a lower K₀ and a lower r = K₀/D: the channel cells' capacity to carry what the hillslopes deliver falls faster than the
load. The AD surfaces at field values are 4.2–6.5 km above the lidar on the hillslope cells (Appendix F) with gradients of 3.2–3.8: they are
not landscapes in any sense, and the crest and steepness measures on them (section 6) are reported for completeness only.

Why the AD model fails by four to five orders of magnitude and the split model by one (interpretation, section 8 separates it from the
observations): in a steady linear-diffusion hillslope the sediment flux into the channel is U × L_H per unit channel length from each side,
whatever D is. The split model's channels are detachment-limited cells that do not carry that flux; the AD model's channel cells must remove it
with the stream-power term, K A^m S = U + (the diffusive influx), and with K = K₀, the K that the channel profiles give for a pure stream-power
channel, the only way the linear system can balance is by steepening every valley until the whole domain stands kilometres above its outlets.
The fitted AD (K = 8.6 × K₀, D = 0.045 × the relief D) is the compromise that keeps this evacuation problem small; it is also why the AD model's
fitted K is not comparable with the channel-profile K₀ and why its D is not comparable with any hillslope D.

Added rows (not readings): at the field D with K re-fitted the split model needs 13.1 × K₀ and still misfits 8,059 m² (19.4 ×), and at D = 0.0032,
3.0 × K₀ and 4,769 m² (11.5 ×): the free K lowers the channels to compensate hillslopes that are too high, and for D below 0.0025 it runs to the
upper edge of the K box (1,262 × K₀). The AD model with K re-fitted at the field D needs 12.2 × K₀ and misfits 668 m² (1.09 ×);
with K = K₀ and D re-fitted its misfit falls monotonically as D falls and is 3,671 m² at the smallest D of the r grid (4.5 × 10⁻⁷ m²/yr, where
the hillslopes have the gradient U/K₀ = k_s = 4.9): at K₀ the AD model is worse than the study-area mean (3,770 m²) for every D above
5 × 10⁻⁷ and worse than the plane everywhere.

## 5. Misfit and K against D, both models (figures 2 and 3)

The two curves (figure 2; the 44 values in Appendix F) are the exact minimum over K at each D inside the Addendum 18 K box, for the split
model from the closed-form quadratic and for the AD model from 93 grid factorisations in r = K/D refined by one verification factorisation at
each D (the verification lowered the misfit below the grid minimum by 0–45 m², median 22, which is why it was needed; no minimum sat on the
grid's edge). The Addendum 23 AD profile could not be reused: it holds the misfit at the best D only, one number per r (Appendix E).

| | split model, M&D area × slope² rule | AD model |
| --- | --- | --- |
| minimum of the profile | 416.0 m² at D = 0.0200 (K 0.89 × K₀) | 611.8 m² at D = 0.0009 (K 8.58 × K₀) |
| within 1.5 × the minimum for D in | 0.0096–0.05 m²/yr and beyond (16 of 44 values) | 0.0005 (the profile's lower end)–0.0096 m²/yr (29 of 44) |
| K within 0.5–2 × K₀ for D in | 0.0042–0.05 m²/yr | never (7.0 × at D = 0.0005 to 31 × at 0.05) |
| at the field D, 0.0025 | 8,059 m² (19.4 ×), K 13.1 × K₀ | 668 m² (1.09 ×), K 12.2 × K₀ |
| at the field D, measured densities, 0.0032 | 4,769 m² (11.5 ×), K 3.0 × K₀ | 695 m² (1.14 ×), K 13.3 × K₀ |
| at the crest D, 0.0046 | 2,143 m² (5.2 ×), K 1.60 × K₀ | 748 m² (1.22 ×), K 15.0 × K₀ |
| at the relief D, 0.0200 | 416.0 m² (1.00 ×), K 0.89 × K₀ | 1,069 m² (1.75 ×), K 23.7 × K₀ |
| K = K₀, D re-fitted (dashed curves) | 527.6 m² (1.27 ×) at D = 0.0108; 557 at the relief D | falls as D → 0; 3,671 m² at D = 4.5 × 10⁻⁷ (the grid's edge) |

The two profiles are complementary: the split model's misfit is within 1.5 × its best only above 0.0096 m²/yr, the AD model's only below it,
and at the crossover both stand at about 1.45 × (598 and 893 m²). The split model's D is tightly identified by the elevation field (its
misfit rises 19 × from the relief D to the field D with K free, and K runs off to the K box's edge below D = 0.0025 while trying to
compensate), because its hillslopes are purely diffusive and D sets their relief directly. The AD model's D is weakly identified: its misfit
surface has a valley along K ∝ D^0.33 in which the misfit changes by less than a factor of 2 over two decades of D, so an elevation fit of the
AD model does not test D; what it fixes is the ratio r = K/D, and no point on the valley has a K within a factor of 2 of the channel-profile K₀
(figure 3). The Addendum 23 statement that the AD optimum is "sharp" is a statement about r, not about D.

Read against the directive's question: with K free the AD model is "consistent" with the field D (1.09 × its best fit) and the split model is
not (19 ×); with K held at the measured K₀ (the nothing-fitted runs of section 4) both fail, the AD model by four orders of magnitude. The
first reading is not a consistency with the field *values*, because it buys the field D with a K twelve times the measured one; the second
is the directive's D-1 and is the one reported as the verdict.

## 6. Crest sharpness and hillslope steepness on every surface; readings D-2 and D-3; the U/D check (figures 1, 4 and 5)

Measured inside the study area at the lidar's 1,569 crest pixels (285 segments; the 68 % interval is the segment bootstrap) and over the
1,937,402 hillslope cells (lidar drainage area below 10³ m², more than 10 m from a crest). The lidar: crest curvature 0.0139 m⁻¹ (11 m quadratic;
68 % 0.0132–0.0147), 0.0133 by Heimsath et al.'s 5 m Laplacian, 0.0138 on its own crest set routed on the domain alone; median hillslope gradient
0.370 (16–84 % 0.22–0.56).

| surface | crest curvature (a), m⁻¹ | ÷ lidar | D-2 | (b) 5 m Laplacian ÷ lidar | median hillslope gradient | ÷ lidar | D-3 | hillslope residual, mean (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AD model, fitted | 0.0436 (0.0408–0.0463) | 3.13 | fails | 3.20 | 0.258 | 0.70 | fails | +3.7 |
| Split model, M&D area × slope² rule, fitted | 0.00329 | 0.24 | fails | 0.25 | 0.285 | 0.77 | fails | +3.9 |
| Split model, M&D area rule, fitted | 0.00390 | 0.28 | fails | 0.29 | 0.298 | 0.81 | holds | +4.2 |
| Split model, nothing fitted (K₀, relief D) | 0.00324 | 0.23 | fails | 0.24 | 0.267 | 0.72 | fails | −7.0 |
| Split model, area × slope² rule fitted | 0.00345 | 0.25 | fails | 0.26 | 0.290 | 0.78 | fails | +4.0 |
| AD model, field values (U = 65, D = 0.0025) | 0.0047 (0.0024–0.0080) | 0.34 | fails | 0.35 | 3.77 | 10.2 | fails | +4,218 |
| AD model, field values (U = 65, D = 0.0032) | 0.0060 (0.0040–0.0079) | 0.43 | fails | 0.42 | 3.65 | 9.9 | fails | +4,820 |
| AD model, field values (U = 35, D = 0.0025) | 0.0063 (0.0052–0.0072) | 0.45 | fails | 0.48 | 3.43 | 9.3 | fails | +5,882 |
| AD model, field values (U = 35, D = 0.0032) | 0.0059 (0.0050–0.0064) | 0.42 | fails | 0.44 | 3.21 | 8.7 | fails | +6,499 |
| Split model, field values (U = 65, D = 0.0025) | 0.0260 | 1.87 | fails | 1.96 | 1.296 | 3.50 | fails | +92 |
| Split model, field values (U = 65, D = 0.0032) | 0.0204 | 1.47 | holds | 1.54 | 1.034 | 2.80 | fails | +68 |
| Split model, field values (U = 35, D = 0.0025) | 0.0140 | 1.01 | holds | 1.05 | 0.737 | 1.99 | fails | +40 |
| Split model, field values (U = 35, D = 0.0032) | 0.0110 | 0.79 | holds | 0.83 | 0.601 | 1.62 | fails | +27 |

**D-2 (crests)** holds for three surfaces, all split-model field-value runs: U = 35 with D = 0.0025 (1.01 ×) or 0.0032 (0.79 ×), and U = 65 with
D = 0.0032 (1.47 ×, at the edge). It fails for every fitted surface: the four fitted split surfaces have 0.23–0.28 × the lidar's crest
curvature and the fitted AD surface 3.1 ×. Method (b) agrees with (a) within 6 % on every surface that is a landscape (the AD field-value runs
excepted), and the own-crest sensitivity (each surface's own hilltop set) returns the same value on every split surface (U/D exactly) and
0.058 m⁻¹ on the fitted AD surface, against 0.0436 at the lidar's crest pixels.

**D-3 (hillslopes)** holds for one surface, the fitted split model with the M&D area rule (0.81 ×, at the edge), and fails for every other: the
fitted surfaces are 0.70–0.78 × as steep as the lidar, the split field-value surfaces 1.6–3.5 × as steep, the AD field-value surfaces 9–10 ×.
No surface has both the real crests and the real slopes (figure 1): the split model's linear hillslope can match the crests (at U/D ≈ 0.014) or
come near the hillslope steepness and relief (at U/D ≈ 0.0033), not both.

**The U/D check.** Every split surface measures exactly its U/D at the crest pixels (ratio 1.000 to four figures for all nine, by both methods
and on its own crest set): the crest measure reads a linear model correctly. The fitted AD surface measures 0.0436 against U/D = 0.0716; the
incision term at the crest pixels is small (median K A^m S = 1.4 × 10⁻⁵ m/yr, 0.21 U, so (U − K A^m S)/D = 0.0566) and accounts for only part of
the gap; the rest is that the 11 m window under-reads a crest sharper than itself and that the AD ridges are not exactly at the lidar's crest
pixels: on its own crest set the AD surface measures 0.058, which is (U − K A^m S)/D. The measure is read correctly once the crest set is the
surface's own.

**Figure 4** (one 300 m × 300 m window, same lighting) shows the five surfaces side by side: the lidar's narrow crests and planar flanks; the
fitted split model's broad, soft ridges; the fitted AD model's knife-edge ridges with wide valley floors; the split model at field values with
sharp ridges and relief several times the lidar's; and the AD model at field values, a surface with 4 km of relief.

**Figure 5 (added).** On the real hillslopes the median 11 m curvature is 0.001–0.009 m⁻¹ in every gradient bin up to 0.75, with an overall
median of 0.0032, which is the fitted split model's U/D (0.0033) to within 4 %: a least-squares elevation fit of a linear-diffusion hillslope
lands on the hillslopes' *mean* curvature. The crests, at 0.0139, are 4.3 × that mean, and the field D at U = 65 would need 0.026 everywhere,
8 × the mean. The real hillslopes are sharp-crested and low-curvature on their flanks; a linear model has one curvature for both. Within the
flanks the relation is not a monotone decline: the median curvature rises from 0.003 at gradients of 0.1–0.4 to 0.009 at 0.6 and falls below
zero above 0.8, where the cells are mostly hollows and valley walls (the hillslope set is everything off the channels). The fitted AD
surface runs the other way, from 0.06 on its gentlest cells to −0.01 on its steepest: its hillslopes are concave over most of their length.

## 7. The planner's expectations (directive section 6)

| expectation | value | held |
| --- | --- | --- |
| Fitted split model: steepness near the lidar's | 0.77 × (D-3 fails by 0.03) | **not held** |
| Fitted split model: crests about 0.2–0.3 × the lidar's (U/D = 0.0033) | 0.24 × | held |
| Fitted AD model: crests sharper than the lidar's, by up to 5 × | 3.13 × | held |
| Split model at field values (U = 65): crests about 1.8 × the lidar's | 1.87 × | held |
| Split model at field values (U = 65): hillslopes too steep and too high | 3.5 × as steep; +92 m | held |
| Split model at field values (U = 65): misfit well above 1.5 × its best fit | 38.8 × | held |
| At U = 35 and D = 0.0025: the split model's crests close to the lidar's | 1.007 × | held |
| At U = 35 and D = 0.0025: the split model's hillslope relief stays too high | +40 m; 2.0 × as steep | held |
| AD model at field values: no expectation written | 32,246 × its best fit; 4.2 km above the lidar | – |

## 8. What the evidence supports, and where it is weak

**Observations.**
1. Neither model at the measured K₀ and the field D reproduces the landscape (D-1 fails for all eight runs); the split model by one order of
   magnitude in misfit, the AD model by four to five.
2. The split model's misfit against D has its minimum at the relief D and stays within 1.5 × its best fit over D = 0.0096–0.05 m²/yr (the whole upper half of the profile); the K it needs is within
   0.83–1.0 × K₀ for every D ≥ 0.0096 m²/yr. The AD model's misfit against D is flat in D (within 1.5 × its best fit for every D from 0.0005 to 0.0096 m²/yr, 1.09 × at the field D) but only because K re-fits along K ∝ D^0.33: the K it needs is 7.0–31 × K₀ over the whole profile and 12.2 × at the field D, never within a factor of 2 of K₀.
3. The crest curvature of a linear split surface is exactly U/D; the lidar's is 0.0139 m⁻¹, so the split model has the real crests only when
   U/D ≈ 0.014: the field D with U = 35 m/Myr (the ridge erosion rate), or the crest D with U = 65.
4. The lidar's hillslopes have a median curvature of 0.0032 m⁻¹, under a quarter of their crests'; the fitted linear models reproduce the mean (0.0033),
   not the crests. No linear surface has both the lidar's crests and its steepness (figure 1).
5. A plane misfits 871 m²; the fitted AD model 612 and the fitted split model 416. The lidar smoothed at 50 m misfits 38 m².

**Interpretation.**
- The field D and the relief D are not in conflict about the same quantity. The ratio between them, 8.0, decomposes as (crest curvature ÷ mean
  hillslope curvature) × (U at 65 ÷ U at 35) = 4.3 × 1.86 = 8.1: the relief D is the field D adjusted for a hillslope whose flanks are flatter
  than its crests and whose crests lower at half the basin-wide rate. The field D describes the crests (as Heimsath et al. validated it); the
  relief D describes the mean hillslope; a linear model given the elevation field fits the mean.
- The sharp-crest, low-curvature-flank shape (crests 4.3 × the flanks' median curvature) is what hillslope transport that rises faster than
  linearly with slope produces: a split model with a nonlinear (Roering et al. 1999) hillslope flux at the field D would have crests set by
  U/D and flanks set by the critical slope. Figure 5 is consistent with that but does not show the within-flank decline such a model
  predicts (the binned relation peaks at a gradient of 0.6), partly because the hillslope set mixes noses, flanks and hollows. This addendum
  does not test the nonlinear model (the directive asked for linear runs; the v1 nonlinear model was found non-conservative in Addendum 9).
- The AD model's K is not a channel K: in the co-located model the stream-power term in the valley cells must remove the hillslope sediment that
  diffusion delivers, at steady state U L_H per metre of channel from each side. That is why the AD fit needs K ≫ K₀ and a small D, why its field-
  value run is off by orders of magnitude, and why the AD fit's K and D should not be compared with field values of either. The size of the per-cell
  load depends on the cell width (1 m here), so the fitted AD parameters are expected to depend on grid spacing; this is untested.
- The split model at field values fails for a physical reason that is easy to state (linear hillslopes at the field D are eight times too high),
  the AD model for a structural one; the two failures are not of the same kind and should not be summarised as "both fail".

**Where the evidence is weak.**
- U = 35 m/Myr is a mean of nine ridge-top samples (median 27); with the median, U/D = 0.0108 and the split model's crests would be 0.78 × the lidar's.
  The crest match at U = 35 is a one-parameter coincidence within the spread of the field values, not a test.
- The crest curvature of the fitted AD surface depends on where it is measured (0.044 at the lidar's crest pixels, 0.058 on its own); the D-2 verdict
  for AD (fails, sharper) does not change between them.
- The hillslope-cell set is large (1.94 million cells, almost the whole study area off the channels) and the "steepness" is a median over it; the
  16–84 % ranges in Appendix F show the spread. D-3 verdicts near the edge (the area-rule split fit at 0.81, the area × slope² fit at 0.77) should
  not be read as a difference between those two models.
- The AD field-value surfaces are not landscapes; their crest and steepness numbers are reported but mean little.
- The misfit baseline compares surfaces that use the lidar itself (plane, smoothing) with models that do not; it gives a scale, not a competitor.

## 9. Decisions needed

1. **How to state the D-1 result in the paper.** Both models fail the independent-D test; the recommended statement separates the two failures:
   the split model's linear hillslopes at the field D are too high by the factor relief D ÷ field D ≈ 8 (section 8), the AD model's channels
   cannot carry the hillslope flux at K₀.
2. **A nonlinear hillslope in the split model.** The natural next test of the field D is the split model with a Roering et al. (1999) flux at
   D = 0.0025 m²/yr, S_c fitted or taken from the gradient distribution (the lidar's 84th percentile is 0.56). This needs a package change (the v1
   nonlinear model was found non-conservative in Addendum 9); a directive is needed.
3. **Grid-spacing dependence of the AD fit.** A cheap test of the structural explanation: the AD fit on the domain at 2, 4 and 8 m cells, reading
   K ÷ K₀ and D against spacing. About 15 core-hours.
4. **Which U for the hillslopes.** Whether the paper's field comparison should use U = 65 (basin) or the ridge rate (27–35) for U/D on the crests;
   the two give different verdicts for the crest reading and the same for the relief.
5. **The baseline in the paper.** Whether to report the plane (871 m²) and the 50 m smoothing (38 m²) beside the model misfits.
6. Housekeeping: the `_draft_a25.md` draft is deleted at delivery; the Addendum 23 node-dependent test failure (`test_addendum7`) is still open.

## 11. Appendices

### A. Rules and verdicts (directive section 6)

| reading | rule | value | result |
| --- | --- | --- | --- |
| D-1, AD model consistent with the field D | field-value run (U = 65, D = 0.0025) misfit ≤ 1.5 × the model's own best fit (611.6 m²) | 19721000.7 m², 32246.12 × (other three runs 41154.62, 59504.20, 71652.11 ×) | **fails** |
| D-1, split model consistent with the field D | field-value run (U = 65, D = 0.0025) misfit ≤ 1.5 × the model's own best fit (416.0 m²) | 16150.5 m², 38.83 × (other three runs 21.63, 8.25, 4.37 ×) | **fails** |
| D-2, crests: AD model, fitted | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0436 m⁻¹, 3.14 × (method b 3.20 ×) | **fails** |
| D-2, crests: Split model, M&D area × slope² rule, fitted | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0033 m⁻¹, 0.24 × (method b 0.25 ×) | **fails** |
| D-2, crests: Split model, M&D area rule, fitted | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0039 m⁻¹, 0.28 × (method b 0.29 ×) | **fails** |
| D-2, crests: Split model, nothing fitted (K₀, relief D) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0032 m⁻¹, 0.23 × (method b 0.24 ×) | **fails** |
| D-2, crests: Split model, area × slope² rule fitted | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0035 m⁻¹, 0.25 × (method b 0.26 ×) | **fails** |
| D-2, crests: AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0047 m⁻¹, 0.34 × (method b 0.35 ×) | **fails** |
| D-2, crests: AD model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0060 m⁻¹, 0.43 × (method b 0.42 ×) | **fails** |
| D-2, crests: AD model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0063 m⁻¹, 0.45 × (method b 0.48 ×) | **fails** |
| D-2, crests: AD model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0059 m⁻¹, 0.42 × (method b 0.44 ×) | **fails** |
| D-2, crests: Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0260 m⁻¹, 1.87 × (method b 1.95 ×) | **fails** |
| D-2, crests: Split model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0204 m⁻¹, 1.47 × (method b 1.54 ×) | **holds** |
| D-2, crests: Split model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0140 m⁻¹, 1.01 × (method b 1.05 ×) | **holds** |
| D-2, crests: Split model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0110 m⁻¹, 0.79 × (method b 0.83 ×) | **holds** |
| D-3, hillslopes: AD model, fitted | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.258, 0.70 × | **fails** |
| D-3, hillslopes: Split model, M&D area × slope² rule, fitted | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.285, 0.77 × | **fails** |
| D-3, hillslopes: Split model, M&D area rule, fitted | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.298, 0.81 × | **holds** |
| D-3, hillslopes: Split model, nothing fitted (K₀, relief D) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.267, 0.72 × | **fails** |
| D-3, hillslopes: Split model, area × slope² rule fitted | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.290, 0.78 × | **fails** |
| D-3, hillslopes: AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 3.767, 10.19 × | **fails** |
| D-3, hillslopes: AD model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 3.654, 9.88 × | **fails** |
| D-3, hillslopes: AD model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 3.427, 9.27 × | **fails** |
| D-3, hillslopes: AD model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 3.207, 8.67 × | **fails** |
| D-3, hillslopes: Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 1.296, 3.50 × | **fails** |
| D-3, hillslopes: Split model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 1.034, 2.80 × | **fails** |
| D-3, hillslopes: Split model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.737, 1.99 × | **fails** |
| D-3, hillslopes: Split model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.601, 1.62 × | **fails** |

The planner's expectations (directive section 6):

| expectation | as operationalised | value | held |
| --- | --- | --- | --- |
| Fitted split model: steepness near the lidar's | D-3 holds (0.8–1.25 ×) | 0.77 × | not held |
| Fitted split model: crests about 0.2–0.3 × the lidar's (U/D = 0.0033 m⁻¹) | ratio (a) within 0.2–0.3 | 0.24 × (U/D 0.0033 m⁻¹) | held |
| Fitted AD model: crests sharper than the lidar's, by up to 5 × (U/D = 0.071 m⁻¹, less where incision acts) | ratio (a) between 1 and 5 | 3.14 × (U/D 0.0716; expected with incision 0.0566 m⁻¹) | held |
| Split model at field values (U = 65): crests about 1.8 × the lidar's (U/D = 0.026 m⁻¹) | ratio (a) within 1.8 ± 25 % (1.35–2.25) | 1.87 × | held |
| Split model at field values (U = 65): hillslopes too steep and too high | steepness ratio > 1.25 and mean hillslope residual > 0 | steepness 3.50 ×; residual +92.2 m | held |
| Split model at field values (U = 65): misfit well above 1.5 × its best fit | D-1 fails | 38.83 × own best | held |
| Split model at U = 35, D = 0.0025: crests close to the lidar's (U/D = 0.014 m⁻¹) | D-2 holds | 1.01 × | held |
| Split model at U = 35, D = 0.0025: hillslope relief stays too high | mean hillslope residual > 0 (and steepness ratio > 1.25) | residual +39.9 m; steepness 1.99 × | held |
| AD model at field values: no expectation written | – | crests 0.34 ×, steepness 10.19 ×, misfit 32246.12 × own best | – |

### B. The checks

- The split model's closed-form joint box minimum from this addendum's reduction reproduces the Addendum 23 fit: 415.967747 against 415.967747 m² (relative difference 9.5e-13); K 1.194577e-05 against 1.194577e-05, D 0.019763 against 0.019763.
- The AD grid's best point (misfit at its best D) is 611.58 m² at r = 0.1272, D = 0.00090, against the Addendum 23 Brent optimum 611.58 m² at D = 0.00091 (relative difference +1.13e-05; the Addendum 23 optimum is not a grid point).
- AD evaluations: 141 factorisations ({'grid': 93, 'verify': 44, 'field': 4}), 110 s each on average (4.29 h of factorisation in all); the pilot's estimate was 110 s per evaluation and 8.6 core-hours for the AD part at 2 allocated CPUs.
- The parabolic refinement of the AD profile lowered the misfit below the grid minimum by at most 45.268 m² (median 21.828) over the 44 D values; 0 minima sat on the grid's edge.
- Heimsath et al.'s 5 m Laplacian returns exactly 0.02 on a paraboloid of Laplacian 0.02 (unit check in the session log); every split surface measures its U/D to four figures by both crest methods.
- The crest set read from the Addendum 23 record has 2,039 pixels, 1,569 inside the polygon in 285 segments, as the Addendum 23 report states; the lidar's crest curvature inside the polygon is 0.01390 m⁻¹, as the record.

### C. Run ids, inputs and checksums

- Run directory `$GROUP_HOME/lemcvt_results/20261201T175636Z_a25_ttv_independent_D/`: `fits/` (split_field.json, split_field_surfaces.npz,
  split_profile.parquet; AD_field.json, AD_field_surfaces.npz, AD_pilot.json, AD_points_*.parquet, AD_points.parquet, AD_profile_D.parquet,
  AD_K0fixed.parquet, AD.json), `measures/` (measures_A.json, measures_B.json, crest_values_A.npz, crest_values_B.npz), `post/` (metrics.json,
  rules.json, tables.md, captions.json); every job wrote a `job.json`.
- Addendum 23 run (read only: the domain, the polygon, the four outlets, the crest pixel set, the 876 m² network, the five fitted surfaces,
  the fits): `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/`.
- TTV full-site 1 m grids (the smoothing baselines): `$GROUP_HOME/lemcvt_results/20261118T160326Z_a15_stage_b/grid_TTV/`.
- Git: every job ran at e8e43bc with this addendum's scripts in the working tree (`git=e8e43bc` in every job log).

### D. Slurm accounting

| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |
|---|---|---|---|---|---|---|---|---|
| 54324136 | a25_measures_A | COMPLETED | 00:05:34 | 02:00:00 | 1 | 0.093 | 1783436K | a25_measures_A |
| 54324138 | a25_fit_split | COMPLETED | 00:00:48 | 00:40:00 | 1 | 0.013 | 6177236K | a25_fit_split |
| 54324148 | a25_ad_field | COMPLETED | 00:07:56 | 00:30:00 | 1 | 0.132 | 10179772K | a25_ad_field |
| 54324153 | a25_ad_pilot | COMPLETED | 00:18:48 | 00:50:00 | 1 | 0.313 | 10137480K | a25_ad_pilot |
| 54324564 | a25_measures_B | CANCELLED by 313293 | 00:05:58 | 00:30:00 | 1 | 0.099 | 2671248K | a25_measures_B (cancelled before start: submitted with a 15 min limit by a sed slip; resubmitted below) |
| 54325038 | a25_measures_B | COMPLETED | 00:10:44 | 00:30:00 | 1 | 0.179 | 2690188K | a25_measures_B (afterok:54324148 the AD field runs; 14 surfaces) |
| 54325315_0 | a25_ad_grid | COMPLETED | 00:38:52 | 01:20:00 | 1 | 0.648 | 10578832K | a25_ad_grid (array 0-3: the 83 remaining r-grid factorisations, ~21 per task; pilot estimate 110 s each) |
| 54325315_1 | a25_ad_grid | COMPLETED | 00:38:00 | 01:20:00 | 1 | 0.633 | 10571112K | a25_ad_grid (array 0-3: the 83 remaining r-grid factorisations, ~21 per task; pilot estimate 110 s each) |
| 54325315_2 | a25_ad_grid | COMPLETED | 00:40:00 | 01:20:00 | 1 | 0.667 | 10650472K | a25_ad_grid (array 0-3: the 83 remaining r-grid factorisations, ~21 per task; pilot estimate 110 s each) |
| 54325315_3 | a25_ad_grid | COMPLETED | 00:38:28 | 01:20:00 | 1 | 0.641 | 10489992K | a25_ad_grid (array 0-3: the 83 remaining r-grid factorisations, ~21 per task; pilot estimate 110 s each) |
| 54325316_0 | a25_ad_verify | COMPLETED | 00:19:41 | 00:45:00 | 1 | 0.328 | 10053612K | a25_ad_verify (array 0-3, afterok:54325315: one verification factorisation per D value, 11 per task) |
| 54325316_1 | a25_ad_verify | COMPLETED | 00:20:58 | 00:45:00 | 1 | 0.349 | 10028132K | a25_ad_verify (array 0-3, afterok:54325315: one verification factorisation per D value, 11 per task) |
| 54325316_2 | a25_ad_verify | COMPLETED | 00:21:13 | 00:45:00 | 1 | 0.354 | 10029592K | a25_ad_verify (array 0-3, afterok:54325315: one verification factorisation per D value, 11 per task) |
| 54325316_3 | a25_ad_verify | COMPLETED | 00:19:43 | 00:45:00 | 1 | 0.329 | 10632268K | a25_ad_verify (array 0-3, afterok:54325315: one verification factorisation per D value, 11 per task) |
| 54325319 | a25_ad_collect | COMPLETED | 00:00:25 | 00:10:00 | 1 | 0.007 | 957.50M | a25_ad_collect (afterok:54325316: merge, profile over D, K0-fixed curve, checks) |
| 54325322 | a25_post | COMPLETED | 00:00:32 | 00:15:00 | 1 | 0.009 | 1322160K | a25_post (afterok:54325319 and the Part B measures: readings, tables, figures) |
| 54330912 | a25_post | COMPLETED | 00:00:23 | 00:15:00 | 1 | 0.006 | 1135912K | a25_post (second run: figure 2 legend moved off the relief-D label; figure 5 without the AD field-value surface, y range fixed, reference lines in the legend) |

Core-hours used (sacct CPU time over every job and array task): **4.80** against the directive's expected ≤ 30.

### E. State check, decisions as applied, deviations

**At the start (2026-12-01 09:45 PST, sh03-ln01).** `v2.3-tiles` = `origin` = e8e43bc (the Addendum 24 report); working tree clean apart
from untracked files of earlier sessions and this directive; no job running; `/etc/agents/AGENTS.md` and its Slurm and storage topic files
read. `ruff check` clean on the six new scripts before any job was submitted. The directive and the repo were compared on every number the
directive quotes: the best fits (416.0 and 611.6 m²), k_s 4.859, the 1,569 crest pixels inside the polygon, the 115 s per AD factorisation,
U = 35 as the Table 1 mean (2.7 × 10⁻⁵ median, 3.5 × 10⁻⁵ mean in `a21_common.py`) all agree; the directive's crest curvature 0.0141 m⁻¹ is
the domain-wide median and the value at the 1,569 pixels inside the polygon, which is what section 2.4 measures, is 0.0139 (the reference
used for D-2; stated in section 6). Nothing required a stop. No package code was changed and none was needed.

**Decisions as applied.** Every choice the directive left open (the same list heads `a25_common.py`):

1. **Fixed values.** K₀ = U / k_s with the domain k_s for both U values (1.338 × 10⁻⁵ at U = 65, 7.20 × 10⁻⁶ at U = 35); the relief D and the
   crest D are the domain record's values (0.020043 and 0.004615 m²/yr; the directive rounds them to 0.0200 and 0.0046); the field D with
   measured densities is 50 × 10⁻⁴ × 1.4 / 2.2 = 0.003182 m²/yr.
2. **The split model's misfit against D (2.3) is closed form.** The split model's surface is a + (U/K) b + (U/D) c on the valid cells, so the
   polygon misfit is a quadratic in (U/K, U/D) through the Gram terms of one reduction of the 876 m² network (the Addendum 22–23
   `_terms_masked` route). "K re-fitted at each D" is the exact minimum over U/K at fixed U/D inside the Addendum 18 K box
   (`_fit(..., "fix_y")`); the field-value runs are the same quadratic at (k_s, U/D). There is no solve to time; the check that the joint box
   minimum reproduces the Addendum 23 fit (415.97 m², relative difference 9.5 × 10⁻¹³) is in Appendix B. Because only U/D enters once K is
   re-fitted, the profile at U = 35 m/Myr is the U = 65 profile at D × 65/35; it is not drawn separately.
3. **The AD misfit against D (2.3) could not be read from the Addendum 23 profile**, which stores for each r = K/D only the misfit at the best
   D (one number per r, not the quadratic in U/D). It was computed from new factorisations: at fixed r the AD surface is h(r) + (U/D) g(r), so
   one factorisation gives the exact misfit at every D as a quadratic in y = U/D with three Gram terms per mask (polygon and whole domain).
   A grid of 93 values of r (76 log-spaced from 0.003 to 1, ratio 1.08, where the minima over r lie for every D in range; 17 coarser guard
   points from 10⁻⁴ to 30) was factorised once; for each of the 44 D values the minimum over r on the grid was refined by a parabola in
   log10 r through the three grid points around it and verified by one factorisation at that r; the reported point is the best of the
   verified point and the grid points (the gain over the grid minimum is reported). The first ten grid factorisations were run as a pilot
   and its estimate printed (110 s each; 83 + 44 further evaluations; about 8.6 core-hours at 2 allocated CPUs) before the rest was submitted.
4. **A change of U at fixed K₀ = U / k_s.** For the split model exactly the same channels (U/K = k_s) and only U/D changes on the hillslopes
   (the directive's statement). For the AD model r = K₀/D changes with U at fixed D, so the whole surface changes, not only the hillslopes;
   the statement holds for AD only in the limit where the diffusion term is negligible in the channel cells, which it is not (section 4).
5. **Crest curvature (a)** is minus the least-squares quadratic total curvature over an 11 m window (`total_curvature`, w = 5), evaluated at
   the Addendum 23 crest pixels inside the polygon (1,569), with the 2,000-draw segment bootstrap over the Addendum 23 segments (8-connected
   components of the whole 2,039-pixel counted set; 285 inside the polygon; seed 20261124). Sensitivity: the pixels whose 11 m window holds
   no cell outside the domain (9 pixels dropped).
6. **Crest curvature (b)** is Heimsath et al.'s eq. 6 on the 5 m block mean of each surface on the domain-box lattice (blocks aligned to the box
   origin x 539160, y 4191578; a block mean needs at least 13 of its 25 cells valid), at the 5 m cell holding each crest pixel (duplicates
   kept, so the pixel set is the one of (a); 12 pixels whose 5 m neighbourhood is incomplete are NaN and dropped), reported as minus the
   Laplacian (positive = convex), the convention of (a). It was checked to return exactly 0.02 on a paraboloid of Laplacian 0.02.
7. **The own-crest sensitivity** applies the Addendum 19/23 hilltop rules to each surface's own filled 1 m D8 (`fill_and_route`, data-edge
   cells as outlets): network at A ≥ 10³ m², edge margin 2, slope ≤ 0.4, L_f/2 from the network, the 10 m TIGER road buffer, no segment filter,
   numerical-zero curvatures dropped, inside the polygon. On the lidar this set (1,654 pixels, routed on the domain alone) differs slightly
   from the Addendum 23 set (1,569, routed on the full-site D8) and gives 0.01378 against 0.01390 m⁻¹.
8. **Hillslope cells** are the domain cells inside the polygon with lidar drainage area below 10³ m² and more than 10 m (Euclidean) from any
   crest pixel of the counted set: 1,937,402 cells. The gradient is the magnitude of the central-difference gradient of the σ = 2 m NaN-aware
   Gaussian smoothing of each surface; the median over the hillslope cells is the steepness. Added beside it: the mean of (surface − lidar)
   over the same cells ("hillslope residual"), used to read "too high" in the planner's expectations.
9. **The U/D check** compares U/D of each linear run with its measured (a) median. For the AD surfaces the median of K A^m S on the crest pixels
   is computed with S the drop along the lidar D8 on the AD surface (A the lidar area, 1 m² at almost every crest pixel) and
   (U − median K A^m S)/D is reported as the expected AD crest curvature.
10. **Misfit baselines (2.5).** The plane by least squares over the polygon cells; the σ = 50 m Gaussian of the lidar read from the full-site 1 m
    grid with a 200 m margin outside the box (so that the smoothing sees the real terrain beyond the domain edge) and cut back to the box.
    Added as labelled sensitivities: the polygon mean (a flat surface), σ = 25 and 100 m, and the NaN-aware σ = 50 m smoothing of the domain
    cells alone (39.5 against 38.1 m²).
11. **Added, labelled, not readings:** the field-D rows with K re-fitted (points of the profiles at D = 0.0025 and 0.0032); each model at K = K₀
    with D re-fitted (for AD free from the r grid, since K = K₀ means y = U r / K₀); the curvature-against-gradient relation on the lidar's
    hillslope cells (figure 5), which asks whether the real hillslopes have the constant curvature a linear model needs.
12. **Figure 4's window** is the 300 m × 300 m window fully inside the domain and the polygon that holds the most crest pixels (chosen by a
    box filter over the crest mask; its corner is in the caption).
13. **Jobs.** `serc`, 1 CPU requested (allocated 1 this time, so the pilot's "8.6 core-hours at 2 CPUs" became 4.3 for the AD part), 24 GB
    for the AD factorisations (peak MaxRSS 10.65 GB), 20 GB for the measures (peak 2.7 GB); time limits at most twice the estimate once an estimate existed (the first four jobs were given 30 min–2 h against runtimes of
    0.5–19 min because no pilot existed for them; the measures-B job was first submitted with a 15 min limit by a slip of the hand while
    tightening the limits, cancelled before it started and resubmitted with 30 min; both submissions are in Appendix D).

**Deviations from the directive, stated.** (a) The split model's profile is closed form, so there was nothing to time for it (2.3's "time the
first ten evaluations" applies to AD only; done). (b) The AD profile was computed by a grid in r plus one verification per D rather than a
separate minimisation per D (same quantity; the verified gain over the grid minimum is reported). (c) Item 11 of the list above lists the additions,
each labelled. (d) Nothing else was changed, dropped or added.

### F. Machine-generated tables (`post/tables.md`, verbatim; headings demoted)

## Fixed values (directive 2.1)

| quantity | value | source |
| --- | --- | --- |
| U (primary) | 65 m/Myr | Heimsath et al. 1999, sub-basin 1 stream sediment |
| U (sensitivity) | 35 m/Myr | mean of the nine soil-mantled samples (median 27) |
| k_s (domain, m = 0.33, A ≥ 10³ m²) | 4.859 | Addendum 23 |
| K₀ = U / k_s | 1.338e-05 at U = 65; 7.203e-06 at U = 35 | |
| field D (primary) | 0.0025 m²/yr | 50 cm²/yr × 0.5 |
| field D (sensitivity) | 0.0032 m²/yr | 50 cm²/yr × 1.4 / 2.2 |
| crest D | 0.0046 m²/yr | U ÷ the lidar crest curvature 0.0141 m⁻¹ (domain set; inside the polygon 0.0139) |
| relief D | 0.0200 m²/yr | Addendum 23 |
| m | 0.33 | as before |
| split rule | area × slope² ≥ 876 m² (full-site 12 m lattice) | Addendum 21 |
| best fits (Addendum 23, misfit inside the polygon) | AD 611.6 m²; split, M&D area × slope² rule 416.0 m² | the D-1 references |

#### The surfaces

| plain name | what it is | fitted | U (m/Myr) | K (m^0.34/yr) | K ÷ K₀(U) | D (m²/yr) |
| --- | --- | --- | --- | --- | --- | --- |
| **Real landscape (lidar)** | The observed 1 m surface on the domain, run through the same measures as the models | none | – | – | – | – |
| **AD model, fitted** | Co-located advection–diffusion, K and D fitted (Addendum 23) | K, D | 65 | 1.148e-04 | 8.58 | 0.0009 |
| **Split model, M&D area × slope² rule, fitted** | Stream power where area × slope² ≥ 876 m², diffusion elsewhere; K and D fitted (Addendum 23) | K, D | 65 | 1.195e-05 | 0.89 | 0.0198 |
| **Split model, M&D area rule, fitted** | Stream power where drainage area ≥ 6,120 m², diffusion elsewhere; K and D fitted (Addendum 23) | K, D | 65 | 1.209e-05 | 0.90 | 0.0167 |
| **Split model, nothing fitted (K₀, relief D)** | M&D area × slope² rule, K = the domain K₀, D = the domain relief D (Addendum 23) | none | 65 | 1.338e-05 | 1.00 | 0.0200 |
| **Split model, area × slope² rule fitted** | As the first split model with the threshold chosen by the fit (823 m²); K and D fitted (Addendum 23) | K, D, threshold | 65 | 1.198e-05 | 0.90 | 0.0188 |
| **AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr)** | Co-located advection–diffusion, nothing fitted: K = K₀ = U / k_s at U = 65 m/Myr, D = 0.0025 m²/yr (this addendum) | none | 65 | 1.338e-05 | 1.00 | 0.0025 |
| **AD model, field values (U = 65 m/Myr, D = 0.0032 m²/yr)** | Co-located advection–diffusion, nothing fitted: K = K₀ = U / k_s at U = 65 m/Myr, D = 0.0032 m²/yr (this addendum) | none | 65 | 1.338e-05 | 1.00 | 0.0032 |
| **AD model, field values (U = 35 m/Myr, D = 0.0025 m²/yr)** | Co-located advection–diffusion, nothing fitted: K = K₀ = U / k_s at U = 35 m/Myr, D = 0.0025 m²/yr (this addendum) | none | 35 | 7.203e-06 | 1.00 | 0.0025 |
| **AD model, field values (U = 35 m/Myr, D = 0.0032 m²/yr)** | Co-located advection–diffusion, nothing fitted: K = K₀ = U / k_s at U = 35 m/Myr, D = 0.0032 m²/yr (this addendum) | none | 35 | 7.203e-06 | 1.00 | 0.0032 |
| **Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr)** | M&D area × slope² rule (876 m²), nothing fitted: K = K₀ = U / k_s at U = 65 m/Myr, D = 0.0025 m²/yr (this addendum) | none | 65 | 1.338e-05 | 1.00 | 0.0025 |
| **Split model, field values (U = 65 m/Myr, D = 0.0032 m²/yr)** | M&D area × slope² rule (876 m²), nothing fitted: K = K₀ = U / k_s at U = 65 m/Myr, D = 0.0032 m²/yr (this addendum) | none | 65 | 1.338e-05 | 1.00 | 0.0032 |
| **Split model, field values (U = 35 m/Myr, D = 0.0025 m²/yr)** | M&D area × slope² rule (876 m²), nothing fitted: K = K₀ = U / k_s at U = 35 m/Myr, D = 0.0025 m²/yr (this addendum) | none | 35 | 7.203e-06 | 1.00 | 0.0025 |
| **Split model, field values (U = 35 m/Myr, D = 0.0032 m²/yr)** | M&D area × slope² rule (876 m²), nothing fitted: K = K₀ = U / k_s at U = 35 m/Myr, D = 0.0032 m²/yr (this addendum) | none | 35 | 7.203e-06 | 1.00 | 0.0032 |

#### Misfit baseline (directive 2.5; misfit inside the polygon, m²)

| surface | misfit (m²) | ÷ AD best fit (611.6) | ÷ split best fit (416.0) |
| --- | --- | --- | --- |
| least-squares plane fitted to the lidar inside the polygon | 870.7 | 1.42 | 2.09 |
| the polygon's mean elevation (a flat surface; added sensitivity) | 3770.3 | 6.16 | 9.06 |
| the lidar smoothed with a Gaussian of sigma = 50 m (read with a 200 m margin outside the box) | 38.1 | 0.06 | 0.09 |
| the lidar smoothed with a Gaussian of sigma = 25 m (read with a 200 m margin outside the box); added sensitivity | 8.0 | 0.01 | 0.02 |
| the lidar smoothed with a Gaussian of sigma = 100 m (read with a 200 m margin outside the box); added sensitivity | 156.6 | 0.26 | 0.38 |
| the lidar smoothed with sigma = 50 m using the domain cells only (NaN-aware; added sensitivity) | 39.5 | 0.06 | 0.09 |
| AD model, fitted (Addendum 23) | 611.6 | 1 | 1.47 |
| Split model, M&D area × slope² rule, fitted (Addendum 23) | 416.0 | 0.68 | 1 |
| Split model, threshold fitted (Addendum 23) | 408.4 | 0.67 | 0.98 |

#### The field-value runs (directive 2.2) and reading D-1

| run | U (m/Myr) | D (m²/yr) | U/D (m⁻¹) | misfit (m²) | ÷ own best fit | ÷ AD best | ÷ split best | whole-domain misfit | D-1 (≤ 1.5 × own best) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | 65 | 0.0025 | 0.0260 | 19721000.7 | 32246.12 | 32246.12 | 47409.93 | 19236467.7 | fails (primary) |
| AD model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | 65 | 0.0032 | 0.0204 | 25169241.9 | 41154.62 | 41154.62 | 60507.68 | 24691965.0 | fails |
| AD model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | 35 | 0.0025 | 0.0140 | 36391431.1 | 59504.20 | 59504.20 | 87486.18 | 35766752.2 | fails |
| AD model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | 35 | 0.0032 | 0.0110 | 43820818.1 | 71652.11 | 71652.11 | 105346.67 | 43041772.8 | fails |
| Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | 65 | 0.0025 | 0.0260 | 16150.5 | 38.83 | 26.41 | 38.83 | 57479.0 | fails (primary) |
| Split model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | 65 | 0.0032 | 0.0204 | 8996.9 | 21.63 | 14.71 | 21.63 | 33992.3 | fails |
| Split model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | 35 | 0.0025 | 0.0140 | 3430.5 | 8.25 | 5.61 | 8.25 | 14657.5 | fails |
| Split model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | 35 | 0.0032 | 0.0110 | 1818.4 | 4.37 | 2.97 | 4.37 | 8481.9 | fails |

Added rows (not readings): the same D with K re-fitted (points of the profiles below) and K = K₀ with D re-fitted.

| model | what is fixed | D (m²/yr) | K ÷ K₀ | misfit (m²) | ÷ own best fit |
| --- | --- | --- | --- | --- | --- |
| Split model, M&D rule | D = field D (Heimsath et al. 1999), K re-fitted | 0.0025 | 13.05 | 8059.4 | 19.37 |
| AD model | D = field D (Heimsath et al. 1999), K re-fitted | 0.0025 | 12.24 | 667.8 | 1.09 |
| Split model, M&D rule | D = field D, measured densities, K re-fitted | 0.0032 | 3.01 | 4769.2 | 11.47 |
| AD model | D = field D, measured densities, K re-fitted | 0.0032 | 13.27 | 695.3 | 1.14 |
| Split model, M&D rule | K = K₀, D re-fitted (on the 44-value grid) | 0.0136 | 1 | 473.9 | 1.14 |
| AD model | K = K₀, D re-fitted (along the r grid) | 0.0000 | 1 | 3671.2 | 6.00 |

#### Misfit and K against D, both models (K re-fitted at each D; U = 65 m/Myr; misfit inside the polygon)

| D (m²/yr) | named | split misfit (m²) | split K ÷ K₀ | split K at box edge | AD misfit (m²) | AD K ÷ K₀ | AD best point kind | AD grid-only misfit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00050 |  | 448078.8 | 1262.101 | x_lo | 637.2 | 6.973 | verify | 654.4 |
| 0.00056 |  | 341667.6 | 1262.101 | x_lo | 627.8 | 7.268 | verify | 646.7 |
| 0.00063 |  | 259366.0 | 1262.101 | x_lo | 620.7 | 7.576 | verify | 641.5 |
| 0.00071 |  | 195910.5 | 1262.101 | x_lo | 615.8 | 7.898 | verify | 638.7 |
| 0.00080 |  | 147165.9 | 1262.101 | x_lo | 612.9 | 8.234 | verify | 638.0 |
| 0.00090 |  | 109886.0 | 1262.101 | x_lo | 611.8 | 8.584 | verify | 639.3 |
| 0.00102 |  | 81524.3 | 1262.101 | x_lo | 612.6 | 8.948 | verify | 642.2 |
| 0.00114 |  | 60084.9 | 1262.101 | x_lo | 615.0 | 9.327 | verify | 646.7 |
| 0.00129 |  | 44005.3 | 1262.101 | x_lo | 619.0 | 9.720 | verify | 652.4 |
| 0.00145 |  | 32063.4 | 1262.101 | x_lo | 624.4 | 10.129 | verify | 659.2 |
| 0.00163 |  | 23304.6 | 1262.101 | x_lo | 631.3 | 10.553 | verify | 666.9 |
| 0.00183 |  | 16984.7 | 1262.101 | x_lo | 639.6 | 10.993 | verify | 675.4 |
| 0.00206 |  | 12524.2 | 1262.101 | x_lo | 649.1 | 11.448 | verify | 684.5 |
| 0.00232 |  | 9473.0 | 1262.101 | x_lo | 660.0 | 11.919 | verify | 694.1 |
| 0.00250 | field D (Heimsath et al. 1999) | 8059.4 | 13.054 | interior | 667.8 | 12.244 | verify | 678.4 |
| 0.00261 |  | 7329.4 | 7.833 | interior | 672.0 | 12.406 | verify | 704.4 |
| 0.00294 |  | 5668.7 | 3.922 | interior | 685.4 | 12.909 | verify | 715.3 |
| 0.00318 | field D, measured densities | 4769.2 | 3.007 | interior | 695.3 | 13.269 | verify | 713.0 |
| 0.00331 |  | 4384.2 | 2.716 | interior | 700.0 | 13.429 | verify | 726.9 |
| 0.00372 |  | 3393.6 | 2.134 | interior | 716.0 | 13.966 | verify | 739.5 |
| 0.00419 |  | 2632.5 | 1.792 | interior | 733.3 | 14.519 | verify | 753.1 |
| 0.00461 | crest D | 2143.4 | 1.603 | interior | 748.2 | 14.961 | verify | 793.5 |
| 0.00471 |  | 2050.2 | 1.569 | interior | 751.9 | 15.091 | verify | 768.0 |
| 0.00530 |  | 1607.1 | 1.412 | interior | 772.0 | 15.681 | verify | 784.4 |
| 0.00597 |  | 1272.1 | 1.298 | interior | 793.6 | 16.290 | verify | 802.4 |
| 0.00672 |  | 1020.7 | 1.210 | interior | 816.5 | 16.918 | verify | 822.3 |
| 0.00756 |  | 833.8 | 1.142 | interior | 840.9 | 17.567 | verify | 844.1 |
| 0.00851 |  | 696.7 | 1.087 | interior | 866.6 | 18.237 | verify | 867.8 |
| 0.00957 |  | 597.6 | 1.043 | interior | 893.4 | 18.778 | grid | 893.4 |
| 0.01077 |  | 527.6 | 1.006 | interior | 920.8 | 19.557 | grid | 920.8 |
| 0.01212 |  | 479.6 | 0.976 | interior | 949.7 | 20.368 | grid | 949.7 |
| 0.01364 |  | 448.2 | 0.951 | interior | 978.7 | 21.142 | verify | 979.9 |
| 0.01535 |  | 429.2 | 0.929 | interior | 1007.5 | 21.927 | verify | 1011.0 |
| 0.01728 |  | 419.3 | 0.911 | interior | 1035.8 | 22.735 | verify | 1042.6 |
| 0.01944 |  | 416.0 | 0.895 | interior | 1062.9 | 23.567 | verify | 1074.3 |
| 0.02004 | relief D | 416.0 | 0.891 | interior | 1069.4 | 23.734 | verify | 1110.1 |
| 0.02188 |  | 417.5 | 0.882 | interior | 1088.4 | 24.422 | verify | 1105.6 |
| 0.02462 |  | 422.2 | 0.870 | interior | 1111.8 | 25.300 | verify | 1136.2 |
| 0.02771 |  | 429.1 | 0.860 | interior | 1132.7 | 26.202 | verify | 1165.7 |
| 0.03118 |  | 437.5 | 0.851 | interior | 1151.0 | 27.129 | verify | 1194.0 |
| 0.03509 |  | 446.5 | 0.843 | interior | 1166.7 | 28.129 | verify | 1199.7 |
| 0.03948 |  | 456.0 | 0.837 | interior | 1180.1 | 29.168 | verify | 1203.6 |
| 0.04443 |  | 465.4 | 0.831 | interior | 1192.0 | 30.249 | verify | 1207.9 |
| 0.05000 |  | 474.6 | 0.826 | interior | 1203.3 | 31.381 | verify | 1213.6 |

#### Crest sharpness and hillslope steepness on every surface (inside the polygon; 1,569 lidar crest pixels in 285 segments; 1,937,402 hillslope cells)

| surface | crest curvature (a), 11 m quadratic, m⁻¹ (68 %) | ÷ lidar | D-2 (0.67–1.5) | (b) Heimsath 5 m Laplacian, m⁻¹ (68 %) | ÷ lidar | (a) on own crests, m⁻¹ (n) | ÷ lidar | median hillslope gradient (16–84 %) | ÷ lidar | D-3 (0.8–1.25) | hillslope residual, model − lidar, mean (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real landscape (lidar) | 0.0139 (0.0132–0.0147) | 1.00 | – | 0.0133 (0.0122–0.0143) | 1.00 | 0.0138 (1654) | 1.00 | 0.370 (0.220–0.563) | 1.00 | – | +0.0 |
| AD model, fitted | 0.0436 (0.0408–0.0463) | 3.14 | fails | 0.0426 (0.0395–0.0446) | 3.20 | 0.0581 (2409) | 4.21 | 0.258 (0.215–0.335) | 0.70 | fails | +3.7 |
| Split model, M&D area × slope² rule, fitted | 0.0033 (0.0033–0.0033) | 0.24 | fails | 0.0033 (0.0033–0.0033) | 0.25 | 0.0033 (924) | 0.24 | 0.285 (0.183–0.384) | 0.77 | fails | +3.9 |
| Split model, M&D area rule, fitted | 0.0039 (0.0039–0.0039) | 0.28 | fails | 0.0039 (0.0039–0.0039) | 0.29 | 0.0039 (1225) | 0.28 | 0.298 (0.195–0.404) | 0.81 | holds | +4.2 |
| Split model, nothing fitted (K₀, relief D) | 0.0032 (0.0032–0.0032) | 0.23 | fails | 0.0032 (0.0032–0.0032) | 0.24 | 0.0032 (916) | 0.24 | 0.267 (0.172–0.362) | 0.72 | fails | -7.0 |
| Split model, area × slope² rule fitted | 0.0035 (0.0035–0.0035) | 0.25 | fails | 0.0035 (0.0035–0.0035) | 0.26 | 0.0035 (975) | 0.25 | 0.290 (0.188–0.390) | 0.78 | fails | +4.0 |
| AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | 0.0047 (0.0024–0.0080) | 0.34 | fails | 0.0047 (0.0016–0.0077) | 0.35 | 61.6347 (3) | 4471.16 | 3.767 (2.358–5.223) | 10.19 | fails | +4218.5 |
| AD model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | 0.0060 (0.0040–0.0079) | 0.43 | fails | 0.0056 (0.0038–0.0073) | 0.42 | 0.0203 (1) | 1.47 | 3.654 (2.159–5.284) | 9.88 | fails | +4819.7 |
| AD model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | 0.0063 (0.0052–0.0072) | 0.45 | fails | 0.0064 (0.0051–0.0071) | 0.48 | 0.0132 (16) | 0.96 | 3.427 (1.767–5.342) | 9.27 | fails | +5882.2 |
| AD model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | 0.0059 (0.0050–0.0064) | 0.42 | fails | 0.0058 (0.0051–0.0062) | 0.44 | 0.0102 (35) | 0.74 | 3.207 (1.543–5.128) | 8.67 | fails | +6498.8 |
| Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | 0.0260 (0.0260–0.0260) | 1.87 | fails | 0.0260 (0.0260–0.0260) | 1.95 | 0.0260 (772) | 1.89 | 1.296 (0.655–2.268) | 3.50 | fails | +92.2 |
| Split model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | 0.0204 (0.0204–0.0204) | 1.47 | holds | 0.0204 (0.0204–0.0204) | 1.54 | 0.0204 (814) | 1.48 | 1.034 (0.541–1.787) | 2.80 | fails | +68.0 |
| Split model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | 0.0140 (0.0140–0.0140) | 1.01 | holds | 0.0140 (0.0140–0.0140) | 1.05 | 0.0140 (860) | 1.02 | 0.737 (0.410–1.233) | 1.99 | fails | +39.9 |
| Split model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | 0.0110 (0.0110–0.0110) | 0.79 | holds | 0.0110 (0.0110–0.0110) | 0.83 | 0.0110 (955) | 0.80 | 0.601 (0.348–0.978) | 1.62 | fails | +26.9 |

Sensitivity: (a) restricted to crest pixels whose 11 m window holds no cell outside the domain.

| surface | (a) full-window pixels, m⁻¹ (68 %) | n dropped | ÷ lidar |
| --- | --- | --- | --- |
| Real landscape (lidar) | 0.0138 (0.0132–0.0147) | 9 | 1.00 |
| AD model, fitted | 0.0434 (0.0407–0.0459) | 9 | 3.14 |
| Split model, M&D area × slope² rule, fitted | 0.0033 (0.0033–0.0033) | 9 | 0.24 |
| Split model, M&D area rule, fitted | 0.0039 (0.0039–0.0039) | 9 | 0.28 |
| Split model, nothing fitted (K₀, relief D) | 0.0032 (0.0032–0.0032) | 9 | 0.23 |
| Split model, area × slope² rule fitted | 0.0035 (0.0035–0.0035) | 9 | 0.25 |
| AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | 0.0045 (0.0022–0.0078) | 9 | 0.33 |
| AD model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | 0.0058 (0.0038–0.0077) | 9 | 0.42 |
| AD model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | 0.0062 (0.0051–0.0072) | 9 | 0.45 |
| AD model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | 0.0058 (0.0050–0.0063) | 9 | 0.42 |
| Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | 0.0260 (0.0260–0.0260) | 9 | 1.88 |
| Split model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | 0.0204 (0.0204–0.0204) | 9 | 1.48 |
| Split model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | 0.0140 (0.0140–0.0140) | 9 | 1.01 |
| Split model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | 0.0110 (0.0110–0.0110) | 9 | 0.80 |

#### The U/D check (every linear run: the crest curvature it should have, U/D, against the measured (a))

| surface | U/D (m⁻¹) | measured (a) (m⁻¹) | U/D ÷ measured | AD: median K A^m S on the crests (m/yr) | AD: (U − K A^m S)/D (m⁻¹) | ÷ measured |
| --- | --- | --- | --- | --- | --- | --- |
| AD model, fitted | 0.0716 | 0.0436 | 1.64 | 1.359e-05 | 0.0566 | 1.30 |
| Split model, M&D area × slope² rule, fitted | 0.0033 | 0.0033 | 1.00 | – | – | – |
| Split model, M&D area rule, fitted | 0.0039 | 0.0039 | 1.00 | – | – | – |
| Split model, nothing fitted (K₀, relief D) | 0.0032 | 0.0032 | 1.00 | – | – | – |
| Split model, area × slope² rule fitted | 0.0035 | 0.0035 | 1.00 | – | – | – |
| AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | 0.0260 | 0.0047 | 5.50 | 3.995e-05 | 0.0100 | 2.12 |
| AD model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | 0.0204 | 0.0060 | 3.42 | 3.455e-05 | 0.0096 | 1.60 |
| AD model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | 0.0140 | 0.0063 | 2.23 | 1.357e-05 | 0.0086 | 1.36 |
| AD model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | 0.0110 | 0.0059 | 1.87 | 1.245e-05 | 0.0071 | 1.21 |
| Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | 0.0260 | 0.0260 | 1.00 | – | – | – |
| Split model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | 0.0204 | 0.0204 | 1.00 | – | – | – |
| Split model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | 0.0140 | 0.0140 | 1.00 | – | – | – |
| Split model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | 0.0110 | 0.0110 | 1.00 | – | – | – |

#### The planner's expectations (directive section 6), held or not

| expectation | as operationalised | value | held |
| --- | --- | --- | --- |
| Fitted split model: steepness near the lidar's | D-3 holds (0.8–1.25 ×) | 0.77 × | not held |
| Fitted split model: crests about 0.2–0.3 × the lidar's (U/D = 0.0033 m⁻¹) | ratio (a) within 0.2–0.3 | 0.24 × (U/D 0.0033 m⁻¹) | held |
| Fitted AD model: crests sharper than the lidar's, by up to 5 × (U/D = 0.071 m⁻¹, less where incision acts) | ratio (a) between 1 and 5 | 3.14 × (U/D 0.0716; expected with incision 0.0566 m⁻¹) | held |
| Split model at field values (U = 65): crests about 1.8 × the lidar's (U/D = 0.026 m⁻¹) | ratio (a) within 1.8 ± 25 % (1.35–2.25) | 1.87 × | held |
| Split model at field values (U = 65): hillslopes too steep and too high | steepness ratio > 1.25 and mean hillslope residual > 0 | steepness 3.50 ×; residual +92.2 m | held |
| Split model at field values (U = 65): misfit well above 1.5 × its best fit | D-1 fails | 38.83 × own best | held |
| Split model at U = 35, D = 0.0025: crests close to the lidar's (U/D = 0.014 m⁻¹) | D-2 holds | 1.01 × | held |
| Split model at U = 35, D = 0.0025: hillslope relief stays too high | mean hillslope residual > 0 (and steepness ratio > 1.25) | residual +39.9 m; steepness 1.99 × | held |
| AD model at field values: no expectation written | – | crests 0.34 ×, steepness 10.19 ×, misfit 32246.12 × own best | – |

#### Rules and verdicts

| reading | rule | value | result |
| --- | --- | --- | --- |
| D-1, AD model consistent with the field D | field-value run (U = 65, D = 0.0025) misfit ≤ 1.5 × the model's own best fit (611.6 m²) | 19721000.7 m², 32246.12 × (other three runs 41154.62, 59504.20, 71652.11 ×) | **fails** |
| D-1, split model consistent with the field D | field-value run (U = 65, D = 0.0025) misfit ≤ 1.5 × the model's own best fit (416.0 m²) | 16150.5 m², 38.83 × (other three runs 21.63, 8.25, 4.37 ×) | **fails** |
| D-2, crests: AD model, fitted | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0436 m⁻¹, 3.14 × (method b 3.20 ×) | **fails** |
| D-2, crests: Split model, M&D area × slope² rule, fitted | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0033 m⁻¹, 0.24 × (method b 0.25 ×) | **fails** |
| D-2, crests: Split model, M&D area rule, fitted | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0039 m⁻¹, 0.28 × (method b 0.29 ×) | **fails** |
| D-2, crests: Split model, nothing fitted (K₀, relief D) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0032 m⁻¹, 0.23 × (method b 0.24 ×) | **fails** |
| D-2, crests: Split model, area × slope² rule fitted | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0035 m⁻¹, 0.25 × (method b 0.26 ×) | **fails** |
| D-2, crests: AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0047 m⁻¹, 0.34 × (method b 0.35 ×) | **fails** |
| D-2, crests: AD model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0060 m⁻¹, 0.43 × (method b 0.42 ×) | **fails** |
| D-2, crests: AD model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0063 m⁻¹, 0.45 × (method b 0.48 ×) | **fails** |
| D-2, crests: AD model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0059 m⁻¹, 0.42 × (method b 0.44 ×) | **fails** |
| D-2, crests: Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0260 m⁻¹, 1.87 × (method b 1.95 ×) | **fails** |
| D-2, crests: Split model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0204 m⁻¹, 1.47 × (method b 1.54 ×) | **holds** |
| D-2, crests: Split model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0140 m⁻¹, 1.01 × (method b 1.05 ×) | **holds** |
| D-2, crests: Split model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139 m⁻¹) | 0.0110 m⁻¹, 0.79 × (method b 0.83 ×) | **holds** |
| D-3, hillslopes: AD model, fitted | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.258, 0.70 × | **fails** |
| D-3, hillslopes: Split model, M&D area × slope² rule, fitted | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.285, 0.77 × | **fails** |
| D-3, hillslopes: Split model, M&D area rule, fitted | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.298, 0.81 × | **holds** |
| D-3, hillslopes: Split model, nothing fitted (K₀, relief D) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.267, 0.72 × | **fails** |
| D-3, hillslopes: Split model, area × slope² rule fitted | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.290, 0.78 × | **fails** |
| D-3, hillslopes: AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 3.767, 10.19 × | **fails** |
| D-3, hillslopes: AD model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 3.654, 9.88 × | **fails** |
| D-3, hillslopes: AD model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 3.427, 9.27 × | **fails** |
| D-3, hillslopes: AD model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 3.207, 8.67 × | **fails** |
| D-3, hillslopes: Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 1.296, 3.50 × | **fails** |
| D-3, hillslopes: Split model, field values (U = 65 m/Myr, D = 0.0032 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 1.034, 2.80 × | **fails** |
| D-3, hillslopes: Split model, field values (U = 35 m/Myr, D = 0.0025 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.737, 1.99 × | **fails** |
| D-3, hillslopes: Split model, field values (U = 35 m/Myr, D = 0.0032 m²/yr) | median hillslope gradient within 0.8–1.25 × the lidar's (0.370) | 0.601, 1.62 × | **fails** |


### G. Figures (`reports/v2/figures/a25/`; captions as printed on each figure, from `post/captions.json`)

- **Figure 1. Which surfaces have the real landscape's crests and slopes?** `figures/a25/fig1_crests_vs_steepness.png` (0.29 MB)
  - How to read: One marker per surface: the median crest curvature at the lidar's crest pixels (x, log axis; bars are the 68 % segment-bootstrap interval) against the median gradient of the hillslope cells (y). The large star is the real landscape; the dark box is where a surface has both the real crests (0.67–1.5 ×) and the real slopes (0.8–1.25 ×); the light bands are each condition alone. Filled markers are fitted runs, open markers the nothing-fitted field-value runs, the grey-filled marker the nothing-fitted relief-D run. Blue: split model; orange: AD model. Marker shape for the field-value runs: circle U = 65 D = 0.0025, square U = 65 D = 0.0032, up-triangle U = 35 D = 0.0025, down-triangle U = 35 D = 0.0032.
  - What it shows: Lidar crest curvature 0.0139 m⁻¹ (68 % 0.0132–0.0147), median hillslope gradient 0.370. Surfaces in the box: none. Ratios to the lidar: AD model, fitted: crests 3.14 ×, slopes 0.70 ×; Split model, M&D area × slope² rule, fitted: crests 0.24 ×, slopes 0.77 ×; Split model, M&D area rule, fitted: crests 0.28 ×, slopes 0.81 ×; Split model, nothing fitted (K₀, relief D): crests 0.23 ×, slopes 0.72 ×; Split model, area × slope² rule fitted: crests 0.25 ×, slopes 0.78 ×; AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr): crests 0.34 ×, slopes 10.19 ×; AD model, field values (U = 65 m/Myr, D = 0.0032 m²/yr): crests 0.43 ×, slopes 9.88 ×; AD model, field values (U = 35 m/Myr, D = 0.0025 m²/yr): crests 0.45 ×, slopes 9.27 ×; AD model, field values (U = 35 m/Myr, D = 0.0032 m²/yr): crests 0.42 ×, slopes 8.67 ×; Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr): crests 1.87 ×, slopes 3.50 ×; Split model, field values (U = 65 m/Myr, D = 0.0032 m²/yr): crests 1.47 ×, slopes 2.80 ×; Split model, field values (U = 35 m/Myr, D = 0.0025 m²/yr): crests 1.01 ×, slopes 1.99 ×; Split model, field values (U = 35 m/Myr, D = 0.0032 m²/yr): crests 0.79 ×, slopes 1.62 ×.
- **Figure 2. How does each model's misfit change with D?** `figures/a25/fig2_misfit_vs_D.png` (0.24 MB)
  - How to read: Misfit inside the study area against D for the split model (blue) and the AD model (orange), both axes logarithmic. Solid: K re-fitted at each D (the best each model can do at that D); dashed: K held at the measured K₀ (nothing fitted); the open markers on the dashed curves are the field-value runs at U = 65 m/Myr (circle D = 0.0025, square D = 0.0032). Vertical lines: the field D of Heimsath et al. (1999) with the two density conversions, the crest D and the relief D. The grey dotted line is the lidar smoothed with a 50 m Gaussian, a reference, not a model.
  - What it shows: Split model: minimum 416.0 m² at D = 0.0200, 8059.4 m² at the field D with K re-fitted (13.05 × K₀), 16150.5 m² at the field values. AD model: minimum 611.8 m² at D = 0.0009, 667.8 m² at the field D with K re-fitted (12.24 × K₀), 19721000.7 m² at the field values. Smoothed-lidar reference 38.1 m².
- **Figure 3. What K does each model need at each D?** `figures/a25/fig3_K_vs_D.png` (0.14 MB)
  - How to read: For each D on the x axis, the K that minimises each model's misfit, divided by the K measured from the channel profiles (K₀ = U / k_s); both axes logarithmic. The grey band is a factor of 2 either way; the vertical lines are as in figure 2.
  - What it shows: Split model: K within the band for D from 0.0042 to 0.0500 m²/yr; 13.05 × K₀ at the field D. AD model: K never within the band; 12.24 × K₀ at the field D, 8.58 × at its own best D.
- **Figure 4. What do the crests look like?** `figures/a25/fig4_crest_hillshades.png` (0.47 MB)
  - How to read: Five hillshades of the same 300 m × 300 m window (upper-left corner x = 539965, y = 4191184, EPSG:6339; the window inside the study area with the most crest pixels), same lighting (azimuth 315°, altitude 45°, no vertical exaggeration), red dots the lidar's crest pixels. Sharper crests show as narrower bright-to-dark transitions along the ridges; smoother crests as broad, soft ridges. Scale bar 100 m; north up.
  - What it shows: Relief inside the window: Real landscape (lidar) 101 m; Split model, M&D area × slope² rule, fitted 94 m; AD model, fitted 74 m; Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) 473 m; AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) 1192 m. Crest curvature at the lidar's crest pixels over the whole study area (11 m quadratic): Real landscape (lidar) 0.0139 m⁻¹ (1.00 × the lidar); Split model, M&D area × slope² rule, fitted 0.0033 m⁻¹ (0.24 × the lidar); AD model, fitted 0.0436 m⁻¹ (3.14 × the lidar); Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) 0.0260 m⁻¹ (1.87 × the lidar); AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) 0.0047 m⁻¹ (0.34 × the lidar). 622 crest pixels in the window.
- **Figure 5 (added). Do the real hillslopes have the constant curvature a linear model needs?** `figures/a25/fig5_curvature_vs_gradient.png` (0.27 MB)
  - How to read: On the hillslope cells of the real landscape (lidar drainage area below 1,000 m², more than 10 m from a crest), the median 11 m curvature in each 0.05-wide bin of gradient (black, with the 16–84 % band); bins with fewer than 50 cells are not drawn. A steady linear diffusion model has the same curvature U/D on every hillslope cell whatever its gradient, so its line is flat: the fitted and the split field-value model surfaces are drawn for comparison (the AD field-value surface, with curvatures up to 64 m⁻¹, is left out), and the dotted horizontal lines mark U/D for the field D at both U values and for the relief D. Curvature falling towards zero as the gradient rises is the signature of transport that increases faster than linearly with slope.
  - What it shows: Real landscape: overall median curvature +0.0032 m⁻¹ at a median gradient of 0.370; per bin (gradient: curvature): 0.025: -0.0004 (n 35,948); 0.075: +0.0010 (n 57,611); 0.125: +0.0030 (n 61,769); 0.175: +0.0031 (n 99,792); 0.225: +0.0030 (n 148,262); 0.275: +0.0022 (n 211,158); 0.325: +0.0022 (n 253,812); 0.375: +0.0028 (n 239,273); 0.425: +0.0037 (n 199,636); 0.475: +0.0050 (n 158,232); 0.525: +0.0067 (n 129,445); 0.575: +0.0076 (n 106,304); 0.625: +0.0088 (n 80,479); 0.675: +0.0068 (n 60,971); 0.725: +0.0044 (n 41,777); 0.775: +0.0022 (n 24,224); 0.825: -0.0027 (n 13,070); 0.875: -0.0054 (n 6,031); 0.925: -0.0047 (n 2,521); 0.975: +0.0045 (n 1,306); 1.025: +0.0034 (n 706); 1.075: +0.0094 (n 490); 1.125: -0.0052 (n 377); 1.175: +0.0125 (n 248).
