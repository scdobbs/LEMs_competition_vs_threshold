# Allegheny Plateau and Gabilan Mesa: the S_c test and the dip near 400 to 500 m² (Addendum 39)

Directive `reports/directives/2026-12-18T0840PST_v2_addendum_39_ap_gm_sc_test_and_dip.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. No package change; no earlier addendum's file or output changed.
Run directory: `$GROUP_HOME/lemcvt_results/20261218T163401Z_a39_ap_gm_sc/`.

**Part 1 is a test of an explanation that was chosen after the Addendum 38 results were seen.** It is not a field-value result. The Addendum 38 numbers stay the field-value results at both sites; nothing here replaces them.

## 1. Summary

1. **Gabilan Mesa: a higher S_c (0.561) brings the nonlinear split model's hillslope gradient onto the lidar** (0.99 × against 0.81 × at the Addendum 38 S_c). Its slope–area factor below 10⁴ m² is 1.21 against the linear split model's 1.22. Reading T-1 holds, by 0.01 on the second number, and on a loop that stopped at pass 2.
2. **Allegheny Plateau: a slightly higher S_c (0.312) does not help** (gradient 0.80 × against 0.78 ×). Reading T-2 holds: the miss there rests with D, not S_c.
3. **Reading T-3 fails narrowly.** The share of lidar hillslope cells steeper than S_c is 46 % and 43 % at the two sites against 25 % at Tennessee Valley: 1.9 × and 1.8 ×, not 2 ×.
4. **The dip is made by cells on and beside the model's trunk channels, not by hillslopes.** It appears only in the 2 m-smoothed version of the slope–area curve. In the unsmoothed 1 m version there is no dip at either site.
5. **Why:** smoothing flattens the one-cell channel notch, so valley-bottom cells get a few hundred m² of their own drainage area but keep the low trunk slope. The smooth model hillslopes have few other cells with that much area, so these cells set the median.
6. **Tennessee Valley shows a weaker version** (0.78 × the lidar at the lowest bin, against 0.58 × and 0.51 ×).
7. **AP Figure D is redrawn with the gray band visible.** The band was drawn before, but it was 1 % of the axis and hidden under the curves.
8. **Cost: 4.7 core-hours** (estimate 9.5, guard 20).

## 2. State check

- At the start: `v2.3-tiles` = origin at `fedbe20`; no job running.
- Same domain, θ, K₀, Perron's D and C_site (876 m²) as Addendum 38, read from the stored Addendum 38 set-up. Only S_c changed, and with it the minimum-area rule.
- The lidar's row and slope–area bins were recomputed with the new surfaces and are identical to the stored Addendum 38 ones (asserted), so new and stored rows can be read side by side.

## 3. Part 1: the S_c test

### 3.1 The mechanism, checked directly

**Table 1. Share of the lidar's interior hillslope cells steeper than S_c.** Cells: the Addendum 38 hillslope set (appendix A item 8 there); Tennessee Valley: the scorecard's hillslope set. Gradient: the 2 m-smoothed gradient behind "hillslope gradient ÷ lidar".

| site | cells | lidar median gradient | S_c | share steeper than S_c | ÷ Tennessee Valley |
|---|---|---|---|---|---|
| Allegheny Plateau | 837,672 | 0.277 | 0.288 (Addendum 38) | 45.9 % | 1.86 |
| Allegheny Plateau | | | 0.312 (test) | 37.4 % | 1.52 |
| Gabilan Mesa | 845,882 | 0.371 | 0.400 (Addendum 38) | 43.4 % | 1.76 |
| Gabilan Mesa | | | 0.561 (test) | 8.3 % | 0.34 |
| Tennessee Valley | 1,890,131 | 0.373 | 0.50 | 24.6 % | 1 |

- With the unsmoothed 1 m gradient the shares are 46.7 %, 39.4 %, 44.0 %, 10.4 % and 27.4 % (ratios 1.70 and 1.60 at the Addendum 38 S_c).
- The stored nonlinear surfaces have almost no cells steeper than S_c (0.005 % at the Allegheny Plateau, 0.04 % at Gabilan Mesa), as a steady nonlinear surface should. The linear split surfaces have 66 % and 65 %.
- So at the Addendum 38 S_c the model was asked to put under S_c a little under half of the hillslope that the lidar has above it. At Tennessee Valley it is a quarter.

### 3.2 The loops

| | Allegheny Plateau, S_c 0.312 | Gabilan Mesa, S_c 0.561 |
|---|---|---|
| continuation to the new S_c | reached, 13 steps, none failed, no fallback | reached, 13 steps, none failed, no fallback |
| minimum area at the new S_c | 1,272 m² (13 lidar network cells under it) | 121 m² (none under it) |
| own-network loop | settled after pass 3 (network change 23.3 %, 5.6 %, 0.3 %) | **stopped at pass 2: the steady solve failed twice** (direct, then the retry ladder) |
| scored pass | 3 | 1 (flagged: the loop neither settled nor cycled) |
| cost | 1.98 core-hours of solves | 2.22 core-hours of solves |

At Gabilan Mesa the network changed by 50.8 % from pass 0 to pass 1 and 21.3 % from pass 1 to pass 2. The pass 2 surface does not exist. Pass 0 and pass 1 give nearly the same measures (Table 3), so the reading does not hang on which one is used.

### 3.3 Tables

Columns as Addendum 38 Tables 9 and 10. Rows not in bold are stored Addendum 38 results. Rows in bold are this test.

**Table 2. Allegheny Plateau.**

| surface | loop outcome | channel steepness ratio | hillslope gradient ÷ lidar | crest curvature ÷ lidar | relief in the study area (m) | slope–area factor, A < 10⁴ m² | slope–area factor, A ≥ 10⁴ m² |
|---|---|---|---|---|---|---|---|
| real landscape | | 1.10 | 1.00 | 1.00 | 116 | | |
| linear split, own network | cycle, pass 16 | 1.06 | 1.25 | 0.36 | 126 | 1.16 | 1.28 |
| nonlinear split, S_c 0.288, own network | cycle, pass 4 | 1.19 | 0.78 | 0.34 | 117 | 1.35 | 1.13 |
| nonlinear split, S_c 0.288, pass 0 | | 1.07 | 0.73 | 0.34 | 102 | 1.38 | 1.23 |
| nonlinear split, D 0.0033, S_c 0.288, own network | settled, pass 6 | 1.13 | 0.91 | 0.99 | 119 | 1.16 | 1.22 |
| **nonlinear split, S_c 0.312 (test), own network** | **settled, pass 3** | **1.15** | **0.80** | **0.35** | **110** | **1.33** | **1.21** |
| **nonlinear split, S_c 0.312 (test), pass 0** | | **1.08** | **0.77** | **0.34** | **105** | **1.33** | **1.28** |

**Table 3. Gabilan Mesa.**

| surface | loop outcome | channel steepness ratio | hillslope gradient ÷ lidar | crest curvature ÷ lidar | relief in the study area (m) | slope–area factor, A < 10⁴ m² | slope–area factor, A ≥ 10⁴ m² |
|---|---|---|---|---|---|---|---|
| real landscape | | 0.84 | 1.00 | 1.00 | 124 | | |
| linear split, own network | cycle, pass 14 | 1.00 | 1.33 | 1.04 | 135 | 1.22 | 1.12 |
| nonlinear split, S_c 0.400, own network | cycle, pass 5 | 1.21 | 0.81 | 1.01 | 142 | 1.43 | 1.11 |
| nonlinear split, S_c 0.400, pass 0 | | 1.12 | 0.78 | 1.01 | 142 | 1.28 | 1.09 |
| **nonlinear split, S_c 0.561 (test), own network** | **stopped at pass 2; pass 1, flagged** | **1.25** | **0.99** | **1.02** | **160** | **1.21** | **1.11** |
| **nonlinear split, S_c 0.561 (test), pass 0** | | **1.17** | **0.96** | **1.03** | **162** | **1.21** | **1.11** |

The linear split row at the Allegheny Plateau reads 1.25 here and 1.26 in Addendum 38's summary; the stored value is 0.3477 ÷ 0.2771 = 1.255.

### 3.4 Figures

![Figure S1. Allegheny Plateau: does a higher S_c bring the nonlinear split model onto the lidar?](figures/a39/fig_S_sc_test_slope_area_AP.png)

**Figure S1.** *What it shows:* At the Allegheny Plateau the nonlinear split model at S_c 0.312 (dashed green) lies almost on the one at 0.288 (solid green), below the lidar under 300 m².

![Figure S2. Gabilan Mesa: does a higher S_c bring the nonlinear split model onto the lidar?](figures/a39/fig_S_sc_test_slope_area_GM.png)

**Figure S2.** *What it shows:* At Gabilan Mesa the nonlinear split model at S_c 0.561 (dashed green) is closer to the lidar under 100 m² than at 0.400, and above it between 600 and 6,000 m².

I rendered both figures and looked at them. Style is Addendum 38 Figure A: lidar density and median, linear split, nonlinear split at the Addendum 38 S_c in solid green, at the new S_c in dashed green, no AD curve.

### 3.5 The readings

- **T-1 (Gabilan Mesa): holds.** Gradient 0.99 × the lidar (band 0.85 to 1.15). Slope–area factor below 10⁴ m² 1.208 against the linear split model's 1.217. Pass 0 gives 0.96 and 1.209. S_c explains the gradient miss at Gabilan Mesa. See section 7 for how thin the second number is.
- **T-2 (Allegheny Plateau): holds.** Gradient 0.80 ×, below 0.85. S_c does not explain the miss there. The run with D = 0.0033 at the Addendum 38 S_c gave 0.91, so the miss rests with D.
- **T-3: fails.** The shares at the Addendum 38 S_c are 1.86 × (Allegheny Plateau) and 1.76 × (Gabilan Mesa) the Tennessee Valley share. The reading asked for at least 2 ×. The direction is as expected; the size is a little short.

What the higher S_c did not fix at Gabilan Mesa: the model's gradients are still less spread than the lidar's (16th to 84th percentile 0.246 to 0.442 against 0.194 to 0.516), the channel steepness ratio moved away (1.25 against the lidar's 0.84), and relief went up to 160 m against 124 m.

## 4. Part 2: the dip

### 4.1 Which cells are in the dip bins

The slope–area curves of Addendum 38 use each surface's own drainage area and steepest slope after a 2 m smoothing. Cells are classed, in this order: channel (on the scored pass's network; for the lidar, its network at C_site); held or next to a held cell; hillslope within 2 cells of the network; other hillslope. Each entry is count; median slope. The whole-bin counts and medians reproduce the stored Addendum 38 bins exactly (asserted).

**Table 4. Allegheny Plateau, nonlinear split model at Perron's D (pass 4), 2 m version.** No held class here (no cells).

| drainage area (m²) | all cells | channel | hillslope within 2 cells of the network | other hillslope | share on or beside the network | lidar: all cells | lidar: share on or beside the network |
|---|---|---|---|---|---|---|---|
| 200 to 251 | 33,348; 0.222 | 100; 0.075 | 1,086; 0.134 | 32,162; 0.224 | 0.04 | 11,656; 0.256 | 0.06 |
| 251 to 316 | 12,660; 0.221 | 129; 0.074 | 721; 0.127 | 11,810; 0.221 | 0.07 | 6,505; 0.242 | 0.07 |
| 316 to 398 | 5,803; 0.226 | 110; 0.071 | 617; 0.102 | 5,076; 0.228 | 0.13 | 4,926; 0.237 | 0.07 |
| 398 to 501 | 1,136; 0.180 | 124; 0.071 | 388; 0.102 | 624; 0.227 | 0.45 | 3,937; 0.237 | 0.08 |
| 501 to 631 | 428; 0.139 | 91; 0.082 | 153; 0.104 | 184; 0.225 | 0.57 | 3,447; 0.238 | 0.09 |
| 631 to 794 | 350; 0.143 | 73; 0.076 | 119; 0.096 | 158; 0.228 | 0.55 | 2,568; 0.229 | 0.09 |
| 794 to 1,000 | 238; 0.173 | 42; 0.082 | 69; 0.087 | 127; 0.220 | 0.47 | 2,122; 0.249 | 0.08 |

**Table 5. Allegheny Plateau, nonlinear split model at D = 0.0033 (pass 6), 2 m version.**

| drainage area (m²) | all cells | channel | hillslope within 2 cells of the network | other hillslope | share on or beside the network |
|---|---|---|---|---|---|
| 200 to 251 | 9,652; 0.261 | 109; 0.077 | 1,059; 0.134 | 8,484; 0.262 | 0.12 |
| 251 to 316 | 1,679; 0.252 | 102; 0.076 | 406; 0.120 | 1,171; 0.266 | 0.30 |
| 316 to 398 | 1,525; 0.246 | 99; 0.073 | 396; 0.106 | 1,030; 0.255 | 0.32 |
| 398 to 501 | 454; 0.126 | 112; 0.083 | 197; 0.119 | 145; 0.241 | 0.68 |
| 501 to 631 | 295; 0.219 | 56; 0.084 | 83; 0.111 | 156; 0.242 | 0.47 |
| 631 to 794 | 319; 0.215 | 70; 0.084 | 86; 0.110 | 163; 0.243 | 0.49 |
| 794 to 1,000 | 255; 0.234 | 32; 0.092 | 48; 0.121 | 175; 0.245 | 0.31 |

**Table 6. Gabilan Mesa, nonlinear split model (pass 5), 2 m version.**

| drainage area (m²) | all cells | channel | held or next to held | hillslope within 2 cells of the network | other hillslope | share on or beside the network or held | lidar: all cells | lidar: share |
|---|---|---|---|---|---|---|---|---|
| 200 to 251 | 7,320; 0.326 | 80; 0.085 | 70; 0.077 | 1,028; 0.153 | 6,142; 0.331 | 0.16 | 5,904; 0.228 | 0.18 |
| 251 to 316 | 1,918; 0.324 | 94; 0.100 | 71; 0.053 | 492; 0.130 | 1,261; 0.334 | 0.34 | 3,433; 0.243 | 0.20 |
| 316 to 398 | 639; 0.164 | 89; 0.099 | 87; 0.076 | 226; 0.120 | 237; 0.317 | 0.63 | 2,921; 0.288 | 0.20 |
| 398 to 501 | 309; 0.125 | 68; 0.102 | 27; 0.058 | 111; 0.110 | 103; 0.311 | 0.67 | 2,157; 0.243 | 0.19 |
| 501 to 631 | 246; 0.238 | 43; 0.093 | 16; 0.072 | 70; 0.147 | 117; 0.316 | 0.52 | 1,578; 0.264 | 0.22 |
| 631 to 794 | 211; 0.267 | 26; 0.082 | 11; 0.048 | 59; 0.130 | 115; 0.312 | 0.45 | 1,364; 0.296 | 0.17 |
| 794 to 1,000 | 214; 0.283 | 22; 0.082 | 5; 0.063 | 63; 0.142 | 124; 0.314 | 0.42 | 1,146; 0.292 | 0.13 |

What the tables say:

- **The "other hillslope" cells do not dip.** Their median is flat across the bins (0.22 to 0.23 at the Allegheny Plateau, 0.31 to 0.33 at Gabilan Mesa).
- **The channel cells and the cells within 2 cells of them are low in every bin** (0.07 to 0.10 and 0.09 to 0.15), in the lidar as well as in the models.
- **What changes is the mix.** In the lidar these low cells are 6 to 9 % of each bin at the Allegheny Plateau and 13 to 22 % at Gabilan Mesa. In the nonlinear model they are 45 to 68 % of the dip bins, because the count of other hillslope cells falls off fast above 400 m² (624 against the lidar's 3,636 at 398 to 501 m² at the Allegheny Plateau).
- **The channel cells in these bins are trunk cells.** Their lidar drainage area is 60,000 to 250,000 m². On the smoothed surface the flow line runs one cell to the side of the model's channel thread, so these cells carry only a few hundred m² of their own area.
- **The linear split model has the same mix but no dip,** because its cells on and beside the network are steep (0.14 to 0.49), not low. It has other problems in these bins (medians 0.23 to 0.61 against the lidar's 0.23 to 0.30).

**In the unsmoothed 1 m version there is no dip.** Bin medians from 200 to 1,000 m²: 0.225 to 0.236 (Allegheny Plateau, Perron's D), 0.249 to 0.268 (D = 0.0033), 0.325 to 0.335 (Gabilan Mesa). In that version only 1 to 14 channel cells fall in each bin, since the channel thread carries its real area.

The surfaces of the S_c test show the same thing, weaker at Gabilan Mesa: lowest bin median 0.158 against the lidar's 0.238 at the Allegheny Plateau (0.66 ×) and 0.236 against 0.243 at Gabilan Mesa.

![Figure S3. Which bins dip, and by how much?](figures/a39/fig_S_dip_bins.png)

**Figure S3.** *What it shows:* Bin medians from 200 to 1,000 m² at the three sites; the nonlinear split model drops below the lidar near 400 to 600 m², least at Tennessee Valley.

### 4.2 Where the low cells are

A low cell is a cell in the bins from 200 to 1,000 m² with slope below half the lidar's median for its bin.

| surface | low cells | channel | held or next to held | within 2 cells of the network | other hillslope |
|---|---|---|---|---|---|
| Allegheny Plateau, nonlinear (pass 4) | 2,764 | 621 | 0 | 1,691 | 452 |
| Allegheny Plateau, nonlinear, D 0.0033 (pass 6) | 1,697 | 541 | 0 | 1,145 | 11 |
| Gabilan Mesa, nonlinear (pass 5) | 1,388 | 349 | 243 | 789 | 7 |

![Figure S4. Allegheny Plateau: where are the cells that make the dip?](figures/a39/fig_S_dip_map_AP.png)

**Figure S4.** *What it shows:* At the Allegheny Plateau the low cells of the nonlinear split model lie on and beside its channel network.

![Figure S5. Gabilan Mesa: where are the cells that make the dip?](figures/a39/fig_S_dip_map_GM.png)

**Figure S5.** *What it shows:* At Gabilan Mesa the low cells of the nonlinear split model lie on and beside its channel network and at the held outlets.

I rendered Figures S3 to S5 and looked at them. The hillshade of the smooth model surface has little contrast; the network and the low cells read clearly.

### 4.3 Tennessee Valley

**Table 7. Tennessee Valley, stored Addendum 35 bin medians (2 m version).** Count; median slope.

| drainage area (m²) | lidar | linear split | nonlinear split | nonlinear ÷ lidar |
|---|---|---|---|---|
| 200 to 251 | 14,740; 0.317 | 6,061; 0.398 | 16,387; 0.358 | 1.13 |
| 251 to 316 | 9,751; 0.327 | 3,362; 0.379 | 5,883; 0.334 | 1.02 |
| 316 to 398 | 8,970; 0.317 | 2,294; 0.454 | 2,193; 0.248 | 0.78 |
| 398 to 501 | 7,834; 0.313 | 1,566; 0.434 | 1,890; 0.260 | 0.83 |
| 501 to 631 | 6,051; 0.315 | 1,179; 0.487 | 999; 0.257 | 0.82 |
| 631 to 794 | 5,570; 0.316 | 1,151; 0.539 | 855; 0.295 | 0.93 |
| 794 to 1,000 | 4,311; 0.334 | 991; 0.549 | 879; 0.334 | 1.00 |

A weaker version of the same thing: lowest 0.78 × the lidar, against 0.58 × at the Allegheny Plateau and 0.51 × at Gabilan Mesa. In the 1 m version Tennessee Valley's nonlinear curve has no dip either (0.369 to 0.404, above the lidar).

### 4.4 In plain words

The dip is made by cells on the model's trunk channels and within 2 cells of them (and, at Gabilan Mesa, cells at the held outlets). They are low because they sit on the flat valley bottom. They land in the 400 to 1,000 m² bins because the 2 m smoothing moves the flow line off the one-cell channel thread, leaving these cells with only local drainage. They set the bin median because the model's smooth hillslopes have few other cells with that much area. So the dip comes from how the curve is measured on a model surface with a one-cell channel, and is not a hillslope form.

Ruled out:

- **The channel law at small area.** At 450 m² it gives a slope of 0.46 (Allegheny Plateau) and 0.38 (Gabilan Mesa), not 0.07 to 0.10.
- **The valley axis above the channel heads.** Cells whose own flow path enters the network at an upper end have slopes of 0.20 to 0.25 (Allegheny Plateau) and about 0.3 (Gabilan Mesa), not low.
- **The open hillslope.** The other hillslope class is flat across the bins.

Nothing was fixed, as directed.

## 5. The redrawn AP Figure D

![Figure D (redrawn). Allegheny Plateau landscapes.](figures/a39/fig_pub_D_landscapes_AP.png)

The gray band was drawn in the Addendum 38 figure, but it spans 0 to 70 m on an axis that runs to about 6,100 m: 1.1 % of the panel height, hidden under the curves. In the redraw the band is drawn to 4 % of the axis (244 m) so that it can be seen. The stored record of the figure is otherwise identical to Addendum 38's (surfaces, window, compression, relief, line, view). I looked at it: the band shows as a thin gray strip.

The redraw is in `figures/a39/`; the Addendum 38 file is unchanged. Two things for you to decide: whether a band drawn wider than its true extent is acceptable, and whether to copy this file over the Addendum 38 one.

## 6. The planner's expectations

| expectation | outcome |
|---|---|
| T-1 holds | holds (thin on the slope–area factor; loop stopped at pass 2) |
| T-2 holds | holds |
| T-3 holds | **fails** (1.86 × and 1.76 ×, not 2 ×) |
| the dip comes from hillslope cells next to the network rather than channel cells | holds in part: cells within 2 cells of the network are the largest low class, but channel cells are in it too, and both are low only in the 2 m-smoothed version |
| Tennessee Valley shows a weaker version | holds |

## 7. Where it is weak

- **The Gabilan Mesa loop did not finish.** The steady solve failed at pass 2 (direct and retry), so the scored surface is pass 1, flagged, after a 51 % network change. It is not an own-network steady state. Pass 0 gives nearly the same numbers.
- **T-1's second condition holds by 0.01** (1.208 against 1.217). In the 1 m version it fails (1.31 against 1.23). The gain below 10⁴ m² is under 100 m²; between 600 and 6,000 m² the new surface is above the lidar.
- **The S_c values of the test were chosen after the results.** 0.561 is the Tennessee Valley steady-floor value of Addendum 26, not a Gabilan Mesa measurement.
- **T-3 depends on the gradient used** (1.86 and 1.76 smoothed; 1.70 and 1.60 unsmoothed) and on three sites only.
- **The dip finding says the Addendum 38 slope–area factors below 10⁴ m² for the nonlinear model include a measurement effect.** I did not recompute them without it. The 1 m factors already stored in Addendum 38 are 1.26 against 1.32 (Allegheny Plateau, nonlinear against linear) and 1.37 against 1.23 (Gabilan Mesa), so the 2 m and 1 m versions disagree on which model is closer at the Allegheny Plateau.
- **The 2-cell distance and the half-median rule are my choices.** The class tables do not depend on the second.
- **The model-surface hillshade in the maps is nearly featureless.**

## 8. Appendices

### A. Every choice

1. S_c used exactly as written in the directive, 0.312 and 0.561. Addendum 38 used the unrounded 0.287991 and 0.400134.
2. No fallback: the Addendum 38 loop code is called twice. The first call runs the continuation only; the script checks that the target S_c was reached and not replaced; only then the second call runs the loop (it resumes from the stored continuation).
3. The Addendum 38 code is reused by import, with its set-up reader and output paths redirected in memory. No Addendum 38 file or output is written.
4. Loop: Addendum 32 rules, at most 10 passes, same stop and scoring rules as Addendum 38. At Gabilan Mesa the loop's own rule (solve failed after retry) ended it; the scored pass is the one the loop recorded (pass 1). Its misfit in the study area (131.7 m²) is above pass 0's (117.2 m²); both rows are in Table 3.
5. Measures: `a38_measure.main` unchanged on the lidar, pass 0 and the scored pass. The slope–area version used is the 2 m one, as Addendum 38.
6. Mechanism check: 2 m-smoothed gradient (`a25_common.gradient_sigma`), the one behind the gradient ratio. The script first reproduces the stored lidar medians at all three sites. Tennessee Valley: 1,890,131 finite cells of the scorecard's 1,893,004-cell set.
7. Dip classes, in order of precedence: channel; held cells and their 8 neighbors; hillslope within 2 cells of the network (5 × 5 neighborhood); other hillslope. The lidar's network is the one at C_site.
8. Dip bins: the seven 0.1-decade bins from 200 to 1,000 m².
9. Entry check: each cell's own steepest-descent path is followed to the network; "upper end" means it enters within 5 cells below a network top (see `a39_dip.py`).
10. Low cell: slope below 0.5 × the lidar's median for the bin.
11. Maps: one per site, on the model surface's hillshade lit from the northwest (tested on a dome), with the scored network, the study area and an inset of the densest 300 m window. The Allegheny Plateau map shows the Perron's D run.
12. Figures S1 and S2: Addendum 38 Figure A's code and style; the title is the directive's question.
13. Figure D: band drawn to at least 4 % of the axis height; stored in `figures/a39/`, not over the Addendum 38 file.
14. Guards: 6 core-hours (Allegheny Plateau loop) and 11 (Gabilan Mesa loop); 20 overall. Time limits 5 h and 11 h, at most 2 × the printed estimates.
15. Tables are printed from the stored JSON records by `a39_tables.py`; nothing is computed there.

### B. Code and run ids

- Code: `reports/v2/scripts/a39_common.py`, `a39_sc.py`, `a39_measure.py`, `a39_mechanism.py`, `a39_dip.py`, `a39_figs.py`, `a39_tables.py`. The jobs ran from the working tree at `fedbe20` with these scripts not yet committed; they are committed with this report.
- Run: `20261218T163401Z_a39_ap_gm_sc` (`parta/`, `partb/`, `mechanism/`, `dip/`, `pub/`).
- Read, not changed: `20261217T165125Z_a38_ap_gm` (Addendum 38), `20261210T183455Z_a35_ttv_slope_area_heads_map` (Addendum 35), the Tennessee Valley scorecard run.

### C. Slurm accounting

Partition `serc`, no `--account`. Estimate printed before submission: about 9.5 core-hours.

| job | what | state | elapsed | CPUs | core-hours | peak memory |
|---|---|---|---|---|---|---|
| 56328943 | Allegheny Plateau loop at S_c 0.312 | completed | 2:00:31 | 1 | 2.01 | 6.8 GB |
| 56328945 | Gabilan Mesa loop at S_c 0.561 | completed | 2:14:41 | 1 | 2.24 | 6.3 GB |
| 56329354 | dip tables, mechanism check, maps, Figure D | completed | 0:05:50 | 2 | 0.19 | 2.9 GB |
| 56329359 | measures and Figures S1, S2 | completed | 0:06:00 | 2 | 0.20 | 1.5 GB |
| total | | | | | **4.65** | |

At most 4 CPUs were in use at once. No job failed or was resubmitted.
