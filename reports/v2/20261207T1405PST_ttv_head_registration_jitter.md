# [2026-12-07 14:05 PST] Tennessee Valley: do the head results survive an error in where the mapped heads are?

A quick follow-up to Addendum 33 and to `20261207T1345PST_ttv_heads_hit_rate_accuracy.md`. Stored networks only: no model solve, no new network, no package change. Branch v2.3-tiles.

## Why

The mapped heads were traced on a scan of M&D's Fig. 3 registered to 9.5 m RMS, and M&D note some error in plotting heads on their basemap. This asks how much the head numbers move if the mapped heads are misplaced by that much.

## Rules (fixed in the code before any result)

- **Two kinds of error**, each at 10 m (primary) and 20 m (sensitivity), 200 draws each, one fixed random seed.
  - Independent: each pick moved by its own offset, isotropic Gaussian with an RMS radial distance of 10 m (or 20 m).
  - Common shift: all 67 picks moved by the same offset, a random direction and a distance of exactly 10 m (or 20 m).
- **Snap:** after the move each pick is snapped to its head cell by the Addendum 28 rule (the largest-area lidar 1 m D8 cell within 5 m). A pick that moves outside its traced hollow or the study area is kept and counted.
- **Per draw, against the moved heads:** hit rate and accuracy at 25, 50 and 100 m and the all-heads misfit (root of H, median pair distance), by the rules of the hit-rate follow-up, for every surface of its table. Each surface's own heads stay fixed.
- **Per draw, the field threshold:** the median area × slope² at the moved picks, measured as Addendum 27 measured 876.3 m². Reported only; no network was rerun with it.
- **Orders:** "split above AD" means each of the three split-model rows has a higher accuracy at 50 m than each of the three AD rows at 1 m. "Order of the root of H unchanged" means real landscape, then both nonlinear rows, then the linear split model, then every AD row at 1 m.

Checks made before any draw: the code reproduces Addendum 27's 876.3 m² from its stored picks, Addendum 28's 67 head cells, the stored head-to-head distances of Addendum 33, and the hit-rate table. The AD share-of-uplift row (260,634 heads) is included in the draws; it did not need to be left out.

## Table

Each cell is the median over the 200 draws with the 5th to 95th percentiles in brackets; the bold row is the value at the heads as picked. Higher is better for hit rate and accuracy; lower is better for the root of H.

| surface and rule | error | hit rate at 50 m | accuracy at 50 m | root of H (m) |
|---|---|---|---|---|
| Real landscape, area × slope² rule at 876 m² | none (unmoved) | **0.48** | **0.35** | **128** |
| | independent, 10 m | 0.44 (0.37 to 0.51) | 0.33 (0.28 to 0.38) | 128 (121 to 135) |
| | common shift, 10 m | 0.42 (0.37 to 0.51) | 0.32 (0.29 to 0.39) | 127 (121 to 137) |
| | independent, 20 m | 0.34 (0.28 to 0.43) | 0.26 (0.20 to 0.32) | 136 (126 to 148) |
| | common shift, 20 m | 0.31 (0.25 to 0.37) | 0.23 (0.20 to 0.30) | 133 (128 to 144) |
| AD model, share-of-uplift rule (incision at least half of uplift) | none (unmoved) | **1.00** | **0.03** | **283** |
| | independent, 10 m | 1.00 (1.00 to 1.00) | 0.03 (0.03 to 0.04) | 283 (280 to 287) |
| | common shift, 10 m | 1.00 (1.00 to 1.00) | 0.03 (0.03 to 0.03) | 283 (280 to 286) |
| | independent, 20 m | 1.00 (1.00 to 1.00) | 0.03 (0.03 to 0.03) | 288 (282 to 293) |
| | common shift, 20 m | 1.00 (1.00 to 1.00) | 0.03 (0.02 to 0.03) | 288 (283 to 291) |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | none (unmoved) | **0.19** | **0.05** | **274** |
| | independent, 10 m | 0.19 (0.15 to 0.25) | 0.05 (0.03 to 0.06) | 274 (271 to 278) |
| | common shift, 10 m | 0.21 (0.15 to 0.25) | 0.05 (0.03 to 0.06) | 274 (269 to 276) |
| | independent, 20 m | 0.19 (0.12 to 0.25) | 0.04 (0.03 to 0.05) | 277 (272 to 283) |
| | common shift, 20 m | 0.16 (0.12 to 0.24) | 0.03 (0.02 to 0.05) | 277 (271 to 280) |
| AD model, area × slope² rule at 876 m² | none (unmoved) | **0.00** | **0.00** | **211** |
| | independent, 10 m | 0.01 (0.00 to 0.04) | 0.01 (0.00 to 0.05) | 214 (209 to 233) |
| | common shift, 10 m | 0.03 (0.00 to 0.04) | 0.03 (0.00 to 0.05) | 213 (207 to 224) |
| | independent, 20 m | 0.01 (0.00 to 0.05) | 0.03 (0.00 to 0.07) | 224 (210 to 255) |
| | common shift, 20 m | 0.03 (0.00 to 0.04) | 0.03 (0.00 to 0.07) | 229 (213 to 251) |
| Linear split model, self-consistent, K and D held | none (unmoved) | **0.40** | **0.37** | **203** |
| | independent, 10 m | 0.30 (0.24 to 0.36) | 0.29 (0.24 to 0.34) | 203 (200 to 208) |
| | common shift, 10 m | 0.30 (0.24 to 0.34) | 0.30 (0.21 to 0.34) | 204 (199 to 209) |
| | independent, 20 m | 0.22 (0.16 to 0.30) | 0.21 (0.16 to 0.27) | 206 (198 to 215) |
| | common shift, 20 m | 0.21 (0.18 to 0.24) | 0.19 (0.15 to 0.25) | 207 (200 to 214) |
| Nonlinear split model, one pass | none (unmoved) | **0.34** | **0.36** | **168** |
| | independent, 10 m | 0.30 (0.24 to 0.36) | 0.32 (0.25 to 0.38) | 170 (163 to 175) |
| | common shift, 10 m | 0.30 (0.27 to 0.34) | 0.31 (0.28 to 0.33) | 170 (160 to 181) |
| | independent, 20 m | 0.24 (0.16 to 0.30) | 0.24 (0.17 to 0.31) | 178 (169 to 190) |
| | common shift, 20 m | 0.19 (0.13 to 0.25) | 0.21 (0.12 to 0.26) | 178 (171 to 185) |
| Nonlinear split model, one pass, with the minimum-area rule | none (unmoved) | **0.33** | **0.38** | **168** |
| | independent, 10 m | 0.30 (0.24 to 0.34) | 0.35 (0.27 to 0.40) | 167 (159 to 175) |
| | common shift, 10 m | 0.30 (0.24 to 0.33) | 0.35 (0.27 to 0.38) | 172 (159 to 177) |
| | independent, 20 m | 0.22 (0.16 to 0.28) | 0.25 (0.17 to 0.32) | 174 (165 to 186) |
| | common shift, 20 m | 0.19 (0.13 to 0.24) | 0.22 (0.14 to 0.27) | 175 (167 to 184) |

## Orders, the field threshold, and what happened to the picks

| error | draws in which every split-model row has a higher accuracy at 50 m than every AD row | draws in which the order of the root of H is unchanged | field threshold, median (5th to 95th) (m²) | picks outside their own hollow, mean per draw | head cells outside the study area, mean per draw | picks with no head cell, mean per draw | head cells that changed, mean per draw |
|---|---|---|---|---|---|---|---|
| independent, 10 m | 1.000 | 1.000 | 813 (719 to 880) | 8.5 | 0.00 | 0.00 | 65.3 |
| common shift, 10 m | 1.000 | 1.000 | 813 (694 to 878) | 9.9 | 0.00 | 0.00 | 67.0 |
| independent, 20 m | 1.000 | 0.990 | 697 (588 to 837) | 21.1 | 0.00 | 0.00 | 66.5 |
| common shift, 20 m | 1.000 | 1.000 | 688 (540 to 847) | 25.8 | 0.00 | 0.00 | 67.0 |

Unmoved, the field threshold is 876.3 m² as Addendum 27 measured it on its 64 picks, and 893.9 m² measured the same way on the 67 current picks. One pick is outside its own traced hollow before any move. Both orders hold at the heads as picked.

## Figure

![Do the head results survive an error in where the mapped heads are?](figures/a33c/fig1_jitter.png)

**How to read.** The plot of the hit-rate follow-up, with the mapped heads moved. Across, the hit rate: the share of the 67 mapped heads that have one of the surface's heads within 50 m along the lidar's flow paths. Up, the accuracy: the share of the surface's own heads that are within 50 m of a mapped head. The top-right corner is best. Each marker is a surface at the mapped heads as picked (blue circles the AD model under three rules, red squares and the diamond the split models, the grey star the real lidar through the split models' rule). The mapped heads were then moved 200 times and each head snapped again to the largest-area cell within 5 m; the surfaces' own heads stayed fixed. The coloured bars span the 5th to 95th percentile of the 200 results, the horizontal bar for the hit rate and the vertical bar for the accuracy, and they cross at the two medians. Left: every mapped head moved by its own random offset with an RMS distance of 10 m. Right: all mapped heads moved together by 10 m in one random direction. Where two surfaces' bars do not overlap, an error of this size does not change their order.

**What it shows.** Independent 10 m error: Real landscape, area × slope² rule: hit rate 0.48 unmoved, 0.44 (0.37 to 0.51) moved, accuracy 0.35 unmoved, 0.33 (0.28 to 0.38) moved; AD model, share-of-uplift rule: hit rate 1.00 unmoved, 1.00 (1.00 to 1.00) moved, accuracy 0.03 unmoved, 0.03 (0.03 to 0.04) moved; AD model, incision-to-diffusion rule: hit rate 0.19 unmoved, 0.19 (0.15 to 0.25) moved, accuracy 0.05 unmoved, 0.05 (0.03 to 0.06) moved; AD model, area × slope² rule: hit rate 0.00 unmoved, 0.01 (0.00 to 0.04) moved, accuracy 0.00 unmoved, 0.01 (0.00 to 0.05) moved; Linear split model, self-consistent: hit rate 0.40 unmoved, 0.30 (0.24 to 0.36) moved, accuracy 0.37 unmoved, 0.29 (0.24 to 0.34) moved; Nonlinear split model, one pass: hit rate 0.34 unmoved, 0.30 (0.24 to 0.36) moved, accuracy 0.36 unmoved, 0.32 (0.25 to 0.38) moved; Nonlinear split model, one pass, minimum-area rule: hit rate 0.33 unmoved, 0.30 (0.24 to 0.34) moved, accuracy 0.38 unmoved, 0.35 (0.27 to 0.40) moved. Common 10 m shift: Real landscape, area × slope² rule: hit rate 0.48 unmoved, 0.42 (0.37 to 0.51) moved, accuracy 0.35 unmoved, 0.32 (0.29 to 0.39) moved; AD model, share-of-uplift rule: hit rate 1.00 unmoved, 1.00 (1.00 to 1.00) moved, accuracy 0.03 unmoved, 0.03 (0.03 to 0.03) moved; AD model, incision-to-diffusion rule: hit rate 0.19 unmoved, 0.21 (0.15 to 0.25) moved, accuracy 0.05 unmoved, 0.05 (0.03 to 0.06) moved; AD model, area × slope² rule: hit rate 0.00 unmoved, 0.03 (0.00 to 0.04) moved, accuracy 0.00 unmoved, 0.03 (0.00 to 0.05) moved; Linear split model, self-consistent: hit rate 0.40 unmoved, 0.30 (0.24 to 0.34) moved, accuracy 0.37 unmoved, 0.30 (0.21 to 0.34) moved; Nonlinear split model, one pass: hit rate 0.34 unmoved, 0.30 (0.27 to 0.34) moved, accuracy 0.36 unmoved, 0.31 (0.28 to 0.33) moved; Nonlinear split model, one pass, minimum-area rule: hit rate 0.33 unmoved, 0.30 (0.24 to 0.33) moved, accuracy 0.38 unmoved, 0.35 (0.27 to 0.38) moved.

The figure was rendered and looked at. One caption sentence was reworded after the first render ("an error of this size" in place of "whatever the error"); the draws were rerun with the same seed and gave the same tables.

## Observations

- In every draw of all four cases, each split-model row has a higher accuracy at 50 m than each AD row. The order of the root of H is unchanged in every draw except 2 of 200 at the independent 20 m error.
- The AD rows barely move: their heads are either everywhere (share-of-uplift) or mostly away from the mapped heads, so moving the mapped heads by 10 or 20 m changes little.
- Moving the mapped heads lowers the split models' and the real landscape's hit rate and accuracy. At 10 m the medians fall by 0.03 to 0.10; at 20 m they are near 0.2 to 0.25 for the split models. The linear split model's values at the heads as picked (0.40 and 0.37) are above the 95th percentile of its moved values, and the other rows' are in the upper part of their ranges.
- The root of H is steadier than the hit rate and accuracy: at 10 m its medians are within 4 m of the unmoved values for every row.
- The field threshold falls when the heads are moved: a median of 813 m² at 10 m and about 690 m² at 20 m, against 876.3 m². At 10 m about 9 or 10 of the 67 picks land outside their own hollow in a draw, and 21 to 26 at 20 m; none leaves the study area.

## Appendix

### Hit rate and accuracy at 25 m and 100 m, and the median pair distance

| surface and rule | error | hit rate at 25 m | accuracy at 25 m | hit rate at 100 m | accuracy at 100 m | median pair distance (m) |
|---|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 876 m² | none (unmoved) | **0.21** | **0.15** | **0.64** | **0.54** | **81** |
| | independent, 10 m | 0.18 (0.12 to 0.25) | 0.13 (0.08 to 0.18) | 0.66 (0.61 to 0.72) | 0.55 (0.51 to 0.60) | 82 (70 to 96) |
| | common shift, 10 m | 0.18 (0.13 to 0.21) | 0.13 (0.09 to 0.15) | 0.67 (0.60 to 0.73) | 0.56 (0.49 to 0.61) | 77 (64 to 102) |
| | independent, 20 m | 0.15 (0.09 to 0.21) | 0.10 (0.06 to 0.14) | 0.61 (0.55 to 0.69) | 0.52 (0.46 to 0.57) | 95 (82 to 110) |
| | common shift, 20 m | 0.12 (0.09 to 0.19) | 0.09 (0.06 to 0.13) | 0.63 (0.54 to 0.69) | 0.52 (0.47 to 0.57) | 96 (83 to 103) |
| AD model, share-of-uplift rule (incision at least half of uplift) | none (unmoved) | **1.00** | **0.01** | **1.00** | **0.15** | **194** |
| | independent, 10 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.15 (0.14 to 0.15) | 196 (192 to 201) |
| | common shift, 10 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.15 (0.14 to 0.16) | 196 (190 to 202) |
| | independent, 20 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.13 (0.12 to 0.14) | 204 (198 to 211) |
| | common shift, 20 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.13 (0.11 to 0.14) | 204 (199 to 213) |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | none (unmoved) | **0.07** | **0.01** | **0.51** | **0.15** | **200** |
| | independent, 10 m | 0.07 (0.03 to 0.10) | 0.01 (0.01 to 0.02) | 0.51 (0.45 to 0.57) | 0.15 (0.14 to 0.17) | 196 (190 to 204) |
| | common shift, 10 m | 0.07 (0.03 to 0.13) | 0.02 (0.01 to 0.03) | 0.52 (0.45 to 0.57) | 0.15 (0.13 to 0.17) | 195 (186 to 209) |
| | independent, 20 m | 0.07 (0.03 to 0.12) | 0.01 (0.01 to 0.03) | 0.48 (0.40 to 0.58) | 0.14 (0.12 to 0.17) | 202 (195 to 211) |
| | common shift, 20 m | 0.06 (0.01 to 0.10) | 0.01 (0.00 to 0.02) | 0.51 (0.39 to 0.57) | 0.14 (0.12 to 0.16) | 201 (194 to 216) |
| AD model, area × slope² rule at 876 m² | none (unmoved) | **0.00** | **0.00** | **0.10** | **0.24** | **162** |
| | independent, 10 m | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) | 0.10 (0.07 to 0.13) | 0.17 (0.08 to 0.27) | 163 (150 to 182) |
| | common shift, 10 m | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.01) | 0.10 (0.07 to 0.13) | 0.17 (0.08 to 0.27) | 155 (149 to 176) |
| | independent, 20 m | 0.00 (0.00 to 0.01) | 0.00 (0.00 to 0.03) | 0.10 (0.06 to 0.13) | 0.15 (0.05 to 0.24) | 170 (153 to 207) |
| | common shift, 20 m | 0.00 (0.00 to 0.03) | 0.00 (0.00 to 0.04) | 0.09 (0.04 to 0.12) | 0.12 (0.07 to 0.23) | 174 (148 to 221) |
| Linear split model, self-consistent, K and D held | none (unmoved) | **0.12** | **0.12** | **0.45** | **0.47** | **105** |
| | independent, 10 m | 0.09 (0.04 to 0.14) | 0.10 (0.04 to 0.15) | 0.45 (0.42 to 0.49) | 0.47 (0.43 to 0.52) | 107 (97 to 121) |
| | common shift, 10 m | 0.09 (0.06 to 0.13) | 0.10 (0.04 to 0.15) | 0.46 (0.43 to 0.48) | 0.47 (0.45 to 0.49) | 108 (101 to 116) |
| | independent, 20 m | 0.09 (0.03 to 0.13) | 0.08 (0.03 to 0.13) | 0.43 (0.37 to 0.46) | 0.44 (0.38 to 0.49) | 118 (100 to 139) |
| | common shift, 20 m | 0.07 (0.03 to 0.13) | 0.09 (0.02 to 0.11) | 0.42 (0.39 to 0.46) | 0.44 (0.40 to 0.48) | 119 (110 to 137) |
| Nonlinear split model, one pass | none (unmoved) | **0.16** | **0.18** | **0.55** | **0.62** | **71** |
| | independent, 10 m | 0.15 (0.09 to 0.18) | 0.14 (0.08 to 0.18) | 0.54 (0.49 to 0.60) | 0.60 (0.56 to 0.65) | 79 (68 to 89) |
| | common shift, 10 m | 0.12 (0.07 to 0.16) | 0.11 (0.07 to 0.17) | 0.52 (0.45 to 0.63) | 0.58 (0.53 to 0.69) | 83 (69 to 98) |
| | independent, 20 m | 0.10 (0.04 to 0.16) | 0.10 (0.04 to 0.15) | 0.46 (0.40 to 0.54) | 0.51 (0.43 to 0.58) | 97 (82 to 118) |
| | common shift, 20 m | 0.07 (0.03 to 0.13) | 0.07 (0.03 to 0.12) | 0.46 (0.37 to 0.52) | 0.49 (0.42 to 0.58) | 102 (87 to 114) |
| Nonlinear split model, one pass, with the minimum-area rule | none (unmoved) | **0.15** | **0.17** | **0.55** | **0.67** | **90** |
| | independent, 10 m | 0.12 (0.07 to 0.18) | 0.14 (0.10 to 0.21) | 0.54 (0.49 to 0.60) | 0.65 (0.60 to 0.71) | 90 (76 to 102) |
| | common shift, 10 m | 0.12 (0.04 to 0.16) | 0.13 (0.06 to 0.17) | 0.51 (0.45 to 0.64) | 0.63 (0.55 to 0.78) | 96 (70 to 112) |
| | independent, 20 m | 0.09 (0.04 to 0.15) | 0.10 (0.05 to 0.16) | 0.47 (0.40 to 0.54) | 0.56 (0.48 to 0.64) | 107 (92 to 132) |
| | common shift, 20 m | 0.07 (0.04 to 0.10) | 0.08 (0.05 to 0.11) | 0.48 (0.40 to 0.52) | 0.56 (0.48 to 0.60) | 107 (94 to 123) |
| Real landscape, area × slope² rule at 453 m² | none (unmoved) | **0.25** | **0.08** | **0.79** | **0.40** | **121** |
| | independent, 10 m | 0.24 (0.18 to 0.31) | 0.08 (0.06 to 0.10) | 0.82 (0.76 to 0.87) | 0.42 (0.38 to 0.45) | 117 (110 to 125) |
| | common shift, 10 m | 0.22 (0.16 to 0.34) | 0.07 (0.05 to 0.11) | 0.82 (0.76 to 0.91) | 0.43 (0.38 to 0.47) | 116 (107 to 124) |
| | independent, 20 m | 0.18 (0.10 to 0.25) | 0.06 (0.03 to 0.08) | 0.76 (0.69 to 0.82) | 0.38 (0.34 to 0.43) | 125 (117 to 136) |
| | common shift, 20 m | 0.16 (0.10 to 0.24) | 0.05 (0.03 to 0.07) | 0.75 (0.64 to 0.84) | 0.40 (0.31 to 0.45) | 126 (117 to 139) |
| AD model fitted at 2 m, share-of-uplift rule | none (unmoved) | **1.00** | **0.01** | **1.00** | **0.16** | **189** |
| | independent, 10 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.16 (0.15 to 0.17) | 190 (186 to 195) |
| | common shift, 10 m | 1.00 (1.00 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.16 (0.15 to 0.17) | 190 (185 to 196) |
| | independent, 20 m | 1.00 (1.00 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.15 (0.13 to 0.16) | 197 (192 to 204) |
| | common shift, 20 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.14 (0.13 to 0.15) | 197 (193 to 206) |
| AD model fitted at 4 m, share-of-uplift rule | none (unmoved) | **1.00** | **0.01** | **1.00** | **0.17** | **187** |
| | independent, 10 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.16 (0.16 to 0.17) | 189 (185 to 194) |
| | common shift, 10 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.16 (0.15 to 0.17) | 189 (183 to 195) |
| | independent, 20 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.15 (0.14 to 0.16) | 196 (191 to 203) |
| | common shift, 20 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.15 (0.13 to 0.15) | 196 (191 to 204) |
| AD model fitted at 8 m, share-of-uplift rule | none (unmoved) | **1.00** | **0.01** | **1.00** | **0.17** | **188** |
| | independent, 10 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.16 (0.15 to 0.17) | 189 (186 to 194) |
| | common shift, 10 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.16 (0.15 to 0.17) | 190 (184 to 195) |
| | independent, 20 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.15 (0.13 to 0.16) | 196 (191 to 203) |
| | common shift, 20 m | 1.00 (0.99 to 1.00) | 0.01 (0.01 to 0.01) | 1.00 (1.00 to 1.00) | 0.14 (0.13 to 0.15) | 197 (192 to 205) |
| AD model fitted at 2 m, incision-to-diffusion rule (calibrated with its own K and D) | none (unmoved) | **0.04** | **0.01** | **0.55** | **0.15** | **188** |
| | independent, 10 m | 0.06 (0.03 to 0.12) | 0.02 (0.01 to 0.03) | 0.54 (0.48 to 0.58) | 0.16 (0.14 to 0.18) | 187 (181 to 193) |
| | common shift, 10 m | 0.07 (0.01 to 0.12) | 0.02 (0.01 to 0.03) | 0.52 (0.48 to 0.57) | 0.16 (0.14 to 0.18) | 188 (177 to 195) |
| | independent, 20 m | 0.07 (0.03 to 0.13) | 0.02 (0.01 to 0.03) | 0.49 (0.43 to 0.57) | 0.15 (0.13 to 0.18) | 193 (185 to 199) |
| | common shift, 20 m | 0.09 (0.01 to 0.13) | 0.02 (0.00 to 0.03) | 0.48 (0.42 to 0.54) | 0.15 (0.13 to 0.16) | 192 (184 to 199) |
| AD model fitted at 4 m, incision-to-diffusion rule (calibrated with its own K and D) | none (unmoved) | **0.04** | **0.01** | **0.57** | **0.18** | **193** |
| | independent, 10 m | 0.07 (0.03 to 0.12) | 0.01 (0.01 to 0.02) | 0.57 (0.51 to 0.63) | 0.18 (0.16 to 0.20) | 193 (186 to 199) |
| | common shift, 10 m | 0.09 (0.06 to 0.12) | 0.02 (0.01 to 0.02) | 0.57 (0.48 to 0.64) | 0.17 (0.15 to 0.22) | 192 (180 to 202) |
| | independent, 20 m | 0.07 (0.03 to 0.13) | 0.01 (0.01 to 0.03) | 0.55 (0.49 to 0.63) | 0.16 (0.14 to 0.19) | 196 (189 to 206) |
| | common shift, 20 m | 0.07 (0.04 to 0.15) | 0.01 (0.01 to 0.03) | 0.54 (0.46 to 0.63) | 0.16 (0.12 to 0.20) | 195 (185 to 209) |
| AD model fitted at 8 m, incision-to-diffusion rule (calibrated with its own K and D) | none (unmoved) | **0.07** | **0.02** | **0.66** | **0.19** | **176** |
| | independent, 10 m | 0.12 (0.06 to 0.18) | 0.02 (0.01 to 0.04) | 0.64 (0.58 to 0.70) | 0.18 (0.17 to 0.20) | 176 (171 to 183) |
| | common shift, 10 m | 0.12 (0.07 to 0.15) | 0.03 (0.01 to 0.03) | 0.64 (0.61 to 0.69) | 0.18 (0.16 to 0.20) | 175 (168 to 184) |
| | independent, 20 m | 0.10 (0.06 to 0.16) | 0.02 (0.01 to 0.04) | 0.58 (0.49 to 0.66) | 0.16 (0.14 to 0.19) | 183 (175 to 192) |
| | common shift, 20 m | 0.09 (0.03 to 0.18) | 0.02 (0.01 to 0.04) | 0.54 (0.48 to 0.63) | 0.16 (0.13 to 0.18) | 185 (173 to 191) |

### Main columns for the sensitivity rows

| surface and rule | error | hit rate at 50 m | accuracy at 50 m | root of H (m) |
|---|---|---|---|---|
| Real landscape, area × slope² rule at 453 m² | none (unmoved) | **0.48** | **0.18** | **167** |
| | independent, 10 m | 0.48 (0.40 to 0.55) | 0.17 (0.14 to 0.21) | 168 (163 to 173) |
| | common shift, 10 m | 0.48 (0.39 to 0.60) | 0.17 (0.13 to 0.24) | 167 (163 to 173) |
| | independent, 20 m | 0.42 (0.33 to 0.51) | 0.15 (0.12 to 0.18) | 173 (167 to 181) |
| | common shift, 20 m | 0.43 (0.27 to 0.54) | 0.15 (0.09 to 0.21) | 171 (167 to 180) |
| AD model fitted at 2 m, share-of-uplift rule | none (unmoved) | **1.00** | **0.04** | **271** |
| | independent, 10 m | 1.00 (1.00 to 1.00) | 0.04 (0.03 to 0.04) | 272 (268 to 275) |
| | common shift, 10 m | 1.00 (1.00 to 1.00) | 0.04 (0.03 to 0.04) | 272 (269 to 274) |
| | independent, 20 m | 1.00 (1.00 to 1.00) | 0.03 (0.03 to 0.04) | 276 (271 to 281) |
| | common shift, 20 m | 1.00 (1.00 to 1.00) | 0.03 (0.03 to 0.03) | 276 (271 to 279) |
| AD model fitted at 4 m, share-of-uplift rule | none (unmoved) | **1.00** | **0.04** | **270** |
| | independent, 10 m | 1.00 (1.00 to 1.00) | 0.04 (0.04 to 0.04) | 271 (267 to 274) |
| | common shift, 10 m | 1.00 (1.00 to 1.00) | 0.04 (0.04 to 0.04) | 270 (268 to 273) |
| | independent, 20 m | 1.00 (1.00 to 1.00) | 0.03 (0.03 to 0.04) | 275 (269 to 280) |
| | common shift, 20 m | 1.00 (1.00 to 1.00) | 0.03 (0.03 to 0.03) | 275 (270 to 278) |
| AD model fitted at 8 m, share-of-uplift rule | none (unmoved) | **1.00** | **0.04** | **271** |
| | independent, 10 m | 1.00 (1.00 to 1.00) | 0.04 (0.03 to 0.04) | 271 (268 to 275) |
| | common shift, 10 m | 1.00 (1.00 to 1.00) | 0.04 (0.04 to 0.04) | 271 (268 to 274) |
| | independent, 20 m | 1.00 (1.00 to 1.00) | 0.03 (0.03 to 0.04) | 275 (270 to 280) |
| | common shift, 20 m | 1.00 (1.00 to 1.00) | 0.03 (0.03 to 0.03) | 275 (270 to 278) |
| AD model fitted at 2 m, incision-to-diffusion rule (calibrated with its own K and D) | none (unmoved) | **0.15** | **0.03** | **264** |
| | independent, 10 m | 0.19 (0.12 to 0.24) | 0.04 (0.03 to 0.06) | 264 (261 to 268) |
| | common shift, 10 m | 0.19 (0.15 to 0.22) | 0.04 (0.03 to 0.06) | 264 (260 to 266) |
| | independent, 20 m | 0.18 (0.12 to 0.24) | 0.04 (0.03 to 0.06) | 267 (262 to 272) |
| | common shift, 20 m | 0.18 (0.13 to 0.25) | 0.04 (0.03 to 0.05) | 268 (261 to 271) |
| AD model fitted at 4 m, incision-to-diffusion rule (calibrated with its own K and D) | none (unmoved) | **0.19** | **0.04** | **272** |
| | independent, 10 m | 0.22 (0.16 to 0.28) | 0.04 (0.03 to 0.06) | 273 (269 to 278) |
| | common shift, 10 m | 0.24 (0.19 to 0.27) | 0.05 (0.04 to 0.06) | 274 (267 to 276) |
| | independent, 20 m | 0.22 (0.15 to 0.28) | 0.04 (0.03 to 0.06) | 276 (271 to 283) |
| | common shift, 20 m | 0.21 (0.16 to 0.27) | 0.04 (0.04 to 0.06) | 276 (268 to 281) |
| AD model fitted at 8 m, incision-to-diffusion rule (calibrated with its own K and D) | none (unmoved) | **0.30** | **0.08** | **240** |
| | independent, 10 m | 0.30 (0.22 to 0.36) | 0.07 (0.05 to 0.09) | 241 (237 to 246) |
| | common shift, 10 m | 0.30 (0.24 to 0.36) | 0.07 (0.06 to 0.09) | 241 (236 to 244) |
| | independent, 20 m | 0.25 (0.16 to 0.31) | 0.06 (0.04 to 0.07) | 246 (240 to 253) |
| | common shift, 20 m | 0.22 (0.15 to 0.31) | 0.05 (0.03 to 0.08) | 245 (238 to 250) |

### Notes

- Code: `reports/v2/scripts/a33c_jitter.py` (rules in its header; random seed 3307). Inputs: Steve's heads and hollows in `data/ttv/` (hashes checked), run `20261207T181354Z_a33_ttv_ad_heads_all_heads` (`heads/head_sets.npz`, `heads/dist_<row>.npy`, `hitrate/table.json`), the Addendum 27 run's stored 12 m lidar products and picks. Outputs: `<run>/jitter/draws.npz`, `summary.json`, `tables.md`, `caption.json`.
- Only the two nearest-head distances the rules need are computed per draw, each in one pass over the lidar's flow routing; they match the stored full distance tables for the unmoved heads.
- Choices made: a pick with no domain cell within 5 m would stay among the 67 as a head that cannot be hit (this never happened); a pick that leaves the stored 12 m crop would have no threshold value (this never happened); heads are the stored heads inside the study area, as in the hit-rate follow-up.
- Jobs on `serc`, 2 CPUs each: 55065257 stopped after 25 s on the code's own check (my snap did not yet use Addendum 28's candidate cells; fixed to match), 55065377 (142 s), 55066050 (134 s, caption sentence only). About 0.17 core-hours in total.
- The barred layers were not read. Nothing was merged or tagged.
