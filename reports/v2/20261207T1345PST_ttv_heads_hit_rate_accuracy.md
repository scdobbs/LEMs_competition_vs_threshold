# [2026-12-07 13:45 PST] Tennessee Valley: hit rate and accuracy of each model's channel heads

A quick follow-up to Addendum 33. Stored output only: no model solve, no package change. Branch v2.3-tiles.

## Why

Scoring hollow by hollow flatters a model that makes many heads: some channel passes near almost every mapped head. Here heads are scored from both sides. The rules below were fixed in the code before any result was looked at.

## Rules

- **Hit rate at X:** the share of the 67 mapped heads that have at least one of the surface's heads within X m.
- **Accuracy at X:** the share of the surface's heads inside the M&D study area that are within X m of at least one mapped head. A head whose flow path never meets a mapped head's path counts as not within X.
- **X:** 50 m is primary; 25 m and 100 m are sensitivities. Within means at or under X.
- **Distance:** the flow-path distance of Addendum 33 on the lidar's 1 m D8: down from each of the two heads to where their paths first meet, both legs added.
- **Carried over unchanged from Addendum 33:** the heads, the study-area rule, the number of heads inside the study area, and the all-heads misfit (root of H and the median pair distance). The code reproduces the stored misfit from the stored distances before it computes anything new.

## Table

Counts are in brackets: mapped heads hit, of 67, and the surface's heads near a mapped head. Higher is better for hit rate and accuracy; lower is better for the misfit columns.

| surface and rule | heads inside the study area | hit rate at 25 m (mapped heads hit, of 67) | hit rate at 50 m | hit rate at 100 m | accuracy at 25 m (its heads near a mapped head) | accuracy at 50 m | accuracy at 100 m | all-heads misfit, root of H (m) | median pair distance (m) |
|---|---|---|---|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 876 m² | 98 | 0.21 (14) | **0.48** (32) | 0.64 (43) | 0.15 (15) | **0.35** (34) | 0.54 (53) | 128 | 81 |
| AD model, share-of-uplift rule (incision at least half of uplift) | 260,634 | 1.00 (67) | **1.00** (67) | 1.00 (67) | 0.01 (2,147) | **0.03** (8,982) | 0.15 (39,355) | 283 | 194 |
| AD model, incision-to-diffusion rule calibrated at the mapped heads | 346 | 0.07 (5) | **0.19** (13) | 0.51 (34) | 0.01 (5) | **0.05** (16) | 0.15 (53) | 274 | 200 |
| AD model, area × slope² rule at 876 m² | 75 | 0.00 (0) | **0.00** (0) | 0.10 (7) | 0.00 (0) | **0.00** (0) | 0.24 (18) | 211 | 162 |
| Linear split model, self-consistent, K and D held | 89 | 0.12 (8) | **0.40** (27) | 0.45 (30) | 0.12 (11) | **0.37** (33) | 0.47 (42) | 203 | 105 |
| Nonlinear split model, one pass | 72 | 0.16 (11) | **0.34** (23) | 0.55 (37) | 0.18 (13) | **0.36** (26) | 0.62 (45) | 168 | 71 |
| Nonlinear split model, one pass, with the minimum-area rule | 63 | 0.15 (10) | **0.33** (22) | 0.55 (37) | 0.17 (11) | **0.38** (24) | 0.67 (42) | 168 | 90 |

Sensitivity rows:

| surface and rule | heads inside the study area | hit rate at 25 m (mapped heads hit, of 67) | hit rate at 50 m | hit rate at 100 m | accuracy at 25 m (its heads near a mapped head) | accuracy at 50 m | accuracy at 100 m | all-heads misfit, root of H (m) | median pair distance (m) |
|---|---|---|---|---|---|---|---|---|---|
| Real landscape, area × slope² rule at 453 m² | 229 | 0.25 (17) | **0.48** (32) | 0.79 (53) | 0.08 (19) | **0.18** (41) | 0.40 (91) | 167 | 121 |
| AD model fitted at 2 m, share-of-uplift rule | 409,820 | 1.00 (67) | **1.00** (67) | 1.00 (67) | 0.01 (3,901) | **0.04** (16,409) | 0.16 (67,570) | 271 | 189 |
| AD model fitted at 4 m, share-of-uplift rule | 424,820 | 1.00 (67) | **1.00** (67) | 1.00 (67) | 0.01 (4,202) | **0.04** (17,549) | 0.17 (71,381) | 270 | 187 |
| AD model fitted at 8 m, share-of-uplift rule | 438,089 | 1.00 (67) | **1.00** (67) | 1.00 (67) | 0.01 (4,238) | **0.04** (17,862) | 0.17 (72,790) | 271 | 188 |
| AD model fitted at 2 m, incision-to-diffusion rule (calibrated with its own K and D) | 318 | 0.04 (3) | **0.15** (10) | 0.55 (37) | 0.01 (3) | **0.03** (11) | 0.15 (49) | 264 | 188 |
| AD model fitted at 4 m, incision-to-diffusion rule (calibrated with its own K and D) | 357 | 0.04 (3) | **0.19** (13) | 0.57 (38) | 0.01 (3) | **0.04** (15) | 0.18 (63) | 272 | 193 |
| AD model fitted at 8 m, incision-to-diffusion rule (calibrated with its own K and D) | 338 | 0.07 (5) | **0.30** (20) | 0.66 (44) | 0.02 (6) | **0.08** (26) | 0.19 (64) | 240 | 176 |

## Figure

![Does each model put its channel heads where the field heads are, and no more of them?](figures/a33b/fig1_hit_rate_accuracy.png)

**How to read.** Each point or bar is one surface with one head rule. Blue circles are the AD model under three rules, red squares and the diamond are the split models under the area × slope² rule at 876 m², and the grey star is the real lidar under that same rule, which shows what the rule itself can do. Distances are measured along the lidar's 1 m flow paths, down from each of two heads to where their paths first meet. Left: across, the hit rate, the share of the 67 mapped heads that have one of the surface's heads within 50 m; up, the accuracy, the share of the surface's own heads (inside the M&D study area) that are within 50 m of a mapped head. The short line through each point runs from its values at 25 m (lower left end) to its values at 100 m (upper right end). The top-right corner is best: every mapped head found and no head without a mapped head near it. A surface that makes many heads moves right and down. Right: the all-heads misfit of Addendum 33, in which every head of the larger set (the surface's heads or the mapped heads) is paired with the nearest head of the other set; the bar is the root of the mean squared distance of the pairs and the white diamond the median distance. Lower is better. The dashed line marks the real landscape's bar.

**What it shows.** Real landscape, area × slope² rule: 98 heads, hit rate 0.48 (0.21 at 25 m, 0.64 at 100 m), accuracy 0.35 (0.15, 0.54), root of H 128 m, median pair distance 81 m; AD model, share-of-uplift rule: 260,634 heads, hit rate 1.00 (1.00 at 25 m, 1.00 at 100 m), accuracy 0.03 (0.01, 0.15), root of H 283 m, median pair distance 194 m; AD model, incision-to-diffusion rule: 346 heads, hit rate 0.19 (0.07 at 25 m, 0.51 at 100 m), accuracy 0.05 (0.01, 0.15), root of H 274 m, median pair distance 200 m; AD model, area × slope² rule: 75 heads, hit rate 0.00 (0.00 at 25 m, 0.10 at 100 m), accuracy 0.00 (0.00, 0.24), root of H 211 m, median pair distance 162 m; Linear split model, self-consistent: 89 heads, hit rate 0.40 (0.12 at 25 m, 0.45 at 100 m), accuracy 0.37 (0.12, 0.47), root of H 203 m, median pair distance 105 m; Nonlinear split model, one pass: 72 heads, hit rate 0.34 (0.16 at 25 m, 0.55 at 100 m), accuracy 0.36 (0.18, 0.62), root of H 168 m, median pair distance 71 m; Nonlinear split model, one pass, minimum-area rule: 63 heads, hit rate 0.33 (0.15 at 25 m, 0.55 at 100 m), accuracy 0.38 (0.17, 0.67), root of H 168 m, median pair distance 90 m. 67 heads were mapped.

The figure was rendered and looked at. The labels of the left panel were moved by hand after the first render because they overlapped; nothing else changed.

## Observations

- No AD row is near the top-right corner. The share-of-uplift rule finds every mapped head (hit rate 1.00) only because it makes 260,634 heads, and 3 % of them are within 50 m of a mapped head. The incision-to-diffusion rule calibrated at the mapped heads finds 13 of 67 with 5 % accuracy. The area × slope² rule on the AD surface finds none within 50 m.
- The three split-model rows sit together: hit rates 0.33 to 0.40 and accuracies 0.36 to 0.38 at 50 m, with 63 to 89 heads against 67 mapped.
- The real landscape through the same area × slope² rule has a hit rate of 0.48 and an accuracy of 0.35, so the split models are close to what the rule does on the real lidar, and the rule itself finds under half of the mapped heads within 50 m.
- The order of the surfaces is the same at 25, 50 and 100 m for the AD model against the split models. At 100 m the incision-to-diffusion rule's hit rate (0.51) reaches the split models' (0.45 to 0.55), but its accuracy stays at 0.15 against 0.47 to 0.67.
- Fitting the AD model at 2, 4 or 8 m changes little; the largest change is the incision-to-diffusion rule at 8 m (hit rate 0.30, accuracy 0.08).

## Appendix

- Code: `reports/v2/scripts/a33b_hitrate.py`. Inputs: run `20261207T181354Z_a33_ttv_ad_heads_all_heads` (`heads/dist_<row>.npy`, `heads/misfit.json`). Outputs: `<run>/hitrate/table.json`, `table.md`, `caption.json`.
- Jobs on `serc`, 2 CPUs each: 55062898 (table and figure, 22 s), 55063177 (figure again, labels only). Under 0.05 core-hours in total.
- Heads are the rule's seeds; for the share-of-uplift rule and the minimum-area row they are the upper ends of the channel cells, as in Addendum 33.
- The barred layers were not read. Nothing was merged or tagged.
