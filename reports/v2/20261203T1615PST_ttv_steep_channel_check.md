# Tennessee Valley: are the cells at the slope limit beside channel cells steeper than the critical slope? (second quick check on Addendum 29)

Branch `v2.3-tiles`. Stored output only: no new solve, no package change. Nothing merged or tagged. Follows `20261203T1605PST_ttv_clip_location_check.md` and uses its rules and valley-floor mask. Inputs: run `20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot` (surfaces, networks and clipped cells at S_c = 0.561321) and the Addendum 23 domain. Code: `reports/v2/scripts/a29c_steep_channel.py`; results in that run's `steepcheck/`.

**The question.** A channel cell's stream-power bed slope is S0 = 4.859 A^-0.33, which exceeds the critical slope of 0.561 where the drainage area A is under 693 m². Where a channel is that steep, the hillslope beside it cannot follow it and must sit at the limit. Is that where the cells at the limit are?

## 1. Reading

| reading | rule (fixed in the code before any result) | value | verdict |
|---|---|---|---|
| **S-1** | on the first-pass network inside the study area, at least half of the hillslope cells at the limit have a steep nearest channel cell, and that share is at least twice the share for all interior hillslope cells | 46.3 % (21,555 of 46,541) against 14.5 %; enrichment 3.19 | **does not hold**: the enrichment condition is met, the one-half condition is missed by 3.7 points |

Over the whole domain the share is 49.6 % (enrichment 2.66), also short of one half. The realised-slope version gives the same numbers to every digit shown: the stored bed slope equals S0 within 5 % at 99.98 % of channel cells (median difference 0.001 %), and the same cells are steep by both.

## 2. Observations

1. **Steep channel cells explain a large part, not most.** Inside the study area on the first-pass network, a hillslope cell whose nearest channel cell is steep is at the limit 7.9 % of the time, against 1.5 % where it is not, a factor of five. But 54 % of the cells at the limit have a nearest channel cell that is not steep by this rule.
2. **Many of the rest are just under the line.** The median S0 at the nearest channel cell is 0.54 for cells at the limit (middle half 0.23 to 0.75) and 0.22 for the others (Figure 1). The red curve is already high from about 0.4 upward; a bed at 0.5 leaves the hillslope beside it almost no room below the limit. There are also separate spikes at low S0 (under 0.1, and near 0.27), which are cells beside large channels (S0 under 0.1 means a drainage area above about 130,000 m²); the 1605 report's trunk-valley patch is probably among them, which I did not check cell by cell. This check does not say why those are at the limit.
3. **Every steep channel cell on the model's own networks is a gained cell.** On the first-pass network 1,263 of 5,167 gained cells are steep (24 %), 624 of them inside the study area, and none of the 17,260 kept cells is. The control has 196 steep cells of 20,995 (0.9 %), all at the tips of the lidar's network, and they do the same thing there: 21 % of the control's cells at the limit are beside them, on 2.7 % of the hillslope (enrichment 7.8).
4. **The gained channels start at about the area where S0 equals the critical slope.** The median drainage area at the upper end of a gained channel is 732 m² inside the study area (middle half 324 to 1,576 m²; 576 m² over the domain); 24 of 50 gained channels there (44 of 77 over the domain) start with a bed steeper than the critical slope.
5. **The second-pass network is the same** (45.6 % inside the study area, enrichment 3.21; 54.6 % over the domain).

**Where this is weak.** "Nearest channel cell" is a Euclidean nearest cell, not the cell the hillslope cell drains to; a cell on a fan above a channel tip can be nearest to a cell a little down the channel whose S0 is already under 0.561. The reading therefore depends on a sharp line at S_c through a distribution that is continuous across it (observation 2). The check is an association at one critical slope on stored surfaces; it does not show that moving the channel heads down to areas above 693 m² would remove the cells at the limit. The "kept runs" columns of Table 2 are of little use: the kept cells form one to four connected pieces, so there is no population of upper ends to take a median over.

## 3. Tables

**Table 1 (S-1). Hillslope cells and the steepness of their nearest channel cell, at S_c = 0.561.** "Hillslope" is an interior cell that is not valley floor (the 1605 report's rule). Enrichment is the share among cells at the limit over the share among all interior hillslope cells.

| network | scope | interior hillslope cells | of them at the limit | nearest channel cell steep: all hillslope cells | nearest channel cell steep: cells at the limit | enrichment | at the limit, where the nearest channel cell is steep | at the limit, where it is not | realised-slope version: all / at the limit / enrichment |
|---|---|---|---|---|---|---|---|---|---|
| the lidar's network (control) | M&D study area | 1,893,004 | 12,446 (0.66%) | 2.7% | 2,659 (**21.4%**) | **7.82** | 5.14% | 0.53% | 2.7% / 21.4% / 7.82 |
| the lidar's network (control) | whole domain | 2,953,558 | 20,913 (0.71%) | 4.4% | 5,590 (**26.7%**) | **6.09** | 4.31% | 0.54% | 4.4% / 26.7% / 6.09 |
| the model's own first-pass network | M&D study area | 1,893,575 | 46,541 (2.46%) | 14.5% | 21,555 (**46.3%**) | **3.19** | 7.85% | 1.54% | 14.5% / 46.3% / 3.19 |
| the model's own first-pass network | whole domain | 2,950,582 | 126,348 (4.28%) | 18.6% | 62,716 (**49.6%**) | **2.66** | 11.41% | 2.65% | 18.6% / 49.6% / 2.66 |
| the second-pass network of the added variant | M&D study area | 1,892,678 | 19,561 (1.03%) | 14.2% | 8,918 (**45.6%**) | **3.21** | 3.31% | 0.66% | 14.2% / 45.6% / 3.21 |
| the second-pass network of the added variant | whole domain | 2,944,338 | 106,043 (3.60%) | 15.0% | 57,909 (**54.6%**) | **3.64** | 13.10% | 1.92% | 15.0% / 54.6% / 3.64 |

**Table 2 (S-2, descriptive). Steep channel cells and the upper ends of channel runs.** Runs are 8-connected; a run's upper end is its cell with the smallest drainage area; "upper end steep" counts runs whose upper end has S0 above 0.561 (A under 693 m²).

| network | scope | channel cells | steep (S0 above S_c) | steep by the realised slope | gained cells: steep | kept cells: steep | gained runs: number, median A at the upper end (middle half), upper end steep | kept runs: number, median A at the upper end (middle half), upper end steep |
|---|---|---|---|---|---|---|---|---|
| the lidar's network (control) | M&D study area | 14,289 | 120 (0.8%) | 120 (0.8%) | – | 120 of 14,289 (0.8%) | – | 1; 175 m² (175 to 175); 1 |
| the lidar's network (control) | whole domain | 20,995 | 196 (0.9%) | 196 (0.9%) | – | 196 of 20,995 (0.9%) | – | 4; 249 m² (163 to 895); 3 |
| the model's own first-pass network | M&D study area | 14,352 | 624 (4.3%) | 624 (4.3%) | 624 of 2,559 (24.4%) | 0 of 11,793 (0.0%) | 50; 732 m² (324 to 1,576); 24 | 2; 2,640 m² (1,960 to 3,320); 0 |
| the model's own first-pass network | whole domain | 22,427 | 1,263 (5.6%) | 1,263 (5.6%) | 1,263 of 5,167 (24.4%) | 0 of 17,260 (0.0%) | 77; 576 m² (277 to 1,469); 44 | 4; 2,676 m² (1,334 to 5,632); 0 |
| the second-pass network of the added variant | M&D study area | 14,894 | 737 (4.9%) | 737 (4.9%) | 737 of 3,319 (22.2%) | 0 of 11,575 (0.0%) | 68; 716 m² (298 to 1,834); 33 | 2; 2,637 m² (1,956 to 3,318); 0 |
| the second-pass network of the added variant | whole domain | 24,635 | 1,433 (5.8%) | 1,433 (5.8%) | 1,433 of 7,221 (19.8%) | 0 of 17,414 (0.0%) | 100; 678 m² (329 to 1,720); 50 | 4; 2,637 m² (1,239 to 5,632); 0 |

## 4. Figure

**Figure 1. Are the hillslope cells at the slope limit beside channel cells steeper than the critical slope?** `figures/a29c/fig1_steep_channel.png`
- How to read: The model's own first-pass network, inside the M&D study area, critical slope 0.561. Every interior hillslope cell (valley floor left out) is placed by the stream-power bed slope S0 = 4.859 A^-0.33 of its nearest channel cell. Red: the cells at the slope limit. Grey: the cells not at it. Each curve is a share of its own group, in 40 bins of equal width on the logarithmic horizontal axis; the vertical axis is linear. Right of the dashed line the nearest channel cell is steeper than the critical slope (drainage area under about 700 m²).
- What it shows: Nearest channel cell steeper than the critical slope: 46.3% of the 46,541 cells at the limit and 14.5% of all 1,893,575 interior hillslope cells (enrichment 3.19). Median S0 at the nearest channel cell: 0.54 for cells at the limit (middle half 0.23 to 0.75), 0.22 for the others (0.15 to 0.38).

Rendered and looked at once; no overlapping text, nothing changed after the render.

## 5. Rules and choices

All fixed in the docstring and constants of `a29c_steep_channel.py` before the job ran.

1. **Interior hillslope cell, clipped cell, study area, valley floor:** those of `a29b_clip_location.py`; the floor is recomputed with its function and its cell count (138,244) asserted.
2. **A:** the Addendum 23 1 m lidar D8 drainage area, which the model's channel profile uses. **S0** = k_s A^-0.33 with k_s = U / K0 = 4.859 (asserted). **Steep:** S0 above 0.561321.
3. **Realised bed slope:** the stored surface's drop to the cell's D8 receiver over the step length; four channel cells per network have no receiver in the grid (presumably the four outlets) and are not steep by this version.
4. **Nearest channel cell:** Euclidean, on the 1 m grid, over that network's channel cells.
5. **Scope:** a hillslope cell is counted by its own position; a channel cell or a run's upper end by its own.
6. **S-1:** both conditions, on the first-pass network inside the study area, with S0.
7. **Runs:** 8-connected sets of gained cells and of kept cells; on the control every channel cell is "kept".
8. **Figure:** 40 bins of equal logarithmic width over the range of S0 present; each group normalised to itself.
9. **Added to the table, not asked for:** the share of hillslope cells at the limit where the nearest channel cell is steep and where it is not.

## 6. Run record

One job on `serc`, no account flag, 2 CPUs: 54603862, `a29c_steep`, completed (limit 20 min; under 0.02 core-hours). No heavy work on a login node. The barred `channels` and `channel_heads` layers are not read. The script imports `a29b_clip_location.py` (committed) and `a29_common.py` (Addendum 29, not yet committed when this was written).
