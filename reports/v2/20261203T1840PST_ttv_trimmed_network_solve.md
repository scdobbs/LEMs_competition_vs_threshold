# Tennessee Valley: with the steep channel tips trimmed from the model's own first-pass network, does the share of cells at the slope limit fall to the control's? (third quick check on Addendum 29)

Branch `v2.3-tiles`. One new solve and its one allowed retry; no package change. Nothing merged or tagged. Follows `20261203T1615PST_ttv_steep_channel_check.md` and uses the rules of that report and of `20261203T1605PST_ttv_clip_location_check.md`. Inputs: run `20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot` (stored first-pass and control solves at S_c = 0.561321) and the Addendum 23 domain. Code: `reports/v2/scripts/a29d_trimmed_solve.py`; results in that run's `trim/`.

**The question.** A channel cell's stream-power bed slope S0 = 4.859 A^-0.33 exceeds the critical slope of 0.561321 where A is under A_min = 692.5 m². The first-pass network has 1,263 such cells, all gained. If they are made hillslope, does the share of interior cells at the slope limit fall to about the control's?

## 1. Reading

| reading | rule (fixed in the code before any result) | value | verdict |
|---|---|---|---|
| **T-1** | the trimmed solve converges, and inside the study area its share of interior cells at the limit is at most 1.0 % | not converged (first solve and retry); 1.33 % on the last iterate (control 0.96 %, untrimmed 2.97 %) | **does not hold**, on both conditions |
| **T-2** (descriptive) | cells trimmed; change in the share at the limit inside and outside the study area | 1,263 trimmed (624 inside). Inside: 2.97 % to 1.33 %. Outside: 7.42 % to 1.22 %. Whole domain: 4.57 % to 1.29 % | – |

**Neither solve converged, so every trimmed-network number below is from an unconverged iterate.** The first solve stopped on a failed line search after 38 iterations with a relative residual of 6.3e-6; the retry ran to the cap of 60 and stopped at 3.7e-6 (the stored solves converge to about 1e-15). The two iterates agree closely: 39,762 and 39,755 interior cells at the limit, 39,711 in common, 95 differing; misfit 606.35 and 606.37 m². The tables and the map use the retry.

## 2. Observations

1. **The trim removes most of the excess, not all of it.** Inside the study area the trimmed network has 26,178 cells at the limit against 58,461 untrimmed and 18,829 for the control: 81 % of the gap to the control is closed. Outside the study area the fall is larger (82,235 to 13,577; control 8,734).
2. **What remains above the control inside the study area is mostly valley floor.** Hillslope cells at the limit fall from 46,541 to 14,254 (0.72 % of interior cells; control 12,446, 0.63 %). Valley-floor cells at the limit do not move: 11,924 against 11,920 untrimmed (control 6,383). The floor cells alone put the share above 1.0 %.
3. **The cells that were beside a steep channel cell are no longer at the limit.** Inside the study area 0.22 % of them are at the limit after the trim (7.85 % before), fewer than among the other hillslope cells (0.84 %, from 1.54 %). The other hillslope cells also improve, so the effect of the tips reached beyond the cells nearest to them.
4. **On the map the remaining cells are a few compact patches.** The largest is on the trunk valley floor and the fan above it, beside a gained channel that remains; several others sit at the upper ends of remaining gained channels or where a trimmed tip joined one. The broad patches beside the trimmed tips in the 1605 report's Figure 1 are gone.
5. **The trimmed problem is harder for Newton than the untrimmed one.** The untrimmed network converged in 7 iterations from the neighbouring S_c; here the residual falls by three orders of magnitude in about 10 iterations and then creeps, with line-search steps of 1/8 to 1/500. The misfit inside the study area is unchanged by the trim (606.4 against 605.5 m²; control 550.6).

**Where this is weak.** The numbers are from an iterate with a mass-balance error of 4e-5, not a solution; the agreement of the two attempts suggests the cells at the limit would change little with convergence, but that is not shown. The trim uses a sharp line at A_min; the 1615 report found the cells at the limit already common beside channel cells with S0 of 0.4 to 0.56, which are not trimmed. I did not test why the valley-floor cells are at the limit on the first-pass network and not on the control.

## 3. Tables

**Table 1. The three solves at S_c = 0.561321.** "Steep" is S0 above S_c (A under 692.5 m²). Control and untrimmed rows are from stored output.

| network | channel cells (steep) | Newton | iterations | mass-balance error | misfit inside the study area (m²) |
|---|---|---|---|---|---|
| the lidar's network (control) | 20,995 (196) | converged (tolerance) | 7 | +8.1e-14 | 550.6 |
| the model's own first-pass network, untrimmed | 22,427 (1,263) | converged (tolerance) | 7 | +1.2e-12 | 605.5 |
| the first-pass network, trimmed: first solve, from the first-pass solve at S_c 0.561321 | 21,164 (0) | not converged (line search failed) | 38 | -5.9e-05 | 606.4 |
| the first-pass network, trimmed: retry, from the first-pass solve at S_c 0.58 | 21,164 (0) | not converged (cap reached) | 60 | +3.7e-05 | 606.4 |

**Table 2. Interior cells at the slope limit.** Valley floor is the 1605 report's rule; the last column is the 1615 report's measure on each row's own network. The trimmed rows are the retry's last iterate.

| network | scope | interior cells | at the limit, all | of them valley floor | hillslope cells at the limit ÷ interior cells | ÷ interior hillslope cells | nearest channel cell steep: all hillslope / at the limit / enrichment |
|---|---|---|---|---|---|---|---|
| the lidar's network (control) | M&D study area | 1,970,175 | 18,829 (**0.96%**) | 6,383 | 12,446 (0.63%) | 0.66% | 2.7% / 21.4% / 7.82 |
| the lidar's network (control) | outside the study area | 1,112,706 | 8,734 (**0.78%**) | 267 | 8,467 (0.76%) | 0.80% | 7.3% / 34.6% / 4.71 |
| the lidar's network (control) | whole domain | 3,082,881 | 27,563 (**0.89%**) | 6,650 | 20,913 (0.68%) | 0.71% | 4.4% / 26.7% / 6.09 |
| the model's own first-pass network, untrimmed | M&D study area | 1,970,009 | 58,461 (**2.97%**) | 11,920 | 46,541 (2.36%) | 2.46% | 14.5% / 46.3% / 3.19 |
| the model's own first-pass network, untrimmed | outside the study area | 1,108,660 | 82,235 (**7.42%**) | 2,428 | 79,807 (7.20%) | 7.55% | 26.0% / 51.6% / 1.98 |
| the model's own first-pass network, untrimmed | whole domain | 3,078,669 | 140,696 (**4.57%**) | 14,348 | 126,348 (4.10%) | 4.28% | 18.6% / 49.6% / 2.66 |
| the first-pass network, trimmed | M&D study area | 1,971,850 | 26,178 (**1.33%**) | 11,924 | 14,254 (0.72%) | 0.75% | none steep |
| the first-pass network, trimmed | outside the study area | 1,110,561 | 13,577 (**1.22%**) | 2,392 | 11,185 (1.01%) | 1.06% | none steep |
| the first-pass network, trimmed | whole domain | 3,082,411 | 39,755 (**1.29%**) | 14,316 | 25,439 (0.83%) | 0.86% | none steep |

**Table 3 (added). Hillslope cells whose nearest channel cell on the untrimmed network was steep, and the others.**

| network | scope | hillslope cells formerly beside a steep cell: at the limit | the other hillslope cells: at the limit |
|---|---|---|---|
| the model's own first-pass network, untrimmed | M&D study area | 21,555 of 274,607 (7.85%) | 24,986 of 1,618,968 (1.54%) |
| the model's own first-pass network, untrimmed | outside the study area | 41,161 of 275,203 (14.96%) | 38,646 of 781,804 (4.94%) |
| the model's own first-pass network, untrimmed | whole domain | 62,716 of 549,810 (11.41%) | 63,632 of 2,400,772 (2.65%) |
| the first-pass network, trimmed | M&D study area | 597 of 276,448 (0.22%) | 13,657 of 1,618,968 (0.84%) |
| the first-pass network, trimmed | outside the study area | 1,530 of 277,104 (0.55%) | 9,655 of 781,804 (1.23%) |
| the first-pass network, trimmed | whole domain | 2,127 of 553,552 (0.38%) | 23,312 of 2,400,772 (0.97%) |

## 4. Figure

**Figure 1. With the steep channel tips removed from the model's own first-pass network, where are the cells at the slope limit?** `figures/a29d/fig1_trimmed_solve.png`
- How to read: The Addendum 23 domain on the 1 m lidar hillshade (light from the upper left, north up); the black line is the M&D study area. The nonlinear split model is solved at a critical slope of 0.561 on its own first-pass network with the gained channel cells of drainage area under 693 m² removed (yellow); those cells are hillslope in this solve. Red: interior hillslope cells held at the slope limit. Blue: the same on a valley floor (12 m slope under 0.10, joined to a channel of the lidar's network). Cyan: gained channel cells that remain. Dark blue: channel cells also on the lidar's network. Compare with Figure 1 of the 1605 report, which shows the untrimmed solve.
- What it shows: 1,263 channel cells trimmed (624 inside the study area). The solve did not converge in 60 iterations; the cells shown are those of its last iterate. Cells at the limit, whole domain: 39,755 (1.29% of interior cells; untrimmed 4.57%), of them 14,316 on valley floor. Inside the study area: 26,178 (1.33%; untrimmed 2.97%), of them 11,924 on valley floor.

Rendered and looked at once; no overlapping text, nothing changed after the render.

## 5. Rules and choices

All fixed in the docstring and constants of `a29d_trimmed_solve.py` before the job ran.

1. **A_min** = (k_s / S_c)^(1/0.33) with k_s = U / K0 = 4.859 (asserted): 692.5 m², asserted within 1 m² of 693.
2. **Trimmed network:** the first-pass network (22,427 cells) less its gained cells with the Addendum 23 1 m lidar D8 area under A_min: 21,164 cells. Kept cells untouched (asserted).
3. **Receiver check:** every remaining channel cell's D8 receiver is a remaining channel cell, an outlet, a cell outside the domain, or absent. 0 cells fail; 4 have no receiver in the grid.
4. **Solve:** `a29_pilot.evaluate` unchanged: nonlinear split model, flux form, tangent clip, U = 65 m/Myr, D = 0.0025 m²/yr, K = K0, S_c = 0.561321, Addendum 23 domain options, Newton cap 60 (an argument). Start: the stored first-pass solve at S_c 0.561321; trimmed cells are hillslope unknowns starting at their stored elevation. One retry from the stored first-pass solve at S_c 0.58. No ladder, nothing else.
5. **Interior cell, cell at the limit:** the pilot's. **Valley floor, study area:** the 1605 report's. **Steep nearest channel cell, share, enrichment:** the 1615 report's, on each row's own network.
6. **T-1:** converged (first solve or retry) and cells at the limit ÷ interior cells inside the study area at most 0.010.
7. **Added, not asked for:** the "outside the study area" rows, the two hillslope-only denominators, and Table 3.
8. **No converged surface is stored** (the script saves a surface only on convergence); the cells at the limit of both attempts are in `trim/N1T_clip.npz`.

## 6. Run record

Estimate printed first: 1.2 h (a first solve failing after 30 iterations and a retry of 25), worst case 2.5 h. Two jobs on `serc`, no account flag, 1 CPU: 54605550 `a29d_solve`, completed in 2 h 04 min (limit 2 h 20 min, 1.9 x the estimate; first solve 2,868 s, retry 4,555 s); 54605552 `a29d_report`, completed in 32 s. 2.1 core-hours, 1.7 x the estimate, because the retry ran to the cap. No heavy work on a login node. The barred `channels` and `channel_heads` layers are not read. The script imports `a29c_steep_channel.py` (committed) and `a29_common.py` and `a29_pilot.py` (Addendum 29, not yet committed when this was written).
