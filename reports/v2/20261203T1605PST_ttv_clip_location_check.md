# Tennessee Valley: where the cells at the slope limit are on the nonlinear model's own networks (quick check on Addendum 29)

Branch `v2.3-tiles`. Stored output only: no new solve, no package change. Nothing merged or tagged. Inputs: run `20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot` (`pilot/` surfaces and clipped cells at S_c = 0.561321 on the three networks) and the Addendum 23 domain. Code: `reports/v2/scripts/a29b_clip_location.py`; results in that run's `clipcheck/`.

**The question.** On the model's own first-pass network, 4.57 % of interior hillslope cells are at the slope limit at the fitted critical slope. Is that a hillslope problem, or is it valley floors and a few deeply cut gained channels?

## 1. Readings

| reading | rule (fixed in the code before any result) | value | verdict |
|---|---|---|---|
| **V-1, viable** | inside the M&D study area, on the first-pass network, the interior cells at the limit that are not valley floor are at most 1 % of interior cells | 2.36 % (46,541 of 1,970,009); the control by the same measure 0.63 % | **does not hold** |
| **G-1, gained channels are the cause** | at least half of the first-pass network's hillslope cells at the limit lie within 150 m of a gained channel run whose median bed-minus-lidar is below −10 m | 0.26 (32,621 of 126,348) | **does not hold** |

Reported beside the readings, not as readings: V-1 with interior hillslope cells as the denominator is 2.46 %; G-1 is 0.33 inside the study area and 0.24 with 8-connected runs.

## 2. Observations

1. **It is not valley floors.** On the first-pass network the valley floor holds 14,348 of the 140,696 cells at the limit (0.47 of the 4.57 percentage points; 0.61 of 2.97 inside the study area). The floor is over-represented (4.2 % of interior cells, 10 % of the cells at the limit; 11 % of floor cells are at the limit against 5 % on the control), but nine tenths of the cells at the limit are on hillslopes by this rule.
2. **It is gained channels, but not deeply cut ones.** Of the 126,348 hillslope cells at the limit, 125,719 are within 150 m of a gained channel cell; the median distance to one is 19 m (middle half 8 to 37 m), and 78 % are nearer to a gained cell than to a kept one. Only 26 % are near a run whose bed is more than 10 m below the lidar. The gained beds are not mostly below the lidar: over all 5,167 gained cells, bed minus lidar has a median of +4 m and a middle half of −27 to +23 m. Of the ten runs with the most cells (Table 3), six have a bed above the lidar at the median, one by 67 m.
3. **It is local.** With 8-connected runs, the ten gained channels of Table 3 (of 77) account for 73 % of the hillslope cells at the limit. On the map the red cells are compact patches, many of them fans at the upper end of a gained channel; hillslopes away from gained channels have almost none (629 cells, 0.02 %).
4. **Much of it is outside the study area.** The share at the limit is 4.57 % over the domain and 2.97 % inside the study area. The three largest patches (A, B, C: 52,861 cells) are in the south-east of the domain, outside the polygon; this is the left window of the Addendum 29 Figure 6. On the second-pass network the hillslope share inside the study area is 0.99 % (3.45 % over the domain).
5. **Steve's reading of Figure 6.** The left window (patches A to C) is hillslope by this rule, as read. The middle window is patch E, along the trunk valley: the rule calls only part of it floor. The blue and red there alternate in 12 m blocks, because blocks at the foot of the valley sides have a block slope above 0.10. If all of patch E were floor, about 7,400 more cells would move from "hillslope" to "floor" and V-1 inside the study area would be about 2.0 %, still above 1 %.

**Where this is weak.** The valley-floor rule is one threshold on a 12 m slope and visibly cuts the trunk valley floor into stripes (observation 5). No geology map covering Tennessee Valley is in the repo workspace (the only one, from Addendum 17, is Monterey County), so the alluvium check was not made. "Within 150 m of a gained channel" is a loose test on its own: the share of the interior area that lies within 150 m of a gained cell was not computed, so the distance figures and the concentration in ten runs carry the observation, not the 150 m count. "Bed minus lidar" compares the model's channel bed with the real ground; whether a hillslope reaches the limit depends on the model's relief beside the channel, which this check did not measure. The control's 0.68 % of "other hillslope" is not comparable with the first-pass network's 0.02 %, because the control has no gained cells by definition.

## 3. Tables

**Table 1. Cells at the slope limit at S_c = 0.561, by network and by kind of ground.** Shares are of that network's interior cells in the scope. The three classes add to "at the limit". The last column divides by interior hillslope (non-floor) cells instead.

| network | scope | interior cells | at the limit | valley floor | hillslope within 150 m of a gained channel | other hillslope | hillslope, both | hillslope cells at the limit ÷ interior hillslope cells |
|---|---|---|---|---|---|---|---|---|
| the lidar's network (control) | whole domain | 3,082,881 | 27,563 (**0.89%**) | 6,650 (0.22%) | 0 (0.00%) | 20,913 (0.68%) | 20,913 (**0.68%**) | 0.71% |
| the lidar's network (control) | M&D study area | 1,970,175 | 18,829 (**0.96%**) | 6,383 (0.32%) | 0 (0.00%) | 12,446 (0.63%) | 12,446 (**0.63%**) | 0.66% |
| the model's own first-pass network | whole domain | 3,078,669 | 140,696 (**4.57%**) | 14,348 (0.47%) | 125,719 (4.08%) | 629 (0.02%) | 126,348 (**4.10%**) | 4.28% |
| the model's own first-pass network | M&D study area | 1,970,009 | 58,461 (**2.97%**) | 11,920 (0.61%) | 45,912 (2.33%) | 629 (0.03%) | 46,541 (**2.36%**) | 2.46% |
| the second-pass network of the added variant | whole domain | 3,072,199 | 115,366 (**3.76%**) | 9,323 (0.30%) | 106,041 (3.45%) | 2 (0.00%) | 106,043 (**3.45%**) | 3.60% |
| the second-pass network of the added variant | M&D study area | 1,968,479 | 28,519 (**1.45%**) | 8,958 (0.46%) | 19,559 (0.99%) | 2 (0.00%) | 19,561 (**0.99%**) | 1.03% |

The valley floor is 138,244 cells, 4.4 % of the domain and 4.1 % of the study area (62 of 165 low-slope patches touch a channel of the lidar's network). The whole-domain totals equal those of Addendum 29 (the code asserts it).

**Table 2. The ten 4-connected gained runs with the most hillslope cells at the limit within 150 m (first-pass network), as the directive defines a run.** A clipped cell is counted with the run of its nearest gained cell. Because D8 channels step diagonally, a 4-connected run is a fragment of a channel (2,581 runs for 5,167 gained cells, most of one or two cells), so this table ranks fragments.

| run | gained cells | bed minus lidar, median (m) | maximum (m) | inside the study area (share of its cells) | clipped hillslope cells within 150 m (in the study area) |
|---|---|---|---|---|---|
| 1 | 1 | +78.9 | +78.9 | no (0%) | 5,305 (0) |
| 2 | 2 | -32.7 | -32.7 | no (0%) | 5,058 (0) |
| 3 | 1 | +25.4 | +25.4 | no (0%) | 4,007 (0) |
| 4 | 1 | +98.8 | +98.8 | yes (100%) | 3,017 (3,017) |
| 5 | 2 | +62.2 | +62.5 | no (0%) | 2,770 (0) |
| 6 | 37 | +36.3 | +43.7 | yes (100%) | 2,287 (2,287) |
| 7 | 6 | -8.8 | -8.3 | no (0%) | 2,248 (0) |
| 8 | 1 | -8.1 | -8.1 | no (0%) | 1,550 (0) |
| 9 | 6 | +20.9 | +21.8 | no (0%) | 1,441 (0) |
| 10 | 26 | +1.9 | +4.3 | no (0%) | 1,265 (0) |

**Table 3 (added). The same with 8-connected runs, which are whole gained channels (77 runs); letters as on Figure 1.**

| run (letter on Figure 1) | gained cells | bed minus lidar, median (m) | maximum (m) | inside the study area (share of its cells) | clipped hillslope cells within 150 m (in the study area) |
|---|---|---|---|---|---|
| A | 369 | -1.1 | +78.9 | no (0%) | 30,156 (0) |
| B | 139 | +2.3 | +25.4 | no (0%) | 12,338 (0) |
| C | 121 | -30.0 | -8.1 | no (0%) | 10,367 (0) |
| D | 93 | -8.9 | +12.4 | yes (100%) | 8,207 (8,207) |
| E | 257 | +67.0 | +98.8 | yes (100%) | 7,389 (7,389) |
| F | 97 | -30.2 | -4.3 | yes (100%) | 5,972 (5,972) |
| G | 200 | +26.3 | +62.5 | no (0%) | 5,713 (0) |
| H | 170 | +12.8 | +47.2 | yes (100%) | 5,543 (5,543) |
| I | 174 | +27.9 | +56.7 | yes (100%) | 3,354 (3,354) |
| J | 95 | +2.9 | +28.8 | no (0%) | 2,978 (0) |

## 4. Figure

**Figure 1. On the model's own first-pass network, are the cells at the slope limit on valley floors, beside gained channels, or on other hillslopes?** `figures/a29b/fig1_clip_location.png`
- How to read: The Addendum 23 domain on the 1 m lidar hillshade (light from the upper left, north up); the black line is the M&D study area. Coloured cells are the interior hillslope cells held at the slope limit by the nonlinear split model solved on its own first-pass network at a critical slope of 0.561. Blue: on a valley floor (12 m slope under 0.10, joined to a channel of the lidar's network). Red: on a hillslope within 150 m of a gained channel cell (cyan). Orange: on any other hillslope. Dark blue lines are channel cells on both networks. Letters mark the ten gained channels (8-connected runs) with the most red cells nearest to them.
- What it shows: Whole domain: 140,696 cells at the limit (4.57% of interior cells): valley floor 14,348 (0.47%), hillslope near a gained channel 125,719 (4.08%), other hillslope 629 (0.02%). Inside the study area: 58,461 (2.97%): 11,920 (0.61%), 45,912 (2.33%), 629 (0.03%).

Rendered and looked at once; no overlapping text, nothing changed after the render. The roads are thin at this scale.

## 5. Rules and choices

All fixed in the docstring and constants of `a29b_clip_location.py` before the job ran.

1. **Interior hillslope cell and clipped cell:** Addendum 29's stored grids for the S_c 0.561321 solve on each network.
2. **Study area:** the Addendum 23 raster of the M&D `study_area` polygon. The barred `channels` and `channel_heads` layers are not read.
3. **12 m slope:** the domain lidar averaged over 12 m blocks on the head rule's full-site lattice; gradient magnitude by central differences (one-sided at the domain edge); every 1 m cell takes its block's value.
4. **Valley floor:** block slope under 0.10, in a 4-connected patch of such cells that holds or is 4-adjacent to a channel cell of the lidar's network; the same floor for all three networks.
5. **Gained, kept:** channel on the network and not on the lidar's; channel on both. **Bed minus lidar:** the stored solved surface at the channel cell minus the lidar.
6. **Runs:** 4-connected (the readings and Table 2); 8-connected added as a check (Table 3 and the letters on the map).
7. **V-1 denominator:** all interior cells inside the study area, so that the classes of Table 1 add up; the hillslope-only denominator is reported beside it.
8. **G-1:** over the whole domain; a clipped cell's run is the run of its nearest gained cell.
9. **"Inside the study area" for a run:** at least half of its cells.
10. **The map shows the first-pass network only**, the one the question is about.

## 6. Run record

One job on `serc`, no account flag, 2 CPUs: 54602836, `a29b_clip`, completed in 32 s (limit 20 min; 0.02 core-hours). No heavy work on a login node. The script imports `a29_common.py` and reads the Addendum 29 run; the Addendum 29 code and report were not yet committed when this was written.
