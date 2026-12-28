# [2026-12-28 12:30 PST] Addendum 41: Tennessee Valley, why do the split models have too little relief?

In the paper's landscape figure (Figure D) both split models have less relief than the real landscape, and their valley floor sits about 18 m too high. Find out whether the error comes from the channels or from the hillslopes. Post-processing of stored 1 m surfaces only; nothing is solved. One stop, at the end. Readings are written in section 5, before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) compares two ways of combining channel incision and hillslope creep on a grid:

- **AD model:** stream-power incision and linear diffusion act in every cell.
- **Split model:** stream power on channel cells, creep on all other cells. Creep is either linear or nonlinear (Roering et al. 1999), which cannot hold a slope above the critical slope S_c.

Tennessee Valley (TTV) is the test site, because Montgomery & Dietrich (1989; "M&D") mapped its channel heads and Heimsath et al. (1999) measured soil creep. All main results use field values, not fitted ones.

### 0.2 What is settled (do not reopen)

- **Parameters:** U = 65 m/Myr; K0 = U / k_s = 1.338e-5 with k_s = 4.859; m = 0.33, n = 1; D = 0.004643 m2/yr; S_c = 0.50 for nonlinear creep.
- **Domain:** the Addendum 23 domain. Its outlets are held at the lidar's elevations and the rest of the edge has no flux. Measure inside the M&D study area.
- **Split-model channels:** elevations are integrated upstream from the outlets along the lidar's 1 m D8 path with slope S = k_s A^-0.33. Every channel therefore has one steepness and one concavity.
- **Figure D window, elevations read off the published figure:**

| Surface | Lowest (m) | Highest (m) | Relief (m) |
| --- | --- | --- | --- |
| Real landscape | 84 | 253 | 169 |
| Linear split, own network | 102 | 216 | 114 |
| Nonlinear split, own network | 102 | 196 | 94 |

- **Barred:** never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. The `study_area` polygon is fine.

### 0.3 The planner's idea, to be tested here

Both split models have the same floor error although their creep laws differ. So the floor error should come from the channels, which they share. The high ground is also too low in both models. Together this suggests that real channels are gentler downstream and steeper in the headwaters than one k_s and one m allow. A second, smaller cause may be S_c: about 25 % of the real hillslope is steeper than 0.50.

### 0.4 Read, in order

1. The Addendum 35 report, the part on Figure D (`reports/v2/20261210T1100PST_ttv_slope_area_heads_map.md`), and its script, for the window and the profile line.
2. The scorecard report, section 3.4 (`reports/v2/20261208T1245PST_ttv_K_D_scorecard.md`), for the own-network surfaces.
3. The Addendum 23 report and `a23_{common,fit}.py`, for the domain, the outlets and how K0 and k_s were measured.
4. The Addendum 36 and 37 reports, for the control surfaces.
5. This file.

### 0.5 Where things are

| What | Path under `$GROUP_HOME/lemcvt_results/` |
| --- | --- |
| Own-network surfaces and networks: nonlinear pass 5, linear pass 20 | `20261208T203543Z_a34c_ttv_K_D_scorecard/du71/` (`NL71_it5.npy`, `NL71_masks.npz` it5, `LS71_it20.npy`, `LS71_masks.npz` it20) |
| Linear split control on the lidar's network, 1 m | `20261211T181538Z_a36_ttv_published_AD_fixes/` |
| Nonlinear split control (NSmin), 1 m, S_c 0.50 | `20261214T185437Z_a37_ttv_hergarten_nonlinear/` |
| Figure D window and profile line | `20261210T183455Z_a35_ttv_slope_area_heads_map/` |
| Domain, study area, outlets, lidar grids, crest cells | `20261124T173105Z_a23_ttv_domain_roads_heads_channelization/` |

Reuse the loading code in `reports/v2/scripts/a40b_measure.py` and `a40c_measure.py`; both read these surfaces.

### 0.6 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; no submission over 300 core-hours; time limits at most 2 x a printed estimate; nothing heavy on login nodes. Read `/etc/agents/AGENTS.md` and its Slurm, storage and policy files first.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds, `working-with-steve.md`, `cry_for_help.txt` or the geology map.
- Code `reports/v2/scripts/a41_*.py`; figures `reports/v2/figures/a41/`; run directory `*_a41_ttv_relief/`. Do not change any earlier addendum's files.
- **Before starting:** confirm `v2.3-tiles` against `origin`; the a40-3 report (`reports/v2/20261228T1035PST_ttv_divide_to_head.md`) must be committed; no job running. Where this file and the repo disagree, the repo wins: report and stop.
- Commit and push on `v2.3-tiles`. Never merge or tag.

### 0.7 How Steve wants results reported

Simple first. Plain model names ("nonlinear split model"); codes only in appendices. Figure titles are questions; captions "What it shows" only, short. Use `a35_pubstyle.py`. Render and look at every figure before it goes in. Observations separate from interpretation. No em dashes. American spelling.

## 1. Set-up and checks

**Surfaces (1 m):** the lidar as the models were solved on (filled) and the raw lidar; the nonlinear and linear split models on their own networks (primary, because Figure D shows them); the nonlinear and linear split controls on the lidar's network (secondary).

**Error:** e = model elevation minus filled-lidar elevation. Positive means the model is too high.

**Trunk cells:** cells that are channel in all four split networks and have a lidar 1 m D8 area of at least 10^4 m2.

**Checks, before anything else:**

1. e = 0 at each held outlet.
2. The Figure D table of section 0.2 is reproduced to 1 m. If not, stop and report.
3. The filling: the depth of fill along the trunk cells (median, maximum, and where it exceeds 1 m). M&D mapped a man-made pond and a road culvert, and filling behind a road can put a step in the profile. List any such step.

## 2. Part A: the channels

**A1. Do the split models share their channel elevations?** On the trunk cells, report the largest and median absolute difference in elevation between the four split surfaces.

**A2. Where are the channels too high or too low?** e on the trunk cells:
- median, middle half and range over the study area, and for each outlet basin;
- on the trunk cells inside the Figure D window;
- against distance upstream from the outlet, along the main stem of each outlet basin and along the flow path through the Figure D window.

**A3. How steep are the real channels?** Measure k_s on the raw lidar, with m fixed at 0.33, as the slope of elevation against chi over reaches of about 100 m of channel length. Reaches must not span a confluence that more than doubles the area. Report the length-weighted median and middle half, divided by 4.859, in three area bins: 10^4 to 3 x 10^4, 3 x 10^4 to 10^5, and at least 10^5 m2. Report 10^3 to 10^4 m2 separately and do not read it: 1 m D8 areas are unreliable that far up. Also report the medians by outlet basin.

**A4. Which description of the channels removes the error?** Fit the lidar's trunk elevations only, with outlets held. No landscape is solved with these values.

| Fit | k_s | m |
| --- | --- | --- |
| F0 (the models) | 4.859 | 0.33 |
| F1 | one, fitted | 0.33 |
| F2 | one, fitted | one, fitted |
| F3 | one per outlet basin, fitted | 0.33 |
| F4 | one per outlet basin, fitted | one, fitted |

Report the root-mean-square channel elevation error, the fitted values and the number of parameters. For F1 and F2, also report a held-out error: fit on all outlet basins but one, score the one left out, and pool. Extra parameters always lower the in-sample error, so say so. If one basin holds more than 70 % of the trunk cells, split it at its largest confluence into two parts for F3, F4 and the held-out test, and say so.

**Report only, if the data are already in the repo or run directories:** k_s by Heimsath sub-basin (about 65 m/Myr in sub-basin 1, about 102 in sub-basin 2) and by mapped rock type. Do not digitize anything new and do not commit the geology map.

## 3. Part B: channels or hillslopes?

Split the error at any cell x into three parts that add up exactly. From x, follow the lidar's 1 m D8 path downstream:

- c1 = the first channel cell of that model's own network;
- c2 = the first trunk cell at or below c1.

| Part | Definition |
| --- | --- |
| Trunk | e(c2) |
| Headwater channel | e(c1) - e(c2) |
| Hillslope | e(x) - e(c1) |

Assert in code that the three parts sum to e(x). Leave out cells that never reach a trunk cell inside the domain, and report their share.

**Report the median of each part, for each split surface, for:**
1. the trunk cells inside the Figure D window (trunk part only);
2. the lidar's ridge-crest cells in the study area (the Addendum 23 set);
3. the high ground of the Figure D window: the 10 % of its cells with the highest lidar elevation;
4. all hillslope cells in the study area.

**Share of the squared error:** for sets 2 to 4, share of a part = mean(e x part) / mean(e x e). The shares sum to 1; a share can be negative. Report all three.

**The slope limit (nonlinear split only).** For each cell of sets 2 and 3, walk the lidar path from x to c1 in steps of 10 m of path length. Lost relief = the sum over steps of (lidar slope - 0.50) x step length, where the lidar slope exceeds 0.50. This is the relief that a surface limited to 0.50 cannot have along that path. Report the median and middle half beside the nonlinear split's hillslope part.

## 4. Figures

1. **"Are the model's channels as steep as the real ones?"** (a) Elevation against distance upstream along the flow path through the Figure D window: real landscape and split models (one line if A1 shows they coincide), with the window's extent marked. (b) k_s divided by 4.859 in the three area bins: median and middle half, with a line at 1.
2. **"Is the relief lost in the channels or on the hillslopes?"** Stacked bars of the three parts (trunk, headwater channel, hillslope), for the ridge crests and for the window's high ground, linear and nonlinear split on their own networks. A line at zero; above zero is too high.

## 5. Readings (written now)

The floor and high-ground errors in the Figure D window were seen before this was written. R-1 is a check, not a prediction. The rest have not been seen.

- **R-0, the split models share their channels.** Holds if the largest difference between any two split surfaces on the trunk cells is under 0.5 m.
- **R-1, the floor is too high (check).** Holds if the median trunk error in the Figure D window is at least +10 m in both own-network models.
- **R-2, the real channels are tilted.** Holds if the median k_s ratio is at most 0.85 for A of at least 10^5 m2 **and** at least 1.15 for 10^4 to 3 x 10^4 m2. Half holds if only one is met; name which.
- **R-3, the high ground is low because of the channels.** On the window's high ground, the trunk and headwater-channel parts together make up at least half of the median deficit, in both own-network models. Read each model separately and report both. If a model has no deficit there, call it UNREADABLE.
- **R-4, the slope limit matters.** Holds if the nonlinear split's median lost relief on the window's high ground is at least 10 m, half of the 20 m by which it sits below the linear split.
- **R-5, concavity explains the channel error.** Holds if F2 lowers the F1 error by at least one third in sample **and** by at least one fifth held out.
- **R-6, differences between basins explain it.** Holds if F3 lowers the F1 error by at least one third in sample. In-sample only, so weaker evidence than R-5; say so.

**What each outcome means (fixed now):**

- **R-0 and R-3 hold:** the paper may say that the missing relief comes mostly from using one channel steepness and concavity everywhere, not from the partition or the creep law.
- **R-3 fails:** the hillslopes carry the deficit. Withdraw the channel explanation and say what the hillslope part is.
- **R-3 holds for one model only:** report both and make no general claim.
- **R-4 holds:** state the slope limit as a second cause for the nonlinear split.
- **R-5 or R-6 holds:** name it as the likely source of the channel error. If both hold, say the data do not separate them. If neither holds, call the channel error unexplained.
- **In every case:** K, U, m and S_c in the paper's models stay as they are. Nothing here is used to re-tune them.

**Planner's expectations (report each as held or not):**

- R-0 and R-1 hold.
- R-2: the downstream half holds (moderate confidence); the headwater half is uncertain.
- R-3: holds for the nonlinear split (moderate confidence); uncertain for the linear split, whose hillslopes are too steep and may hide a larger channel deficit.
- R-4 holds.
- R-5 and R-6: no expectation.

## 6. Caveats to state in the report

- K0 was measured on these same channels, so the average steepness matches by construction. What is tested is how the error is distributed.
- The headwater-channel part depends on where each model puts its heads, and neither own-network loop had settled. The controls, which share the lidar's network, are the check on this.
- The real valley floors hold sediment. No model here deposits any.
- Relief in a window is a maximum minus a minimum, so it is sensitive to single points. The study-area medians matter more than the window.

## 7. Cost

Post-processing on stored 1 m grids; expected under 1 core-hour. Print an estimate first. **Guard: stop and report at 5 core-hours.**

## 8. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_relief_channels_or_hillslopes.md`:

1. Plain summary, at most 8 lines: channels or hillslopes, then R-0 to R-6.
2. State check and the section 1 checks.
3. Part A, with Figure 1.
4. Part B, with Figure 2.
5. Readings and expectations, held or not.
6. Where it is weak.
7. Appendices: every formula as implemented, per-basin tables, run ids, cost, every choice made.

Save this directive as `reports/directives/2026-12-28_v2_addendum_41_ttv_relief_channel_profiles.md`.

**Stop.** Do not re-solve any model, change any parameter, or redraw Figure D. Do not merge or tag.
