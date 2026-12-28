# EXPLANATION TEST. Tennessee Valley: are the nonlinear split model's hollows like the real ones? (Addendum 40, paste a40-2)

**This is an explanation test. It was designed after seeing the result of paste a40-1. It is not a field-value result and not an independent prediction.**

Paste a40-2 continues `reports/v2/20261228T0945PST_ttv_hollow_zone.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. Post-processing only, 1 m surfaces only; no solve was run and no earlier addendum's file was changed.

This file replaces `20261228T1000PST_ttv_nonlinear_split_hollows.md`, which I wrote from the first part of the paste before the second part arrived. The measures and numbers are the same; the control's readings, the mechanism table, the two figures, the per-hollow table, the fixed meanings and the expectations are new.

## 1. Summary

1. **Explanation test, designed after a40-1.** **V-0 holds:** through the 11 m window the real landscape's concave cells are 1.60 times more common in the upper hollows than outside.
2. **N-1 holds (right place).** The nonlinear split's ratio is 2.82 on its own network and 3.73 on the lidar's network, against the paired lidar's 1.60.
3. **N-2 fails (strength).** Its concave upper-hollow cells have a median Laplacian of 0.0036 per meter, against the lidar's 0.0130 (own network) and 0.0126 (control): about a quarter.
4. **N-3 fails (width).** Where both have a concave zone at mid-hollow the model's is 2.6 times wider (26 hollows; control 2.5 times, 27 hollows). In 31 of 57 measurable hollows the model has no concave zone at the axis; the lidar has one in all 57.
5. **N-4 holds (the creep law makes the difference).** On the lidar's network: nonlinear 0.436, linear 0.005.
6. **N-5 fails.** Concave share 0.163 in the 37 hollows without a model channel within 50 m of the mapped head, 0.608 in the 30 with one.
7. **By the fixed meaning** (N-1 and N-4 hold, N-2 and N-3 fail): the paper may say that nonlinear creep makes concave hollows in the right places, and must state how they differ from the real ones: about four times weaker, absent at the axis in half the hollows and too wide in the rest, and mostly found where the model has a channel close by. The claim is about shape; no model here stores colluvium.
8. Neither own-network loop had settled. Without hollow 28 nothing changes. Cost 0.05 core-hours.

## 2. State check

- `v2.3-tiles` equal to origin before starting (`0049955` for the first part, `7e6e083` for the second); the a40-1 report committed; no job running.
- Every surface the paste names was stored; none was re-solved.
- Own networks, neither settled: the nonlinear loop's record says `solve_failed_after_retry` at pass 6, pass 5 scored and flagged (the network was still changing by 5 % per pass). The linear loop's record says `max_iter` at pass 20, flagged (still changing by 10 % per pass).
- The own-network and linear control surfaces are stored in single precision; the nonlinear control and plain AD in double.
- The paste and the repo did not disagree. The paste arrived in two parts (the first was cut off in the N-5 sentence); appendix A has both joined.

## 3. Results

The Laplacian from this fit equals the package's `total_curvature` on the lidar to 4e-16 of its largest value.

**Table 1. Masks.** Cells within 8 m of the named network are left out.

| Mask | Network | Upper-hollow cells counted (of 211,759) | Hollows that survive (of 67) |
|---|---|---|---|
| M_NL | nonlinear split, own network (also used for AD, which has no network) | 203,816 | 67 |
| M_LS | linear split, own network | 157,603 | 61 |
| M_C | either control's network | 199,108 | 66 |

**Table 2. Every model beside its paired lidar, all 67 hollows.** Each model row is followed by the lidar on exactly the same cells. U/D is 0.014 per meter.

| Surface | Mask | Concave share, upper hollows | outside | ratio | Converging share, upper hollows | outside | ratio | Median Laplacian of concave upper-hollow cells (1/m) | ÷ U/D | Share of upper-hollow cells above 0.1 × U/D |
|---|---|---|---|---|---|---|---|---|---|---|
| Nonlinear split, own network (pass 5) | M_NL | 0.394 | 0.140 | 2.82 | 0.538 | 0.273 | 1.97 | 0.0036 | 0.26 | 0.311 |
| the lidar on the same cells | M_NL | 0.556 | 0.347 | 1.60 | 0.630 | 0.335 | 1.88 | 0.0130 | 0.93 | 0.524 |
| Linear split, own network (pass 20) | M_LS | 0.002 | 0.000 | 7.98 | 0.376 | 0.131 | 2.87 | 0.0030 | 0.21 | 0.001 |
| the lidar on the same cells | M_LS | 0.498 | 0.333 | 1.50 | 0.573 | 0.320 | 1.79 | 0.0110 | 0.79 | 0.463 |
| Nonlinear split control, lidar's network | M_C | 0.436 | 0.117 | 3.73 | 0.600 | 0.241 | 2.49 | 0.0036 | 0.26 | 0.343 |
| the lidar on the same cells | M_C | 0.549 | 0.343 | 1.60 | 0.625 | 0.331 | 1.89 | 0.0126 | 0.90 | 0.517 |
| Linear split control, lidar's network | M_C | 0.005 | 0.000 | 13.44 | 0.469 | 0.142 | 3.30 | 0.0075 | 0.53 | 0.004 |
| the lidar on the same cells | M_C | 0.549 | 0.343 | 1.60 | 0.625 | 0.331 | 1.89 | 0.0126 | 0.90 | 0.517 |
| Plain AD | M_NL | 0.311 | 0.354 | 0.88 | 0.373 | 0.492 | 0.76 | 0.0089 | 0.64 | 0.282 |
| the lidar on the same cells | M_NL | 0.556 | 0.347 | 1.60 | 0.630 | 0.335 | 1.88 | 0.0130 | 0.93 | 0.524 |

- **Nonlinear split.** Concave on about 40 % of upper-hollow cells against the lidar's 55 %, and far less often concave outside the hollows than the lidar (0.14 against 0.35). That is why its ratio is higher than the lidar's. Where it is concave it is weakly so: 0.26 of U/D against the lidar's 0.93. Own network and lidar's network give nearly the same numbers.
- **Linear split.** Almost never concave through the window (0.2 to 0.5 %). Its ratios (8, 13) are ratios of two near-zero shares and mean nothing.
- **Plain AD.** Concave less often in the hollows than outside, as in a40-1.

![Which models have hollows like the real ones?](figures/a40/fig3_which_models_have_hollows.png)

**Figure 3.** *What it shows:* (a) Only the nonlinear split separates upper hollows from the slopes outside, by more than the lidar does, but its upper-hollow share is below the lidar's; the linear split is at zero in both; AD is reversed. (b) Every model's concave cells are weaker than the lidar's on the same cells; the nonlinear split's are about a quarter as strong.

**Table 3. Width of the concave zone at mid-hollow (measure 3).** Median (middle half), meters. Compare only with the paired lidar, never with the 37 m traced width: the window sets a minimum width.

| Surface | Mask | Hollows measurable | Not measurable | Model W | Model W = 0 (count) | Lidar W on the same hollows | Lidar W = 0 | Per-hollow ratio, model ÷ lidar | Hollows in the ratio |
|---|---|---|---|---|---|---|---|---|---|
| Nonlinear split, own network | M_NL | 57 | 10 | 0.0 (0.0 to 61.0) | 31 | 16.0 (9.9 to 25.0) | 0 | 2.64 (1.98 to 3.59) | 26 |
| Linear split, own network | M_LS | 24 | 43 | 0.0 (0.0 to 0.0) | 24 | 12.2 (7.8 to 17.0) | 0 | none | 0 |
| Nonlinear split control | M_C | 47 | 20 | 30.0 (0.0 to 56.9) | 20 | 15.6 (9.7 to 25.5) | 0 | 2.53 (1.79 to 3.38) | 27 |
| Linear split control | M_C | 47 | 20 | 0.0 (0.0 to 0.0) | 47 | 15.6 (9.7 to 25.5) | 0 | none | 0 |
| Plain AD | M_NL | 57 | 10 | 7.0 (0.0 to 29.7) | 25 | 16.0 (9.9 to 25.0) | 0 | 1.77 (0.83 to 2.77) | 32 |

The nonlinear split is all or nothing at mid-hollow: no concave zone at the axis in 31 of 57 hollows, and one about 2.6 times wider than the real one in the other 26.

**Table 4. Measure 4, nonlinear split on its own network.**

| Group | Hollows | that survive the mask | Upper-hollow cells counted | Concave share, model | Concave share, lidar on the same cells |
|---|---|---|---|---|---|
| Model channel within 50 m of the mapped head | 30 | 30 | 105,576 | 0.608 | 0.570 |
| No model channel within 50 m | 37 | 37 | 98,240 | 0.163 | 0.541 |

Where the model has a channel near the mapped head its upper hollow is as often concave as the real one. Where it does not, it is concave on 16 % of cells against the real 54 %.

**Table 5. The two parts of the Laplacian over all counted upper-hollow cells (medians, 1/m).**

| Surface | Mask | Laplacian | Along the slope direction | Contour part | Converging share |
|---|---|---|---|---|---|
| Nonlinear split, own network | M_NL | -0.0017 | -0.0017 | 0.0005 | 0.538 |
| the lidar on the same cells | M_NL | 0.0024 | -0.0014 | 0.0036 | 0.630 |
| Linear split, own network | M_LS | -0.0140 | -0.0109 | -0.0031 | 0.376 |
| the lidar on the same cells | M_LS | -0.0001 | -0.0019 | 0.0019 | 0.573 |
| Nonlinear split control | M_C | -0.0009 | -0.0016 | 0.0014 | 0.600 |
| the lidar on the same cells | M_C | 0.0021 | -0.0016 | 0.0035 | 0.625 |
| Linear split control | M_C | -0.0140 | -0.0136 | -0.0004 | 0.469 |
| the lidar on the same cells | M_C | 0.0021 | -0.0016 | 0.0035 | 0.625 |
| Plain AD | M_NL | -0.0068 | -0.0053 | -0.0019 | 0.373 |
| the lidar on the same cells | M_NL | 0.0024 | -0.0014 | 0.0036 | 0.630 |

The nonlinear split's along-slope part (-0.0017) matches the lidar's (-0.0014 to -0.0016); the linear split's is seven to eight times more negative. The nonlinear split's contour part is positive but a seventh to less than half of the lidar's (0.0005 and 0.0014 against 0.0036). So the weakness in N-2 is in the convergence, not in the profile.

**Measure 5, solver check.** No concave upper-hollow cell sits at the tangent clip on either nonlinear surface (share 0.0000). Measures 1 and 2 without clipped cells: own network 0.394, ratio 2.84, 0.0036 per meter; control 0.436, ratio 3.78, 0.0036 per meter.

**Measure 6, native check (five-point stencil, hillslope cells).** Nonlinear split on its own network: 0.397 in the upper hollows, 0.149 outside, 0.203 of all hillslope cells (a40-1 Table 2, control at 1 m: 0.436, 0.129, 0.202). Linear split on its own network: none; median Laplacian -0.0140 per meter = -U/D.

**Without hollow 28.** Nonlinear own network: 0.395, 0.140, ratio 2.83 (lidar 1.60); strength 0.0036 against 0.0130; width ratio 2.64 on 26 hollows. Control: ratio 3.75 (lidar 1.60); 0.0036 against 0.0126; width ratio 2.53 on 27. The readings are the same.

![What do the hollows look like?](figures/a40/fig4_what_hollows_look_like.png)

**Figure 4.** *What it shows:* The real landscape has broad concave bands inside the traced hollows. The nonlinear split is faintly concave above the two channel tips that reach into this window and near flat or convex in the other traced hollows. The linear split is uniformly convex away from its channels. AD is convex with thin concave threads. Colors beyond ±0.03 per meter are saturated (15 % of the lidar's cells here).

## 4. Readings and expectations

**Readings (fixed in the paste). Own network is primary.**

| Reading | Own network | Control (lidar's network) |
|---|---|---|
| V-0, the measure sees real hollows | Holds: paired lidar ratio 1.60 (needs 1.25) | (lidar ratio 1.60 under the control mask) |
| N-1, right place | Holds: 2.82 against 0.75 × 1.60 = 1.20 | Holds: 3.73 against 1.20 |
| N-2, real strength | Fails: 0.0036 against 0.0130 per meter, a factor of 3.6 (allowed 2) | Fails: 0.0036 against 0.0126, a factor of 3.5 |
| N-3, real width | Fails: median ratio 2.64 on 26 hollows (allowed 0.67 to 1.5) | Fails: 2.53 on 27 hollows |
| N-4, the creep law makes the difference | | Holds: 0.436 against 0.005, a difference of 0.43 (needs 0.2) |
| N-5, not just inherited from channels | Fails: 0.163 without a nearby model channel, 0.608 with; 0.27 of it (needs 0.5). Groups of 37 and 30 hollows. | |

**What it means, by the paste's fixed list.** "N-1 and N-4 hold but N-2 or N-3 fails: the paper may say that nonlinear creep makes concave hollows in the right places, and must state how they differ from the real ones." The differences to state:

- about a quarter of the real concavity where concave;
- no concave zone at the hollow axis in 31 of 57 hollows, and a zone 2.6 times too wide in the rest;
- concave mostly where the model has a channel within 50 m of the mapped head (N-5 fails), so "without a nearby channel" cannot be added.

The claim is about shape. No model here stores colluvium.

**Planner's expectations.**

| Expectation | Held? |
|---|---|
| V-0 and N-4 hold | Held. |
| N-1 holds on the control; own network not sure | Held on the control (3.73); it holds on the own network too (2.82). |
| N-2 fails: the model's concavity is weaker than the real one | Held (a quarter). |
| N-3: no expectation | Fails. |
| Mechanism, part 1: contours converge in the upper hollows of every split model, linear included | Partly. Nonlinear: 54 % and 60 % of cells converge, median contour part positive. Linear: 38 % and 47 % converge, median contour part negative (-0.0031, -0.0004). The lidar: 57 to 63 %. |
| Mechanism, part 2: in the nonlinear model the slope-direction part is near zero; in the linear model it is strongly negative | Held. Nonlinear -0.0017 and -0.0016 per meter (the lidar's own value); linear -0.0109 and -0.0136. |

**Caveats the paste asked for.**

- Even the own-network channels follow the lidar's flow lines downstream of each head, so the result is never fully independent of the real landscape.
- S_c is not measured at Tennessee Valley; 0.50 is the value used in the stored runs.
- The 11 m window sets a minimum width. Models are compared here only with the paired lidar, never with the 37 m traced width.

## 5. Where it is weak

1. **Designed after the result it explains.** See the label at the top.
2. **Neither own-network surface is a settled state.** Both loops were still changing their networks when they stopped.
3. **N-1 holds partly because the model is too convex outside the hollows.** Its upper-hollow share (0.39) is below the lidar's (0.56); the ratio is high because its outside share (0.14) is far below the lidar's (0.35).
4. **N-3 compares only the hollows where both are concave** (26 of 57). The model's wide runs may also be cut by the limit (polygon plus 20 m each side); I did not count how many reach it, so 2.6 may be a lower bound.
5. **The starting cell differs between model and lidar** (each surface's own largest Laplacian within 15 m of the axis).
6. **M_LS removes a quarter of the upper-hollow cells** and leaves 24 measurable hollows, because the linear loop's network is twice as long (39,451 cells against 18,230).
7. **Measure 4 uses the lidar's flow paths** to the Addendum 28 head cell, not the model's own.
8. **Figure 4 is one window**, the a40-1 window; only two model channel tips reach into its traced hollows.
9. **Figure 3a hides the linear split's filled markers** under the open ones; both are at zero.

## 6. Appendices

### A. Paste a40-2, quoted in full (two parts joined)

> [2026-12-28 PST] Paste a40-2 (Addendum 40, continued): Tennessee Valley, are the nonlinear split model's hollows like the real ones?
>
> WHY
> Paste a40-1 found that the nonlinear split control has a positive Laplacian on 43 to 44 % of its upper-hollow hillslope cells, against 12 to 13 % outside; the linear split has none. Three things are open: whether those cells are concave by a meaningful amount or only just above zero, whether the zone has the real size, and whether it survives on the model's own channel network. Post-processing only, 1 m surfaces only. One stop, at the end.
>
> LABEL: EXPLANATION TEST. It was designed after seeing a40-1. Say so in the report title line and summary. It is not a field-value result or an independent prediction.
>
> SURFACES (stored; all at U 65 m/Myr, K0 1.338e-5, m 0.33, n 1, D 0.004643 m2/yr; S_c 0.50 where nonlinear)
> - Real landscape: the 1 m lidar.
> - Own networks: nonlinear split (pass 5) and linear split (pass 20), the scorecard section 3.4 surfaces (run 20261208T203543Z_a34c_ttv_K_D_scorecard). Neither loop had settled; say so.
> - Controls on the lidar's network: nonlinear split (Addendum 37, NSmin) and linear split (Addendum 36).
> - Plain AD (Addendum 36).
> If a surface is not stored, report it and go on without it. Do not re-solve.
>
> ONE MEASURE FOR EVERY SURFACE
> - Curvature: the package's least-squares quadratic fit, 11 m window, on the 1 m lattice, exactly as a40-1 measure 6. Take from the same fit: (a) the Laplacian; (b) the second derivative along the slope direction; (c) the contour part, (a) minus (b). "Concave" = Laplacian > 0. "Converging" = contour part > 0.
> - Channel mask: the window blurs one-cell channels into the hillslope beside them. For each split model, leave out all cells within 8 m of that model's own channel cells. Then measure the lidar AGAIN on exactly the same cells. Every split-model number is reported beside its paired lidar number. For AD, which has no channel network, use the mask of the nonlinear own-network model and say so.
> - For the control pair, use one common mask: cells within 8 m of either control's network.
> - Regions: upper hollows (Addendum 29 U_L) and hillslope outside the traced hollows, both as a40-1. Report how many upper-hollow cells and how many of the 67 hollows survive each mask (a hollow survives if at least half its U_L cells remain).
>
> MEASURES
> 1. Share of concave cells in the upper hollows, outside, and their ratio. The same for converging cells.
> 2. Strength: median Laplacian of the concave upper-hollow cells, in 1/m and divided by U/D (0.014 per meter). Also the share of upper-hollow cells with a Laplacian above 0.1 x U/D.
> 3. Width at mid-hollow (a40-1 transect 2, not at the head, where channels interfere). Start from the cell with the largest Laplacian within 15 m of the axis; W = the unbroken concave run through it. Limit the transect to the traced polygon plus 20 m on each side. A hollow is not measurable if a masked cell lies within that limit; count these. If the starting cell is not concave, W = 0.
>    Report W for the model and the paired lidar on the same hollows, and the median of the per-hollow ratio (model / lidar) where both are above 0.
> 4. Own network only: group the hollows by whether the nonlinear model has a channel cell within 50 m of the mapped head along the flow path. Give the concave share in the upper hollows for each group, with the paired lidar.
> 5. Solver check, nonlinear surfaces: the share of concave upper-hollow cells that sit at the tangent clip, and measures 1 and 2 without them.
> 6. Native check: repeat the concave share for the own-network split surfaces with the five-point stencil, to compare with a40-1 Table 2.
> Repeat measures 1 to 3 without hollow 28.
>
> READINGS (fixed now)
> - V-0, the measure sees real hollows. Holds if the paired lidar's concave share ratio is at least 1.25 under the nonlinear own-network mask. If V-0 fails, report the rest and call it uninformative.
> - N-1, right place. Holds if the nonlinear own-network share ratio is at least 0.75 x its paired lidar ratio.
> - N-2, real strength. Holds if the nonlinear own-network median Laplacian (measure 2) is within a factor of 2 of the paired lidar's.
> - N-3, real width. Holds if the median per-hollow width ratio (nonlinear own network / lidar) is between 0.67 and 1.5, with at least 20 hollows in the comparison. Fewer than 20: UNREADABLE.
> - N-4, the creep law makes the difference. On the two controls with the common mask: holds if the nonlinear concave share in the upper hollows exceeds the linear one by at least 0.2.
> - N-5, not just inherited from channels. Holds if the concave share in hollows without a nearby model channel is at least half the share in hollows with one. At least 10 hollows in each group, otherwise UNREADABLE.
> Report N-1 to N-3 for the nonlinear control too, beside the own-network result. Own network is primary.
>
> WHAT EACH OUTCOME MEANS (fixed now)
> - V-0 and N-1 to N-4 hold: the paper may say that nonlinear creep in a partitioned model produces concave hollows like the real ones in place, strength and width. N-5 decides whether "without a nearby channel" can be added.
> - N-1 and N-4 hold but N-2 or N-3 fails: the paper may say that nonlinear creep makes concave hollows in the right places, and must state how they differ from the real ones.
> - N-1 fails on the own network but holds on the control: the hollows are inherited from the lidar's channels. Do not use them as support.
> - N-4 fails: the creep-law explanation is wrong. Withdraw it.
> - In every case: the claim is about shape. No model here stores colluvium.
>
> PLANNER'S EXPECTATIONS (report each as held or not)
> - V-0 and N-4 hold.
> - N-1 holds on the control; on the own network, not sure.
> - N-2 fails: the model's concavity is weaker than the real one.
> - N-3: no expectation.
> - Mechanism: contours converge in the upper hollows of every split model, linear included. In the nonlinear model the slope-direction part is near zero because slopes level off near S_c, so convergence makes the Laplacian positive. In the linear model the slope-direction part is strongly negative and cancels it.
>
> CAVEATS TO STATE IN THE REPORT
> - Even the own-network channels follow the lidar's flow lines downstream of each head, so the result is never fully independent of the real landscape.
> - S_c is not measured at Tennessee Valley.
> - The 11 m window sets a minimum width. Compare models only with the paired lidar, never with the 37 m traced width.
>
> FIGURES (a35_pubstyle.py; titles are questions; captions "What it shows" only, short)
> 1. "Which models have hollows like the real ones?" Left: concave share in the upper hollows and outside, for each model beside its paired lidar. Right: strength (median Laplacian / (U/D)) in the same order.
> 2. "What do the hollows look like?" The a40-1 Figure 2 window, four panels: real landscape, nonlinear split (own network), linear split (own network), AD. Color = the 11 m Laplacian on one shared scale centered on zero; traced hollows, mapped heads, and each split model's channels.
> Render and look at both before they go in.
>
> RULES
> - Same standing rules as a40-1. Confirm v2.3-tiles against origin and that the a40-1 report is committed. Where this paste and the repo disagree, the repo wins: report and stop.
> - Print a cost estimate first. Stop and report at 5 core-hours.
> - Code reports/v2/scripts/a40b_*.py; new figure files in reports/v2/figures/a40/ (do not overwrite the a40-1 figures); run directory $GROUP_HOME/lemcvt_results/*_a40b_ttv_split_hollows/.
>
> REPORT AND STOP
> reports/v2/<YYYYMMDDTHHMM>PST_ttv_split_hollows.md: (1) plain summary, at most 8 lines, starting with V-0, then N-1 to N-5; (2) state check; (3) results, one table with every model beside its paired lidar, two figures; (4) readings and expectations, held or not; (5) where it is weak; (6) appendices: this paste quoted in full, the per-hollow table, run ids, cost, every choice made. No em dashes. American spelling. Commit and push on v2.3-tiles. Do not merge or tag.
>
> [The paste arrived in two parts; the first ended in the middle of the N-5 sentence and the second began by repeating that sentence. They are joined here.]

### B. Per-hollow table

W is the width of the concave zone on transect 2 by measure 3. "Not measurable": a masked cell (or a cell without a full window) lies inside the limit, or the transect does not cross the traced polygon.

| Hollow | Model channel within 50 m of the head | Concave share, nonlinear own network | lidar, same cells | W nonlinear own network (m) | W lidar, same mask (m) | W nonlinear control (m) | W lidar, control mask (m) | W AD (m) |
|---|---|---|---|---|---|---|---|---|
| 1 | yes | 0.81 | 0.55 | 44.7 | 23.4 | 44.7 | 23.4 | 16.1 |
| 2 | yes | 0.63 | 0.60 | 73.0 | 14.0 | 78.0 | 14.0 | 43.5 |
| 3 | yes | 0.71 | 0.59 | 56.5 | 37.0 | 58.5 | 37.0 | 44.0 |
| 4 | no | 0.00 | 0.36 | 0.0 | 12.8 | 0.0 | 12.8 | 53.7 |
| 5 | no | 0.00 | 0.71 | 0.0 | 32.6 | 0.0 | 32.6 | 14.2 |
| 6 | yes | 0.77 | 0.56 | 75.4 | 20.3 | 75.4 | 20.3 | 33.4 |
| 7 | no | 0.00 | 0.65 | 0.0 | 16.0 | 0.0 | 16.0 | 13.9 |
| 8 | yes | 0.32 | 0.60 | 0.0 | 13.0 | 0.0 | 13.0 | 13.8 |
| 9 | yes | 0.14 | 0.35 | 0.0 | 8.0 | 20.0 | 8.0 | 0.0 |
| 10 | no | 0.77 | 0.58 | 69.2 | 17.2 | not measurable | not measurable | 6.2 |
| 11 | yes | 0.02 | 0.36 | 47.2 | 16.7 | 42.2 | 16.7 | 0.0 |
| 12 | yes | 0.28 | 0.36 | not measurable | not measurable | not measurable | not measurable | not measurable |
| 13 | yes | 0.75 | 0.65 | 61.0 | 21.2 | 62.4 | 21.2 | 0.0 |
| 14 | no | 1.00 | 0.23 | 43.9 | 29.7 | 12.8 | 29.7 | 0.0 |
| 15 | no | 0.14 | 0.63 | 0.0 | 9.6 | not measurable | not measurable | 19.2 |
| 16 | no | 0.18 | 0.47 | 0.0 | 15.6 | 0.0 | 15.6 | 29.7 |
| 17 | yes | 0.75 | 0.67 | not measurable | not measurable | 82.9 | 39.0 | not measurable |
| 18 | yes | 0.73 | 0.54 | 62.5 | 1.0 | 54.5 | 1.0 | 0.0 |
| 19 | yes | 0.75 | 0.73 | 84.8 | 31.1 | 79.2 | 31.1 | 0.0 |
| 20 | no | 0.00 | 0.37 | 0.0 | 16.9 | 0.0 | 16.9 | 0.0 |
| 21 | yes | 0.66 | 0.66 | 66.0 | 31.1 | 70.0 | 31.1 | 0.0 |
| 22 | no | 0.85 | 0.55 | 61.0 | 40.0 | not measurable | not measurable | 8.0 |
| 23 | no | 0.00 | 0.59 | 0.0 | 8.0 | not measurable | not measurable | 7.0 |
| 24 | no | 0.00 | 0.23 | 0.0 | 21.2 | not measurable | not measurable | 0.0 |
| 25 | no | 0.00 | 0.42 | 0.0 | 7.0 | 0.0 | 7.0 | 7.0 |
| 26 | no | 0.00 | 0.34 | 0.0 | 9.0 | 0.0 | 9.0 | 18.0 |
| 27 | no | 0.15 | 0.45 | 24.0 | 14.0 | not measurable | not measurable | 8.0 |
| 28 | no | 0.02 | 0.43 | not measurable | not measurable | not measurable | not measurable | not measurable |
| 29 | no | 0.00 | 0.32 | 0.0 | 3.1 | 0.0 | 3.1 | 0.0 |
| 30 | no | 0.00 | 0.03 | 0.0 | 4.2 | 0.0 | 4.2 | 0.0 |
| 31 | yes | 0.99 | 0.37 | 67.3 | 26.5 | not measurable | not measurable | 10.5 |
| 32 | yes | 0.24 | 0.62 | 0.0 | 11.4 | 42.5 | 11.4 | 23.2 |
| 33 | yes | 0.48 | 0.19 | 43.8 | 7.1 | 31.1 | 7.1 | 0.0 |
| 34 | no | 0.00 | 0.57 | 0.0 | 17.4 | 0.0 | 17.4 | 40.9 |
| 35 | yes | 0.72 | 0.60 | 73.0 | 34.1 | not measurable | not measurable | 48.1 |
| 36 | no | 0.68 | 0.59 | 61.4 | 24.9 | 63.8 | 24.9 | 101.8 |
| 37 | no | 0.00 | 0.38 | 0.0 | 7.1 | 0.0 | 7.1 | 65.2 |
| 38 | yes | 0.69 | 0.38 | 64.0 | 20.0 | 30.0 | 20.0 | 0.0 |
| 39 | no | 0.04 | 0.42 | 0.0 | 12.7 | 47.0 | 12.7 | 34.6 |
| 40 | no | 0.02 | 0.51 | 0.0 | 42.5 | 35.4 | 42.5 | 0.0 |
| 41 | yes | 0.70 | 0.54 | not measurable | not measurable | 83.6 | 59.4 | not measurable |
| 42 | yes | 0.53 | 0.43 | not measurable | not measurable | not measurable | not measurable | not measurable |
| 43 | no | 0.00 | 0.48 | 0.0 | 4.2 | 0.0 | 4.2 | 0.0 |
| 44 | no | 0.00 | 0.58 | 0.0 | 32.5 | 52.4 | 32.5 | 0.0 |
| 45 | yes | 0.45 | 0.58 | 80.6 | 25.0 | not measurable | not measurable | 6.0 |
| 46 | no | 0.00 | 0.28 | 0.0 | 6.0 | 0.0 | 6.0 | 0.0 |
| 47 | no | 0.00 | 0.28 | 0.0 | 12.8 | 0.0 | 12.8 | 26.9 |
| 48 | yes | 0.80 | 0.45 | 57.5 | 9.6 | 62.0 | 9.6 | 83.2 |
| 49 | no | 0.00 | 0.58 | 0.0 | 9.9 | 0.0 | 9.9 | 0.0 |
| 50 | no | 0.00 | 0.75 | 0.0 | 11.7 | 0.0 | 11.7 | 42.5 |
| 51 | yes | 0.07 | 0.45 | 29.5 | 9.9 | 26.9 | 9.9 | 0.0 |
| 52 | no | 0.00 | 0.62 | 0.0 | 20.1 | not measurable | not measurable | 5.3 |
| 53 | no | 0.25 | 0.65 | not measurable | not measurable | not measurable | not measurable | not measurable |
| 54 | yes | 0.59 | 0.60 | not measurable | not measurable | 54.8 | 18.0 | not measurable |
| 55 | no | 0.00 | 0.69 | 0.0 | 15.2 | 0.0 | 15.2 | 0.0 |
| 56 | no | 1.00 | 0.69 | 60.5 | 31.0 | not measurable | not measurable | 0.0 |
| 57 | yes | 0.80 | 0.52 | 79.5 | 18.4 | not measurable | not measurable | 0.0 |
| 58 | no | 0.04 | 0.60 | 0.0 | 16.7 | 31.2 | 16.7 | 0.0 |
| 59 | no | 0.86 | 0.67 | 64.1 | 27.2 | 56.6 | 27.2 | 0.0 |
| 60 | yes | 0.23 | 0.65 | 0.0 | 33.6 | 57.3 | 33.6 | 50.8 |
| 61 | no | 0.17 | 0.47 | 0.0 | 8.5 | 0.0 | 8.5 | 0.0 |
| 62 | yes | 0.92 | 0.51 | 53.7 | 26.2 | 75.3 | 26.2 | 75.3 |
| 63 | yes | 0.51 | 0.49 | not measurable | not measurable | not measurable | not measurable | not measurable |
| 64 | yes | 0.46 | 0.46 | 0.0 | 15.4 | 0.0 | 15.4 | 61.4 |
| 65 | no | 0.00 | 0.91 | 14.2 | 12.1 | not measurable | not measurable | 24.2 |
| 66 | yes | 0.84 | 0.49 | not measurable | not measurable | not measurable | not measurable | not measurable |
| 67 | no | 0.02 | 0.54 | not measurable | not measurable | not measurable | not measurable | not measurable |

### C. Run ids and cost

- Run directory: `$GROUP_HOME/lemcvt_results/20261228T175825Z_a40b_ttv_split_hollows/` (`measure.json`, `tables.md`, `per_hollow.md`, `figs.json`, `pub/` for the PDFs and grayscale previews). The first run, before the second part of the paste, wrote the same measures to `20261228T172857Z_a40_ttv_hollow_zone/a40b/`; the numbers are identical.
- Read only: `20261208T203543Z_a34c_ttv_K_D_scorecard/du71/` (`NL71_it5.npy`, `NL71_masks.npz` it5, `NL71_clip.npz` clip_it5, `LS71_it20.npy`, `LS71_masks.npz` it20), the Addendum 37 NSmin 1 m surface and its clip mask, the Addendum 36 1 m linear split and plain AD surfaces, and the a40-1 geometry and Figure 2 window.
- Jobs on serc, no `--account`: 57320922 (39 s on 2 CPUs) and 57321335 (48 s on 2 CPUs, measures again plus both figures). Total 174 CPU-seconds = 0.05 core-hours; printed estimate 0.2. Addendum 40 in total: 0.10 core-hours.
- Code: `reports/v2/scripts/a40b_measure.py` (measures, readings, tables), `a40b_post.py` (figures). Job scripts in `$SCRATCH/lemcvt_jobs/a40/`.
- Figures are `fig3_...` and `fig4_...` in `reports/v2/figures/a40/` so that the a40-1 files are not overwritten. Both were rendered and looked at before going in. Font: Liberation Sans.

### D. Every choice made

1. Counted cells: in the domain, not held, with a full 11 m window inside the domain (as a40-1 measure 6), and more than 8 m (center to center) from every channel cell of the mask's network.
2. Along-slope second derivative from the fit z = a x² + b y² + c xy + d x + e y + f: (2a d² + 2c d e + 2b e²) / (d² + e²). Contour part: Laplacian minus that.
3. A hollow survives a mask if at least half of its U_L cells are counted.
4. Width: on a40-1's transect 2, limited to the traced polygon's run on the transect (through the axis point, or the nearest run) plus 20 m each side, inside the 60 m half-length. Not measurable if the transect does not cross the polygon, if any sample inside the limit is on a cell that is not counted, or if no sample within 15 m of the axis is inside the limit.
5. Measure 4: "within 50 m of the mapped head along the flow path" is the scorecard's flow-path distance on the lidar's 1 m D8 from a model channel cell to the Addendum 28 head cell. Shares are pooled over the counted U_L cells of each group. Group sizes for the "at least 10" rule count hollows that survive M_NL.
6. Measure 5: the clip masks are the solver's stored ones for each surface; clipped cells are dropped from the counted cells.
7. Measure 6: five-point stencil on hillslope cells (not network, not held, not on the domain edge), as a40-1 Table 2.
8. Nonlinear control network: the 876 m² rule network less cells under 983 m² (as a40-1). Linear control network: the 876 m² rule network.
9. N-2's "within a factor of 2" is read as the larger over the smaller.
10. The mechanism table uses medians over all counted upper-hollow cells (not only the concave ones).
11. Figure 4's color scale is ±0.03 per meter (about 2 × U/D), saturated beyond; chosen before drawing.
12. The earlier report file was renamed to the name the paste asks for and rewritten.
