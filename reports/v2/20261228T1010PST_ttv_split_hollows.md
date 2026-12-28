# EXPLANATION TEST. Tennessee Valley: are the nonlinear split model's hollows like the real ones? (Addendum 40, paste a40-2)

**This is an explanation test. It was designed after seeing the result of paste a40-1. It is not a field-value result and not an independent prediction.**

Paste a40-2 continues `reports/v2/20261228T0945PST_ttv_hollow_zone.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. Post-processing only, 1 m surfaces only; no solve was run and no earlier file was changed.

**The paste reached me cut off.** It ends in the middle of the N-5 sentence ("At least 10 hollows in each group,"). Whatever followed (what each outcome means, expectations, figures, rules, report layout) I did not receive. I kept the a40-1 rules and layout, made no figure, and give no "what it means" section. The paste as received is quoted in appendix A.

## 1. Summary

1. **Explanation test, designed after a40-1.** V-0 holds: through the 11 m window the real landscape's concave cells are 1.60 times more common in the upper hollows than outside, so the measure sees real hollows.
2. **N-1 holds (right place).** On its own network the nonlinear split's ratio is 2.82, against the lidar's 1.60 on the same cells.
3. **N-2 fails (strength).** Its concave upper-hollow cells have a median Laplacian of 0.0036 per meter, 0.28 of the lidar's 0.0130. The nonlinear split's hollows are concave, but about four times weaker than the real ones.
4. **N-3 fails (width).** Where both have a concave zone at mid-hollow the model's is 2.6 times wider than the lidar's (26 hollows). In 31 of the 57 measurable hollows the model has none at the axis; the lidar has one in all 57.
5. **N-4 holds (the creep law makes the difference).** On the lidar's network: nonlinear 0.436, linear 0.005.
6. **N-5 fails (inherited from channels).** Concave share 0.608 in the 30 hollows with a model channel within 50 m of the mapped head, 0.163 in the 37 without; the lidar is 0.57 and 0.54. It needed at least half.
7. Neither own-network loop had settled (nonlinear stopped at pass 6 with a failed solve, pass 5 used; linear hit the 20-pass limit). No concave cell sits at the tangent clip. Without hollow 28 nothing changes. Cost 0.02 core-hours.

## 2. State check

- `v2.3-tiles` at `0049955`, equal to origin; the a40-1 report committed; no job running.
- Every surface the paste names was stored; none was re-solved.
- Own networks: the nonlinear loop's record says `solve_failed_after_retry` at pass 6, scored pass 5, flagged (the network was still changing by 5 % per pass). The linear loop's record says `max_iter` at pass 20, flagged (still changing by 10 % per pass).
- The own-network and linear control surfaces are stored in single precision; the nonlinear control and plain AD in double.

## 3. Results

The Laplacian from this fit equals the package's `total_curvature` on the lidar to 4e-16 of its largest value.

**Table 1. Masks.** Cells within 8 m of the named network are left out.

| Mask | Network | Upper-hollow cells counted (of 211,759) | Hollows that survive (of 67) |
|---|---|---|---|
| M_NL | nonlinear split, own network (also used for AD) | 203,816 | 67 |
| M_LS | linear split, own network | 157,603 | 61 |
| M_C | either control's network | 199,108 | 66 |

**Table 2. Measures 1 and 2, all 67 hollows.** Each model row is followed by the lidar on exactly the same cells. U/D is 0.014 per meter.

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
| Plain AD | M_NL (the nonlinear own-network mask) | 0.311 | 0.354 | 0.88 | 0.373 | 0.492 | 0.76 | 0.0089 | 0.64 | 0.282 |
| the lidar on the same cells | M_NL | 0.556 | 0.347 | 1.60 | 0.630 | 0.335 | 1.88 | 0.0130 | 0.93 | 0.524 |

- **Nonlinear split.** Concave on about 40 % of upper-hollow cells against the lidar's 55 %, and far less often concave outside the hollows than the lidar (0.14 against 0.35). That is why its ratio is higher than the lidar's. Where it is concave, it is weakly so: 0.26 of U/D against the lidar's 0.93.
- **Linear split.** Almost never concave through the window either (0.2 to 0.5 %). Its ratios (8, 13) are ratios of two near-zero shares and mean nothing. Its contours do converge in the hollows (0.38 to 0.47).
- **Plain AD.** Concave less often in the hollows than outside, as in a40-1.
- **Own network against the lidar's network.** The nonlinear numbers barely move (0.394 against 0.436; strength the same).

**Table 3. Measure 3, width of the concave zone at mid-hollow.** Median (middle half), meters.

| Surface | Mask | Hollows measurable | Not measurable | Model W | Model W = 0 (count) | Lidar W on the same hollows | Lidar W = 0 | Per-hollow ratio, model ÷ lidar | Hollows in the ratio |
|---|---|---|---|---|---|---|---|---|---|
| Nonlinear split, own network | M_NL | 57 | 10 | 0.0 (0.0 to 61.0) | 31 | 16.0 (9.9 to 25.0) | 0 | 2.64 (1.98 to 3.59) | 26 |
| Linear split, own network | M_LS | 24 | 43 | 0.0 (0.0 to 0.0) | 24 | 12.2 (7.8 to 17.0) | 0 | none | 0 |
| Nonlinear split control | M_C | 47 | 20 | 30.0 (0.0 to 56.9) | 20 | 15.6 (9.7 to 25.5) | 0 | 2.53 (1.79 to 3.38) | 27 |
| Linear split control | M_C | 47 | 20 | 0.0 (0.0 to 0.0) | 47 | 15.6 (9.7 to 25.5) | 0 | none | 0 |
| Plain AD | M_NL | 57 | 10 | 7.0 (0.0 to 29.7) | 25 | 16.0 (9.9 to 25.0) | 0 | 1.77 (0.83 to 2.77) | 32 |

The nonlinear split is all or nothing at mid-hollow: no concave zone at the axis in 31 of 57 hollows, and a zone about 2.6 times wider than the real one in the other 26.

**Table 4. Measure 4, nonlinear split on its own network.**

| Group | Hollows | that survive the mask | Upper-hollow cells counted | Concave share, model | Concave share, lidar on the same cells |
|---|---|---|---|---|---|
| Model channel within 50 m of the mapped head | 30 | 30 | 105,576 | 0.608 | 0.570 |
| No model channel within 50 m | 37 | 37 | 98,240 | 0.163 | 0.541 |

Where the model has a channel near the mapped head, its upper hollow is as often concave as the real one. Where it does not, it is concave on 16 % of cells against the real 54 %.

**Measure 5, solver check.** No concave upper-hollow cell sits at the tangent clip on either nonlinear surface (share 0.0000), so measures 1 and 2 are unchanged without them (own network: 0.394, ratio 2.84, 0.0036 per meter; control: 0.436, ratio 3.78, 0.0036 per meter).

**Measure 6, native check (five-point stencil, hillslope cells).** Nonlinear split on its own network: 0.397 in the upper hollows, 0.149 outside, 0.203 of all hillslope cells (a40-1 Table 2 for the control at 1 m: 0.436, 0.129, 0.202). Linear split on its own network: none; median Laplacian -0.0140 per meter = -U/D.

**Without hollow 28.** Nonlinear own network: 0.395, 0.140, ratio 2.83 (lidar 1.60); strength 0.0036 against 0.0130; width ratio 2.64 on 26 hollows. The readings are the same. The full tables are in the run directory (`a40b/tables.md`).

## 4. Readings (fixed in the paste)

| Reading | Result | Numbers |
|---|---|---|
| V-0, the measure sees real hollows | Holds | Paired lidar ratio 1.60 (needs 1.25). |
| N-1, right place | Holds | Model ratio 2.82; 0.75 × lidar ratio = 1.20. |
| N-2, real strength | Fails | 0.0036 against 0.0130 per meter: a factor of 3.6 (allowed 2). |
| N-3, real width | Fails | Median per-hollow ratio 2.64 on 26 hollows (allowed 0.67 to 1.5). |
| N-4, the creep law makes the difference | Holds | 0.436 against 0.005: a difference of 0.43 (needs 0.2). |
| N-5, not just inherited from channels | Fails | 0.163 without a nearby model channel, 0.608 with: 0.27 of it (needs 0.5). Groups of 37 and 30 hollows, both above 10. The rest of the N-5 rule was cut off; with both groups above 10 it should not matter. |

The paste's list of what each outcome means did not reach me, so I give none.

## 5. Where it is weak

1. **Designed after the result it explains.** See the label at the top.
2. **Neither own-network surface is a settled state.** Both loops were still changing their networks when they stopped.
3. **N-1 holds partly because the model is too convex outside the hollows.** Its upper-hollow share (0.39) is below the lidar's (0.56); the ratio is high because its outside share (0.14) is far below the lidar's (0.35).
4. **N-3 compares only the 26 hollows where both are concave.** The 31 hollows where the model has no concave zone at the axis are not in the ratio. The model's wide runs may also be cut by the limit (polygon plus 20 m); I did not count how many reach it.
5. **The starting cell differs between model and lidar** (each surface's own largest Laplacian within 15 m of the axis).
6. **M_LS removes a quarter of the upper-hollow cells** and leaves 24 measurable hollows, because the linear loop's network is twice as long (39,451 cells against 18,230).
7. **Measure 4 uses the lidar's flow paths** (the scorecard's flow-path distance to the Addendum 28 head cell), not the model's own.
8. **Flow lines and, for the controls, the network are inherited from the lidar,** as in a40-1.
9. No figure was made, because none reached me in the paste.

## 6. Appendices

### A. Paste a40-2 as received (cut off at the end)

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
> - N-5, not just inherited from channels. Holds if the concave share in hollows without a nearby model channel is at least half the share in hollows with one. At least 10 hollows in each group,
>
> [The paste as received ends here, in the middle of the N-5 sentence.]

### B. Run ids and cost

- Outputs: `$GROUP_HOME/lemcvt_results/20261228T172857Z_a40_ttv_hollow_zone/a40b/` (`measure.json`, `tables.md`).
- Read only: `20261208T203543Z_a34c_ttv_K_D_scorecard/du71/` (`NL71_it5.npy`, `NL71_masks.npz` it5, `NL71_clip.npz` clip_it5, `LS71_it20.npy`, `LS71_masks.npz` it20), the Addendum 37 NSmin 1 m surface and its clip mask, the Addendum 36 1 m linear split and plain AD surfaces, and the a40-1 geometry sources.
- Job 57320922 on serc, no `--account`: 39 s on 2 CPUs = 0.02 core-hours (estimate 0.2). Addendum 40 in total: 0.07 core-hours.
- Code: `reports/v2/scripts/a40b_measure.py` (measures, readings and tables in one script; it imports the geometry from `a40_measure.py`).

### C. Every choice made

1. Counted cells: in the domain, not held, with a full 11 m window inside the domain (as a40-1 measure 6), and more than 8 m (center to center) from every channel cell of the mask's network.
2. Along-slope second derivative from the fit z = a x² + b y² + c xy + d x + e y + f: (2a d² + 2c d e + 2b e²) / (d² + e²). Contour part: Laplacian minus that.
3. A hollow survives a mask if at least half of its U_L cells are counted.
4. Width: on a40-1's transect 2, limited to the traced polygon's run on the transect (through the axis point, or the nearest run) plus 20 m each side, inside the 60 m half-length. Not measurable if the transect does not cross the polygon, if any sample inside the limit is on a cell that is not counted (masked, or without a full window), or if no sample within 15 m of the axis is inside the limit.
5. Measure 4: "within 50 m of the mapped head along the flow path" is the scorecard's flow-path distance on the lidar's 1 m D8 from a model channel cell to the Addendum 28 head cell. Shares are pooled over the counted U_L cells of each group. Group sizes for the "at least 10" rule count hollows that survive M_NL.
6. Measure 5: the clip masks are the solver's stored ones for each surface; clipped cells are dropped from the counted cells.
7. Measure 6: five-point stencil on hillslope cells (not network, not held, not on the domain edge), as a40-1 Table 2.
8. Nonlinear control network: the 876 m² rule network less cells under 983 m² (as a40-1). Linear control network: the 876 m² rule network.
9. N-2's "within a factor of 2" is read as the larger over the smaller.
10. The paste was cut off: a40-1's rules were kept (serc, cost limit, file locations, commit and push, no merge or tag); no figure; no "what it means" section.
