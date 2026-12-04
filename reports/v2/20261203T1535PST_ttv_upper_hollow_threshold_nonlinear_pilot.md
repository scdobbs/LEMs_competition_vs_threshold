# Tennessee Valley: the upper hollow measured to a line, channels that start too high, a self-calibrated threshold, and a nonlinear solver pilot (Addendum 29)

Directive: `reports/directives/2026-12-03T0930PST_v2_addendum_29_ttv_upper_hollow_threshold_nonlinear_pilot.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged.
Run directory: `$GROUP_HOME/lemcvt_results/20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot/`.

Names used here. **Head line**: the line across the valley through the mapped head, as wide as the traced deposit there. **Upper hollow, flow version**: the part of a traced hollow whose water crosses the head line before leaving the polygon. **Upper hollow, geometric version**: everything in the polygon on the upslope side of the head line. **Strip**: Addendum 28's upper hollow (water passing within 5 m of the head cell). **Real landscape**: the lidar read through the same channel-start rule as the models. **Too high**: a connected channel runs more than 10 m above the head line, into ground the field map shows as unchanneled. **AD model**: advection and diffusion act at every cell. **Split model**: channels incise, hillslopes diffuse, a threshold on area × slope² decides which is which. **Field threshold**: 876.3 m². **Self-calibrated threshold**: the threshold measured at the mapped heads by the rule's own procedure. Position **p** is in metres from the mapped head, positive upslope. **Δ** is a model's p less the real landscape's p in the same hollow.

## 1. Summary

1. **H-1, AD model: holds, robust.** It starts its channels too high in 66 of 67 hollows; the real landscape through the same rule does in 16. At 2, 4 and 8 m it is 67 of 67.
2. **H-1, the two primary split models: does not hold.** The linear split model (self-consistent, K and D held) is too high in 7 hollows, fewer than the real landscape; the nonlinear split model (one pass) in 20, four more (+0.06 in share against the 0.3 needed).
3. **P-1 (descriptive).** Hollow by hollow against the real landscape, the AD model starts a median 107 m higher and is within 10 m in 0 of 67; the linear split model a median 8 m lower, within 10 m in 30; the nonlinear one-pass model a median 1 m higher but within 10 m in only 18 (31 higher, 18 lower).
4. **C-1 holds.** The self-calibrated threshold is 453 m² (the field threshold is 876 m²); with it the real landscape's median start moves from 23 m below the mapped head to 0 m.
5. **C-2 holds.** The middle half of the real landscape's starts still spans 57 m (49 m at the field threshold), and the lower threshold raises its too-high count from 16 to 30.
6. **N-1 fails.** On its own first-pass network the nonlinear split model now converges at the fitted critical slope of 0.561, which Addendum 28 could not reach, but with 4.6 % of interior hillslope cells at the slope limit. The share is at or under 1 % only at a critical slope of 1.00 (0.76 %); the reading needed 0.62 or lower. On the second-pass network no converged solve is under 3 %.
7. **N-2 fails.** The cells at the limit are not concentrated in the hollows (enrichment 0.89 against the 2 needed); they are concentrated within 20 m of channels (2.65), and half of them lie in two 300 m windows.
8. **The upper hollow.** Measured to a line, it holds a median 52 % of each traced polygon against the strip's 29 %; the strip had under-counted "too high" by 2 to 5 hollows for the real landscape and three split models.
9. **Not as expected:** the self-calibrated threshold is 453 m², not near Addendum 24's 627 m² (a different statistic, section 5); head 28's polygon does not drain to its head; the AD model is 66, not 67.
10. **Stopped here.** No self-consistent nonlinear loop was run, nothing merged or tagged; 12.8 core-hours, of which the pilot 12.2.

## 2. State check, and where the repo differed from the directive

**State at the start.** `v2.3-tiles` equalled `origin/v2.3-tiles` at `78c3974` (the Addendum 28 report); no jobs were queued or running. The start-of-work test job passed: ruff clean, mypy clean, 293 tests passed. No package code changed in this addendum, so the Addendum 18 regression gate was not needed and `docs/numerics_changes.md` has no new entry.

**Barred layers.** Nothing in the calculations, figures or viewer reads the `channels` or `channel_heads` layers of the M&D georeferenced file. The viewer build asserts that the file's name does not appear in the page and that the two arrays are empty.

**Where the repo and the directive differed.** Nothing that stops the work. Five points:

1. **The three fixed networks have the cell counts the directive gives** (20,995, 22,427 and 24,635); the code asserts them.
2. **Head 28's polygon** is 22,336 one-metre cells here (the directive quotes 22,358 m²); the strip in it is 759 m², as quoted.
3. **The strip's middle half** is 13 to 48 % of the polygon on the cell counts (the directive quotes 13 to 50 %).
4. **Four heads have no rule value at their block.** Heads 26, 27, 30 and 47 sit in a 12 m block that no other block drains into (area 144 m²), where the rule's slope is not defined. The self-calibrated threshold is therefore a median over 63 heads, not 67 (section 5).
5. **The linear self-consistent loop does not settle at the self-calibrated threshold** (section 5). Its row is the 20th pass, flagged, as the Addendum 28 scoring rule says.

## 3. The upper hollow, measured to a line

**What was measured.** For each of the 67 hollows the head line is the Addendum 28 fill-width segment: the line through the mapped head, perpendicular to the downslope path, cut to the piece of the polygon that holds the head. It is rasterised so that no diagonal flow step can pass through it. The flow version of the upper hollow is every polygon cell whose 1 m lidar flow path reaches a cell of that line before it leaves the polygon. The geometric version is every polygon cell on the upslope side of the line, in the connected pieces that touch the line. The strip of Addendum 28 is kept for comparison only.

| quantity (67 hollows) | median | middle half |
|---|---|---|
| polygon area (1 m cells) | 5,140 m² | 3,226 to 8,348 |
| Addendum 28 strip | 1,160 m² | 432 to 3,497 |
| strip, share of the polygon | 29% | 13% to 48% |
| upper hollow, flow version (U_L) | 2,594 m² | 1,234 to 4,806 |
| U_L, share of the polygon | 52% | 37% to 71% |
| upper hollow, geometric version (U_G) | 3,439 m² | 2,306 to 5,413 |
| U_G, share of the polygon | 75% | 55% to 89% |
| U_L ÷ U_G | 0.94 | 0.63 to 0.99 |
| lower fill (polygon less U_L) | 2,066 m² | 1,166 to 3,804 |
| head line length (the fill width at the head) | 37 m | 28 to 50 |
| upslope extent, to the head line (U_L) | 82 m | 64 to 120 |
| upslope extent of Addendum 28 (to the head cell, strip) | 77 m | 52 to 115 |

**Observation.** The flow version holds a median 52 % of the polygon against the strip's 29 %. It is larger than the strip in 57 of 67 hollows, and under 10 % of the polygon in 3 (the strip: 16). The two new versions agree within a factor of two in 53 of 67 hollows (median ratio 0.94). In the other 14 the flow version is under half of the geometric one; in none is it over twice. Figure 1 shows three windows and the hollow-by-hollow comparison with the strip.

**The listed hollows** (flow version under half or over twice the geometric version, or under 10 % of the polygon). Each was looked at on the hillshade with 5 m contours (Figure 7, appendix B). In every one the reason is the same kind: part of the traced outline lies on ground whose water leaves through the polygon's side instead of running down to the head line. In two (heads 23 and 31) much of that water comes back to the line after leaving the outline; it is not counted, by the rule.

| head | polygon (m²) | strip | U_L | U_G | U_L ÷ U_G | head line (m) | polygon cells outside U_L whose flow reaches the head line after leaving the polygon | why |
|---|---|---|---|---|---|---|---|---|
| 9 | 3,864 | 1,198 (31%) | 1,265 (33%) | 3,173 (82%) | 0.40 | 34 | 0 (0%) | the outline is about twice as wide as the trough: the central trough drains to the line, the two flanks drain out through the polygon's sides |
| 11 | 4,484 | 675 (15%) | 691 (15%) | 3,769 (84%) | 0.18 | 28 | 0 (0%) | the polygon runs 150 m along the slope to the south-west of the head; only the 40 m nearest the head drains to the line, the rest leaves through the long south side |
| 14 | 2,556 | 409 (16%) | 478 (19%) | 2,387 (93%) | 0.20 | 17 | 0 (0%) | a single thread along the axis reaches the line; the broad upper part of the outline is on ground that sheds water out through both sides |
| 23 | 721 | 329 (46%) | 318 (44%) | 710 (98%) | 0.45 | 3 | 249 (35%) | a 15 m wide polygon whose outline sits a few metres off the lidar's flow line: a third of it leaves the outline and comes back to the line (35 % after leaving) |
| 24 | 1,916 | 406 (21%) | 648 (34%) | 1,411 (74%) | 0.46 | 34 | 7 (0%) | the head line crosses the polygon obliquely; the wedge to its north-east drains to it, the north-west half drains out through the west side |
| 27 | 2,373 | 133 (6%) | 991 (42%) | 2,203 (93%) | 0.45 | 20 | 170 (7%) | the south-west edge leaves the outline and comes back (7 %); the north-east half drains out through the north-east side into the next valley |
| 28 | 22,336 | 759 (3%) | 832 (4%) | 21,791 (98%) | 0.04 | 27 | 86 (0%) | the polygon is a 340 m arc wrapped round a spur; only its lowest tip drains to the head, the rest drains off the spur to other valleys. The geometric version counts 98 % because the whole arc lies on the upslope side of the line |
| 30 | 904 | 180 (20%) | 342 (38%) | 852 (94%) | 0.40 | 14 | 0 (0%) | a narrow polygon set obliquely to the slope: the south-east half drains to the line, the north-west half drains out through the north-west side |
| 31 | 2,554 | 199 (8%) | 1,143 (45%) | 2,464 (96%) | 0.46 | 27 | 1,311 (51%) | a two-lobed polygon: the east lobe's water leaves across the notch between the lobes and then reaches the line (51 % after leaving) |
| 42 | 5,227 | 111 (2%) | 270 (5%) | 5,161 (99%) | 0.05 | 15 | 0 (0%) | a 110 m wide polygon lying across the slope with the head at its east corner; only the corner drains to the line, the rest drains out through the south side |
| 53 | 4,848 | 628 (13%) | 729 (15%) | 4,798 (99%) | 0.15 | 12 | 139 (3%) | the head is at the north-east corner of a 150 m polygon; the near third drains to the line, the south-west two thirds drains out through the south-east side (3 % comes back) |
| 56 | 2,902 | 456 (16%) | 388 (13%) | 2,541 (88%) | 0.15 | 17 | 0 (0%) | the head line is near the polygon's lower end; a wedge just above it drains to it, and the upper two thirds, crossed by a track bend visible in the hillshade, drains out through the sides |
| 63 | 4,497 | 397 (9%) | 1,203 (27%) | 3,419 (76%) | 0.35 | 42 | 7 (0%) | the triangle just west of the line drains to it; the north-west arm of the polygon drains out through its south side |
| 65 | 2,388 | 65 (3%) | 22 (1%) | 2,375 (99%) | 0.01 | 5 | 0 (0%) | the polygon runs 130 m along the slope north-west of the head, which is at its tip; almost none of it drains to the head line |

**Head 28.** The planner expected this polygon to drain partly past the head on flow lines the strip missed. That is not what the lidar shows. The polygon is a 340 m arc wrapped round a spur (Figure 1, left). The flow version is 832 m², 4 % of the polygon, against the strip's 759 m² (3 %): only the lowest tip drains to the head line. Of the other 21,000 cells, 86 reach the head line after leaving the polygon; the rest drain off the spur into other valleys. The geometric version counts 98 % of the polygon because the whole arc lies on the upslope side of the line, so at this hollow the geometric version is the wrong one. No score changes at head 28: every model but the AD model starts 55 m below the head there with either version, and the AD model is too high with either.

**Correction to the Addendum 28 report, section 3.** That report said the strip mattered only for the "share of the upper hollow that is channel" numbers; that was wrong: the strip also under-counted "too high", which rises with the flow version from 12 to 16 hollows for the real landscape, 5 to 7 and 15 to 20 for the two primary split models, and 14 to 19 for the split model as fitted.

## 4. The re-scored channel starts

**What was measured.** The channel sets are those of Addendum 28, read from its stored masks: the real landscape through the rule, the AD model at 1 m and at 2, 4 and 8 m, the two linear self-consistent split models, the nonlinear one-pass split model and the split model as fitted. In each hollow, d is the distance down the path from the head to the first channel cell (Addendum 28's, reproduced exactly; the code asserts it) and u is the longest flow length to the head line among channel cells of the upper hollow that connect to the line through channel cells. Then p = +u when u exceeds 10 m, otherwise −d. The four classes are unchanged: too high (p above +10 m), at the mapped head (within 10 m), within the fill (down to the toe), retreated (below the toe, or no channel within 300 m).

**The second AD rule is dropped.** On a steady AD surface incision is E = U + D∇²z, so "incision exceeds the diffusion term" reduces to "incision exceeds half the uplift rate", which is the first rule; Addendum 28 found the same channel cells from both.

| model | too high (flow version) | too high (geometric version) | too high with the Addendum 28 strip | at the mapped head | within the fill | retreated | median p (m) | middle half of p | no channel within 300 m | too-high share less the real landscape's | H-1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Real landscape through the same rule | **16** | 16 | 12 | 10 | 19 | 22 | -23 | -49 to +0 | 0 | – | reference |
| AD model | **66** | 66 | 67 | 1 | 0 | 0 | +80 | +57 to +120 | 0 | +0.75 | **holds, robust** |
| Linear split model, self-consistent, K and D held | **7** | 7 | 5 | 4 | 20 | 36 | -52 | -106 to -20 | 0 | -0.13 | **does not hold** |
| Nonlinear split model, one pass | **20** | 20 | 15 | 12 | 16 | 19 | -13 | -59 to +19 | 0 | +0.06 | **does not hold** |
| Linear split model, self-consistent, K and D re-fitted | **1** | 1 | 1 | 1 | 12 | 53 | -104 | -144 to -61 | 0 | -0.22 | does not hold |
| Split model as fitted (the lidar's network) | **19** | 19 | 14 | 10 | 19 | 19 | -20 | -37 to +13 | 0 | +0.04 | does not hold |
| AD model at 2 m | **67** | 67 | 67 | 0 | 0 | 0 | +60 | +42 to +78 | 0 | +0.76 | holds, robust |
| AD model at 4 m | **67** | 67 | 67 | 0 | 0 | 0 | +75 | +51 to +106 | 0 | +0.76 | holds, robust |
| AD model at 8 m | **67** | 67 | 67 | 0 | 0 | 0 | +80 | +60 to +116 | 0 | +0.76 | holds, robust |

**H-1, a model starts its channels too high** (its too-high share exceeds the real landscape's by at least 0.3; robust if also with the geometric version and at 5 and 15 m). Each cell is "model count against the real landscape's count (difference in share)".

| model | flow version, 10 m (the reading) | geometric version, 10 m | flow version, 5 m | flow version, 15 m | holds | robust |
|---|---|---|---|---|---|---|
| AD model | 66 against 16 (+0.75) | 66 against 16 (+0.75) | 67 against 18 (+0.73) | 66 against 13 (+0.79) | yes | yes |
| Linear split model, self-consistent, K and D held | 7 against 16 (-0.13) | 7 against 16 (-0.13) | 7 against 18 (-0.16) | 6 against 13 (-0.10) | no | no |
| Nonlinear split model, one pass | 20 against 16 (+0.06) | 20 against 16 (+0.06) | 24 against 18 (+0.09) | 18 against 13 (+0.07) | no | no |
| Linear split model, self-consistent, K and D re-fitted | 1 against 16 (-0.22) | 1 against 16 (-0.22) | 2 against 18 (-0.24) | 1 against 13 (-0.18) | no | no |
| Split model as fitted (the lidar's network) | 19 against 16 (+0.04) | 19 against 16 (+0.04) | 22 against 18 (+0.06) | 15 against 13 (+0.03) | no | no |
| AD model at 2 m | 67 against 16 (+0.76) | 67 against 16 (+0.76) | 67 against 18 (+0.73) | 66 against 13 (+0.79) | yes | yes |
| AD model at 4 m | 67 against 16 (+0.76) | 67 against 16 (+0.76) | 67 against 18 (+0.73) | 66 against 13 (+0.79) | yes | yes |
| AD model at 8 m | 67 against 16 (+0.76) | 67 against 16 (+0.76) | 67 against 18 (+0.73) | 66 against 13 (+0.79) | yes | yes |
| Linear split model, self-consistent, K and D held, at the self-calibrated threshold (reported) | 15 against 30 (-0.22) | 15 against 30 (-0.22) | 17 against 33 (-0.24) | 12 against 28 (-0.24) | no | no |
| Nonlinear split model, one pass, at the self-calibrated threshold (reported) | 27 against 30 (-0.04) | 28 against 30 (-0.03) | 29 against 33 (-0.06) | 26 against 28 (-0.03) | no | no |

**Observation.**
- The AD model is too high in 66 of 67 hollows against the real landscape's 16: H-1 holds and is robust. At 2, 4 and 8 m it is 67 of 67. The one hollow where the 1 m AD model is not too high is head 65, whose upper hollow is 22 m² and reaches 9 m above the line, so that no channel can be more than 10 m up it.
- The linear split model, self-consistent with K and D held, is too high in 7 hollows, fewer than the real landscape. H-1 does not hold.
- The nonlinear split model, one pass, is too high in 20, four more than the real landscape (+0.06 in share). H-1 does not hold.
- The geometric version gives the same too-high counts as the flow version for every model at 10 m. The counts with the strip were lower by 2 to 5 for the real landscape and for three of the four split models (the re-fitted one stays at 1).

**P-1, where a model starts relative to the real landscape in the same hollow (descriptive).** Δ = p(model) − p(real landscape), hollow by hollow, so that the rule's own error cancels. **A caveat on Δ:** p is a flow length above the head line when the channel reaches up into the hollow and a path distance below the head otherwise, so Δ mixes the two whenever one start is above the line and the other is not; the last column counts those hollows. For the AD model that is 50 of 67.

| model | hollows compared (left out) | median Δ (m) | middle half | within 10 m / higher / lower | within 5 m / higher / lower | within 15 m / higher / lower | one start above the head line, the other not |
|---|---|---|---|---|---|---|---|
| AD model | 67 (0) | +107 | +83 to +138 | 0 / 67 / 0 | 0 / 67 / 0 | 0 / 67 / 0 | 50 |
| Linear split model, self-consistent, K and D held | 67 (0) | -8 | -59 to +0 | 30 / 5 / 32 | 26 / 6 / 35 | 34 / 3 / 30 | 11 |
| Nonlinear split model, one pass | 67 (0) | +1 | -16 to +35 | 18 / 31 / 18 | 17 / 32 / 18 | 23 / 27 / 17 | 16 |
| Linear split model, self-consistent, K and D re-fitted | 67 (0) | -78 | -137 to -8 | 14 / 3 / 50 | 13 / 3 / 51 | 16 / 3 / 48 | 15 |
| Split model as fitted (the lidar's network) | 67 (0) | +0 | +0 to +0 | 59 / 8 / 0 | 59 / 8 / 0 | 62 / 5 / 0 | 3 |
| AD model at 2 m | 67 (0) | +81 | +58 to +112 | 1 / 64 / 2 | 0 / 65 / 2 | 3 / 63 / 1 | 51 |
| AD model at 4 m | 67 (0) | +97 | +77 to +131 | 0 / 66 / 1 | 0 / 66 / 1 | 0 / 66 / 1 | 51 |
| AD model at 8 m | 67 (0) | +108 | +85 to +137 | 0 / 67 / 0 | 0 / 67 / 0 | 0 / 67 / 0 | 51 |

**Observation.** The AD model starts a median 107 m above the real landscape's start in the same hollow, and in no hollow within 10 m of it. The linear split model with K and D held starts a median 8 m below it, within 10 m in 30 of 67 hollows and lower in 32. The nonlinear one-pass model has a median Δ of +1 m but is within 10 m in only 18 hollows: it is higher in 31 and lower in 18, so the zero median is a balance of misses in both directions, not agreement. The split model as fitted uses the lidar's own network read at another block size, so its 59 of 67 within 10 m is close to a self-comparison. Figure 3 shows every hollow.

## 5. The self-calibrated threshold

**What was measured.** The rule's own quantity is M: on the 12 m block-mean surface, the largest area × slope² found anywhere upstream of a block, the block included. The self-calibrated threshold is the median of M at the 12 m block that holds each head's Addendum 28 head cell:

**C_self = 452.8 m²** (middle half 263 to 884), against the field threshold of 876.3 m². It is the median over 63 heads: four heads (26, 27, 30, 47) sit in a block with no block draining into it, where the rule's slope is undefined. Counting those four as below any threshold would give 426 m² (6 % lower). Only 24 % of heads have M at or above the field threshold at their own block.

**It differs from Addendum 24's 627 m² by −28 %, more than the 15 % the directive allows without an explanation.** The two numbers are not the same statistic. Addendum 24's 627 m² was the largest value over a five-cell cross (the pick's block and its four neighbours) on the domain-box lattice, for 64 picks; the same report gives 285 m² for the picks' own cells. Here the statistic is one block, the one holding the head cell, on the full-site lattice the rule uses, for 67 heads. Like for like: at the picks' own blocks this lattice gives a median 313 m² (Addendum 24: 285); at the head-cell blocks the block's own area × slope² is a median 388 m², and its upstream maximum, which is what the rule compares with the threshold, 453 m². Taking the largest of five blocks is what raised Addendum 24's number to 627. Nothing was changed to bring the two closer. Before the reruns the code checked that the rule, at the field threshold, reproduces the Addendum 27 networks of the real landscape and of the nonlinear one-pass model cell for cell.

**Results.** No parameter was refitted; the field threshold stays the primary one.

| model | threshold | heads found on its surface | channel cells | too high (flow / geometric) | at the mapped head | within the fill | retreated | median p (m) | middle half of p |
|---|---|---|---|---|---|---|---|---|---|
| Real landscape through the same rule | field | 131 | 20,472 | 16 / 16 | 10 | 19 | 22 | -23 | -49 to +0 |
| Real landscape through the same rule | self-calibrated | 312 | 31,507 | 30 / 30 | 15 | 13 | 9 | +0 | -16 to +42 |
| Linear split model, self-consistent, K and D held | field | 153 | 19,836 | 7 / 7 | 4 | 20 | 36 | -52 | -106 to -20 |
| Linear split model, self-consistent, K and D held | self-calibrated | 444 | 29,625 | 15 / 15 | 14 | 10 | 28 | -21 | -61 to +0 |
| Nonlinear split model, one pass | field | 110 | 22,427 | 20 / 20 | 12 | 16 | 19 | -13 | -59 to +19 |
| Nonlinear split model, one pass | self-calibrated | 300 | 32,633 | 27 / 28 | 9 | 17 | 14 | -4 | -37 to +34 |

**C-1, the rule's bias is removable** (at C_self the real landscape's median p within ±10 m of the mapped head): **holds.** The median moves from −23 m to 0 m. The median is exactly zero because p is set to −d with d = 0 whenever the channel reaches the head without going more than 10 m above it.

**C-2, the rule's scatter is not** (at C_self the middle half of the real landscape's p still spans at least 30 m): **holds.** The middle half is −16 to +42 m, a span of 57 m (49 m at the field threshold).

**Observation.** Centring the median costs "too high". At C_self the rule finds 312 heads on the real landscape (131 at the field threshold) and 31,507 channel cells (20,472), and its channels run more than 10 m above the head line in 30 of 67 hollows (16). The lower threshold removes the retreat (9 hollows retreated against 22) by starting channels higher everywhere, not by placing them better: the spread widens from 49 to 57 m.

**The two split models at C_self, against the real landscape at C_self.**

| model | hollows compared (left out) | median Δ (m) | middle half | within 10 m / higher / lower | within 5 m / higher / lower | within 15 m / higher / lower | one start above the head line, the other not |
|---|---|---|---|---|---|---|---|
| Linear split model, self-consistent, K and D held | 67 (0) | -33 | -64 to -1 | 12 / 8 / 47 | 11 / 8 / 48 | 17 / 6 / 44 | 21 |
| Nonlinear split model, one pass | 67 (0) | +0 | -33 to +2 | 24 / 15 / 28 | 22 / 16 / 29 | 27 / 14 / 26 | 11 |
| Real landscape at the self-calibrated threshold against itself at the field threshold (added) | 67 (0) | +26 | +7 to +36 | 17 / 49 / 1 | 15 / 51 / 1 | 20 / 46 / 1 | 16 |
| Linear split model (K and D held) at the self-calibrated threshold against the real landscape at the field threshold (added) | 67 (0) | +0 | -33 to +25 | 20 / 22 / 25 | 20 / 22 / 25 | 25 / 19 / 23 | 17 |
| Nonlinear split model, one pass, at the self-calibrated threshold against the real landscape at the field threshold (added) | 67 (0) | +12 | +0 to +45 | 26 / 34 / 7 | 22 / 36 / 9 | 28 / 33 / 6 | 15 |

The first two rows are the comparison the directive asks for (both at C_self). The three rows marked "added" compare a surface at C_self with the real landscape at the field threshold; they are there to show how far the lower threshold moves each start (the real landscape's own start moves up a median 26 m).

**The linear self-consistent loop at C_self does not settle.** With K and D held, 25 to 36 % of the network's cells change on every pass from the fourth on (12 to 19 % at the field threshold in Addendum 28), with no repeat of an earlier network. The scored pass is the 20th, flagged. The classes are stable from pass to pass (13 to 15 too high from pass 6 on), so the row is usable as a description, but it is not a self-consistent network.

| iteration | heads | channel cells | share changed | misfit (m²) | too high / at head / within fill / retreated | median p (m) |
|---|---|---|---|---|---|---|
| 0 (start: the Addendum 23 network) | – | 20,995 | – | 416.0 | – | – |
| 1 | 378 | 29,281 | 69.1% | 510.1 | 12 / 13 / 16 / 26 | -23 |
| 2 | 470 | 31,935 | 50.5% | 517.4 | 16 / 9 / 14 / 28 | -23 |
| 3 | 488 | 30,218 | 41.4% | 531.2 | 17 / 10 / 14 / 26 | -22 |
| 4 | 414 | 29,205 | 35.7% | 540.9 | 13 / 12 / 15 / 27 | -23 |
| 5 | 414 | 29,421 | 35.0% | 560.4 | 11 / 17 / 12 / 27 | -20 |
| 6 | 450 | 29,760 | 34.8% | 563.2 | 13 / 16 / 12 / 26 | -21 |
| 7 | 443 | 29,690 | 35.6% | 559.5 | 13 / 16 / 12 / 26 | -23 |
| 8 | 464 | 30,470 | 32.1% | 545.7 | 13 / 14 / 13 / 27 | -21 |
| 9 | 416 | 29,266 | 25.3% | 565.0 | 13 / 15 / 13 / 26 | -21 |
| 10 | 429 | 28,935 | 28.1% | 558.9 | 13 / 14 / 11 / 29 | -23 |
| 11 | 453 | 29,565 | 30.3% | 554.7 | 14 / 15 / 12 / 26 | -21 |
| 12 | 442 | 29,425 | 29.4% | 551.2 | 14 / 15 / 10 / 28 | -21 |
| 13 | 445 | 29,963 | 28.3% | 571.7 | 14 / 15 / 12 / 26 | -21 |
| 14 | 454 | 28,678 | 28.7% | 554.8 | 15 / 14 / 10 / 28 | -21 |
| 15 | 429 | 28,942 | 28.6% | 566.5 | 14 / 15 / 12 / 26 | -21 |
| 16 | 438 | 28,943 | 28.0% | 554.4 | 15 / 13 / 11 / 28 | -21 |
| 17 | 448 | 29,473 | 26.8% | 555.7 | 15 / 14 / 11 / 27 | -21 |
| 18 | 441 | 28,990 | 27.1% | 552.5 | 14 / 12 / 12 / 29 | -30 |
| 19 | 450 | 29,018 | 28.2% | 558.2 | 15 / 13 / 12 / 27 | -23 |
| 20 | 444 | 29,625 | 30.0% | 538.9 | 15 / 14 / 10 / 28 | -21 |

**Observation.** At C_self the linear split model is too high in 15 hollows against the real landscape's 30, and a median 33 m below it hollow by hollow (8 m below at the field threshold). The nonlinear one-pass model is too high in 27 against 30, with a median Δ of 0 m and 24 of 67 within 10 m. H-1 read at C_self (reported, not the reading) holds for neither.

## 6. The nonlinear solver pilot

**What was run.** The split model with nonlinear hillslopes (flux form, slope limit applied to the tangent), with U = 65 m/Myr, D = 0.0025 m²/yr and K = K₀ held, on three fixed channel networks: the lidar's (the control, 20,995 cells), the one the model finds on its own surface after one pass (22,427 cells) and the one the added variant of Addendum 28 finds after a second pass (24,635 cells). Only the critical slope S_c varies. On each network S_c steps down a ladder of ten values from 1.00 to the fitted 0.561321; each solve starts from the surface of the last solve that converged, and Newton is allowed 60 iterations (an argument; the default is unchanged). No self-consistent loop was run. A solve is "steady" under the Addendum 26 rule when it converges with at most 1 % of interior hillslope cells at the slope limit.

**The lidar's network (control).**

| S_c | start | Newton | iterations | mass-balance error | interior hillslope cells at the clip | misfit inside the M&D polygon (m²) | wall (s) |
|---|---|---|---|---|---|---|---|
| 1 | carried start | converged (tolerance) | 16 | -7.7e-15 | 0.03% | 920.6 | 1321 |
| 0.9 | S_c 1 | not converged (line_search_failed) | 10 | +1.7e-02 | 0.07% | 798.8 | 898 |
| 0.8 | S_c 1 | not converged (line_search_failed) | 17 | +3.1e-03 | 0.21% | 694.9 | 1491 |
| 0.75 | S_c 1 | converged (tolerance) | 14 | -5.0e-14 | 0.31% | 649.4 | 1124 |
| 0.7 | S_c 0.75 | converged (tolerance) | 8 | -5.0e-14 | 0.38% | 612.6 | 641 |
| 0.65 | S_c 0.7 | not converged (line_search_failed) | 10 | +3.0e-03 | 0.46% | 583.0 | 856 |
| 0.62 | S_c 0.7 | not converged (line_search_failed) | 24 | +2.8e-02 | 0.53% | 570.3 | 2124 |
| 0.6 | S_c 0.7 | not converged (line_search_failed) | 11 | +2.0e-02 | 0.63% | 562.4 | 930 |
| 0.58 | S_c 0.7 | converged (tolerance) | 12 | -2.9e-13 | 0.75% | 555.1 | 967 |
| 0.561321 | S_c 0.58 | converged (tolerance) | 7 | +8.1e-14 | 0.89% | 550.6 | 557 |

**The model's own first-pass network.**

| S_c | start | Newton | iterations | mass-balance error | interior hillslope cells at the clip | misfit inside the M&D polygon (m²) | wall (s) |
|---|---|---|---|---|---|---|---|
| 1 | carried start | converged (tolerance) | 24 | -9.1e-14 | 0.76% | 951.8 | 1785 |
| 0.9 | S_c 1 | not converged (line_search_failed) | 11 | +2.1e-02 | 1.07% | 844.3 | 884 |
| 0.8 | S_c 1 | not converged (line_search_failed) | 17 | +3.2e-03 | 1.69% | 750.6 | 1328 |
| 0.75 | S_c 1 | converged (tolerance) | 15 | +2.2e-13 | 2.16% | 708.0 | 1084 |
| 0.7 | S_c 0.75 | converged (tolerance) | 9 | -2.5e-13 | 2.72% | 672.3 | 645 |
| 0.65 | S_c 0.7 | converged (tolerance) | 9 | +6.8e-13 | 3.32% | 642.1 | 649 |
| 0.62 | S_c 0.65 | converged (tolerance) | 8 | +4.1e-13 | 3.70% | 627.1 | 576 |
| 0.6 | S_c 0.62 | converged (tolerance) | 8 | +6.1e-13 | 3.95% | 618.6 | 576 |
| 0.58 | S_c 0.6 | converged (tolerance) | 7 | +4.2e-13 | 4.26% | 611.3 | 504 |
| 0.561321 | S_c 0.58 | converged (tolerance) | 7 | +1.2e-12 | 4.57% | 605.5 | 502 |

**The second-pass network of the added variant.**

| S_c | start | Newton | iterations | mass-balance error | interior hillslope cells at the clip | misfit inside the M&D polygon (m²) | wall (s) |
|---|---|---|---|---|---|---|---|
| 1 | carried start | not converged (line_search_failed) | 32 | +4.2e-04 | 0.74% | 879.6 | 2441 |
| 0.9 | carried start | not converged (line_search_failed) | 25 | +1.7e-04 | 1.07% | 789.6 | 1869 |
| 0.8 | carried start | not converged (line_search_failed) | 34 | +2.3e-04 | 1.50% | 711.3 | 2490 |
| 0.75 | carried start | not converged (line_search_failed) | 46 | -1.9e-03 | 1.75% | 677.5 | 3479 |
| 0.7 | carried start | not converged (line_search_failed) | 20 | +7.7e-05 | 2.08% | 648.3 | 1414 |
| 0.65 | carried start | not converged (line_search_failed) | 24 | +1.1e-02 | 2.51% | 623.8 | 1712 |
| 0.62 | carried start | not converged (line_search_failed) | 52 | +3.0e-04 | 2.85% | 612.2 | 3658 |
| 0.6 | carried start | converged (tolerance) | 37 | -1.1e-12 | 3.12% | 605.7 | 2440 |
| 0.58 | S_c 0.6 | converged (tolerance) | 7 | +2.6e-12 | 3.44% | 600.3 | 457 |
| 0.561321 | S_c 0.58 | converged (tolerance) | 7 | +4.0e-12 | 3.76% | 596.4 | 458 |

**Cap check: the first-pass network from the Addendum 28 start, Newton allowed 60 iterations.**

| S_c | start | Newton | iterations | mass-balance error | interior hillslope cells at the clip | misfit inside the M&D polygon (m²) | wall (s) |
|---|---|---|---|---|---|---|---|
| 0.561321 | carried start | not converged (line_search_failed) | 26 | +4.6e-04 | 4.57% | 605.5 | 2056 |
| 0.572548 | carried start | converged (tolerance) | 25 | +4.6e-13 | 4.37% | 608.8 | 1904 |

**The lowest critical slope with a steady solution (S_c,1%).**

| network | solves converged | S_c,1% | share at the limit there | misfit there (m²) | the rung below |
|---|---|---|---|---|---|
| the lidar's network (control) | 5 of 10 | 0.561 | 0.89 % | 550.6 | none (0.561 is the lowest rung) |
| the model's own first-pass network | 8 of 10 | 1.00 | 0.76 % | 951.8 | 0.90 did not converge (1.07 % at the limit); the next converged rung, 0.75, has 2.16 % |
| the second-pass network of the added variant | 3 of 10 | none on the ladder | – | – | 1.00 did not converge (0.74 %); the three converged solves (0.60, 0.58, 0.561) have 3.12 to 3.76 % |

The control reproduces Addendum 26 (misfit 550.6 m², 0.89 % at the limit at 0.561). S_c,1% is not interpolated: on the first-pass network the 1 % line is crossed somewhere between 0.90 and 1.00 if the share of the non-converged 0.90 solve is taken at face value, and between 0.75 and 1.00 if only converged solves are.

**N-1, the Addendum 28 stop was a solver limit** (on the first-pass network a solve converges with at most 1 % of cells at the limit at some S_c of 0.62 or lower): **fails.** S_c,1% is 1.00 on the first-pass network and is not reached on the second-pass network.

**Observation.**
- **Convergence at the fitted critical slope can be reached.** Stepping down, the first-pass network converged at every rung from 0.75 to 0.561, in 7 to 15 iterations each. Addendum 28, starting at 0.561 from the carried surface, did not converge there. On the second-pass network, where Addendum 28 had no converged solve at all, 0.60 converged in 37 iterations and 0.58 and 0.561 in 7 each.
- **The share of cells at the limit does not depend on the route.** From the Addendum 28 start, the 0.5725 solve converges with 4.37 % at the limit, between the ladder's 4.26 % at 0.58 and 4.57 % at 0.561. At 0.561 the solve from that start does not converge, and its surface has 4.5701 % at the limit and a misfit of 605.54 m²; the ladder's converged solve has 4.5700 % and 605.55 m².
- **The share rises steadily as S_c falls** on all three networks (Figure 5). On the first-pass network it is 0.76 % at 1.00, 2.16 % at 0.75 and 4.57 % at 0.561; on the control it is under 1 % all the way down.
- **The 25-iteration cap of Addendum 28 was binding on the second-pass network, not on the first.** On the first-pass network at 0.561 from the Addendum 28 start, the solve stops at iteration 26 with a failed line search; at 0.5725 it converges in 25 iterations, as it did in Addendum 28. On the second-pass network the first converged solve needed 37.
- **No solve reached the 60-iteration cap.** All 15 solves that did not converge (5 on the control, 2 on the first-pass network, 7 on the second-pass network, 1 in the cap check) stopped when the line search failed, after 10 to 52 iterations, with mass-balance errors of 8 × 10⁻⁵ to 3 × 10⁻² (converged solves: 10⁻¹¹ or smaller). Which rungs fail is not orderly: the control fails at 0.90, 0.80, 0.65, 0.62 and 0.60 and converges at 0.58 and 0.561.
- **The cost in misfit.** On the first-pass network the misfit inside the M&D polygon is 951.8 m² at the one steady rung (1.00) and 605.5 m² at 0.561; the control is 550.6 m² at 0.561.

**Where the cells at the limit are.** Each cell of the table is "count; share of the cells at the limit on share of the interior hillslope area; **enrichment**" (the first share over the second; 1 means no preference).

| network | S_c | which | interior cells at the clip | upper hollow | lower fill | rest of the polygons' 20 m buffer | within 20 m of a channel, outside those | elsewhere | upper hollow + lower fill |
|---|---|---|---|---|---|---|---|---|---|
| the lidar's network (control) | 0.561321 | lowest converged | 27,563 (0.89%) | 345; 1.3% of the clipped on 6.8% of the area; **0.18** | 1,546; 5.6% of the clipped on 6.1% of the area; **0.92** | 3,418; 12.4% of the clipped on 16.4% of the area; **0.76** | 17,464; 63.4% of the clipped on 18.1% of the area; **3.49** | 4,790; 17.4% of the clipped on 52.5% of the area; **0.33** | 6.9% on 12.9%; **0.53** |
| the model's own first-pass network | 0.561321 | lowest converged | 140,696 (4.57%) | 6,433; 4.6% of the clipped on 6.8% of the area; **0.67** | 9,695; 6.9% of the clipped on 6.1% of the area; **1.13** | 11,421; 8.1% of the clipped on 16.4% of the area; **0.49** | 72,599; 51.6% of the clipped on 19.5% of the area; **2.65** | 40,548; 28.8% of the clipped on 51.2% of the area; **0.56** | 11.5% on 12.9%; **0.89** |
| the model's own first-pass network | 1 | S_c,1% | 23,413 (0.76%) | 550; 2.3% of the clipped on 6.8% of the area; **0.35** | 858; 3.7% of the clipped on 6.1% of the area; **0.60** | 439; 1.9% of the clipped on 16.4% of the area; **0.11** | 16,652; 71.1% of the clipped on 19.5% of the area; **3.65** | 4,914; 21.0% of the clipped on 51.2% of the area; **0.41** | 6.0% on 12.9%; **0.47** |
| the second-pass network of the added variant | 0.561321 | lowest converged | 115,366 (3.76%) | 2,786; 2.4% of the clipped on 6.8% of the area; **0.36** | 5,504; 4.8% of the clipped on 6.1% of the area; **0.78** | 2,488; 2.2% of the clipped on 16.5% of the area; **0.13** | 69,451; 60.2% of the clipped on 21.0% of the area; **2.87** | 35,137; 30.5% of the clipped on 49.7% of the area; **0.61** | 7.2% on 12.9%; **0.56** |

**Hollows that lost channel cells against the others.**

| network | S_c | hollows that lost channel cells | their share of the clipped cells | their share of the interior hillslope area | share of their cells clipped | other hollows | their share of the clipped cells | their share of the area | share of their cells clipped |
|---|---|---|---|---|---|---|---|---|---|
| the model's own first-pass network | 0.561321 | 26 | 5.6% | 5.9% | 4.4% | 41 | 5.8% | 7.0% | 3.8% |
| the model's own first-pass network | 1 (S_c,1%) | 26 | 2.3% | 5.9% | 0.3% | 41 | 3.7% | 7.0% | 0.4% |
| the second-pass network of the added variant | 0.561321 | 27 | 4.0% | 6.2% | 2.4% | 40 | 3.2% | 6.7% | 1.8% |

**N-2, the clipped cells sit in the hollows** (on the first-pass network at its lowest converged S_c, the enrichment in the upper hollow plus the lower fill is at least 2): **fails.** It is 0.89: the traced hollows hold 11.5 % of the cells at the limit on 12.9 % of the interior hillslope area.

**Observation.**
- On all three networks the cells at the limit are concentrated within 20 m of a channel cell (enrichment 2.65 to 3.49; on the first-pass network 52 % of them on a fifth of the area) and are under-represented in the upper hollows (0.18 to 0.67).
- On the first-pass network the 26 hollows that lost channel cells have 4.4 % of their cells at the limit, the other 41 hollows 3.8 %; on the second-pass network 2.4 % against 1.8 %. The whole interior is at 4.6 % and 3.8 %.
- The cells at the limit are not spread evenly. The two 300 m windows of Figure 6 are together under 6 % of the interior hillslope area and hold 72,624 of the first-pass network's 140,696 cells at the limit (52 %); 63 % of the first window's cells are at the limit. In both windows the cells form solid patches with rounded outer edges on both sides of channel cells that the first-pass network gained.

## 7. The viewer

`reports/v2/viewer/a29_ttv_hollows.html` (12.99 MB against the 14 MB cap, one file, no network access). Open it in a browser from the repository; nothing else is needed. It is the Addendum 28 viewer with these changes: the head lines and the flow version of the upper hollow are on at the start, the geometric version (outline) and the Addendum 28 strip are layers that start off; each model's channel starts carry the new classes, with a switch between the field threshold and the self-calibrated one for the real landscape and the two primary split models; the cells at the slope limit on the first-pass network at S_c 0.561 and the channel cells that network gained and lost are layers that start off; the head panel lists the three upper-hollow areas and p, d, u, the class and Δ for every model; the second AD rule is gone.

The build asserts that the barred file's name is absent from the page and that the two barred arrays are empty; all three hold. The built-in check reproduces Addendum 23's counts (86 / 18 / 68).

Tested in headless Chromium 120 in the Playwright container at 1400 × 900 and 400 × 800 (job 54599857, on the final build): the built-in check passes, 67 head lines load, the class counts in the page equal those of section 4 and section 5 at both thresholds, the threshold switch changes the panel, there are no console errors or warnings, no network requests and no image elements in the page. The clipboard button reports that the browser refused, which headless Chromium always does. Ten screenshots were written (`figures/a29/a29_viewer_*.png`); I looked at three: the wide view on head 28 with the new layers on, the wide view at the self-calibrated threshold, and the narrow view on head 28. No overlapping text.

Two things to know when reading it:
- The page has two "self" thresholds. The Addendum 24 head-finder controls (the threshold buttons above the counts) still use that addendum's 627 m². The model channel starts use this addendum's 453 m², and the panel says so in each row.
- The panel gives head 28's polygon as 22,358 m² (the outline's area); the tables here count 22,336 one-metre cells.

## 8. The planner's expectations

| expectation | result | held |
|---|---|---|
| The flow version is a median of at least 0.5 of each polygon | 0.52 (middle half 0.37 to 0.71) | yes |
| The two versions agree within a factor of 2 in most hollows | 53 of 67 | yes |
| Head 28's polygon partly drains past the head on flow lines the strip missed | the flow version is 4 % of the polygon against the strip's 3 %; the rest of the polygon does not drain to this head | no |
| With the flow version the too-high count rises by a few hollows for the real landscape, the two primary split models and the split model as fitted | 12 to 16, 5 to 7, 15 to 20, 14 to 19 | yes |
| The AD model stays at 67 | 66 (head 65's upper hollow is too short to hold a channel 10 m up) | no, by one hollow |
| H-1 holds for the AD model (robust); not for the two split models | as stated | yes |
| P-1: the AD model a median of about 100 m above the real landscape | +107 m | yes |
| P-1: the linear split model (K and D held) within about 10 m at the median | −8 m | yes |
| P-1: the nonlinear one-pass model about 0 | +1 m | yes |
| C_self is near Addendum 24's (about 600 to 700 m²) | 453 m² | no |
| C-1 holds and C-2 holds | both hold | yes |
| N-1: no confident expectation; a weak guess that the first-pass network reaches 1 % only above 0.7 | 1 % is reached only at 1.00; the next converged rung, 0.75, has 2.16 % | yes |
| N-2 holds | enrichment 0.89 against 2; the cells at the limit are near channels | no |

## 9. What the evidence supports and where it is weak

Observations are in the sections above; this section says how much weight each can bear.

1. **"Too high" separates the AD model from everything else, on the whole bowl and with both versions of it.** Observation: 66 or 67 of 67 at every spacing, tolerance and version of the upper hollow, against 16 for the real landscape. As in Addenda 27 and 28, this says the AD channel condition is met almost everywhere more than it says where a channel starts. It is the strongest result here.
2. **The split models are not too high, but that is a weak statement about where they start.** The linear model is too high less often than the real landscape because it retreats (36 of 67 retreated; a median 8 m below the real landscape, lower by more than 10 m in 32 hollows). The nonlinear one-pass model matches the real landscape in the median (+1 m) and in the too-high count (20 against 16) but is within 10 m of it in only 18 hollows. Neither linear self-consistent network settled, and the nonlinear one is a single pass, not a self-consistent network.
3. **Δ mixes two lengths** (a flow length above the head line, a path distance below it) whenever one start is above the line and the other is not: 50 of 67 hollows for the AD model. Its +107 m is a size, not a measurement.
4. **The upper hollow depends on the tracing.** In 14 of 67 hollows the flow version is under half of the geometric one because part of the outline lies on ground that drains out through its side (Figure 7). The outlines were traced on a scan registered to 9.5 m RMS. The two versions give the same too-high counts at 10 m, so the reading does not depend on the choice; the areas do.
5. **The self-calibrated threshold removes the median offset and nothing else.** Observation: the median goes to 0 m, the spread widens from 49 to 57 m, the too-high count doubles (16 to 30) and the rule finds 312 heads instead of 131. Interpretation: one threshold on area × slope² cannot place single heads; lowering it trades retreat for "too high". The value itself (453 m²) rests on 63 heads and on a choice of statistic: the same heads give 627 m² with Addendum 24's five-block maximum.
6. **The Addendum 28 stop was partly a solver limit and partly not.** Observation: Newton convergence on the model's own networks at the fitted critical slope is reachable by stepping down (first-pass network) or by allowing more iterations (second-pass network), so the non-convergence of Addendum 28 was a solver limit. The share of cells at the slope limit is not: it is the same from two different starts and from a converged and a non-converged solve (4.57 %), and it rises steadily as the critical slope falls. Interpretation: on its own first-pass network, with D, K and U held, the model has a solution at 0.561, and that solution has about five times the control's share of cells at the limit. Under the 1 % rule there is no steady solution near the fitted value on either of the model's own networks.
7. **Weak points of the pilot.** (a) Half of the control's solves fail on the line search, at rungs that are easier than ones that converge, so a failed solve here says little about whether a solution exists. (b) S_c,1% for the first-pass network rests on one converged rung (1.00); the 1 % crossing is bracketed only as 0.75 to 1.00 by converged solves. (c) The second-pass network has no converged solve above 0.60, so its curve above that is drawn from non-converged surfaces. (d) One ladder, one start per network, D and K not re-fitted on the new networks.
8. **Where the cells at the limit are is observed; why is not.** Observation: they are near channels on every network, not in the hollows; the hollows that lost channel cells are not different from the others (4.4 % against 3.8 %), which does not support the speculation in the Addendum 28 report (section 8, item 5) that hillslopes steepen to the limit where the network retreats. Half of them are in two 300 m windows, in solid patches beside gained channel cells. Speculation, not tested: where the first-pass network gains a channel, the model's channel bed is far below the surrounding ground (the carried start moved channel cells by up to 74 m), and the hillslope beside it can only stand at the slope limit. No measurement here ties the patches to the depth of the gained channels, and the two windows were chosen because they hold the most such cells.

## 10. Decisions needed

1. **Whether to pursue a self-consistent nonlinear model, and under which "steady" rule.** With the 1 % rule there is no steady solution near the fitted critical slope on the model's own networks; the one steady rung on the first-pass network (1.00) has a misfit of 952 m². With a looser rule (5 % would admit every converged solve here) a loop could now be run, since stepping down gives convergence. Before either, I recommend one cheap check, not run: measure how the cells at the limit on the first-pass network relate to the gained channel cells (distance to them, and how far the model's bed lies below the lidar there). If half the cells come from a few deeply cut gained channels, the 4.6 % is a statement about those channels, not about the hillslopes at large, and the rule could be read with that in mind. Minutes of compute, no solve.
2. **Which threshold the head rule uses from here.** The field threshold (876 m²) stays primary as directed. The self-calibrated one centres the median and doubles "too high". Confirm that it remains a sensitivity only.
3. **The definition of the self-calibrated threshold.** 453 m² (the rule's own statistic at the head cell's block, 63 heads) against Addendum 24's 627 m² (largest of five blocks, 64 picks). The viewer now carries both, each where it was defined. Say if one should replace the other.
4. **The flow version stays the primary upper hollow?** The two versions give the same too-high counts; they differ in area in 14 hollows, and at head 28 the geometric version is plainly wrong. I recommend keeping the flow version and listing the 14.
5. **The linear self-consistent model.** It does not settle at either threshold (12 to 19 % of cells changing per pass at the field threshold, 25 to 36 % at the self-calibrated one). Its 20th pass is scored and flagged in both. Say whether that is an acceptable row for the paper or whether the model should be reported as "no self-consistent network".
6. **Figure and label fixes after renders** (appendix B) changed presentation only. No reading or rule was changed after a result was seen. The report was assembled by a second session from the first session's draft, code and results (appendix F, items 21 to 24).

## 11. Appendices

### A. Rules and verdicts

Every rule was fixed in `a29_common.py` before any result.

| reading | rule | value | verdict |
|---|---|---|---|
| H-1, AD model | too-high share at least 0.3 above the real landscape's (16 of 67, 0.24); robust if also with the geometric version and at 5 and 15 m | 66 of 67 (+0.75) | **holds, robust** |
| H-1, linear split model, self-consistent, K and D held | same | 7 of 67 (−0.13) | **does not hold** |
| H-1, nonlinear split model, one pass | same | 20 of 67 (+0.06) | **does not hold** |
| P-1 | descriptive: median Δ and count within 10 m | AD +107 m, 0; linear split −8 m, 30; nonlinear one-pass +1 m, 18 | no pass mark |
| C-1 | at C_self the real landscape's median p within ±10 m | 0 m | **holds** |
| C-2 | at C_self the middle half of the real landscape's p spans at least 30 m | 57 m | **holds** |
| N-1 | on the first-pass network a converged solve with at most 1 % of interior hillslope cells at the limit at some S_c ≤ 0.62 | lowest such S_c 1.00 (0.76 %); at 0.62, 3.70 %; second-pass network: none on the ladder; control 0.561 | **fails** |
| N-2 | on the first-pass network at its lowest converged S_c (0.561), enrichment in the upper hollow plus the lower fill at least 2 | 0.89 | **fails** (descriptive) |

### B. Figures

Every figure was rendered and looked at, the final versions included. Fixed after the first render: in Figures 1 and 7 the dashed outline of the geometric version was hidden under the polygon outline (it is now drawn on top, alternating with it); Figure 1's first window did not show all of hollow 28 (it is now sized to the polygon); Figure 7's panel titles ran into the panels above; "roads" was in two legends whether or not a road was in view (it is now listed only when one is). Figures 5 and 6 were first rendered when the pilot finished and were fixed once after I looked at them: in Figure 5 the legend lay over the first lines of the caption and said the open markers were solves that "did not converge in 60 iterations" (none reached 60; the label and the "How to read" text now say so); in Figure 6 the bar-chart legend covered the tallest bar. Figures 1 to 4 and 7 were looked at by the session that made them, before the pilot finished; the session that assembled this report looked at Figures 5 and 6 (both versions) and did not look again at the other five.

- **Figure 1. Does the new upper hollow capture the bowl above each head?** `figures/a29/fig1_upper_hollow.png` (1.00 MB)
  - How to read: Three windows of the 1 m lidar hillshade (light from the upper left), north up: one of 341 m holding all of hollow 28 and two of 300 m centred on heads where the new measure gained most over the Addendum 28 strip. Brown outlines are the traced colluvial hollows; orange triangles the mapped heads; the magenta bar through each head is the head line, drawn across the valley. Yellow is the new upper hollow (flow version): the part of the polygon whose water crosses the head line before leaving the polygon. Red, drawn on top of it, is the Addendum 28 strip. The dashed blue outline is the geometric version: everything in the polygon on the upslope side of the head line (where it runs along the brown outline the two alternate). The light-blue line is the downslope path and the black cross the toe. Dark grey lines are roads. Right: one dot per hollow, the share of its polygon in the new upper hollow against the share in the strip; the three circled dots are the hollows of the windows. Both axes are linear.
  - What it shows: head 28: strip 759 m² (3% of the polygon), flow version 832 m² (4%), geometric version 21,791 m² (98%); head 41: strip 98 m² (2% of the polygon), flow version 5,854 m² (96%), geometric version 5,865 m² (96%); head 10: strip 502 m² (6% of the polygon), flow version 7,306 m² (84%), geometric version 7,500 m² (86%). Over the 67 hollows the strip is a median 29% of the polygon (middle half 13% to 48%), the flow version 52% (37% to 71%) and the geometric version 75% (55% to 89%). The flow version is larger than the strip in 57 of 67 hollows and under 10 % of the polygon in 3 (the strip: 16).
- **Figure 2 (the main figure). How often does each model start its channels too high?** `figures/a29/fig2_too_high.png` (0.29 MB)
  - How to read: One bar per model, the 67 hollows split by where the model's channel starts. The orange part with the black outline, on the left, is the reading: hollows where a connected channel runs more than 10 m above the head line, up into the hollow that the field map shows as unchanneled. The paler parts are descriptive only: green, at the mapped head; purple, within the colluvial fill; grey, retreated below the toe. The top bar is the real landscape read through the same rule; the dashed line is its too-high share plus 0.3, the margin of reading H-1. Fewer hollows too high is better. The three bars below it are the models the reading is written for; below the dotted line are reference and sensitivity rows. Right: the number of hollows too high when the geometric version of the upper hollow is used (orange bar) against the flow version (black tick). Axes are linear.
  - What it shows: Real landscape through the same rule: 16 too high (16 with the geometric version; 12 with the Addendum 28 strip), 10 at the head, 19 within the fill, 22 retreated; AD model: 66 too high (66 with the geometric version; 67 with the Addendum 28 strip), 1 at the head, 0 within the fill, 0 retreated; Linear split model, self-consistent, K and D held: 7 too high (7 with the geometric version; 5 with the Addendum 28 strip), 4 at the head, 20 within the fill, 36 retreated; Nonlinear split model, one pass: 20 too high (20 with the geometric version; 15 with the Addendum 28 strip), 12 at the head, 16 within the fill, 19 retreated; Linear split model, self-consistent, K and D re-fitted: 1 too high (1 with the geometric version; 1 with the Addendum 28 strip), 1 at the head, 12 within the fill, 53 retreated; Split model as fitted (the lidar's network): 19 too high (19 with the geometric version; 14 with the Addendum 28 strip), 10 at the head, 19 within the fill, 19 retreated; AD model at 2 m: 67 too high (67 with the geometric version; 67 with the Addendum 28 strip), 0 at the head, 0 within the fill, 0 retreated; AD model at 4 m: 67 too high (67 with the geometric version; 67 with the Addendum 28 strip), 0 at the head, 0 within the fill, 0 retreated; AD model at 8 m: 67 too high (67 with the geometric version; 67 with the Addendum 28 strip), 0 at the head, 0 within the fill, 0 retreated. Reading H-1 (too-high share at least 0.3 above the real landscape's 0.24): AD model holds (robust); Linear split model, self-consistent, K and D held does not hold; Nonlinear split model, one pass does not hold.
- **Figure 3. Where does each model start relative to the real landscape in the same hollow?** `figures/a29/fig3_delta_vs_real_landscape.png` (0.28 MB)
  - How to read: One row per model, one dot per hollow: how far the model's channel start is from the start that the same rule finds on the real lidar in the same hollow, so that the rule's own error cancels. Positive (right) means the model starts higher up the hollow. The thick bar under each row of dots is the middle half and the black tick the median; the green band is within 10 m. Grey dots use the field threshold on both surfaces; magenta dots (two models) use the self-calibrated threshold on both. The axis is linear; values beyond ±300 m are drawn at its edge. A start is measured as a flow length above the head line when the channel reaches up into the hollow and as a distance down the path otherwise, so Δ mixes the two where one start is above the line and the other below.
  - What it shows: At the field threshold: AD model: median +107 m (middle half +83 to +138), 0 of 67 within 10 m, 67 higher, 0 lower; Linear split model, self-consistent, K and D held: median -8 m (middle half -59 to +0), 30 of 67 within 10 m, 5 higher, 32 lower; Nonlinear split model, one pass: median +1 m (middle half -16 to +35), 18 of 67 within 10 m, 31 higher, 18 lower; Linear split model, self-consistent, K and D re-fitted: median -78 m (middle half -137 to -8), 14 of 67 within 10 m, 3 higher, 50 lower; Split model as fitted (the lidar's network): median +0 m (middle half +0 to +0), 59 of 67 within 10 m, 8 higher, 0 lower; AD model at 2 m: median +81 m (middle half +58 to +112), 1 of 67 within 10 m, 64 higher, 2 lower; AD model at 4 m: median +97 m (middle half +77 to +131), 0 of 67 within 10 m, 66 higher, 1 lower; AD model at 8 m: median +108 m (middle half +85 to +137), 0 of 67 within 10 m, 67 higher, 0 lower. At the self-calibrated threshold: Linear split model, self-consistent, K and D held: median -33 m (-64 to -1), 12 of 67 within 10 m; Nonlinear split model, one pass: median +0 m (-33 to +2), 24 of 67 within 10 m. Hollows where either has no channel within 300 m are left out (the counts say how many remain).
- **Figure 4. What does the self-calibrated threshold change?** `figures/a29/fig4_self_calibrated_threshold.png` (0.23 MB)
  - How to read: Left: for each of the 67 hollows, where the head rule starts the channel on the real lidar, in metres from the mapped head (positive is above it), once with the field threshold (grey, top) and once with the threshold calibrated by the rule's own procedure (magenta, bottom). The thick bar is the middle half, the black tick the median; a rule without bias has its median on the orange line. Right: the four classes for the real landscape and the two split models at each threshold. Axes are linear; positions beyond the plotted range are drawn at its edge.
  - What it shows: Real landscape at the field threshold (876 m²): median -23 m, middle half -49 to +0 m. At the self-calibrated threshold (453 m²): median +0 m, middle half -16 to +42 m (a span of 57 m). Reading C-1 (median within 10 m of the head) holds; reading C-2 (the middle half still spans at least 30 m) holds. Classes as too high / at the head / within the fill / retreated: Real landscape through the same rule at the field threshold: 16 / 10 / 19 / 22; Real landscape through the same rule at the self-calibrated threshold: 30 / 15 / 13 / 9; Linear split model, self-consistent, K and D held at the field threshold: 7 / 4 / 20 / 36; Linear split model, self-consistent, K and D held at the self-calibrated threshold: 15 / 14 / 10 / 28; Nonlinear split model, one pass at the field threshold: 20 / 12 / 16 / 19; Nonlinear split model, one pass at the self-calibrated threshold: 27 / 9 / 17 / 14.
- **Figure 5. Is there a steady nonlinear solution on the model's own network?** `figures/a29/fig5_nonlinear_pilot.png` (0.34 MB)
  - How to read: Each point is one solve of the split model with nonlinear hillslopes on a fixed channel network, stepping the critical slope down from 1.00 (right) to the fitted 0.561 (left), each solve started from the last one that converged (open markers are solves that did not converge; none of them reached the 60-iteration limit, each stopped when its line search failed). Green: the lidar's network (the control); orange: the network the model finds on its own surface after one pass; purple: the network after a second pass. Left: the share of interior hillslope cells held at the slope limit; a steady solution needs a converged solve (filled marker) at or under the dashed 1 % line. Right: the misfit to the lidar. Both axes are linear.
  - What it shows: the lidar's network (control): 5 of 10 solves converged; cells at the slope limit 0.03% at 1, 0.07% at 0.9 (not converged), 0.21% at 0.8 (not converged), 0.31% at 0.75, 0.38% at 0.7, 0.46% at 0.65 (not converged), 0.53% at 0.62 (not converged), 0.63% at 0.6 (not converged), 0.75% at 0.58, 0.89% at 0.561; lowest critical slope with a converged solve and at most 1 % at the limit: 0.561; misfit 551 to 921 m². the model's own first-pass network: 8 of 10 solves converged; cells at the slope limit 0.76% at 1, 1.07% at 0.9 (not converged), 1.69% at 0.8 (not converged), 2.16% at 0.75, 2.72% at 0.7, 3.32% at 0.65, 3.70% at 0.62, 3.95% at 0.6, 4.26% at 0.58, 4.57% at 0.561; lowest critical slope with a converged solve and at most 1 % at the limit: 1; misfit 606 to 952 m². the second-pass network of the added variant: 3 of 10 solves converged; cells at the slope limit 0.74% at 1 (not converged), 1.07% at 0.9 (not converged), 1.50% at 0.8 (not converged), 1.75% at 0.75 (not converged), 2.08% at 0.7 (not converged), 2.51% at 0.65 (not converged), 2.85% at 0.62 (not converged), 3.12% at 0.6, 3.44% at 0.58, 3.76% at 0.561; lowest critical slope with a converged solve and at most 1 % at the limit: none on the ladder; misfit 596 to 880 m². cap check on the first-pass network from the Addendum 28 start (squares): S_c 0.5613 did not converge in 26 iterations, 4.57% at the limit, misfit 606 m²; S_c 0.5725 converged in 25 iterations, 4.37% at the limit, misfit 609 m².
- **Figure 6. Where are the cells at the slope limit?** `figures/a29/fig6_clipped_cells.png` (0.57 MB)
  - How to read: Left and middle: the two 300 m windows of the 1 m hillshade (light from the upper left, north up) that hold the most cells at the slope limit, for the nonlinear split model solved on its own first-pass network at the lowest critical slope that converged. Red cells are interior hillslope cells at the slope limit. Brown outlines are the traced colluvial hollows, yellow their upper hollows, orange triangles the mapped heads. Channel cells: dark blue on both the lidar's and the model's network, cyan only on the model's (gained), white only on the lidar's (lost). Right: for each network, how strongly the cells at the limit prefer each kind of ground; a bar at the dashed line (1) means no preference, above it the cells are concentrated there. Axes are linear.
  - What it shows: The windows hold 56,714 and 15,910 of the 140,696 cells at the limit on the first-pass network at S_c 0.561. Enrichment by class: the lidar's network (control) (S_c 0.561, 27,563 cells at the limit): upper hollow 0.18, lower fill 0.92, within 20 m of a traced polygon 0.76, within 20 m of a channel 3.49, elsewhere 0.33; the model's own first-pass network (S_c 0.561, 140,696 cells at the limit): upper hollow 0.67, lower fill 1.13, within 20 m of a traced polygon 0.49, within 20 m of a channel 2.65, elsewhere 0.56; the second-pass network of the added variant (S_c 0.561, 115,366 cells at the limit): upper hollow 0.36, lower fill 0.78, within 20 m of a traced polygon 0.13, within 20 m of a channel 2.87, elsewhere 0.61. Upper hollow and lower fill together on the first-pass network: 0.89 (11.5% of the cells at the limit on 12.9% of the area). On the first-pass network, hollows that lost channel cells (26 of 67) hold 5.6% of the cells at the limit on 5.9% of the interior hillslope area; the other hollows 5.8% on 7.0%.
- **Figure 7. Why does the flow version miss part of the bowl in the listed hollows?** `figures/a29/fig7_listed_hollows.png` (2.04 MB)
  - How to read: One panel per listed hollow (flow version under half or over twice the geometric version, or under 10 % of the polygon), on the 1 m lidar hillshade (light from the upper left, north up) with 5 m contours; each window is sized to its polygon. Brown outline: the traced hollow. Magenta bar: the head line. Yellow: the upper hollow, flow version. Dashed blue outline: the geometric version (it alternates with the brown where the two coincide). Cyan: polygon cells whose water does cross the head line, but only after the flow path has left the polygon, so that they are not counted. Polygon ground with no tint drains somewhere else. Light-blue line: the downslope path from the head. Dark grey: roads.
  - What it shows: head 9: flow version 33% of the polygon, geometric 82%, 0% reaches the line after leaving; head 11: flow version 15% of the polygon, geometric 84%, 0% reaches the line after leaving; head 14: flow version 19% of the polygon, geometric 93%, 0% reaches the line after leaving; head 23: flow version 44% of the polygon, geometric 98%, 35% reaches the line after leaving; head 24: flow version 34% of the polygon, geometric 74%, 0% reaches the line after leaving; head 27: flow version 42% of the polygon, geometric 93%, 7% reaches the line after leaving; head 28: flow version 4% of the polygon, geometric 98%, 0% reaches the line after leaving; head 30: flow version 38% of the polygon, geometric 94%, 0% reaches the line after leaving; head 31: flow version 45% of the polygon, geometric 96%, 51% reaches the line after leaving; head 42: flow version 5% of the polygon, geometric 99%, 0% reaches the line after leaving; head 53: flow version 15% of the polygon, geometric 99%, 3% reaches the line after leaving; head 56: flow version 13% of the polygon, geometric 88%, 0% reaches the line after leaving; head 63: flow version 27% of the polygon, geometric 76%, 0% reaches the line after leaving; head 65: flow version 1% of the polygon, geometric 99%, 0% reaches the line after leaving.

The Addendum 28 Figure 5 (`figures/a28/fig5_selfconsistent.png`) was regenerated with a caption that describes only what it contains; no Addendum 28 number changed (appendix F, item 20).

### C. Per-hollow table

Areas in m² (1 m cells); T (toe distance) and the upslope extent (to the head line, flow version) in metres. Each model cell is "p in metres (class, Δ against the real landscape at the same threshold)"; classes 1 too high, 2 at the mapped head, 3 within the fill, 4 retreated. Column codes: OBS the real landscape through the rule; AD1 the AD model at 1 m; SCF the linear split model, self-consistent, K and D held; NL1 the nonlinear split model, one pass; SC the linear split model, self-consistent, K and D re-fitted; PF_C the split model as fitted; AD1_dx2, 4, 8 the AD model at 2, 4 and 8 m; "@C_self" at the self-calibrated threshold.

| head | polygon | strip | U_L | U_G | T | extent | OBS | AD1 | SCF | NL1 | SC | PF_C | AD1_dx2 | AD1_dx4 | AD1_dx8 | OBS @C_self | SCF @C_self | NL1 @C_self |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 11,462 | 2,989 | 4,459 | 5,982 | 125 | 126 | -11 (3) | +125 (1, Δ +136) | -11 (3, Δ +0) | +22 (1, Δ +33) | -186 (4, Δ -175) | -11 (3, Δ +0) | +92 (1, Δ +103) | +107 (1, Δ +117) | +126 (1, Δ +137) | +22 (1) | -11 (3, Δ -33) | -11 (3, Δ -33) |
| 2 | 12,659 | 6,330 | 7,251 | 7,268 | 126 | 152 | +28 (1) | +151 (1, Δ +124) | +28 (1, Δ +0) | +42 (1, Δ +14) | -30 (3, Δ -58) | +28 (1, Δ +0) | +37 (1, Δ +9) | +93 (1, Δ +65) | +124 (1, Δ +96) | +64 (1) | +42 (1, Δ -22) | +86 (1, Δ +22) |
| 3 | 7,830 | 4,725 | 5,604 | 5,670 | 66 | 125 | -5 (2) | +125 (1, Δ +130) | -5 (2, Δ +0) | +19 (1, Δ +24) | -270 (4, Δ -265) | -5 (2, Δ +0) | +94 (1, Δ +99) | +83 (1, Δ +88) | +125 (1, Δ +130) | +30 (1) | -10 (2, Δ -40) | +49 (1, Δ +19) |
| 4 | 5,786 | 363 | 1,745 | 2,484 | 63 | 79 | -81 (4) | +58 (1, Δ +139) | -144 (4, Δ -63) | -81 (4, Δ +0) | -240 (4, Δ -159) | -81 (4, Δ +0) | +74 (1, Δ +155) | +75 (1, Δ +156) | +79 (1, Δ +160) | -16 (3) | -81 (4, Δ -65) | -81 (4, Δ -65) |
| 5 | 3,053 | 1,448 | 1,492 | 1,757 | 44 | 76 | -33 (3) | +76 (1, Δ +108) | -77 (4, Δ -45) | -77 (4, Δ -45) | -77 (4, Δ -45) | -33 (3, Δ +0) | +38 (1, Δ +71) | +76 (1, Δ +108) | +76 (1, Δ +108) | -5 (2) | -77 (4, Δ -73) | -33 (3, Δ -28) |
| 6 | 11,144 | 5,059 | 4,893 | 4,901 | 137 | 150 | +0 (2) | +150 (1, Δ +150) | +0 (2, Δ +0) | +45 (1, Δ +45) | -115 (3, Δ -115) | +14 (1, Δ +14) | +52 (1, Δ +52) | +52 (1, Δ +52) | +150 (1, Δ +150) | +47 (1) | +14 (1, Δ -33) | +45 (1, Δ -2) |
| 7 | 3,551 | 1,590 | 2,826 | 2,837 | 33 | 104 | -23 (3) | +104 (1, Δ +126) | -133 (4, Δ -110) | -133 (4, Δ -110) | -133 (4, Δ -110) | -23 (3, Δ +0) | +31 (1, Δ +53) | +104 (1, Δ +126) | +104 (1, Δ +126) | -4 (2) | -133 (4, Δ -129) | -4 (2, Δ +0) |
| 8 | 8,365 | 1,160 | 5,267 | 6,442 | 65 | 172 | -46 (3) | +171 (1, Δ +217) | -35 (3, Δ +11) | -7 (2, Δ +39) | -143 (4, Δ -97) | -28 (3, Δ +18) | +54 (1, Δ +99) | +172 (1, Δ +218) | +172 (1, Δ +218) | -13 (3) | -21 (3, Δ -8) | +12 (1, Δ +26) |
| 9 | 3,864 | 1,198 | 1,265 | 3,173 | 19 | 91 | -20 (3) | +50 (1, Δ +70) | -20 (3, Δ +0) | -20 (3, Δ +0) | -20 (3, Δ +0) | -20 (3, Δ +0) | +63 (1, Δ +83) | +25 (1, Δ +45) | +91 (1, Δ +111) | -20 (3) | -20 (3, Δ +0) | -20 (3, Δ +0) |
| 10 | 8,698 | 502 | 7,306 | 7,500 | 34 | 160 | +66 (1) | +159 (1, Δ +93) | +63 (1, Δ -3) | +78 (1, Δ +12) | -13 (3, Δ -79) | +78 (1, Δ +12) | +79 (1, Δ +13) | +160 (1, Δ +94) | +160 (1, Δ +94) | +91 (1) | +78 (1, Δ -14) | +110 (1, Δ +19) |
| 11 | 4,484 | 675 | 691 | 3,769 | 14 | 64 | -13 (3) | +43 (1, Δ +56) | -13 (3, Δ +0) | -13 (3, Δ +0) | -139 (4, Δ -127) | -13 (3, Δ +0) | +44 (1, Δ +57) | +41 (1, Δ +54) | +64 (1, Δ +77) | -13 (3) | -13 (3, Δ +0) | -13 (3, Δ +0) |
| 12 | 3,022 | 1,049 | 1,920 | 1,926 | 36 | 58 | -9 (2) | +58 (1, Δ +67) | -9 (2, Δ +0) | +22 (1, Δ +31) | -137 (4, Δ -128) | +22 (1, Δ +31) | +50 (1, Δ +59) | +55 (1, Δ +64) | +58 (1, Δ +67) | +22 (1) | +20 (1, Δ -1) | +22 (1, Δ +1) |
| 13 | 5,068 | 1,729 | 2,147 | 2,550 | 54 | 66 | -36 (3) | +66 (1, Δ +102) | -36 (3, Δ +0) | -32 (3, Δ +4) | -47 (3, Δ -11) | -36 (3, Δ +0) | +25 (1, Δ +61) | +60 (1, Δ +96) | +66 (1, Δ +102) | -10 (2) | -32 (3, Δ -22) | +0 (2, Δ +10) |
| 14 | 2,556 | 409 | 478 | 2,387 | 6 | 70 | -154 (4) | +26 (1, Δ +180) | -154 (4, Δ +0) | +0 (2, Δ +154) | -154 (4, Δ +0) | -154 (4, Δ +0) | +34 (1, Δ +188) | +70 (1, Δ +224) | +34 (1, Δ +188) | -125 (4) | -154 (4, Δ -29) | -154 (4, Δ -29) |
| 15 | 5,305 | 4,452 | 4,714 | 5,275 | 5 | 206 | +140 (1) | +205 (1, Δ +65) | -54 (4, Δ -194) | +26 (1, Δ -114) | -271 (4, Δ -410) | +140 (1, Δ +0) | +26 (1, Δ -113) | +47 (1, Δ -93) | +206 (1, Δ +66) | +140 (1) | -54 (4, Δ -194) | +140 (1, Δ +0) |
| 16 | 805 | 341 | 418 | 731 | 0 | 46 | -62 (4) | +46 (1, Δ +108) | -107 (4, Δ -45) | -107 (4, Δ -45) | -296 (4, Δ -234) | -62 (4, Δ +0) | +26 (1, Δ +88) | +46 (1, Δ +108) | +46 (1, Δ +108) | +0 (2) | -107 (4, Δ -107) | -71 (4, Δ -71) |
| 17 | 10,966 | 10,684 | 10,670 | 10,791 | 0 | 180 | +43 (1) | +180 (1, Δ +136) | +45 (1, Δ +2) | +102 (1, Δ +59) | +30 (1, Δ -14) | +43 (1, Δ +0) | +65 (1, Δ +21) | +180 (1, Δ +136) | +180 (1, Δ +136) | +61 (1) | +110 (1, Δ +49) | +135 (1, Δ +73) |
| 18 | 7,007 | 5,768 | 5,944 | 6,044 | 20 | 114 | +23 (1) | +114 (1, Δ +90) | +27 (1, Δ +4) | +47 (1, Δ +24) | -90 (4, Δ -113) | +23 (1, Δ +0) | +112 (1, Δ +89) | +114 (1, Δ +90) | +114 (1, Δ +90) | +48 (1) | +13 (1, Δ -35) | +69 (1, Δ +21) |
| 19 | 6,009 | 5,466 | 5,388 | 5,546 | 17 | 152 | +44 (1) | +151 (1, Δ +107) | +23 (1, Δ -20) | +45 (1, Δ +1) | -14 (3, Δ -58) | +44 (1, Δ +0) | +70 (1, Δ +26) | +149 (1, Δ +106) | +152 (1, Δ +108) | +65 (1) | +42 (1, Δ -23) | +51 (1, Δ -14) |
| 20 | 5,140 | 1,863 | 3,362 | 3,439 | 49 | 80 | -33 (3) | +80 (1, Δ +113) | -100 (4, Δ -67) | -18 (3, Δ +15) | -100 (4, Δ -67) | -33 (3, Δ +0) | +55 (1, Δ +89) | +80 (1, Δ +113) | +80 (1, Δ +113) | +0 (2) | -63 (4, Δ -63) | -7 (2, Δ -7) |
| 21 | 8,668 | 5,118 | 6,419 | 6,421 | 65 | 141 | +0 (2) | +138 (1, Δ +138) | +27 (1, Δ +27) | +55 (1, Δ +55) | -129 (4, Δ -129) | +0 (2, Δ +0) | +64 (1, Δ +64) | +141 (1, Δ +141) | +141 (1, Δ +141) | +17 (1) | +31 (1, Δ +14) | +75 (1, Δ +57) |
| 22 | 4,798 | 224 | 2,740 | 2,792 | 54 | 70 | +22 (1) | +70 (1, Δ +48) | -75 (4, Δ -97) | +37 (1, Δ +15) | -130 (4, Δ -152) | +22 (1, Δ +0) | +67 (1, Δ +45) | +70 (1, Δ +48) | +70 (1, Δ +48) | +35 (1) | +23 (1, Δ -12) | +60 (1, Δ +25) |
| 23 | 721 | 329 | 318 | 710 | 0 | 68 | +34 (1) | +68 (1, Δ +34) | -96 (4, Δ -130) | -96 (4, Δ -130) | -96 (4, Δ -130) | +34 (1, Δ +0) | +68 (1, Δ +34) | +68 (1, Δ +34) | +68 (1, Δ +34) | -4 (2) | -96 (4, Δ -92) | -96 (4, Δ -92) |
| 24 | 1,916 | 406 | 648 | 1,411 | 16 | 40 | -38 (4) | +40 (1, Δ +78) | -60 (4, Δ -21) | -60 (4, Δ -21) | -60 (4, Δ -21) | -38 (4, Δ +0) | +40 (1, Δ +78) | +40 (1, Δ +78) | +40 (1, Δ +78) | -38 (4) | -60 (4, Δ -21) | -38 (4, Δ +0) |
| 25 | 4,126 | 598 | 2,033 | 2,370 | 56 | 77 | -27 (3) | +68 (1, Δ +95) | -82 (4, Δ -55) | -27 (3, Δ +0) | -82 (4, Δ -55) | -27 (3, Δ +0) | +31 (1, Δ +58) | +49 (1, Δ +76) | +69 (1, Δ +96) | -21 (3) | -82 (4, Δ -60) | -21 (3, Δ +0) |
| 26 | 1,700 | 285 | 579 | 777 | 25 | 32 | -108 (4) | +32 (1, Δ +140) | -108 (4, Δ +0) | -108 (4, Δ +0) | -108 (4, Δ +0) | -108 (4, Δ +0) | +32 (1, Δ +140) | +32 (1, Δ +140) | +32 (1, Δ +140) | -72 (4) | -108 (4, Δ -36) | -108 (4, Δ -36) |
| 27 | 2,373 | 133 | 991 | 2,203 | 4 | 79 | -36 (4) | +79 (1, Δ +116) | -178 (4, Δ -142) | -36 (4, Δ +0) | -178 (4, Δ -142) | -36 (4, Δ +0) | +75 (1, Δ +112) | +79 (1, Δ +116) | +79 (1, Δ +116) | +14 (1) | -49 (4, Δ -63) | -36 (4, Δ -50) |
| 28 | 22,336 | 759 | 832 | 21,791 | 26 | 86 | -55 (4) | +85 (1, Δ +140) | -55 (4, Δ +0) | -55 (4, Δ +0) | -55 (4, Δ +0) | -55 (4, Δ +0) | +18 (1, Δ +73) | +42 (1, Δ +97) | +53 (1, Δ +108) | -55 (4) | -55 (4, Δ +0) | -55 (4, Δ +0) |
| 29 | 3,819 | 648 | 931 | 931 | 67 | 30 | -32 (3) | +27 (1, Δ +59) | -272 (4, Δ -240) | -196 (4, Δ -164) | -272 (4, Δ -240) | -32 (3, Δ +0) | +26 (1, Δ +58) | +29 (1, Δ +61) | +30 (1, Δ +62) | -8 (2) | -196 (4, Δ -188) | -32 (3, Δ -24) |
| 30 | 904 | 180 | 342 | 852 | 5 | 48 | -32 (4) | +48 (1, Δ +80) | -227 (4, Δ -195) | -150 (4, Δ -118) | -227 (4, Δ -195) | -32 (4, Δ +0) | +48 (1, Δ +80) | +48 (1, Δ +80) | +48 (1, Δ +80) | -17 (4) | -150 (4, Δ -133) | -32 (4, Δ -15) |
| 31 | 2,554 | 199 | 1,143 | 2,464 | 0 | 63 | +13 (1) | +63 (1, Δ +50) | -165 (4, Δ -178) | +13 (1, Δ +0) | -165 (4, Δ -178) | +13 (1, Δ +0) | +63 (1, Δ +50) | +63 (1, Δ +50) | +63 (1, Δ +50) | +15 (1) | -32 (4, Δ -47) | +15 (1, Δ +0) |
| 32 | 5,973 | 1,805 | 4,708 | 4,738 | 60 | 102 | +33 (1) | +102 (1, Δ +68) | -34 (3, Δ -68) | -76 (4, Δ -110) | -60 (3, Δ -93) | +33 (1, Δ +0) | +57 (1, Δ +24) | +102 (1, Δ +68) | +102 (1, Δ +68) | +50 (1) | -7 (2, Δ -57) | +33 (1, Δ -17) |
| 33 | 2,855 | 814 | 1,524 | 2,331 | 24 | 75 | -43 (4) | +62 (1, Δ +106) | -37 (4, Δ +6) | -20 (3, Δ +23) | -43 (4, Δ +0) | -43 (4, Δ +0) | +65 (1, Δ +109) | +60 (1, Δ +104) | +71 (1, Δ +115) | -7 (2) | -7 (2, Δ +0) | -20 (3, Δ -13) |
| 34 | 11,584 | 3,658 | 5,222 | 5,274 | 104 | 99 | -7 (2) | +99 (1, Δ +107) | -158 (4, Δ -151) | -103 (3, Δ -96) | -158 (4, Δ -151) | -7 (2, Δ +0) | +75 (1, Δ +82) | +99 (1, Δ +107) | +99 (1, Δ +107) | +10 (1) | -158 (4, Δ -168) | -84 (3, Δ -95) |
| 35 | 11,565 | 3,660 | 4,527 | 4,528 | 175 | 108 | +13 (1) | +108 (1, Δ +95) | -29 (3, Δ -42) | +22 (1, Δ +9) | -198 (4, Δ -211) | +13 (1, Δ +0) | +78 (1, Δ +65) | +108 (1, Δ +95) | +108 (1, Δ +95) | +44 (1) | -3 (2, Δ -47) | +48 (1, Δ +4) |
| 36 | 11,778 | 3,336 | 6,163 | 6,181 | 95 | 123 | -20 (3) | +123 (1, Δ +143) | -52 (3, Δ -33) | +37 (1, Δ +57) | -167 (4, Δ -147) | -20 (3, Δ +0) | +103 (1, Δ +123) | +108 (1, Δ +128) | +123 (1, Δ +143) | +60 (1) | +31 (1, Δ -29) | +59 (1, Δ -1) |
| 37 | 8,608 | 483 | 4,679 | 4,705 | 79 | 82 | -133 (4) | +81 (1, Δ +215) | -133 (4, Δ +0) | -94 (4, Δ +40) | -133 (4, Δ +0) | -133 (4, Δ +0) | +82 (1, Δ +216) | +82 (1, Δ +216) | +82 (1, Δ +216) | -94 (4) | -94 (4, Δ +0) | -94 (4, Δ +0) |
| 38 | 6,410 | 978 | 2,594 | 2,911 | 57 | 55 | -93 (4) | +45 (1, Δ +138) | -93 (4, Δ +0) | -52 (3, Δ +41) | -99 (4, Δ -6) | -93 (4, Δ +0) | +43 (1, Δ +136) | +45 (1, Δ +137) | +43 (1, Δ +136) | -26 (3) | -69 (4, Δ -42) | -63 (3, Δ -37) |
| 39 | 6,277 | 528 | 1,819 | 1,832 | 41 | 51 | -9 (2) | +51 (1, Δ +60) | -23 (3, Δ -14) | -122 (4, Δ -113) | -122 (4, Δ -113) | -9 (2, Δ +0) | +51 (1, Δ +60) | +47 (1, Δ +56) | +51 (1, Δ +60) | -5 (2) | -5 (2, Δ +0) | +32 (1, Δ +37) |
| 40 | 5,403 | 4,521 | 4,333 | 4,478 | 24 | 99 | +0 (2) | +93 (1, Δ +93) | -173 (4, Δ -173) | +26 (1, Δ +26) | -78 (4, Δ -78) | +0 (2, Δ +0) | +93 (1, Δ +93) | +94 (1, Δ +94) | +94 (1, Δ +94) | +26 (1) | -59 (4, Δ -85) | +52 (1, Δ +26) |
| 41 | 6,097 | 98 | 5,854 | 5,865 | 3 | 119 | -14 (4) | +119 (1, Δ +133) | -14 (4, Δ +0) | +38 (1, Δ +52) | -88 (4, Δ -74) | -14 (4, Δ +0) | +119 (1, Δ +133) | +119 (1, Δ +133) | +119 (1, Δ +133) | -14 (4) | +24 (1, Δ +38) | +59 (1, Δ +73) |
| 42 | 5,227 | 111 | 270 | 5,161 | 0 | 35 | -4 (2) | +35 (1, Δ +40) | -12 (4, Δ -8) | -4 (2, Δ +0) | -144 (4, Δ -140) | -4 (2, Δ +0) | +35 (1, Δ +40) | +35 (1, Δ +40) | +35 (1, Δ +40) | -4 (2) | -4 (2, Δ +0) | -4 (2, Δ +0) |
| 43 | 10,000 | 513 | 2,668 | 2,947 | 149 | 63 | -52 (3) | +63 (1, Δ +115) | -153 (3, Δ -101) | -83 (3, Δ -31) | -153 (3, Δ -101) | -52 (3, Δ +0) | +63 (1, Δ +115) | +63 (1, Δ +115) | +63 (1, Δ +115) | -48 (3) | -134 (3, Δ -86) | -52 (3, Δ -4) |
| 44 | 4,315 | 2,137 | 3,414 | 3,541 | 18 | 82 | +0 (2) | +81 (1, Δ +81) | -123 (4, Δ -123) | +0 (2, Δ +0) | -145 (4, Δ -145) | +0 (2, Δ +0) | +81 (1, Δ +81) | +82 (1, Δ +82) | +82 (1, Δ +82) | +22 (1) | +0 (2, Δ -22) | +18 (1, Δ -4) |
| 45 | 8,980 | 3,070 | 4,452 | 4,480 | 104 | 121 | +38 (1) | +121 (1, Δ +83) | -41 (3, Δ -79) | -3 (2, Δ -41) | -80 (3, Δ -118) | +38 (1, Δ +0) | +60 (1, Δ +22) | +69 (1, Δ +31) | +121 (1, Δ +83) | +50 (1) | +0 (2, Δ -50) | +31 (1, Δ -19) |
| 46 | 8,618 | 2,439 | 3,376 | 4,758 | 71 | 117 | -105 (4) | +88 (1, Δ +193) | -105 (4, Δ +0) | -60 (3, Δ +45) | -105 (4, Δ +0) | -105 (4, Δ +0) | +107 (1, Δ +212) | +107 (1, Δ +212) | +107 (1, Δ +212) | -16 (3) | -105 (4, Δ -89) | -60 (3, Δ -44) |
| 47 | 3,223 | 173 | 1,157 | 2,228 | 18 | 65 | -21 (3) | +62 (1, Δ +83) | -55 (4, Δ -34) | -21 (3, Δ +0) | -55 (4, Δ -34) | -21 (3, Δ +0) | +62 (1, Δ +83) | +64 (1, Δ +85) | +64 (1, Δ +85) | -21 (3) | -55 (4, Δ -34) | -21 (3, Δ +0) |
| 48 | 3,230 | 2,531 | 2,381 | 2,389 | 31 | 76 | +20 (1) | +76 (1, Δ +56) | -24 (3, Δ -44) | +57 (1, Δ +37) | -108 (4, Δ -128) | +20 (1, Δ +0) | +75 (1, Δ +54) | +75 (1, Δ +55) | +76 (1, Δ +56) | +50 (1) | +0 (2, Δ -50) | +50 (1, Δ +0) |
| 49 | 5,017 | 890 | 2,398 | 3,911 | 30 | 106 | -57 (4) | +105 (1, Δ +162) | -57 (4, Δ +0) | -57 (4, Δ +0) | -57 (4, Δ +0) | -57 (4, Δ +0) | +56 (1, Δ +113) | +104 (1, Δ +161) | +103 (1, Δ +160) | -24 (3) | -57 (4, Δ -33) | -57 (4, Δ -33) |
| 50 | 8,992 | 5,882 | 6,333 | 6,748 | 65 | 153 | -33 (3) | +150 (1, Δ +183) | -39 (3, Δ -6) | -16 (3, Δ +17) | -94 (4, Δ -61) | -33 (3, Δ +0) | +107 (1, Δ +140) | +150 (1, Δ +183) | +153 (1, Δ +186) | +93 (1) | -33 (3, Δ -126) | -14 (3, Δ -107) |
| 51 | 2,833 | 931 | 1,283 | 1,315 | 32 | 52 | -32 (3) | +52 (1, Δ +84) | -32 (3, Δ +0) | -32 (3, Δ +0) | -32 (3, Δ +0) | -32 (3, Δ +0) | +49 (1, Δ +81) | +52 (1, Δ +84) | +52 (1, Δ +84) | -32 (3) | +0 (2, Δ +32) | -32 (3, Δ +0) |
| 52 | 6,034 | 4,046 | 5,304 | 5,834 | 7 | 191 | +90 (1) | +189 (1, Δ +99) | -62 (4, Δ -152) | -38 (4, Δ -128) | -62 (4, Δ -152) | +90 (1, Δ +0) | +76 (1, Δ -14) | +179 (1, Δ +89) | +189 (1, Δ +99) | +120 (1) | -13 (3, Δ -133) | +28 (1, Δ -91) |
| 53 | 4,848 | 628 | 729 | 4,798 | 0 | 70 | -46 (4) | +62 (1, Δ +108) | -56 (4, Δ -10) | +0 (2, Δ +46) | -104 (4, Δ -58) | -46 (4, Δ +0) | +28 (1, Δ +74) | +69 (1, Δ +115) | +70 (1, Δ +116) | +0 (2) | -2 (2, Δ -2) | +0 (2, Δ +0) |
| 54 | 7,523 | 2,705 | 4,718 | 7,234 | 11 | 130 | -130 (4) | +129 (1, Δ +259) | +0 (2, Δ +130) | +19 (1, Δ +149) | -131 (4, Δ -1) | -130 (4, Δ +0) | +111 (1, Δ +241) | +111 (1, Δ +241) | +111 (1, Δ +241) | +92 (1) | +0 (2, Δ -92) | +19 (1, Δ -73) |
| 55 | 2,365 | 123 | 1,632 | 2,281 | 4 | 104 | -104 (4) | +104 (1, Δ +208) | -121 (4, Δ -17) | -121 (4, Δ -17) | -121 (4, Δ -17) | -104 (4, Δ +0) | +35 (1, Δ +139) | +47 (1, Δ +151) | +104 (1, Δ +208) | +39 (1) | -50 (4, Δ -89) | -121 (4, Δ -160) |
| 56 | 2,902 | 456 | 388 | 2,541 | 8 | 38 | -53 (4) | +38 (1, Δ +91) | -49 (4, Δ +4) | -8 (2, Δ +45) | -49 (4, Δ +4) | -49 (4, Δ +4) | +23 (1, Δ +76) | +38 (1, Δ +91) | +38 (1, Δ +91) | -49 (4) | -49 (4, Δ +0) | +0 (2, Δ +49) |
| 57 | 3,477 | 311 | 1,921 | 1,921 | 23 | 57 | -93 (4) | +56 (1, Δ +148) | -25 (3, Δ +67) | -7 (2, Δ +85) | -66 (4, Δ +26) | +17 (1, Δ +110) | +57 (1, Δ +149) | +57 (1, Δ +149) | +57 (1, Δ +149) | +17 (1) | -8 (2, Δ -26) | -7 (2, Δ -24) |
| 58 | 8,332 | 6,840 | 7,121 | 7,125 | 21 | 150 | +20 (1) | +150 (1, Δ +130) | -16 (3, Δ -36) | -48 (4, Δ -68) | -44 (4, Δ -64) | +20 (1, Δ +0) | +77 (1, Δ +57) | +147 (1, Δ +127) | +150 (1, Δ +130) | +86 (1) | -48 (4, Δ -134) | +32 (1, Δ -54) |
| 59 | 3,389 | 557 | 2,129 | 2,130 | 42 | 51 | -121 (4) | +51 (1, Δ +173) | -110 (4, Δ +11) | -12 (3, Δ +109) | -120 (4, Δ +1) | -12 (3, Δ +109) | +51 (1, Δ +172) | +51 (1, Δ +173) | +51 (1, Δ +173) | -12 (3) | -23 (3, Δ -11) | -12 (3, Δ +0) |
| 60 | 6,271 | 4,508 | 5,058 | 5,280 | 34 | 96 | -13 (3) | +93 (1, Δ +106) | -45 (4, Δ -31) | +0 (2, Δ +13) | -156 (4, Δ -143) | +0 (2, Δ +13) | +89 (1, Δ +102) | +96 (1, Δ +109) | +96 (1, Δ +109) | +0 (2) | -45 (4, Δ -45) | +37 (1, Δ +37) |
| 61 | 3,766 | 1,563 | 2,007 | 2,118 | 56 | 80 | -32 (3) | +62 (1, Δ +94) | -59 (3, Δ -27) | -59 (3, Δ -27) | -100 (4, Δ -68) | -32 (3, Δ +0) | +58 (1, Δ +90) | +58 (1, Δ +90) | +62 (1, Δ +94) | -4 (2) | -59 (3, Δ -55) | -59 (3, Δ -55) |
| 62 | 3,191 | 1,974 | 1,928 | 1,940 | 28 | 77 | -28 (3) | +75 (1, Δ +103) | -27 (3, Δ +1) | -3 (2, Δ +25) | -3 (2, Δ +25) | -28 (3, Δ +0) | +49 (1, Δ +77) | +77 (1, Δ +105) | +77 (1, Δ +105) | +0 (2) | +44 (1, Δ +44) | -27 (3, Δ -27) |
| 63 | 4,497 | 397 | 1,203 | 3,419 | 39 | 50 | -24 (3) | +50 (1, Δ +74) | -24 (3, Δ +0) | -24 (3, Δ +0) | -24 (3, Δ +0) | -24 (3, Δ +0) | +46 (1, Δ +70) | +50 (1, Δ +74) | +50 (1, Δ +74) | -24 (3) | +0 (2, Δ +24) | +0 (2, Δ +24) |
| 64 | 6,703 | 3,943 | 3,907 | 4,583 | 52 | 105 | -8 (2) | +99 (1, Δ +107) | -21 (3, Δ -13) | +10 (1, Δ +18) | -65 (4, Δ -57) | -8 (2, Δ +0) | +105 (1, Δ +113) | +105 (1, Δ +113) | +105 (1, Δ +113) | +0 (2) | +21 (1, Δ +21) | -65 (4, Δ -65) |
| 65 | 2,388 | 65 | 22 | 2,375 | 0 | 10 | -85 (4) | +0 (2, Δ +85) | -85 (4, Δ +0) | -85 (4, Δ +0) | -218 (4, Δ -133) | -85 (4, Δ +0) | +10 (1, Δ +95) | +10 (1, Δ +95) | +10 (1, Δ +95) | -85 (4) | -85 (4, Δ +0) | -85 (4, Δ +0) |
| 66 | 3,722 | 2,546 | 2,759 | 2,918 | 40 | 106 | +13 (1) | +104 (1, Δ +91) | +13 (1, Δ +0) | -1 (2, Δ -15) | -96 (4, Δ -109) | +13 (1, Δ +0) | +80 (1, Δ +66) | +106 (1, Δ +92) | +106 (1, Δ +92) | +47 (1) | +13 (1, Δ -34) | -1 (2, Δ -48) |
| 67 | 20,022 | 5,579 | 6,967 | 7,001 | 96 | 140 | -139 (4) | +140 (1, Δ +279) | -139 (4, Δ +0) | +0 (2, Δ +139) | -98 (3, Δ +41) | +0 (2, Δ +139) | +139 (1, Δ +278) | +140 (1, Δ +279) | +140 (1, Δ +279) | +22 (1) | +35 (1, Δ +13) | +35 (1, Δ +13) |

### D. Run ids and files

- This addendum: `20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot` (`hollow/` `geom.json` and `geom.npz`, the head lines and both versions of the upper hollow; `cself/` the threshold, the networks at it; `selfcons/` the linear loop at C_self, every pass; `score/` `score.json` and `per_hollow.parquet`; `pilot/` one row per solve, every solved surface, the clipped cells of every solve, `pilot.json`; `post/` captions and this report's draft; `viewer/` build and browser-test records).
- Read from earlier runs: Addendum 28 `20261203T010403Z_a28_ttv_hollow_bracket_test` (the field geometry, the channel masks, the first- and second-pass networks), Addendum 27 `20261202T172144Z_a27_ttv_head_test` (the reference masks), Addendum 26 `20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing` (the nonlinear surface, S_c = 0.561321), Addendum 24 (the smoothed flow directions, the viewer layers), Addendum 23 (the domain).
- Scripts: `reports/v2/scripts/a29_common.py`, `a29_hollow.py`, `a29_pilot.py`, `a29_clip.py`, `a29_figs.py`, `a29_viewer.py`, `a29_playwright_test.py`, `a29_assemble_report.py`; page code `reports/v2/viewer/a29_page.js`; `a28_figs.py` changed for the Figure 5 caption only.

### E. Slurm accounting

All jobs on `serc`, no account flag, at most 6 CPUs at once. The four pilot jobs took 3.0, 2.4, 5.7 and 1.1 h against printed estimates of 3.7, 3.7, 3.7 and 2.5 h and limits of 7 h 20 min (5 h for the cap check). The second-pass network ran over its estimate, inside its limit: seven of its solves failed only after 20 to 52 iterations. The chain job (54564785) ran when the last pilot job ended; the browser test and the second render of Figures 5 and 6 were submitted by the session that assembled the report.

| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |
|---|---|---|---|---|---|---|---|---|
| 54562847 | a29_tests_start | COMPLETED | 00:04:02 | 01:00:00 | 2 | 0.134 | 1207636K | a29_tests_start (ruff, mypy, full test suite at the start of work; the Addendum 28 run took 4 min, limit 60 min) |
| 54562898 | a29_pilot_N0 | COMPLETED | 03:02:45 | 07:20:00 | 1 | 3.046 | 14550940K | a29_pilot --network N0 (downward S_c continuation, 10 solves, Newton cap 60; expected 3.7 h, worst case 12.7 h, 1 CPU; limit 7 h 20 min, under 2 x the estimate; resumable) |
| 54562899 | a29_pilot_N1 | COMPLETED | 02:23:08 | 07:20:00 | 1 | 2.386 | 14397364K | a29_pilot --network N1 (downward S_c continuation, 10 solves, Newton cap 60; expected 3.7 h, worst case 12.7 h, 1 CPU; limit 7 h 20 min, under 2 x the estimate; resumable) |
| 54562900 | a29_pilot_N2 | COMPLETED | 05:41:09 | 07:20:00 | 1 | 5.686 | 13984980K | a29_pilot --network N2 (downward S_c continuation, 10 solves, Newton cap 60; expected 3.7 h, worst case 12.7 h, 1 CPU; limit 7 h 20 min, under 2 x the estimate; resumable) |
| 54562901 | a29_pilot_N1cap | COMPLETED | 01:06:46 | 05:00:00 | 1 | 1.113 | 14089232K | a29_pilot --network N1 --cap-check (S_c 0.561321 and 0.5725 from the Addendum 28 carried start, cap 60; expected 2.5 h = both to the cap, 1 CPU; limit 5 h) |
| 54563020 | a29_hollow | COMPLETED | 00:07:45 | 00:50:00 | 2 | 0.258 | 6501380K | a29_hollow --stage all (head lines, U_L, U_G; C_self and the C_self loop; re-scored starts and readings; ~25 min estimated: geometry 3, C_self and the 20-pass linear loop 12, scoring 10; limit 50 min) |
| 54563512 | a29_figsA | COMPLETED | 00:00:25 | 00:16:00 | 2 | 0.014 | 829880K | a29_figsA (had already finished, exit 0, when I sent scancel; job 54564449 below repeated it, 35 s, same output; geometry stage again with the flow-path diagnostic, figures 1-4 and 7, and the Addendum 28 Figure 5 regenerated with its corrected caption; ~8 min estimated, limit 16 min) |
| 54564449 | a29_figsA | COMPLETED | 00:00:58 | 00:16:00 | 2 | 0.032 | 1477908K | a29_figsA (geometry stage again with the flow-path diagnostic, figures 1-4 and 7, and the Addendum 28 Figure 5 regenerated with its corrected caption; ~8 min estimated, limit 16 min) |
| 54564576 | a29_figsA2 | COMPLETED | 00:00:29 | 00:04:00 | 2 | 0.016 | 1463124K | a29_figsA2 (figures 1 and 7 again after looking at them: geometric outline made visible, whole of hollow 28, title spacing; ~2 min estimated, limit 4 min) |
| 54564785 | a29_chainB | COMPLETED | 00:00:41 | 00:24:00 | 2 | 0.023 | 1487552K | a29_chainB (afterok on the N2 pilot: clip classification, figures 5 and 6, viewer build; limit 24 min, 2 CPUs) |
| 54599857 | a29_browser | COMPLETED | 00:00:27 | 00:30:00 | 2 | 0.015 | 1419416K | a29_browser (headless Chromium test of the rebuilt viewer in the Playwright container; the Addendum 28 run took 30 s; limit 30 min, 2 CPUs) |
| 54599903 | a29_figs56 | COMPLETED | 00:00:21 | 00:10:00 | 2 | 0.012 | 812988K | a29_figs56 (figures 5 and 6 again after looking at them: legend off the caption and off the tallest bar, open-marker label corrected; the chain's run took under 30 s; limit 10 min, 2 CPUs) |
| 54600094 | a29_fig6 | COMPLETED | 00:00:29 | 00:10:00 | 2 | 0.016 | 1447568K | a29_fig6 (figure 6 again: the job above rendered only figure 5 because the comma in '--only 5,6' ended the --export value; limit 10 min, 2 CPUs) |

Core-hours used (sacct CPU time over every job): **12.75**, of which the nonlinear pilot 12.23 (the directive expected 8 to 15, worst case 45, guard 50) and everything else 0.52.

### F. Every choice I made

Fixed in `a29_common.py` before any result was seen, unless marked.

1. **Head line**: the Addendum 28 fill-width segment (through the mapped head, perpendicular to the path direction measured over 20 m, the piece of the polygon that holds the head), rasterised as a supercover line so that every cell the segment touches is a line cell.
2. **Flow version**: 1 m lidar D8 paths (the Addendum 23 flow directions), followed cell by cell; a path that steps outside the polygon before meeting a line cell is not counted, even if it meets the line later. Line cells themselves are in neither part.
3. **Geometric version**: the sign of the dot product with the reversed path direction, taken from the line's midpoint; only the 8-connected pieces that touch the line.
4. **Listing rule**: flow ÷ geometric below 0.5 or above 2, or flow version under 10 % of the polygon.
5. **Diagnostic added after the first geometry run**: the count of polygon cells whose flow reaches the line after leaving the polygon. It is a description used for the "why" column and Figure 7; no rule uses it.
6. **u**: the longest flow length to the head line among channel cells of the upper hollow that connect to the line through channel cells; with the geometric version, the same over its cells. **d**: Addendum 28's, unchanged.
7. **Tolerances**: 10 m (the reading), 5 and 15 m (robustness; they change both the p rule and the class limits). **Δ bands**: 10, 5 and 15 m.
8. **Δ when a start is missing**: a hollow where either surface has no channel within 300 m is left out of that model's Δ (none was, in the event).
9. **C_self**: the rule's upstream maximum M at the block holding the Addendum 28 head cell, on the rule's full-site 12 m lattice; the median over the heads where it is defined (63 of 67).
10. **The linear loop at C_self**: Addendum 28's code and limits (20 passes, settled under 0.5 %), K and D held, every pass at C_self.
11. **H-1 at C_self** is reported (model at C_self against the real landscape at C_self) but is not the reading.
12. **Three added Δ rows** compare a surface at C_self with the real landscape at the field threshold. Marked "added".
13. **Pilot, start**: on the lidar's network the first solve starts from the Addendum 26 surface; on the other two from that surface plus Addendum 28's smooth correction that moves the new channel cells to the model's channel elevations. Every later solve on the ladder starts from the surface of the last solve that converged (the starting surface again if none has); the surface of a solve that did not converge is not carried.
14. **Pilot, Newton cap**: 60, passed as an argument; nothing else in the solver changed.
15. **Cap check**: the pass-1 network at S_c 0.561321 and 0.5725 (×1.02, the second rung of Addendum 28's ladder), each from the carried start, cap 60.
16. **S_c,1%**: the lowest S_c on the ladder with a converged solve and at most 1 % of interior hillslope cells at the clip; interior means not 4-adjacent to a fixed cell.
17. **Classes of a clipped cell**, first that applies: upper hollow (flow version) of any hollow; lower fill (any traced polygon); the rest of the polygons' 20 m buffer; within 20 m of a channel cell of that network; elsewhere. Enrichment is the class's share of the clipped cells over its share of the interior hillslope area.
18. **A hollow "lost channel"** on a network when at least one cell of its polygon is channel on the lidar's network and not on that one.
19. **Figure 1 windows**: all of hollow 28, and the two hollows with the largest gain over the strip that do not overlap it.
20. **Addendum 28 Figure 5**: the "How to read" text is now built from the panels the figure has; the figure was regenerated from the stored Addendum 28 results and the caption in that report's appendix B replaced. No number changed.
21. **Two sessions.** The first wrote the code, ran everything up to the pilot and drafted sections 2 to 5, 8 and the appendices; its session ended before the pilot finished. The second (this one) checked the finished jobs, ran the browser test, looked at and fixed Figures 5 and 6, wrote sections 1, 6, 7, 9 and 10 and assembled the report. It did not re-derive the first session's numbers in sections 3 to 5; the tables there are filled from the run's files by `a29_assemble_report.py`.
22. **The chain job's line in `JOBS.txt`** was added by the second session (the first submitted the job with a dependency and did not record it), so that the Slurm table includes it.
23. **Figure 5 wording** (after the render): "did not converge" in place of "did not converge in 60 iterations"; "started from the last one that converged" in place of "from the one before". No number changed.
24. **The Addendum 28 report** was edited in two places only: the Figure 5 caption in its appendix B (replaced by the regenerated one, with the new file size) and a note after the sentence that said the caption was left as it was.
