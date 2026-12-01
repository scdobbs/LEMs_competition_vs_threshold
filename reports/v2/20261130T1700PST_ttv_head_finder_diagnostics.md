# [2026-11-30 17:00 PST] Addendum 24: Tennessee Valley, why the 12 m head finder misses the mapped heads, and an interactive head viewer

Directive: `reports/directives/2026-11-30T1430PST_v2_addendum_24_ttv_head_finder_diagnostics.md` (outline fixed by its section 8).
Branch `v2.3-tiles` (from 3e7661d, the Addendum 23 report). **No package code changed.** Real lidar only, on the Addendum 23 domain,
inside the M&D study area; no model fitted or re-run. Every number is tied to the run directory
`$GROUP_HOME/lemcvt_results/20261130T224654Z_a24_ttv_head_finder_diagnostics/` or to a Slurm job (Appendix D). Scripts
`reports/v2/scripts/a24_{common,parta,georef,variants,post,figs,viewer,playwright_test}.py`; the viewer
`reports/v2/viewer/a24_ttv_heads.html` (built from `a24_core.js` and `a24_page.js` in the same directory, with the Node check
`a24_node_check.js`); figures `reports/v2/figures/a24/`; the machine-generated tables are in Appendix F and the state check with every
choice made in applying the directive is Appendix E. **This is the addendum's stop.**

Plain names: "mapped heads (Steve's picks)" are the 64 heads in `data/ttv/ttv_heads_manual_steve_20261119.csv`; "the 12 m method" is the
Addendum 22–23 finder (12 m block mean of the 1 m lidar on the domain box lattice, filled, D8, area × slope² to the largest-area donor,
a head where the upstream maximum first reaches the threshold); "threshold crossing along the hollow" is the first cell of a pick's own
hollow profile whose upstream maximum reaches the threshold; "signed distance along the hollow" is the path distance from the mapped head
to that crossing, positive when the crossing is upslope of the head; a "wrong-hollow pick" is one whose 12 m flow line is not its hollow;
a "snapped pick" is one moved sideways onto the nearest 12 m flow line.

## 1. Summary

**S-1 (natural scatter explains most of the misses) fails as written, R-1 (routing or pick placement) fails, G-1 (registration) fails;
no variant of the coarse method is accepted (H-A fails for all 32).**

1. The crossings are not scattered around the mapped heads: they lie **downslope** of them. At 876 m² the crossing is below the mapped head
   for 55 of the 63 heads with a non-zero distance (median −36 m, 25th to 75th −66 to −17 m), and 0.31 of the heads have their crossing
   within 25 m against the Table 1 ideal of 0.57. The median |distance| is 38.5 m, 1.77 × the ideal's 22 m, which is what fails S-1.
2. The spread, once the shift is removed, is the planner's: at the method's own median (627 m²) the interquartile width of the signed
   distance is 41 m against the ideal's 42 m, and each head's own area × slope² orders the misses (Spearman 0.70–0.75 between the predicted
   and the observed distance). The misses are scatter plus a bias of 26–31 m downslope.
3. The bias comes from the method's calibration, not from the terrain: the threshold is the median of the *largest* area × slope² around the
   pick (its cell and four neighbours), but the finder compares the upstream maximum *at the cells along the path*, whose median at the
   picks' own cells is 285 m². Set the threshold there and the distribution centres (median −12 m, 23 up against 33 down, 0.50 within
   25 m), at the price of 465 heads in the study area and 425 extra (added sensitivity, section 5).
4. Routing and placement are not a material cause: the picks sit a median 9 m from a 12 m flow line (0.94 within 25 m), only 2 of 64 are
   wrong-hollow (picks 36 and 37, both by the outlet rule), and snapping 46 picks onto the flow lines raises the share found at 25 m by 0.02
   (876 m²) and 0.05 (627 m²).
5. The M&D map is registered: the translation that best aligns the traced channels with the lidar's valley axes is 3.8 m (bootstrap
   95 % interval includes zero on both axes), against the Addendum 15 control-point RMS of 9.5 m. Shifting the picks by it lowers the match
   (18 → 15 at 876 m²). The picks are a median 61 m from the digitised upstream ends of M&D's traced channels, with no systematic direction.
6. The two medians reconcile: 876 m² is the full-site 12 m lattice with the Addendum 21 rule (area × slope² at the largest-area cell of the
   3 × 3 block); 627 m² is the domain-box lattice, shifted 5 cells east and 3 south, with the largest value over the 5-cell cross, which is
   what the Addendum 23 code did (its report said "3 × 3 block"). The lattice shift alone gives 0.88 ×, the window 0.87 ×, the pick count 0.98 ×.
7. The loss budget at 876 m²: ideal within 25 m 0.57 → own crossing within 25 m 0.31 → without wrong-hollow picks 0.30 → one-to-one found
   0.28. Almost all of the loss is at the first step (scatter plus the downslope bias); routing costs 0.02 and the one-to-one competition 0.02.
8. Block size, lattice offset and D-infinity routing (32 variants) move along one trade-off curve: smaller blocks and D-infinity area find up to
   0.84 of the heads only by making 10–20 heads per mapped head (share real 0.06); nothing approaches the acceptance box (found ≥ 0.6, real ≥ 0.5).
9. The viewer (`reports/v2/viewer/a24_ttv_heads.html`, 11.7 MB, self-contained) recomputes heads and the Hungarian matching in the page from
   the embedded 12 m arrays for nine variants; its built-in check reproduces the Addendum 23 row (86 / 18 / 68), the same code run in Node
   reproduces the Python matching in 15 of 15 cases, and the headless-browser test passes in both viewports (section 8). 0.97 core-hours in all, 0.64 of them the one-time pull of the browser container.

## 2. The loss budget (directive section 7)

At 876 m² on the base case (12 m blocks, no lattice shift, D8), share of the 64 mapped heads:

| step | share | count | what is lost to the next step |
| --- | --- | --- | --- |
| 1. the Table 1 ideal within 25 m (planner; recomputed here 0.571) | 0.57 | – | natural scatter of the head statistic **and the downslope bias** of the 12 m method's crossing (section 5) |
| 2. the pick's own hollow crossing within 25 m | 0.31 | 20 of 64 | picks whose 12 m flow line is not their hollow |
| 3. the same after removing wrong-hollow picks | 0.30 | 19 of 64 | competition from extra heads in the one-to-one pairing |
| 4. the one-to-one share found (Addendum 23 Appendix H) | 0.28 | 18 of 64 | – |

Step 1 → 2 is −0.26, steps 2 → 3 and 3 → 4 are −0.02 each. The directive names step 1 → 3 "grid and routing"; here the grid's part is the
bias of section 5, and the routing's part (wrong-hollow picks) is one head.

## 3. M&D Table 1 scatter and the 876 / 627 m² reconciliation

**Table 1 (decision 2.1).** The planner's 63 rows are identical to the Addendum 16 transcription (`a16_md_table1.py`, checked row by row)
and every row's (area, length) pair lies on one line of the scan's text layer with its slope present (`pdftotext`, page 4 of the WRR PDF in
`papers/`): no row differs. T = A tan²θ: 5th / 25th / 50th / 75th / 95th percentiles 805 / 1,052 / 1,500 / 2,184 / 2,977 m², range
590–3,481 m², middle half a factor 2.08; 0.33 / 0.60 / 0.90 of the heads within a factor 1.25 / 1.5 / 2 of the median. The idealised offset
|L − L √(median ÷ T)|: median 21.7 m, mean 23.3 m, 0.33 within 12 m, 0.57 within 25 m, 0.92 within 50 m. The planner's seven values
(1,500; 1,052–2,184; 0.60; 22 m; 0.33; 0.57) are reproduced to the rounding. This assumes a constant slope near the head and applies a
relation fitted across hollows (A = 0.46 L^1.99) to a single hollow; at a given hollow the area can grow faster or slower than L², so the
offset per unit of T is only indicative.

**The two medians (decision 2.2).** Median area × slope² at the picks, by lattice, window and pick count (m²):

| 12 m lattice | pick statistic | 64 picks | 61 picks on tiles |
| --- | --- | --- | --- |
| full-site (origin 529495 / 4198505; Addendum 21) | T at the largest-area cell of the 3 × 3 block (Addendum 21 rule) | **876** | 859 |
| full-site | largest T over the pick's cell and its four edge neighbours (the 5-cell cross) | 694 | 693 |
| full-site | largest T over the 3 × 3 block | 933 | 929 |
| full-site | T at the pick's own cell | 311 | 313 |
| domain box (origin 539160 / 4191578; 5 cells east and 3 south of the full-site lattice; Addendum 23) | Addendum 21 rule | 725 | 718 |
| domain box | the 5-cell cross (what the Addendum 23 code did) | **627** | 626 |
| domain box | largest T over the 3 × 3 block | 784 | 780 |
| domain box | T at the pick's own cell | 239 | 230 |

The cause, in one paragraph: the two values are the same slope definition (to the largest-area donor) and the same 64 picks, on two lattices
with two windows. The Addendum 23 code (`value_near_picks` with a one-cell radius on the 12 m lattice) takes the largest T over the pick's cell
and its four edge neighbours, not the 3 × 3 block its report describes and not the Addendum 21 rule (the T of the block's largest-area cell);
the cross and the Addendum 21 rule pick different cells for 48 of the 64 picks on the box lattice. Moving from the full-site lattice to the
box lattice, shifted by (5, 3) 1 m cells, lowers the Addendum 21 statistic from 876 to 725 m² (per-pick median ratio 0.877: the block
boundaries cut the hollows differently); changing the window from the Addendum 21 rule to the cross lowers it again from 725 to 627 m²
(0.865; on the full-site lattice 876 → 694). Dropping the three picks on no tile changes the medians by 2 % or less. The 30 % gap is therefore
about half lattice placement (as the Addendum 21 lattice-phase sensitivity, 817 m² for the 16-placement median, already showed) and half
the pick-statistic window. Both thresholds are used below: 876.27 m² as the field value and 627.37 m² as the method's own median on the box.

## 4. Where the picks sit relative to the routing (figure 1)

| flow lines carrying at least | lateral offset 5th / 25th / 50th / 75th / 95th (m) | ≤ 6 m | ≤ 12 m | ≤ 25 m |
| --- | --- | --- | --- | --- |
| 2,000 m² (the base case) | 2.0 / 5.3 / 9.1 / 15.0 / 25.3 | 0.31 | 0.66 | 0.94 |
| 1,000 m² (sensitivity) | 2.0 / 4.4 / 6.3 / 9.1 / 13.5 | 0.44 | 0.88 | 0.98 |

**Lateral offset.** The picks lie a median 9.1 m from the nearest 12 m flow-line cell centre carrying 2,000 m², 0.94 within 25 m; at 1,000 m²
the median is 6.3 m. At a 25 m tolerance a sideways offset of this size costs little by itself.

**Same hollow or not.** The 1 m D8 path from each pick on the lidar smoothed with σ = 6 m (pit-filled, the domain edge as outlets) and the
12 m D8 path from the pick's cell separate by a median of 2.1 m over the first 100 m (5th to 95th percentile 1.0 to 8.1 m); no pick exceeds
the 24 m rule. Two picks, 36 and 37 (next to each other on the south-facing slope above the trunk, figure 1), leave the domain at different
outlets than their 1 m paths: their 12 m cell drains to a neighbouring valley. All 64 1 m paths and 62 of the 64 12 m paths end within 24 m of
one of the four fixed outlets, so the outlet rule is not triggered by edge artefacts of the smoothing. **Wrong-hollow picks: 2 of 64 (0.03).**

**Snapped picks.** 46 of 64 picks have a flow-line cell beside them within 15 m measured perpendicular to the flow (median move 6.4 m); the
other 18 stay. One-to-one matching with the snapped picks (matched of 64; 86 heads at 876 m², 137 at 627 m²):

| threshold | 10 m | 15 m | 20 m | 25 m | 30 m | 40 m | 50 m | gain in share found at 25 m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 876 m², picks as mapped / snapped | 4 / 3 | 9 / 8 | 14 / 15 | **18 / 19** | 25 / 30 | 37 / 41 | 45 / 45 | +0.016 |
| 627 m², picks as mapped / snapped | 7 / 6 | 13 / 14 | 18 / 21 | **27 / 30** | 35 / 38 | 43 / 45 | 49 / 50 | +0.047 |

Snapping gains one head at 876 m² and three at 627 m² at 25 m, and nothing at 10–15 m: the picks are already on the flow lines to within the
tolerance, and the heads the finder places are elsewhere along them. **R-1 fails** (wrong-hollow share 0.03 against 0.15; snap gain at most
0.05 against 0.15).

## 5. Signed distance along each hollow (figures 2 and 3)

For each pick the hollow profile runs from the divide (up the largest-area donor chain from the pick's 12 m cell) to 300 m below the pick along
the D8; the crossing is the first cell from the divide whose upstream maximum reaches the threshold. Every pick has a crossing within its profile
at both thresholds (no "no crossing").

| profile start | threshold | median (m) | 25th to 75th | mean | median \|signed\| | within 12 m | within 25 m | within 50 m | sign test up / down (p) | Spearman predicted vs observed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the pick's cell | 876 m² (field) | −36.0 | −65.7 to −17.0 | −41.4 | 38.5 | 0.08 | 0.31 | 0.56 | 8 / 55 (10⁻⁹) | 0.70 (10⁻¹⁰) |
| the pick's cell | 627 m² (self) | −26.5 | −53.0 to −12.0 | −25.8 | 35.0 | 0.14 | 0.38 | 0.64 | 11 / 49 (10⁻⁶) | 0.75 (10⁻¹²) |
| the snapped cell | 876 m² | −35.0 | −57.9 to −9.0 | −31.8 | 41.0 | 0.11 | 0.28 | 0.56 | 13 / 48 (10⁻⁵) | 0.69 |
| the snapped cell | 627 m² | −12.0 | −45.9 to 24.0 | −9.2 | 32.5 | 0.23 | 0.39 | 0.66 | 21 / 37 (0.05) | 0.71 |
| the pick's cell | 285 m² (added: median upstream maximum at the picks' cells) | −12.0 | −29.0 to 18.7 | – | 26.5 | 0.22 | 0.50 | 0.69 | 23 / 33 (0.23) | – |
| the Table 1 ideal | median T | 0.0 | −17.3 to 24.2 | – | 21.7 | 0.33 | 0.57 | 0.92 | symmetric by construction | – |

**Not centred on zero.** At both thresholds the crossing is downslope of the mapped head for 82–87 % of the heads (sign test p ≤ 10⁻⁶): the
12 m method, at the threshold it was calibrated with, starts the channel a median 36 m (876 m²) or 27 m (627 m²) below the mapped head. The
observed distance is 12 m steps along the lattice, so the "0" and "−12" values are one cell.

**Spread against the ideal.** The interquartile width is 48.7 m at 876 m² (1.17 × the ideal's 41.6 m) and 41.0 m at 627 m² (0.99 ×). The spread
is the planner's; the centre is not. The share within 25 m (0.31 and 0.38) is below the ideal's 0.57 because the band is centred on the head
and the distribution is centred 27–36 m below it. **S-1** holds on its share clause (0.31 ≤ 0.57 + 0.15) and fails on its median clause
(38.5 m > 1.5 × 22 = 33 m); as written, **S-1 fails**.

**Predicted against observed (figure 3).** The signed distance predicted from each pick's own statistic, L − L √(C ÷ T_pick), with L the
pick's path distance to the divide, correlates with the observed one at Spearman 0.70 (876 m²) and 0.75 (627 m²), n 64; the observed value lies
below the prediction by a median 26 m (876 m²) and 31 m (627 m²). At 627 m² half the picks are predicted above the threshold (positive) and 0.17
are observed so. The statistic's scatter orders the misses; a downslope offset is added to every head.

**Where the offset comes from (added sensitivity, not in the directive).** The method's pick statistic is the largest area × slope² over the
pick's cell and its neighbours, but the finder compares the upstream maximum M at the cells of the path through the pick's own cell, and at the
picks' own cells the median T is 239 m² and the median M is 285 m² (the cross gives 627). The calibration statistic is a maximum over a
neighbourhood and the test statistic is a path value: a threshold set on the first is reached by the second only farther downslope. With the
threshold at the median M of the picks' own cells (285 m²) the signed distance centres (median −12 m, 25th to 75th −29 to +19 m, 23 up against
33 down, p 0.23, 0.50 within 25 m, 0.69 within 50 m), but the study area then holds 465 heads of which 40 pair with the 64 picks at 25 m and
425 are extra (share found 0.62, share real 0.09). Starting the profile from the snapped cell at 627 m² shows the same thing half-way (median
−12 m, 21 up against 37 down).

## 6. The georeference (figure 4)

1. **Addendum 15 control.** 13 ground-control points (12 channel confluences identified on the figure and on the 1 m D8 network, and the
   man-made pond), an affine least-squares transform, RMS residual 9.5 m, maximum 19.3 m (the pond); read from the gpkg `ground_control` layer.
2. **Independent check.** Valley axes: contour curvature of the lidar smoothed at σ = 5 m above 0.1560 m⁻¹ (the Addendum 23 threshold,
   recomputed to the same value), 32,635 cells (0.0104 of the domain), thinned (Zhang–Suen) to 9,535 axis cells. The traced channels inside the
   polygon (9,500 node-to-node pieces, 31.1 km, 67 connected trees) sampled every 2 m: 27,921 samples. Distance to the nearest axis cell before
   any shift: 5th / 25th / 50th / 75th / 95th 1.7 / 8.4 / 29.5 / 72.3 / 143.5 m, 0.29 within 10 m. The far tail is the traced layer's own
   material (every spur of the thinned scan, loops at junctions, contour segments attached to channels, Addendum 15 section 2.3), not misplaced
   channel. The translation that minimises the median distance is **+1.7 m east, −3.4 m north (3.8 m)**; it lowers the median from 29.5 to
   29.2 m and lowers the share within 10 m from 0.29 to 0.26. Bootstrap over the 67 trees (1,000 draws): east −5.4 to +30.6 m, north −27.5 to
   +5.3 m, |t| 1.0 to 42.7 m; over the 9,500 pieces (200 draws, a sensitivity that ignores the correlation within a tree): east −3.6 to +9.0 m,
   north −6.3 to +1.0 m. A similarity transform about the samples' centroid gives +3.5 m east, −4.1 m north, rotation −0.08°, scale 0.980,
   median 27.8 m. **G-1 fails** (3.8 m < 10 m; both intervals include zero).
3. **Picks against M&D's own heads.** The 77 digitised upstream ends (Addendum 15; 61 without the continuation flag) lie a median 61.5 m from
   the nearest pick (5th to 95th 7.0 to 115.7 m; 0.12 of the picks within 25 m of one; to the 61, median 67.1 m); only 8 of the 77 have a pick
   within 25 m. The median vector from the nearest digitised head to the pick is (−11, +10) m with a scatter of tens of metres in every
   direction: no systematic shift. Steve's picks are not the digitised line ends moved by a registration error; they are a different reading
   of where each hollow's channel begins, placed on the lidar.
4. **Shifted picks (sensitivity only).** With every pick moved by (+1.7, −3.4) m the one-to-one match at 25 m falls from 18 to 15 (876 m²) and
   from 27 to 23 (627 m²); at 40–50 m it is unchanged. Steve's picks are not replaced anywhere.

## 7. Block size, lattice offset and routing (figure 5)

32 variants: blocks of 6, 9, 12 and 18 m; lattice shifted 0, ¼, ½ and ¾ of a block (rounded to whole metres) in x and y; D8 area or
D-infinity area on the block-mean surface, every path on the D8. Each variant's threshold is the median of its own statistic at the
calibration half's picks (TTV2 ground: 34 picks; TTV1 + TTV3 ground: 27) and its heads are tested on the other half's ground at 25 m
(Addendum 23 decision 2.4). The full table is in Appendix F; pooled over the two halves:

| block (m) | routing | share found, min–max over the four offsets | share real | median \|signed distance\| at the variant's own median (m) |
| --- | --- | --- | --- | --- |
| 6 | D8 | 0.49–0.59 | 0.08–0.09 | 25.5–30.0 |
| 6 | D-infinity | 0.75–0.84 | 0.06–0.07 | 24.0–25.5 |
| 9 | D8 | 0.38–0.48 | 0.12–0.14 | 27.0–33.4 |
| 9 | D-infinity | 0.61–0.70 | 0.09–0.11 | 26.2–30.7 |
| 12 | D8 (base case 0.38 / 0.16) | 0.38–0.51 | 0.16–0.25 | 31.5–36.0 |
| 12 | D-infinity | 0.52–0.56 | 0.12–0.15 | 26.5–35.0 |
| 18 | D8 | 0.25–0.33 | 0.15–0.21 | 43.5 |
| 18 | D-infinity | 0.30–0.43 | 0.12–0.14 | 36.0–43.5 |

**No variant is accepted** (0 of 32, 0 with snapped picks): no variant reaches share real 0.5 in either half, and the best share found (6 m
blocks, lattice shifted 5 m, D-infinity area: 0.89 and 0.79 in the two halves, pooled 0.84) comes with 0.06 real, 526 and 291 heads on the
test grounds against 27 and 34 picks. The variants lie on one curve from the 18 m D8 corner (0.25–0.33 found, 0.15–0.21 real) to the 6 m
D-infinity corner (0.84 found, 0.06 real): finer blocks and D-infinity area lower the threshold (median at the picks 313–410 m² at 6 m against
798–980 m² at 18 m) and make heads in every hollow. The lattice offset moves the share found by 0.04–0.13 within a block size and routing, the
same order as the Addendum 21 lattice-phase sensitivity. The median |signed distance| falls from 44 m at 18 m to 24–26 m at 6 m, as the lattice
step shrinks; it never reaches the ideal's 22 m. Snapping the picks changes the pooled shares by at most a few hundredths in either direction.

## 8. The viewer

`reports/v2/viewer/a24_ttv_heads.html`: one file of 11.72 MB (11.18 MiB), inline JavaScript and CSS, no network request, no `fetch`, no
external font, no `localStorage`, no dialog; open it by double-clicking. It shows the 1 m lidar hillshade of the domain box (lit from the
north-west; a 1 m hillshade fits under the cap, so the 2 m fallback is not used), with pan (drag), zoom (wheel and + / − / fit buttons), a scale
bar and a north arrow, and the layers of decision 2.7 (each with a checkbox and a plain-words legend line): the mapped heads (orange triangles,
numbered on hover, a red ring on the two wrong-hollow picks); the finder's heads at the current threshold (filled where paired, open where extra,
a thin line to the pick); each pick's crossing along its hollow (purple square, joined to the pick along the path); the coarse flow lines
carrying at least a chosen area (default 2,000 m²); the 1 m valley axes; M&D's traced channels, the study area (dashed), the domain outline and
the TIGER roads; the snapped and the translation-shifted picks (off by default). Controls: a threshold slider (100 to 5,000 m², log scale) with
buttons for 876 m² (876.27, the Addendum 21 value) and the variant's own median; a tolerance slider (10 to 50 m); a selector with nine of the 32
variants (the base case, the best variant by pooled share found, and the eight 12 m variants; the 9 and 6 m variants did not fit under the
12 MB cap and are in Appendix F). Heads and the one-to-one matching are recomputed in the page from the embedded arrays (receiver index, T, M, A,
inside mask; `a24_core.js` implements the Hungarian assignment with the Python's rule: pairs beyond the tolerance cost a large constant, so the
count within the tolerance is maximised first and the total distance second) whenever a control changes, with the live counts (heads, matched,
missed, extra, share found, share real). Clicking a pick opens the side panel (number, coordinates, the 1 m and 12 m statistics at the pick,
lateral offset, wrong-hollow flag, signed distance at 876 m² and at the variant's own median and at the current threshold, the matched head and
its distance) with the profile plot of T and M along the hollow against distance from the divide, the threshold as a horizontal line and the
pick marked; the sortable pick table below the map centres the map on a clicked row; "Copy pick table as CSV" uses the clipboard inside the
click handler and shows a refusal in the page.

**Built-in check.** On load, at 876 m² and 25 m on the base case, the page computes 86 heads, 18 matched, 68 extra and shows "Check: matches
Addendum 23 (86 / 18 / 68)". The Python side asserts the same numbers from the embedded float32 arrays before writing the file (and 137 / 27 /
110 at 627 m²); the page's code run in Node (`a24_node_check.js`, Node 25.3.0) reproduces the Python matching (heads, matched, extra and the
total matched distance) at five thresholds × three tolerances, 15 of 15.

**Browser test (decision 2.7 "Testing").** Rendered in headless Chromium through Playwright inside the Microsoft Playwright container (`playwright-python-v1.40.0-focal.sif`, run with Apptainer on a `serc` compute node; browser 120.0.6099.28); no Chromium could be installed in the user environment itself because the cluster's glibc 2.17 predates the builds Playwright ships. Results:

| viewport | built-in check | console errors | network requests | counts at 876 m², 25 m, base case | pick selected (panel open) | CSV button |
|---|---|---|---|---|---|---|
| 1400x900 | Check: matches Addendum 23 (86 / 18 / 68) | 0 | 0 | heads 86 · matched 18 · missed 46 · extra 68 · share found 0.28 · share real 0.21 | pick 1 (yes) | the browser refused the clipboard: NotAllowedError: Write permission denied. |
| 400x800 | Check: matches Addendum 23 (86 / 18 / 68) | 0 | 0 | heads 86 · matched 18 · missed 46 · extra 68 · share found 0.28 · share real 0.21 | pick 1 (yes) | the browser refused the clipboard: NotAllowedError: Write permission denied. |

The threshold buttons, the tolerance slider, the variant selector and the table sort were exercised in the same session (counts at the self-consistent threshold: heads 137 · matched 27 · missed 37 · extra 110 · share found 0.42 · share real 0.20; at 40 m: heads 137 · matched 43 · missed 21 · extra 94 · share found 0.67 · share real 0.31). The four screenshots (1400 × 900 and 400 × 800, default view and with a pick selected) are figure 6 and were looked at. Viewer build: 11.72 MB, hillshade 1 m (626 kB), 9 variants embedded; Node check 15 of 15 passed.

At 400 × 800 the controls fill the first screen and the map, the side panel and the table are reached by scrolling (figure 6); the page has no fixed layout, so it also reflows at intermediate widths. The clipboard button is refused by headless Chromium ("Write permission denied") and the page shows that refusal; in a normal browser it copies.

## 9. What this means for a channel-head test of the models

**Observation.** On the real lidar the 12 m method's heads are not scattered around the mapped heads; they sit a median 27–36 m below them,
with a spread equal to the one the M&D Table 1 heads imply (interquartile width 41 m against 42 m) and ordered by each head's own area × slope²
(rank correlation 0.70–0.75). The picks are on the 12 m flow lines (median 9 m), in the right hollows (62 of 64), and the map is registered
(3.8 m). Setting the threshold on the quantity the finder actually compares removes the bias but multiplies the heads by five. Across 32 block
sizes, offsets and routings the finder moves along one trade-off between share found and share real and never approaches 0.6 / 0.5.

**Interpretation.** A one-to-one test at 25 m has a ceiling near 0.57 even with perfect data and an unbiased finder (the planner's reading,
reproduced), and the 12 m method on the real landscape sits at 0.28–0.38 because its calibration statistic (a neighbourhood maximum) is not
its test statistic (a path value). That is a property of the method, so the models, run through the same method, inherit it: the Addendum 23
ratios (split models 0.72–0.89 × the lidar's share found, AD 0.17 ×) compare each model's bias and scatter against the lidar's, not against
the mapped heads. A fair channel-head comparison would rate each surface by the signed-distance distribution of section 5 (its centre and its
spread along each mapped head's hollow, and the number of extra heads at a fixed threshold) rather than by one-to-one counts at 25 m, or would
use a tolerance of 50 m, where the lidar's own crossing is within reach for 0.56–0.64 of the heads (and the whole-domain matching at 876 m²
pairs 45 of 64 picks with 86 heads, share real 0.52). Neither is pre-registered, and both are Steve's call.

## 10. Decisions needed

1. **The head test's form.** Keep the Addendum 23 position (no channel-head test; head maps as supporting evidence), or re-base the test on
   the signed-distance distribution along each mapped head's hollow (centre, spread, extra heads) at 876 m², with the lidar as the reference;
   or raise the tolerance to 50 m with the bias stated. I recommend the signed-distance form if a head test is carried at all, since it
   separates bias from scatter and does not depend on the one-to-one competition.
2. **The pick-statistic window.** The Addendum 23 report describes the 12 m reference's pick statistic as "the pick's 3 × 3 block" while its
   code used the 5-cell cross (section 3). The Addendum 23 numbers (627 m², 0.38 / 0.16) stand as computed; the description should be corrected
   in that report's Appendix E and section 5 if it is cited. The Addendum 21 value (876 m², the Addendum 21 rule on the full-site lattice) is
   unaffected.
3. **The threshold's definition for the models.** If the split models keep the 876 m² rule, the bias of section 5 applies to every surface
   through the same method and cancels in the ratios; if a method-consistent threshold (the median upstream maximum at the picks' cells,
   285 m² on the lidar) were used instead, the networks would be five times denser and every fit would change. I recommend keeping 876 m² and
   stating the bias.
4. **The viewer's publication.** The HTML is committed and can be published unchanged as a private page; the planner should confirm the
   sandboxed frame renders the 11.7 MB file (section 8).
5. Nothing is merged or tagged.

## 11. Appendices

### A. Rules and verdicts (directive section 7)

| reading | rule | value | result |
| --- | --- | --- | --- |
| S-1, scatter explains most of the misses | at 876 m² on the base case: share of picks whose own crossing is within 25 m ≤ 0.57 + 0.15, and median \|signed distance\| ≤ 1.5 × 22 m | 0.31 (holds); 38.5 m against 33 m (fails) | **fails** (on the median clause; the distribution is biased downslope, not merely scattered) |
| R-1, routing or pick placement is a material cause | wrong-hollow share ≥ 0.15, or snapping raises the share found at 25 m by ≥ 0.15 | 0.03 (2 of 64); +0.016 at 876 m², +0.047 at 627 m² | **fails** |
| G-1, the registration is materially off | fitted translation ≥ 10 m with its 95 % interval excluding zero | 3.8 m; east −5.4 to +30.6 m, north −27.5 to +5.3 m | **fails** |
| H-A, a usable finder exists | a variant with share found ≥ 0.6 and share real ≥ 0.5 at 25 m in both test halves | 0 of 32 (0 with snapped picks); best share found 0.84 at 0.06 real | **fails** |

### B. The checks

- Base case against Addendum 23: the 12 m products recomputed here from the domain lidar equal the `surfaces12.npz` lidar arrays (M, A, FD,
  inside mask) and give 86 heads, 18 matched, 68 extra at 876.27 m² and 25 m (and the same at 876.0 m²).
- Table 1: the planner's transcription equals the Addendum 16 one in every row; OCR check passes for every row.
- The viewer: the float32 arrays reproduce 86 / 18 / 68 and 137 / 27 / 110; the Node run of the page's code reproduces the Python matching 15 of 15.

### C. Run ids, inputs and checksums

- Run directory `$GROUP_HOME/lemcvt_results/20261130T224654Z_a24_ttv_head_finder_diagnostics/`: `parta/` (parta.json, parta.npz: the base-case
  arrays, the smoothed 1 m routing, every pick's profile and 1 m path), `georef/` (georef.json, georef.npz, md_channels_polylines_rc.npy),
  `variants/` (variants.json and one npz per variant), `post/` (metrics.json, tables.md, captions.json), `viewer/` (build.json, viewer_check.json,
  node_check.json, playwright.json); every job wrote a `job.json`.
- Addendum 23 run (the domain, picks, polygon, roads, the lidar 12 m products, the 1 m candidates' pick statistics):
  `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/`; Addendum 21 run (the full-site 12 m lattice
  arrays): `$GROUP_HOME/lemcvt_results/20261123T184712Z_a21_ttv_channel_head_test/grid12/`; Addendum 16 run (the Table 1 transcription):
  `$GROUP_HOME/lemcvt_results/20261118T185206Z_a16_tile_finish/md_georef/md1989_table1.csv`.
- M&D georeference: `$GROUP_HOME/lemcvt_results/20261118T160326Z_a15_stage_b/md_georef/md1989_fig3.gpkg` (`study_area`, `channels`,
  `channel_heads`, `ground_control`).
- Steve's heads: `data/ttv/ttv_heads_manual_steve_20261119.csv`, sha256 ac87de3d4ca1f479e6eb2ceda2fedb033740b3d8f37186fd267329d5e4e702b6
  (checked in code before use; the 64 picks' 1 m cells equal the Addendum 23 record).
- The M&D (1989) PDF in `papers/` (never committed) for the Table 1 OCR check.
- Git: every job ran at 3e7661d with this addendum's scripts in the working tree (`git=3e7661d` in every job log).

### D. Slurm accounting

| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |
|---|---|---|---|---|---|---|---|---|
| 54226708 | a24_parta | COMPLETED | 00:01:23 | 01:30:00 | 1 | 0.023 | 1765432K | Part A: Table 1, the two medians, lateral offsets, wrong-hollow, snapping, profiles, signed distances |
| 54226959 | a24_georef | COMPLETED | 00:02:09 | 02:00:00 | 1 | 0.036 | 865836K | the georeference: valley axes, traced-channel distances, translation and similarity fits, bootstraps, shifted picks |
| 54226965 | a24_variants | COMPLETED | 00:00:59 | 02:00:00 | 1 | 0.016 | 480848K | the 32 variants (estimate 0.5 core-h printed before the array) |
| 54228540 | a24_post | COMPLETED | 00:00:50 | 01:00:00 | 1 | 0.014 | 1886648K | a24_post (post, figs, viewer build, node check) |
| 54228541 | a24_browser | FAILED | 00:19:16 | 01:30:00 | 2 | 0.642 | 4527420K | a24_browser (afterok:54228540; apptainer pull + playwright test) |
| 54229310 | a24_figs | FAILED | 00:00:29 | 00:20:00 | 1 | 0.008 | 1659068K | a24_figs (figure 1 inset and figure 2 annotation layout) |
| 54230156 | a24_figs | COMPLETED | 00:00:32 | 00:20:00 | 1 | 0.009 | 2268516K | a24_figs (figure 2 legend; the previous figs job script had a dangling if and exited 2 after writing the figures) |
| 54231114 | a24_figs | COMPLETED | 00:00:28 | 00:20:00 | 1 | 0.008 | 1659164K | a24_figs (figure 2 legend and annotations, second pass) |
| 54233519 | a24_browser | FAILED | 00:00:15 | 00:40:00 | 2 | 0.008 | 36176K | a24_browser (second run: the image is cached; the container's /usr/bin/python3 with a clean environment; the first run resolved python3 to the host's miniconda through the bound home) |
| 54234229 | a24_browser | FAILED | 00:00:44 | 00:40:00 | 2 | 0.024 | 489004K | a24_browser (third run: the image's Chromium with the playwright 1.40.0 Python package installed into scratch by the container's pip; the image does not carry the package on its system python) |
| 54234663 | a24_browser | FAILED | 00:02:14 | 00:40:00 | 2 | 0.074 | 960464K | a24_browser (fourth run: version-check line fixed; package already in scratch) |
| 54235114 | a24_browser | FAILED | 00:02:13 | 00:40:00 | 2 | 0.074 | 685604K | a24_browser (fifth run: the test now records page errors when the check flag never appears) |
| 54235752 | a24_viewer | COMPLETED | 00:00:35 | 00:30:00 | 1 | 0.010 | 1323168K | a24_viewer (rebuild: non-finite floats written as null, allow_nan=False; node check) |
| 54235755 | a24_browser | FAILED | 00:00:25 | 00:40:00 | 2 | 0.014 | 1222500K | a24_browser (sixth run, afterok:54235752) |
| 54236780 | a24_browser | COMPLETED | 00:00:25 | 00:40:00 | 2 | 0.014 | 1197400K | a24_browser (seventh run: clean rerun after fixing the summary print for Python 3.8) |

Core-hours used (sacct CPU time): **0.97** against the directive's ≤ 10; largest single submission 3.0 core-h of limits (the first browser job, 2 CPUs × 1.5 h); no submission over 300 core-hours; limits at most 2 × the estimate where an estimate existed (the compute jobs were given 1–2 h limits against runtimes of 1–2 minutes because no pilot was run for them, which is stated here). 15 submissions, no job array.

### E. State check, decisions as applied, deviations

**At the start (2026-11-30 14:40 PST, sh04-ln01).** `v2.3-tiles` = `origin` = 3e7661d (the Addendum 23 report); working tree clean apart from
untracked files of earlier sessions and this directive; no job running; `/etc/agents/AGENTS.md` and its Slurm, storage, software and policy topic
files read. No package code is changed, so the full test suite was not run; `ruff` is clean on every new script. The directive and the repo did
not disagree anywhere that required a stop; one internal inconsistency of the directive is resolved and stated (item 7 below).

**Decisions as applied.** Every choice the directive left open (the same list heads `a24_common.py`):

1. **Positions** follow Addendum 23: a pick at its 1 m cell, a coarse cell at (off + b R + b/2, off + b C + b/2), which is (12 R + 6, 12 C + 6)
   for the base case; distances in metres on the 1 m lattice. This is what reproduces 86 / 18 / 68.
2. **The pick statistic** of the 12 m method is what the Addendum 23 code did: the largest T over the pick's cell and its four edge neighbours
   (the 5-cell cross). Section 3 reports the 3 × 3 block and the Addendum 21 rule beside it; the cross stays the method's statistic everywhere
   else, including every variant of section 7.
3. **Lateral offset:** Euclidean distance from the pick's 1 m cell to the nearest coarse cell centre with A ≥ 2,000 m² (1,000 m² as the
   sensitivity).
4. **Wrong-hollow:** the 1 m path is the D8 of the lidar smoothed with a NaN-aware Gaussian of σ = 6 m, pit-filled, routed with the domain edge
   as outlets (Addendum 23 candidate 3); over the first 100 m of that path, each 1 m path cell's distance to the coarse path (cell centres joined
   by straight segments) is taken; wrong-hollow if the median exceeds 24 m or the two paths' end cells are more than 24 m apart.
5. **Snapping:** among the coarse flow-line cells (A ≥ 2,000 m²) within 30 m of the pick, those whose along-flow coordinate puts the pick beside
   the cell (|along| ≤ half the cell's step to its receiver) are candidates; the pick moves to the one with the smallest perpendicular distance if
   it is ≤ 15 m.
6. **The hollow profile:** up the largest-area donor chain to a cell with no donor, down the D8 for 300 m; T and M are the lattice values; the
   crossing is the first cell from the divide whose M reaches the threshold; a profile with no such cell would be "no crossing" (none occurred).
7. **The predicted signed distance** uses the observed convention (positive = crossing upslope): L − L √(C ÷ T_pick), with T_pick the method's
   own statistic at the pick. The directive writes L √(C ÷ T) − L, which is the crossing's position measured downslope and has the opposite sign;
   the sign is flipped so that both axes of figure 3 mean the same thing.
8. **The Table 1 ideal's signed version** (figure 2's line) is L − L_pred, positive when T is above the median.
9. **The georeference:** the valley threshold is the lidar's mean + 2 sd of contour curvature at σ = 5 m over the domain (recomputed, 0.1560, the
   Addendum 23 value); thinning by Zhang–Suen in numpy (scikit-image is not in the environment); the traced channels are the gpkg `channels`
   pieces clipped to the polygon and sampled every 2 m; distances by the Euclidean distance transform of the axis mask, interpolated linearly;
   the translation by a grid search (±40 m at 1 m) then Nelder–Mead; the similarity transform by Nelder–Mead from it; the bootstrap unit is the
   connected channel tree (67), with the per-piece bootstrap as a sensitivity; the pick-to-head distance uses the gpkg `channel_heads` layer.
   G-1's "interval excludes zero" is read per component (east or north).
10. **Variants:** lattice offsets k/4 of a block rounded half up to whole cells (6 m: 0, 2, 3, 5; 9 m: 0, 2, 5, 7; 12 m: 0, 3, 6, 9; 18 m: 0, 5, 9,
    14), the same shift in x and y; the D-infinity variant uses the Tarboton area of the filled block-mean surface as A, the slope to the D8
    donor with the largest D-infinity area, and the D8 for the upstream maximum, the donors and every path. The variant's median |signed
    distance| is at its own median over all 64 picks; its two-half shares at the calibration half's median.
11. **The viewer** embeds the base case, the best variant and the 12 m variants (9 of 32; the 9 and 6 m variants would exceed the cap) with
    float32 arrays, checked against the float64 Python result at both thresholds; the 1 m hillshade as a JPEG of 626 kB.
12. **Cost.** Expected ≤ 10 core-hours; used 0.97, of which 0.64 was the one-time pull of the Playwright container image and 0.08 the diagnostics themselves (Appendix D). The estimate for the variant array (0.5 core-h) was printed before it ran.

**The browser test took seven submissions** (Appendix D): the first run resolved `python3` to the host's miniconda through the bound home directory; the image does not carry the Playwright Python package on its system interpreter (installed into scratch with the container's pip); a version-check line; the test then found a real defect in the page (non-finite floats written as `NaN` in the embedded JSON, which the browser's parser rejects; fixed and the viewer rebuilt, 54235752); and a summary print that needed Python 3.9. The run of record is 54236780.

**Added, labelled as such:** the third threshold of section 5 (the median upstream maximum at the picks' own cells), the per-piece bootstrap,
the similarity transform's median, and the sensitivity of the Table 1 check to the Addendum 16 transcription. **Deviations:** none; every item
of the directive's sections 2–5 was run. The browser test's environment is stated in section 8.

### F. Machine-generated tables (`post/tables.md`, verbatim; headings demoted)

#### Readings (directive section 7)

| reading | rule | value | result |
|---|---|---|---|
| S-1, scatter explains most of the misses | share of picks with their own crossing within 25 m ≤ ideal 0.57 + 0.15; median |signed distance| ≤ 1.5 × 22 m | 0.31 (ok: True); 38.5 m (ok: False) | fails |
| R-1, routing or pick placement is a material cause | wrong-hollow share ≥ 0.15, or snapping raises share found at 25 m by ≥ 0.15 | wrong-hollow 0.031; snap gain +0.016 (876) / +0.047 (self) | fails |
| G-1, the registration is materially off | fitted translation ≥ 10 m and its 95 % interval excludes zero | |t| 3.8 m; dx 95 % -5.4 to 30.6, dy -27.5 to 5.3 | fails |
| H-A, a usable finder exists | a variant with both test halves share found ≥ 0.6 and share real ≥ 0.5 at 25 m | 0 of 32 accepted (0 with snapped picks); best by pooled found: b6_o3_dinf (0.84 / 0.06) | fails |


#### The loss budget at 876 m² on the base case (share of the 64 mapped heads)

| step | share | count | what is lost between this step and the next |
|---|---|---|---|
| 1. the Table 1 ideal within 25 m | 0.57 (recomputed 0.57) | – | natural scatter of the head statistic, as the 12 m grid places the crossing |
| 2. the pick's own hollow crossing within 25 m | 0.31 | 20 of 64 | picks whose 12 m flow line is not their hollow (wrong-hollow) |
| 3. the same after removing wrong-hollow picks | 0.30 | 19 of 64 | competition from extra heads in the one-to-one pairing |
| 4. the one-to-one share found (Addendum 23) | 0.28 | 18 of 64 | – |


#### M&D Table 1: area × tan²(slope) at the 63 heads, and the idealised along-hollow offset

| quantity | planner | here |
|---|---|---|
| median_T_m2 | 1500.00 | 1500.00 |
| q25_m2 | 1052.00 | 1052.07 |
| q75_m2 | 2184.00 | 2183.68 |
| share_within_1.5 | 0.60 | 0.60 |
| offset_median_m | 22.00 | 21.71 |
| offset_share_12m | 0.33 | 0.33 |
| offset_share_25m | 0.57 | 0.57 |


Percentiles of T (m²): 5th 805, 25th 1,052, 50th 1,500, 75th 2,184, 95th 2,977; range 590–3,481. Share within a factor 1.25 / 1.5 / 2 of the median: 0.33 / 0.60 / 0.90. |offset|: median 21.7 m, mean 23.3 m, ≤ 12 m 0.33, ≤ 25 m 0.57, ≤ 50 m 0.92. Rows differing from the Addendum 16 transcription: none; OCR check against the scan: rows whose (area, length) are not on one text line [], slope not in the text [].


#### The two pick medians: lattice × pick-statistic window × pick count (median area × slope² at the picks, m²)

| 12 m lattice | pick statistic | 64 picks (n finite) | 61 picks on tiles |
|---|---|---|---|
| full-site (origin 529495 / 4198505) | T at the largest-area cell of the 3 × 3 block (Addendum 21) | 876 (64) | 859 (61) |
| full-site (origin 529495 / 4198505) | largest T over the cell and its 4 edge neighbours (what the Addendum 23 code did) | 694 (64) | 693 (61) |
| full-site (origin 529495 / 4198505) | largest T over the 3 × 3 block | 933 (64) | 929 (61) |
| full-site (origin 529495 / 4198505) | T at the pick's own cell | 311 (60) | 313 (57) |
| domain box (origin 539160 / 4191578; shifted 5 cells east, 3 cells south of the full-site lattice) | T at the largest-area cell of the 3 × 3 block (Addendum 21) | 725 (64) | 718 (61) |
| domain box (origin 539160 / 4191578; shifted 5 cells east, 3 cells south of the full-site lattice) | largest T over the cell and its 4 edge neighbours (what the Addendum 23 code did) | 627 (64) | 626 (61) |
| domain box (origin 539160 / 4191578; shifted 5 cells east, 3 cells south of the full-site lattice) | largest T over the 3 × 3 block | 784 (64) | 780 (61) |
| domain box (origin 539160 / 4191578; shifted 5 cells east, 3 cells south of the full-site lattice) | T at the pick's own cell | 239 (62) | 230 (59) |


Addendum 21's 876 m² is the full-site lattice with the Addendum 21 rule on 64 picks (876.3 here); Addendum 23's 627 m² is the box lattice with the 5-cell cross on 64 picks (627.4 here). Per pick, the cross picks a different cell than the Addendum 21 rule for 48 of 64 picks on the box lattice (43 on the full-site lattice). Median per-pick ratios: box cross ÷ full-site Addendum 21 rule 0.878; box Addendum 21 rule ÷ full-site Addendum 21 rule 0.877; box cross ÷ box Addendum 21 rule 1.000.


#### Where the picks sit relative to the 12 m flow lines (base case)

| flow lines carrying at least | lateral offset 5th / 25th / 50th / 75th / 95th (m) | share ≤ 6 m | share ≤ 12 m | share ≤ 25 m |
|---|---|---|---|---|
| 2,000 m² | 2.0 / 5.3 / 9.1 / 15.0 / 25.3 | 0.31 | 0.66 | 0.94 |
| 1,000 m² | 2.0 / 4.4 / 6.3 / 9.1 / 13.5 | 0.44 | 0.88 | 0.98 |


Wrong-hollow picks: 2 of 64 (share 0.031): 0 by the 100 m median separation (> 24 m), 2 by a different outlet (end cells > 24 m apart); picks [36, 37]. Median separation of the two paths over the first 100 m: 5th / 25th / 50th / 75th / 95th 1.0 / 2.0 / 2.1 / 4.0 / 8.1 m. 64 of the 64 1 m paths and 62 of the 64 coarse paths end within 24 m of one of the four fixed outlets.


Snapping: 46 of 64 picks moved to a flow-line cell (median move 6.4 m).


#### One-to-one matching, picks as mapped and snapped (base case; matched of 64 / heads)

| threshold | heads | 10 m (as mapped / snapped) | 15 m (as mapped / snapped) | 20 m (as mapped / snapped) | 25 m (as mapped / snapped) | 30 m (as mapped / snapped) | 40 m (as mapped / snapped) | 50 m (as mapped / snapped) | snap gain in share found at 25 m |
|---|---|---|---|---|---|---|---|---|---|
| 876 m² (field) | 86 | 4 / 3 | 9 / 8 | 14 / 15 | 18 / 19 | 25 / 30 | 37 / 41 | 45 / 45 | +0.016 |
| 627 m² (self-consistent) | 137 | 7 / 6 | 13 / 14 | 18 / 21 | 27 / 30 | 35 / 38 | 43 / 45 | 49 / 50 | +0.047 |


#### Signed distance along each hollow from the mapped head to the threshold crossing (positive: crossing upslope of the mapped head)

| profile start | threshold | median (m) | 25th to 75th | mean | median |signed| | share within 12 m | within 25 m | within 50 m | no crossing | sign test + / − (p) | Spearman predicted vs observed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| from the pick's cell | 876 m² | -36.0 | -65.7 to -17.0 | -41.4 | 38.5 | 0.08 | 0.31 | 0.56 | 0 | 8 / 55 (p 9.8e-10) | 0.70 (p 1.5e-10) |
| from the pick's cell | 627 m² | -26.5 | -53.0 to -12.0 | -25.8 | 35.0 | 0.14 | 0.38 | 0.64 | 0 | 11 / 49 (p 7.6e-07) | 0.75 (p 7.3e-13) |
| from the snapped cell | 876 m² | -35.0 | -57.9 to -9.0 | -31.8 | 41.0 | 0.11 | 0.28 | 0.56 | 0 | 13 / 48 (p 7.7e-06) | 0.69 (p 3.5e-10) |
| from the snapped cell | 627 m² | -12.0 | -45.9 to 24.0 | -9.2 | 32.5 | 0.23 | 0.39 | 0.66 | 0 | 21 / 37 (p 4.8e-02) | 0.71 (p 5.0e-11) |
| from the pick's cell | 285 m² (added: median M at the pick cells) | -12.0 | -29.0 to 18.7 | – | 26.5 | 0.22 | 0.50 | 0.69 | 0 | 23 / 33 (p 2.3e-01) | – |


The Table 1 ideal (signed): median 0.0 m, 25th to 75th -17.3 to 24.2 (width 41.6 m), median |offset| 21.7 m, within 25 m 0.57. Observed at 876 m²: IQR width 48.7 m (1.17 × the ideal), median |signed| 1.77 × the ideal, observed − predicted median -26.3 m; at the self-consistent threshold: IQR width 41.0 m (0.99 ×), median |signed| 1.61 ×, observed − predicted median -31.3 m. Share of picks predicted positive (statistic above the threshold): 0.34 at 876, 0.50 at self; observed positive 0.12 and 0.17. Cell-consistent threshold (added sensitivity): 465 heads in the domain and polygon, matched one-to-one at 25 m 40 of 64 (425 extra).


#### The georeference

Addendum 15 control: 13 points (affine (least squares), Addendum 15 section 2.2), RMS 9.5 m, maximum 19.3 m.

Valley axes: contour curvature of the lidar smoothed at σ = 5 m above 0.1560 m⁻¹ (Addendum 23: 0.1560); 32,635 valley cells (share 0.0104 of the domain), thinned to 9,535 axis cells. Traced channels inside the polygon: 9,500 pieces, 31,079 m, 27,921 samples every 2 m, 67 trees.

| quantity | before | after the translation |
|---|---|---|
| distance to the nearest axis cell, 5th / 25th / 50th / 75th / 95th (m) | 1.7 / 8.4 / 29.5 / 72.3 / 143.5 | 1.8 / 9.4 / 29.2 / 71.6 / 143.7 |
| share within 5 m / 10 m | 0.14 / 0.29 | 0.13 / 0.26 |


Fitted translation: dx +1.7 m east, dy -3.4 m north (|t| 3.8 m), median distance 29.5 → 29.2 m. Bootstrap over the 67 trees (1000 draws): dx 95 % -5.4 to +30.6 m, dy -27.5 to +5.3 m, |t| 1.0 to 42.7 m; over the 9,500 pieces (200 draws, sensitivity): dx -3.6 to +9.0, dy -6.3 to +1.0 m. Similarity transform: dx +3.5, dy -4.1 m, rotation -0.079°, scale 0.9801, median distance 27.8 m.


Picks against M&D's traced heads (77 digitised upstream ends; 61 without the continuation flag): distance to the nearest head 5th / 25th / 50th / 75th / 95th 7.0 / 37.6 / 61.5 / 84.8 / 115.7 m (to the 61: median 67.1 m); share ≤ 10 / 25 / 50 m 0.09 / 0.12 / 0.39; median vector pick − head (east, north) -11.3, +9.8 m; 8 of the 77 M&D heads have a pick within 25 m.


#### Matching with every pick shifted by the fitted translation (sensitivity only; matched of 64)

| threshold | heads | 10 m (as mapped / shifted) | 15 m (as mapped / shifted) | 20 m (as mapped / shifted) | 25 m (as mapped / shifted) | 30 m (as mapped / shifted) | 40 m (as mapped / shifted) | 50 m (as mapped / shifted) |
|---|---|---|---|---|---|---|---|---|
| 876 m² | 86 | 4 / 5 | 9 / 10 | 14 / 15 | 18 / 15 | 25 / 25 | 37 / 37 | 45 / 45 |
| 627 m² | 137 | 7 / 5 | 13 / 11 | 18 / 18 | 27 / 23 | 35 / 33 | 43 / 44 | 49 / 50 |


#### Block size, lattice offset and routing: the 32 variants (two-half test at 25 m; threshold = the calibration half's median)

| code | block (m) | lattice shift (m) | routing | median at the 64 picks (m²) | set on TTV2 → tested on TTV1 + TTV3: found / real | set on TTV1 + TTV3 → tested on TTV2: found / real | pooled found / real | snapped picks: found (TTV1 + TTV3 / TTV2) | median |signed distance| (m) | no crossing | accepted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b6_o0_d8 | 6 | 0 | D8 | 410 | 0.63 / 0.07 | 0.38 / 0.15 | 0.49 / 0.09 | 0.63 / 0.38 | 30.0 | 0 | no |
| b6_o0_dinf | 6 | 0 | D∞ | 316 | 0.89 / 0.05 | 0.79 / 0.09 | 0.84 / 0.06 | 0.93 / 0.79 | 24.0 | 0 | no |
| b6_o1_d8 | 6 | 2 | D8 | 366 | 0.56 / 0.07 | 0.47 / 0.16 | 0.51 / 0.09 | 0.67 / 0.47 | 25.5 | 0 | no |
| b6_o1_dinf | 6 | 2 | D∞ | 359 | 0.85 / 0.05 | 0.68 / 0.11 | 0.75 / 0.07 | 0.85 / 0.71 | 24.0 | 0 | no |
| b6_o2_d8 | 6 | 3 | D8 | 321 | 0.74 / 0.06 | 0.47 / 0.16 | 0.59 / 0.08 | 0.81 / 0.47 | 26.0 | 0 | no |
| b6_o2_dinf | 6 | 3 | D∞ | 338 | 0.96 / 0.04 | 0.71 / 0.10 | 0.82 / 0.06 | 0.96 / 0.74 | 25.5 | 0 | no |
| b6_o3_d8 | 6 | 5 | D8 | 313 | 0.70 / 0.06 | 0.44 / 0.17 | 0.56 / 0.09 | 0.70 / 0.44 | 25.5 | 0 | no |
| b6_o3_dinf | 6 | 5 | D∞ | 329 | 0.89 / 0.05 | 0.79 / 0.09 | 0.84 / 0.06 | 0.89 / 0.79 | 24.7 | 0 | no |
| b9_o0_d8 | 9 | 0 | D8 | 507 | 0.56 / 0.10 | 0.41 / 0.25 | 0.48 / 0.14 | 0.52 / 0.50 | 27.0 | 0 | no |
| b9_o0_dinf | 9 | 0 | D∞ | 504 | 0.81 / 0.08 | 0.62 / 0.15 | 0.70 / 0.10 | 0.81 / 0.56 | 27.0 | 0 | no |
| b9_o1_d8 | 9 | 2 | D8 | 487 | 0.59 / 0.11 | 0.38 / 0.18 | 0.48 / 0.13 | 0.59 / 0.38 | 27.0 | 0 | no |
| b9_o1_dinf | 9 | 2 | D∞ | 531 | 0.81 / 0.09 | 0.59 / 0.13 | 0.69 / 0.10 | 0.81 / 0.56 | 26.2 | 0 | no |
| b9_o2_d8 | 9 | 5 | D8 | 515 | 0.63 / 0.10 | 0.29 / 0.17 | 0.44 / 0.12 | 0.59 / 0.29 | 33.4 | 0 | no |
| b9_o2_dinf | 9 | 5 | D∞ | 561 | 0.70 / 0.08 | 0.53 / 0.12 | 0.61 / 0.09 | 0.70 / 0.53 | 27.0 | 0 | no |
| b9_o3_d8 | 9 | 7 | D8 | 531 | 0.44 / 0.09 | 0.32 / 0.21 | 0.38 / 0.13 | 0.37 / 0.35 | 28.9 | 0 | no |
| b9_o3_dinf | 9 | 7 | D∞ | 559 | 0.81 / 0.08 | 0.62 / 0.16 | 0.70 / 0.11 | 0.74 / 0.62 | 30.7 | 0 | no |
| b12_o0_d8 | 12 | 0 | D8 | 627 | 0.48 / 0.14 | 0.29 / 0.20 | 0.38 / 0.16 | 0.52 / 0.32 | 35.0 | 0 | no |
| b12_o0_dinf | 12 | 0 | D∞ | 707 | 0.70 / 0.12 | 0.44 / 0.16 | 0.56 / 0.13 | 0.70 / 0.50 | 29.0 | 0 | no |
| b12_o1_d8 | 12 | 3 | D8 | 621 | 0.56 / 0.14 | 0.41 / 0.30 | 0.48 / 0.19 | 0.56 / 0.38 | 36.0 | 0 | no |
| b12_o1_dinf | 12 | 3 | D∞ | 658 | 0.67 / 0.11 | 0.47 / 0.14 | 0.56 / 0.12 | 0.59 / 0.50 | 35.0 | 0 | no |
| b12_o2_d8 | 12 | 6 | D8 | 677 | 0.63 / 0.23 | 0.41 / 0.27 | 0.51 / 0.25 | 0.48 / 0.38 | 31.5 | 0 | no |
| b12_o2_dinf | 12 | 6 | D∞ | 741 | 0.74 / 0.14 | 0.41 / 0.17 | 0.56 / 0.15 | 0.67 / 0.41 | 26.5 | 0 | no |
| b12_o3_d8 | 12 | 9 | D8 | 702 | 0.44 / 0.17 | 0.32 / 0.24 | 0.38 / 0.20 | 0.44 / 0.35 | 33.9 | 0 | no |
| b12_o3_dinf | 12 | 9 | D∞ | 768 | 0.63 / 0.12 | 0.44 / 0.17 | 0.52 / 0.14 | 0.59 / 0.41 | 31.5 | 0 | no |
| b18_o0_d8 | 18 | 0 | D8 | 879 | 0.41 / 0.23 | 0.24 / 0.19 | 0.31 / 0.21 | 0.33 / 0.24 | 43.5 | 0 | no |
| b18_o0_dinf | 18 | 0 | D∞ | 887 | 0.56 / 0.13 | 0.18 / 0.11 | 0.34 / 0.12 | 0.41 / 0.18 | 39.7 | 0 | no |
| b18_o1_d8 | 18 | 5 | D8 | 847 | 0.22 / 0.12 | 0.26 / 0.26 | 0.25 / 0.18 | 0.15 / 0.21 | 43.5 | 0 | no |
| b18_o1_dinf | 18 | 5 | D∞ | 881 | 0.56 / 0.13 | 0.32 / 0.15 | 0.43 / 0.14 | 0.41 / 0.29 | 36.0 | 0 | no |
| b18_o2_d8 | 18 | 9 | D8 | 798 | 0.52 / 0.16 | 0.12 / 0.12 | 0.30 / 0.15 | 0.48 / 0.15 | 43.5 | 0 | no |
| b18_o2_dinf | 18 | 9 | D∞ | 980 | 0.33 / 0.10 | 0.26 / 0.16 | 0.30 / 0.12 | 0.26 / 0.26 | 43.5 | 0 | no |
| b18_o3_d8 | 18 | 14 | D8 | 835 | 0.48 / 0.22 | 0.21 / 0.17 | 0.33 / 0.20 | 0.41 / 0.21 | 43.5 | 0 | no |
| b18_o3_dinf | 18 | 14 | D∞ | 972 | 0.37 / 0.10 | 0.26 / 0.16 | 0.31 / 0.12 | 0.41 / 0.29 | 36.0 | 0 | no |


#### Spread over the four lattice offsets, per block size and routing (pooled shares at 25 m)

| block (m) | routing | share found min–max | share real min–max | median |signed distance| min–max (m) |
|---|---|---|---|---|
| 6 | D8 | 0.49–0.59 | 0.08–0.09 | 25.5–30.0 |
| 6 | D∞ | 0.75–0.84 | 0.06–0.07 | 24.0–25.5 |
| 9 | D8 | 0.38–0.48 | 0.12–0.14 | 27.0–33.4 |
| 9 | D∞ | 0.61–0.70 | 0.09–0.11 | 26.2–30.7 |
| 12 | D8 | 0.38–0.51 | 0.16–0.25 | 31.5–36.0 |
| 12 | D∞ | 0.52–0.56 | 0.12–0.15 | 26.5–35.0 |
| 18 | D8 | 0.25–0.33 | 0.15–0.21 | 43.5–43.5 |
| 18 | D∞ | 0.30–0.43 | 0.12–0.14 | 36.0–43.5 |


Best variant by pooled share found: b6_o3_dinf (0.84 found, 0.06 real); by the weaker half's share found: b6_o3_dinf (0.79, pooled real 0.06). Accepted: 0 of 32 (0 with snapped picks). Base case: b12_o0_d8.


#### Per-pick table (base case)

| pick | tile | T (12 m, cross) | T (1 m, mfd / s3 / s6) | lateral 2,000 m² (m) | wrong-hollow | snapped (move m) | signed 876 (m) | signed self (m) | predicted 876 (m) | L to divide (m) | matched at 876 (dist m) | matched at self |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TTV3 | 909 | 51 / 771 / 741 | 4.5 | no | yes (4.5) | -12 | 0 | 3 | 171 | yes (16.1) | yes |
| 2 | TTV3 | 770 | 287 / 557 / 824 | 2.2 | no | yes (2.2) | 24 | 60 | -11 | 161 | no | no |
| 3 | TTV1 | 906 | 8 / 21 / 57 | 9.8 | no | yes (9.8) | -84 | -84 | 0 | 17 | yes (9.8) | no |
| 4 | TTV1 | 118 | 22 / 8 / 7 | 20.0 | no | no (0.0) | -87 | -87 | -70 | 41 | no | no |
| 5 | TTV1 | 569 | 59 / 17 / 15 | 9.2 | no | yes (9.2) | -46 | -17 | -16 | 68 | no | yes |
| 6 | TTV1 | 1,281 | 438 / 1188 / 1160 | 2.8 | no | yes (2.8) | 17 | 17 | 45 | 258 | yes (14.1) | yes |
| 7 | TTV1 | 523 | 86 / 317 / 281 | 5.7 | no | yes (5.7) | -29 | -29 | -32 | 109 | no | no |
| 8 | TTV1 | 213 | 55 / 59 / 79 | 6.1 | no | yes (6.1) | -58 | -46 | -100 | 97 | no | no |
| 9 | TTV1 | 1,128 | 21 / 63 / 32 | 4.5 | no | yes (4.5) | -24 | -12 | 13 | 106 | no | yes |
| 10 | TTV1 | 2,366 | 8 / 20 / 21 | 6.3 | no | yes (6.3) | -17 | -17 | 19 | 48 | no | yes |
| 11 | TTV1 | 1,224 | 96 / 107 / 14 | 8.6 | no | yes (8.6) | -17 | -17 | 22 | 143 | no | yes |
| 12 | TTV1 | 558 | 43 / 23 / 23 | 9.1 | no | yes (9.1) | -60 | -60 | -16 | 63 | yes (14.2) | no |
| 13 | TTV1 | 718 | 91 / 59 / 417 | 6.1 | no | yes (6.1) | -29 | -12 | -8 | 75 | no | yes |
| 14 | TTV1 | 156 | 15 / 128 / 75 | 19.0 | no | no (0.0) | -53 | -53 | -163 | 119 | no | no |
| 15 | TTV1 | 1,827 | 253 / 1322 / 11 | 4.2 | no | yes (4.2) | 147 | 147 | 104 | 338 | no | no |
| 16 | TTV1 | 576 | 206 / 77 / 31 | 23.4 | no | no (0.0) | -68 | -68 | -28 | 119 | no | no |
| 17 | TTV1 | 2,102 | 318 / 49 / 550 | 2.0 | no | yes (2.0) | 36 | 53 | 73 | 205 | no | no |
| 18 | TTV1 | 2,673 | 3 / 27 / 16 | 12.4 | no | yes (12.4) | -24 | -24 | 23 | 53 | no | yes |
| 19 | none | 1,728 | 480 / 1129 / 1184 | 5.7 | no | yes (8.9) | 12 | 29 | 40 | 138 | yes (16.5) | no |
| 20 | none | 544 | 54 / 12 / 11 | 1.0 | no | yes (1.0) | -77 | -53 | -17 | 65 | no | no |
| 21 | none | 1,686 | 237 / 41 / 26 | 3.0 | no | yes (3.0) | 24 | 24 | 49 | 176 | yes (24.2) | yes |
| 22 | TTV1 | 626 | 24 / 11 / 22 | 21.0 | no | no (0.0) | -48 | -24 | -8 | 41 | yes (24.7) | yes |
| 23 | TTV1 | 1,244 | 292 / 54 / 55 | 9.1 | no | no (0.0) | -12 | -12 | 12 | 77 | yes (11.4) | no |
| 24 | TTV1 | 399 | 78 / 106 / 7 | 23.3 | no | no (0.0) | -70 | -70 | -8 | 17 | no | no |
| 25 | TTV1 | 419 | 12 / 17 / 18 | 11.2 | no | yes (11.2) | -34 | -34 | -29 | 65 | no | no |
| 26 | TTV1 | 419 | 8 / 25 / 21 | 47.4 | no | no (0.0) | -118 | -58 | -27 | 60 | no | no |
| 27 | TTV1 | 554 | 22 / 14 / 8 | 18.0 | no | no (0.0) | -51 | -51 | -27 | 104 | no | yes |
| 28 | TTV2 | 257 | 13 / 4 / 8 | 13.0 | no | yes (13.0) | -60 | -60 | 0 | 0 | no | no |
| 29 | TTV2 | 629 | 191 / 266 / 221 | 2.2 | no | yes (2.2) | -36 | 0 | -18 | 99 | no | yes |
| 30 | TTV2 | 342 | 13 / 17 / 15 | 29.2 | no | no (0.0) | -24 | -24 | 0 | 0 | no | yes |
| 31 | TTV2 | 516 | 27 / 14 / 24 | 15.6 | no | no (0.0) | -63 | -29 | -7 | 24 | no | no |
| 32 | TTV2 | 412 | 85 / 249 / 211 | 1.0 | no | yes (1.0) | -58 | -46 | -43 | 94 | no | no |
| 33 | TTV2 | 153 | 12 / 11 / 11 | 12.5 | no | yes (12.5) | -89 | -89 | -71 | 51 | no | yes |
| 34 | TTV2 | 623 | 371 / 17 / 17 | 1.4 | no | yes (1.4) | -17 | -17 | -29 | 155 | yes (17.0) | yes |
| 35 | TTV3 | 1,040 | 60 / 675 / 650 | 6.7 | no | yes (6.7) | -17 | -17 | 7 | 85 | yes (6.7) | no |
| 36 | TTV3 | 956 | 548 / 33 / 13 | 10.0 | yes | yes (11.2) | -17 | -17 | 5 | 119 | yes (10.0) | no |
| 37 | TTV3 | 680 | 9 / 12 / 13 | 7.1 | yes | yes (7.1) | -213 | 0 | -16 | 121 | no | yes |
| 38 | TTV2 | 419 | 35 / 9 / 59 | 14.9 | no | yes (14.9) | -119 | -119 | -26 | 58 | no | no |
| 39 | TTV2 | 575 | 54 / 41 / 26 | 8.5 | no | yes (8.5) | -106 | -89 | -27 | 113 | no | yes |
| 40 | TTV2 | 1,337 | 32 / 15 / 29 | 3.2 | no | yes (3.2) | 0 | 29 | 39 | 206 | yes (3.2) | no |
| 41 | TTV2 | 292 | 29 / 8 / 7 | 19.1 | no | no (0.0) | -29 | -29 | -12 | 17 | yes (23.6) | yes |
| 42 | TTV2 | 859 | 9 / 9 / 22 | 16.2 | no | yes (16.2) | -36 | -36 | -1 | 58 | no | no |
| 43 | TTV2 | 190 | 12 / 13 / 10 | 27.0 | no | no (0.0) | -51 | -51 | -78 | 68 | no | no |
| 44 | TTV2 | 1,319 | 442 / 526 / 22 | 9.5 | no | yes (9.5) | -17 | -17 | 16 | 85 | yes (15.3) | yes |
| 45 | TTV2 | 816 | 118 / 557 / 573 | 3.6 | no | yes (3.6) | 29 | 46 | -5 | 128 | no | no |
| 46 | TTV2 | 223 | 57 / 122 / 81 | 12.8 | no | no (0.0) | -123 | -29 | -104 | 106 | no | yes |
| 47 | TTV2 | 138 | 25 / 4 / 4 | 23.1 | no | no (0.0) | -65 | -65 | -26 | 17 | no | yes |
| 48 | TTV2 | 1,580 | 390 / 942 / 23 | 4.1 | no | yes (4.1) | 17 | 46 | 34 | 133 | yes (20.6) | yes |
| 49 | TTV2 | 147 | 34 / 14 / 12 | 20.6 | no | no (0.0) | -75 | -63 | -156 | 109 | no | no |
| 50 | TTV2 | 789 | 187 / 17 / 17 | 9.4 | no | no (0.0) | -84 | -84 | -8 | 144 | no | no |
| 51 | TTV2 | 277 | 75 / 11 / 12 | 15.7 | no | no (0.0) | -46 | -46 | -49 | 63 | no | no |
| 52 | TTV2 | 1,671 | 95 / 8 / 523 | 8.1 | no | yes (8.1) | -17 | -17 | 28 | 102 | no | no |
| 53 | TTV2 | 545 | 30 / 481 / 456 | 9.4 | no | yes (9.4) | -77 | -77 | -30 | 114 | no | no |
| 54 | TTV2 | 895 | 184 / 188 / 178 | 5.7 | no | yes (5.7) | -53 | 36 | 1 | 123 | yes (8.9) | yes |
| 55 | TTV2 | 637 | 18 / 111 / 53 | 10.0 | no | yes (10.0) | -70 | -46 | -10 | 60 | no | no |
| 56 | TTV2 | 226 | 11 / 2 / 4 | 6.1 | no | yes (6.1) | -51 | -51 | -56 | 58 | no | no |
| 57 | TTV2 | 1,267 | 32 / 19 / 22 | 9.1 | no | yes (9.1) | -17 | -17 | 6 | 34 | yes (11.4) | no |
| 58 | TTV2 | 931 | 137 / 13 / 59 | 9.8 | no | yes (9.8) | -34 | -34 | 3 | 85 | no | no |
| 59 | TTV2 | 471 | 15 / 65 / 13 | 14.9 | no | yes (14.9) | -126 | -80 | -25 | 70 | no | no |
| 60 | TTV2 | 1,666 | 290 / 540 / 35 | 5.4 | no | yes (5.4) | -12 | 12 | 26 | 96 | yes (17.1) | yes |
| 61 | TTV2 | 732 | 149 / 397 / 355 | 5.1 | no | yes (5.1) | -29 | -12 | -5 | 58 | no | yes |
| 62 | TTV2 | 732 | 127 / 138 / 36 | 4.1 | no | yes (4.1) | -34 | 0 | -11 | 118 | no | yes |
| 63 | TTV2 | 277 | 19 / 88 / 38 | 25.6 | no | no (0.0) | -41 | -41 | -47 | 60 | no | no |
| 64 | TTV2 | 521 | 118 / 135 / 110 | 6.4 | no | yes (6.4) | -36 | -24 | -21 | 70 | no | yes |


### G. Figures (`reports/v2/figures/a24/`; captions as printed on each figure, from `post/captions.json`)

- **Figure 1. Where the picks sit relative to the 12 m flow lines.** `figures/a24/fig1_picks_vs_flow_lines.png` (1.53 MB)
  - How to read: Hillshade of the 1 m lidar on the domain. Blue lines are the 12 m D8 flow lines of the base case carrying at least 2,000 m² of drainage area; orange triangles are the 64 mapped heads; a red ring marks a pick whose 12 m flow line is not its hollow (the 1 m path on the smoothed lidar and the 12 m path from the pick's cell separate by more than 24 m over the first 100 m, or leave the domain at different outlets). Inset: histogram of each pick's distance to the nearest flow-line cell centre (dashed: the median). Scale bar 500 m; north up.
  - What it shows: Lateral offset: median 9.1 m, 25th to 75th percentile 5.3 to 15.0 m, 0.66 of the picks within 12 m and 0.94 within 25 m of a flow-line cell. Wrong-hollow picks: 2 of 64 (picks [36, 37]), 0 by the 100 m separation and 2 by the outlet; the median separation of the two paths over the first 100 m is 2.1 m.
- **Figure 2. Signed distance along each hollow.** `figures/a24/fig2_signed_distance.png` (0.17 MB)
  - How to read: For each mapped head, the 12 m method's channel would start where the upstream maximum of area × slope² first reaches the threshold along the head's own hollow. The bars count heads by the signed distance from the head to that crossing (positive: crossing upslope of the head; negative: downslope). The orange line is the scatter the M&D (1989) Table 1 heads imply if every head sat on one threshold (constant slope, area growing as length squared), scaled to 64 heads. The grey band is ±25 m, the matching tolerance; the dashed line is the observed median. Left: the field threshold of 876 m²; right: the method's own median at the picks.
  - What it shows: At 876 m² the crossing is downslope of the mapped head for 55 of 63 heads (median -36 m, 25th to 75th -66 to -17 m); 0.31 lie within 25 m against the ideal's 0.57; median |distance| 38 m against the ideal's 22 m. At 627 m²: median -26 m, 0.38 within 25 m, median |distance| 35 m; 49 of 60 downslope.
- **Figure 3. Predicted against observed signed distance.** `figures/a24/fig3_predicted_vs_observed.png` (0.16 MB)
  - How to read: Each point is a mapped head. Horizontal: the signed distance the head's own statistic predicts, taking the head's distance to the divide L and its area × slope² T on the 12 m lattice, with area growing as length squared (positive when T is above the threshold, so the crossing should lie upslope). Vertical: the signed distance actually found along the hollow. Points on the black line are predicted exactly; points below it have their crossing farther downslope than predicted.
  - What it shows: Spearman rank correlation 0.70 (n 64) at 876 m² and 0.75 at 627 m². The observed distance is below the prediction by a median of 26 m at 876 m² and 31 m at 627 m²: the statistic's scatter orders the misses, and a downslope offset of the crossing is added to every head.
- **Figure 4. The georeference.** `figures/a24/fig4_georeference.png` (1.33 MB)
  - How to read: Top: the 1 m lidar hillshade of the study area with the lidar's valley axes (blue: cells where the contour curvature of the 5 m smoothed surface exceeds the Addendum 23 threshold, thinned to one cell) and the channels traced from the M&D (1989) map as registered in Addendum 15 (red), before (left) and after (right) the translation that minimises the median distance between them. Bottom: histograms of the distance from each 2 m sample of the traced channels to the nearest axis cell (dashed: the median). The traced layer carries every spur of the thinned scan, so part of the far tail is not channel. Scale bar 500 m; north up.
  - What it shows: Fitted translation +1.7 m east, -3.4 m north (3.8 m; bootstrap over 67 channel trees, 95 %: east -5.4 to +30.6 m, north -27.5 to +5.3 m). The median distance moves from 29.5 to 29.2 m; the share of samples within 10 m from 0.29 to 0.26. The shift is smaller than the Addendum 15 control-point RMS of 9.5 m and is not visible at this scale.
- **Figure 5. Block size, lattice offset and routing.** `figures/a24/fig5_variants.png` (0.18 MB)
  - How to read: One marker per variant of the coarse method: block size by marker shape, D8 routing filled and D-infinity area open; each variant's threshold is set on one half of the mapped heads and its heads are tested against the other half, pooled over the two halves at 25 m. The green box is the acceptance region of Addendum 23, which must hold in both halves separately. Up and to the right is better. The orange ring marks the base case.
  - What it shows: No variant is accepted (0 of 32; 0 with snapped picks). Best pooled share found: b6_o3_dinf (0.84 found, 0.06 real). Smaller blocks and D-infinity area find more heads only by making many more heads (share real falls); the spread over the four lattice offsets is: 6 m D8 found 0.49–0.59; 6 m D∞ found 0.75–0.84; 9 m D8 found 0.38–0.48; 9 m D∞ found 0.61–0.70; 12 m D8 found 0.38–0.51; 12 m D∞ found 0.52–0.56; 18 m D8 found 0.25–0.33; 18 m D∞ found 0.30–0.43.
- **Figure 6. The viewer.** `figures/a24/viewer_1400x900_default.png` (0.67 MB): screenshot of the viewer at 1400x900 (default view).
- **Figure 6. The viewer.** `figures/a24/viewer_1400x900_pick.png` (0.47 MB): screenshot of the viewer at 1400x900 (one pick selected, side panel and profile open).
- **Figure 6. The viewer.** `figures/a24/viewer_400x800_default.png` (0.11 MB): screenshot of the viewer at 400x800 (default view).
- **Figure 6. The viewer.** `figures/a24/viewer_400x800_pick.png` (0.11 MB): screenshot of the viewer at 400x800 (one pick selected; at this width the panel sits below the controls and is reached by scrolling, so the first screen looks like the default view).

Every figure was rendered and looked at before it went in; two layout defects were found and fixed (figure 1's inset touched the north arrow;
figure 2's annotations overlapped the bars and the legend) and the figures were looked at again after that. Hillshades are the 1 m lidar lit from
the north-west.
