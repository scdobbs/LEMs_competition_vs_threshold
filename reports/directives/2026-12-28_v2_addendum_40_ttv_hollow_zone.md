[2026-12-28 PST] Paste a40-1 (Addendum 40): Tennessee Valley, is AD's hollow set by the landscape or by the grid?

WHY
The JGR-ES associate editor says the co-located AD model has a natural hillslope-to-channel transition (the hollow): a zone of positive Laplacian upslope of the channel head. If that zone is physical, its size should not depend on grid spacing. Measure its WIDTH across the valley and its LENGTH along the valley at 1, 2, 4 and 8 m, and compare both with the mapped hollows. Post-processing only. One stop, at the end. Readings are fixed below, before any result.

SURFACES (reuse stored ones, no new parameters)
- Primary: plain AD at field values on the 1, 2, 4, 8 m grids (Addendum 36 Part A, run 20261211T181538Z_a36_ttv_published_AD_fixes). U 65 m/Myr, K0 1.338e-5, m 0.33, n 1, D 0.004643 m2/yr. If a surface was not stored, re-solve it with a36_fit.py unchanged and say so.
- Reference: nonlinear split control on the same grids (Addendum 37 run, lidar network less cells under A_min), hillslope cells only.
- Report only, do not read: the fitted AD surfaces (Addendum 23 at 1 m; Addendum 26 Part B at 2, 4, 8 m). Their K and D change with the grid, so a physical length could change too.
- Routing check, report only: the plain AD runs of the Addendum 36 report section 10 (smoothed lidar), if stored. State which drainage areas they used.
- Field data: Steve's 67 heads (version 2) and 67 traced hollows; head lines and upper hollows (U_L) from Addendum 29. Never read the channels or channel_heads layers of md1989_fig3.gpkg.

DEFINITION
On each surface's own grid, compute the Laplacian with the model's five-point stencil. "Positive zone" = cells with Laplacian > 0. On a steady AD surface this equals incision > U. Check that identity in code and report the share of cells that disagree. Leave out outlet cells and cells on the domain edge.

FIXED LOCATIONS (set once from the 1 m lidar, used on every grid)
- Axis of each hollow: route D8 on the Addendum 24 smoothed lidar (sigma 6 m); take the longest path that reaches the head line, up to the divide.
- Transect 1: the head line direction through the mapped head, extended to 60 m each side.
- Transect 2: perpendicular to the axis, halfway between the head line and the upper end of the traced hollow, also 60 m each side.

MEASURES, per hollow and per grid
1. Width W on each transect: the length in meters of the unbroken positive run that contains the transect's largest-area cell on that grid. If that cell is not positive, W = 0; count these. Report W in meters and in cells (W / grid spacing).
2. Length L: distance along the axis from the head line up to the highest point reached by an unbroken positive zone. A point on the axis counts as positive if a positive cell lies within 8 m of it, on every grid; gaps up to 8 m are allowed. Report L in meters and as a share of the distance from the head line to the divide. Count hollows where L is at least 0.9 of that distance ("reaches the divide").
   Because 8 m is generous on the 1 m grid, repeat L with a 4 m distance as a sensitivity.
3. Where the zone sits: the share of cells that are positive in the upper hollows (U_L), and in hillslope outside all traced hollows (leave out cells with lidar 12 m-block drainage area of at least 6,000 m2). Report the ratio of the two shares.
4. Traced hollow width on the same transects (transect 1 should give a median near 37 m).
5. Grid exponent p for W: slope of log W against log grid spacing over the four grids, per hollow, using hollows with W > 0 on all four. Report the median, middle half and number used. Also report the 1 to 2 m step alone, because W cannot be smaller than about one cell and that pushes p up on coarse grids.
6. Real landscape, descriptive: W and L on the 1 m lidar with the 11 m curvature window used for crest curvature. For a like-for-like comparison, resample the four AD surfaces to 1 m (bilinear) and measure them the same way. Do not mix these with measures 1 to 5: the window sets a minimum width of its own.
7. Nonlinear split control: share of upper-hollow hillslope cells with a positive Laplacian on each grid. Also state what the linear split gives (Laplacian = -U/D on every hillslope cell, so none).
Give medians, middle halves and counts out of 67. Repeat the main results without hollow 28.

READINGS (fixed now; transect 1 is primary, transect 2 is reported beside it)
- W-1, width. GRID-SET if median p >= 0.7 and median W <= 2 cells on all four grids. PHYSICAL if median p <= 0.3 and median W >= 3 cells at 1 and 2 m. Otherwise MIXED.
- L-1, length. Use the ratio of the largest to the smallest of the four grid medians. PHYSICAL if <= 1.25; GRID-SET if >= 2; otherwise MIXED. If more than half the hollows reach the divide on any grid, call L-1 UNREADABLE instead and say the zone fills the valley above the head.
- F-1, does AD's zone pick out the hollows? Holds if the share ratio of measure 3 is at least 2 at 1 m.
- F-2, does AD's zone have the field width? Holds if median W at 1 m is within a factor of 1.5 of the median traced width on the same transect.

WHAT EACH OUTCOME MEANS (fixed now)
- Width and length both grid-set: AD's transition is a grid artifact. The AE's point supports a partition.
- Width grid-set, length physical: concede that AD carries a real length along the valley, but its hollow is only as wide as a cell.
- Width physical: the AE is right on this point. Withdraw the claim that the grid sets AD's transition.
- Anything mixed or unreadable: report the numbers and make no claim either way.
- F-1 and F-2 are separate: a grid-independent zone can still be in the wrong place or the wrong size.

PLANNER'S EXPECTATIONS (report each as held or not)
- W-1 grid-set, about 1 to 2 cells wide on every grid.
- L-1 unreadable: at field values the zone reaches the divide in most hollows. Low confidence.
- F-1 fails: positive cells are common on open slopes too. F-2 fails: far narrower than 37 m.
- The nonlinear split control has almost no positive cells in the upper hollows. This is a limit of our model and must be stated plainly.

CAVEATS TO STATE IN THE REPORT
- Flow lines are fixed from each grid's lidar, so the zone's position is partly inherited from the real landscape. That favors AD on F-1.
- D8 sends flow down one-cell lines, so a one-cell width may come partly from the router. Say what the routing check shows, or that it could not be run.
- No model here stores sediment. At steady state every cell lowers at U, so a positive Laplacian is not a colluvial deposit.

FIGURES (a35_pubstyle.py; titles are questions; captions "What it shows" only, short)
1. "Does AD's hollow keep its size as the grid changes?" Left: W against grid spacing (log axes), median and middle half, with a one-cell line and the traced width. Right: L against grid spacing, with the median distance to the divide.
2. "Where does AD put its hollows?" One 300 m window on the 1 m hillshade, four panels (1, 2, 4, 8 m): positive cells, traced hollows, mapped heads, transect 1. Pick the window with the most mapped heads. Do not choose it by how the result looks.
Render and look at both before they go in.

RULES
- Before starting: confirm v2.3-tiles against origin, the Addendum 39 reports committed, no job running. Where this paste and the repo disagree, the repo wins: report and stop.
- serc, no --account; nothing heavy on login nodes. Print a cost estimate first. Stop and report at 10 core-hours.
- Code reports/v2/scripts/a40_*.py; figures reports/v2/figures/a40/; run directory $GROUP_HOME/lemcvt_results/*_a40_ttv_hollow_zone/. Do not change any earlier addendum's files.
- Never commit papers/, PDFs, manuscripts, rasters, point clouds, working-with-steve.md, cry_for_help.txt or the geology map.

REPORT AND STOP
reports/v2/<YYYYMMDDTHHMM>PST_ttv_hollow_zone.md: (1) plain summary, at most 8 lines, starting with W-1 and L-1; (2) state check; (3) results, one table by grid, two figures; (4) readings and expectations, held or not; (5) where it is weak; (6) appendices: this paste quoted in full, the per-hollow table, run ids, cost, every choice made. No em dashes. American spelling. Commit and push on v2.3-tiles. Do not merge or tag.

---

[2026-12-28 PST] Paste a40-2 (Addendum 40, continued): Tennessee Valley, are the nonlinear split model's hollows like the real ones?

WHY
Paste a40-1 found that the nonlinear split control has a positive Laplacian on 43 to 44 % of its upper-hollow hillslope cells, against 12 to 13 % outside; the linear split has none. Three things are open: whether those cells are concave by a meaningful amount or only just above zero, whether the zone has the real size, and whether it survives on the model's own channel network. Post-processing only, 1 m surfaces only. One stop, at the end.

LABEL: EXPLANATION TEST. It was designed after seeing a40-1. Say so in the report title line and summary. It is not a field-value result or an independent prediction.

SURFACES (stored; all at U 65 m/Myr, K0 1.338e-5, m 0.33, n 1, D 0.004643 m2/yr; S_c 0.50 where nonlinear)
- Real landscape: the 1 m lidar.
- Own networks: nonlinear split (pass 5) and linear split (pass 20), the scorecard section 3.4 surfaces (run 20261208T203543Z_a34c_ttv_K_D_scorecard). Neither loop had settled; say so.
- Controls on the lidar's network: nonlinear split (Addendum 37, NSmin) and linear split (Addendum 36).
- Plain AD (Addendum 36).
If a surface is not stored, report it and go on without it. Do not re-solve.

ONE MEASURE FOR EVERY SURFACE
- Curvature: the package's least-squares quadratic fit, 11 m window, on the 1 m lattice, exactly as a40-1 measure 6. Take from the same fit: (a) the Laplacian; (b) the second derivative along the slope direction; (c) the contour part, (a) minus (b). "Concave" = Laplacian > 0. "Converging" = contour part > 0.
- Channel mask: the window blurs one-cell channels into the hillslope beside them. For each split model, leave out all cells within 8 m of that model's own channel cells. Then measure the lidar AGAIN on exactly the same cells. Every split-model number is reported beside its paired lidar number. For AD, which has no channel network, use the mask of the nonlinear own-network model and say so.
- For the control pair, use one common mask: cells within 8 m of either control's network.
- Regions: upper hollows (Addendum 29 U_L) and hillslope outside the traced hollows, both as a40-1. Report how many upper-hollow cells and how many of the 67 hollows survive each mask (a hollow survives if at least half its U_L cells remain).

MEASURES
1. Share of concave cells in the upper hollows, outside, and their ratio. The same for converging cells.
2. Strength: median Laplacian of the concave upper-hollow cells, in 1/m and divided by U/D (0.014 per meter). Also the share of upper-hollow cells with a Laplacian above 0.1 x U/D.
3. Width at mid-hollow (a40-1 transect 2, not at the head, where channels interfere). Start from the cell with the largest Laplacian within 15 m of the axis; W = the unbroken concave run through it. Limit the transect to the traced polygon plus 20 m on each side. A hollow is not measurable if a masked cell lies within that limit; count these. If the starting cell is not concave, W = 0.
   Report W for the model and the paired lidar on the same hollows, and the median of the per-hollow ratio (model / lidar) where both are above 0.
4. Own network only: group the hollows by whether the nonlinear model has a channel cell within 50 m of the mapped head along the flow path. Give the concave share in the upper hollows for each group, with the paired lidar.
5. Solver check, nonlinear surfaces: the share of concave upper-hollow cells that sit at the tangent clip, and measures 1 and 2 without them.
6. Native check: repeat the concave share for the own-network split surfaces with the five-point stencil, to compare with a40-1 Table 2.
Repeat measures 1 to 3 without hollow 28.

READINGS (fixed now)
- V-0, the measure sees real hollows. Holds if the paired lidar's concave share ratio is at least 1.25 under the nonlinear own-network mask. If V-0 fails, report the rest and call it uninformative.
- N-1, right place. Holds if the nonlinear own-network share ratio is at least 0.75 x its paired lidar ratio.
- N-2, real strength. Holds if the nonlinear own-network median Laplacian (measure 2) is within a factor of 2 of the paired lidar's.
- N-3, real width. Holds if the median per-hollow width ratio (nonlinear own network / lidar) is between 0.67 and 1.5, with at least 20 hollows in the comparison. Fewer than 20: UNREADABLE.
- N-4, the creep law makes the difference. On the two controls with the common mask: holds if the nonlinear concave share in the upper hollows exceeds the linear one by at least 0.2.
- N-5, not just inherited from channels. Holds if the concave share in hollows without a nearby model channel is at least half the share in hollows with one. At least 10 hollows in each group, otherwise UNREADABLE.
Report N-1 to N-3 for the nonlinear control too, beside the own-network result. Own network is primary.

WHAT EACH OUTCOME MEANS (fixed now)
- V-0 and N-1 to N-4 hold: the paper may say that nonlinear creep in a partitioned model produces concave hollows like the real ones in place, strength and width. N-5 decides whether "without a nearby channel" can be added.
- N-1 and N-4 hold but N-2 or N-3 fails: the paper may say that nonlinear creep makes concave hollows in the right places, and must state how they differ from the real ones.
- N-1 fails on the own network but holds on the control: the hollows are inherited from the lidar's channels. Do not use them as support.
- N-4 fails: the creep-law explanation is wrong. Withdraw it.
- In every case: the claim is about shape. No model here stores colluvium.

PLANNER'S EXPECTATIONS (report each as held or not)
- V-0 and N-4 hold.
- N-1 holds on the control; on the own network, not sure.
- N-2 fails: the model's concavity is weaker than the real one.
- N-3: no expectation.
- Mechanism: contours converge in the upper hollows of every split model, linear included. In the nonlinear model the slope-direction part is near zero because slopes level off near S_c, so convergence makes the Laplacian positive. In the linear model the slope-direction part is strongly negative and cancels it.

CAVEATS TO STATE IN THE REPORT
- Even the own-network channels follow the lidar's flow lines downstream of each head, so the result is never fully independent of the real landscape.
- S_c is not measured at Tennessee Valley.
- The 11 m window sets a minimum width. Compare models only with the paired lidar, never with the 37 m traced width.

FIGURES (a35_pubstyle.py; titles are questions; captions "What it shows" only, short)
1. "Which models have hollows like the real ones?" Left: concave share in the upper hollows and outside, for each model beside its paired lidar. Right: strength (median Laplacian / (U/D)) in the same order.
2. "What do the hollows look like?" The a40-1 Figure 2 window, four panels: real landscape, nonlinear split (own network), linear split (own network), AD. Color = the 11 m Laplacian on one shared scale centered on zero; traced hollows, mapped heads, and each split model's channels.
Render and look at both before they go in.

RULES
- Same standing rules as a40-1. Confirm v2.3-tiles against origin and that the a40-1 report is committed. Where this paste and the repo disagree, the repo wins: report and stop.
- Print a cost estimate first. Stop and report at 5 core-hours.
- Code reports/v2/scripts/a40b_*.py; new figure files in reports/v2/figures/a40/ (do not overwrite the a40-1 figures); run directory $GROUP_HOME/lemcvt_results/*_a40b_ttv_split_hollows/.

REPORT AND STOP
reports/v2/<YYYYMMDDTHHMM>PST_ttv_split_hollows.md: (1) plain summary, at most 8 lines, starting with V-0, then N-1 to N-5; (2) state check; (3) results, one table with every model beside its paired lidar, two figures; (4) readings and expectations, held or not; (5) where it is weak; (6) appendices: this paste quoted in full, the per-hollow table, run ids, cost, every choice made. No em dashes. American spelling. Commit and push on v2.3-tiles. Do not merge or tag.

[The paste arrived in two parts; the first ended in the middle of the N-5 sentence and the second began by repeating that sentence. They are joined here.]

---

[2026-12-28 PST] Paste a40-3 (Addendum 40, continued): Tennessee Valley, how much unchanneled ground does each model leave between the divide and its channels?

WHY
A hollow can only exist where the channel has not reached. Montgomery & Dietrich (1989, Table 1) measured the distance from each channel head up the hollow axis to the drainage divide ("source-basin length"): 63 heads, median 120 m, middle half 100 to 170 m. Measure the same distance for every model. Post-processing only. One stop, at the end.

LABEL: The head AREAS are already known (median 5,112 m2 real landscape, 5,616 nonlinear split, 1,296 linear split, 720 AD), so short AD and linear distances are expected. Say in the summary that readings D-1 to D-3 are a field check in meters, not an independent prediction. D-4 and D-5 have not been seen.

SURFACES AND HEADS (stored; field values U 65 m/Myr, K0 1.338e-5, m 0.33, n 1, D 0.004643 m2/yr, S_c 0.50 where nonlinear)
- Head sets exactly as the scorecard section 3.4 and paper Figure B, all from the area x slope2 rule (876 m2, 12 m blocks) on each surface itself: real landscape (98), nonlinear split own network (45), linear split own network (436), plain AD (320).
- Mapped heads: Steve's 67, version 2. Field reference: M&D Table 1 (md1989_table1.csv).
- Report only: AD under the Peclet head rule (Figure B).
- For measure 3: plain AD at 1, 2, 4, 8 m (Addendum 36); nonlinear split control at 1, 2, 4, 8 m (Addendum 37); the lidar's own grids at 1, 2, 4, 8 m.
Check the head counts against the numbers above before going on. If they differ, stop and report. Never read the channels or channel_heads layers of md1989_fig3.gpkg.

MEASURE 1: divide-to-head distance, every head
- For each head, the longest upslope D8 path from the head's 12 m block to the divide, on the lidar's 12 m block grid. Read every surface's heads on this same real-landscape grid, so the question is "how far below the real divide does this model start its channels?"
- Place heads exactly as Figure B did: model heads and rule-made real-landscape heads are never snapped; only the mapped heads use the 3 x 3 block search.
- Report per surface: number of heads, median, middle half, 5th and 95th percentiles, share under 50 m, and the median divided by the real landscape's.
- Repeat (a) following the largest-area donor upslope instead of the longest path; (b) on each model's own 12 m surface.

MEASURE 2: unchanneled length in the 67 mapped hollows
- Use the a40-1 axis of each hollow. Walk down from the divide. Unchanneled length = distance to the first axis point with a model channel cell within 5 m that stays so for the next 5 m of axis. Channel cells = everything downstream of each surface's heads, for every surface alike. Extend the axis 300 m below the mapped head on the smoothed D8 path.
- If no channel is met, count the hollow as "no channel" and leave it out of the medians.
- Report per surface: median length, the per-hollow ratio to the mapped head's own distance (median, middle half), the count of "no channel", and the count where the channel starts above the mapped head by more than 10 m.
- Report only: AD under its own rule (incision at least half of uplift).

MEASURE 3: does the grid move the channel heads?
- Apply the same head rule (876 m2, 12 m blocks) to the 1, 2, 4 and 8 m surfaces of plain AD, the nonlinear split control and the lidar. For 8 m, resample to 1 m (bilinear) before the 12 m block mean; treat all four grids the same way so the step is not a difference between them, and check that the 1 m result still gives the known head counts.
- Report the number of heads and the measure 1 distance at each grid.
- The split control's channels were imposed from the lidar, so its result is a reference, not a test.

READINGS (fixed now)
- D-0, the measure matches the field. Holds if the mapped heads' median distance is within a factor of 1.5 of M&D's 120 m. If it fails, compare models only with the mapped heads and say so.
- D-1, AD starts its channels too close to the divide. Holds if AD's median is at most 0.5 x the real landscape's.
- D-2, the nonlinear split leaves the right distance. Holds if its median is 0.67 to 1.5 x the real landscape's.
- D-3, the linear split does not. Holds if its median is below 0.67 x the real landscape's.
- D-4, the same inside the mapped hollows (measure 2). AD part holds if its median ratio is at most 0.5. Nonlinear part holds if its median ratio is 0.67 to 1.5. If a surface has "no channel" in more than half the hollows, call its part UNREADABLE and report the count.
- D-5, the grid moves AD's channel heads. HOLDS if the largest of AD's four medians is at least 1.5 x the smallest and the lidar's own four medians change by less than 1.25 x. DOES NOT if AD's change by 1.25 x or less. Otherwise MIXED.

WHAT EACH OUTCOME MEANS (fixed now)
- D-1 and D-2 hold: the paper may say that AD starts channels too close to the divide, while the partition with nonlinear creep leaves about the field distance.
- D-4's AD part fails: the claim is about the landscape as a whole, not the mapped hollows. Do not say that AD's channels fill the hollows.
- D-1 fails: drop the argument.
- D-5 holds: the paper may say that grid spacing moves where AD's channels begin. D-5 does not hold or is mixed: keep the grid claim to channel steepness and relief.

PLANNER'S EXPECTATIONS (report each as held or not)
- D-0 to D-3 hold.
- D-4: the nonlinear part holds. The AD part is uncertain: on the earlier fitted AD surface this same rule started channels below the mapped heads, not above.
- D-5 holds, with AD's heads moving away from the divide as the grid coarsens. Moderate confidence.

CAVEATS TO STATE IN THE REPORT
- The 876 m2 threshold was read at the mapped heads, so the real landscape is partly calibrated. The same rule is applied to every surface.
- At S_c 0.50 the nonlinear split cannot hold a channel below 983 m2, which helps set its distance. It also makes only 45 heads against 98.
- Neither own-network split loop had settled.
- Distances on 12 m blocks are good to about one block. M&D rounded theirs to 10 m.

FIGURE (a35_pubstyle.py; title is a question; caption "What it shows" only, short; new file, do not overwrite)
"How far below the divide do channels begin?" Panel a: distribution of measure 1 for M&D Table 1, mapped heads, real landscape, nonlinear split, linear split, AD, with the M&D middle half as a band. Panel b: median distance against grid spacing for AD, the split control and the lidar.
Render and look at it before it goes in.

RULES
- Same standing rules as a40-1. Confirm v2.3-tiles against origin and that the a40-2 report is committed. Where this paste and the repo disagree, the repo wins: report and stop.
- Print a cost estimate first. Stop and report at 5 core-hours.
- Code reports/v2/scripts/a40c_*.py; figure in reports/v2/figures/a40/; run directory $GROUP_HOME/lemcvt_results/*_a40c_ttv_divide_to_head/.

REPORT AND STOP
reports/v2/<YYYYMMDDTHHMM>PST_ttv_divide_to_head.md: (1) plain summary, at most 8 lines, starting with D-0, then D-1 to D-5; (2) state check; (3) results, one table per measure, one figure; (4) readings and expectations, held or not; (5) where it is weak; (6) appendices: this paste quoted in full, the per-hollow table for measure 2, run ids, cost, every choice made. No em dashes. American spelling. Commit and push on v2.3-tiles. Do not merge or tag.
