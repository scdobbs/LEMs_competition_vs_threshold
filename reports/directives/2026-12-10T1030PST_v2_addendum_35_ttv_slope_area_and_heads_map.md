# [2026-12-10 10:30 PST] Addendum 35: Tennessee Valley, the two paper figures (slope–area, and a map of channel heads)

Two figures for the paper, built only from stored surfaces. No solves. One stop, at the end.

Steve met George Hilley on 9 Dec. They agreed the results have been shown in too many ways. The paper will carry two plain figures:

1. **Slope against area**, log–log, for each model against the real landscape, from the hillslopes down to the trunk valleys.
2. **A map of channel heads**: each model's heads and channels beside the mapped heads, updated to the current results.

Keep both simple. Do not add panels, metrics or variants beyond what is asked here.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) compares the **AD model** (stream-power incision and linear diffusion in every cell) with the **split model** (stream-power incision on channel cells, hillslope creep elsewhere, linear or nonlinear) at Tennessee Valley (TTV), where Montgomery & Dietrich mapped the channel heads.

### 0.2 What is settled (do not reopen)

- **One set of surfaces.** Every comparison uses one surface per model, all at K₀ and Heimsath's D/U of 71 m (D = 0.004643 m²/yr at U = 65 m/Myr), with the split models on the channel networks they find for themselves (paste a34c-11, scorecard report section 3.4):

  | surface | what it is | status |
  |---|---|---|
  | Real landscape | the 1 m lidar | |
  | AD model | Addendum 25 surface `AD_f35_25`, the AD steady surface at K₀ and D/U 71 m (not the fitted AD) | steady |
  | Linear split model | pass 20 of its own-network loop (paste a34c-10) | loop not settled |
  | Nonlinear split model | pass 5 of its own-network loop, S_c 0.50 (paste a34c-10) | loop not settled |

- **Heads.** Every surface's heads come from the area × slope² rule at 876 m² (12 m blocks) **applied to that surface itself** (paste a34c-12). Inside the study area: real landscape 98, nonlinear 45, linear 436, AD 320. Scores at 50 m of flow-path distance against the 67 mapped heads (hit rate, accuracy, F): real 0.48, 0.35, 0.40; nonlinear 0.19, 0.29, 0.23; linear 0.45, 0.14, 0.21; AD 0.18, 0.08, 0.11.
- **Barred:** never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. The `study_area` polygon and Steve's hand-traced heads (`2026-12-03T0049_ttv_heads_manual_steve.csv` in the Project's `claude/rework/`) are fine.

### 0.3 Read, in order

1. `reports/v2/20261208T1245PST_ttv_K_D_scorecard.md`, sections 3.3 and 3.4 (the one-surface test, Table 8, Figures 6 and 7).
2. The Addendum 27 report and its channel-start viewer (the interactive HTML map, Steve's artifact "TTV channel starts vs mapped heads (Addendum 27 viewer)"); find its generating script by the `a27_` prefix. The Addendum 24 viewer core (head finding, matching) is inside it.
3. `a34e_one_surface.py` (how the four surfaces and their heads were loaded for paste a34c-11/12).
4. This file.

### 0.4 Paths

| what | where |
|---|---|
| One-surface run (split surfaces, heads) | `$GROUP_HOME/lemcvt_results/20261208T203543Z_a34c_ttv_K_D_scorecard/du71/` and `du71/one_surface/` |
| AD surface at K₀ and D/U 71 m | Addendum 25 `AD_f35_25`, in its run directory as given in the Addendum 25 report |
| Domain, lidar | Addendum 23 run, `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/` |

### 0.5 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; no submission over 300 core-hours; time limits at most 2 × a printed estimate; nothing heavy on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters or point clouds.
- Code `reports/v2/scripts/a35_*.py`, figures `reports/v2/figures/a35/`, run directory `*_a35_ttv_slope_area_heads_map/`. Do not change any earlier addendum's files.
- **Before starting:** confirm `v2.3-tiles` against `origin`; the scorecard report with section 3.4 and the a34c-12 changes must be committed. Where this file and the repo disagree, the repo wins: report and stop.

### 0.6 How Steve wants results reported

Figure titles are questions. Captions are "What it shows" only, short; no "How to read". No em dashes. American spelling. Every choice you make goes in the report's appendix.

## 1. Figure A: slope against area

**Question:** does each model's slope–area relation look like the real landscape's, from the hillslopes to the trunk valleys?

**On each of the four surfaces:**
- Fill pits, then D8 flow directions on that surface's own 1 m grid.
- **Area:** D8 drainage area (m²).
- **Slope:** the D8 steepest-descent slope at each cell (m/m), on the surface as stored.
- **Cells:** every cell inside the M&D study area with slope > 0.

**Binning:** log10 area in bins of 0.1 decade. In each bin with at least 50 cells, the median slope and the 25th to 75th percentile. Drop bins with fewer cells.

**Figure A1 (the paper figure):** one log–log panel. The real landscape's binned medians as black points with a grey 25th to 75th band; each model's binned medians as a colored line (AD, linear split, nonlinear split; one color each, the same colors as Figure 7 of the scorecard report). If AD's slopes run far above the others, let the axis show them; do not clip. Mark the area where the head rule's 876 m² line (S = (876 / A)^½) crosses, as a thin dashed line, labeled "head rule".

**Figure A2 (supplement):** four panels, one per surface, each a 2D density of all cells (hexbin or 2D histogram, log color scale), with that surface's binned medians on top. Same axes in all four.

**Check, before drawing:** the lidar's binned medians at 1 m should rise with area on the hillslopes, peak, and then fall in the valleys. If they do not (for example if noise flattens the hillslope branch), draw the lidar also from its 2 m-smoothed surface (the scorecard's smoothing), put both in the report, and use the 2 m version for all four surfaces in Figure A1. State which was used.

**One number per model, table only (not on the figure):** the median, over bins present on both the model and the lidar, of |log10(model median slope) − log10(lidar median slope)|, separately for bins below and above 10⁴ m² (roughly hillslope and valley). Report the 10⁴ m² split as a choice.

**Note for the report:** the split models' channels are set with K₀, which was read from the lidar's channel profiles, so agreement in the channel range is partly by construction. The test is in the hillslope range and the transition.

## 2. Figure B: the map of channel heads

**Question:** where does each model put its channel heads, against the mapped heads?

**B1, the paper figure (static PNG):** four map panels in a 2 × 2 grid (real landscape, AD, linear split, nonlinear split), the same extent in each: the M&D study area with a small margin.
- Background: the lidar's hillshade in every panel, so positions compare directly with the mapped heads.
- Steve's 67 mapped heads: orange triangles, the same in all panels.
- That surface's heads by the rule on itself: filled circles if within 50 m of flow-path distance of a mapped head, open circles if not.
- That surface's channel network traced down from those heads: thin blue lines.
- The study-area outline, dashed.
- Panel title: the surface name, then "heads N, hit H, accuracy A" at 50 m (the values in §0.2).
- One 250 m scale bar and a north arrow, on the first panel only.

**B2, the interactive viewer (HTML):** a new version of the Addendum 27 viewer at `reports/v2/figures/a35/ttv_heads_map.html`, self-contained, built from the same code where it still applies. It must carry only the current surfaces:
- Layers: mapped heads; the study area and domain outline; roads; for each of the four surfaces, its heads (filled within 50 m, open not) and its network, one toggle per surface.
- Clicking a mapped head shows, for each surface, the flow-path distance to its nearest head of that surface, and whether it is hit at 50 m.
- The pick table lists the 67 mapped heads with those four distances.
- Remove the old layers (fitted AD, the D/U 38 m runs, the Addendum 24 finder layers, snapped and shifted picks). Keep the pan, zoom and table behavior.
- Keep the page under 25 MB. If the networks make it larger, store them as polylines rather than rasters, or say what you did.
- The page's own check (the Python-against-browser comparison) must pass for the heads and the 50 m matches of all four surfaces.

**Do not** draw or read the M&D channel layers.

## 3. Readings (written now, descriptive)

- **SA-1:** on the hillslope branch (area below the lidar's slope peak), the nonlinear split model's binned medians lie closer to the lidar's than the linear split model's, by the table number for bins below 10⁴ m².
- **SA-2:** the AD model's slopes lie above the lidar's at every area.
- **HM-1:** the map shows the head counts of §0.2 (the static figure's counts and the viewer's must equal Table 8's check rows).

**Planner's expectations:** the lidar rises to a slope near 0.4 to 0.6 around 10³ m² and then falls; the nonlinear split model follows it on the hillslopes, flattening near its critical slope; the linear split model rises higher before turning over (its hillslopes are 1.5 × too steep); AD sits near slope 3 with no clear turnover. In the valleys all three run close together, by construction for the split models. On the maps the linear model fills hollows with extra heads, the nonlinear model leaves many mapped heads without a nearby head, and AD's heads scatter.

## 4. Cost

Stored surfaces only. Flow routing on four 3.1 million cell grids and the plots: expected under 30 minutes on 2 to 4 CPUs. Print an estimate first; run as a job, not on a login node.

## 5. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_slope_area_heads_map.md`. Outline: (1) plain summary, at most 8 lines: SA-1, SA-2, HM-1; (2) state check; (3) Figure A1, A2 and the table; (4) Figure B1, and the viewer's path and size; (5) the planner's expectations, held or not; (6) where it is weak; (7) appendices: run ids, Slurm accounting, every choice made.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
