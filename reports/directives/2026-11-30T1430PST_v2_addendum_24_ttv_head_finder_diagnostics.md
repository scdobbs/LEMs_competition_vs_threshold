# [2026-11-30 14:30 PST] Addendum 24: Tennessee Valley, why the head finder misses the mapped heads, and an interactive head viewer

This addendum follows Addendum 23 and its report `reports/v2/20261124T1830PST_ttv_domain_roads_heads_channelization.md`. Continue on branch `v2.3-tiles`. One stop, at the end. Readings are written in §7, before any result.

**Scope, in one sentence:** the real lidar only, on the Addendum 23 domain, inside the M&D study area; no model is fitted or re-run, and no package code changes.

## 0. Why this addendum exists

On the real lidar, the Addendum 23 12 m method pairs only 18 of Steve's 64 mapped heads one-to-one within 25 m, with 68 extra heads. Before deciding whether TTV can carry an independent channel-head test of the models, Steve wants to know why. Three explanations are in play, and this addendum separates them:

1. **Natural scatter (the planner's reading).** Channel heads do not sit at one value of area × slope². From M&D (1989) Table 1, area × tan²(slope) at their 63 heads has a median of 1,500 m², a middle half of 1,052 to 2,184 m² (a factor of 2.1) and a full range of 590 to 3,481 m². Because source area grows about as source length squared (M&D eq. 11a, A = 0.46 L^1.99), a head whose statistic is twice the threshold has its threshold crossing about 1.4 × closer to the divide. A back-of-envelope estimate (planner, §2.1) puts a single-threshold head a median 22 m from the real one along its hollow, with only 0.57 within 25 m, even with perfect data. If this is right, a 25 m one-to-one test has a ceiling near 0.5 to 0.6 whatever the model.
2. **Flow routing and pick placement (Steve's worry).** The picks may sit slightly off the D8 flow lines, or the coarse D8 may send a hollow's flow down a neighbouring hollow, so the finder looks in the wrong place even when the threshold is right. A purely lateral offset of a few metres should cost little at a 25 m tolerance; a pick whose hollow is not represented by any 12 m flow line, or is routed into the wrong valley, costs a whole match.
3. **Georeferencing.** Steve's picks were made on the M&D (1989) map registered onto the lidar (Addendum 15). A systematic shift in that registration moves every pick.

Steve also wants to **see** each mapped head beside the finder's prediction, interactively (§2.6).

## 1. Orientation

- **Read, in order:**
  1. the Addendum 23 report, all of it;
  2. `reports/v2/scripts/a23_common.py`, `a23_heads1m.py` and the 12 m method in the Addendum 21 and 22 scripts (`coarse_products`, `criterion_sets`, the pick statistic);
  3. the Addendum 15 report section on the M&D georeference (how `md1989_fig3.gpkg` was registered, and any control points or residuals it records);
  4. this file.
- **Paths:**
  - Addendum 23 run: `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/` (the domain box, polygon, roads, picks and 12 m surfaces are in `domain/domain.npz` and `measures/surfaces12.npz`);
  - Addendum 21 run (the full-site 12 m statistics and pick seeds): `$GROUP_HOME/lemcvt_results/20261123T184712Z_a21_ttv_channel_head_test/`;
  - TTV full-site 1 m grids: `$GROUP_HOME/lemcvt_results/20261118T160326Z_a15_stage_b/grid_TTV/`;
  - M&D georeference: `.../md_georef/md1989_fig3.gpkg` (`study_area`, `channels`);
  - Steve's heads: `data/ttv/ttv_heads_manual_steve_20261119.csv` (check the sha256 in code, as Addendum 23).
- **Standing rules** as before: `serc`, no `--account`; no submission over 300 core-hours; limits at most 2 × the estimate; no heavy work on login nodes; never commit `papers/`, PDFs, manuscripts, rasters or point clouds.
- **Code:** new code in `reports/v2/scripts/a24_*.py`, figures in `reports/v2/figures/a24/`, the viewer in `reports/v2/viewer/a24_ttv_heads.html` (§2.6). No package change.
- **Before starting:** branch state, no job running. The full test suite is not required (no package code changes); run `ruff` on the new scripts. Where this addendum and the repo disagree, the repo wins; report and stop.

## 2. Decisions (planner, 2026-11-30, approved by Steve)

### 2.1 Reproduce the planner's scatter estimate from M&D Table 1

Transcribed by the planner from M&D (1989) Table 1 (63 heads; columns: local valley slope above the head, tan θ; source area A, m²; source-basin length L, m). If `papers/` holds the PDF, check the transcription against it and report any row that differs.

```
tan,A,L
0.45,7400,120
0.43,12000,180
0.49,7900,140
0.42,9100,180
0.62,2700,50
0.78,3800,100
0.44,9300,130
0.53,3700,80
0.55,6700,110
0.42,10000,190
0.42,7900,160
0.47,9900,140
0.58,5400,130
0.53,2100,100
0.51,6100,110
0.53,4500,120
0.60,4900,80
0.44,8500,120
0.47,9800,160
0.44,5500,100
0.62,4300,100
0.34,8200,160
0.57,8000,110
0.65,2600,50
0.24,40100,400
0.58,8900,140
0.49,14500,150
0.58,8400,90
0.38,15100,150
0.36,9300,120
0.36,8300,120
0.58,6300,160
0.44,4200,120
0.55,5400,140
0.47,11400,120
0.67,5200,120
0.42,7200,100
0.40,11900,150
0.81,4900,90
0.51,3800,80
0.34,11400,170
0.25,14900,170
0.27,14000,190
0.36,7500,170
0.29,13300,170
0.25,24000,190
0.45,7400,120
0.45,12700,260
0.47,4700,110
0.36,10700,180
0.32,13100,170
0.45,4000,90
0.30,11000,170
0.33,6700,120
0.46,3800,80
0.84,1800,60
0.76,1200,80
0.70,6800,140
0.91,1200,60
0.62,6600,160
0.67,5600,110
0.45,10800,170
0.78,2000,80
```

Compute T = A tan²θ at each head; report its 5th, 25th, 50th, 75th and 95th percentiles and the share within a factor of 1.25, 1.5 and 2 of the median. The idealised along-hollow offset: with the threshold at the median and T ∝ L² at fixed slope, the predicted head lies at L_pred = L √(median / T); report |L − L_pred| (median, share ≤ 12 m, share ≤ 25 m). The planner's values to reproduce: median 1,500 m², middle half 1,052 to 2,184 m², 0.60 within a factor of 1.5; offset median 22 m, 0.33 within 12 m, 0.57 within 25 m. State plainly that this assumes constant slope near the head and applies a relation fitted across hollows to a single hollow.

### 2.2 Reconcile the two pick medians

Addendum 21 set the area × slope² threshold at 876 m² as the median at the picks on the full-site 12 m lattice. Addendum 23's head-finder table gives the median of the 12 m reference at the picks as 627 m² (25th to 75th percentile 417 to 1,062). These are nominally the same method on the same picks, 30 % apart. Find out why: lattice origin (full-site versus domain box), pick-statistic window (the pick's 3 × 3 block versus the largest value within 3 m), slope definition, or the pick count (64 versus 61). Report the cause in one paragraph. Use **both** thresholds in what follows (876 m² as the field value the models use, and each method's own median at the picks as the self-consistent value) and label them so.

### 2.3 Where each pick sits relative to the flow routing (Steve's worry)

For each of the 64 picks, on the 12 m D8 of the Addendum 23 box lattice (the base case), report:

1. **Lateral offset:** the distance from the pick to the nearest 12 m flow line carrying at least 2,000 m² (cell centre to pick; also at 1,000 m² as a sensitivity).
2. **Same hollow or not:** trace the 1 m D8 path down from the pick on the lidar smoothed with σ = 6 m (filled, as Addendum 23 candidate 3), which follows the hollow axis. Trace the 12 m D8 path down from the 12 m cell holding the pick. Call the pick **wrong-hollow** if, over the first 100 m of the 1 m path, the median distance between the two paths exceeds 24 m (two 12 m cells), or if the 12 m path from the pick's cell drains to a different 12 m outlet of the domain box than the 1 m path. Report the count and list the picks.
3. **Snapped picks:** move each pick to the nearest 12 m flow-line cell (≥ 2,000 m²) within 15 m, measured along the line perpendicular to the flow, if any; leave it in place otherwise. Re-run the Addendum 23 one-to-one matching at 25 m with the snapped picks, at both thresholds.

### 2.4 Signed distance along each hollow (the planner's test of the scatter reading)

For each pick, on the 12 m D8 (base case):

1. Build the pick's **hollow profile**: from the 12 m cell holding the pick (or its snapped cell, reported separately), go upslope along the largest-area donor to the divide, and downslope along D8 for 300 m.
2. Along it, the Addendum 23 12 m statistic T = A × S² (slope to the largest-area donor, as A21), and the upstream maximum M.
3. **Crossing:** the point where M first reaches the threshold, at both thresholds of §2.2.
4. **Signed distance:** along-path distance from the pick to the crossing; positive when the crossing is upslope of the pick (the finder would start the channel too high), negative when downslope. If the profile never reaches the threshold within 300 m below the pick, record "no crossing" and count it.

Report:
- the distribution (median, 25th to 75th percentile, mean, share within 12, 25 and 50 m) at both thresholds;
- whether it is centred on zero (median and a sign test);
- its spread against the §2.1 Table 1 ideal;
- the **predicted** signed distance from each pick's own statistic (L √(threshold / T_pick) − L, with L the pick's along-path distance to the divide) against the observed one, as a scatter plot and a rank correlation.

### 2.5 The georeference

1. If Addendum 15 recorded control points and residuals for `md1989_fig3.gpkg`, report the number of points, the transform type and the RMS residual. If it did not, say so.
2. **Independent check:** compare M&D's traced channels (`channels` layer, inside the polygon) with the lidar's valley axes. Valley axis cells: contour curvature of the lidar smoothed with σ = 5 m above the Addendum 23 threshold at 5 m (0.156 m⁻¹), skeletonised to one cell wide. Sample the traced channels every 2 m and take the distance from each sample to the nearest axis cell.
   - Report the distance distribution.
   - Fit the translation (dx, dy) that minimises the median distance, and separately a similarity transform (translation, rotation, scale). Bootstrap over traced channel segments (1,000 draws) for a 95 % interval on dx and dy.
3. **Picks against M&D's own heads:** the distance from each pick to the upstream end of the nearest traced M&D channel. Steve placed the picks on the lidar with the map registered underneath, so they may already correct some registration error. Report this distribution so the two can be separated.
4. Re-run the 25 m one-to-one matching with every pick shifted by the fitted translation, **as a sensitivity only**. Do not replace Steve's picks anywhere.

### 2.6 Block size, lattice offset and routing (bounded sensitivity)

Repeat §2.3 item 3's matching (unsnapped and snapped) and §2.4's signed distances for:
- block sizes 6, 9, 12 and 18 m;
- four lattice offsets per size (0, ¼, ½ and ¾ of a block in both x and y);
- two routings on the block-mean surface: D8 (as now) and D∞ (Tarboton 1997) area, with the path still traced by steepest descent.

That is 32 variants. For each, the threshold is the median at the picks with that variant's own statistic, calibrated on TTV2 ground and tested on TTV1 + TTV3 ground and the other way round, exactly as Addendum 23 §2.4. Report one table: for each variant, the two-half test shares (found, real) at 25 m, and the median |signed distance|. Report the best variant by found share, and the spread over lattice offsets for each block size and routing.

### 2.7 The interactive viewer

One **self-contained HTML file**, `reports/v2/viewer/a24_ttv_heads.html`, that Steve can open by double-clicking and that the planner can publish unchanged as a private claude.ai page. Requirements:

- **Self-contained:** inline JavaScript and CSS only. No CDN, no network request, no `fetch`, no external fonts. Images embedded as `data:` URIs. Total size at most 12 MB; if the 1 m hillshade makes it larger, use a 2 m hillshade and say so on the page.
- **Works in a sandboxed frame:** no `alert`, `confirm` or `prompt`; no file downloads; no dependence on `localStorage`. A "Copy pick table as CSV" button is allowed (`navigator.clipboard.writeText` inside the click handler, with the refusal caught and shown in the page).
- **Map:** pan and zoom (mouse wheel, drag, and +/− buttons) over the 1 m lidar hillshade of the domain box, lit from the north-west, with a scale bar and north arrow. Layers, each with an on/off checkbox and a legend line in plain words:
  1. Steve's mapped heads (orange triangles, numbered on hover);
  2. the finder's heads at the current threshold (circles: filled where paired one-to-one within the tolerance, open where extra), with a thin line from each pair's head to its pick;
  3. each pick's threshold crossing along its own hollow (§2.4), joined to the pick by a line along the path;
  4. 12 m flow lines carrying at least the chosen area (default 2,000 m²);
  5. the 1 m valley axes of §2.5;
  6. M&D's traced channels; the M&D study area (dashed); the domain outline; roads (TIGER, grey);
  7. snapped picks (§2.3) and translation-shifted picks (§2.5), off by default.
- **Controls:**
  - a threshold slider (100 to 5,000 m², log scale), with buttons that set it to 876 m² and to the self-consistent median;
  - a tolerance slider (10 to 50 m);
  - a selector for the §2.6 variants (at least the base case and the best variant; include all 32 if the size limit allows).

  Heads and the one-to-one matching are **recomputed in the page** from the embedded 12 m arrays (receiver index, T and M) whenever a control changes. Use the same assignment rule as the Python (the Hungarian algorithm, minimising total distance, pairs only within the tolerance). Show the live counts: heads, matched, missed, extra, share found, share real.
- **Click a pick:** a side panel shows its number, coordinates, the 1 m and 12 m statistics at the pick, lateral offset, wrong-hollow flag, signed distance at both thresholds, and whether it is matched and to which head at what distance. It also shows a small plot of T and M along its hollow profile against distance from the divide, with the threshold as a horizontal line and the pick marked.
- **Pick table:** below the map, one row per pick with the panel's numbers, sortable by any column; clicking a row centres the map on the pick.
- **Built-in check:** on load, at 876 m² and 25 m on the base case, the page must reproduce the Addendum 23 Appendix H lidar row (86 heads, 18 matched, 68 extra). It shows "Check: matches Addendum 23 (86 / 18 / 68)" or the numbers it got instead. The Python side asserts the same numbers before writing the file.
- **Testing:** render the page in a headless browser (Playwright with Chromium, installed in the user environment if possible), with screenshots at 1400 × 900 and 400 × 800, both with the default view and with one pick selected. The browser console must be free of errors, and the built-in check must pass. Put the screenshots in the report and state that they were looked at. If no headless browser can be installed without root, say so, run the page's matching code in Node against the Python result, and leave the visual check to Steve and the planner.

## 3. Part A: the cheap diagnostics (no stop)

1. §2.1 Table 1 scatter and the idealised offset.
2. §2.2 reconciliation of 876 m² and 627 m².
3. §2.5 georeference.
4. §2.3 routing and pick placement, base case.
5. §2.4 signed distances, base case.

## 4. Part B: sensitivity and the viewer

1. §2.6 variants.
2. §2.7 viewer, built from the Part A and B outputs, tested.

**Cost:** expected at most 10 core-hours, all on `serc` compute nodes; everything here works on the 3 km² domain at 6 to 18 m except the 1 m smoothing and valley axes. Print the estimate before the variant array.

## 5. Figures

The rules of Addenda 22 and 23 hold: plain words, no undefined shorthand, numbers in captions rather than on the plot, titles as questions, linear axes unless stated, captions in two parts ("How to read" / "What it shows"), maps on the 1 m hillshade with roads, scale bar and north arrow. Render and look at every figure before it goes in, and state that this was done.

Required:
1. **Where do the picks sit relative to the 12 m flow lines?** A map of the lidar with the picks, the 12 m flow lines and the wrong-hollow picks highlighted; inset histogram of lateral offset.
2. **How far along its hollow is each mapped head from the threshold crossing?** A histogram of signed distance at both thresholds, with the §2.1 Table 1 ideal drawn as a line, and an arrow labelled "crossing upslope of the mapped head" on the positive side.
3. **Does a head's own statistic predict where the finder misses it?** Predicted against observed signed distance, with the one-to-one line.
4. **Is the M&D map registered on the lidar?** A map of the traced channels against the lidar valley axes, before and after the fitted translation, with the residual histograms.
5. **Does block size, lattice offset or routing rescue the finder?** Share found against share real at 25 m for the 32 variants (marker shape for block size, filled for D8 and open for D∞), with the Addendum 23 acceptance box (found ≥ 0.6, real ≥ 0.5) shaded and labelled.
6. **The viewer**, two screenshots.

## 6. Plain names

"Mapped heads (Steve's picks)", "the 12 m method", "threshold crossing along the hollow", "signed distance along the hollow", "wrong-hollow pick", "snapped pick". Internal codes only in appendix tables.

## 7. Readings (written now)

**S-1, scatter explains most of the misses.** Holds if, on the base case at 876 m², the share of picks whose own hollow crossing lies within 25 m is at most 0.15 above the Table 1 ideal (0.57), and the median |signed distance| is within 1.5 × the ideal's (22 m).

**R-1, routing or pick placement is a material cause.** Holds if at least 0.15 of the picks are wrong-hollow, **or** snapping raises the one-to-one share found at 25 m by at least 0.15 (absolute) over the unsnapped value at the same threshold.

**G-1, the registration is materially off.** Holds if the fitted translation is at least 10 m and its 95 % interval excludes zero.

**H-A, a usable finder exists after all.** As Addendum 23: a variant is accepted if both test halves give share found ≥ 0.6 and share real ≥ 0.5 at 25 m. If one is accepted, say so in the summary's first line.

**The loss budget.** Report, at 876 m² on the base case, the chain:
1. the Table 1 ideal within 25 m (0.57);
2. the share of picks whose own hollow crossing is within 25 m;
3. the same after removing wrong-hollow picks;
4. the one-to-one share found (Addendum 23: 0.28).

Each step down is named as natural scatter (1), grid and routing (1 to 3), or competition from extra heads in the one-to-one pairing (3 to 4).

## 8. Report and STOP

One report, `reports/v2/<YYYYMMDDTHHMM>PST_ttv_head_finder_diagnostics.md`, figures in `reports/v2/figures/a24/`, the viewer in `reports/v2/viewer/`. Outline:

1. Plain-language summary (at most 10 lines), starting with which of S-1, R-1 and G-1 hold.
2. The loss budget (§7) as one table.
3. M&D Table 1 scatter (§2.1) and the 876 / 627 m² reconciliation (§2.2).
4. Where the picks sit relative to the routing (§2.3).
5. Signed distance along each hollow (§2.4).
6. The georeference (§2.5).
7. Block size, lattice offset and routing (§2.6).
8. The viewer: what it shows, how to open it, the built-in check result, the screenshots.
9. What this means for a channel-head test of the models: one paragraph, observation separated from interpretation.
10. Decisions needed.
11. Appendices: rules and verdicts, the per-pick table, run ids, Slurm accounting, the state check and every choice made in applying this directive.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check, with the viewer HTML committed (it holds only derived images and arrays, no raster files).
