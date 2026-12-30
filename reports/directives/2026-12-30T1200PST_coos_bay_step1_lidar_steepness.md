COOS BAY STEP 1: lidar and channel steepness only. No model runs. One stop, at the end.

(Directive as pasted by Steve on 2026-12-30, saved verbatim. The time in the file name is approximate.)

QUESTION
Is channel steepness at Coos Bay (CB) high enough that competition predicts longer
hillslopes there than at Tennessee Valley (TTV)? The 1988 source areas (M&D, Fig. 1,
digitized) are smaller at CB: length ratio CB/TTV about 0.75 at equal slope, 0.60 by medians.

FIXED BEFORE ANY RESULT
lc = (D ks / U)^(1/(2m+1)), m = 0.33, n = 1. R = lc(CB) / lc(TTV).
TTV: ks 4.859, U 65 m/Myr, D 0.0025 m2/yr (rock-equivalent).
CB: U 70 and 117 m/Myr; D 0.0016 and 0.0025 m2/yr (rock-equivalent). Report all four corners.
Readings use the 95 % interval of ks at CB:
  - whole interval above 13.7: competition predicts longer hillslopes at every corner. CONTRADICTS.
  - whole interval below 10.4: at least one corner gives R <= 0.85. DOES NOT CONTRADICT.
  - anything else: UNDECIDED.
Sensitivity: repeat with the paper's TTV D of 0.004643. Contradiction then needs ks above 25.4.
Planner expects: does not contradict.

STEPS
1. Lidar. NOAA Digital Coast ID 519 (2008 OR DOGAMI South Coast):
   https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/laz/geoid18/519/index.html
   Listed as UTM 10N, NAVD88, meters. Confirm units and datum from the files themselves.
   Get the tile index first. Print the download size before downloading.
2. Find the site. Map: https://calm.geo.berkeley.edu/geomorph/shalstab/Figures/figure2b.gif
   (Mettman Ridge, 5 m contours, 800 m scale bar). Start near the mouth of Mettman Creek,
   43.4315 N, 124.1707 W; the ridge is somewhere near there, position not confirmed.
   Register the map to the lidar by its contours and ridges. Report control points and RMS error.
   If the lidar does not cover it, or the RMS error is over 15 m, stop and report.
3. Grid. 1 m bare-earth DEM from ground points. Report ground-point density under forest and show
   a hillshade. Flag roads that divert flow. Fill and route D8 as at TTV.
   Domain: complete basins draining the mapped area, extended to at least 3 km2.
4. Steepness. Measure ks at m = 0.33 with the SAME code and method that gave 4.859 at TTV
   (Addendum 23 report and scripts). First reproduce 4.859 at TTV; if it does not reproduce, stop.
   Interval: bootstrap over tributaries, not cells.
   Also report: best-fit m; ks for area >= 1e5 m2; ks for channel slope < 0.10 only (debris flows
   may shape the steeper channels).
5. Readings as above, from the main ks. The others are sensitivities and do not change the reading.

REPORT
One short report, timestamped: hillshade with the registered map outline, slope-area plot for both
sites on one panel, the four-corner table, the reading, and where it is weak.

RULES
serc, small jobs only, stop at 10 core-hours. Never commit the lidar, rasters, or the Berkeley map
image. Do not digitize channel heads: Steve will pick them later if this step is worth following.
Branch v2.3-tiles. Do not merge or tag. Do not change earlier files.
