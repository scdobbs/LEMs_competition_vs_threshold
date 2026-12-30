# Coos Bay step 1: lidar and channel steepness

2026-12-30 13:45 PST. Branch v2.3-tiles. Directive: `reports/directives/2026-12-30T1200PST_coos_bay_step1_lidar_steepness.md`. No model runs. Stopped for Steve.

## 1. Reading

**DOES NOT CONTRADICT.** Channel steepness at Coos Bay at m = 0.33 is **7.05**, 95 % interval **6.58 to 7.51** (bootstrap over 215 tributary units). The whole interval is below 10.4. Tennessee Valley is 4.859, reproduced exactly before anything was measured at Coos Bay.

At the measured steepness the length ratio R = lc(CB) / lc(TTV) is 0.67 to 1.20 over the four corners. One corner (U 117 m/Myr, D 0.0016 m²/yr) gives R of 0.64 to 0.70 across the interval, which is below 0.85. One corner (U 70, D 0.0025) gives R above 1 across the interval. So competition can give shorter hillslopes at Coos Bay, but only for the faster uplift rate with the lower D; it does not have to.

With the paper's TTV D of 0.004643, R is 0.46 to 0.82 at the measured steepness. Contradiction would need steepness above 25.4.

## 2. Four-corner table

lc = (D k_s / U)^(1/(2m+1)), m = 0.33, n = 1. TTV: k_s 4.859, U 65 m/Myr. lc(TTV) is 23.4 m with D 0.0025 and 33.9 m with D 0.004643. Each cell gives the value at k_s 7.05, then the range over the 95 % interval.

| CB U (m/Myr) | CB D (m²/yr) | lc(CB) (m) | R, TTV D 0.0025 | R, TTV D 0.004643 |
| --- | --- | --- | --- | --- |
| 70 | 0.0016 | 21.4 (20.5 to 22.2) | 0.91 (0.88 to 0.95) | 0.63 (0.60 to 0.65) |
| 70 | 0.0025 | 27.9 (26.8 to 29.0) | 1.20 (1.15 to 1.24) | 0.82 (0.79 to 0.86) |
| 117 | 0.0016 | 15.7 (15.0 to 16.3) | 0.67 (0.64 to 0.70) | 0.46 (0.44 to 0.48) |
| 117 | 0.0025 | 20.5 (19.7 to 21.3) | 0.88 (0.84 to 0.91) | 0.60 (0.58 to 0.63) |

The observed ratio in the directive is about 0.75 at equal slope and 0.60 by medians. With TTV D 0.0025, only the U 117, D 0.0016 corner reaches 0.75 or below. The thresholds 13.7, 10.4 and 25.4 follow from the formula (13.67, 10.43, 25.38).

## 3. Steepness and the sensitivities

All values at m = 0.33 unless stated. Brackets are 95 % intervals from the tributary bootstrap (5,000 draws).

| quantity | Coos Bay | Tennessee Valley |
| --- | --- | --- |
| **k_s, area ≥ 10³ m² (main)** | **7.05 (6.58 to 7.51)**, 3 basins, 78,152 channel pixels, 215 units | 4.859 (4.30 to 5.36), 4 basins, 64,931 pixels, 216 units |
| same, each tributary measured from its own junction | 7.34 (6.61 to 8.14) | 4.91 (4.01 to 6.22) |
| same, Addendum 23 basin bootstrap | 6.20 to 9.19 (3 basins, effective number 1.7) | 4.68 to 5.15 (4 basins, effective number 2.6) |
| k_s, area ≥ 10⁵ m² | 6.59 (5.70 to 7.49), 14 units | 3.95 (3.63 to 4.18), 11 units |
| k_s, channel slope < 0.10 only | 1.82 (1.55 to 2.11), 10,804 of 78,152 links (13.8 %) | 1.34 (1.10 to 1.67), 14,084 of 64,931 links (21.7 %) |
| the same link estimator on all links | 6.62 (6.29 to 6.96) | 3.81 (3.37 to 4.26) |
| best-fit m | 0.40 (k_s there 16.5) | 0.23 (k_s there 1.51) |
| main k_s on the TTV-rule surface (section 5) | 6.51 (6.13 to 6.94), 5 basins | not applicable |

Every Coos Bay interval in the table is below 10.4.

**Method.** `lemcvt.measure.phase6_inputs.ks_at_theta`, called as `a23_domain.py` calls it: one through-origin fit of elevation against χ over all channel pixels above 10³ m², basins set by the domain's fixed outlets. The reproduction at TTV returned 4.859088009578339, equal to the stored value to the last digit.

**Tributary units.** In each basin the trunk is the path from the outlet that follows the largest drainage area upstream. Each sub-network joining the trunk is one unit and each trunk is one unit. Units are resampled with replacement. The units' sums return the main value exactly (asserted in the code).

**Slope < 0.10 subset.** Slope is the drop over 20 m of path downstream. The estimator is total drop divided by total χ over the selected links. Selecting on slope pulls the value down by construction, so compare it only with the same subset at TTV: the ratio CB / TTV is 1.36, against 1.45 for the main values. Half of the selected Coos Bay links have area above 1.05 × 10⁵ m².

**Best-fit m** is the pooled through-origin objective on a 0.01 grid (`audits.estimators`). The misfit at the best m is 0.88 of the misfit at 0.33 at Coos Bay and 0.92 at TTV.

## 4. Lidar and registration

**Lidar.** NOAA Digital Coast dataset 519, 24 tiles, 2.51 GB (printed before download). Every one of the 24 file headers states NAD83(NSRS2007) / UTM zone 10N (EPSG:3717) with NAVD88 height, horizontal and vertical units metre, LAS 1.4 point format 6. The run stops if a header states anything else.

**Vertical units, checked against the map.** Inside the mapped area, away from the coloured polygons, the map's 5 m contours cover 0.179 of the cells. Lidar contours at 5 m cover 0.150. At 16.4 (5 m if the lidar heights were feet) they cover 0.046, and at 1.524 (if the map's interval were 5 ft) 0.49. Metres on both.

**Where the site is.** The map sits about 4.5 km east and 3.5 km north of the Mettman Creek mouth: map centre near 409,783 E, 4,812,889 N. It was found by matching the map's drawn channels against lidar drainage lines over an 11 × 14 km box at rotations of −30° to 30° and scales of 0.94 to 1.06. The best placement had a mean distance of 4.8 m; the next best, at a different place, 7.7 m.

**Registration.** Similarity transform: rotation −0.03°, scale 1.0025 relative to the 800 m bar.

- **Control points: 21 channel junctions.** The map has 25 junctions; 21 pair with a lidar confluence within 30 m, 4 do not. **RMS 7.7 m** (limit 15 m). Leave-one-out RMS 8.3 m. Largest residual 20.5 m; 3 of 21 exceed 10 m (points 10, 11, 15 in Figure 1).
- **Contours.** At that transform the map's contour pixels lie 1.39 m on average from a lidar 5 m contour, with a vertical offset of 2.0 m. Cells of the mapped area taken at random lie 1.85 m from one, so this check is weak on these steep slopes. Refitting on the contours alone moves the map's corners by 0.7 to 3.5 m.
- **Channel lines.** Fitting on the drawn channel lines alone moves the corners by 1.0 to 4.6 m.

The directive asked for registration by contours and ridges. I used junctions as the control points because they are points; contours are the check. No ridge points were picked. No channel heads were digitized or used.

![Figure 1](figures/cb1/fig1_hillshade_outline.png)

**Figure 1.** Hillshade of the 1 m lidar surface, light from the northwest. Left: the domain, its three outlets and the registered outline of the mapped area. Right: the mapped area with the 21 control points and their residuals.

## 5. Grid, density, roads, domain

**Ground points are sparse.** In the 5 × 5 km box, 9.37 million of 291 million returns are ground (3.2 %).

| | share of domain | ground points per m² | cells with a ground point | distance to nearest ground cell: median, 90th, 99th percentile (m) |
| --- | --- | --- | --- | --- |
| forest (highest return ≥ 5 m above ground) | 0.83 | 0.15 | 11.5 % | 2, 4, 7 |
| open | 0.17 | 0.83 | 45.7 % | 1, 2, 6 |
| mapped area | 0.09 | 0.23 | 15.1 % | 1, 4, 7 |
| drainage lines above 10³ m² | 0.015 | 0.55 | 33.5 % | 1, 2, 5 |
| whole domain | 1 | 0.27 | 17.2 % | 1, 4, 6 |

2,306 of 5,145,986 domain cells are more than 10 m from a ground point.

**Gridding departs from TTV.** The TTV rule (cell mean of ground points, nearest-neighbour fill within 10 m) gives flat patches 2 to 6 m across here and leaves 145,847 empty cells in the box that swallow flow. The main surface instead uses the cell mean where a cell holds ground points and linear interpolation on the triangulation of the ground points elsewhere. I fixed this choice before computing any Coos Bay steepness. The TTV-rule surface is carried as the sensitivity in section 3. The lattice stays in the files' own projection.

**Fill and route** as at TTV (`a14_bigroute`: priority flood, D8). In the domain, 15,941 cells (0.31 %) are raised more than 0.1 m by the fill and 1,444 more than 1 m (deepest 3.8 m). On the drainage lines above 10³ m², 6.1 % of cells are raised more than 0.1 m and 0.25 % more than 1 m.

**Roads.** TIGER 2024 has 25 road features on the domain box, including one along the ridge through the mapped area (Figure 1, right).

- 4.0 % of drainage-line cells above 10³ m² lie within 5 m of a road line (6.5 % within 15 m); 0.7 % of those above 10⁵ m².
- Of the 182 filled patches deeper than 1 m, the 15 largest are 6 to 546 m from a TIGER road and only one is within 100 m. 3.9 % of the cells in those patches are within 15 m of one.
- Logging roads missing from TIGER are visible in the hillshade. I did not map them, so diversion by them is not measured.

**Domain.** Six channel exits leave the mapped area at 10⁴ m² or more (three nested); their basins total 0.49 km². Each outlet was then moved down its own flow path under one area cap, the smallest cap that brings the total to 3 km². The result is **5.15 km² with 3 outlets** (3.29, 1.50 and 0.35 km²), because the total jumps from 2.07 to 5.15 km² when one basin passes a confluence. The domain covers 99.3 % of the mapped area; 91 % of the domain lies outside it. Elevation 53 to 438 m.

## 6. Slope and area at both sites

![Figure 2](figures/cb1/fig2_slope_area.png)

**Figure 2.** Median slope against drainage area for all domain cells at both sites, with the steepness lines from section 3.

Coos Bay is steeper at equal area throughout. On hillslopes (under 100 m²) the median slope is 0.64 against 0.34. The gap narrows with area: at 5 × 10⁴, 1.2 × 10⁵ and 2.7 × 10⁵ m² the medians are 0.18, 0.13, 0.09 at Coos Bay against 0.16, 0.08, 0.07 at TTV, a factor of 1.1 to 1.5. Above about 10⁵ m² both sites fall below their steepness lines. The last Coos Bay bin (2.4 to 3.3 × 10⁶ m², 518 cells, median slope 0.10) is a steep reach just above the 3.29 km² outlet; I did not look into its cause.

## 7. Where the reading is weak

1. **Most of the measured network at Coos Bay is steep.** The median slope of the links above 10³ m² is 0.37 (0.25 at TTV), and 86 % of links are steeper than 0.10. If debris flows shape those reaches, the main k_s is not a stream-power steepness. The slope < 0.10 subset still gives Coos Bay 1.36 times TTV.
2. **The exponent differs between the sites.** Best-fit m is 0.40 at Coos Bay and 0.23 at TTV. The comparison at 0.33 is a comparison at a reference exponent that fits neither site best, and Figure 2 shows the gap between the sites narrowing at large area.
3. **The ground surface under forest rests on few points.** 0.15 ground points per m² under 83 % of the domain. Channel profiles over hundreds of metres should survive this; small-area drainage lines and anything on hillslopes may not. The two gridding rules differ by 0.53 in k_s (7.05 and 6.51), more than half the width of the interval.
4. **The interval covers tributary sampling only.** It does not include the gridding choice, the TTV uncertainty (4.30 to 5.36 by the same bootstrap), or the choice of domain. Scaling the 10.4 threshold by the low end of the TTV interval gives 9.2, still above 7.51.
5. **The domain is mostly not the mapped ground.** 91 % of it lies outside the mapped area, in basins that run 1 to 2 km down to larger valleys. The 3 km² rule produced 5.15 km².
6. **The registration rests on channel junctions.** The map's channels and the lidar's drainage lines are both flow paths on a grid, so they can agree for that reason. The contour check is weak. An error of 8 m does not matter for a domain-scale steepness; it would matter for channel heads.
7. **The lidar is from 2008 and the source areas from 1988.** Logging, roads and landslides in between are not assessed.
8. **U and D at Coos Bay are the directive's values.** I did not check them against their sources.
9. **Could not check:** whether the map's north is true north or grid north (the fitted rotation of −0.03° is relative to UTM grid north), and the map's vertical datum (the 2.0 m contour offset is a fit, not a datum statement).

## 8. Records

- Run directory `$GROUP_HOME/lemcvt_results/20261230T202131Z_cb1_coos_bay_steepness/`: `ks/ks_TTV.json`, `ks_tin/ks_CB.json`, `ks_nn/ks_CB.json`, `register/`, `domain/`, `numbers.json`.
- Scripts `reports/v2/scripts/cb1_{coarse,locate,view,grid,register,domain,ks,report}.py`. Job scripts and logs in `$SCRATCH/lemcvt_jobs/cb1/`.
- Lidar, rasters, TIGER roads and the Berkeley image are in `$SCRATCH/cb1/` only (purged after 90 days; the tile list and sizes are in `$SCRATCH/cb1/index/`). None is committed. The domain arrays needed to repeat the steepness are in the run directory.
- 16 Slurm jobs on serc, 0.82 core-hours of the 10 allowed. Six of them failed on script errors of mine and one hung for 23 minutes before I cancelled it; none affected a result.
- The D8 route has a two-cell loop on the southern margin of the 5 × 5 km grid, 4.8 km of path below the site and outside the domain. The area routed to the three outlets is 64 cells less than the cells that drain to them (of 5,145,986). Both come from the Addendum 14 routing code, which I did not change.
- No earlier file was changed. Nothing merged or tagged.
