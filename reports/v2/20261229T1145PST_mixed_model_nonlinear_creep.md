# Does the mixed model fail under either creep law? (Addendum 43)

2026-12-29 11:45 PST. Branch v2.3-tiles. Part A: Tennessee Valley, stored surfaces. Part B: Allegheny Plateau and Gabilan Mesa, new solves at 8, 4 and 2 m. Part C: channel heads on the stored Tennessee Valley surfaces. **Updated 2026-12-30 11:15 PST:** the 1 m Tennessee Valley run (job 57352463) ended at S_c 0.50, so G-1, G-2 and the 1 m head row are now read (sections 1, 2.2, 3, 5, 6, 7, 8.3). Nothing else in the report changed.

The mixed model is the one that puts creep and stream incision on every cell. The split models put creep on hillslopes and incision in channels.

## 1. Summary

- **The mixed model fails at all three sites under both creep laws.** With linear creep its relief is 6.6 to 15 times the real landscape's at 4 m and grows as the grid gets finer. With nonlinear creep its relief is 2.1 to 2.8 times and its channel steepness 2.4 to 3.4 times expected, at every grid, including 1 m at Tennessee Valley.
- **G-1 holds.** The incision share at 1 m is 0.117 (limit 0.15). At 8, 4, 2, 1 m it is 0.41, 0.28, 0.19, 0.12.
- **G-2 holds.** Steepness at 1 m is 2.58 (band 2.21 to 2.99). At 8, 4, 2, 1 m it is 2.44, 2.45, 2.60, 2.58.
- **G-3 holds at both sites.** Median creep export E rises from 8 to 4 m by 0.06 at Allegheny Plateau (0.88 to 0.94) and by 0.14 at Gabilan Mesa (0.70 to 0.84).
- **G-4 holds at both sites.** Allegheny Plateau: relief 2.50 times, steepness 3.39 times. Gabilan Mesa: 2.10 and 3.33. The Allegheny steepness depends on how it is averaged (section 7).
- **G-5 holds at Allegheny Plateau (0.79) and fails at Gabilan Mesa by 0.00002 (0.74998, lower limit 0.75).** Steepness sits at about three quarters of the slope-limit prediction at all three sites (0.75 at Tennessee Valley, seen before).
- **Heads: inside the 50 % density of the field heads** on every grid (1 m grid: 218 heads, median area 4,032 m², slope 0.47). On the map they are still in the wrong places: 34 m from the divide against 147 m, F 0.07 against 0.40.
- By the fixed meanings: the paper may say the mixed model fails at three sites under either creep law, and that nonlinear creep hides the grid dependence and does not remove it; it must not use channel heads as evidence for the partition.

## 2. State check, the 1 m job, and the reproduction checks

### 2.1 State

- v2.3-tiles was at `09363c7`, equal to origin. The Addendum 42 report is committed. Pastes a42-2 and its follow-up were not run.
- The working tree had one modified file that is not mine (`reports/v2/scripts/a33_figs.py`) and older untracked drafts. None of them is in this commit.
- The `channels` and `channel_heads` layers of `md1989_fig3.gpkg` were not read.
- **One job was cancelled: 57364945 (`a42_m`).** It was pending behind the 1 m job and would have rewritten the Addendum 42 measures and figures when the 1 m job ended. This directive says not to change earlier figures. `sbatch $SCRATCH/lemcvt_jobs/a42/a42_m.sbatch` brings it back if wanted. The 1 m job itself was not touched.

### 2.2 The 1 m job (57352463)

- Checked with `sacct` at the start (10:05 PST) and at the end (11:41 PST): RUNNING both times, 17 h 50 min of its 40 h limit used.
- 9 of 13 ladder steps accepted, none failed. Last accepted S_c 5.438 (incision share 0.644 there). Each step takes about 2 hours, so four more steps end near 20:30 PST if none fails.
- Per section 0.8 of the directive this report first went out without it (2026-12-29), with G-1, G-2 and the 1 m row of the head table pending and a 1 m row in Table 1 at S_c 5.44 for the record only. That row is now replaced by the finished run.
- When it ends, the Tennessee Valley measures, Part C and the figures need one rerun each (about 3 minutes of jobs, section 8.3).
- **Update, 2026-12-30.** The job ended COMPLETED at 03:32 PST after 33 h 41 min (33.68 core-hours by its own ledger, under its 60 core-hour guard). It reached S_c 0.50. One step failed (S_c 2.995, line search) and passed after one halving (4.036, then 2.995); no step was accepted with a flag. 15 solves, 213 Newton iterations. The Tennessee Valley measures, Part C and the figures were rerun on 2026-12-30 (jobs 57501569 and 57501570), and G-1, G-2 and the 1 m head row are read below. The 8, 4 and 2 m values did not change.

### 2.3 Reproduction checks

| Check | Required | Found | Result |
|---|---|---|---|
| Incision share, Tennessee Valley nonlinear, 8 / 4 / 2 m | 0.41 / 0.28 / 0.19 to 0.01 | 0.4058 / 0.2815 / 0.1861 | passes |
| Mass closure, every surface (22 surfaces) | 1e-6 | worst 6.7e-11 (Allegheny Plateau 1 m linear) | passes |
| Steepness code against the earlier code, every Tennessee Valley surface | same | identical | passes |
| Solver check, Allegheny Plateau 8 m (S_c = 1e12 against the linear solve) | 1e-8 relative | 4.7e-14 | passes |
| Solver check, Gabilan Mesa 8 m | 1e-8 relative | 1.1e-14 | passes |
| Linear mixed heads, distance from the divide at 1 / 2 / 4 / 8 m | 34 / 34 / 24 / 24 m | 34 / 34 / 24 / 24 m | passes |
| Linear mixed heads at 1 m | 320 heads, 720 m², 1.27, F 0.11 | 320, 720, 1.27, 0.11 | passes |
| 1 m linear surfaces solved again in double precision against the stored ones | (added) | largest difference 0.24 mm (Allegheny), 0.12 mm (Gabilan) | agrees |

### 2.4 Slope-limit prediction, printed before any Allegheny or Gabilan surface was read

Median of S_c ÷ (k_s A^-m) over the channel cells (study-area cells with area of at least 10⁴ m², not held). Written to `grids/prediction.json` at 10:20:48 PST; the first solve started at 10:22:11.

| Site | 8 m | 4 m | 2 m | 1 m |
|---|---|---|---|---|
| Tennessee Valley | 3.16 | 3.24 | 3.37 | 3.48 |
| Allegheny Plateau | 4.11 | 4.28 | 4.04 | 4.15 |
| Gabilan Mesa | 4.39 | 4.45 | 4.39 | 4.47 |

## 3. Part A: Tennessee Valley, stored surfaces

![Does nonlinear creep make the mixed model independent of the grid?](figures/a43/fig1_does_nonlinear_creep_make_the_mixed_model_grid_independent.png)

**Figure 1.** What it shows: the Tennessee Valley mixed model against grid spacing, with linear creep (red) and nonlinear creep (orange). (A) Channel steepness ÷ expected; thin gray line, the slope-limit prediction. (B) Median creep export E with the middle half. The 1 m nonlinear point was added on 2026-12-30.

**Table 1. Tennessee Valley, measures 1 to 6.**

| Grid (m) | Creep | S_c | Incision share | Mass closure | E, median (middle half) | Cells with E below 0; above 1 | Channel cells over 0.95 S_c: D8 slope; solver gradient | Slope-limit prediction | Channel steepness ÷ expected (lidar's) | Steepness ÷ prediction | Relief (m); lidar; ratio | Hillslope gradient ÷ lidar | Channel cells |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | linear | none | 0.998 | -8e-15 | 0.13 (-0.03 to 0.30) | 0.32; 0.02 | n/a | 3.16 | 4.55 (1.12) | n/a | 1,143; 271; 4.21 | 2.21 | 1,369 |
| 8 | nonlinear | 0.500 | 0.406 | +3e-14 | 0.61 (0.53 to 0.72) | 0.00; 0.04 | 0.05; 0.38 | 3.16 | 2.44 (1.12) | 0.77 | 739; 271; 2.72 | 1.27 | 1,369 |
| 4 | linear | none | 0.996 | +2e-13 | 0.13 (-0.08 to 0.43) | 0.33; 0.03 | n/a | 3.24 | 7.37 (1.04) | n/a | 2,105; 272; 7.73 | 3.65 | 2,775 |
| 4 | nonlinear | 0.500 | 0.281 | -7e-14 | 0.72 (0.66 to 0.81) | 0.00; 0.03 | 0.07; 0.49 | 3.24 | 2.45 (1.04) | 0.75 | 748; 272; 2.75 | 1.27 | 2,775 |
| 2 | linear | none | 0.982 | +2e-12 | 0.22 (-0.14 to 0.55) | 0.32; 0.05 | n/a | 3.37 | 12.27 (0.92) | n/a | 3,806; 273; 13.94 | 5.90 | 5,747 |
| 2 | nonlinear | 0.500 | 0.186 | -1e-12 | 0.81 (0.77 to 0.86) | 0.00; 0.04 | 0.09; 0.59 | 3.37 | 2.60 (0.92) | 0.77 | 762; 273; 2.79 | 1.27 | 5,747 |
| 1 | linear | none | 0.940 | +2e-11 | 0.42 (-0.05 to 0.64) | 0.27; 0.05 | n/a | 3.48 | 19.92 (0.99) | n/a | 7,841; 273; 28.69 | 9.08 | 12,125 |
| 1 | nonlinear | 0.500 | 0.117 | +8e-13 | 0.88 (0.86 to 0.91) | 0.00; 0.04 | 0.11; 0.65 | 3.48 | 2.58 (0.99) | 0.74 | 756; 273; 2.76 | 1.28 | 12,125 |

Split models at 1 m (stored): linear split model: relief ÷ lidar 0.94, gradient ÷ lidar 1.51, steepness ÷ expected 1.01; nonlinear split model: relief ÷ lidar 0.79, gradient ÷ lidar 0.96, steepness ÷ expected 1.04.

**The nonlinear runs.**

| Grid (m) | State | S_c reached | First rung | Solves (failed; flagged) | Newton iterations | Cells at the solver's clip | Core-hours |
|---|---|---|---|---|---|---|---|
| 8 | done | 0.5000 | 4.34 | 13 (0; 0) | 103 | 2.7% | 0.02 |
| 4 | done | 0.5000 | 12.06 | 13 (0; 0) | 120 | 3.9% | 0.21 |
| 2 | done | 0.5000 | 109.54 | 13 (0; 0) | 142 | 5.0% | 2.22 |
| 1 | done | 0.5000 | 643.42 | 15 (1; 0) | 213 | 5.9% | 33.68 |

Observations:

- **Linear creep.** Incision does almost all the work at every grid (share 0.94 to 1.00). Relief, hillslope gradient and steepness all grow without leveling as the grid gets finer: relief 4.2, 7.7, 13.9, 28.7 times the lidar's.
- **Nonlinear creep.** The incision share falls by about a third with each halving of the grid: 0.41, 0.28, 0.19, 0.12 at 8, 4, 2, 1 m. Median E rises: 0.61, 0.72, 0.81, 0.88. Over the same grids relief (2.72, 2.75, 2.79, 2.76 times), gradient (1.27, 1.27, 1.27, 1.28 times) and steepness (2.44, 2.45, 2.60, 2.58) hardly move.
- Steepness is 0.77, 0.75, 0.77, 0.74 of the slope-limit prediction.
- **Cells at the slope limit.** By the slope toward the downstream neighbor, 5, 7, 9, 11 % of channel cells are above 0.95 S_c. By the gradient the solver uses (steepest of all directions), 38, 49, 59, 65 %. Channel cells are steep across the valley, not along it.
- With linear creep about 30 % of channel cells have E below 0: incision above them removes more than uplift supplies, and creep brings the difference in from the sides. With nonlinear creep none do.
- The relief here leaves out held cells, as the directive says. Addendum 42's Table 7 included them (744, 751, 764 m against 739, 748, 762 m here).

Interpretation: the form is steady across grids under nonlinear creep while the process doing the work is not. That goes on to 1 m: the incision share falls again (0.19 to 0.12) while steepness stays where it was (2.60 to 2.58).

## 4. Part B: Allegheny Plateau and Gabilan Mesa

![Does the mixed model fail at all three sites under both creep laws?](figures/a43/fig2_does_the_mixed_model_fail_at_all_three_sites.png)

**Figure 2.** What it shows: relief, hillslope gradient and channel steepness as ratios to the real landscape (1, dashed), one row of panels per site. The mixed model is on the 4 m grid; the two split models are the stored 1 m surfaces.

### 4.1 Grids and held cells

- 8, 4 and 2 m grids were built for both sites from the filled 1 m lidar by block averaging, then filled and routed on their own.
- Domain area against the 1 m domain: Allegheny Plateau 1.185, 1.189, 1.247 km² (1 m: 1.252); Gabilan Mesa 1.290, 1.289, 1.274 km² (1 m: 1.294).
- Held cells: Allegheny Plateau 3, 4, 19 (1 m: 6); Gabilan Mesa 72, 147, 291 (1 m: 597), nearly all of them the trunk.
- No free cell lies below a held cell on any grid.
- **A departure from the directive's wording.** "Held cells carried over" was first done by holding every coarse cell that contains a 1 m held cell. That put held cells off the coarse grid's channels and the Allegheny 4 m domain shrank to 0.065 km². The grids used here apply the 1 m rules to each grid's own routing, which is how Addendum 26 built the Tennessee Valley grids. The first attempt (job 57411461) was discarded before any solve.

![Held cells, Allegheny Plateau, 4 m grid](figures/a43/held_cells_AP.png)

![Held cells, Gabilan Mesa, 4 m grid](figures/a43/held_cells_GM.png)

**Held-cell maps.** What they show: the 4 m grid of each site with the held cells marked. Both were looked at: at Allegheny Plateau the held cells are the outlets at the tile edge; at Gabilan Mesa they follow the same trunk as on the 1 m grid.

### 4.2 Solves

- S_c was reached on every grid at both sites: 0.288 at Allegheny Plateau and 0.400 at Gabilan Mesa, at 8, 4 and 2 m. So G-3, G-4 and G-5 are readable.
- Failed steps: one at Gabilan Mesa 4 m and two at Allegheny Plateau 2 m. Each passed after one halving. No step was accepted with a flag.
- The 2 m grids were run because the printed estimates were 0.80 and 0.65 core-hours (limit 5). They used 1.10 and 0.41.
- K0, D, U and S_c were not changed.

### 4.3 Allegheny Plateau

**Table 2. Allegheny Plateau, measures 1 to 6.** The split-model values under the table are the stored Addendum 38 values **at 1 m**.

| Grid (m) | Creep | S_c | Incision share | Mass closure | E, median (middle half) | Cells with E below 0; above 1 | Channel cells over 0.95 S_c: D8 slope; solver gradient | Slope-limit prediction | Channel steepness ÷ expected (lidar's) | Steepness ÷ prediction | Relief (m); lidar; ratio | Hillslope gradient ÷ lidar | Channel cells |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | linear | none | 0.988 | -1e-14 | 0.26 (0.16 to 0.59) | 0.11; 0.07 | n/a | 4.11 | 6.49 (0.62) | n/a | 827; 114; 7.23 | 2.39 | 482 |
| 8 | nonlinear | 0.288 | 0.179 | +7e-14 | 0.88 (0.82 to 1.15) | 0.00; 0.34 | 0.03; 0.27 | 4.11 | 3.37 (0.62) | 0.82 | 286; 114; 2.50 | 0.96 | 482 |
| 4 | linear | none | 0.953 | -1e-14 | 0.48 (0.31 to 0.76) | 0.12; 0.20 | n/a | 4.28 | 9.80 (0.26) | n/a | 1,761; 116; 15.24 | 4.76 | 966 |
| 4 | nonlinear | 0.288 | 0.109 | +2e-14 | 0.94 (0.88 to 1.10) | 0.00; 0.33 | 0.03; 0.32 | 4.28 | 3.39 (0.26) | 0.79 | 289; 116; 2.50 | 0.97 | 966 |
| 2 | linear | none | 0.859 | +1e-13 | 0.66 (0.50 to 0.97) | 0.16; 0.23 | n/a | 4.04 | 17.17 (0.10) | n/a | 3,461; 116; 29.86 | 7.90 | 2,155 |
| 2 | nonlinear | 0.288 | 0.065 | +6e-13 | 0.95 (0.93 to 1.07) | 0.00; 0.31 | 0.04; 0.34 | 4.04 | 3.08 (0.10) | 0.76 | 291; 116; 2.51 | 0.97 | 2,155 |
| 1 | linear | none | 0.654 | +7e-11 | 0.83 (0.74 to 1.14) | 0.12; 0.31 | n/a | 4.15 | 27.07 (1.10) | n/a | 6,006; 116; 51.75 | 10.82 | 4,430 |
| 1 | nonlinear | | not run | | | | | | | | | | |

Split models at 1 m (stored): linear split model: relief ÷ lidar 1.09, gradient ÷ lidar 1.25, steepness ÷ expected 1.06; nonlinear split model: relief ÷ lidar 1.01, gradient ÷ lidar 0.78, steepness ÷ expected 1.19.

**The nonlinear runs.**

| Grid (m) | State | S_c reached | First rung | Solves (failed; flagged) | Newton iterations | Cells at the solver's clip | Core-hours |
|---|---|---|---|---|---|---|---|
| 8 | done | 0.2880 | 5.82 | 13 (0; 0) | 118 | 2.4% | 0.01 |
| 4 | done | 0.2880 | 27.97 | 13 (0; 0) | 144 | 2.7% | 0.07 |
| 2 | done | 0.2880 | 156.50 | 17 (2; 0) | 271 | 3.3% | 1.10 |
| 1 | not run | | | | | | |

### 4.4 Gabilan Mesa

**Table 3. Gabilan Mesa, measures 1 to 6.** The split-model values under the table are the stored Addendum 38 values **at 1 m**.

| Grid (m) | Creep | S_c | Incision share | Mass closure | E, median (middle half) | Cells with E below 0; above 1 | Channel cells over 0.95 S_c: D8 slope; solver gradient | Slope-limit prediction | Channel steepness ÷ expected (lidar's) | Steepness ÷ prediction | Relief (m); lidar; ratio | Hillslope gradient ÷ lidar | Channel cells |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | linear | none | 0.966 | -2e-14 | 0.10 (-0.05 to 0.74) | 0.44; 0.08 | n/a | 4.39 | 4.75 (0.62) | n/a | 480; 123; 3.90 | 1.41 | 468 |
| 8 | nonlinear | 0.400 | 0.446 | +3e-14 | 0.70 (0.41 to 0.90) | 0.01; 0.09 | 0.12; 0.32 | 4.39 | 3.22 (0.62) | 0.73 | 255; 123; 2.08 | 0.98 | 468 |
| 4 | linear | none | 0.947 | -1e-13 | 0.32 (-0.09 to 0.89) | 0.28; 0.21 | n/a | 4.45 | 8.13 (0.44) | n/a | 811; 124; 6.56 | 2.23 | 922 |
| 4 | nonlinear | 0.400 | 0.306 | +3e-13 | 0.84 (0.59 to 0.96) | 0.00; 0.11 | 0.16; 0.41 | 4.45 | 3.33 (0.44) | 0.75 | 260; 124; 2.10 | 0.98 | 922 |
| 2 | linear | none | 0.911 | +4e-13 | 0.35 (-0.24 to 1.09) | 0.27; 0.29 | n/a | 4.39 | 12.39 (0.37) | n/a | 1,373; 124; 11.06 | 3.48 | 1,902 |
| 2 | nonlinear | 0.400 | 0.210 | -4e-13 | 0.90 (0.71 to 0.97) | 0.00; 0.13 | 0.18; 0.44 | 4.39 | 3.18 (0.37) | 0.72 | 264; 124; 2.13 | 0.98 | 1,902 |
| 1 | linear | none | 0.843 | -1e-12 | 0.55 (-0.16 to 1.37) | 0.29; 0.39 | n/a | 4.47 | 15.65 (0.84) | n/a | 2,215; 124; 17.82 | 5.00 | 3,896 |
| 1 | nonlinear | | not run | | | | | | | | | | |

Split models at 1 m (stored): linear split model: relief ÷ lidar 1.08, gradient ÷ lidar 1.33, steepness ÷ expected 1.00; nonlinear split model: relief ÷ lidar 1.14, gradient ÷ lidar 0.81, steepness ÷ expected 1.21.

**The nonlinear runs.**

| Grid (m) | State | S_c reached | First rung | Solves (failed; flagged) | Newton iterations | Cells at the solver's clip | Core-hours |
|---|---|---|---|---|---|---|---|
| 8 | done | 0.4001 | 8.30 | 13 (0; 0) | 111 | 1.1% | 0.01 |
| 4 | done | 0.4001 | 19.61 | 15 (1; 0) | 143 | 1.5% | 0.06 |
| 2 | done | 0.4001 | 33.10 | 13 (0; 0) | 133 | 1.8% | 0.41 |
| 1 | not run | | | | | | |

### 4.5 Observations at the two sites

- **Linear creep fails the same way as at Tennessee Valley.** Relief is 7 to 52 times the lidar's at Allegheny Plateau and 4 to 18 times at Gabilan Mesa, growing with every halving of the grid. Steepness is 6 to 27 and 5 to 16 times expected.
- **Nonlinear creep removes the growth and leaves a fixed excess.** Relief 2.50, 2.50, 2.51 times at Allegheny Plateau and 2.08, 2.10, 2.13 times at Gabilan Mesa. Steepness 3.37, 3.39, 3.08 and 3.22, 3.33, 3.18.
- **The hillslope gradient comes out right** under nonlinear creep at both sites (0.97 and 0.98 of the lidar's). S_c at these sites was fitted near the lidar's median gradient, so this is close to built in. At Tennessee Valley it is 1.27.
- **The load moves to creep as the grid gets finer.** Incision share 0.18, 0.11, 0.07 at Allegheny Plateau and 0.45, 0.31, 0.21 at Gabilan Mesa. Median E 0.88, 0.94, 0.95 and 0.70, 0.84, 0.90.
- **Steepness against the slope-limit prediction:** 0.82, 0.79, 0.76 at Allegheny Plateau and 0.73, 0.75, 0.72 at Gabilan Mesa.
- **Many Allegheny channel cells do not fall toward their downstream neighbor** under nonlinear creep: 195 of 482, 404 of 966 and 860 of 2,155 at 8, 4, 2 m (40 to 42 %). The route is fixed from the lidar, so the model surface can rise along it; there the incision term adds material. A third of the Allegheny channel cells have E above 1 for this reason. At Gabilan Mesa 11 to 13 % of channel cells do not fall, and at Tennessee Valley about 11 %.

**Table 4. Channel steepness ÷ expected, two ways of averaging.** The readings use the first, which is the one every earlier addendum used (geometric mean over channel cells that fall downstream). The second is the median over all channel cells, with the ones that do not fall counted as zero.

| Site, grid | Surface | Geometric mean of falling cells (used) | Cells that do not fall | Median of all cells |
|---|---|---|---|---|
| Tennessee Valley, 4 m | mixed, nonlinear | 2.45 | 295 of 2,775 | 2.21 |
| Tennessee Valley, 4 m | lidar | 1.04 | 148 of 2,775 | 1.28 |
| Allegheny Plateau, 4 m | mixed, nonlinear | 3.39 | 404 of 966 | 1.47 |
| Allegheny Plateau, 4 m | mixed, linear | 9.80 | 74 of 966 | 10.38 |
| Allegheny Plateau, 4 m | lidar | 0.26 | 0 of 966 | 1.24 |
| Gabilan Mesa, 4 m | mixed, nonlinear | 3.33 | 109 of 922 | 3.36 |
| Gabilan Mesa, 4 m | mixed, linear | 8.13 | 29 of 922 | 8.53 |
| Gabilan Mesa, 4 m | lidar | 0.44 | 0 of 922 | 0.97 |

- The lidar's own steepness on the new coarse grids (0.62, 0.26, 0.10 at Allegheny Plateau; 0.62, 0.44, 0.37 at Gabilan Mesa, in the tables) is pulled down by filled flats, which have a tiny positive slope on these grids and so enter the geometric mean. By the median it is 1.28, 1.24, 1.16 and 0.99, 0.97, 0.95. On the 1 m grids it is 1.10 and 0.84.

### 4.6 Split models

Creep along channels in a split model is zero by construction, so E is reported only for the mixed model and incision shares are not compared between the two kinds of model.

## 5. Part C: where does the mixed model with nonlinear creep start its channels?

![Where do the models start their channels?](figures/a43/fig3_where_do_the_models_start_their_channels.png)

**Figure 3.** What it shows: drainage area against slope at channel heads, Tennessee Valley. Dots and gray shading, the field heads and their density. Markers, median and middle half of the heads the rule finds on each surface; the orange triangle is the mixed model with nonlinear creep on its finest grid (1 m since 2026-12-30). The dashed line is area × slope² = 876 m². That line was calibrated to the mapped heads, so heads found by the rule fall near it by construction.

**Table 5. Heads by the rule.** The first four rows are the stored rows given in the directive.

| Surface | Grid (m) | Heads | Median area (m²) (middle half) | Median slope (middle half) | Median distance from the divide (m) (middle half) | F at 50 m | Share of the field heads' density enclosed by the contour through the median |
|---|---|---|---|---|---|---|---|
| Real landscape (stored) | 1 | 98 | 5,112 | 0.46 | 147 | 0.40 | |
| Nonlinear split (stored) | 1 | 45 | 5,616 | 0.43 | 128 | 0.23 | |
| Linear split (stored) | 1 | 436 | 1,296 | 0.99 | 65 | 0.21 | |
| Mixed, linear creep (stored) | 1 | 320 | 720 | 1.27 | 34 | 0.11 | |
| Mixed, nonlinear creep | 1 | 218 | 4,032 (3,888 to 4,320) | 0.47 (0.46 to 0.48) | 34 (13 to 71) | 0.07 | 48.6% (inside 50 %) |
| Mixed, nonlinear creep | 2 | 205 | 4,032 (3,888 to 4,320) | 0.47 (0.45 to 0.48) | 41 (17 to 84) | 0.11 | 49.3% (inside 50 %) |
| Mixed, nonlinear creep | 4 | 205 | 4,032 (3,888 to 4,464) | 0.47 (0.45 to 0.48) | 36 (12 to 77) | 0.09 | 49.7% (inside 50 %) |
| Mixed, nonlinear creep | 8 | 195 | 4,176 (4,032 to 4,464) | 0.47 (0.45 to 0.47) | 34 (12 to 68) | 0.10 | 46.9% (inside 50 %) |
| Mixed, linear creep | 1 | 320 | 720 (288 to 1,008) | 1.27 (1.05 to 2.89) | 34 (12 to 75) | 0.11 | 99.5% (outside 95 %) |
| Mixed, linear creep | 2 | 409 | 576 (288 to 1,008) | 1.46 (1.02 to 2.31) | 34 (12 to 68) | 0.11 | 100.0% (outside 95 %) |
| Mixed, linear creep | 4 | 510 | 576 (432 to 1,152) | 1.26 (0.94 to 1.52) | 24 (0 to 53) | 0.09 | 99.7% (outside 95 %) |
| Mixed, linear creep | 8 | 529 | 1,296 (1,008 to 1,728) | 0.84 (0.75 to 1.03) | 24 (0 to 51) | 0.10 | 85.1% (inside 95 %) |
| Lidar of the grid | 2 | 99 | 5,184 (3,456 to 7,632) | 0.46 (0.38 to 0.55) | 147 (121 to 182) | 0.39 | 34.8% (inside 50 %) |
| Lidar of the grid | 4 | 95 | 5,184 (3,456 to 7,776) | 0.45 (0.37 to 0.54) | 145 (124 to 182) | 0.38 | 35.9% (inside 50 %) |
| Lidar of the grid | 8 | 90 | 5,328 (3,600 to 8,208) | 0.44 (0.35 to 0.51) | 145 (118 to 182) | 0.40 | 36.6% (inside 50 %) |

Observations:

- The mixed model with nonlinear creep starts about 200 heads on every grid (195, 205, 205, 218 at 8, 4, 2, 1 m), twice the real landscape's 98 and fewer than with linear creep (320 to 529).
- Median area 4,032 m² and median slope 0.47 at 1 m and at 2 m. The contour of the field heads' density through that point encloses 48.6 % of the density at 1 m (49.3 % at 2 m, 49.7 % at 4 m, 46.9 % at 8 m): **inside 50 %**, close to its edge. The mixed model with linear creep is outside 95 % at 1, 2 and 4 m.
- The head slopes are packed just under S_c: middle half 0.45 to 0.48 against S_c 0.50. The area then follows from the rule (876 ÷ 0.47² is about 4,000 m²).
- On the map the heads are not where the real ones are. Median distance from the divide 34 m (13 to 71) at 1 m and 41 m (17 to 84) at 2 m, against 147 m for the real landscape and 128 m for the nonlinear split model. F at 50 m is 0.07 at 1 m and 0.11 at 2 m, no better than with linear creep (0.11), against 0.40 for the real landscape and 0.23 for the nonlinear split model.

Interpretation: in area and slope the mixed model with nonlinear creep lands on the field heads because its slopes are pinned near S_c 0.50, which is close to the field heads' median slope (0.46), and the rule's line does the rest. The area-slope plot does not tell it from the nonlinear split model. Distance from the divide and F still do.

## 6. Readings and expectations

| Reading | Rule | Value | Result | Planner expected | Held? |
|---|---|---|---|---|---|
| G-1 (Tennessee Valley, 1 m) | incision share at most 0.15 | 0.117 (0.186 at 2 m) | **holds** | holds | yes |
| G-2 (Tennessee Valley, 1 m) | steepness 2.21 to 2.99 | 2.580 (2.598 at 2 m) | **holds** | holds | yes |
| G-3, Allegheny Plateau | median E rises 8 to 4 m by at least 0.05 | 0.876 to 0.936, rise 0.059 | **holds** | holds | yes |
| G-3, Gabilan Mesa | same | 0.697 to 0.837, rise 0.139 | **holds** | holds | yes |
| G-4, Allegheny Plateau | relief at least 1.5 times and steepness at least 1.5 times, 4 m | 2.50 and 3.39 | **holds** (both halves) | likely | yes |
| G-4, Gabilan Mesa | same | 2.10 and 3.33 | **holds** (both halves) | uncertain | it holds |
| G-5, Allegheny Plateau | steepness 0.75 to 1.1 times the prediction, 4 m | 3.394 ÷ 4.279 = 0.793 | **holds** | uncertain | it holds |
| G-5, Gabilan Mesa | same | 3.3340 ÷ 4.4454 = 0.74998 | **fails**, by 0.00002 | uncertain | it fails |
| G-5, Tennessee Valley | seen before, not a test | 2.448 ÷ 3.243 = 0.755 | (inside) | | |
| H-1, heads | no pass or fail | inside 50 % at 1, 2, 4, 8 m | | inside 75 % | yes |

What the outcomes mean, by the meanings fixed in the directive:

- **G-3 and G-4 hold at both sites:** the paper may say that the mixed model fails at three sites under either creep law.
- **G-5 fails at Gabilan Mesa:** the slope limit is not a full explanation of the steepness there. Keep the numbers and drop the explanation for that site. The miss is in the fifth decimal, and the three sites give 0.755, 0.793 and 0.750, so the plain statement is that steepness sits at about three quarters of the prediction everywhere, at the bottom edge of the band that was set.
- **Heads inside the 75 % density:** Figure B does not separate the mixed model from the split model once both use nonlinear creep. The paper must not use channel heads as evidence for the partition. The figure can still show the threshold and the effect of the creep law.
- **G-1 and G-2 hold:** steady steepness is not convergence. The paper may say that nonlinear creep hides the grid dependence and does not remove it.

## 7. Where it is weak

- **G-1 and G-2 rest on one site.** The 1 m grid was run only at Tennessee Valley; at Allegheny Plateau and Gabilan Mesa the claim "nonlinear creep hides the grid dependence and does not remove it" rests on 8, 4 and 2 m. The 1 m run needed one halved step, and 5.9 % of its cells are at the solver's clip (5.0 % at 2 m).
- **The Allegheny steepness depends on the average.** 40 % of its channel cells do not fall downstream under nonlinear creep and are left out of the geometric mean. By the median of all channel cells the steepness is 1.47 at 4 m, which would fail the steepness half of G-4 (1.5) and put G-5 at 0.34. The relief half (2.50) does not depend on this. The reading above follows the statistic used in every earlier addendum; I did not choose between them after seeing the result, but the reader should know the result turns on it.
- **G-5 at Gabilan Mesa turns on the same choice in the other direction:** by the median of all cells it is 3.36 ÷ 4.45 = 0.756, inside the band.
- **The nonlinear law is used inside channels, where it was never meant to apply.** That is the mixed model's own assumption, and the point of the test.
- **S_c is not a field measurement at Tennessee Valley.** It is the lowest value with a steady solution. At Allegheny Plateau and Gabilan Mesa it comes from the E*-R* method and lies close to the lidar's median gradient. The steepness plateau scales with S_c, and so does the slope at the heads in Part C.
- **At Allegheny Plateau, Perron's D is three times the value from hilltop curvature.**
- **All surfaces are steady states, and routing is fixed from the lidar.** The cells that rise along their route are a product of the fixed routing.
- **Allegheny Plateau and Gabilan Mesa are compared at 8, 4 and 2 m, while the split models there are stored at 1 m.** Figure 2 mixes the two grids and says so.
- **The lidar's steepness on the new coarse grids is not a usable reference** by the geometric mean (section 4.5).
- **The new grids' domains differ a little from the 1 m domains** (Jaccard 0.93 to 0.99), because held cells are set on each grid's own routing.
- **The head match in area and slope is close to built in** (S_c near the field slope, and a line calibrated to the field heads). The 50 % class is also near its edge (49.3 %).

## 8. Appendices

### 8.1 Formulas as implemented

- **Mixed model.** On every cell that is not held: 0 = U + div(D grad z ÷ (1 − (|grad z| ÷ S_c)²)) − K0 A^m (z − z_recv) ÷ dL, with A and the receiver from the lidar's D8 routing on that grid. Linear creep is the same equation at S_c = 1e12, solved with one sparse factorization. Nonlinear creep is solved by Newton's method with a direct solver, stepping S_c down a geometric ladder (first rung 1.5 times the largest gradient of the linear surface, 12 steps, a failed step halved up to 4 times, the Addendum 32 acceptance rule).
- **Measure 1, incision share:** sum of K0 A^m S dx² over free cells ÷ (U × free area), S = (z − z_recv) ÷ dL, negative values included.
- **Measure 2, mass closure:** (uplift over free cells − incision − creep flux out through held cells and edges) ÷ uplift over free cells.
- **Measure 3, creep export:** E = 1 − (sum of incision over all free cells upstream of the cell, itself included) ÷ (U A), on channel cells: free, in the study area, D8 area of at least 10⁴ m². Median, quartiles, shares below 0 and above 1.
- **Measure 4:** share of channel cells with slope above 0.95 S_c, given two ways: the D8 slope toward the receiver, and the gradient magnitude the solver uses.
- **Measure 5, slope-limit prediction:** median over channel cells of S_c ÷ (k_s A^-m).
- **Measure 6:** relief = highest minus lowest free cell of the study area; hillslope gradient = median gradient over the Addendum 38 hillslope cells, ÷ the same on the same grid's lidar; steepness = exp(mean(ln(S A^m))) over channel cells with S above 0, ÷ k_s.
- **Heads:** surface brought to the 1 m lattice (bilinear), area × slope² of at least 876.3 m² on 12 m blocks, unsnapped, heads inside the study area; area and slope at the head's block on the surface itself; distance from the divide = longest upslope D8 path on the lidar's 12 m blocks; F at 50 m against the 67 mapped heads along the lidar's flow paths; density class from the contour of the field heads' density through the median.
- **Values.** Tennessee Valley: U 65 m/Myr, K0 1.338e-5, m 0.33, D 0.004643, S_c 0.50, k_s 4.859. Allegheny Plateau (Addendum 38 stored configuration): U 55 m/Myr, K0 1.165e-5, m 0.38, D 0.0100, S_c 0.28799, k_s 4.719. Gabilan Mesa: U 147 m/Myr, K0 6.217e-5, m 0.30, D 0.0124, S_c 0.40013, k_s 2.364. n = 1 everywhere.

### 8.2 Run ids and files

- Run directory: `$GROUP_HOME/lemcvt_results/20261229T181536Z_a43_mixed_nonlinear/` (`grids/`, `solve/<site>/`, `measure/<site>.json`, `heads/`, `post/`, `pub/`).
- Read from: Addendum 36 run `20261211T181538Z` (Tennessee Valley linear surfaces), Addendum 42 run `20261228T231908Z` (nonlinear surfaces), Addendum 38 run `20261217T165125Z` (Allegheny and Gabilan setup and split-model rows), Addendum 34 scorecard run `20261208T203543Z` (Tennessee Valley split surfaces), Addendum 35 run `20261210T183455Z` (head density).
- Code: `reports/v2/scripts/a43_common.py`, `a43_grids.py`, `a43_solve.py`, `a43_measure.py`, `a43_heads.py`, `a43_post.py`. Figures: `reports/v2/figures/a43/`. Job scripts: `$SCRATCH/lemcvt_jobs/a43/`.
- No package change. No earlier addendum's file or figure was changed.

### 8.3 Cost, by sacct

| Job | What | State | Elapsed | CPUs | Core-hours |
|---|---|---|---|---|---|
| 57411461 | grids, first attempt (discarded) | COMPLETED | 0:00:48 | 2 | 0.03 |
| 57411731 | grids | COMPLETED | 0:00:37 | 2 | 0.02 |
| 57412016 | Allegheny Plateau solves | COMPLETED | 1:12:04 | 1 | 1.20 |
| 57412017 | Gabilan Mesa solves | COMPLETED | 0:29:42 | 1 | 0.50 |
| 57412018 | Tennessee Valley measures | COMPLETED | 0:01:20 | 2 | 0.04 |
| 57412019 | heads | COMPLETED | 0:00:53 | 2 | 0.03 |
| 57412567 | Allegheny and Gabilan measures | COMPLETED | 0:01:20 | 2 | 0.04 |
| 57501569 | Tennessee Valley measures, rerun 2026-12-30 | COMPLETED | 0:01:05 | 2 | 0.04 |
| 57501570 | heads, rerun 2026-12-30 | COMPLETED | 0:00:38 | 2 | 0.02 |
| **Total** | | | | | **1.92** (guard 20) |

Not counted, as the directive says: job 57352463 (1 m, 33.68 core-hours by its own ledger, ended 2026-12-30). The tables and figures step ran on the login node (seconds).

The four short jobs are under the cluster's 10 minute guideline for job length; the measures of the three sites could have been one job.

### 8.4 Every choice made

1. **Held cells on each grid's own routing**, not by containment of the 1 m held cells (section 4.1). Tile exits with area of at least 10⁴ m² whose receiver is outside the tile are held; nested ones are not; at Gabilan Mesa the trunk inside the tile is held and the basin above the tile left out; the Addendum 26 rule for unanchored cells is applied (it added 14 cells at Allegheny Plateau 2 m).
2. **Routing window.** The coarse grids are routed on the 1 m box plus 400 m, snapped to 8 m, cut from the full-site filled lidar.
3. **Channel cells for measures 3 to 5** are free study-area cells with area of at least 10⁴ m². The same set gives the steepness.
4. **Measure 4 is given two ways** (D8 slope and solver gradient) because the directive's "slope" can be read either way and they differ by a factor of 6 to 10.
5. **Relief leaves out held cells** and is taken over the study area. This differs from Addendum 42's Table 7 by 2 to 5 m at Tennessee Valley, and from the stored Addendum 38 value for the linear mixed model at Allegheny Plateau (6,277 m there, 6,006 m here at 1 m).
6. **Steepness statistic:** the geometric mean over falling cells, as before, because the reading compares against values computed that way. The median of all cells is given beside it (Table 4).
7. **Split models at Tennessee Valley** were measured from the stored scorecard surfaces (linear split after 20 passes, nonlinear split after 5) with the same code; their gradient ratios reproduce the stored 1.51 and 0.96.
8. **S_c at Allegheny Plateau and Gabilan Mesa** are the unrounded stored values (0.28799, 0.40013). The Addendum 39 values and the Allegheny run at D = 0.0033 were not used.
9. **The 1 m linear surfaces of the two sites were solved again** in double precision, because the stored ones are single precision and mass closure to 1e-6 needs double. They agree with the stored ones to 0.24 mm.
10. **Estimate for the 2 m grids:** time per Newton iteration scaled with the number of unknowns to the power 1.6, iterations times 1.2, from the grid before.
11. **Figure 3** is a new file drawn from the base Figure B (without the Hergarten rows), with one marker added. The paper's figures were not edited.
12. **Lidar of the 2, 4, 8 m Tennessee Valley grids** was run through the head rule as an added row, to show the rule does not depend on the grid on the real surface.
13. **G-5 was read on unrounded values.** Rounded to two decimals Gabilan Mesa is 0.75.
14. **Job 57364945 was cancelled** (section 2.1).
15. A background shell loop that polled the scheduler every two minutes was used for part of the wait and then stopped, since the cluster's rules ask for job dependencies instead; the last measures job was chained with a dependency.
