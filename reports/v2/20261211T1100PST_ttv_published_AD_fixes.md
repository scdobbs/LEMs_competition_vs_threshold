# Tennessee Valley: the published fixes to the AD model's resolution dependence (Addendum 36)

Directive `reports/directives/2026-12-11T1000PST_v2_addendum_36_ttv_published_AD_fixes.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. No package change; no earlier addendum's file changed.
Run directory: `$GROUP_HOME/lemcvt_results/20261211T181538Z_a36_ttv_published_AD_fixes/`.

**Added 11 December, 11:30 PST (follow-up a36-2).** New section 8: Pelletier's fix (A4) rerun with D∞ areas (richdem) in the valley test and the incision coefficient, with Tables 3 to 5 and Figure 2 redrawn (`fig2_channel_cells_dinf.png`). New appendix D: every equation and quote the reader agent took from Pelletier (2010) and Hergarten (2020). The result does not change: with D∞ the ratio is 10.8, 11.0, 10.4, 9.43 (c = 0.01), the valley test labels 43 % of the 1 m cells, and 1 % of those are on the split network. No other fix was rerun; SPACE was not run. Sections 1 to 7 are as delivered.

**Added 11 December, 11:50 PST (paste a36-3).** New section 9: Pelletier's fix with his lidar smoothing and his exponent p = 2m, D∞ areas, a 2 × 2 of runs (Tables 6 to 9, `fig2_channel_cells_a4_smoothed.png`). The planner's three notes are recorded in appendix D. The primary row (smoothing, p = 2m, c = 0.01) gives ratios of 26.5, 23.5, 19.1, 15.8: not flat, and steeper than plain AD at every grid. Smoothing cuts the labeled cells from 43 % to 10 % at 1 m, but it also moves the D∞ flow lines off the lidar's D8 channel cells, which the solve still drains along; I do not think this row is a fair test of Pelletier's method (section 9, "Where this is weak"). Sections 1 to 8 are as delivered.

**Added 11 December, 12:30 PST (paste a36-4).** New section 10: the final A4 run, with everything on one surface (the smoothed lidar: its own D8 receivers, areas and slopes for the solve and the measure, D∞ areas for the valley test and w). Tables 10 to 15, `fig2_channel_cells_a4_final.png`. The primary row S2 gives 21.2, 20.4, 18.4, 16.1: flatter than plain AD on the same surface (14.3, 10.2, 6.90, 4.49) but not within 20 % (1.32 ×), and 16 to 21 × too steep. Section 9's R2 and R4 used mixed surfaces and are not tests of Pelletier's method; one line at the top of section 9 says so. Sections 1 to 9 are otherwise as delivered.

**Added 11 December, 13:00 PST (paste a36-5, cleanup, no new runs).** Summary item 5 now gives section 10's result. Table 1's two A4 rows are marked superseded. Figure 1 is redrawn: the two A4 lines of section 3.5 (c = 0.01 and 0.005) are replaced by section 10's S2 and its control S1, both labeled "on smoothed lidar"; note that these two are measured on the smoothed surface's own channel cells, the other lines on the lidar's. A note in section 10's prediction table records that the planner withdraws the Hergarten explanation.

One site, one parameter set (U = 65 m/Myr, K₀ = U/4.859, m = 0.33, n = 1, D = 0.004643 m²/yr), grids of 1, 2, 4 and 8 m. "Ratio" below is the channel steepness of the model surface divided by U/K₀, on study-area cells with A ≥ 10⁴ m². A ratio of 1 means the channels have the steepness the parameters ask for.

## 1. Summary

1. **Plain AD diverges.** The ratio is 19.9 at 1 m, 12.3 at 2 m, 7.37 at 4 m and 4.55 at 8 m, close to δ^-0.71.
2. **A1, width factor (Howard 1994; Perron et al. 2008): no change at 1 m.** Identical to plain AD at 1 m, bit for bit, and the ratio then rises with δ (23.0, 26.7, 31.2).
3. **A2, area smoothing (Perron et al. 2009): diverges** at all three filter widths. At 1 m the ratio falls to 13.6, 11.5 and 10.0 (5, 10, 20 m filters) but still changes 2.5 to 3.0 × from 1 to 8 m.
4. **A3, specific area (Bonetti et al. 2020; Litwin et al. 2025): no change at 1 m.** Identical to plain AD at 1 m. Across grids the change is halved (2.05 × against 4.37 ×), not removed.
5. **A4, Pelletier (2010), as published (D∞, smoothed lidar, p = 2m), on one surface:** 21.2, 20.4, 18.4, 16.1 (1.32 ×) against plain AD on the same surface 14.3, 10.2, 6.90, 4.49 (3.20 ×). Flatter than AD, not within 20 %, more than an order of magnitude too steep. 88 % of its valley cells at 1 m are more than 3 m from the split network. Sections 3.5, 8 and 9 are earlier implementations, superseded.
6. **A5, Hergarten (2020): partition, and it works.** At A_c = 5,000 m² the ratio is 0.92, 0.97, 1.02, 1.10 (F-2 holds, by a margin of 0.005 on the 20 % variation). It applies incision only where A ≥ A_c: 0.82 % of the 1 m cells, 90 % of the split network's cells among them, 78 % of them on the split network. Its relief (333 m) and hillslope gradient (1.94 × the lidar's) are those of the linear split model (402 m, 2.01 ×).
7. **Linear split model: converges.** 1.08, 1.10, 1.16, 1.14 on all cells with A ≥ 10⁴ m²; exactly 1.00 at every grid on its own network's cells.
8. **SPACE with diffusion (Part B): not run past the pilot; stopped by the cost rule.** In 0.30 Myr of the 4 m pilot the surface lowered at a steady 1.5 to 1.6 × U with no sign of slowing, and the ratio moved from 7.37 to about 7.2. Reaching steady state needs millions of years of model time: more than 40 core-hours.
9. **The measure itself moves by 21 % across grids on the lidar** (0.99, 0.92, 1.04, 1.12), which is the size of the F-2 tolerance. The A5 and split verdicts at the edge of 20 % should be read with that in mind.
10. **The forms of the fixes were read from the PDFs in `papers/` by a reader agent, not re-read by me** (section 6).

## 2. State check

- `v2.3-tiles` equals `origin/v2.3-tiles` at `78f1114`; the Addendum 35 report is committed. No disagreement between the directive and the repo was found.
- Read: the Addendum 25 report and `a25_fit.py`; the resolution sweep (`src/lemcvt/analyses/resolution_sweep.py`, `lemcvt.measure.slope_area`) and the Addendum 26 grid and fit scripts; the scorecard report sections 3 and 3.4.
- The plain AD run at 1 m reproduces Addendum 25's `AD_f35_25`: largest difference 0.0005 m (one float32 step at 8,000 m; both stored as float32).
- The scorecard's AD hillslope gradient is reproduced: 9.08 × the lidar's (lidar median 0.3733 on the 1,893,004 hillslope cells).
- The barred layers of `md1989_fig3.gpkg` were not read. Only the study-area polygon is used, through the Addendum 23 and 26 grid files.
- The Game Plan's literature review is not in the repo and I did not read it.
- Landlab was not installed. It is now in its own environment, `$GROUP_HOME/scdobbs-envs/landlab` (Landlab 2.10.1; spec `envs/landlab.yml`, lock `envs/landlab.lock.txt`). The `lemcvt` environment is unchanged.

## 3. Part A: the fixes

**Table 1.** Channel steepness ratio at each grid spacing, one row per run. "F-2" is the directive's convergence reading (varies by less than 20 % from 1 to 8 m and within 20 % of 1 at 1 m).

| run | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | at 1 m: ratio ÷ plain AD's | at 1 m: largest elevation difference from plain AD (m) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | cells labeled channel at 1 m | F-2 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain AD (no fix) | 19.9 | 12.3 | 7.37 | 4.55 | 4.37 | 1.00 | 0 (identical) | 7,980 | 9.08 |  | fails | diverges |
| A1 width factor w/δ, w = 1 m (Howard 1994; Perron et al. 2008) | 19.9 | 23.0 | 26.7 | 31.2 | 1.57 | 1.00 | 0 (identical) | 7,980 | 9.08 |  | fails | no change at 1 m |
| A2 area smoothing, 5 m (Perron et al. 2009) | 13.6 | 8.98 | 7.37 | 4.55 | 2.98 | 0.68 | 3,872 | 4,307 | 6.54 |  | fails | diverges |
| A2 area smoothing, 10 m | 11.5 | 8.23 | 5.65 | 4.55 | 2.53 | 0.58 | 4,694 | 3,629 | 5.91 |  | fails | diverges |
| A2 area smoothing, 20 m | 9.99 | 7.06 | 5.13 | 3.44 | 2.90 | 0.50 | 5,266 | 3,079 | 5.23 |  | fails | diverges |
| A3 specific area a = A/δ (Bonetti et al. 2020) | 19.9 | 15.4 | 12.2 | 9.72 | 2.05 | 1.00 | 0 (identical) | 7,980 | 9.08 |  | fails | no change at 1 m |
| A3, variant: a = A/δ and K × δ^-m | 19.9 | 18.9 | 18.6 | 19.1 | 1.07 | 1.00 | 0 (identical) | 7,980 | 9.08 |  | fails | no change at 1 m |
| A4 Pelletier (2010), c = 0.01 (superseded, section 10) | 11.2 | 10.8 | 10.6 | 9.78 | 1.14 | 0.56 | 4,492 | 3,489 | 5.02 | 50.46 % | fails | partition |
| A4 Pelletier (2010), c = 0.005 (superseded, section 10) | 12.3 | 11.9 | 11.6 | 10.8 | 1.14 | 0.62 | 3,501 | 4,482 | 5.51 | 50.46 % | fails | partition |
| A5 Hergarten (2020), A_c = 5,000 m² | 0.92 | 0.97 | 1.02 | 1.10 | 1.19 | 0.05 | 7,724 | 333 | 1.94 | 0.82 % | holds | partition |
| A5 Hergarten (2020), A_c = 1,000 m² | 1.29 | 1.38 | 1.42 | 1.34 | 1.11 | 0.06 | 7,665 | 341 | 1.49 | 1.92 % | fails | partition |
| A5 Hergarten (2020), A_c = 10,000 m² | 0.90 | 0.96 | 1.04 | 1.08 | 1.20 | 0.05 | 7,717 | 413 | 2.44 | 0.60 % | fails | partition |
| Linear split model | 1.08 | 1.10 | 1.16 | 1.14 | 1.07 | 0.05 |  | 402 | 2.01 | 0.71 % | holds | converges |
| For reference: the lidar, measured the same way | 0.99 | 0.92 | 1.04 | 1.12 | 1.21 | | | 273 | 1.00 | | | |

![Figure 1. Does any fix make AD's channel steepness independent of grid size?](figures/a36/fig1_steepness_vs_grid.png)

**Figure 1.** *What it shows:* Only Hergarten's fix (black) brings the AD model's channel steepness to the split model's (blue), near 1 at every grid spacing. Pelletier's on the smoothed lidar (green, solid) is flatter than plain AD on the same surface (green, dashed) but 16 to 21 × too steep; the others still change with grid spacing.

![Figure 2. Which cells do the fixes treat as channel?](figures/a36/fig2_channel_cells.png)

**Figure 2.** *What it shows:* In the same 400 m window at 1 m, Pelletier's valley test labels half the cells, in stripes along the D8 directions; Hergarten's threshold labels nearly the same lines as the split model's network.

The window is the scorecard's (rows 580 to 979, columns 520 to 919 of the 1 m domain lattice). The split network is the 876 m² area × slope² rule network on the lidar (`net_C`, the network of the Addendum 25 split runs), not the section 3.4 nonlinear network: it is the one the linear split control here is solved on.

### 3.1 Plain AD

The ratio grows as the grid is refined, with a log-log slope of -0.71 from 1 to 8 m. At 1 m the study area has 7,980 m of relief against the lidar's 273 m.

### 3.2 A1, width factor

Incision is multiplied by w/δ with w = 1 m. At δ = 1 m the factor is 1, the coefficients are bit-identical to plain AD's and so is the surface (F-1 holds). At coarser grids the factor is below 1, incision is weakened and the ratio rises: 23.0, 26.7, 31.2. Failure mode (a): the fix assumes a channel narrower than a cell, which at 1 m it is not.

### 3.3 A2, area smoothing

| run | filter in cells at 1, 2, 4, 8 m |
|---|---|
| A2 area smoothing, 5 m (Perron et al. 2009) | 5, 3, 1 (no filter), 1 (no filter) |
| A2 area smoothing, 10 m | 11, 5, 3, 1 (no filter) |
| A2 area smoothing, 20 m | 21, 11, 5, 3 |

The filter lowers the ratio everywhere it is more than one cell wide, and more for wider filters, but at no width does the ratio stop changing with δ: 2.98 ×, 2.53 × and 2.90 × from 1 to 8 m. Two things limit the comparison. A filter of fixed width in meters is one cell (no filter) on some coarse grids, so those entries are plain AD. And the widest filter tested is 20 m; Perron et al. (2009) chose the filter by experiment for each parameter set and give no single width, so a wider filter is not ruled out by this test. Failure mode (c) for the widths tested.

### 3.4 A3, specific drainage area

Incision is K₀ (A/δ)^m with δ in meters. This is Bonetti et al.'s form (K_a a^m with a ≈ A/Δx) and Litwin et al.'s test (K v₀^m held constant); both are in `papers/` and were followed. At 1 m it is plain AD, bit for bit (F-1 holds). Across grids the ratio goes 19.9, 15.4, 12.2, 9.72: a change of 2.05 × against plain AD's 4.37 ×. That agrees with Litwin et al.'s own statement that this "does reduce the dependence of steepness on the grid spacing but does not eliminate it in all cases."

The variant row reads the directive's sentence as two separate steps (a = A/δ and also K × δ^-m). It is flat (19.9, 18.9, 18.6, 19.1) at the 1 m plain AD value. I take that as a near-coincidence of exponents (plain AD scales as δ^-0.71 here and the variant multiplies incision by δ^-0.66), not as a published fix.

### 3.5 A4, Pelletier (2010)

| run | δ (m) | cells labeled channel, share of the study area | share of the split network's cells that are labeled | share of the labeled cells on the split network | valley cells with w > δ (count, share of valley cells) | Hergarten's factor |
|---|---|---|---|---|---|---|
| A4 Pelletier (2010), c = 0.01 | 1 | 50.46 % (1,015,538 of 2,012,633) | 0.70 | 0.01 | 13,555 (0.86 %) |  |
| A4 Pelletier (2010), c = 0.01 | 2 | 42.07 % (211,146 of 501,941) | 0.79 | 0.03 | 3,992 (1.23 %) |  |
| A4 Pelletier (2010), c = 0.01 | 4 | 32.32 % (40,746 of 126,085) | 0.80 | 0.06 | 845 (1.37 %) |  |
| A4 Pelletier (2010), c = 0.01 | 8 | 30.53 % (9,603 of 31,453) | 0.81 | 0.13 | 131 (0.92 %) |  |
| A4 Pelletier (2010), c = 0.005 | 1 | 50.46 % (1,015,538 of 2,012,633) | 0.70 | 0.01 | 8,073 (0.51 %) |  |
| A4 Pelletier (2010), c = 0.005 | 2 | 42.07 % (211,146 of 501,941) | 0.79 | 0.03 | 1,973 (0.61 %) |  |
| A4 Pelletier (2010), c = 0.005 | 4 | 32.32 % (40,746 of 126,085) | 0.80 | 0.06 | 226 (0.37 %) |  |
| A4 Pelletier (2010), c = 0.005 | 8 | 30.53 % (9,603 of 31,453) | 0.81 | 0.13 | 0 (0.00 %) |  |
| A5 Hergarten (2020), A_c = 5,000 m² | 1 | 0.82 % (16,457 of 2,012,633) | 0.90 | 0.78 |  | 100 |
| A5 Hergarten (2020), A_c = 5,000 m² | 2 | 1.55 % (7,783 of 501,941) | 0.87 | 0.75 |  | 50.0 |
| A5 Hergarten (2020), A_c = 5,000 m² | 4 | 3.10 % (3,913 of 126,085) | 0.87 | 0.72 |  | 25.0 |
| A5 Hergarten (2020), A_c = 5,000 m² | 8 | 5.95 % (1,872 of 31,453) | 0.88 | 0.74 |  | 12.5 |
| A5 Hergarten (2020), A_c = 1,000 m² | 1 | 1.92 % (38,569 of 2,012,633) | 0.98 | 0.36 |  | 44.7 |
| A5 Hergarten (2020), A_c = 1,000 m² | 2 | 3.68 % (18,467 of 501,941) | 0.95 | 0.35 |  | 22.4 |
| A5 Hergarten (2020), A_c = 1,000 m² | 4 | 7.28 % (9,183 of 126,085) | 0.95 | 0.33 |  | 11.2 |
| A5 Hergarten (2020), A_c = 1,000 m² | 8 | 16.17 % (5,086 of 31,453) | 0.98 | 0.30 |  | 5.59 |
| A5 Hergarten (2020), A_c = 10,000 m² | 1 | 0.60 % (12,129 of 2,012,633) | 0.77 | 0.91 |  | 141 |
| A5 Hergarten (2020), A_c = 10,000 m² | 2 | 1.15 % (5,751 of 501,941) | 0.76 | 0.88 |  | 70.7 |
| A5 Hergarten (2020), A_c = 10,000 m² | 4 | 2.20 % (2,779 of 126,085) | 0.75 | 0.87 |  | 35.4 |
| A5 Hergarten (2020), A_c = 10,000 m² | 8 | 4.37 % (1,374 of 31,453) | 0.76 | 0.87 |  | 17.7 |

- **The ratio is nearly independent of δ** (1.14 × from 1 to 8 m at both c), but it sits at 10 to 12. The fix removes most of the resolution dependence and leaves the channels an order of magnitude too steep. F-2 fails on the second condition.
- **The valley test does not find valleys on this lidar.** f < 1.2 holds for 50 % of the study-area cells at 1 m and 31 % at 8 m. Of the cells it labels at 1 m, 1 % are on the split network; it finds 70 % of the network's cells. Figure 2A shows why: D8 areas on a planar slope do not halve cleanly when the grid is refined, so the ratio is below 1.2 along stripes in the D8 directions.
- **w > δ is rare, not common.** With w = c A^½, 0.86 % of the 1 m valley cells have w > δ at c = 0.01 (13,555 cells, the trunk channels with A > 10⁴ m²) and 0.51 % at c = 0.005. Most labeled cells have small areas and widths of centimeters (median 0.017 m at 1 m), where the valley branch multiplies diffusion by δ/w, a factor of tens.
- The valley cells' incision uses (A/w)^m = (A^½/c)^m, a concavity of m/2. The ratio is still measured with the concavity fixed at 0.33, as directed.

By F-3 the fix is a partition (it treats cells by a per-cell label), but its labels are not the split model's channels.

### 3.6 A5, Hergarten (2020)

- **At A_c = 5,000 m² F-2 holds:** 0.92, 0.97, 1.02, 1.10. The variation is 1.195 ×, inside 1.2 by 0.005. At 10,000 m² it is 1.201 × and fails by 0.001; at 1,000 m² the ratio is 1.29 at 1 m and fails the second condition. So the fix works for A_c near the head areas and the verdict is sensitive to A_c.
- **The trend with δ is not zero:** the ratio rises with δ with a log-log slope of +0.09, opposite in sign to plain AD's -0.71 and an eighth of its size. Hergarten reports a residual dependence of his own (mean k_s between about 1.6 and 2.0 over his range of resolutions).
- **It is a partition.** Incision acts only where A ≥ A_c. At 5,000 m² those are 0.82 % of the 1 m study-area cells; 90 % of the split network's cells are among them and 78 % of them are on the split network (Figure 2B and C). The overlap is about the same at every grid.
- **The surface it makes is the split model's.** Relief at 1 m 333 m (split 402 m, lidar 273 m, plain AD 7,980 m); hillslope gradient 1.94 × the lidar's (split 2.01 ×, plain AD 9.08 ×).
- The factor √(2A_c)/δ is 100 at 1 m and 12.5 at 8 m for A_c = 5,000 m².

### 3.7 The linear split model

On all study-area cells with A ≥ 10⁴ m² the ratio is 1.08, 1.10, 1.16, 1.14 (F-2 holds). It is not exactly 1 because 9 to 13 % of those cells are not on the 876 m² network at each grid (the network is seeded at the 12 m heads) and are hillslope cells in the model. On the network's own cells the ratio is 1.00 at every grid, by construction. The median of S·A^m over all the cells is also exactly 1.00.

**Table 2.** Checks on the measure: the ratio on the split network's cells only, the median form, and the cells dropped for a zero or negative drop to their receiver.

| run | on the split network's cells only: 1 m | 2 m | 4 m | 8 m | median of S·A^m ÷ k_s: 1 m | 2 m | 4 m | 8 m | cells with S ≤ 0 dropped: 1 m | 2 m | 4 m | 8 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain AD (no fix) | 20.4 | 12.9 | 7.81 | 4.83 | 18.7 | 11.9 | 7.02 | 4.19 | 910 of 12,125 | 266 of 5,747 | 29 of 2,775 | 0 of 1,369 |
| A1 width factor w/δ, w = 1 m (Howard 1994; Perron et al. 2008) | 20.4 | 23.9 | 27.2 | 30.9 | 18.7 | 20.8 | 23.5 | 28.7 | 910 of 12,125 | 401 of 5,747 | 188 of 2,775 | 110 of 1,369 |
| A2 area smoothing, 5 m (Perron et al. 2009) | 14.2 | 9.49 | 7.81 | 4.83 | 13.2 | 8.85 | 7.02 | 4.19 | 782 of 12,125 | 138 of 5,747 | 29 of 2,775 | 0 of 1,369 |
| A2 area smoothing, 10 m | 12.0 | 8.74 | 6.09 | 4.83 | 11.5 | 7.96 | 5.40 | 4.19 | 607 of 12,125 | 111 of 5,747 | 7 of 2,775 | 0 of 1,369 |
| A2 area smoothing, 20 m | 10.4 | 7.58 | 5.54 | 3.66 | 10.0 | 6.81 | 4.99 | 3.39 | 443 of 12,125 | 73 of 5,747 | 6 of 2,775 | 3 of 1,369 |
| A3 specific area a = A/δ (Bonetti et al. 2020) | 20.4 | 16.2 | 12.8 | 10.1 | 18.7 | 14.7 | 11.7 | 9.36 | 910 of 12,125 | 309 of 5,747 | 93 of 2,775 | 18 of 1,369 |
| A3, variant: a = A/δ and K × δ^-m | 20.4 | 19.6 | 19.3 | 19.4 | 18.7 | 17.7 | 17.9 | 18.2 | 910 of 12,125 | 350 of 5,747 | 130 of 2,775 | 65 of 1,369 |
| A4 Pelletier (2010), c = 0.01 | 11.7 | 11.4 | 11.1 | 10.2 | 11.1 | 10.5 | 10.1 | 9.25 | 740 of 12,125 | 287 of 5,747 | 111 of 2,775 | 46 of 1,369 |
| A4 Pelletier (2010), c = 0.005 | 12.8 | 12.5 | 12.1 | 11.1 | 11.8 | 11.5 | 11.2 | 10.3 | 819 of 12,125 | 316 of 5,747 | 122 of 2,775 | 61 of 1,369 |
| A5 Hergarten (2020), A_c = 5,000 m² | 0.93 | 1.03 | 1.08 | 1.14 | 1.02 | 1.09 | 1.13 | 1.17 | 76 of 12,125 | 35 of 5,747 | 5 of 2,775 | 0 of 1,369 |
| A5 Hergarten (2020), A_c = 1,000 m² | 1.33 | 1.47 | 1.53 | 1.42 | 1.42 | 1.53 | 1.57 | 1.44 | 82 of 12,125 | 50 of 5,747 | 5 of 2,775 | 0 of 1,369 |
| A5 Hergarten (2020), A_c = 10,000 m² | 0.90 | 0.99 | 1.06 | 1.12 | 0.95 | 1.03 | 1.09 | 1.09 | 64 of 12,125 | 39 of 5,747 | 2 of 2,775 | 0 of 1,369 |
| Linear split model | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 180 of 12,125 | 155 of 5,747 | 55 of 2,775 | 19 of 1,369 |

## 4. Part B: SPACE with linear diffusion

**Stopped at the pilot by the cost rule (section 3 of the directive). No full run was submitted.**

The pilot: Landlab `SpaceLargeScaleEroder` with `LinearDiffuser` on the 4 m grid (192,311 core nodes), from the plain AD steady surface of that grid, case 1 of Litwin et al. (K_sed = K_br, V = 0, F_f = 0, H* = 1 m), time step 100 yr, 3,000 steps (0.30 Myr), job 55547631.

| model time (Myr) | mean rate of change ÷ U | mean elevation (m) | ratio (lidar D8, as Part A) | mean sediment thickness (m) |
|---|---|---|---|---|
| 0.03 | 1.53 | 1,256 | 7.27 | 0.106 |
| 0.06 | 1.53 | 1,253 | 7.29 | 0.095 |
| 0.09 | 1.54 | 1,250 | 7.26 | 0.088 |
| 0.12 | 1.55 | 1,247 | 7.24 | 0.085 |
| 0.15 | 1.56 | 1,244 | 7.24 | 0.085 |
| 0.18 | 1.58 | 1,240 | 7.22 | 0.083 |
| 0.21 | 1.59 | 1,237 | 7.17 | 0.081 |
| 0.24 | 1.60 | 1,234 | 7.27 | 0.080 |
| 0.27 | 1.62 | 1,231 | 7.22 | 0.079 |
| 0.30 | 1.62 | 1,228 | 7.24 | 0.077 |

- **Cost.** 0.51 s per step on one core, of which flow routing is 0.44 s, SPACE 0.06 s and diffusion 0.01 s. The estimate the script printed (2.2 core-hours for one case) is wrong and should be ignored: it assumes the rate of change decays, and when it does not, it falls back to the pilot's own length. The estimate below is by hand.
- **The surface is not relaxing.** The mean rate of lowering is 1.5 to 1.6 × U and is rising slowly, not decaying, so the pilot gives no e-folding time. The surface starts with a mean elevation of about 1,259 m and 2,107 m of relief. If steady state is anywhere near the split model's relief, about 1,000 m has to come off at about 100 m/Myr: 10 Myr, 100,000 steps, about 14 core-hours on the 4 m grid for one case. The 2 m grid has four times the cells and a higher start (plain AD ratio 12.3), so at least 60 core-hours; 8 m a few. One case on three grids is over the 40 core-hour stop, and Litwin et al. have four cases.
- **Why the plain AD steady surface is not near steady under SPACE (not tested).** With V = 0 and K_sed = K_br, SPACE with almost no sediment (mean 0.08 m against H* of 1 m) should erode nearly as plain AD does. The one clear difference is routing: Landlab routes D8 on the model's own surface each step, while Part A fixes routing from the lidar. If that is the cause, the plain AD steady surface of Part A is not steady under its own drainage either. I did not test this.
- **What the pilot does show:** over 0.30 Myr the ratio stays between 7.17 and 7.29 against plain AD's 7.37. It says nothing about the steady state.

F-4 is not evaluated.

**Options, for your decision.** (i) Approve the cost: roughly 100 core-hours for one case on 2, 4 and 8 m, with a checkpoint and the time to steady still uncertain. (ii) Start SPACE from the split model's surface or the lidar instead of the plain AD surface, which should be far closer to steady; this changes the directive's starting condition. (iii) Run 8 m and 4 m only. (iv) Fix the routing to the lidar's D8 inside the SPACE run, as in Part A; this departs from Landlab as Litwin et al. ran it.

## 5. The planner's expectations

| expectation | held? |
|---|---|
| A1 and A3 give no change at 1 m | Held, bit for bit. |
| A1 and A3 diverge like plain AD across grids | Not as stated. Both still change with δ, but A1 goes the other way (rises with δ, 1.57 ×) and A3 changes half as much as plain AD (2.05 × against 4.37 ×). |
| A2 converges only when the filter is wider than a few cells, by imposing its own length scale | Not held for the widths tested. No filter up to 20 m (21 cells at 1 m) converges. |
| A4 and A5 come closer to convergence, by labeling cells | Held for A5 (F-2 holds at A_c = 5,000 m²). A4 is flat across grids but at a ratio of 10 to 12. |
| Their labeled cells overlap the split network heavily | Held for A5 (0.90 and 0.78 at 1 m). Not held for A4: 1 % of its labeled cells are on the network. |
| A4's valley cells mostly have w > δ at 1 m | Not held: 0.86 % (c = 0.01). |
| SPACE reduces the steepening but does not remove its dependence on δ | Not tested (stopped at the pilot). |

## 6. Where this is weak

1. **The published forms were not re-read by me.** A reader agent extracted the equations, with equation and page numbers and quotes, from the PDFs in `papers/`; my attempts to open the PDFs directly failed (no PDF reader in the environments). The implementations match its report. The quotes in this report are from that report. They need a check against the pages before they go into a response to reviewers.
2. **The measure's own noise is about 20 %.** The lidar's ratio, measured the same way, varies 1.21 × across the four grids. F-2's verdicts for A5 at 5,000 m² (holds by 0.005) and 10,000 m² (fails by 0.001) are inside that noise.
3. **Cells with a zero or negative drop are dropped from the regression** (Table 2): 910 of 12,125 for plain AD at 1 m, 76 for A5. On the lidar's D8 the AD surfaces are not everywhere downhill. The median form, which keeps the count honest in a different way, gives the same picture.
4. **Routing is fixed from the lidar** on every grid, as directed. The Part B pilot suggests the plain AD surface may not be steady under its own routing (section 4); that is untested.
5. **A2 was tested to 20 m only**, and on coarse grids some filters are one cell.
6. **A4's valley test was applied as Pelletier describes it, with D8 routing.** A different router (he does not use plain D8 in every case; not checked) could label different cells. The 50 % labeled is a result of this implementation on this lidar.
7. **A4's and A3's coefficient** is K₀ (1 m)^m for area per unit width, chosen so the runs equal plain AD on 1 m hillslope cells. Pelletier's own K has different units and was not calibrated here.
8. **The split control's network differs with grid** (seeded from the 12 m heads on each grid), and the domain is rebuilt at each grid (the Addendum 26 grids); the domains overlap the 1 m domain with a Jaccard index of 0.955 to 0.969.
9. **One site, one parameter set.** At these field values plain AD is far from the landscape (7,980 m of relief); the ranking of fixes at fitted AD parameters could differ.

## 7. Appendices

### A. Every formula as implemented

Every Part A run solves, on one grid of spacing δ, the steady linear system

0 = U − cK_i (z_i − z_recv(i)) / dL_i + cD_i ∇²z_i

with D8 receivers and areas A fixed from the grid's own filled lidar, the outlets held at the lidar's elevations, no flux across the rest of the domain edge, the five-point Laplacian, and dL = δ or δ√2. The operators are the package's (`advection_diffusion_model` built with m = 0); one sparse LU solve (SuperLU) per run. Routing choice: fixed from the lidar of each grid.

| run | cK | cD |
|---|---|---|
| Plain AD | K₀ A^m | D |
| A1 | K₀ A^m (w/δ), w = 1 m | D |
| A2 | K₀ Ā^m, Ā the square moving average of A over the valid cells in the window | D |
| A3 | K₀ (A/δ)^m | D |
| A3 variant | K₀ δ^-m (A/δ)^m | D |
| A4 | K₀ (A/w)^m; w = δ where f ≥ 1.2, w = c A^½ where f < 1.2 | D where f ≥ 1.2; D δ/w where f < 1.2 |
| A5 | K₀ A^m √(2A_c)/δ where A ≥ A_c; 0 elsewhere | D |

- A4's f = A(δ) ÷ A(δ/2 → δ): the grid's filled surface interpolated bilinearly to δ/2 (cell centers; cells outside the domain carry no weight), pit-filled, D8-routed, and the largest area in each 2 × 2 block taken back to the δ lattice. w is not capped at δ.
- Split control: `PartitionedProfiler` on each grid's 876 m² network at K₀ and D; 1 m network 20,995 cells.
- Channel steepness: study-area cells with A ≥ 10⁴ m², not held, with a receiver in the domain (12,125, 5,747, 2,775, 1,369 cells at 1, 2, 4, 8 m); S = drop to the D8 receiver over dL on the model surface; k_s = exp(mean(ln S + m ln A)) over cells with S > 0; ratio = k_s ÷ 4.859.
- Relief: highest minus lowest model elevation over the study-area cells of the domain. Hillslope gradient: the scorecard's (`a34b_measure.hillslope_set`, gradient of the surface smoothed at σ = 2 m, median over the finite cells), from the stored float32 surfaces.
- SPACE pilot: each 100 yr step is `FlowAccumulator` (D8 on the current surface, runoff 1 m/yr), `SpaceLargeScaleEroder` (K_br = K₀, K_sed = K₀, m = 0.33, n = 1, F_f = 0, H* = 1 m, v_s = 0, φ = 0, no thresholds), `LinearDiffuser` (D), sediment = surface − bedrock (bedrock lowered to the surface where diffusion cut below it), then uplift U·dt at core nodes. Cells outside the domain are closed nodes; the held outlets are fixed-value nodes.

### B. Choices made

1. Grids: the Addendum 26 grids (block means of the full-site filled 1 m lidar, filled and D8-routed at each spacing, outlets at the block-mean lidar elevation) were reused, read only, in place of rebuilding the same thing. At 8 m one cell with no 4-connected path to an outlet is also held.
2. D = 0.0025 × 65/35 = 0.00464286 m²/yr, so that U/D equals `AD_f35_25`'s exactly.
3. K₀ from the 1 m domain's k_s (4.859) on every grid.
4. A2 window: the odd number of cells nearest width/δ, ties upward. By this rule 5 m is also one cell at 4 m and 10 m is one cell at 8 m (the directive names only 5 m at 8 m).
5. A3: the primary row is the papers' form; the directive's sentence read literally is the variant row.
6. A4: f from D8 areas; w not capped; coefficient as weakness 7.
7. Measure 1: the simple fixed-concavity regression on per-cell drops. The package's resolution-sweep estimator (10 m vertical interval, whole domain) is stored beside it in the run's JSON files and gives the same ordering (plain AD 13.6, 8.74, 5.84, 3.51).
8. F-2 "varies by less than 20 %": largest ÷ smallest over the four grids below 1.2.
9. Verdict words: A4 and A5 are "partition" by F-3 whatever F-2 gives; F-2 is its own column.
10. Figure 2: the scorecard's 400 m window, because one-cell lines cannot be seen at the scale of the whole study area; the split network is `net_C`.
11. Figure style: `a35_pubstyle.py`; Liberation Sans (no Arial or Helvetica on Sherlock). The three A5 lines share black and the three A2 lines share light blue, told apart by dashes.
12. SPACE: Litwin et al. give four cases and no single reference case; the pilot used case 1. Not stated there and set by me: porosity 0, no thresholds, no sediment at the start, D8 routing on the model's own surface with no depression handling (no pits appeared), time step 100 yr.
13. The A3 variant row is left off Figure 1; it is in Table 1.
14. Part A was run as one job for all four grids.

### C. Run ids, scripts and Slurm accounting

- Scripts: `reports/v2/scripts/a36_common.py`, `a36_fit.py`, `a36_tables.py`, `a36_figs.py`, `a36_space.py`, `a36_space_measure.py` (written, not used: no full SPACE run). Job scripts in `$SCRATCH/lemcvt_jobs/a36/`.
- Outputs: `<run>/fit/dx{1,2,4,8}.json`, `_surfaces.npz`, `_labels.npz`, `_pelletier.npz`, `_plain.npy`; `<run>/post/tables.json`, `tables.md`; `<run>/space/dx4_case1_pilot.json` and state; PDFs of the figures in `<run>/pub/`.
- Printed estimate for Part A before the solves: 2.2 core-hours (guard 40).

| job | what | elapsed | CPUs | core-hours |
|---|---|---|---|---|
| 55546798 | Part A, all four grids (1 m: 23 min; one 1 m solve 103 s) | 26:46 | 2 | 0.89 |
| 55546901 | Landlab environment build | 4:09 | 2 | 0.14 |
| 55547631 | SPACE pilot, 4 m | 26:01 | 1 | 0.43 |
| 55548919 | 1 m measures again, tables, figures | 0:39 | 2 | 0.02 |

The first pass of job 55546798 wrote no hillslope gradient at 1 m (a median over cells that included NaN at the domain edge); job 55548919 measured it again from the stored surfaces with the scorecard's finite-cell rule. An 8 m test of the fit script (5 s) and the final figure drawing were run on the login node.

Largest solve residual: 9 × 10⁻¹³ m/yr (plain AD at 1 m; relative 4 × 10⁻¹³).

## 8. Follow-up a36-2: Pelletier's fix with D∞ routing

**Result: the same as with D8.** The 50 % of cells labeled under D8 is not only a router artifact; D∞ labels 43 %.

What was run. Contributing area by D∞ (Tarboton 1997) from **richdem 2.4.3** (`rd.FillDepressions(epsilon=True)`, then `rd.FlowAccumulation(method="Dinf")`), not hand-written, on each grid's filled surface and on its bilinear δ/2 surface. f = A_D∞(δ) ÷ the largest A_D∞(δ/2) in each 2 × 2 block; valley where f < 1.2; w = c·A^½ on valley cells and δ on hillslope cells; incision coefficient K₀ (A_D∞/w)^m; diffusion D·δ/w on valley cells.

**Departure from Pelletier.** The slope in the incision term of the steady solve is still the drop to the lidar's D8 receiver, as in Part A, because the linear solve needs one receiver per cell. Only the area and the valley test are D∞. The channel steepness is measured exactly as in every other row (same cells, lidar D8 areas and receivers).

**Table 3.** Table 1's columns for A4 under both routers.

| run | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | at 1 m: ratio ÷ plain AD's | at 1 m: largest elevation difference from plain AD (m) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | cells labeled channel at 1 m | F-2 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A4 Pelletier (2010), D∞, c = 0.01 | 10.8 | 11.0 | 10.4 | 9.43 | 1.17 | 0.54 | 4,775 | 3,213 | 5.10 | 43.17 % | fails | partition |
| A4 Pelletier (2010), D∞, c = 0.005 | 12.0 | 12.2 | 11.6 | 10.5 | 1.17 | 0.60 | 3,935 | 4,053 | 5.54 | 43.17 % | fails | partition |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.01 | 11.2 | 10.8 | 10.6 | 9.78 | 1.14 | 0.56 | 4,492 | 3,489 | 5.02 | 50.46 % | fails | partition |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.005 | 12.3 | 11.9 | 11.6 | 10.8 | 1.14 | 0.62 | 3,501 | 4,482 | 5.51 | 50.46 % | fails | partition |

**Table 4.** Section 3.5's table for both routers.

| run | δ (m) | cells labeled valley, share of the study area | share of the split network's cells that are labeled | share of the labeled cells on the split network | valley cells with w > δ (count, share of valley cells) | median valley w (m) |
|---|---|---|---|---|---|---|
| A4 Pelletier (2010), D∞, c = 0.01 | 1 | 43.17 % (868,926 of 2,012,633) | 0.68 | 0.01 | 12,840 (0.94 %) | 0.034 |
| A4 Pelletier (2010), D∞, c = 0.01 | 2 | 30.54 % (153,291 of 501,941) | 0.66 | 0.03 | 3,546 (1.50 %) | 0.068 |
| A4 Pelletier (2010), D∞, c = 0.01 | 4 | 26.18 % (33,004 of 126,085) | 0.63 | 0.06 | 874 (1.76 %) | 0.125 |
| A4 Pelletier (2010), D∞, c = 0.01 | 8 | 30.54 % (9,605 of 31,453) | 0.69 | 0.11 | 134 (0.95 %) | 0.213 |
| A4 Pelletier (2010), D∞, c = 0.005 | 1 | 43.17 % (868,926 of 2,012,633) | 0.68 | 0.01 | 8,100 (0.59 %) | 0.017 |
| A4 Pelletier (2010), D∞, c = 0.005 | 2 | 30.54 % (153,291 of 501,941) | 0.66 | 0.03 | 1,876 (0.79 %) | 0.034 |
| A4 Pelletier (2010), D∞, c = 0.005 | 4 | 26.18 % (33,004 of 126,085) | 0.63 | 0.06 | 257 (0.52 %) | 0.062 |
| A4 Pelletier (2010), D∞, c = 0.005 | 8 | 30.54 % (9,605 of 31,453) | 0.69 | 0.11 | 0 (0.00 %) | 0.106 |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.01 | 1 | 50.46 % (1,015,538 of 2,012,633) | 0.70 | 0.01 | 13,555 (0.86 %) | 0.017 |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.01 | 2 | 42.07 % (211,146 of 501,941) | 0.79 | 0.03 | 3,992 (1.23 %) | 0.040 |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.01 | 4 | 32.32 % (40,746 of 126,085) | 0.80 | 0.06 | 845 (1.37 %) | 0.080 |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.01 | 8 | 30.53 % (9,603 of 31,453) | 0.81 | 0.13 | 131 (0.92 %) | 0.160 |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.005 | 1 | 50.46 % (1,015,538 of 2,012,633) | 0.70 | 0.01 | 8,073 (0.51 %) | 0.009 |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.005 | 2 | 42.07 % (211,146 of 501,941) | 0.79 | 0.03 | 1,973 (0.61 %) | 0.020 |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.005 | 4 | 32.32 % (40,746 of 126,085) | 0.80 | 0.06 | 226 (0.37 %) | 0.040 |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.005 | 8 | 30.53 % (9,603 of 31,453) | 0.81 | 0.13 | 0 (0.00 %) | 0.080 |

**Table 5.** The checks of Table 2 for the same rows.

| run | on the split network's cells only: 1 m | 2 m | 4 m | 8 m | cells with S ≤ 0 dropped: 1 m | 2 m | 4 m | 8 m |
|---|---|---|---|---|---|---|---|---|
| A4 Pelletier (2010), D∞, c = 0.01 | 11.2 | 11.6 | 11.1 | 9.88 | 708 | 262 | 99 | 42 |
| A4 Pelletier (2010), D∞, c = 0.005 | 12.5 | 12.9 | 12.3 | 10.8 | 803 | 301 | 134 | 59 |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.01 | 11.7 | 11.4 | 11.1 | 10.2 | 740 | 287 | 111 | 46 |
| A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.005 | 12.8 | 12.5 | 12.1 | 11.1 | 819 | 316 | 122 | 61 |

![Figure 2, panel A redrawn. Which cells do the fixes treat as channel?](figures/a36/fig2_channel_cells_dinf.png)

**Figure 2 (panel A with D∞).** *What it shows:* With D∞ areas Pelletier's valley test still labels 43 % of the cells, now as branching threads down every slope in place of D8 stripes; panels B and C are unchanged.

Observations.

1. **Ratio.** 10.8, 11.0, 10.4, 9.43 at c = 0.01 (D8: 11.2, 10.8, 10.6, 9.78); 12.0, 12.2, 11.6, 10.5 at c = 0.005. Variation 1.17 × from 1 to 8 m (D8 1.14 ×). F-2 fails on the second condition, as before: flat across grids, an order of magnitude too steep.
2. **Labeled cells.** 43.2 % of the 1 m study-area cells (D8 50.5 %), 30.5 % at 2 m, 26.2 % at 4 m, 30.5 % at 8 m. Of the 1 m labeled cells 1 % are on the split network; the test finds 68 % of the network's cells (D8 70 %).
3. **The stripes are gone, the threads are not.** In Figure 2A the labeled cells follow the lidar's fine roughness down every hillslope. On a 1 m lidar, D∞ flow gathers into threads a cell or two wide almost everywhere, and a thread's area does not halve when the grid is refined, so f stays below 1.2 along it. The median f at 1 m is 1.39, the lower quartile 0.68. This is my reading of the map; I did not test it (for example by smoothing the lidar before the test).
4. **w > δ is still rare:** 0.94 % of the 1 m valley cells at c = 0.01 (12,840 cells), 0.59 % at c = 0.005. Median valley width at 1 m is 0.034 m (c = 0.01).
5. **1 m surface:** relief 3,213 m and hillslope gradient 5.10 × the lidar's at c = 0.01 (D8: 3,489 m, 5.02 ×).

Where this is weak.

- **D∞ areas on D8 receivers.** On the measured channel cells (lidar D8 area ≥ 10⁴ m²) the D∞ area is a median 0.91 of the D8 area at 1 m, but its 5th percentile is 0.003: where the D∞ thread runs one cell to the side of the D8 line, the D8 cell carries almost no D∞ area and so almost no incision. The solve drains along the D8 line, so this mismatch, which comes from item 3 of the paste, weakens incision on part of every channel. A solve with D∞ slopes and D∞ receivers would not have it; that is not a linear one-receiver problem and was not attempted.
- **Pelletier's own lidar example was not reproduced.** I have not checked from the paper what smoothing or pit handling precedes his test on lidar; the reader agent's extract (appendix D) does not say.
- 72 % of the measured channel cells are labeled valley at 1 m; the other 28 % are treated as hillslope cells (w = δ).

Cost and jobs: 55551060 (failed after 1:54 on an unset shell variable in my job script, after building the richdem environment), 55551419 (stopped after 0:32 at my own plane check, which wrongly used a plane reaching the array edge, where richdem passes no flow; inside a no-data margin, as the domains are, richdem is exact on a plane and a valley), 55551829 (completed, 6:11, 2 CPUs). Together 0.29 core-hours against the guard of 10. The tables and the figure were made on the login node (seconds). Scripts `a36b_prep.py`, `a36b_dinf.py`, `a36b_fit.py`, `a36b_post.py`; richdem in its own environment `$GROUP_HOME/scdobbs-envs/richdem` (`envs/richdem.yml`, `envs/richdem.lock.txt`); outputs `<run>/dinf/`, `<run>/fit/dx*_a4dinf*`, `<run>/post/tables_a36b.*`.

### D. What the reader agent took from Pelletier (2010) and Hergarten (2020)

Copied from the reader agent's report, unedited apart from layout, for checking against the PDFs. The agent read equations from rendered page images and prose from extracted text. I have not opened the pages myself. Page numbers are journal pages.

**Planner's check, recorded from paste a36-3 (11 December).** The planner checked this appendix against both PDFs and reports that every quote and equation matches, with three notes. These are the planner's readings; I have not opened the pages.

- (a) The direction of Pelletier's f is stated in the text on p. 91 (area at δ over area at δ/2), not only in the Fig. 1 caption.
- (b) Pelletier's Eq. 3 writes m = p − b. That agrees with substituting w = cA^b only when p = 1. His p. 97 statement (m/n 0.35 to 0.60 implies p/n 0.7 to 1.2 when w ∝ A^½) gives p = 2m. Section 9 uses p = 2m; sections 3.5 and 8 used the exponent m on A/w.
- (c) Hergarten ran his test on a TIN "to avoid artifacts from the combination of the eight-neighbor (D8) flow-routing scheme with the standard four-neighbor diffusion scheme on a regular mesh" (p. 374). **A5 here uses exactly that combination (D8 routing, four-neighbor diffusion, regular grid). This is a stated departure from Hergarten's test set-up.** A5 was not rerun.
- Also from the paste: Pelletier (p. 96) smooths the 1 m lidar "by applying the diffusion equation with a diffusivity of 1 m2 kyr-1 for 10 kyr" before the valley test, because unsmoothed lidar noise "causes artificial flow patterns on hillslopes", then subsamples by factors of two. The reader agent's extract missed this.

**Pelletier (2010), Geomorphology 122, 91-98** (`papers/Pelletier_2010.pdf`)

- Eq. (1), p. 92: ∂z/∂t = (ρr/ρs)U − K((A/w)^p S^n − θc) if (A/w)^p S^n > θc; otherwise (ρr/ρs)U.
- Eq. (2), p. 92: w_v = c A^b, "where b ≈ 1/2 and c is a coefficient that varies between drainage basins (Leopold and Maddock, 1953)".
- Valley and hillslope test, p. 93: route flow on the original grid; then "the flow-routing method is applied to the same topography bilinearly interpolated to have a pixel width equal to one half of the original grid"; that area grid "is then subsampled to the same resolution as the original DEM, adopting the maximum value for contributing area within the 2×2 pixel subdomains"; "The ratio of these two contributing area maps is then computed and denoted as f."
- Eq. (5), p. 93: a = A/w_h if f ≥ 1.2; a = A/w_v if f < 1.2. "1.2 represents a useful default value."
- Widths: w_h = δ for sheetflooding, or w_h = (w_r/λ_r)δ if rilled.
- Values of c: assumed, not derived: 0.001 (synthetic basin, b = 1/2), 0.01 (Walnut Gulch), 0.005 (model runs).
- Eq. (7), p. 96: ∂z/∂t = (ρr/ρs)U + (δ/w) D∇²z − K(a^p S^n − θc) if a^p S^n > θc; otherwise (ρr/ρs)U + (δ/w) D∇²z. "On hillslopes with unconfined flow, the ratio δ/w is 1".
- Model runs, p. 97: p = n = 1, domain 150 × 600 m, 5 Myr, (ρr/ρs)U = 0.1 m/kyr, D = 3 m²/kyr, K = 0.005 /kyr, c = 0.005, θc = 0, δ from 0.625 to 5 m.
- Not found or unclear, per the agent: the direction of the ratio f is given only by the Fig. 1 caption (area at δ over area at δ/2).
- Not in the agent's extract: which router each of his examples uses. The statement in paste a36-2 (MFD and D∞, his section 2; D∞ with b = 1/2 and c = 0.01 in his Fig. 4) is the planner's and was not checked by the agent or by me.

**Hergarten (2020), Earth Surface Dynamics 8, 367-377** (`papers/Hergarten_2020_EGU_ESD.pdf`)

- Eq. (15), p. 373: E = α (A_c/δ²)^β K A^m S^n.
- Eq. (16), p. 373: E = (√(2A_c)/δ) K A^m S^n, with A_c a physical (dimensional) area.
- Quote, p. 373: "α = √2 provides a reasonable estimate for this range with simple numbers as α A_c^β = sqrt(2A_c). With this estimate, the scaling factor for the fluvial erosion rate is sqrt(2A_c)/δ".
- Where it comes from: β = 0.5 is chosen for convenience; the fitted reference values are α = 1.508, β = 0.478.
- Where applied, p. 374: "fluvial erosion acts only at sites where A ≥ A_c, while diffusion is active everywhere."
- Numerical test, p. 374: the Fig. 1 scenario (all parameters unity except m = 0.5; north and south boundaries at zero elevation, east and west periodic) extended by A_c = 10⁻⁵ and D = 10⁻⁵; TINs with N = 10⁵ to 10⁷ nodes, from a nearly flat start, unit uplift switched off at t = 50; large rivers defined by A ≥ 10⁻³.
- Result: with Eq. (16), mean k_s "varies between about 1.6 and 2.0" over that range.
- A separate parallel-river test (Fig. 9, δ = 0.1, 0.025, 0.01) checks Eq. (11) only, with A_e = d/δ.
- Not found or unclear, per the agent: the domain size of the TIN test is not stated explicitly (Fig. 1 grids are 100 × 100 at δ = 0.01 and 500 × 500 at δ = 0.002); time step not stated.

## 9. Paste a36-3: Pelletier's fix with his lidar smoothing and his exponent

**Superseded (added with paste a36-4).** R2 and R4 below used mixed surfaces (D∞ areas from the smoothed lidar, D8 receivers and slopes from the unsmoothed lidar). That hybrid was the planner's error, in the planner's words; R2 and R4 are not tests of Pelletier's method. Section 10 replaces them.

**Result.** The primary row, R4 (smoothing, p = 2m, c = 0.01), is not flat and is steeper than plain AD at every grid: 26.5, 23.5, 19.1, 15.8. Smoothing does cut the labeled cells (43 % to 10 % at 1 m). **But in this set-up smoothing also takes the D∞ area off the cells the solve drains along, so I do not read R4 as a fair test of Pelletier's method** (see "Where this is weak", item 1).

What was run. A4 only, D∞ areas from richdem as in section 8, all four grids, the same U, K₀, m and D.

- **Smoothing.** The filled 1 m lidar diffused with D·t = 10 m² (40 explicit steps of D·dt/δ² = 0.25, no flux at the data edge; the mean elevation is kept to 10⁻⁹ m). It moves the 1 m surface by a median 0.12 m (95th percentile 0.62 m). For 2, 4 and 8 m the smoothed 1 m surface is block-meaned (our grid convention; Pelletier subsampled). richdem fills it before routing.
- **Where the smoothed surfaces are used: only** for the D∞ areas, the f test (its bilinear δ/2 step included) and w. The steady solve's D8 receivers and slopes, the outlets, the domain and the channel steepness measure are the lidar's, exactly as in every other row.
- **Departure from the paste's wording.** The smoothing was done on a window of the full-site lidar (the four domain boxes plus at least 256 m on every side, 2,400 × 3,432 cells), not the whole site. The smoothing length √(2Dt) is 4.5 m, so the domain cells are the same to rounding. The window's corners are multiples of 8 m on the full-site lattice; the unsmoothed block means reproduce each grid's own lidar on 99.85 % or more of cells (the rest are filled pits).
- **Exponent.** R3 and R4: valley cells K₀ c^p (A/w)^p with w = c A^½, which is K₀ A^m exactly (asserted in the code); hillslope cells K₀ c^p (A/δ)^p; diffusion D δ/w on valley cells; p = 0.66. R2 keeps section 8's form, K₀ (A/w)^m. w is not capped.
- R1 is section 8's D∞ row at c = 0.01, reused, not rerun.

**Table 6.** Table 1's columns for the 2 × 2 and R4 at c = 0.005.

| run | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | at 1 m: ratio ÷ plain AD's | at 1 m: largest elevation difference from plain AD (m) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | cells labeled channel at 1 m | F-2 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1: no smoothing, exponent m, c = 0.01 (the a36-2 D∞ row) | 10.8 | 11.0 | 10.4 | 9.43 | 1.17 | 0.54 | 4,775 | 3,213 | 5.10 | 43.17 % | fails | partition |
| R2: smoothing, exponent m, c = 0.01 | 14.4 | 12.5 | 10.9 | 9.34 | 1.54 | 0.72 | 3,543 | 4,565 | 6.75 | 9.93 % | fails | partition |
| R3: no smoothing, exponent p = 2m, c = 0.01 | 14.6 | 16.4 | 16.5 | 15.3 | 1.13 | 0.73 | 4,065 | 3,931 | 6.99 | 43.17 % | fails | partition |
| R4 (primary): smoothing, exponent p = 2m, c = 0.01 | 26.5 | 23.5 | 19.1 | 15.8 | 1.67 | 1.33 | 1,441 | 8,786 | 11.7 | 9.93 % | fails | partition |
| R4 at c = 0.005 | 34.2 | 32.2 | 27.3 | 23.1 | 1.48 | 1.72 | 7,039 | 14,512 | 14.5 | 9.93 % | fails | partition |
| For reference: plain AD | 19.9 | 12.3 | 7.37 | 4.55 | 4.37 | 1.00 | 0 | 7,980 | 9.08 | | fails | diverges |

**Table 7.** Table 4's columns.

| run | δ (m) | cells labeled valley, share of the study area | share of the split network's cells that are labeled | share of the labeled cells on the split network | valley cells with w > δ (count, share of valley cells) | median valley w (m) |
|---|---|---|---|---|---|---|
| R1: no smoothing, exponent m, c = 0.01 (the a36-2 D∞ row) | 1 | 43.17 % (868,926 of 2,012,633) | 0.68 | 0.01 | 12,840 (0.94 %) | 0.034 |
| R1: no smoothing, exponent m, c = 0.01 (the a36-2 D∞ row) | 2 | 30.54 % (153,291 of 501,941) | 0.66 | 0.03 | 3,546 (1.50 %) | 0.068 |
| R1: no smoothing, exponent m, c = 0.01 (the a36-2 D∞ row) | 4 | 26.18 % (33,004 of 126,085) | 0.63 | 0.06 | 874 (1.76 %) | 0.125 |
| R1: no smoothing, exponent m, c = 0.01 (the a36-2 D∞ row) | 8 | 30.54 % (9,605 of 31,453) | 0.69 | 0.11 | 134 (0.95 %) | 0.213 |
| R2: smoothing, exponent m, c = 0.01 | 1 | 9.93 % (199,895 of 2,012,633) | 0.29 | 0.02 | 11,956 (3.76 %) | 0.047 |
| R2: smoothing, exponent m, c = 0.01 | 2 | 10.21 % (51,249 of 501,941) | 0.39 | 0.05 | 3,096 (4.02 %) | 0.131 |
| R2: smoothing, exponent m, c = 0.01 | 4 | 17.56 % (22,139 of 126,085) | 0.52 | 0.08 | 712 (2.15 %) | 0.172 |
| R2: smoothing, exponent m, c = 0.01 | 8 | 27.51 % (8,653 of 31,453) | 0.63 | 0.11 | 119 (0.93 %) | 0.232 |
| R3: no smoothing, exponent p = 2m, c = 0.01 | 1 | 43.17 % (868,926 of 2,012,633) | 0.68 | 0.01 | 12,840 (0.94 %) | 0.034 |
| R3: no smoothing, exponent p = 2m, c = 0.01 | 2 | 30.54 % (153,291 of 501,941) | 0.66 | 0.03 | 3,546 (1.50 %) | 0.068 |
| R3: no smoothing, exponent p = 2m, c = 0.01 | 4 | 26.18 % (33,004 of 126,085) | 0.63 | 0.06 | 874 (1.76 %) | 0.125 |
| R3: no smoothing, exponent p = 2m, c = 0.01 | 8 | 30.54 % (9,605 of 31,453) | 0.69 | 0.11 | 134 (0.95 %) | 0.213 |
| R4 (primary): smoothing, exponent p = 2m, c = 0.01 | 1 | 9.93 % (199,895 of 2,012,633) | 0.29 | 0.02 | 11,956 (3.76 %) | 0.047 |
| R4 (primary): smoothing, exponent p = 2m, c = 0.01 | 2 | 10.21 % (51,249 of 501,941) | 0.39 | 0.05 | 3,096 (4.02 %) | 0.131 |
| R4 (primary): smoothing, exponent p = 2m, c = 0.01 | 4 | 17.56 % (22,139 of 126,085) | 0.52 | 0.08 | 712 (2.15 %) | 0.172 |
| R4 (primary): smoothing, exponent p = 2m, c = 0.01 | 8 | 27.51 % (8,653 of 31,453) | 0.63 | 0.11 | 119 (0.93 %) | 0.232 |
| R4 at c = 0.005 | 1 | 9.93 % (199,895 of 2,012,633) | 0.29 | 0.02 | 5,706 (1.80 %) | 0.024 |
| R4 at c = 0.005 | 2 | 10.21 % (51,249 of 501,941) | 0.39 | 0.05 | 1,445 (1.88 %) | 0.065 |
| R4 at c = 0.005 | 4 | 17.56 % (22,139 of 126,085) | 0.52 | 0.08 | 237 (0.72 %) | 0.086 |
| R4 at c = 0.005 | 8 | 27.51 % (8,653 of 31,453) | 0.63 | 0.11 | 0 (0.00 %) | 0.116 |

![Figure 2A for R1 and R4. Which cells does Pelletier's valley test label once the lidar is smoothed?](figures/a36/fig2_channel_cells_a4_smoothed.png)

**Figure 2A, R1 beside R4.** *What it shows:* Smoothing the lidar first removes most of the hillslope threads (43 % of cells labeled down to 10 %), but what remains is arcs and strips beside the valleys and on slope breaks, not the channel lines.

### The prediction check (written in the paste before the run; not a pass or fail)

Hergarten (2020, p. 369, Eqs. 9 and 10; the planner's reading, not checked by me) argues that Pelletier's fix replaces δ by w, so channels should sit about as steep as plain AD on a grid of spacing w. Plain AD's four ratios fit 19.96 × δ^-0.712.

**Table 8.** Median w on the measured channel cells (lidar D8 area ≥ 10⁴ m² in the study area), plain AD's ratio at δ = that w, and the run's ratio.

| run | δ (m) | measured channel cells labeled valley | median w on the measured channel cells (m) | plain AD's ratio at δ = that w | median w, valley-labeled channel cells only (m) | plain AD's ratio at δ = that w | the run's ratio |
|---|---|---|---|---|---|---|---|
| R4 (primary): smoothing, exponent p = 2m, c = 0.01 | 1 | 32 % | 1.00 | 20.0 | 0.38 | 39.5 | 26.5 |
| R4 (primary): smoothing, exponent p = 2m, c = 0.01 | 2 | 42 % | 2.00 | 12.2 | 1.29 | 16.6 | 23.5 |
| R4 (primary): smoothing, exponent p = 2m, c = 0.01 | 4 | 56 % | 4.00 | 7.44 | 1.54 | 14.7 | 19.1 |
| R4 (primary): smoothing, exponent p = 2m, c = 0.01 | 8 | 67 % | 3.96 | 7.50 | 1.60 | 14.3 | 15.8 |
| R4 at c = 0.005 | 1 | 32 % | 1.00 | 20.0 | 0.19 | 64.8 | 34.2 |
| R4 at c = 0.005 | 2 | 42 % | 2.00 | 12.2 | 0.65 | 27.3 | 32.2 |
| R4 at c = 0.005 | 4 | 56 % | 3.63 | 7.96 | 0.77 | 24.1 | 27.3 |
| R4 at c = 0.005 | 8 | 67 % | 1.98 | 12.3 | 0.80 | 23.4 | 23.1 |
| R2: smoothing, exponent m, c = 0.01 | 1 | 32 % | 1.00 | 20.0 | 0.38 | 39.5 | 14.4 |
| R2: smoothing, exponent m, c = 0.01 | 2 | 42 % | 2.00 | 12.2 | 1.29 | 16.6 | 12.5 |
| R2: smoothing, exponent m, c = 0.01 | 4 | 56 % | 4.00 | 7.44 | 1.54 | 14.7 | 10.9 |
| R2: smoothing, exponent m, c = 0.01 | 8 | 67 % | 3.96 | 7.50 | 1.60 | 14.3 | 9.34 |

Said plainly:

- **On all measured channel cells they do not agree.** Most of those cells are not labeled valley (68 % at 1 m), so their w is δ, the median w is δ or close to it, and the prediction is just plain AD at that grid: 20.0, 12.2, 7.44, 7.50. R4 is 26.5, 23.5, 19.1, 15.8, which is 1.3 to 2.6 × higher.
- **On the valley-labeled channel cells only they agree loosely.** Median w is 0.38, 1.29, 1.54, 1.60 m, plain AD at those spacings is 39.5, 16.6, 14.7, 14.3, and R4 is within 1.1 to 1.5 × of that at every grid (closest at 8 m, 15.8 against 14.3). The same comparison at c = 0.005 is within 1.01 to 1.9 ×.
- I would not lean on either comparison, because of the area mismatch below.

### The planner's predictions

| prediction | held? |
|---|---|
| (i) Smoothing sharply cuts the share of cells labeled | Held at 1 and 2 m (43 % to 10 %, 31 % to 10 %). Weaker at 4 m (26 % to 18 %) and slight at 8 m (30.5 % to 27.5 %). |
| (i) and raises the share of labeled cells on the split network | Held in direction only: 0.011 to 0.021 at 1 m, 0.029 to 0.051 at 2 m, 0.062 to 0.076 at 4 m, 0.114 to 0.115 at 8 m. At the same time the share of the split network's cells that the test finds falls, 0.68 to 0.29 at 1 m. |
| (ii) R4 stays flat across grids (F-2, first condition) | Not held: 1.67 × from 1 to 8 m (log-log slope -0.25, against plain AD's -0.71). The flat rows are the unsmoothed ones, R1 (1.17 ×) and R3 (1.13 ×). |
| (ii) R4 stays near plain AD at δ ≈ w, well above 1 | Well above 1: held (15.8 to 26.5). Near plain AD at δ ≈ w: see the check above. |

Other observations.

1. **Exponent alone (R1 to R3, no smoothing):** the ratio rises from about 10 to about 15 and stays flat across grids. With p = 2m the hillslope cells' incision is K₀ c^p (A/δ)^p, which is below plain stream power for areas under 10⁴ m² at 1 m.
2. **Smoothing alone (R1 to R2):** the ratio at 1 m rises from 10.8 to 14.4 and the flatness is lost (1.54 ×).
3. **c matters more than before:** R4 at c = 0.005 is 34.2, 32.2, 27.3, 23.1, with 14,512 m of relief at 1 m.
4. **w > δ:** 3.8 % of the 1 m valley cells in R4 (11,956 cells), against 0.94 % unsmoothed, because fewer small-area cells are labeled.
5. **R4's 1 m surface** is further from the landscape than plain AD's: relief 8,786 m (plain AD 7,980 m), hillslope gradient 11.7 × the lidar's (9.08 ×).

### Where this is weak

1. **The smoothed D∞ areas are not on the cells the solve drains along.** Smoothing shifts the flow lines by a cell or more. On the measured channel cells (lidar D8 area ≥ 10⁴ m²) the D∞ area as a fraction of the D8 area is:

   | | 1 m | 2 m | 4 m | 8 m |
   |---|---|---|---|---|
   | median, unsmoothed / smoothed | 0.91 / 0.004 | 0.84 / 0.024 | 0.86 / 0.214 | 0.89 / 0.623 |

   At 1 m the smoothed D∞ area on a typical lidar channel cell is 0.4 % of its D8 area. Those cells therefore get almost no incision coefficient, whichever branch they fall in, while the solve still routes every slope along them. The rise of R4's ratio toward fine grids follows this mismatch (0.004, 0.024, 0.21 and larger at 8 m). So R2 and R4 measure the hybrid the paste specifies (smoothed D∞ areas, unsmoothed D8 receivers), and their steepness is at least partly made by it. Section 8 flagged the same effect in a milder form for the unsmoothed rows (median 0.91, 5th percentile 0.003).
2. **A fair test needs receivers, slopes, areas and the measure on one surface.** Two ways to get there, neither run: (a) do the whole A4 problem on the smoothed lidar (its own D8 for the solve and the measure, D∞ for the areas), or (b) solve with D∞ slopes and D∞ partitioning, which is not a one-receiver linear problem. Option (a) is cheap and I recommend it if Pelletier's fix is to be judged in the paper.
3. **The valley test still does not pick the channels after smoothing** (Figure 2A, panel B; 2 % of labeled cells on the split network at 1 m, and 32 % of the measured channel cells labeled). That observation does not depend on the solve, only on the routing and the test, but it does depend on the split network being drawn on the unsmoothed lidar's D8 lines: a network one cell to the side of a D8 line counts as a miss here. I did not measure the overlap with a tolerance.
4. **Block means, not subsampling,** for the 2, 4 and 8 m smoothed surfaces.
5. **Hergarten's argument and the p. 96 and p. 97 statements of Pelletier are the planner's readings** from the paste; I have not opened the pages.
6. The prediction check's "plain AD at δ = w" extrapolates the plain AD line below 1 m (to 0.38 and 0.19 m), outside the grids run.

Cost and jobs: 55552980 (completed, 10:49, 2 CPUs, 0.36 core-hours; the printed estimate was 0.5, the stop 5). Scripts `a36c_prep.py`, `a36c_fit.py`, `a36c_post.py`, and `a36b_dinf.py` with the argument `s`; outputs `<run>/dinf/dx*_Zs*.npy`, `dx*_As*.npy`, `smooth.json`, `<run>/fit/dx*_a4s*`, `<run>/post/tables_a36c.*`.

**Table 9.** The checks of Table 2 for these rows.

| run | on the split network's cells only: 1 m | 2 m | 4 m | 8 m | cells with S ≤ 0 dropped: 1 m | 2 m | 4 m | 8 m |
|---|---|---|---|---|---|---|---|---|
| R1: no smoothing, exponent m, c = 0.01 (the a36-2 D∞ row) | 11.2 | 11.6 | 11.1 | 9.88 | 708 | 262 | 99 | 42 |
| R2: smoothing, exponent m, c = 0.01 | 15.0 | 13.2 | 11.5 | 9.77 | 836 | 256 | 81 | 30 |
| R3: no smoothing, exponent p = 2m, c = 0.01 | 15.3 | 17.5 | 17.8 | 16.1 | 577 | 199 | 68 | 19 |
| R4 (primary): smoothing, exponent p = 2m, c = 0.01 | 27.5 | 24.6 | 20.4 | 16.6 | 786 | 279 | 79 | 16 |
| R4 at c = 0.005 | 35.4 | 33.5 | 28.2 | 23.6 | 925 | 368 | 139 | 65 |

## 10. Paste a36-4: Pelletier's fix on one consistent surface (final A4 run)

**Result.** With receivers, areas, slopes, the valley test and the measure all taken from the smoothed lidar, Pelletier's fix (S2) gives channel steepness ratios of 21.2, 20.4, 18.4, 16.1 at 1, 2, 4, 8 m. That is much flatter across grids than plain AD on the same surface (S1: 14.3, 10.2, 6.90, 4.49), but it still varies 1.32 × (the limit is 1.2) and it is 16 to 21 × steeper than the parameters ask for. F-2 fails. The verdict for A4 stays "partition": it weakens the grid dependence by labeling cells, and the labeled cells are mostly not the channel network.

R2 and R4 of section 9 are not tests of Pelletier's method: they mixed surfaces (the planner's error, stated in the paste). This section replaces them. Per the paste, no further A4 variants will be requested.

### What was run

- **Surface.** Section 9's smoothed surfaces, reused, not recomputed: the 1 m lidar diffused with D·t = 10 m², block-meaned to 2, 4 and 8 m.
- **From that surface only, on each grid:** the fill; D8 receivers, D8 areas and slopes for the steady solve and for the measure; D∞ areas (richdem, section 9's files) for the f test, its bilinear δ/2 step and w.
- **Outlets.** The same held cells as before, held at the smoothed (filled) surface's elevation. Same domain mask and study area. U, K₀, m, D unchanged (K₀ from the 1 m lidar's k_s).
- **Rows.** S0: the smoothed lidar itself, measured, no solve. S1: plain AD. S2 (primary): valley cells (f < 1.2) K₀ c^p (A_D∞/w)^p with w = c A_D∞^½ and diffusion D δ/w; hillslope cells K₀ c^p (A_D∞/δ)^p and diffusion D; p = 0.66, c = 0.01. S3: as S2 with the smoothed surface's D8 area in place of A_D∞ in the incision coefficient (f test and w stay D∞). S2 at c = 0.005.
- **Measure.** Study-area cells with smoothed-surface D8 area ≥ 10⁴ m², S = drop to the cell's own receiver over the step length, k_s = exp(mean(ln S + m ln A)), ratio = k_s ÷ 4.859.
- **Routing the smoothed surface (my choice; the paste does not say how).** A priority flood with the package's rule (Barnes et al. 2014, the same 10⁻¹² aggradation), seeded at the held cells only and confined to the domain, then the package's D8 receivers and areas. The package's own flood seeds at every cell next to no-data; a first attempt that used it lost 39 % of the 8 m domain's area through the domain edge and was discarded before any solve. With the flood used here every non-held cell has a receiver inside the domain and the area arriving at the held cells equals the domain's area exactly on all four grids (Table 12).

**Table 10.** Table 1's columns. "S1" is the control the other rows are compared with at 1 m.

| row | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | at 1 m: ratio ÷ S1's | at 1 m: largest elevation difference from S1 (m) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | F-2 |
|---|---|---|---|---|---|---|---|---|---|---|
| S0: the smoothed lidar itself (no solve) | 0.69 | 0.74 | 0.78 | 0.82 | 1.20 | 0.05 |  | 271 | 0.98 | fails |
| S1: plain AD on the smoothed routing | 14.3 | 10.2 | 6.90 | 4.49 | 3.20 | 1.00 | 0.00 | 5,259 | 6.97 | fails |
| S2 (primary): Pelletier, D∞, p = 2m, c = 0.01 | 21.2 | 20.4 | 18.4 | 16.1 | 1.32 | 1.48 | 981 | 5,577 | 9.88 | fails |
| S3: as S2, D8 area in the incision coefficient | 24.5 | 22.9 | 19.5 | 16.7 | 1.47 | 1.71 | 1,730 | 6,767 | 11.1 | fails |
| S2 at c = 0.005 | 30.0 | 29.8 | 26.7 | 23.4 | 1.28 | 2.09 | 4,992 | 10,001 | 13.3 | fails |
| For reference: plain AD on the lidar's routing (section 3.1) | 19.9 | 12.3 | 7.37 | 4.55 | 4.37 | | | 7,980 | 9.08 | fails |

**Table 11.** The checks of Table 2.

| row | median form of the ratio: 1 m | 2 m | 4 m | 8 m | on the split network's cells only: 1 m | 2 m | 4 m | 8 m | cells with S ≤ 0 dropped: 1 m | 2 m | 4 m | 8 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0: the smoothed lidar itself (no solve) | 1.30 | 1.31 | 1.31 | 1.31 | 0.52 | 0.68 | 0.74 | 0.86 | 0 | 0 | 0 | 0 |
| S1: plain AD on the smoothed routing | 13.0 | 9.55 | 6.29 | 4.08 | 16.9 | 11.8 | 7.79 | 4.70 | 469 | 140 | 15 | 0 |
| S2 (primary): Pelletier, D∞, p = 2m, c = 0.01 | 21.5 | 21.4 | 19.4 | 16.8 | 25.0 | 23.1 | 20.0 | 16.8 | 215 | 69 | 31 | 12 |
| S3: as S2, D8 area in the incision coefficient | 24.0 | 22.5 | 19.7 | 17.0 | 27.6 | 25.1 | 21.3 | 17.5 | 376 | 173 | 64 | 25 |
| S2 at c = 0.005 | 28.1 | 27.9 | 25.2 | 22.9 | 33.5 | 32.8 | 28.0 | 23.9 | 431 | 214 | 109 | 56 |

All 16 solves closed: the largest relative residual is 1.1 × 10⁻¹¹ (S2 at c = 0.005, 1 m).

**Table 12.** The smoothed routing, and the D∞ ÷ D8 area ratio on the measured channel cells (asked for S2 and S3; it is the same for both because they share the areas).

| δ (m) | measured channel cells (smoothed D8 area ≥ 1e4 m²) | the lidar routing's count | share that are also lidar-routing channel cells | share on the split network | cells raised by the fill by more than 1 cm | largest fill (m) | area reaching the held cells ÷ domain area | D∞ ÷ D8 area on the measured channel cells: median | 5th percentile | 95th percentile |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10,151 | 12,125 | 0.183 | 0.184 | 573 | 0.40 | 1.000000 | 0.017 | 0.0005 | 1.01 |
| 2 | 5,090 | 5,747 | 0.346 | 0.349 | 134 | 0.38 | 1.000000 | 0.047 | 0.0020 | 1.03 |
| 4 | 2,567 | 2,775 | 0.578 | 0.559 | 38 | 0.35 | 1.000000 | 0.205 | 0.0078 | 1.07 |
| 8 | 1,316 | 1,369 | 0.862 | 0.795 | 17 | 0.41 | 1.000000 | 0.632 | 0.0287 | 1.15 |

### What the rows say

1. **S0, the smoothed lidar, reads 0.69 to 0.82, not 1.** Smoothing lowers the measured channel steepness by 18 to 31 %, more on fine grids. K₀ was left at the unsmoothed 1 m value as the paste says, so every ratio in Table 10 is against the unsmoothed lidar's k_s. The median form of S0 is 1.30 at every grid; the two forms disagree because many smoothed channel cells have very low slopes (valley floors), which pull the log mean down.
2. **S1, plain AD, still diverges:** 3.20 × from 1 to 8 m, log-log slope -0.56 (plain AD on the lidar's routing: 4.37 ×, -0.71). The fit is 14.67 × δ^-0.559.
3. **S2 is much flatter than S1 but not flat:** 1.32 ×, slope -0.13. It is above S1 at every grid (1.48 × at 1 m, 3.6 × at 8 m).
4. **S3 is close to S2:** higher by 16, 12, 6 and 4 % at 1, 2, 4, 8 m. Swapping D∞ for D8 area in the incision coefficient does not bring the ratio down or flatten it (1.47 ×).
5. **c still matters:** at c = 0.005 the ratio is 30.0, 29.8, 26.7, 23.4 (1.28 ×).
6. **None of the 1 m surfaces is a landscape:** relief 5,259 m (S1), 5,577 m (S2), 6,767 m (S3), 10,001 m (c = 0.005); hillslope gradient 7 to 13 × the lidar's.

### The D∞ and D8 areas still do not sit on the same cells

On one surface the median D∞ ÷ D8 area on the measured channel cells is still 0.017 at 1 m (0.047, 0.205, 0.632 at 2, 4, 8 m; 5th percentiles 0.0005, 0.0020, 0.0078, 0.029). So the mismatch in section 9 was not only the mixed surfaces. An added check shows where the D∞ area is: the largest D∞ area within one cell of a measured channel cell is a median 0.52 of its D8 area at 1 m (0.82, 0.96, 1.00 at 2, 4, 8 m), and within 3 m it is 0.88 (0.93 at 2 m). On the smoothed surface the D∞ flow runs as a thread one to three cells beside the D8 line, or spread across a floor a few cells wide. Two things can cause this and I did not separate them: richdem fills and drains the surface its own way (next list, item 1), and D8 and D∞ pick different cells on smooth floors.

S3 is the paste's test of whether this matters for the incision coefficient: it changes the ratio by 4 to 16 %. It does not test the f test or w, which stay D∞ in both rows.

### Overlap with the split network, with and without a tolerance

The labels are the same cells as section 9's R4 (same surface, same D∞ areas, same test). Tolerance: 3 m, or one cell on the 4 and 8 m grids.

**Table 13.** Valley cells against net_C and against the Addendum 23 road cells. (a) is the share of labeled cells on or near a net_C cell; (b) is the share of net_C cells on or near a labeled cell.

| δ (m) | cells labeled valley, share of the study area | (a) labeled cells on a net_C cell | (a) within the tolerance | (b) net_C cells that are labeled | (b) within the tolerance | tolerance (m) | all study-area cells within the tolerance of net_C | labeled cells within 3 m of a road | all study-area cells within 3 m of a road | measured channel cells that are labeled | labeled cells within the tolerance of a measured channel cell |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.93 % (199,895 of 2,012,633) | 0.021 | 0.125 | 0.290 | 0.782 | 3 | 0.052 | 0.019 | 0.018 | 0.344 | 0.111 |
| 2 | 10.21 % (51,249 of 501,941) | 0.051 | 0.164 | 0.387 | 0.736 | 3 | 0.052 | 0.021 | 0.022 | 0.432 | 0.144 |
| 4 | 17.56 % (22,139 of 126,085) | 0.076 | 0.187 | 0.522 | 0.830 | 4 | 0.074 | 0.030 | 0.030 | 0.553 | 0.163 |
| 8 | 27.51 % (8,653 of 31,453) | 0.115 | 0.269 | 0.630 | 0.950 | 8 | 0.143 | 0.038 | 0.043 | 0.664 | 0.240 |

- **(a) rises with the tolerance but stays small:** at 1 m 2.1 % of labeled cells are on net_C and 12.5 % are within 3 m. 5.2 % of all study-area cells are within 3 m of net_C, so labeled cells are 2.4 × more likely than a random cell to be near the network. 87.5 % are not near it.
- **(b) rises a lot:** 29 % of net_C cells are labeled at 1 m, 78 % have a labeled cell within 3 m. The test finds most of the network's length to within 3 m, while 87.5 % of its labels are elsewhere.
- **Roads do not explain the labels:** 1.9 % of labeled cells are within 3 m of a road at 1 m, against 1.8 % of all cells. Roads were not masked. On the coarse grids a cell's road distance is the smallest 1 m value inside it.
- net_C was drawn on the unsmoothed lidar's D8 lines. Only 18 % of the smoothed routing's measured channel cells at 1 m are on net_C (35, 56, 80 % at 2, 4, 8 m), which is why the tolerance matters. Against the smoothed surface's own channel cells: 34 % of them are labeled at 1 m, and 11 % of labeled cells are within 3 m of one.

![Figure 2B. On the smoothed lidar, are Pelletier's valley cells the channel network?](figures/a36/fig2_channel_cells_a4_final.png)

**Figure 2B.** *What it shows:* S2's valley cells at 1 m (green) follow parts of the split network (black) to within a few meters, but most green cells are arcs and strips on slopes and slope breaks away from it; the one road in the window (gray) carries few of them.

### Hergarten check (not a pass or fail)

Hergarten (2020, Eqs. 9 and 10; the planner's reading) argues Pelletier's fix replaces δ by w, so the valley cells should sit about as steep as plain AD at δ = w.

**Table 14.** On the valley-labeled measured channel cells: median w, S1's ratio at δ = that w, and the row's ratio. Two versions of each: S1's line through its four all-cell ratios (14.67 × δ^-0.559) with the row's all-cell ratio, and S1's line on the valley-labeled cells only (23.99 × δ^-0.741) with the row's ratio on those cells.

| row | δ (m) | valley-labeled measured channel cells | median w on them (m) | S1's ratio at δ = that w, line through S1's four ratios | the same from S1 on the valley-labeled cells only | the row's ratio, all measured cells | the row's ratio, valley-labeled cells only | extrapolated below 1 m |
|---|---|---|---|---|---|---|---|---|
| S2 (primary): Pelletier, D∞, p = 2m, c = 0.01 | 1 | 3,493 of 10,151 | 1.75 | 10.7 | 15.9 | 21.2 | 30.0 | no |
| S2 (primary): Pelletier, D∞, p = 2m, c = 0.01 | 2 | 2,200 of 5,090 | 2.32 | 9.17 | 12.9 | 20.4 | 29.1 | no |
| S2 (primary): Pelletier, D∞, p = 2m, c = 0.01 | 4 | 1,420 of 2,567 | 2.03 | 9.88 | 14.2 | 18.4 | 22.8 | no |
| S2 (primary): Pelletier, D∞, p = 2m, c = 0.01 | 8 | 874 of 1,316 | 1.71 | 10.9 | 16.1 | 16.1 | 18.5 | no |
| S3: as S2, D8 area in the incision coefficient | 1 | 3,493 of 10,151 | 1.75 | 10.7 | 15.9 | 24.5 | 35.1 | no |
| S3: as S2, D8 area in the incision coefficient | 2 | 2,200 of 5,090 | 2.32 | 9.17 | 12.9 | 22.9 | 32.3 | no |
| S3: as S2, D8 area in the incision coefficient | 4 | 1,420 of 2,567 | 2.03 | 9.88 | 14.2 | 19.5 | 23.8 | no |
| S3: as S2, D8 area in the incision coefficient | 8 | 874 of 1,316 | 1.71 | 10.9 | 16.1 | 16.7 | 18.9 | no |
| S2 at c = 0.005 | 1 | 3,493 of 10,151 | 0.87 | 15.8 | 26.5 | 30.0 | 45.6 | yes |
| S2 at c = 0.005 | 2 | 2,200 of 5,090 | 1.16 | 13.5 | 21.5 | 29.8 | 43.9 | no |
| S2 at c = 0.005 | 4 | 1,420 of 2,567 | 1.01 | 14.6 | 23.7 | 26.7 | 33.2 | no |
| S2 at c = 0.005 | 8 | 874 of 1,316 | 0.86 | 16.0 | 26.9 | 23.4 | 27.3 | yes |

**Table 15.** Each row's ratio on the valley-labeled measured cells and on the other measured cells; valley cells wider than the grid.

| row | valley-labeled measured cells only: 1 m | 2 m | 4 m | 8 m | the other measured cells: 1 m | 2 m | 4 m | 8 m | valley cells with w > δ (count; share of valley cells): 1 m | 2 m | 4 m | 8 m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0: the smoothed lidar itself (no solve) | 0.42 | 0.48 | 0.61 | 0.69 | 0.89 | 1.03 | 1.07 | 1.16 |  |  |  |  |
| S1: plain AD on the smoothed routing | 22.8 | 15.4 | 8.62 | 5.01 | 11.1 | 7.35 | 5.23 | 3.61 |  |  |  |  |
| S2 (primary): Pelletier, D∞, p = 2m, c = 0.01 | 30.0 | 29.1 | 22.8 | 18.5 | 17.6 | 15.5 | 14.1 | 12.3 | 11,956; 3.76 % | 3,096; 4.02 % | 712; 2.15 % | 119; 0.93 % |
| S3: as S2, D8 area in the incision coefficient | 35.1 | 32.3 | 23.8 | 18.9 | 20.2 | 17.4 | 15.1 | 13.1 | 11,956; 3.76 % | 3,096; 4.02 % | 712; 2.15 % | 119; 0.93 % |
| S2 at c = 0.005 | 45.6 | 43.9 | 33.2 | 27.3 | 23.8 | 21.8 | 20.2 | 17.3 | 5,706; 1.80 % | 1,445; 1.88 % | 237; 0.72 % | 0; 0.00 % |

- Median w on the valley-labeled channel cells is about 2 m at every grid (1.75, 2.32, 2.03, 1.71 m at c = 0.01), so w is inside the grids run and nothing is extrapolated for S2. At c = 0.005 it is 0.87 and 0.86 m at 1 and 8 m: flagged, extrapolated below 1 m.
- **S2 is above S1 at δ = w at every grid.** All cells: 21.2, 20.4, 18.4, 16.1 against 10.7, 9.17, 9.88, 10.9 (1.97, 2.22, 1.86, 1.48 ×). Valley-labeled cells only: 30.0, 29.1, 22.8, 18.5 against 15.9, 12.9, 14.2, 16.1 (1.89, 2.26, 1.60, 1.15 ×). They agree to 15 % only at 8 m, valley cells only.
- The unlabeled measured cells (66 % of them at 1 m) are also far above 1 in S2 (17.6, 15.5, 14.1, 12.3). They use the hillslope branch, K₀ c^p (A/δ)^p, with a D∞ area that is mostly a small fraction of the D8 area.

### The planner's predictions

| prediction | held? |
|---|---|
| (i) S1 still diverges with δ like plain AD (smoothing does not fix AD) | **Held.** 3.20 × from 1 to 8 m, slope -0.56 (plain AD on the lidar's routing 4.37 ×, -0.71). Somewhat weaker, same behavior. |
| (ii) S2 is flat across grids (largest ÷ smallest < 1.2) and well above 1 | **Flat: not held** (1.32 ×). **Well above 1: held** (16.1 to 21.2). |
| (iii) S2 sits near S1 at δ ≈ w on the valley-labeled channel cells | **Not held, except at 8 m.** S2 is 1.89, 2.26, 1.60, 1.15 × S1 at δ = w on those cells. |
| (iv) S3 and S2 differ by less than 20 % | **Held.** 16, 12, 6, 4 % at 1, 2, 4, 8 m. |
| (iii), note added with paste a36-5 | The planner withdraws the Hergarten (Eqs. 9 and 10) explanation for these numbers. |
| (v) With the 3 m tolerance overlap (a) rises well above the no-tolerance value, but most labeled cells are still not on the channel network | **Held.** 0.021 to 0.125 at 1 m (0.051 to 0.164, 0.076 to 0.187, 0.115 to 0.269 at 2, 4, 8 m). 87.5 % of labeled 1 m cells are more than 3 m from net_C. |

### Where this is weak

1. **The D∞ areas come from richdem's own fill of the smoothed surface, which drains through every domain-edge cell; the D8 routing here drains only through the held cells.** The two fills differ near the domain edge and wherever a pit spills differently. This is "richdem, as before" as the paste says, but it means the surface is one and the fills are two. I did not measure how much of the D∞/D8 offset this causes.
2. **The D8-receiver against D∞-area mismatch remains** (median 0.017 at 1 m on the same cell, 0.88 within 3 m). The solve can only drain along one receiver per cell. S3 bounds its effect on the incision coefficient (4 to 16 %) but not on the f test and w. A solve with D∞ slopes and partitioning would remove it; that is not a one-receiver linear problem and the paste closes the A4 line.
3. **The measured cells are not the cells of earlier sections.** They are the smoothed surface's own D8 channel cells (10,151 at 1 m against 12,125; 18 % shared at 1 m). Ratios here compare with each other and with S0 and S1, not cell for cell with Tables 1 to 9. The "on the split network's cells only" columns of Table 11 use the 18 to 80 % of measured cells that happen to be on net_C.
4. **The reference is not 1.** S0 is 0.69 to 0.82 and itself varies 1.20 × across grids, the size of the F-2 tolerance. Dividing S2 by S0 gives 30.9, 27.6, 23.6, 19.6 (1.57 ×), which is less flat, not more. The mean-log and median forms of S0 disagree (0.69 against 1.30 at 1 m).
5. **The flood seeded at the held cells is this addendum's own code** (40 lines, the package's rule). Checked by the area budget (exact on all grids), by every cell having a receiver, and by the largest-area cell being a held cell; not checked against the package's flood cell by cell, because the two seed differently by design.
6. **Block means, not subsampling,** for the 2, 4 and 8 m smoothed surfaces; the smoothing was done once at 1 m (section 9's departure about the smoothing window still applies).
7. **The Hergarten check rests on a four-point line** through S1, and on the median w of cells whose w ranges widely (at 1 m the valley w's 5th to 95th percentiles on those cells are in `tables_a36d.json`). Hergarten's equations are the planner's reading; I have not opened the pages.
8. **Road distances on coarse grids** are the smallest 1 m distance inside each coarse cell, so "within 3 m" is slightly generous there. The road layer is Addendum 23's road cells; I did not check it against imagery here.
9. **One c pair, one f threshold (1.2), one smoothing length.** Nothing else was varied, and per the paste nothing else will be.

Cost and jobs: 55555105 (completed, 9:23, 2 CPUs, 0.31 core-hours, 11.4 GB peak; the printed estimate was 0.45, the stop 3). The 8 m grid was also run three times on the login node while writing the script (3 s each); the tables and the figure were made on the login node (under a minute, one thread). Scripts `a36d_fit.py`, `a36d_post.py`; job script `a36d.sbatch`; outputs `<run>/fit/dx*_a4f.json`, `dx*_a4f_surfaces.npz`, `dx*_a4f_arrays.npz`, `<run>/post/tables_a36d.*`. The barred layers of `md1989_fig3.gpkg` were not read.

**Stopped.** Nothing merged or tagged.
