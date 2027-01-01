# Addendum 47: does the topography alone recover the channel threshold measured in the field?

**2027-01-01 15:45 PST. Tennessee Valley, 1 m lidar. Directive
`reports/directives/2026-12-31_v2_addendum_47_ttv_recover_field_threshold.md`, with Steve's notes of 2026-12-31 and
2027-01-01 (appendix). Run directory `$GROUP_HOME/lemcvt_results/20261231T202926Z_a47_ttv_recover_threshold`. `fit.json`
was written read-only at 15:24 PST, before the comparison with the field numbers. This is not a blind test. Steve's 67
mapped heads were not read, and neither were the `channels` and `channel_heads` layers of `md1989_fig3.gpkg`.**

## 1. Summary

1. **R-1 holds.** The best threshold is inside the field range (500 to 4,000 m2) in both cases and on both scores: 1,023 m2
   (481 to 1,561) with the steepness from all channels, 1,726 m2 (1,403 to 4,878) with the steepness from large channels
   only. That is 0.68 and 1.15 times the field median of 1,500 m2.
2. **R-2 fails on the main score, holds on the second.** Above the range (4,400 m2) the misfit is 2.48 times the lowest in
   case A, but only 1.27 times in case B, with an interval that includes zero. With the mean error removed it holds in both.
3. **R-3 holds on the main score, fails on the second.** Below the range the misfit is 1.15 times the lowest in case A
   (250 m2) and 1.34 times in case B (200 m2). With the mean error removed no interval excludes zero.
4. The low thresholds that failed in Addendum 46 are solved now, by a different route to the same equations. Case A at
   200 m2 is the one exception: not accepted, untested.
5. The checks Steve asked for afterward do not agree on the lower limit: it is weak in the study area, reversed on the
   ground outside it on elevation, and supported on both grounds when each added channel gets one vote (section 5).
6. Cost 101.5 core-h (guard 130). No outcome here shows that a threshold beats competition.

## 2. The figure

![Does the topography recover the field threshold?](figures/a47/fig1_does_the_topography_recover_the_field_threshold.png)

**What it shows.** (A) Misfit divided by the lowest misfit of each case, against the area x slope^2 threshold. Open symbols
with bars are the best values and their 95 % intervals. The cross marks the one threshold without an accepted solution.
(B) The 63 channel heads of Montgomery and Dietrich (1989), Table 1. Gray band: the published field range.

The second score (mean elevation error removed) is in
`figures/a47/figS1_does_it_change_when_the_mean_elevation_error_is_removed.png`.

## 3. Every threshold, both cases

Case A: steepness from all channels (k_s 4.859, K 1.338e-5, A_min 721 m2). Case B: steepness from large channels only
(k_s 3.95, K 1.646e-5, A_min 385 m2). Scores in m2. "Steep cells": hillslope cells steeper than S_c, and the share of the
squared error they carry.

| Case | Threshold (m2) | Solve | Route | Starts | Median start area (m2) | Main | ÷ lowest | Second | ÷ lowest | Mean error (m) | Relief ÷ lidar | Gradient ÷ lidar | Steep cells | Their share of squared error |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 200 | not accepted | lifting | 389 | 1,440 | none | none | none | none | none | none | none | none | none |
| A | 250 | accepted | lifting | 325 | 1,584 | 612.6 | 1.15 | 606.6 | 1.14 | -2.44 | 0.80 | 0.99 | 5.33 % | 9.75 % |
| A | 300 | accepted | lifting | 271 | 1,728 | 608.4 | 1.14 | 601.7 | 1.13 | -2.59 | 0.80 | 0.98 | 4.35 % | 8.08 % |
| A | 360 | accepted | lifting | 216 | 2,016 | 596.7 | 1.12 | 589.7 | 1.11 | -2.64 | 0.80 | 0.98 | 3.49 % | 3.92 % |
| A | 440 | accepted | lifting | 176 | 2,160 | 547.7 | 1.03 | 538.3 | 1.01 | -3.07 | 0.80 | 0.98 | 2.08 % | 1.82 % |
| A | 550 | accepted | lifting | 137 | 2,880 | 541.4 | 1.01 | 533.9 | 1.00 | -2.74 | 0.83 | 0.98 | 1.62 % | 1.36 % |
| A | 650 | accepted | Addendum 46 (reused) | 115 | 3,312 | 545.9 | 1.02 | 539.5 | 1.01 | -2.52 | 0.83 | 0.99 | 1.06 % | 1.19 % |
| A | 738 | accepted | Addendum 46 (reused) | 96 | 4,176 | 539.4 | 1.01 | 533.5 | 1.00 | -2.42 | 0.83 | 0.99 | 0.73 % | 0.84 % |
| A | 837 | accepted | Addendum 46 (reused) | 85 | 4,608 | 537.5 | 1.01 | 533.5 | 1.00 | -2.00 | 0.83 | 1.00 | 0.54 % | 0.82 % |
| A | 950 | accepted | Addendum 46 (reused) | 76 | 6,120 | 536.2 | 1.00 | 534.0 | 1.00 | -1.50 | 0.84 | 1.01 | 0.54 % | 0.82 % |
| A | 1,081 | accepted | Addendum 46 (reused) | 62 | 7,416 | 533.8 | 1.00 | 533.3 | 1.00 | -0.67 | 0.84 | 1.02 | 0.46 % | 0.80 % |
| A | 1,230 | accepted | Addendum 46 (reused) | 56 | 9,144 | 565.2 | 1.06 | 564.9 | 1.06 | +0.51 | 0.84 | 1.04 | 0.46 % | 0.76 % |
| A | 1,400 | accepted | Addendum 46 (reused) | 51 | 10,080 | 540.1 | 1.01 | 537.0 | 1.01 | +1.75 | 0.85 | 1.05 | 0.15 % | 0.10 % |
| A | 2,000 | accepted | Addendum 46 (reused) | 36 | 12,600 | 705.5 | 1.32 | 672.8 | 1.26 | +5.71 | 0.88 | 1.09 | 0.06 % | 0.03 % |
| A | 3,000 | accepted | Addendum 46 (reused) | 23 | 21,168 | 845.0 | 1.58 | 721.7 | 1.35 | +11.10 | 0.92 | 1.14 | 0.05 % | 0.03 % |
| A | 4,400 | accepted | Addendum 46 (reused) | 18 | 29,016 | 1,326.3 | 2.48 | 944.3 | 1.77 | +19.55 | 1.13 | 1.19 | 0.19 % | 0.02 % |
| A | 6,500 | accepted | Addendum 46 (reused) | 13 | 29,808 | 1,747.0 | 3.27 | 1,125.4 | 2.11 | +24.93 | 1.25 | 1.21 | 0.20 % | 0.02 % |
| B | 200 | accepted, flagged | lifting | 501 | 1,152 | 1,285.3 | 1.34 | 891.7 | 1.13 | -19.84 | 0.69 | 0.94 | 5.81 % | 4.48 % |
| B | 300 | accepted | lifting | 330 | 1,440 | 1,267.4 | 1.32 | 866.7 | 1.10 | -20.02 | 0.70 | 0.93 | 3.14 % | 2.00 % |
| B | 440 | accepted | lifting | 190 | 2,016 | 1,222.3 | 1.28 | 814.5 | 1.03 | -20.19 | 0.71 | 0.93 | 1.22 % | 0.78 % |
| B | 650 | accepted | Addendum 46 | 119 | 3,600 | 1,187.2 | 1.24 | 814.9 | 1.03 | -19.30 | 0.73 | 0.94 | 0.54 % | 0.24 % |
| B | 950 | accepted | Addendum 46 | 77 | 5,904 | 1,118.4 | 1.17 | 802.9 | 1.02 | -17.76 | 0.75 | 0.98 | 0.29 % | 0.16 % |
| B | 1,081 (added) | accepted | Addendum 46 | 64 | 7,416 | 1,068.9 | 1.12 | 790.5 | 1.00 | -16.68 | 0.75 | 0.99 | 0.23 % | 0.13 % |
| B | 1,230 (added) | accepted | Addendum 46 | 57 | 9,072 | 1,060.2 | 1.11 | 825.8 | 1.04 | -15.31 | 0.75 | 1.01 | 0.23 % | 0.13 % |
| B | 1,400 | accepted | Addendum 46 | 51 | 10,080 | 978.6 | 1.02 | 790.4 | 1.00 | -13.72 | 0.75 | 1.03 | 0.03 % | 0.04 % |
| B | 1,577 (added) | accepted | Addendum 46 | 45 | 10,512 | 988.1 | 1.03 | 826.1 | 1.05 | -12.72 | 0.75 | 1.04 | 0.03 % | 0.01 % |
| B | 1,776 (added) | accepted | Addendum 46 | 39 | 11,664 | 957.1 | 1.00 | 839.2 | 1.06 | -10.86 | 0.78 | 1.07 | 0.03 % | 0.02 % |
| B | 2,000 | accepted | Addendum 46 | 36 | 12,600 | 1,045.0 | 1.09 | 960.4 | 1.22 | -9.20 | 0.78 | 1.08 | 0.03 % | 0.02 % |
| B | 3,000 | accepted | Addendum 46 | 23 | 21,168 | 1,010.4 | 1.06 | 1,001.7 | 1.27 | -2.94 | 0.83 | 1.13 | 0.02 % | 0.02 % |
| B | 4,400 | accepted | Addendum 46 | 18 | 29,016 | 1,219.3 | 1.27 | 1,175.4 | 1.49 | +6.63 | 1.06 | 1.18 | 0.07 % | 0.03 % |
| B | 6,500 | accepted | Addendum 46 | 13 | 29,808 | 1,464.4 | 1.53 | 1,310.4 | 1.66 | +12.41 | 1.19 | 1.20 | 0.08 % | 0.02 % |

- Case A at 200 m2 is untested, not a bad fit. Its near-solution (residual 1.5e-8, mass error +2.4e-4, limit 1e-4) is
  kept, labeled "not accepted". Its main score of 622.8 m2 is report only and is in no fit and no reading.
- Case B at 200 m2 met the acceptance rule as flagged (residual 2.7e-8, mass error +4.6e-5).

## 4. Why the low thresholds failed in Addendum 46, and what fixed them

- **Part A did not find a cause in the networks.** Every network has channel cells that stand higher than the slope limit
  allows from a neighboring channel, the solved ones too. The share rises smoothly as the threshold drops (case A: 1 % at
  2,000 m2, 6 % at 650 m2, 10 % at 440 m2, 23 % at 200 m2), with no jump between solved and failed networks. By Steve's note
  Part A is not evidence for or against a 500 m2 limit. The full table is in the first interim note.
- **The failures were the solver's route, not the equations.** Addendum 46 stepped S_c down from a linear solution and
  could not get through at low thresholds. Two other routes also failed at 1 m: starting from the neighboring threshold's
  surface (440 m2 and three inserted thresholds), and time steps alone (stagnated).
- **What fixed it: the lifting route** (Steve's note). From the accepted surface of the next higher threshold, the new
  channel cells are moved to their heights in 10 equal steps with a steady solve at each. At every accepted threshold the
  final steady solve stalled near a solution (residual 8e-7 to 3e-4), and 4 to 69 time steps from there let it finish.
  No step had to be halved.
- **The route gives the same surface as Addendum 46's** where both work: at 650 m2 the two differ by 4.3e-9 m rms. Every
  accepted lifted surface but case B at 200 m2 converged fully (residual under 1e-15).
- **The cost of low thresholds shows in the steep cells.** At 250 m2 in case A, 5.3 % of hillslope cells are steeper than
  S_c and carry 9.8 % of the squared error. At 650 m2 it is 1.1 % and 1.2 %.

## 5. Readings, expectations, and the checks added afterward

| Case | Score | Best value (m2) | 95 % interval | Within 10 % of lowest | Best ÷ 1,500 | R-1 | R-2, at 4,400 m2: ÷ lowest (interval of the difference) | R-3: threshold, ÷ lowest (interval of the difference) |
| --- | --- | ---: | --- | --- | ---: | --- | --- | --- |
| A | main | 1,023 | 481 to 1,561 | 374 to 1,549 | 0.68 | holds | holds: 2.48 (+335 to +1,321) | holds: 250, 1.15 (+5 to +185); 300, 1.14 (+4 to +173); 360, 1.12 (-2 to +153) |
| A | second | 1,016 | 466 to 1,562 | 364 to 1,595 | 0.68 | holds | holds: 1.77 (+148 to +695) | fails: 250, 1.14 (-5 to +185) |
| B | main | 1,726 | 1,403 to 4,878 | 1,245 to 3,242 | 1.15 | holds | fails: 1.27 (-115 to +657) | holds: 200, 1.34 (+157 to +491); 300, 1.32 (+149 to +465); 440, 1.28 (+114 to +416) |
| B | second | 1,392 | 450 to 1,623 | 287 to 1,830 | 0.93 | holds | holds: 1.49 (+119 to +653) | fails: 200, 1.13 (-13 to +226) |

A reading holds only if it holds in both cases. So: **R-1 holds on both scores; R-2 fails on the main score and holds on
the second; R-3 holds on the main score and fails on the second.**

Against the field numbers (M&D 1989, Table 1: median 1,500; middle half 1,052 to 2,184; range 590 to 3,481): case A's best
value lies just under the middle half, case B's inside it. Both good-fit ranges on the main score overlap the middle half.

Planner's expectations:

| Expectation | Outcome |
| --- | --- |
| Case A stays as it is | Held. Lowest still at 1,081 m2, best value 1,023 m2. |
| R-3 uncertain; the rise below 500 m2 may be under 10 % | The rise is 12 to 15 % from 360 to 250 m2 and 3 % at 440 m2. R-3 holds formally on the main score, by a small margin in case A. |
| Case B's best value may move up on the main score | Held. 1,726 against 1,023 m2. Case B is 10 to 20 m too low below 2,000 m2, and higher thresholds make up for it. |
| The second score should move less | Held. 1,392 against 1,016 m2. |

Checks Steve asked for on 2027-01-01. All are report only and were chosen after results had been seen, except that the
outside-ground test was fixed before its numbers were looked at. R-1 to R-3 do not change. Details are in the notes named.

| Check | Result | Note |
| --- | --- | --- |
| Mean misfit below 400 m2 minus mean from 440 to 1,400 m2, study area | Case A main +62.9 (-0.7 to +161.0), 97.2 % of draws above zero; second +60.7, 95.4 %. Case B (200, 300) main +170.4 (+98.3 to +247.0), 100 %; second +72.7 (-0.1 to +164.9), 97.5 % | interim 3, section 2.3; case B redone here with 200 m2 |
| Same difference on the ground outside the study area, case A (1,132,636 cells, 57 squares, run once) | **Prediction fails**: -279.2 (-539.0 to -72.0), 0.2 % of draws above zero. The upper limit is detected there (100 %) | interim 3, section 2.4 |
| Where the error is largest (maps) | A central spot stands 100 m too high at 250 to 360 m2. A western patch is 70 m too low at every threshold | `figures/a47/figI8_...png`, `figI9_...png` (`a47_map_figs.py`, `a47_map_low_figs.py`) |
| Road check, Part 1 | Central spot: not confirmed (0 % of the path within 10 m of a TIGER road), though the hillshade shows a graded strip. Western patch: confirmed on 30 cells (56.7 %), but roads are visible that TIGER lacks or misplaces. Part 2 not done in either case, by the stop rule | `20270101T1330PST_..._road_check.md` |
| Local scoring, case A (50 m residual, one vote per added channel, run once) | **Lower limit supported** on both grounds. Study area: 42.0 % of added channels improve the fit below 440 m2 (39.2 to 48.8), 61.3 % above 1,400 m2 (55.3 to 67.9). Outside: 34.1 % and 61.3 %. Best value on the local misfit 754 m2 (484 to 841) | `20270101T1400PST_..._local_scoring.md` |

What I make of it:

- The topography puts the best threshold inside the field range and rejects thresholds well above it. That part is firm
  in case A and depends on removing the mean error in case B.
- The lower limit is not firmly recovered. On elevation it is a rise of 12 to 15 % in the study area with intervals near
  zero, it vanishes once the mean error is removed, and it reverses on the ground outside. Counted per added channel on
  local relief it shows on both grounds, but weakly.
- Case B's main score is driven by its mean error. The surface sits about 20 m too low at low thresholds and crosses zero
  near 3,500 m2, so the main score partly measures that offset.

## 6. Where it is weak

- Not blind. Both steepness values come from the lidar that is being fitted.
- The flow paths come from the lidar. The model finds how far up existing hollows the channels begin, not where the
  hollows are.
- The site is not in steady state, and the model is.
- M&D measured slope in the field at the head. The model takes area x slope^2 on 12 m blocks.
- Linear creep does not give this match. The result belongs to nonlinear creep with S_c 0.554.
- K, D and S_c were fixed, not fitted. A different steepness moves the best value from 1,023 to 1,726 m2.
- Thresholds below 650 m2 were solved by the lifting route and those above by Addendum 46's, checked against each other
  at 650 m2 only. Case A at 200 m2 is untested. Case B at 200 m2 is accepted as flagged, not fully converged.
- At low thresholds up to 6 % of hillslope cells are steeper than S_c. Part of the rise there belongs to the slope clip.
- Built ground is in the scores. Roads sit in the western patch of largest error, and TIGER is too incomplete to mask them.
- The step in the outside ground's misfit between 550 and 650 m2 is unexplained.
- The checks of section 5 were chosen after seeing results, and they do not agree with each other on the lower limit.

## 7. Appendix

**Choices.** All are listed in the docstring of `reports/v2/scripts/a47_common.py`. The main ones:

- Model: Addendum 46 version 2 at 1 m. U 65 m/Myr, D 0.004643 m2/yr, S_c 0.554, m 0.33, n 1. Case A surfaces from 650 to
  6,500 m2 are Addendum 46's, reused as stored (check at 950 m2: 0.0 m rms).
- Acceptance rule unchanged: converged, or flagged with relative residual at most 1e-5 and mass error at most 1e-4.
- Scores: main is the mean squared elevation difference over the 2,012,633 study-area cells; second is main minus the
  mean error squared. Best value by a parabola in log threshold. Intervals from 67 squares of 200 m, 2,000 draws, seed 46.
  Differences are taken against the threshold that is lowest in the full data.
- Case B refinement: 1,081, 1,230, 1,577 and 1,776 m2, two on each side of 1,400 m2, the lowest of its ladder.
- Lifting route: 10 equal steps; in-between steps pass on at relative residual at most 1e-3 and no Newton update over
  5 m; a stalled final step is finished with time steps; surfaces saved at every kept step.
- Field heads: area x slope^2 from the transcription of M&D (1989) Table 1 made in Addendum 16 (n 63, median 1,500,
  range 590 to 3,481, checked in `a47_figs.py`).

**Steve's notes followed.** 2026-12-31: case B first; Part A not evidence on the 500 m2 limit; the lifting route and its
rules; 30 core-h cap on route trials (12.0 used); steep-cell columns; near-solution kept as "not accepted"; interim notes
not pushed alone. 2027-01-01: the low check; the mass-error question on case A at 200 m2; the outside-ground test; the
maps; the road check and its correction to the western patch; the local scoring. The 4 m supplement was not needed,
since R-3 is tested at 1 m.

**Deviations.**

- The low chains were started alongside the 650 m2 route check, not after it. The check passed.
- Case B's added thresholds were chosen around 1,400 m2 before 440 m2 and below were solved. No lower threshold scored
  below them, so the choice stands.
- Case B at 200 m2: after the steady solve that met the flagged rule, the code went on with time steps to try for full
  convergence. They stalled (step 0.007 yr), so I cancelled job 57624837 and registered the flagged surface with
  `a47_register_flagged.py`. This follows Steve's ruling on case A at 200 m2 ("mark it accepted, flagged, save it and stop").
- The figure marks case A at 200 m2 "no solution" as the directive words it. It is a near-solution that was not accepted.
- The road check was first run at the central spot. Steve meant the western patch; it was run again there.

**Scripts** (`reports/v2/scripts/`): `a47_common`, `a47_parta`, `a47_solve`, `a47_register_flagged`, `a47_fit`, `a47_figs`,
`a47_tables`, `a47_interim_figs`, `a47_interim2_figs`, `a47_interim3_figs`, `a47_state_check`, `a47_outside`,
`a47_map_figs`, `a47_map_low_figs`, `a47_road_part1`, `a47_local`. No earlier file and no package code was changed.

**Interim notes** (committed with this report): `20261231T1550PST_..._interim.md`, `20270101T0830PST_..._interim2.md`,
`20270101T1300PST_..._interim3.md`, `20270101T1330PST_..._road_check.md`, `20270101T1400PST_..._local_scoring.md`.

**Jobs.**

| Work | Job ids | Core-h |
| --- | --- | ---: |
| Check at 950 m2, Part A | 57587708, 57587949 | 2.9 |
| Case B, 650 to 6,500 m2 | 57591326, 57591331, 57591334 to 57591338 | 38.7 |
| Case B, four added thresholds | 57632092 to 57632095 | 13.8 |
| Route trials on case A at 440 m2 (routes 2, 1, lifting) | 57591339, 57591344, 57601304, 57614190 | 12.0 |
| Route check at 650 m2 | 57624833 | 2.3 |
| Case A, 550 m2 and 440 to 200 m2 | 57624834, 57624836 | 16.3 |
| Case B, 440 to 200 m2 | 57624837 (cancelled after the flagged surface) | 15.6 |
| Scoring, checks, figures | 57615098, 57630565, 57631675, 57638297, 57639489, 57644743, 57650799, 57651066, 57651676, 57651822, 57651924, 57652414, 57652642, 57653337, 57658486 | 0.1 |
| **Total** | | **101.5** |

Not in the ledger: the 4 m code tests of the routes (57588163, 57588539, 57590280, 57600515, 57600934, 57601136) and a
failed first Part A submission (57587757, an unset variable in the job file, fixed before resubmitting), about 1.2 core-h
together. Job 57631675 (scoring) stopped at its own check that case B's ladder was not finished yet.

**Left on disk.** `..._a47_ttv_recover_threshold_codetest4m` (4 m code tests, not results, never scored) and the kept
solver states under `$SCRATCH/lemcvt_a47_states/`. PDFs of the figures are in `<run>/pub/` and are not committed.
