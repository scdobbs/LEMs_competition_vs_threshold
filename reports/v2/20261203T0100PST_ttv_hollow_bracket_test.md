# Tennessee Valley: do the models start their channels inside the field bracket? (Addendum 28)

Directive: `reports/directives/2026-12-02T1700PST_v2_addendum_28_ttv_hollow_bracket_test.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged.
Run directory: `$GROUP_HOME/lemcvt_results/20261203T010403Z_a28_ttv_hollow_bracket_test/`.

Names used here. **Field bracket**: in each colluvial hollow, the stretch of valley from the mapped channel head down to the toe of the traced deposit. **Reference**: the real lidar landscape read through the same channel-start rule as the models. **AD model**: advection and diffusion act at every cell. **Split model**: channels incise, hillslopes diffuse, and a threshold on area × slope² decides which is which. **Self-consistent**: the model's channel network is found on the model's own surface, the model is solved again on that network, and this is repeated. Position **p** is in metres along the valley from the mapped head, positive upslope.

## 1. Summary

1. **B-0 fails: the test cannot see a pass.** The real landscape read through the same rule starts its channels inside the field bracket in 32 of 67 hollows (0.48; 0.6 was needed): 12 too high, 10 at the head, 22 within the fill, 23 retreated. By the directive, B-1 to B-3 are therefore uninformative as tests. They are reported below as descriptions.
2. **B-1 fails for the AD model under both rules.** Its channels are too high in 67 of 67 hollows (median 72 m above the mapped head), at 1 m and at 2, 4 and 8 m. Rule 2 is not an independent rule: on a steady AD surface it is algebraically rule 1 (section 2).
3. **B-1 fails for both linear self-consistent split models.** With K and D re-fitted each pass, 13 of 67 hollows are inside the bracket (0.19) and 53 retreated. With K and D held, 26 are inside (0.39) and 36 retreated. Neither network settles in 20 passes.
4. **B-1 cannot be read for the nonlinear self-consistent split model, the primary model: the run stopped at its first pass.** On the network found on its own surface, no critical slope from 0.561 to 0.684 gave a steady solution. The Newton solve converged from 0.573 up, but 2.9 to 4.4 % of interior hillslope cells sat at the slope limit, over Addendum 26's 1 % rule.
5. **B-2 cannot be read. B-3 fails** (the run neither converged nor cycled; it stopped).
6. **An added variant that accepts any converged solve got one pass further and then also stopped.** It accepted pass 1 at S_c = 0.573 with 4.4 % of cells at the slope limit. On the network that surface implies (178 heads against 110), no solve converged at any of the 11 critical slopes. No nonlinear self-consistent network exists from this addendum; the only nonlinear row is the one-pass reference from Addendum 27 (0.45 inside the bracket, 15 too high).
7. **F-1 holds.** The traced deposits are a median 37 m wide at the head against 30 m in M&D's Table 1 (ratio 1.24). The toe is a median 33 m below the head, and under 10 m below it in 15 of 67 hollows.
8. What was shown about the nonlinear model is a failure of this solve protocol (one start, 25 Newton iterations, 10 upward S_c steps), not the absence of a steady solution (section 8).
9. Cost: 9.2 core-hours in all, of which the two nonlinear runs 8.5.

## 2. State check, the data commit, and where the repo differed from the directive

**State at the start.** `v2.3-tiles` equalled `origin/v2.3-tiles` at `0d989f3` (the Addendum 27 report); no jobs were queued. The start-of-work test job passed: ruff clean, mypy clean, 293 tests passed. No package code changed in this addendum, so the Addendum 18 regression gate was not needed.

**Data.** The two files Steve placed in `reports/directives/` were moved, unchanged, to `data/ttv/` and are committed with this report:

| file | rows | sha256 | matches the directive |
|---|---|---|---|
| `data/ttv/ttv_heads_manual_steve_20261203.csv` | 67 heads | `566a9317…068d78` | yes |
| `data/ttv/ttv_hollows_manual_steve_20261203.csv` | 67 hollow polygons | `091cbadb…3e8b13` | yes |

Both loaders in `a28_common.py` check the full hash on every read. Version 1 of the heads (64 picks, used in Addenda 19 to 27) differs from version 2 in five rows:

| head | change | version 1 (E, N) | version 2 (E, N) | moved (m) | origin field |
|---|---|---|---|---|---|
| 18 | moved | 539469.40, 4190935.65 | 539455.11, 4190956.14 | 25.0 | manual (moved) |
| 30 | moved | 540155.58, 4190860.92 | 540152.54, 4190864.07 | 4.4 | manual (moved) |
| 65 | new | – | 539597.87, 4190652.28 | – | manual (added) |
| 66 | new | – | 540485.65, 4191259.93 | – | manual (added) |
| 67 | new | – | 540759.80, 4191253.61 | – | manual (added) |

The 62 other heads are identical to the centimetre. Every one of the 67 heads lies inside the Addendum 23 model domain and inside the M&D study-area polygon; one hollow polygon has a few cells outside the domain (they are ignored).

**Where the repo and the directive differed.** Nothing that stops the work. Four points are worth stating:

1. **The second AD rule is the first one.** The directive's rule 2 calls a cell a channel where stream-power incision exceeds the size of the model's own diffusion term, K·A^m·S > |D∇²z|. On a steady AD surface, incision is E = U + D∇²z, so wherever ∇²z is negative (everywhere but valley floors) rule 2 reads E > U − E, which is E > U/2: rule 1. On the fitted surface 99.99 % of rule-1 cells are also rule-2 cells and both give the same 2,191,723 channel cells (69.7 % of the domain). I ran rule 2 as written and report it, but it is not an independent test. Its ×2 sensitivity (incision exceeds twice the diffusion term) is the same as rule 1 at a share of two-thirds.
2. **C\* was kept at 876.3 m²** as directed, although the 67 version-2 heads give a median of 894 m² (heads 1 to 64 at their version-2 positions: 876.3).
3. **The barred layers were not used.** Nothing in the calculations, figures or viewer reads the `channels` or `channel_heads` layers of the M&D georeferenced file; only the study-area polygon is used, and the viewer build asserts that the file's name does not appear in the page.
4. **Reference surfaces come from Addendum 27's stored masks** (the reference, the nonlinear one-pass model, the split model as fitted, and the self-consistent linear model with K and D re-fitted). They were not recomputed.

## 3. The field bracket

**What was measured.** For each hollow: the head cell (the cell with the largest lidar flow area within 5 m of the mapped head); a reference path 300 m down the valley from it (the Addendum 24 flow directions on the lidar smoothed at 6 m); the toe, the last point of that path inside the traced deposit, and its distance T from the head; the upper hollow, the part of the deposit whose water reaches the head; how far that reaches upslope; and the width of the deposit across the valley at the head.

| quantity (67 hollows unless stated) | median | middle half |
|---|---|---|
| polygon area | 5,159 m² | 3,227 to 8,349 |
| upper hollow (1 m cells = m²) | 1,160 m² | 432 to 3,497 |
| lower fill | 3,105 m² | 1,932 to 5,428 |
| upslope extent of the hollow above the head | 77 m | 52 to 115 |
| toe distance T | 33 m | 15 to 61 |
| fill width at the head | 37 m | 28 to 50 |
| M&D Table 1 fill width at the head (63 heads) | 30 m | 20 to 44 |
| Addendum 27 axis length above the pick (heads 1–64, version-1 positions) | 65 m | 48 to 101 |
| upslope extent, heads 1–64 | 77 m | 52 to 114 |
| head cell: distance from the head | 4.5 m | 4.1 to 4.7 |
| head cell: lidar 1 m D8 area | 729 m² | 246 to 4,073 |

**Observations.**

- **F-1 holds.** The traced deposits are a median 37 m wide at the head against 30 m in M&D's Table 1, a ratio of 1.24 (allowed 0.67 to 1.5). Figure 2, left.
- **The bracket is short.** T has a median of 33 m. It is zero in 7 hollows (the head sits at the deposit's lower end) and under 10 m in 15. In those 15 the bracket is hardly wider than the ±10 m tolerance on the head itself.
- **The hollows reach farther up than the Addendum 27 axes** in 38 of 64 hollows (median 77 m against 65 m). Figure 2, right.
- **Checks.** 66 heads are inside their polygon and 1 is within 2 m of it; no path fails to leave its deposit; 6 paths re-enter a deposit within 30 m of leaving (the first exit is used). An independent polygon-area calculation agrees to 0.05 m² and the head-inside test agrees for 67 of 67.

**A weakness in the upper-hollow measure.** The upper hollow (yellow in Figure 1) is a median 1,160 m², about a fifth of the polygon. On a 1 m grid, flow lines in a hollow run side by side and only the threads that pass within 5 m of the head count as draining to it, so the measured upper hollow is a strip, not the whole bowl above the head. This matters only for the "share of the upper hollow that is channel" numbers in section 5, not for the classes.

## 4. The self-consistent runs

All runs start from the lidar's network (20,995 channel cells; the fitted linear split model misfits 416.0 m² inside the M&D area on it) and re-fit nothing. Each pass finds heads on the model's own surface with the Addendum 27 rule (12 m blocks, area × slope² reaching 876.3 m²), traces channels downstream on the lidar's flow directions, and solves the model again. A run has settled when under 0.5 % of network cells change in a pass.

### 4.1 Linear split model, K and D held (K = 0.893 K0, D = 0.0198 m²/yr)

| iteration | heads | channel cells | share changed | misfit (m²) | too high / at head / within fill / retreated | share inside the bracket | median p (m) |
|---|---|---|---|---|---|---|---|
| 0 (start) | – | 20,995 | – | 416.0 | – | – | – |
| 1 | 187 | 21,206 | 44.2% | 486.6 | 6 / 4 / 18 / 39 | 0.33 | -56 |
| 2 | 207 | 21,384 | 25.3% | 464.9 | 5 / 5 / 20 / 37 | 0.37 | -50 |
| 3 | 180 | 20,041 | 22.2% | 467.0 | 5 / 5 / 20 / 37 | 0.37 | -49 |
| 4 | 169 | 19,672 | 14.7% | 443.6 | 5 / 6 / 20 / 36 | 0.39 | -49 |
| 5 | 155 | 19,100 | 13.4% | 461.6 | 5 / 6 / 20 / 36 | 0.39 | -52 |
| 6 | 158 | 19,221 | 11.5% | 461.6 | 5 / 6 / 20 / 36 | 0.39 | -52 |
| 7 | 171 | 19,628 | 14.1% | 465.2 | 5 / 5 / 21 / 36 | 0.39 | -52 |
| 8 | 155 | 18,953 | 12.2% | 454.4 | 5 / 5 / 21 / 36 | 0.39 | -52 |
| 9 | 152 | 18,643 | 13.0% | 472.5 | 5 / 5 / 21 / 36 | 0.39 | -52 |
| 10 | 160 | 18,714 | 12.0% | 452.2 | 5 / 6 / 20 / 36 | 0.39 | -52 |
| 11 | 166 | 19,858 | 18.7% | 462.9 | 5 / 5 / 21 / 36 | 0.39 | -52 |
| 12 | 155 | 18,832 | 12.9% | 465.9 | 5 / 5 / 21 / 36 | 0.39 | -52 |
| 13 | 149 | 19,019 | 11.8% | 465.7 | 5 / 6 / 20 / 36 | 0.39 | -52 |
| 14 | 159 | 19,143 | 12.1% | 454.5 | 5 / 5 / 21 / 36 | 0.39 | -52 |
| 15 | 158 | 20,160 | 15.7% | 472.3 | 5 / 5 / 21 / 36 | 0.39 | -52 |
| 16 | 157 | 19,373 | 15.6% | 452.4 | 5 / 6 / 20 / 36 | 0.39 | -52 |
| 17 | 152 | 18,350 | 15.0% | 462.9 | 5 / 5 / 21 / 36 | 0.39 | -52 |
| 18 | 157 | 19,425 | 15.8% | 466.0 | 5 / 5 / 21 / 36 | 0.39 | -52 |
| 19 | 170 | 19,916 | 17.0% | 465.4 | 5 / 6 / 20 / 36 | 0.39 | -52 |
| 20 | 153 | 19,836 | 13.0% | 454.7 | 5 / 5 / 21 / 36 | 0.39 | -52 |

**Observation.** The network does not settle and does not cycle: 12 to 19 % of its cells change on every pass after the fifth, with no repeat of an earlier network within 0.5 %. It does not collapse either: it stays at 18,300 to 21,400 cells and the misfit stays at 444 to 487 m² (416 with the lidar's network). The bracket classes barely move from pass 4 on (Figure 5, bottom). Iteration 20 is scored, flagged as not settled.

For comparison, the Addendum 27 run that re-fitted K and D on every pass shrank to 13,927 cells; holding K and D stops most of that retreat (36 hollows retreated instead of 53).

### 4.2 Nonlinear split model (critical slope 0.561)

**The run as the directive wrote it stopped at its first pass.** It starts from the Addendum 26 surface (S_c = 0.561, 0.89 % of interior hillslope cells at the slope limit, misfit 550.6 m²) and the lidar's network. The first pass found 110 heads on that surface and a network of 22,427 cells, 42.4 % different from the starting one (5,165 cells newly channel). On that network no critical slope on the allowed ladder gave a steady solution, where "steady" is Addendum 26's rule: the Newton iteration converged and under 1 % of interior hillslope cells sit at the slope limit.

| iteration | heads | channel cells | share changed | S_c used (steps up) | interior cells at the clip | Newton iterations | misfit (m²) | too high / at head / within fill / retreated | share inside the bracket | median p (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (start: the Addendum 26 A1 surface) | – | 20,995 | – | 0.5613 | 0.89 % | – | 550.6 | – | – | – |
| 1 | 110 | 22,427 | 42.4% | none steady | – | – | – | 15 / 13 / 17 / 22 | 0.45 | -17 |

Every solve of that pass:

| iteration | S_c | step | start | Newton | iterations | wall (s) | interior cells at the clip | class | misfit (m²) | mass-balance error |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.5613 | 0 | carried | not converged (max_iter) | 25 | 1958 | 4.57% | not converged | 605.5 | +4.6e-04 |
| 1 | 0.5725 | 1 | carried | converged (tolerance) | 25 | 1886 | 4.37% | over 1 % at the limit | 608.8 | +4.6e-13 |
| 1 | 0.5840 | 2 | S_c step 1 | converged (tolerance) | 6 | 449 | 4.19% | over 1 % at the limit | 612.6 | +1.9e-13 |
| 1 | 0.5957 | 3 | S_c step 2 | converged (tolerance) | 6 | 449 | 4.01% | over 1 % at the limit | 616.9 | -8.3e-13 |
| 1 | 0.6076 | 4 | S_c step 3 | converged (tolerance) | 6 | 456 | 3.85% | over 1 % at the limit | 621.7 | +4.3e-14 |
| 1 | 0.6197 | 5 | S_c step 4 | converged (tolerance) | 6 | 449 | 3.70% | over 1 % at the limit | 627.0 | +1.1e-12 |
| 1 | 0.6321 | 6 | S_c step 5 | converged (tolerance) | 6 | 449 | 3.55% | over 1 % at the limit | 632.9 | -4.2e-13 |
| 1 | 0.6448 | 7 | S_c step 6 | converged (tolerance) | 6 | 451 | 3.38% | over 1 % at the limit | 639.3 | -7.3e-13 |
| 1 | 0.6577 | 8 | S_c step 7 | converged (tolerance) | 6 | 450 | 3.21% | over 1 % at the limit | 646.3 | +7.4e-13 |
| 1 | 0.6708 | 9 | S_c step 8 | converged (tolerance) | 6 | 446 | 3.05% | over 1 % at the limit | 653.9 | -1.7e-13 |
| 1 | 0.6842 | 10 | S_c step 9 | converged (tolerance) | 6 | 444 | 2.89% | over 1 % at the limit | 662.1 | +6.1e-13 |

**Observations.**

- At 0.561 the Newton iteration did not converge in 25 iterations (mass-balance error 5 × 10⁻⁴). From 0.573 up it converged at every step, with mass balance to 10⁻¹². What failed is the 1 % rule alone.
- The share of cells at the slope limit falls slowly, from 4.4 % at 0.573 to 2.9 % at 0.684, about 0.16 percentage points per 2 % step. The misfit rises over the same steps from 608.8 to 662.1 m². A straight-line continuation would reach 1 % near S_c ≈ 0.86; that is an extrapolation, not a result.
- Under the directive's rule ("if none converges within 10 steps, stop the run and report") the run ended here after 2.2 core-hours. It has no model surface, so it has no row in the bracket test. **B-3 cannot hold for this run, and B-1 and B-2 cannot be read for it.**

### 4.3 Nonlinear split model, any converged solve accepted (added variant)

The directive's sentence "raise S_c in 2 % steps until one converges" can also be read as Newton convergence alone. Because the strict run had already shown that this is the only way the loop can proceed, the previous session ran that reading as a separate, labelled variant: the same loop, an S_c step accepted as soon as the Newton iteration converges, whatever the share of cells at the slope limit. Its surfaces are solutions of the discrete equations with 3 to 5 % of interior cells held at the slope limit; by Addendum 26's rule they are not steady solutions of the unclipped model. It is not the directive's primary model and no reading is taken from it; it is reported beside the readings.

| iteration | heads | channel cells | share changed | S_c used (steps up) | interior cells at the clip | Newton iterations | misfit (m²) | too high / at head / within fill / retreated | share inside the bracket | median p (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (start: the Addendum 26 A1 surface) | – | 20,995 | – | 0.5613 | 0.89 % | – | 550.6 | – | – | – |
| 1 | 110 | 22,427 | 42.4% | 0.5725 (1) | 4.37% | 25 | 608.8 | 15 / 13 / 17 / 22 | 0.45 | -17 |
| 2 | 178 | 24,635 | 40.6% | none converged | – | – | – | 19 / 8 / 14 / 26 | 0.33 | -17 |

Every solve:

| iteration | S_c | step | start | Newton | iterations | wall (s) | interior cells at the clip | class | misfit (m²) | mass-balance error |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.5613 | 0 | carried | not converged (max_iter) | 25 | 1956 | 4.57% | not converged | 605.5 | +4.6e-04 |
| 1 | 0.5725 | 1 | carried | converged (tolerance) | 25 | 1775 | 4.37% | over 1 % at the limit | 608.8 | +4.6e-13 |
| 2 | 0.5613 | 0 | carried | not converged (max_iter) | 25 | 1707 | 3.77% | not converged | 596.5 | +1.2e-02 |
| 2 | 0.5725 | 1 | carried | not converged (max_iter) | 25 | 1714 | 3.58% | not converged | 598.7 | +6.2e-04 |
| 2 | 0.5840 | 2 | carried | not converged (max_iter) | 25 | 1703 | 3.38% | not converged | 601.3 | -6.0e-03 |
| 2 | 0.5957 | 3 | carried | not converged (max_iter) | 25 | 1694 | 3.18% | not converged | 604.5 | +7.6e-04 |
| 2 | 0.6076 | 4 | carried | not converged (max_iter) | 25 | 1672 | 3.03% | not converged | 608.1 | -3.4e-04 |
| 2 | 0.6197 | 5 | carried | not converged (max_iter) | 25 | 1705 | 2.86% | not converged | 612.2 | +2.6e-03 |
| 2 | 0.6321 | 6 | carried | not converged (max_iter) | 25 | 1702 | 2.71% | not converged | 617.0 | +3.9e-03 |
| 2 | 0.6448 | 7 | carried | not converged (max_iter) | 25 | 1738 | 2.58% | not converged | 622.3 | +4.5e-03 |
| 2 | 0.6577 | 8 | carried | not converged (max_iter) | 25 | 1689 | 2.44% | not converged | 627.6 | +3.8e-03 |
| 2 | 0.6708 | 9 | carried | not converged (max_iter) | 25 | 1723 | 2.33% | not converged | 633.4 | +1.5e-03 |
| 2 | 0.6842 | 10 | carried | not converged (max_iter) | 25 | 1768 | 2.21% | not converged | 640.2 | -4.2e-03 |

**Observations.**

- **Pass 1 is the strict run's pass 1.** The network is identical (22,427 cells; it is also, cell for cell, Addendum 27's one-pass network). The solve at 0.573 converged in 25 Newton iterations, the cap, with 4.4 % of interior cells at the slope limit and a misfit of 608.8 m² (550.6 on the lidar's network at 0.561).
- **Pass 2 found a larger network and could not be solved on it.** The pass-1 surface gives 178 heads (110 before) and 24,635 channel cells: 5,652 cells gained and 3,444 lost, 40.6 % of the network changed. On that network none of the 11 solves, each started from the carried surface, converged in 25 Newton iterations. Their mass-balance errors are 3 × 10⁻⁴ to 1 × 10⁻², so none is close to a solution. The run stopped under the same ladder rule after 6.3 core-hours.
- **The classes of the two networks** (the right-hand columns of the table) are those of networks, not of a self-consistent model. The pass-1 network is the one-pass reference row of section 5 (30 of 67 inside the bracket, 15 too high, 22 retreated). The pass-2 network, which has no model surface, would have 22 inside (0.33), 19 too high and 26 retreated: it moves away from the bracket in both directions at once.
- **Neither nonlinear run produced a network of its own.** The first-pass change is as large for the nonlinear model (42 %) as for the linear one with K and D held (44 %), and the second-pass change (41 %) is larger than the linear one's (25 %). Nothing here supports the expectation that nonlinear hillslopes make the iteration settle more easily; nothing tests it either, because the iteration could not be continued.

## 5. The bracket test

**The rule.** In each hollow the model's channel start is the uppermost channel cell within 5 m of the reference path. p is its distance along the valley from the head (positive upslope). Class 1, too high: p > +10 m. Class 2, at the mapped head: within 10 m. Class 3, within the fill: below the head but not more than 10 m past the toe. Class 4, retreated: farther down, or no channel within 300 m.

| model | too high | at the mapped head | within the fill | retreated | share inside the bracket (head + fill) | median p (m) | middle half of p | median p ÷ T (T ≥ 10 m) | no channel within 300 m | B-1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Real landscape through the same rule (reference) | 12 | 10 | 22 | 23 | 0.48 | -24 | -49 to -5 | -0.49 (n 52) | 0 | fails |
| AD model, rule 1 (incision at least half of uplift) | 67 | 0 | 0 | 0 | 0.00 | +72 | +46 to +111 | +1.52 (n 52) | 0 | **fails** |
| AD model, rule 2 (incision exceeds its own diffusion) | 67 | 0 | 0 | 0 | 0.00 | +72 | +46 to +111 | +1.52 (n 52) | 0 | **fails** |
| Linear split model, self-consistent (K, D re-fitted each pass) | 1 | 1 | 12 | 53 | 0.19 | -104 | -144 to -61 | -1.85 (n 52) | 0 | **fails** |
| Linear split model, self-consistent, K and D held | 5 | 5 | 21 | 36 | 0.39 | -52 | -106 to -20 | -1.01 (n 52) | 0 | **fails** |
| Nonlinear split model, one pass (reference) | 15 | 13 | 17 | 22 | 0.45 | -17 | -60 to +0 | -0.43 (n 52) | 0 | fails |
| Split model as fitted (channels copied from the lidar; reference) | 14 | 11 | 22 | 20 | 0.49 | -21 | -37 to +0 | -0.40 (n 52) | 0 | fails |
| AD model, rule 1, fitted at 2 m | 67 | 0 | 0 | 0 | 0.00 | +52 | +29 to +73 | +1.15 (n 52) | 0 | fails |
| AD model, rule 1, fitted at 4 m | 67 | 0 | 0 | 0 | 0.00 | +65 | +36 to +100 | +1.50 (n 52) | 0 | fails |
| AD model, rule 1, fitted at 8 m | 67 | 0 | 0 | 0 | 0.00 | +73 | +46 to +113 | +1.59 (n 52) | 0 | fails |

Figure 3 shows these rows as bars; Figure 4 shows every hollow.

**Readings.**

- **B-0 fails.** The reference has 0.48 of hollows in "at the mapped head" plus "within the fill"; 0.6 was needed.
- **B-1** (at least 0.6 inside the bracket and fewer than 10 too high), reported although B-0 failed:
  - AD model, rule 1: **fails** (0 of 67 inside; 67 too high).
  - AD model, rule 2: **fails** (0 of 67 inside; 67 too high).
  - Linear split model, self-consistent, K and D re-fitted: **fails** (13 of 67 inside, 0.19; 1 too high).
  - Linear split model, self-consistent, K and D held: **fails** (26 of 67 inside, 0.39; 5 too high).
  - Nonlinear split model, self-consistent: **cannot be read** (no model surface, section 4.2).
  - Reported only: the nonlinear split model after one pass (30 of 67, 0.45; 15 too high) and the split model as fitted (33 of 67, 0.49; 14 too high) fail both clauses, as the reference itself does (12 too high).
- **B-2 cannot be read**, because the nonlinear self-consistent model has no row. For orientation only: the one-pass nonlinear row is 0.06 above the linear K-and-D-held row (0.45 against 0.39; 0.2 was needed) and its median distance outside the bracket is 4 m against 19 m. That row is not self-consistent, and the pass-2 network it leads to is at 0.33.
- **B-3 fails.** The nonlinear self-consistent run neither converged nor cycled; it stopped at pass 1. The added variant stopped at pass 2.
- **F-1 holds** (ratio 1.24).

**Observations.**

- **The reference lands inside the bracket in 32 of 67 hollows (0.48).** It is too high in 12 and retreated in 23. Its median position is 24 m below the head, and the median toe is 33 m below the head, so the typical reference start sits near the toe and the ±10 m rule splits it almost evenly between "within the fill" and "retreated".
- **The AD model starts every channel too high**, a median 72 m above the mapped head, under both rules and at every grid spacing (2, 4 and 8 m: 67 of 67 too high). In the upper hollows, 74 % of cells are channel by its rule at 1 m, and 88, 96 and 98 % at 2, 4 and 8 m.
- **Both linear self-consistent runs retreat.** With K and D re-fitted, 53 of 67 hollows are retreated (median 104 m below the head). With K and D held, 36 are (median 52 m below).
- **The two one-pass split references behave like the real landscape** (0.45 and 0.49 inside the bracket), as they must: one copies the lidar's network and the other starts from it.

**What M&D would have measured at each model's channel starts** (area × slope² on the real lidar, at the spot where each model starts its channel; Figure 6):

| model | median (m²) | middle half | ÷ the heads' median | KS distance to the heads (p) | share in 500–4,000 m² |
|---|---|---|---|---|---|
| the 67 mapped heads | 894 | 612–1,229 | 1.00 | – | 0.78 |
| M&D Table 1 (63 heads) | 1,500 | 1,052–2,184 | 1.68 | – | 1.00 |
| Real landscape through the same rule (reference) | 1,269 | 1,020–2,066 | 1.42 | 0.39 (7e-05) | 0.85 |
| AD model, rule 1 (incision at least half of uplift) | 108 | 48–189 | 0.12 | 0.76 (3e-19) | 0.10 |
| AD model, rule 2 (incision exceeds its own diffusion) | 108 | 48–189 | 0.12 | 0.76 (3e-19) | 0.10 |
| Linear split model, self-consistent (K, D re-fitted each pass) | 1,763 | 1,134–4,123 | 1.97 | 0.48 (3e-07) | 0.60 |
| Linear split model, self-consistent, K and D held | 1,506 | 1,089–2,468 | 1.68 | 0.43 (5e-06) | 0.75 |
| Nonlinear split model, one pass (reference) | 1,175 | 761–2,066 | 1.31 | 0.25 (3e-02) | 0.73 |
| Split model as fitted (channels copied from the lidar; reference) | 1,251 | 915–2,057 | 1.40 | 0.34 (7e-04) | 0.85 |
| AD model, rule 1, fitted at 2 m | 269 | 114–446 | 0.30 | 0.61 (5e-12) | 0.22 |
| AD model, rule 1, fitted at 4 m | 130 | 58–326 | 0.15 | 0.69 (2e-15) | 0.16 |
| AD model, rule 1, fitted at 8 m | 114 | 68–195 | 0.13 | 0.75 (2e-18) | 0.12 |

The AD model's starts sit where the real landscape has an area × slope² of about 110 m², an eighth of the value at the mapped heads. The split models' starts sit at 1.3 to 2 times the heads' value, consistent with starting a little to well below the heads.

**Sensitivities** (cells are too high / at the head / within the fill / retreated, with the share inside the bracket in brackets):

| model | as read (lateral 5 m, tolerance 10 m, 67 heads) | tolerance 5 m | tolerance 15 m | lateral 2.5 m | lateral 10 m | heads 1–64 only |
|---|---|---|---|---|---|---|
| Real landscape through the same rule (reference) | 12 / 10 / 22 / 23 (0.48) | 14 / 4 / 26 / 23 (0.45) | 12 / 15 / 18 / 22 (0.49) | 12 / 5 / 24 / 26 (0.43) | 12 / 20 / 18 / 17 (0.57) | 12 / 9 / 22 / 21 (0.48) |
| AD model, rule 1 (incision at least half of uplift) | 67 / 0 / 0 / 0 (0.00) | 67 / 0 / 0 / 0 (0.00) | 65 / 2 / 0 / 0 (0.03) | 67 / 0 / 0 / 0 (0.00) | 67 / 0 / 0 / 0 (0.00) | 64 / 0 / 0 / 0 (0.00) |
| AD model, rule 2 (incision exceeds its own diffusion) | 67 / 0 / 0 / 0 (0.00) | 67 / 0 / 0 / 0 (0.00) | 65 / 2 / 0 / 0 (0.03) | 67 / 0 / 0 / 0 (0.00) | 67 / 0 / 0 / 0 (0.00) | 64 / 0 / 0 / 0 (0.00) |
| Linear split model, self-consistent (K, D re-fitted each pass) | 1 / 1 / 12 / 53 (0.19) | 1 / 1 / 12 / 53 (0.19) | 1 / 3 / 11 / 52 (0.21) | 1 / 0 / 11 / 55 (0.16) | 1 / 3 / 12 / 51 (0.22) | 1 / 1 / 11 / 51 (0.19) |
| Linear split model, self-consistent, K and D held | 5 / 5 / 21 / 36 (0.39) | 7 / 2 / 22 / 36 (0.36) | 5 / 10 / 20 / 32 (0.45) | 5 / 3 / 21 / 38 (0.36) | 5 / 11 / 20 / 31 (0.46) | 5 / 4 / 21 / 34 (0.39) |
| Nonlinear split model, one pass (reference) | 15 / 13 / 17 / 22 (0.45) | 15 / 9 / 21 / 22 (0.45) | 13 / 19 / 15 / 20 (0.51) | 15 / 6 / 18 / 28 (0.36) | 15 / 21 / 16 / 15 (0.55) | 14 / 12 / 17 / 21 (0.45) |
| Split model as fitted (channels copied from the lidar; reference) | 14 / 11 / 22 / 20 (0.49) | 16 / 4 / 27 / 20 (0.46) | 13 / 17 / 18 / 19 (0.52) | 14 / 5 / 25 / 23 (0.45) | 14 / 21 / 18 / 14 (0.58) | 13 / 10 / 22 / 19 (0.50) |
| AD model, rule 1, fitted at 2 m | 67 / 0 / 0 / 0 (0.00) | 67 / 0 / 0 / 0 (0.00) | 63 / 4 / 0 / 0 (0.06) | 67 / 0 / 0 / 0 (0.00) | 67 / 0 / 0 / 0 (0.00) | 64 / 0 / 0 / 0 (0.00) |
| AD model, rule 1, fitted at 4 m | 67 / 0 / 0 / 0 (0.00) | 67 / 0 / 0 / 0 (0.00) | 63 / 4 / 0 / 0 (0.06) | 67 / 0 / 0 / 0 (0.00) | 67 / 0 / 0 / 0 (0.00) | 64 / 0 / 0 / 0 (0.00) |
| AD model, rule 1, fitted at 8 m | 67 / 0 / 0 / 0 (0.00) | 67 / 0 / 0 / 0 (0.00) | 65 / 2 / 0 / 0 (0.03) | 67 / 0 / 0 / 0 (0.00) | 67 / 0 / 0 / 0 (0.00) | 64 / 0 / 0 / 0 (0.00) |

- The AD result does not move: at a channel rule of a quarter or three-quarters of uplift, 67 and 66 of 67 are too high; with rule 2 at twice the diffusion term, 63 are too high and 4 at the head (median 23 m above the head).
- The reference never reaches 0.6. The largest change comes from the lateral search distance: 0.43 at 2.5 m, 0.48 at 5 m, 0.57 at 10 m.
- Dropping the three new heads changes nothing.

## 6. The viewer

`reports/v2/viewer/a28_ttv_hollows.html` (11.56 MB, one file, no network access). It shows the 1 m hillshade (light from the north-west), roads, the 67 mapped heads, the traced hollows, the upper hollow, the reference path and toe, and one switchable layer per model with each channel start coloured by its class. Clicking a head lists T, the upslope extent, the fill width and, for every model, p and the class. The Addendum 24 layers are still there, switched off. Of the model layers only the reference is on at the start; there is no nonlinear self-consistent layer because that run has no network.

Tested in headless Chromium at 1400 × 900 and 400 × 800 (job 54527223, on the final build): the built-in check reproduces Addendum 23's counts, 67 hollows, heads and toes load, the panel shows the bracket rows and the version-2 note for a new head, there are no console errors, no network requests, and the barred file name is absent. I looked at four of the six screenshots after the final build (both sizes of the selected-head view, the wide default view and the wide all-models view) (`figures/a28/a28_viewer_*.png`): no overlapping text. After the first test the previous session fixed two things: head numbers in the table printed as "20.0", and the profile box was blank without explanation for heads that have no Addendum 24 profile.

## 7. The planner's expectations

| expectation | held? |
|---|---|
| F-1 holds | yes (ratio 1.24) |
| T has a median of 30 to 60 m | yes, just (33 m) |
| The upslope extent exceeds the Addendum 27 axis in most hollows | yes (38 of 64) |
| B-0 holds, with the reference mostly within the fill | **no**: 0.48. "Within the fill" is its largest class in the bracket (22), but "retreated" is larger (23) |
| AD rule 1 and rule 2 fail B-1, mostly too high, with most of each upper hollow channel | yes (67 of 67; 74 % of upper-hollow cells) |
| The linear self-consistent runs fail B-1, mostly retreated | yes (53 and 36 of 67) |
| The K-and-D-held linear run does not settle | yes |
| The nonlinear self-consistent run: no expectation on B-1 | nothing to hold: no row |
| B-3 more likely for the nonlinear run than for the linear runs | **no**: it stopped at pass 1 (the added variant at pass 2); the linear run at least completed 20 passes |

## 8. Evidence and weakness

Observations are in the sections above; this section says how much weight each can bear.

1. **The bracket test does not discriminate, and the reason is visible.** Observation: the reference starts a median 24 m below the mapped head; the median toe is 33 m below it; in 15 of 67 hollows the toe is under 10 m below the head; the tracing was placed with an RMS error of 9.5 m. Interpretation: the offset the rule itself carries (26 m downslope in Addendum 27) is about as long as the bracket, so "within the fill" and "retreated" are split nearly at random for the reference (22 against 23). No sensitivity lifts the reference to 0.6 (0.43 to 0.57).
2. **The one contrast that is robust is "too high".** The AD model is too high in 67 of 67 hollows under every rule, share and grid spacing tried (63 of 67 at the ×2 sensitivity); the reference in 12; the linear self-consistent models in 1 and 5. As in Addendum 27, this says that the AD channel condition is met almost everywhere (70 % of cells, 74 % of upper-hollow cells), more than it says where a channel starts. Rule 2 adds nothing to rule 1.
3. **The linear retreat is real but its size depends on what is held.** 53 of 67 retreated with K and D re-fitted, 36 with them held. The classes are stable from pass 4 on although 12 to 19 % of network cells change every pass. The run did not settle, and it was run from one start.
4. **The nonlinear result is a statement about a solve protocol.** What was observed: on the model's own first-pass network, Newton does not converge from the carried start at 0.561; it converges at 0.573 to 0.684 with 2.9 to 4.4 % of cells at the slope limit; on the second-pass network it does not converge at all in 25 iterations from the carried start. What was not tried: more Newton iterations (the 0.573 solve converged exactly at the cap, so the cap may be binding), a start other than the carried surface, stepping S_c down from a high value instead of up from 0.561, more than 10 steps, or changing only part of the network per pass. So "no steady solution exists" is not shown. The straight-line figure of S_c ≈ 0.86 for a 1 % share on the first-pass network is an extrapolation.
5. **Why the own network is harder is not established.** Observation: on the lidar's network at 0.561 the share of cells at the slope limit is 0.89 %; on the model's own first-pass network it is 4.6 % (not converged) at 0.561 and 4.4 % at 0.573. Speculation, not tested: the own network removes channel cells from some hollows (3,444 lost at pass 2) and the hillslopes left there steepen to the limit.
6. **The toe has its own weaknesses.** The reference path follows the lidar smoothed at 6 m and runs in long straight segments across valley floors (Figure 1, middle and right windows). The toe is the first exit of that path from the polygon; 6 paths re-enter within 30 m. The polygons were traced on a scan registered to 9.5 m RMS.
7. **The "share of the upper hollow that is channel" is measured on a strip**, not on the whole bowl (section 3). It is 0.74 for the AD model at 1 m and 0.00 to 0.01 for every mask-based model.
8. **The area × slope² comparison is descriptive.** The same 67 hollows are in every row, so the Kolmogorov–Smirnov p-values are not tests.

## 9. Decisions needed

1. **What to do with a bracket test that the real landscape fails.** Options: (a) keep it as a description only; (b) keep only the "too high" class as a reading, which is the one contrast that survives every sensitivity; (c) re-base each model on the reference's shares, as Addendum 22 did for the head metrics; (d) redefine the lower end of the bracket. My recommendation is (b): the data cannot separate "within the fill" from "retreated" at the scale of T, and (c) would hide that.
2. **Whether to pursue the nonlinear self-consistent model, and how.** As run, it stops. A bounded pilot on the first-pass and second-pass networks could tell a solver limit from a model property: raise the Newton cap (say to 60), step S_c down from 0.9 instead of up from 0.561, and record the share of cells at the slope limit against S_c. I estimate 5 to 10 core-hours. I have not run it: it changes the directive's protocol.
3. **Which "steady" rule applies in a self-consistent run.** The 1 % rule of Addendum 26 stops the directive's run at pass 1. The added variant drops it and gets one pass further. If a looser rule (for example 5 %) is acceptable for this purpose, say so and it becomes the rule; I did not choose one.
4. **AD rule 2.** It is rule 1. Either drop it or replace it with a rule that is independent on a steady surface; I have not proposed one.
5. **C\*.** Kept at 876.3 m² as directed. The 67 version-2 heads give 894 m². Confirm it stays.
6. **The figure and code fixes made after renders** (Appendix B) changed presentation only; no reading or rule was changed after results were seen. The added variant was designed after the strict run's first solves were seen and is labelled as such.

## 10. Appendices

### A. Rules and verdicts

| reading | rule (fixed before any result) | value | verdict |
|---|---|---|---|
| B-0 | reference: at least 0.6 of 67 hollows at the head or within the fill | 32 of 67 (0.48) | **fails** |
| B-1, AD model, rule 1 | at least 0.6 inside the bracket and fewer than 10 too high | 0 inside; 67 too high | **fails** |
| B-1, AD model, rule 2 | same | 0 inside; 67 too high | **fails** |
| B-1, linear split model, self-consistent, K and D re-fitted | same | 13 inside (0.19); 1 too high | **fails** |
| B-1, linear split model, self-consistent, K and D held | same | 26 inside (0.39); 5 too high | **fails** |
| B-1, nonlinear split model, self-consistent | same | no model surface | **cannot be read** |
| B-2 | nonlinear share exceeds the K-and-D-held linear share by 0.2 and its median distance outside the bracket is smaller | no nonlinear row | **cannot be read** |
| B-3 | nonlinear run converged, or a cycle of at most 3 | stopped at pass 1 (no steady solution on the ladder) | **fails** |
| F-1 | median fill width at the head within 0.67 to 1.5 × Table 1's 30 m | 37 m, ratio 1.24 | **holds** |

Because B-0 fails, the directive calls B-1 to B-3 uninformative; the verdicts above are recorded for completeness.

### B. Figures

Every figure was rendered and looked at, the final versions included. Fixed after the first render (previous session): Figure 4's vertical axis ran the wrong way against its labels; Figure 5 had half-iteration tick marks and a point touching the top edge. Fixed after the second render (this session): panel titles overlapped in Figure 6 and ran to the edge in Figures 4 and 5 while the added variant had a panel; the gap above Figure 3's legend was closed; the captions of Figures 3 to 6 now say why the nonlinear self-consistent run has no row. No overlapping text remains. One thing left as it is: Figure 5's "How to read" still describes a nonlinear column that the figure does not have.

- **Figure 1. Where are the field brackets?** `figures/a28/fig1_brackets_map.png` (1.24 MB)
  - How to read: Three windows of the 1 m lidar hillshade (light from the upper left), each 400 m on a side: the three non-overlapping windows inside the study area that hold the most mapped heads. Brown outlines are the colluvial hollows Steve traced from M&D's Fig. 3; orange triangles are his mapped channel heads. From each head the light-blue line runs 300 m down the valley; the black cross marks the toe, the last point of that line inside the deposit. The field bracket in a hollow is the stretch of light-blue line from the triangle to the cross. The yellow tint is the upper hollow: the part of the deposit whose water reaches the head. Roads are grey. North is up.
  - What it shows: The windows hold 11, 11, 10 of the 67 mapped heads. Over all 67 hollows the toe lies a median 33 m below the head (middle half 15 to 61 m) and the upper hollow reaches a median 77 m above it (52 to 115 m). In 7 hollows the head is at the deposit's lower end (toe distance zero).
- **Figure 2. Do the traced hollows look like M&D's deposits?** `figures/a28/fig2_hollows_vs_md.png` (0.22 MB)
  - How to read: Left: one dot per channel head, the width of the colluvial fill at the head. Top row, M&D's field measurements (Table 1); bottom row, the traced hollows, measured across the valley through the mapped head. The black bar is the middle half and the tick the median; the dashed line is Table 1's median. Middle: one dot per hollow, how far the traced deposit reaches above the head (top row) and how far the toe lies below it (bottom row). Right: for heads 1 to 64, the upslope extent of the traced hollow against the length of the Addendum 27 hollow axis above the pick; points above the dashed 1:1 line are hollows that reach farther up than that axis did. All axes are linear, from zero.
  - What it shows: Fill width at the head: traced hollows median 37 m (middle half 28 to 50); M&D Table 1 median 30 m (20 to 44); ratio 1.24 (reading F-1 holds: within 0.67 to 1.5). Upslope extent median 77 m (52 to 115); toe distance T median 33 m (15 to 61), zero in 7 hollows and under 10 m in 15. The upslope extent exceeds the Addendum 27 axis length in 38 of 64 hollows (axis median 65 m; extent median over the same heads 77 m).
- **Figure 3 (the main figure). Where does each model start its channels relative to the field bracket?** `figures/a28/fig3_bracket_classes.png` (0.30 MB)
  - How to read: One bar per model, split by where the model's channel starts in each of the 67 hollows. From the left: green, at the mapped head (within 10 m); purple, within the colluvial fill between the head and the deposit's toe; orange, too high (the channel runs more than 10 m up into the unchanneled hollow above the head); dark grey, retreated (the channel starts below the toe, or there is none within 300 m). Green plus purple is the share of hollows where the channel starts inside the field bracket; the dashed line is the 0.6 that the readings ask for. The top bar is the reference, the real landscape read through the same rule; the next rows are the models the readings are written for; below the dotted line are reference and sensitivity rows.
  - What it shows: Real landscape through the same rule (reference): 12 too high, 10 at the head, 22 within the fill, 23 retreated (inside the bracket 0.48); AD model, rule 1 (incision at least half of uplift): 67 too high, 0 at the head, 0 within the fill, 0 retreated (inside the bracket 0.00); AD model, rule 2 (incision exceeds its own diffusion): 67 too high, 0 at the head, 0 within the fill, 0 retreated (inside the bracket 0.00); Linear split model, self-consistent (K, D re-fitted each pass): 1 too high, 1 at the head, 12 within the fill, 53 retreated (inside the bracket 0.19); Linear split model, self-consistent, K and D held: 5 too high, 5 at the head, 21 within the fill, 36 retreated (inside the bracket 0.39); Nonlinear split model, one pass (reference): 15 too high, 13 at the head, 17 within the fill, 22 retreated (inside the bracket 0.45); Split model as fitted (channels copied from the lidar; reference): 14 too high, 11 at the head, 22 within the fill, 20 retreated (inside the bracket 0.49); AD model, rule 1, fitted at 2 m: 67 too high, 0 at the head, 0 within the fill, 0 retreated (inside the bracket 0.00); AD model, rule 1, fitted at 4 m: 67 too high, 0 at the head, 0 within the fill, 0 retreated (inside the bracket 0.00); AD model, rule 1, fitted at 8 m: 67 too high, 0 at the head, 0 within the fill, 0 retreated (inside the bracket 0.00). Reading B-0 (the reference reaches 0.6) fails at 0.48. The nonlinear split model's self-consistent run has no row or panel: it stopped at its first pass because no critical slope on the allowed ladder gave a steady solution (section 4.2 of the report). An added variant that accepts any converged solve finished one pass, whose network is the one scored as 'Nonlinear split model, one pass', and stopped at the second, where no solve converged (section 4.3).
- **Figure 4. How far is each start from the head, against how far the fill reaches?** `figures/a28/fig4_position_vs_toe.png` (0.32 MB)
  - How to read: One panel per model, one dot per hollow. Across: the toe distance T, how far the colluvial fill reaches below the mapped head in that hollow. Up and down: where the model starts its channel, in metres from the mapped head; positive is upslope of the head (towards the top), negative is downslope. The coloured bands are the four classes: orange at the top, too high; the green strip, within 10 m of the head; the purple wedge, within the fill (it widens to the right because a longer fill gives more room); grey at the bottom, retreated below the toe. Dots are coloured by their class; a triangle on the bottom edge is a hollow with no channel within 300 m. Both axes are linear; positions beyond the plotted range are drawn at its edge.
  - What it shows: AD model, rule 1 (incision at least half of uplift): median position +72 m (middle half +46 to +111; + is upslope), median position ÷ T +1.52 over the 52 hollows with T ≥ 10 m, 0 without a channel; AD model, rule 2 (incision exceeds its own diffusion): median position +72 m (middle half +46 to +111; + is upslope), median position ÷ T +1.52 over the 52 hollows with T ≥ 10 m, 0 without a channel; Linear split model, self-consistent (K, D re-fitted each pass): median position -104 m (middle half -144 to -61; + is upslope), median position ÷ T -1.85 over the 52 hollows with T ≥ 10 m, 0 without a channel; Linear split model, self-consistent, K and D held: median position -52 m (middle half -106 to -20; + is upslope), median position ÷ T -1.01 over the 52 hollows with T ≥ 10 m, 0 without a channel. T is zero in 7 hollows, where the purple wedge has no width. The nonlinear split model's self-consistent run has no row or panel: it stopped at its first pass because no critical slope on the allowed ladder gave a steady solution (section 4.2 of the report). An added variant that accepts any converged solve finished one pass, whose network is the one scored as 'Nonlinear split model, one pass', and stopped at the second, where no solve converged (section 4.3).
- **Figure 5. Does each split model's own channel network settle?** `figures/a28/fig5_selfconsistent.png` (0.24 MB)
  - How to read: One column per self-consistent run; nothing is re-fitted between passes. Each pass finds the channel heads on the model's own surface and solves the model again on that network. Top: the number of channel cells. Second: the misfit to the lidar inside the M&D study area. Third: for the linear run, the share of network cells that changed from the previous pass (a settled network is below the dashed 0.5 % line); for the nonlinear run, the critical slope that gave a steady solution (the dashed line is the held value). Bottom: the 67 hollows by class at each pass (green and purple are inside the field bracket; the dashed line is 0.6). A network that settles shows flat lines and bars that stop changing. All axes are linear.
  - What it shows: Linear split model, self-consistent, K and D held: did not settle after 20 iterations; network 20,995 cells at the start, 19,836 at the last iteration; cells changed per pass 11.5 to 44.2 % (last 13.0 %); misfit 444 to 487 m² (last 455); share inside the bracket per iteration 0.33 to 0.39. The nonlinear split model's self-consistent run has no row or panel: it stopped at its first pass because no critical slope on the allowed ladder gave a steady solution (section 4.2 of the report). An added variant that accepts any converged solve finished one pass, whose network is the one scored as 'Nonlinear split model, one pass', and stopped at the second, where no solve converged (section 4.3).
- **Figure 6. What would M&D have measured where each model starts its channels?** `figures/a28/fig6_area_slope2_at_starts.png` (0.37 MB)
  - How to read: One panel per model. The filled histogram counts the 67 hollows by the area × slope² that the M&D-style measurement gives on the real lidar at the spot where that model starts its channel: 'if the channel started here, what would M&D have measured?'. The orange outline, the same in every panel, is that measurement at Steve's mapped heads; the dashed black outline is M&D's own Table 1. The green band is the range M&D (1992) report, 500 to 4,000 m². A model that starts its channels where the field does has a filled histogram lying on the orange outline. The x axis is logarithmic; values below 10 m² (including zero) are drawn in the first bin.
  - What it shows: At the 67 mapped heads: median 894 m² (middle half 612 to 1,229; 0.78 in the M&D range); Table 1: median 1,500 m². Real landscape through the same rule (reference): median 1,269 m² (1.42 × the heads'), middle half 1,020 to 2,066, Kolmogorov–Smirnov distance 0.39 (p 7e-05), in the 500–4,000 m² range 0.85; AD model, rule 1 (incision at least half of uplift): median 108 m² (0.12 × the heads'), middle half 48 to 189, Kolmogorov–Smirnov distance 0.76 (p 3e-19), in the 500–4,000 m² range 0.10; AD model, rule 2 (incision exceeds its own diffusion): median 108 m² (0.12 × the heads'), middle half 48 to 189, Kolmogorov–Smirnov distance 0.76 (p 3e-19), in the 500–4,000 m² range 0.10; Linear split model, self-consistent (K, D re-fitted each pass): median 1,763 m² (1.97 × the heads'), middle half 1,134 to 4,123, Kolmogorov–Smirnov distance 0.48 (p 3e-07), in the 500–4,000 m² range 0.60; Linear split model, self-consistent, K and D held: median 1,506 m² (1.68 × the heads'), middle half 1,089 to 2,468, Kolmogorov–Smirnov distance 0.43 (p 5e-06), in the 500–4,000 m² range 0.75; Nonlinear split model, one pass (reference): median 1,175 m² (1.31 × the heads'), middle half 761 to 2,066, Kolmogorov–Smirnov distance 0.25 (p 0.03), in the 500–4,000 m² range 0.73; Split model as fitted (channels copied from the lidar; reference): median 1,251 m² (1.40 × the heads'), middle half 915 to 2,057, Kolmogorov–Smirnov distance 0.34 (p 0.0007), in the 500–4,000 m² range 0.85; AD model, rule 1, fitted at 2 m: median 269 m² (0.30 × the heads'), middle half 114 to 446, Kolmogorov–Smirnov distance 0.61 (p 5e-12), in the 500–4,000 m² range 0.22; AD model, rule 1, fitted at 4 m: median 130 m² (0.15 × the heads'), middle half 58 to 326, Kolmogorov–Smirnov distance 0.69 (p 2e-15), in the 500–4,000 m² range 0.16; AD model, rule 1, fitted at 8 m: median 114 m² (0.13 × the heads'), middle half 68 to 195, Kolmogorov–Smirnov distance 0.75 (p 2e-18), in the 500–4,000 m² range 0.12. The p-values are descriptive (the same 67 hollows in every panel). The nonlinear split model's self-consistent run has no row or panel: it stopped at its first pass because no critical slope on the allowed ladder gave a steady solution (section 4.2 of the report). An added variant that accepts any converged solve finished one pass, whose network is the one scored as 'Nonlinear split model, one pass', and stopped at the second, where no solve converged (section 4.3).

### C. Per-hollow table

p in metres (positive upslope of the mapped head) with the class in brackets: 1 too high, 2 at the head, 3 within the fill, 4 retreated; "none" is no channel within 300 m. Column codes: OBS the reference; AD1, AD2 the AD model under rules 1 and 2; SC the linear self-consistent model with K and D re-fitted; SCF the same with K and D held; NL1 the nonlinear model, one pass; PF_C the split model as fitted; AD1_dx2/4/8 the AD model fitted at 2, 4 and 8 m.

| head | T (m) | upslope extent (m) | fill width (m) | OBS | AD1 | AD2 | SC | SCF | NL1 | PF_C | AD1_dx2 | AD1_dx4 | AD1_dx8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 125 | 130 | 54 | -11 (3) | +129 (1) | +129 (1) | -186 (4) | -11 (3) | +26 (1) | -11 (3) | +52 (1) | +116 (1) | +130 (1) |
| 2 | 126 | 154 | 65 | +30 (1) | +154 (1) | +154 (1) | -30 (3) | +30 (1) | +44 (1) | +30 (1) | +43 (1) | +95 (1) | +126 (1) |
| 3 | 66 | 130 | 52 | -5 (2) | +130 (1) | +130 (1) | -270 (4) | -5 (2) | +24 (1) | -5 (2) | +99 (1) | +88 (1) | +130 (1) |
| 4 | 63 | 53 | 45 | -81 (4) | +47 (1) | +47 (1) | -240 (4) | -144 (4) | -81 (4) | -81 (4) | +53 (1) | +53 (1) | +53 (1) |
| 5 | 44 | 76 | 25 | -33 (3) | +76 (1) | +76 (1) | -77 (4) | -77 (4) | -77 (4) | -33 (3) | +38 (1) | +76 (1) | +76 (1) |
| 6 | 137 | 154 | 50 | +0 (2) | +154 (1) | +154 (1) | -115 (3) | +0 (2) | +49 (1) | +18 (1) | +56 (1) | +56 (1) | +154 (1) |
| 7 | 33 | 103 | 28 | -23 (3) | +103 (1) | +103 (1) | -133 (4) | -133 (4) | -133 (4) | -23 (3) | +30 (1) | +103 (1) | +103 (1) |
| 8 | 65 | 77 | 31 | -46 (3) | +57 (1) | +57 (1) | -143 (4) | -35 (3) | -7 (2) | -28 (3) | +57 (1) | +77 (1) | +77 (1) |
| 9 | 19 | 100 | 34 | -20 (3) | +58 (1) | +58 (1) | -20 (3) | -20 (3) | -20 (3) | -20 (3) | +71 (1) | +29 (1) | +100 (1) |
| 10 | 34 | 59 | 45 | -13 (3) | +56 (1) | +56 (1) | -13 (3) | -13 (3) | -13 (3) | -13 (3) | +24 (1) | +33 (1) | +59 (1) |
| 11 | 14 | 67 | 28 | -13 (3) | +46 (1) | +46 (1) | -139 (4) | -13 (3) | -13 (3) | -13 (3) | +47 (1) | +44 (1) | +67 (1) |
| 12 | 36 | 59 | 48 | -9 (2) | +59 (1) | +59 (1) | -137 (4) | -9 (2) | -9 (2) | -9 (2) | +51 (1) | +58 (1) | +59 (1) |
| 13 | 54 | 73 | 55 | -36 (3) | +73 (1) | +73 (1) | -47 (3) | -36 (3) | -32 (3) | -36 (3) | +21 (1) | +65 (1) | +73 (1) |
| 14 | 6 | 74 | 17 | -154 (4) | +24 (1) | +24 (1) | -154 (4) | -154 (4) | +0 (2) | -154 (4) | +25 (1) | +74 (1) | +28 (1) |
| 15 | 5 | 208 | 11 | +142 (1) | +207 (1) | +207 (1) | -271 (4) | -54 (4) | +28 (1) | +142 (1) | +17 (1) | +26 (1) | +208 (1) |
| 16 | 0 | 52 | 10 | -62 (4) | +52 (1) | +52 (1) | -296 (4) | -107 (4) | -107 (4) | -62 (4) | +16 (1) | +52 (1) | +52 (1) |
| 17 | 0 | 183 | 35 | +46 (1) | +183 (1) | +183 (1) | +33 (1) | +48 (1) | +105 (1) | +46 (1) | +68 (1) | +183 (1) | +183 (1) |
| 18 | 20 | 118 | 57 | +28 (1) | +118 (1) | +118 (1) | -90 (4) | +32 (1) | +52 (1) | +28 (1) | +117 (1) | +118 (1) | +118 (1) |
| 19 | 17 | 160 | 28 | +52 (1) | +159 (1) | +159 (1) | -14 (3) | +31 (1) | +53 (1) | +52 (1) | +78 (1) | +157 (1) | +160 (1) |
| 20 | 49 | 77 | 47 | -33 (3) | +74 (1) | +74 (1) | -100 (4) | -100 (4) | -18 (3) | -33 (3) | +67 (1) | +77 (1) | +77 (1) |
| 21 | 65 | 146 | 53 | +0 (2) | +143 (1) | +143 (1) | -129 (4) | +32 (1) | +58 (1) | +0 (2) | +67 (1) | +146 (1) | +146 (1) |
| 22 | 54 | 36 | 51 | -25 (3) | +29 (1) | +29 (1) | -130 (4) | -75 (4) | -75 (4) | -25 (3) | +36 (1) | +21 (1) | +36 (1) |
| 23 | 0 | 72 | 3 | +38 (1) | +72 (1) | +72 (1) | -96 (4) | -96 (4) | -96 (4) | +38 (1) | +72 (1) | +72 (1) | +72 (1) |
| 24 | 16 | 42 | 34 | -38 (4) | +39 (1) | +39 (1) | -60 (4) | -60 (4) | -60 (4) | -38 (4) | +34 (1) | +36 (1) | +42 (1) |
| 25 | 56 | 70 | 44 | -27 (3) | +69 (1) | +69 (1) | -82 (4) | -82 (4) | -27 (3) | -27 (3) | +14 (1) | +17 (1) | +70 (1) |
| 26 | 25 | 36 | 32 | -108 (4) | +36 (1) | +36 (1) | -108 (4) | -108 (4) | -108 (4) | -108 (4) | +36 (1) | +36 (1) | +36 (1) |
| 27 | 4 | 14 | 20 | -36 (4) | +13 (1) | +13 (1) | -178 (4) | -178 (4) | -36 (4) | -36 (4) | +14 (1) | +14 (1) | +12 (1) |
| 28 | 26 | 90 | 27 | -55 (4) | +89 (1) | +89 (1) | -55 (4) | -55 (4) | -55 (4) | -55 (4) | +27 (1) | +52 (1) | +62 (1) |
| 29 | 67 | 34 | 52 | -32 (3) | +31 (1) | +31 (1) | -272 (4) | -272 (4) | -196 (4) | -32 (3) | +31 (1) | +34 (1) | +34 (1) |
| 30 | 5 | 52 | 14 | -32 (4) | +52 (1) | +52 (1) | -227 (4) | -227 (4) | -150 (4) | -32 (4) | +52 (1) | +12 (1) | +52 (1) |
| 31 | 0 | 38 | 27 | -17 (4) | +35 (1) | +35 (1) | -165 (4) | -165 (4) | -17 (4) | -17 (4) | +34 (1) | +34 (1) | +38 (1) |
| 32 | 60 | 88 | 35 | -22 (3) | +87 (1) | +87 (1) | -60 (3) | -34 (3) | -76 (4) | -22 (3) | +61 (1) | +86 (1) | +88 (1) |
| 33 | 24 | 75 | 28 | -43 (4) | +65 (1) | +65 (1) | -43 (4) | -37 (4) | -20 (3) | -43 (4) | +68 (1) | +62 (1) | +73 (1) |
| 34 | 104 | 109 | 61 | -7 (2) | +109 (1) | +109 (1) | -158 (4) | -158 (4) | -103 (3) | -7 (2) | +79 (1) | +109 (1) | +109 (1) |
| 35 | 175 | 122 | 51 | +27 (1) | +122 (1) | +122 (1) | -198 (4) | -29 (3) | -4 (2) | +27 (1) | +86 (1) | +122 (1) | +122 (1) |
| 36 | 95 | 126 | 64 | -20 (3) | +126 (1) | +126 (1) | -167 (4) | -52 (3) | +18 (1) | -20 (3) | +88 (1) | +95 (1) | +126 (1) |
| 37 | 79 | 74 | 78 | -133 (4) | +72 (1) | +72 (1) | -133 (4) | -133 (4) | -94 (4) | -133 (4) | +40 (1) | +38 (1) | +42 (1) |
| 38 | 57 | 64 | 77 | -93 (4) | +55 (1) | +55 (1) | -99 (4) | -93 (4) | -52 (3) | -93 (4) | +48 (1) | +48 (1) | +46 (1) |
| 39 | 41 | 51 | 46 | -9 (2) | +51 (1) | +51 (1) | -122 (4) | -23 (3) | -122 (4) | -9 (2) | +51 (1) | +51 (1) | +51 (1) |
| 40 | 24 | 103 | 35 | +15 (1) | +98 (1) | +98 (1) | -78 (4) | -173 (4) | +31 (1) | +15 (1) | +99 (1) | +100 (1) | +100 (1) |
| 41 | 3 | 18 | 38 | -14 (4) | +18 (1) | +18 (1) | -88 (4) | -14 (4) | -14 (4) | -14 (4) | +18 (1) | +18 (1) | +18 (1) |
| 42 | 0 | 18 | 15 | -4 (2) | +17 (1) | +17 (1) | -144 (4) | -12 (4) | -4 (2) | -4 (2) | +15 (1) | +18 (1) | +18 (1) |
| 43 | 149 | 66 | 52 | -52 (3) | +56 (1) | +56 (1) | -153 (3) | -153 (3) | -83 (3) | -52 (3) | +56 (1) | +66 (1) | +66 (1) |
| 44 | 18 | 86 | 50 | +0 (2) | +86 (1) | +86 (1) | -145 (4) | -123 (4) | +0 (2) | +0 (2) | +86 (1) | +86 (1) | +86 (1) |
| 45 | 104 | 123 | 46 | +40 (1) | +123 (1) | +123 (1) | -80 (3) | -41 (3) | -3 (2) | +40 (1) | +30 (1) | +38 (1) | +123 (1) |
| 46 | 71 | 122 | 54 | -105 (4) | +93 (1) | +93 (1) | -105 (4) | -105 (4) | -60 (3) | -105 (4) | +112 (1) | +112 (1) | +112 (1) |
| 47 | 18 | 37 | 40 | -21 (3) | +18 (1) | +18 (1) | -55 (4) | -55 (4) | -21 (3) | -21 (3) | +14 (1) | +14 (1) | +14 (1) |
| 48 | 31 | 81 | 31 | +25 (1) | +81 (1) | +81 (1) | -108 (4) | -24 (3) | +62 (1) | +25 (1) | +80 (1) | +80 (1) | +81 (1) |
| 49 | 30 | 108 | 34 | -57 (4) | +58 (1) | +58 (1) | -57 (4) | -57 (4) | -57 (4) | -57 (4) | +59 (1) | +107 (1) | +102 (1) |
| 50 | 65 | 155 | 46 | -33 (3) | +153 (1) | +153 (1) | -94 (4) | -39 (3) | -16 (3) | -33 (3) | +115 (1) | +153 (1) | +155 (1) |
| 51 | 32 | 59 | 37 | -32 (3) | +58 (1) | +58 (1) | -32 (3) | -32 (3) | -32 (3) | -32 (3) | +52 (1) | +55 (1) | +59 (1) |
| 52 | 7 | 195 | 27 | +94 (1) | +193 (1) | +193 (1) | -62 (4) | -62 (4) | -38 (4) | +94 (1) | +59 (1) | +184 (1) | +193 (1) |
| 53 | 0 | 73 | 12 | -46 (4) | +65 (1) | +65 (1) | -104 (4) | -56 (4) | +0 (2) | -46 (4) | +25 (1) | +66 (1) | +73 (1) |
| 54 | 11 | 113 | 33 | -130 (4) | +113 (1) | +113 (1) | -131 (4) | +0 (2) | +21 (1) | -130 (4) | +113 (1) | +113 (1) | +113 (1) |
| 55 | 4 | 18 | 10 | -104 (4) | +18 (1) | +18 (1) | -121 (4) | -121 (4) | -121 (4) | -104 (4) | +10 (1) | +18 (1) | +18 (1) |
| 56 | 8 | 44 | 17 | -53 (4) | +44 (1) | +44 (1) | -49 (4) | -49 (4) | -8 (2) | -49 (4) | +28 (1) | +44 (1) | +44 (1) |
| 57 | 23 | 35 | 39 | -93 (4) | +35 (1) | +35 (1) | -66 (4) | -25 (3) | -7 (2) | -7 (2) | +32 (1) | +35 (1) | +35 (1) |
| 58 | 21 | 154 | 39 | +24 (1) | +154 (1) | +154 (1) | -44 (4) | -16 (3) | -48 (4) | +24 (1) | +81 (1) | +150 (1) | +154 (1) |
| 59 | 42 | 46 | 46 | -121 (4) | +46 (1) | +46 (1) | -120 (4) | -110 (4) | -12 (3) | -12 (3) | +25 (1) | +46 (1) | +46 (1) |
| 60 | 34 | 98 | 42 | -13 (3) | +95 (1) | +95 (1) | -156 (4) | -45 (4) | +12 (1) | +0 (2) | +91 (1) | +98 (1) | +98 (1) |
| 61 | 56 | 85 | 30 | -32 (3) | +65 (1) | +65 (1) | -100 (4) | -59 (3) | -59 (3) | -32 (3) | +59 (1) | +59 (1) | +58 (1) |
| 62 | 28 | 80 | 30 | -28 (3) | +78 (1) | +78 (1) | -3 (2) | -27 (3) | -3 (2) | -28 (3) | +56 (1) | +80 (1) | +80 (1) |
| 63 | 39 | 32 | 42 | -24 (3) | +32 (1) | +32 (1) | -24 (3) | -24 (3) | -24 (3) | -24 (3) | +20 (1) | +32 (1) | +32 (1) |
| 64 | 52 | 110 | 37 | -8 (2) | +104 (1) | +104 (1) | -65 (4) | -21 (3) | -1 (2) | -8 (2) | +110 (1) | +110 (1) | +110 (1) |
| 65 | 0 | 15 | 5 | -85 (4) | +14 (1) | +14 (1) | -218 (4) | -85 (4) | -85 (4) | -85 (4) | +15 (1) | +11 (1) | +15 (1) |
| 66 | 40 | 101 | 30 | +0 (2) | +100 (1) | +100 (1) | -96 (4) | +0 (2) | -1 (2) | +0 (2) | +75 (1) | +101 (1) | +101 (1) |
| 67 | 96 | 144 | 65 | -139 (4) | +144 (1) | +144 (1) | -98 (3) | -139 (4) | +10 (1) | +10 (1) | +144 (1) | +144 (1) | +144 (1) |

### D. Run ids and files

- This addendum: `20261203T010403Z_a28_ttv_hollow_bracket_test` (`selfcons/` the three self-consistent runs, SCF, NSC and the added NSCL, with every network, every solved surface and one row per nonlinear solve; `bracket/` `field.json`, `test.json`, `per_hollow.parquet`, `masks.npz`; `post/` captions; `viewer/` build and browser-test records).
- Read from earlier runs: Addendum 27 (`heads/masks.npz`, the fitted AD and split surfaces), Addendum 26 (the nonlinear surface and S_c = 0.561321), Addendum 24 (the 6 m smoothed flow directions, the viewer layers), Addendum 23 (the domain), Addendum 16 (the Table 1 transcription).
- Scripts: `reports/v2/scripts/a28_common.py`, `a28_selfcons.py`, `a28_bracket.py`, `a28_figs.py`, `a28_viewer.py`, `a28_playwright_test.py`, `a28_assemble_report.py`; page code `reports/v2/viewer/a28_page.js`.
- After the final jobs the scripts were lint-fixed (import order in four files, one unused variable removed in `a28_bracket.py`) and checked to import; they were not run again after that.

### E. Slurm accounting

All jobs on `serc`, no account flag, at most 4 CPUs at once. Job 54503425 failed in the figure script (it assumed the added variant had a scored pass); the cause was fixed before 54526857 was submitted, and 54503430 was cancelled by its dependency on the failed job.

| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |
|---|---|---|---|---|---|---|---|---|
| 54490401 | a28_tests_start | COMPLETED | 00:04:19 | 01:00:00 | 2 | 0.144 | 1222788K |  |
| 54490631 | a28_py | COMPLETED | 00:08:08 | 00:30:00 | 2 | 0.271 | 7402040K | a28_selfcons --run SCF (linear, K and D held; ~12 min estimated, limit 30 min) |
| 54490634 | a28_nsc | COMPLETED | 02:12:23 | 17:45:00 | 1 | 2.206 | 14655560K | a28_selfcons --run NSC (nonlinear self-consistent; 20 it x ~2 evaluations x 10 Newton x 80 s = 8.9 h estimated, 1 CPU, limit 17:45; resumable) |
| 54490944 | a28_py | COMPLETED | 00:00:59 | 00:40:00 | 2 | 0.033 | 1539188K | a28_bracket --stage all (field bracket + first pass of the bracket test on the models that exist; ~15 min estimated, limit 40 min) |
| 54491258 | a28_chain | COMPLETED | 00:01:29 | 00:40:00 | 2 | 0.049 | 1543476K | a28_chain (bracket test + figures 1-6 + viewer build on what exists; ~5 min estimated, limit 40 min) |
| 54491396 | a28_browser | COMPLETED | 00:00:23 | 00:30:00 | 2 | 0.013 | 1248984K | a28_browser (Playwright test of the viewer, first build without NSC; ~4 min estimated, limit 30 min) |
| 54495751 | a28_nscl | COMPLETED | 06:16:54 | 1-00:00:00 | 1 | 6.282 | 14540872K | a28_selfcons --run NSCL (added variant: nonlinear self-consistent, an S_c step accepted when Newton converges whatever the clip share; iteration 1 costs ~65 min (from the NSC log), later ones unknown, up to 20 h estimated at 1 CPU, limit 24 h; resumable) |
| 54502538 | a28_chain | COMPLETED | 00:01:20 | 00:40:00 | 2 | 0.044 | 1543448K | a28_chain (interim: bracket test + figures + viewer with NSC stopped and NSCL at iteration 1, to exercise the patched code; ~5 min estimated, limit 40 min) |
| 54503425 | a28_chain | FAILED | 00:01:08 | 00:40:00 | 2 | 0.038 | 1543596K | a28_chain (final: bracket test + figures + viewer, after the added nonlinear variant 54495751 ends; ~2 min estimated, limit 40 min) |
| 54503430 | a28_browser | CANCELLED | 00:00:00 | 00:30:00 | 0 | 0.000 |  | a28_browser (cancelled by its dependency: chain 54503425 failed in figure 5 on the stopped variant) |
| 54526857 | a28_chain | COMPLETED | 00:01:36 | 00:40:00 | 2 | 0.053 | 1543260K | a28_chain (final, after the figure 5 fix: bracket test + figures + viewer; ~2 min estimated, limit 40 min) |
| 54526859 | a28_browser | COMPLETED | 00:00:33 | 00:30:00 | 2 | 0.018 | 1268904K | a28_browser (final Playwright test of the viewer; ~1 min estimated, limit 30 min) |
| 54527222 | a28_chain | COMPLETED | 00:01:34 | 00:40:00 | 2 | 0.052 | 1549172K | a28_chain (final again: adds the classes of the networks the stopped nonlinear runs found; ~2 min estimated, limit 40 min) |
| 54527223 | a28_browser | COMPLETED | 00:00:27 | 00:30:00 | 2 | 0.015 | 1277308K | a28_browser (Playwright test of the final viewer build; ~1 min estimated, limit 30 min) |

Core-hours used (sacct CPU time over every job): **9.22**, of which the two nonlinear self-consistent runs 8.49 (the directive expected 15 to 40, guard 120) and everything else 0.73.

### F. Every choice I made

Fixed in `a28_common.py` before any result was seen, unless marked.

1. **Head cell**: the cell with the largest lidar 1 m flow area within 5 m of the mapped head. It sits a median 4.5 m from the head, at the downstream edge of that disk.
2. **Head disk**: cells within 5 m of the head cell count as "the head" for the upper hollow.
3. **Reference path**: Addendum 24's flow directions on the lidar smoothed at 6 m, followed 300 m.
4. **Toe**: the last path point inside the polygon before the first exit; the first 2 m of path (5 m where the head cell itself is outside the polygon, 2 hollows) count as inside. T is zero when the path leaves within that lead. A path that re-enters the polygon within 30 m is counted (6 hollows) but the first exit stands.
5. **Upper hollow**: polygon cells whose lidar flow path reaches the head disk without leaving the polygon. **Upslope extent**: the longest such flow length.
6. **Fill width**: the length of the polygon along the line through the head perpendicular to the path direction (direction measured over 20 m), taking the piece that holds the head.
7. **Channel start of a model**: the uppermost channel cell within 5 m (lateral) of the reference path or of the upper hollow's flow line to the head; p = +u when the channel reaches more than 10 m above the head, otherwise −d.
8. **No channel within 300 m**: class 4; given p = −300 m when a median distance outside the bracket is needed for B-2.
9. **Sensitivities**: tolerance 5 and 15 m (changes both the p rule and the class limits), lateral 2.5 and 10 m, heads 1 to 64 only, AD share 0.25 and 0.75, rule 2 at ×2.
10. **AD at 2, 4, 8 m**: the fitted coarse surfaces' channel rule, read on the 1 m grid.
11. **Self-consistent loop**: at most 20 passes; settled under 0.5 % of cells changed; a cycle is a network within 0.5 % of any earlier one; the scored pass is the last if settled, the lowest-misfit pass of the last cycle if cycling, else the last pass, flagged.
12. **Nonlinear run**: each pass starts Newton from the previous surface plus a smooth (harmonic) correction that moves the new channel cells to the model's channel elevations; S_c is tried at 0.561 first and raised in steps of 2 %, at most 10 steps, when the solve is not steady (Newton converged and under 1 % of interior cells at the slope clip); guard at 120 core-hours.
13. **C\*** kept at 876.272 m² (the directive's 876.3).
14. **Figure 1 windows**: the three non-overlapping 400 m windows that hold the most heads.
15. **The added variant (made after results were seen).** After the strict nonlinear run's first solves showed Newton converging with more than 1 % of cells at the slope limit, the previous session added a second run with the same loop that accepts any Newton-converged step. It is labelled "added" everywhere and no reading is taken from it.
16. **A stopped run has no row.** A run that ends without a solved surface on its last network is not scored in the bracket test. The directive's scoring rule ("neither converged nor cycling: the last iteration, flagged") would give the added variant its pass 1, which is the one-pass reference's network cell for cell, so it is not repeated as a row.
17. **Classes of unsolved networks (made after results were seen).** The networks the stopped runs found are classified in the tables of sections 4.2 and 4.3 only, to show which way the network moved.
18. **This report was finished by a second session** that picked up the previous one's code, runs and draft; it re-checked the data hashes, the branch state and the test job's output, and looked at every final figure.
