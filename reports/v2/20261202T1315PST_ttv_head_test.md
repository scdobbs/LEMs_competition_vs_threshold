# [2026-12-02 13:15 PST] Addendum 27: Tennessee Valley, the independent channel-head test, with four checks left from Addendum 26

Directive: `reports/directives/2026-12-02T0920PST_v2_addendum_27_ttv_head_test_and_nonlinear_cleanup.md` (outline fixed by its section 8).
Branch `v2.3-tiles` (from e68fdbb, the Addendum 26 report). **No package change.** Everything is on the Addendum 23 domain at Tennessee
Valley, scored inside the M&D study polygon, with every model on the 1 m lidar. Every number is tied to the run directory
`$GROUP_HOME/lemcvt_results/20261202T172144Z_a27_ttv_head_test/` or to a Slurm job (Appendix D). Scripts
`reports/v2/scripts/a27_{common,nonlinear,scale,heads,parta,figs,viewer,playwright_test,assemble_report}.py`; figures
`reports/v2/figures/a27/`; viewer `reports/v2/viewer/a27_ttv_heads.html`. **This is the addendum's one stop.**

Plain names: "the AD model" is the co-located advection–diffusion model as fitted in Addendum 23 (K 8.58 × K₀, D 0.00091 m²/yr); "the split
model" is the model with stream power on a channel network and diffusion on the hillslopes; "the split model as fitted" is Addendum 23's fit
whose channel network was copied from the lidar (the 876 m² rule); "the self-consistent split model" is the split model whose channel
network is found on its own surface; "the nonlinear split model" is Addendum 26's run A1 (S_c 0.561); "mapped heads" are Steve's 64 picks;
"Table 1" is M&D's table of 63 field channel heads; "A·S²" is source area times the square of the local valley slope, the quantity M&D's
threshold is written in; "the M&D-style measurement" is section 3's reading of area and slope at a head on a coarse grid; "K₀" is U / k_s
from the channel profiles; "misfit" is the mean squared elevation error inside the M&D study area; "signed distance" is measured along a
hollow from the mapped head to a model's channel start, positive when the start is upslope of the head.

## 1. Summary

1. **H-1, per model.** It **fails for the AD model** at every grid spacing (1, 2, 4, 8 m: median distance 64–65 m upslope, 0.28–0.30 of hollows within 50 m, the channel starting at the divide in 55–62 of 64 hollows). It **fails for the self-consistent split model** (median 107 m downslope, 0.17 within 50 m). It **holds for the two models that are not independent tests**: the split model as fitted (26 m downslope, 0.75 within 50 m) and the one-pass nonlinear split model (26 m downslope, 0.67).
2. **H-2 fails.** The self-consistent split model's starts are farther from the mapped heads than the AD model's (107 m against 65 m), although its A·S² at the starts is closer to the picks' (2.0 × against 0.07 ×). One of the two clauses holds.
3. **H-3** holds for the split model as fitted (1.47 × the picks' median A·S²) and the one-pass nonlinear split model (1.42 ×); it fails for the AD model (0.07 ×) and the self-consistent split model (2.00 ×).
4. **The self-consistent iteration did not settle.** In 20 iterations it neither converged nor repeated an earlier network, and the network size did not drift: about 15 % of the network changes every pass. Its channel starts do not depend on the iteration read (104–112 m downslope in iterations 2–20).
5. **S-1.** The scale that best reproduces Table 1 is b* = 12 m (score 0.28), so 12 m is within 10 % of the best; the threshold there is C* = 876 m², the Addendum 21 value. With the slope read over 20 m instead of 10 m the best scale is 24 m.
6. **C-K: as the directive wrote the continuation, it has no value.** Started from the previous surface, none of the 12 evaluations converged at either S_c, down to a 1.25 % change in K. With an added start that carries the hillslopes along with the channels (my addition, Appendix E), the best K ÷ K₀ at S_c 0.561 is 0.92 (three best steady points) or 0.95 (three best solved points): **C-K holds** on that variant. At S_c 0.724 it is 1.00.**
7. **C-W holds, through the own-crest clause only.** The nonlinear split model's crest curvature is the same by the 5 m Laplacian as by the 11 m fit (0.99 ×); on its own crests it is 1.93 × its reading at the lidar's crest pixels. Its low crest reading in Addendum 26 was a matter of where its crests are, not of the window.
8. A2: for run A1 the lowest steady S_c is 0.643 (misfit 579) under the 0.5 % rule and 0.552 (549) under the 1 % rule; the 2 % rule is not reached (the chain's Newton solve fails below 0.514, at 1.4 % clipped). The two values Addendum 26 could not solve in A1 (0.665, 0.611) now converge. In runs A2 and A3 the step from 0.676 to 0.665 fails again, even at a 0.4 % step.
9. A4: against each grid's own measured D the split model's fitted D rises with spacing (0.99, 1.19, 1.56, 1.73 × at 1, 2, 4, 8 m), more than against the 1 m value; the AD model's D stays at 0.20–0.31 × the crest D.
10. Three of the planner's five expectations held and two did not (section 8). Cost: 20.5 core-hours in all (Part A 19.0, Part B 1.4) against the 30 + 30 expected.

## 2. State check and repo differences

- `v2.3-tiles` was at e68fdbb, equal to `origin/v2.3-tiles`, with no jobs queued, at the start (2026-12-02 09:20 PST).
- Tests on `serc` before any work (job 54443603): ruff and mypy clean, **293 passed**, exit 0. The node-dependent Addendum 7 test failure did not occur.
- The picks file's sha256 (ac87de3d…e702b6) is checked in code by the loader every a27 script uses.
- **Nothing in the repo contradicted the directive.** Three things in it needed a choice rather than a stop; all are in Appendix E and the two that matter are stated where they bite: the K continuation as written cannot take a step (section 3, A1), and the self-consistent iteration ended in none of the directive's three named outcomes (section 5).
- The barred layers (`md1989_fig3.gpkg`, `channels` and `channel_heads`) are used nowhere. The Addendum 24 viewer embedded them; the Addendum 27 viewer is built without them and the build asserts that the string `md1989` is absent from the page.
- No package code changed, so no regression gate was needed and none was run.

## 3. Part A: four checks from Addendum 26

### A1. K continuation at S_c 0.561 and 0.724 (reading C-K)

Observation, the continuation as written (jobs 54444136, 54444137, 54444143, 54444147). Each step starts from the previous converged surface. No step converged:

| S_c | K ÷ K₀ tried (in order) | outcome |
|---|---|---|
| 0.561 | 0.95, 0.975, 0.9875 | Newton reached the 25-iteration cap each time |
| 0.561 | 1.05, 1.025, 1.0125 | line search failed after 21 iterations; then the cap twice |
| 0.724 | 0.95, 0.975, 0.9875 | cap; line search failed in the first iteration; cap |
| 0.724 | 1.05, 1.025, 1.0125 | cap each time |

After two halvings each direction ended at K ÷ K₀ = 1.0. There is one converged point per S_c (Addendum 26's), so there is no parabola and **C-K has no value under the rule as written**.

Why it fails (interpretation, checked by the variant below). A change in K moves every channel elevation at once, by metres at the top of the network, while the start surface keeps the old hillslopes. The start then has steps at every channel bank, far steeper than S_c, and Newton does not recover from it. A step in S_c has no such effect, which is why Addendum 26's S_c chain worked and its fitted-K step did not.

Observation, the added variant (jobs 54447702, 54447704, 54447711, 54447713; **not in the directive**). The start is the previous surface plus the difference between the linear split surfaces at the new and the old K; that difference moves the channels to their new elevations and carries the hillslopes with them. Everything else is as written (5 % steps, halving twice, same solver).

| K ÷ K₀ | S_c 0.561: misfit (m²) | clipped (%) | class | S_c 0.724: misfit (m²) | clipped (%) | class |
|---|---|---|---|---|---|---|
| 0.70 | 1,813.4 | 3.58 | solved, over 1 % | – | – | – |
| 0.75 | 1,248.3 | 2.73 | solved, over 1 % | – | – | – |
| 0.80 | 885.5 | 2.10 | solved, over 1 % | – | – | – |
| 0.85 | 668.7 | 1.70 | solved, over 1 % | – | – | – |
| 0.90 | 558.3 | 1.42 | solved, over 1 % | 754.8 | 0.45 | not converged |
| 0.9375 | – | – | – | 676.7 | 0.40 | steady |
| 0.95 | **525.9** | 1.14 | solved, over 1 % | 659.8 | 0.39 | steady |
| 1.00 | 550.6 | 0.89 | steady (Addendum 26) | **629.2** | 0.35 | steady (Addendum 26) |
| 1.025 | – | – | – | 632.7 | 0.32 | steady |
| 1.05 | 617.3 | 0.69 | steady | 646.5 | 0.29 | steady |
| 1.10 | 714.7 | 0.56 | steady | 699.6 | 0.23 | steady |
| 1.15 | 834.4 | 0.50 | steady | 779.3 | 0.17 | steady |
| 1.20 | 970.0 | 0.46 | steady | 878.5 | 0.12 | steady |
| 1.25 | 1,116.8 | 0.42 | not converged (three tries) | 992.1 | 0.09 | steady |
| 1.30 | – | – | – | 1,115.9 | 0.07 | steady |
| 1.40 | – | – | – | 1,382.5 | 0.06 | steady |

(Also steady: 1.225 and 1.2375 at S_c 0.561; 1.0375 and 1.35 at S_c 0.724. At S_c 0.724 the step 1.0 → 1.05 failed twice and was reached through 1.025 and 1.0375; 0.925 failed twice, so that direction ended at 0.9375.)

- S_c 0.561: 12 of 15 new evaluations solved; the ladder reached 0.70 and 1.2375. Every evaluation below K₀ is solved by Newton but has more than 1 % of interior cells at the clip, so by Addendum 26's class it is not a steady solution.
- **Best K ÷ K₀ at S_c 0.561:** 0.916 by the parabola through the three lowest-misfit steady points (1.0, 1.05, 1.10; the minimum lies outside them, so this is an extrapolation); 0.953 through the three lowest-misfit solved points (0.90, 0.95, 1.0; bracketed, minimum 525.8 m²). Both are inside 0.8–1.25: **C-K holds on the variant.**
- **Best K ÷ K₀ at S_c 0.724:** 1.004 (points 1.0, 1.025, 1.0375; bracketed; minimum 629.0 m²).
- Largest mass-balance error of a converged evaluation: 1.4 × 10⁻¹².

Interpretation. With nonlinear hillslopes at the field D, the misfit is lowest with K within 5–8 % of the channel-profile value at both critical slopes, and it rises steeply on either side (1.7 to 1.8 × the lowest solved value by K ÷ K₀ 0.80 or 1.20 at S_c 0.561). Addendum 26's stopped fitted-K run was a problem of the start, not of the model. The gain from lowering K to 0.95 at S_c 0.561 is 25 m² of misfit (4 %), and it is bought with more cells at the clip (1.14 %). The verdict rests on an addition of mine; under the directive's wording alone C-K is not evaluated.

### A2. The lowest steady S_c

Observation (jobs 54444154, 54444162, 54444168). One chain per run from Addendum 26's converged S_c = 0.724 surface, downward in 1.7 % steps (the largest equal log step under 2 % that lands on Addendum 26's grid values).

Run A1 (U 65, D 0.0025), 24 evaluations:

| S_c | clipped (%) | misfit (m²) | Newton |
|---|---|---|---|
| 0.712 | 0.36 | 620.5 | converged |
| 0.665 (not converged in Addendum 26) | 0.44 | 591.0 | converged |
| 0.643 | 0.48 | 579.3 | converged |
| 0.632 | 0.50 | 574.2 | converged |
| 0.611 (not converged in Addendum 26) | 0.56 | 565.3 | converged |
| 0.581 | 0.75 | 555.2 | converged |
| 0.561 | 0.89 | 550.6 | converged (equal to Addendum 26's 550.6) |
| 0.552 | 0.98 | 548.9 | converged |
| 0.543 | 1.06 | 547.5 | converged |
| 0.525 | 1.23 | 545.9 | converged |
| 0.516 | 1.33 | 545.6 | converged |
| 0.514 | 1.36 | 545.6 | converged (after two halvings) |
| 0.511 | 1.39 | – | line search failed (twice) |
| 0.507 | 1.44 | – | line search failed |

Lowest steady S_c and its misfit by rule ("steady" = Newton converged and the interior clipped share below the rule):

| run | 0.5 % rule | 1 % rule | 2 % rule |
|---|---|---|---|
| A1 (U 65, D 0.0025) | 0.643, 579.3 m² (0.632 is at 0.502 %) | 0.552, 548.9 m² (0.543 is at 1.06 %) | not reached on the chain: it ends at 0.514 (1.36 %, 545.6 m²). Addendum 26's evaluation from the linear solution at 0.474 was solved at 1.80 % (549.2 m²) |
| A2 (U 65, D 0.0032) | 0.676, 574.1 m² (the chain's end, not the rule's limit) | the same | Addendum 26's 0.516 (1.29 %, 543.3 m²) |
| A3 (U 35, D 0.0025) | 0.676, 542.5 m² (the chain's end) | Addendum 26's 0.561 (0.83 %, 537.2 m²) | Addendum 26's 0.474 (1.70 %, 556.8 m²) |

- **A1's two unsolved values are solved.** 0.665 and 0.611 converge in 6 iterations from the neighbouring surface, with misfits on a smooth curve. Along the chain the clipped share rises smoothly from 0.36 % to 1.36 % and the misfit falls from 620 to 546 m², flat below 0.525.
- **A2 and A3 fail at the same place again.** From 0.676 the line search fails at 0.665, at 0.671 and at 0.673 (steps of 1.7, 0.85 and 0.42 %), after 6–9 iterations, with 0.38–0.41 % of cells at the clip. Under the halving rule both chains ended there; 0.611 was not reached. Their lower entries in the table are Addendum 26's evaluations started from the linear solution, which are isolated points and not a continuous branch.
- A1's chain also ends in a line-search failure (0.511), not at a clip limit.

Interpretation. For A1 the 1 % floor that Addendum 26 put at 0.561 is 0.552 at this step size, and the misfit there is 0.3 % lower; nothing in Addendum 26's N-1 reading changes. Which S_c is "the lowest steady" depends on the clip rule by a factor 1.16 (0.643 to 0.552), and the misfit by 5 %. In A2 and A3 a 0.4 % step in S_c fails from a converged surface whose clipped share is small and changing smoothly, so the failure is not a matter of step size or of the clip rule. I did not find its cause: it may be a fold in the solution branch near 0.67 or a weakness of the line search, and these runs do not tell the two apart (A1 passes the same S_c without trouble). **For A2 and A3 the lowest steady S_c is therefore not established below 0.676.** I did not re-measure crest curvature on any new surface: A1's 1 % floor moved by one step only.

### A3. Crest curvature by two methods and two crest sets (reading C-W)

Observation. Median crest curvature (m⁻¹, positive = convex), job 54445476:

| surface | 11 m fit at the lidar's crest pixels (1,569) | Heimsath's 5 m Laplacian at the same pixels | 11 m fit on the surface's own crests | 5 m Laplacian on its own crests | own crests that are also lidar crest pixels | model U/D |
|---|---|---|---|---|---|---|
| real landscape (lidar) | 0.01390 | 0.01330 | 0.01378 | 0.01321 | 1,567 | – |
| nonlinear split model A1 (U 65, D 0.0025, S_c 0.561) | 0.01230 | 0.01214 | 0.02380 | 0.02340 | 44 | 0.0260 |
| nonlinear split model A2 (U 65, D 0.0032, S_c 0.724) | 0.01367 | 0.01363 | 0.01946 | 0.01933 | 69 | 0.0203 |
| nonlinear split model A3 (U 35, D 0.0025, S_c 0.561) | 0.00999 | 0.00988 | 0.01336 | 0.01328 | 20 | 0.0140 |
| linear split model at the field D, U 35 (Addendum 25) | 0.01400 | 0.01400 | 0.01400 | 0.01400 | 11 | 0.0140 |

- **C-W holds** for A1: the 5 m method gives 0.99 × its 11 m reading at the lidar's crest pixels (clause not met); its own crest set gives 1.93 × (clause met, limit 1.5 ×).
- The window makes no difference on any surface (5 m ÷ 11 m between 0.96 and 1.00).
- On their own crests the three nonlinear surfaces read 0.92, 0.96 and 0.95 × their U/D, and the linear surface 1.00 ×.
- The models' own crests are almost never where the lidar's are: 44, 69, 20 and 11 of the lidar's 1,569 crest pixels.

Interpretation. The nonlinear split model's crests have close to the curvature U/D that its D demands; Addendum 26 read 0.89 × the lidar's
value only because it sampled the model at the lidar's crest pixels, most of which are not crests on the model surface. With D = 0.0025 and
U = 65 m/Myr the model's own crests are 1.7 × sharper than the lidar's (0.0238 against 0.0138). A3 (U = 35) matches the lidar's crest
curvature on its own crests (0.97 ×). This rests on one crest-finding rule applied to each surface; the crest sets differ in size and place.

### A4. Fitted D against each grid's own measured D

Observation (job 54445476; the 1 m row reproduces the Addendum 23 domain record exactly):

| grid | crest D from that grid (window) | relief D from that grid | split model's fitted D ÷ its own relief D | ÷ the 1 m relief D (Addendum 26) | AD model's fitted D ÷ its own crest D |
|---|---|---|---|---|---|
| 1 m | 0.00461 (11 m) | 0.02004 | 0.99 | 0.99 | 0.20 |
| 2 m | 0.00354 (10 m) | 0.01781 | 1.19 | 1.06 | 0.29 |
| 4 m | 0.00409 (12 m) | 0.01742 | 1.56 | 1.35 | 0.31 |
| 8 m | 0.00528 (24 m) | 0.01632 | 1.73 | 1.41 | 0.27 |

- The relief D measured on each grid falls with spacing (0.0200 to 0.0163) while the split model's fitted D rises, so normalising by each grid's own value makes the Addendum 26 trend larger, not smaller.
- The AD model's D stays between 0.20 and 0.31 × the crest D at every spacing.

Interpretation. The rise of the split model's D with grid spacing (Addendum 26, G-2) is not explained by the coarser grid measuring a
different D from its own form.

## 4. Part B: the scale that reproduces M&D's measurements (S-1)

Method. The full-site filled 1 m lidar was block-averaged to 3, 4, 6, 8, 10, 12, 16, 20 and 24 m, filled and routed (D8). At each mapped
head the head cell is the largest-area cell within one cell of the pick's cell; A is its area; S is the slope over the first step reaching
at least 10 m up its largest-area donor chain. The score is |log₁₀(median area ÷ 7,400)| + |log₁₀(interquartile ratio ÷ Table 1's 2.16)| +
|b − 1.65| / 1.65, with b from least squares of log A on log S. Job 54445574.

| block (m) | median A (m²) | 75th ÷ 25th percentile of A | b (68 % interval) | median A·S² (m²) | score | score with the slope over 20 m |
|---|---|---|---|---|---|---|
| 3 | 1,166 | 13.92 | 2.90 (2.36–3.36) | 142 | 2.37 | 2.51 |
| 4 | 1,480 | 11.85 | 2.70 | 219 | 2.07 | 2.20 |
| 6 | 2,394 | 9.85 | 3.16 | 474 | 2.07 | 2.06 |
| 8 | 3,936 | 4.67 | 2.66 | 616 | 1.22 | 1.31 |
| 10 | 5,050 | 4.09 | 2.49 | 680 | 0.96 | 1.00 |
| **12** | **6,120** | **2.96** | **1.75 (1.41–2.05)** | **876** | **0.28** | 0.44 |
| 16 | 8,064 | 3.30 | 1.99 | 1,004 | 0.43 | 0.43 |
| 20 | 8,200 | 3.12 | 1.86 | 1,001 | 0.33 | 0.33 |
| 24 | 10,368 | 2.63 | 1.78 | 1,146 | 0.31 | **0.31** |
| Table 1 | 7,400 | 2.16 | 1.65 | 1,500 | – | – |

- **S-1: b* = 12 m, score 0.28; 12 m is the best, so it is within 10 % of the best.** C* = median A·S² at the picks at 12 m = 876.3 m², the value Addendum 21 found.
- Every scale from 12 to 24 m scores between 0.28 and 0.43; below 12 m the score rises steeply (0.96 at 10 m). The choice among 12–24 m is weak: with the slope read over 20 m, 24 m is best (0.31) and 12 m scores 0.44, 1.41 × the best.
- At no scale does the median A·S² reach Table 1's 1,500 m² (0.58 × at 12 m, 0.76 × at 24 m). The picks' median slope at 12 m is 0.35 against Table 1's 0.47.
- The numba fill used for the nine grids was checked against the package's fill on the 24 m grid: filled elevations, directions and areas are identical.

Interpretation. The M&D-style measurement reproduces Table 1's area statistics and exponent at about 12 m and coarser, and not at finer
scales. It does not reproduce Table 1's A·S² at any scale, because the lidar slope at the picks is lower than M&D's Brunton slopes at their
heads. The test below therefore compares every model with the picks measured the same way, not with Table 1's absolute values. Because
C* equals the 876 m² used to build the split model's fitted network, the "split model as fitted" row below is the lidar's own channel
network read back, not a prediction.

## 5. Part B: the self-consistent split model

Method. Start from the Addendum 23 fitted split surface. Each iteration: block-average the model surface to 12 m on the full-site lattice,
find channel heads with the M&D-style rule at 876.3 m², seed each at the largest-area 1 m cell of its block, run channels downstream on the
lidar's flow directions, re-fit K and D in closed form, solve again. Stop at a network change below 0.5 % or after 20 iterations. Jobs
54445833 and 54446799 (the second is an identical rerun that also saved every iteration's network; it reproduced the first to every digit
printed).

Observation.

| iteration | heads | channel cells | share changed | K ÷ K₀ | D (m²/yr) | misfit (m²) | median signed distance of the starts (m) |
|---|---|---|---|---|---|---|---|
| 0 (start: the split model as fitted) | 137 | 20,995 | – | 0.893 | 0.0198 | 416.0 | −26 |
| 1 | 187 | 21,206 | 44.2% | 0.847 | 0.0314 | 440.1 | −59 |
| 2 | 136 | 16,562 | 34.8% | 0.878 | 0.0336 | 435.9 | −107 |
| 3 | 148 | 15,335 | 29.4% | 0.868 | 0.0353 | 431.8 | −110 |
| 4 | 126 | 15,039 | 23.2% | 0.861 | 0.0361 | 461.0 | −111 |
| 5 | 130 | 14,231 | 24.9% | 0.853 | 0.0377 | 455.7 | −111 |
| 6 | 100 | 13,647 | 19.5% | 0.863 | 0.0363 | 480.8 | −112 |
| 7 | 120 | 13,922 | 15.8% | 0.864 | 0.0371 | 495.3 | −110 |
| 8 | 140 | 14,233 | 17.1% | 0.867 | 0.0367 | 509.6 | −111 |
| 9 | 132 | 14,268 | 17.4% | 0.885 | 0.0355 | 569.3 | −104 |
| 10 | 153 | 14,504 | 17.4% | 0.881 | 0.0351 | 532.9 | −110 |
| 11 | 153 | 14,522 | 18.0% | 0.882 | 0.0351 | 537.6 | −107 |
| 12 | 159 | 14,608 | 15.9% | 0.883 | 0.0345 | 544.6 | −107 |
| 13 | 144 | 14,304 | 15.8% | 0.883 | 0.0347 | 531.5 | −107 |
| 14 | 148 | 14,616 | 17.1% | 0.885 | 0.0343 | 522.8 | −107 |
| 15 | 163 | 14,660 | 17.4% | 0.879 | 0.0345 | 522.2 | −107 |
| 16 | 142 | 14,268 | 15.4% | 0.884 | 0.0344 | 569.6 | −107 |
| 17 | 151 | 14,095 | 14.8% | 0.874 | 0.0349 | 522.2 | −107 |
| 18 | 142 | 14,206 | 14.0% | 0.875 | 0.0351 | 530.2 | −107 |
| 19 | 144 | 13,980 | 15.6% | 0.866 | 0.0361 | 484.8 | −107 |
| 20 | 134 | 13,927 | 15.4% | 0.866 | 0.0360 | 480.6 | −107 |

- **Outcome: none of converged, cycle or drift.** After 20 iterations the network still changes by 14–17 % a pass. No iteration's network is within 0.5 % of any earlier one (no cycle by the test in the code). The network size is steady at 13,600–14,700 cells from iteration 6 (0.65–0.70 × the starting 20,995), so it is not drifting to no channels or to channels everywhere.
- D rises from the fitted 0.0198 to 0.034–0.038 (1.7–1.9 ×); K stays at 0.85–0.89 × K₀; the misfit rises from 416 to 481–570 m² and does not settle.
- The channel starts along the hollows are 59 m downslope of the mapped heads after one iteration and 104–112 m downslope in every iteration from 2 to 20.

What was used, and why. The directive names three outcomes and a rule for each; this is a fourth. The code had fixed, before the result,
that a run reaching 20 iterations uses the last iteration and is flagged. Section 6 uses iteration 20 and the table above shows that any
iteration from 2 on gives the same reading. If Steve prefers to treat this as drift ("use no self-consistent result"), H-2 cannot be read
and H-1 has no self-consistent row; nothing else changes.

Interpretation (not tested here). Once the channels above a head are removed, the hollow above it is a diffusive hillslope in the model,
smoother and less steep than the real hollow; the M&D-style rule then finds the threshold farther down, the network shortens, the fitted D
rises to carry the longer hillslopes, and the hollows smooth further. The first pass (59 m) to the second (107 m) shows the step; the
bounded wander after it is the 12 m lattice moving individual heads by a block or two each pass. The misfit rising as the network becomes
the model's own says the lidar-copied network was doing part of the fitting in Addendum 23.

## 6. Part B: channel starts along the hollows, and H-1 to H-3

Method. For each mapped head the hollow axis is the 1 m D8 path through the pick on the lidar smoothed at σ = 6 m: up the largest-area
donor to the divide, and 300 m down. A model's channel start on an axis is the first cell from the divide where its channel condition holds
and keeps holding over the next 5 m. The condition is read within 5 m to the side of the axis, because the axis (smoothed surface) and the
models' channel cells (unsmoothed flow lines) do not coincide cell for cell; 5 m is the 90th percentile of the distance between the axes
and the lidar's flow lines, measured before any model was read. A·S² at a start is the M&D-style measurement on the 12 m lidar at that
spot. Jobs 54445833, 54446799.

Channel conditions: AD model, K A^m S ≥ 0.5 U on its own surface (at 2, 4, 8 m on that grid's fit and surface); split models, the channel
network; "real landscape, 12 m method" is the Addendum 24 crossing at 876 m²; "real landscape through the same rule" (added) is the lidar
passed through exactly the code path the model surfaces take.

**Signed distance (m; positive = the channel starts upslope of the mapped head).** Table 1 ideal: median |distance| 21.7 m, 0.57 within 25 m, 0.92 within 50 m.

| model | median | middle half | mean | median \|distance\| | within 25 m | within 50 m | upslope / downslope (sign test p) | starts at the divide | no channel | H-1 |
|---|---|---|---|---|---|---|---|---|---|---|
| AD model, fitted (1 m) | +65 | +48 to +101 | +73 | 65 | 0.11 | 0.28 | 64 / 0 (1 × 10⁻¹⁹) | 62 | 0 | **fails** |
| AD model at 2 m | +65 | +47 to +101 | +73 | 65 | 0.11 | 0.28 | 64 / 0 | 60 | 0 | **fails** |
| AD model at 4 m | +64 | +46 to +99 | +72 | 64 | 0.12 | 0.30 | 64 / 0 | 55 | 0 | **fails** |
| AD model at 8 m | +65 | +48 to +101 | +73 | 65 | 0.11 | 0.28 | 64 / 0 | 60 | 0 | **fails** |
| split model, self-consistent (primary) | −107 | −144 to −65 | −110 | 107 | 0.06 | 0.17 | 1 / 62 (1 × 10⁻¹⁷) | 0 | 1 | **fails** |
| split model as fitted (reference) | −26 | −43 to −6 | −32 | 26 | 0.44 | 0.75 | 7 / 56 (1 × 10⁻¹⁰) | 0 | 0 | holds |
| nonlinear split model, one pass | −26 | −65 to −4 | −38 | 27 | 0.44 | 0.67 | 9 / 54 (6 × 10⁻⁹) | 0 | 0 | holds |
| real landscape, 12 m method (reference) | −36 | −66 to −17 | −41 | 38 | 0.31 | 0.56 | 8 / 55 (1 × 10⁻⁹) | 1 | 0 | fails |
| real landscape through the same rule (reference, added) | −26 | −52 to −7 | −35 | 27 | 0.41 | 0.72 | 7 / 56 (1 × 10⁻¹⁰) | 0 | 0 | holds |

**A·S² the M&D-style measurement gives at each start (m²).** At the mapped heads: median 876 (middle half 595–1,219), 0.77 in M&D's 500–4,000 m² range. Table 1: median 1,500.

| model | median | middle half | ÷ the picks' median | KS distance to the picks (p) | share in 500–4,000 m² | H-3 (0.67–1.5 ×) |
|---|---|---|---|---|---|---|
| AD model, fitted (1 m) | 61 | 15–150 | 0.07 | 0.80 (2 × 10⁻²⁰) | 0.05 | **fails** |
| AD model at 2 / 4 / 8 m | 62 / 67 / 60 | – | 0.07 / 0.08 / 0.07 | 0.80 / 0.78 / 0.80 | 0.05 each | **fails** |
| split model, self-consistent | 1,756 | 1,164–3,760 | 2.00 | 0.50 (1 × 10⁻⁷) | 0.64 | **fails** |
| split model as fitted (reference) | 1,287 | 891–2,118 | 1.47 | 0.39 (1 × 10⁻⁴) | 0.91 | holds |
| nonlinear split model, one pass | 1,247 | 863–2,337 | 1.42 | 0.34 (9 × 10⁻⁴) | 0.80 | holds |
| real landscape, 12 m method (reference) | 1,430 | 965–2,442 | 1.63 | 0.39 (1 × 10⁻⁴) | 0.83 | fails |
| real landscape through the same rule (reference, added) | 1,287 | 1,034–2,227 | 1.47 | 0.44 (7 × 10⁻⁶) | 0.91 | holds |

**Source-basin length (m; divide to channel start along the axis).** Table 1: median 120 (middle half 100–160). At the mapped heads: median 65 (48–101).

| model | median | middle half |
|---|---|---|
| AD model (1, 2, 4, 8 m) | 0 | 0 to 0 (0 to 7 at 4 m with the 0.75 share) |
| split model, self-consistent | 184 | 114–240 |
| split model as fitted (reference) | 103 | 68–131 |
| nonlinear split model, one pass | 103 | 66–153 |
| real landscape, 12 m method (reference) | 113 | 78–144 |
| real landscape through the same rule (reference, added) | 107 | 71–132 |

**Readings.**

- **H-1** (median |distance| ≤ 33 m, at least 0.6 within 50 m, fewer than 10 hollows at the divide or without a channel): fails for the AD model at all four spacings on all three clauses; fails for the self-consistent split model on the first two; holds for the split model as fitted and the one-pass nonlinear split model.
- **H-2** (self-consistent split closer than the AD model in distance, and closer to the picks in A·S² on a log scale): **fails.** Distance clause not met (107 m against 65 m); A·S² clause met (|log₁₀ ratio| 0.30 against 1.16).
- **H-3**: in the table above.

**Sensitivities** (same jobs).

- AD condition at 0.25 U and 0.75 U instead of 0.5 U: the 1 m AD model still starts at the divide in 62 of 64 hollows at both. The condition holds on 70 % of all domain cells at 0.5 U. At 0.75 U the 4 m grid starts at the divide in 37 hollows, with the median distance still +58 m.
- Lateral tolerance 2.5 m and 10 m instead of 5 m: the AD rows do not move. The self-consistent split model reads −115 m and −99 m. The reference rows move more: the split model as fitted reads −39 m at 2.5 m (H-1 then fails on the median, 39 m) and −12 m at 10 m; the one-pass nonlinear model −46 m (fails) and −12 m.
- Self-consistent iteration read: section 5.

Observation, in words. The AD model's channel condition is met nearly everywhere, so along a hollow it is met from the divide; its "+65 m"
is simply the length of hollow above the mapped heads, and it would be the same number for any set of heads. Coarser grids do not move it
down the hollow. The self-consistent split model starts its channels about 80 m farther down the hollows than the lidar read through the
same rule (−107 against −26 m). The lidar read through the rule is itself 26 m downslope of the mapped heads, the bias Addendum 24 found
(27–36 m).

Interpretation. Neither model, tested independently, puts its channel starts at the mapped heads: the AD model has no channel head in the
sense of the test at all (stream-power incision at half the uplift rate everywhere), and the split model, left to find its own network,
retreats down the hollows. The two rows that pass H-1 pass because their channel network is the lidar's (the split model as fitted) or is
found on a surface that was solved with the lidar's network held (the nonlinear model, one pass): they show that the rule recovers a
network it was given, to within the rule's own 26 m bias. The one-pass nonlinear result is therefore not evidence that the nonlinear model
would hold its heads under iteration; the linear split model also read −59 m after one pass and −107 m after two.

## 7. The viewer

`reports/v2/viewer/a27_ttv_heads.html`, 11.83 MB, self-contained (no network request in the test). It is the Addendum 24 viewer with the
hollow axes and each model's channel starts added as layers (AD model and self-consistent split model on at the start, the others one tick
away), and each model's signed distance and A·S² in the panel for a clicked head. The Addendum 24 layers are still there, off at the start.
The M&D auto-traced channel and head layers are not in the page. The built-in check passes ("matches Addendum 23 (86 / 18 / 68)"). The
Playwright test in headless Chromium 120 (job 54447622) passes at 1400 × 900 and 400 × 800: 64 axes, nine model layers, the panel rows
present, no console errors or warnings. I looked at the six screenshots (`figures/a27/a27_viewer_*.png`): the map, axes, markers and panel
draw correctly; in the narrow view the controls stack above the map as in Addendum 24.

## 8. The planner's expectations

| expectation | held? | what was found |
|---|---|---|
| b* between 8 and 16 m | **held** | 12 m (but 24 m with the 20 m slope) |
| the AD model starts its channels upslope, near the divides, with A·S² well below the picks' | **held** | at the divide in 62 of 64 hollows; A·S² 0.07 × |
| the AD starts move downslope at coarser spacing | **did not hold** | 60, 55, 60 of 64 still at the divide at 2, 4, 8 m; median +64 to +65 m |
| the self-consistent split model converges or settles into a short cycle, within tens of metres of the heads with a small downslope bias, its A·S² overlapping the picks' | **did not hold** | no convergence and no cycle in 20 iterations; 107 m downslope; A·S² 2.0 × the picks' (0.64 in the M&D range against the picks' 0.77) |
| H-2 holds | **did not hold** | the distance clause fails |

The planner gave no expectation for Part A. For the record: C-K holds only on the added variant; C-W holds through the own-crest clause; the A2 reruns converge in A1 and not in A2 or A3. Cost against expectation: Part A 19.0 core-hours (30 expected), Part B 1.4 (30 expected), start-of-work tests 0.1.

## 9. Evidence and weakness

Observation is in the tables above; this section says how much weight each can bear.

1. **The AD result is strong as a statement about the condition, weak as a test of position.** With K at 8.58 × K₀ the condition K A^m S ≥ 0.5 U is met on 70 % of cells; nothing between 0.25 and 0.75 U changes that. The signed distance for the AD model carries no information beyond "at the divide".
2. **The self-consistent result is robust to the iteration read and to the tolerance (−99 to −115 m), but the iteration did not settle**, and which of the directive's outcomes it is called is my choice (section 5). It was run once, from one start, at one scale and threshold, with a closed-form re-fit of K and D every pass. Whether it would behave the same with K and D held at the fitted values was not tried.
3. **The scale is weakly chosen.** 12 m wins under the 10 m slope by a small margin over 20 and 24 m and loses under the 20 m slope. C* would be 1,146 m² at 24 m. The head test was run at 12 m only.
4. **The measurement does not reproduce Table 1's A·S²** (876 against 1,500 m² at the picks). All comparisons are with the picks measured the same way. The KS p-values are descriptive (the same 64 hollows in every row).
5. **The mapped heads sit higher in their hollows than Table 1's heads by this axis measure** (65 m of hollow above them against Table 1's 120 m), although their areas match (6,120 against 7,400 m²). Either the axes stop short of the true divide (they follow the largest-area donor on a smoothed surface, which ends where no cell drains in, and they run in straight D8 segments above the heads, figure 7), or the picks are higher than M&D's heads, or M&D's "length" was measured differently. This was not resolved and it affects every source-basin-length comparison with Table 1; comparisons with the picks' own length are unaffected.
6. **H-1 for the reference rows depends on the lateral tolerance** (holds at 5 and 10 m, fails at 2.5 m). The tolerance was fixed from the axes before any model was read.
7. **The rule has its own bias.** The lidar through the same rule starts 26 m downslope of the mapped heads; a model cannot do better than that under this rule, and the Table 1 ideal (21.7 m) is not attainable with it.
8. **Part A.** C-K's verdict rests on a start that is not in the directive; as written the continuation gives nothing. At S_c 0.561 every solved point below K₀ is over the 1 % clip, so the best K is either extrapolated from steady points (0.92) or read from points that are not steady by Addendum 26's class (0.95); both lie in the range, and D and S_c were not re-fitted along with K. The A2 failure in runs A2 and A3 is unexplained. C-W holds on one clause of two, and the own-crest sets are small (the models' crests are elsewhere).

## 10. Decisions needed

1. **How to read the self-consistent split model.** As run it fails H-1 and H-2. Options: accept that; treat the non-settling as drift (no self-consistent result); or ask for a variant (K and D held at the fitted values; a damped update; a finer head rule than the 12 m lattice).
2. **Whether the AD model's channel condition should be something else.** K A^m S ≥ a share of U cannot locate a head when K is 8.6 × K₀. An alternative needs to be named before it is run (for example the point where incision exceeds the diffusive term, the model's own competition).
3. **The scale.** Keep 12 m (the rule as written), or repeat the head test at 24 m with C* 1,146 m² as a sensitivity.
4. **The source-basin length mismatch** between the mapped heads (65 m) and Table 1 (120 m): whether to check the axes against the divide by hand on a few hollows.
5. **Whether to accept the carried start for C-K** (K ÷ K₀ 0.92–0.95 at S_c 0.561, 1.00 at 0.724), and whether the unexplained failure near S_c 0.67 in runs A2 and A3 is worth a diagnosis (a pseudo-arclength step or a damped Newton would tell a fold from a solver weakness; neither was run).
6. Nothing is merged or tagged. No package change is pending.

## 11. Appendices

### Appendix A. Rules and verdicts

| rule | statement | value | verdict |
|---|---|---|---|
| C-K | best K ÷ K₀ at S_c 0.561 within 0.8–1.25 | as written: none (0 of 12 evaluations converged); carried start (added): 0.92 (steady points), 0.95 (solved points) | not evaluated as written; holds on the added variant |
| C-W | A1 crest curvature by the 5 m method or on its own crests ≥ 1.5 × its 11 m reading at the lidar's crest pixels | 0.99 × / 1.93 × | holds (own-crest clause) |
| S-1 | report b*, its score, and whether 12 m is within 10 % of the best | b* 12 m, 0.278, yes (ratio 1.00); with the 20 m slope b* 24 m, 12 m at 1.41 × | reported |
| H-1 AD (1 m) | median \|distance\| ≤ 33 m; ≥ 0.6 within 50 m; < 10 hollows at the divide or with no channel | 65 m; 0.28; 62 | fails |
| H-1 AD 2 / 4 / 8 m | same | 65 / 64 / 65 m; 0.28 / 0.30 / 0.28; 60 / 55 / 60 | fails |
| H-1 SC | same | 107 m; 0.17; 1 | fails |
| H-1 PF_C (reference) | same | 26 m; 0.75; 0 | holds |
| H-1 NL1 | same | 27 m; 0.67; 0 | holds |
| H-1 obs12 (reference) | same | 38 m; 0.56; 1 | fails |
| H-1 obs_rule (reference, added) | same | 27 m; 0.72; 0 | holds |
| H-2 | SC median \|distance\| < AD's and SC A·S² median closer to the picks' on a log scale | 107 vs 65 m; 0.30 vs 1.16 | fails |
| H-3 | median A·S² at the starts within 0.67–1.5 × the picks' | AD 0.07; SC 2.00; PF_C 1.47; NL1 1.42; obs12 1.63; obs_rule 1.47 | holds for PF_C, NL1, obs_rule |

Codes: AD = AD model fitted at 1 m; AD_dx2/4/8 = AD model fitted at 2, 4, 8 m; SC = self-consistent split model; PF_C = split model as
fitted (876 m² network); NL1 = nonlinear split model (Addendum 26 A1), one pass; obs12 = real landscape, Addendum 24 crossing at 876 m²;
obs_rule = the lidar through the same rule as the model surfaces.

### Appendix B. Per-pick table

Signed distance in metres (positive = upslope of the mapped head; ᵈ = the channel starts at the divide; "none" = no channel on the axis),
then the A·S² the M&D-style measurement gives at each start.

| pick | axis length above the pick (m) | A·S² at the pick (m²) | AD: signed (m) | AD_dx2: signed (m) | AD_dx4: signed (m) | AD_dx8: signed (m) | SC: signed (m) | PF_C: signed (m) | NL1: signed (m) | obs12: signed (m) | obs_rule: signed (m) | AD: A·S² (m²) | AD_dx2: A·S² (m²) | AD_dx4: A·S² (m²) | AD_dx8: A·S² (m²) | SC: A·S² (m²) | PF_C: A·S² (m²) | NL1: A·S² (m²) | obs12: A·S² (m²) | obs_rule: A·S² (m²) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 109 | 1,035 | +109ᵈ | +109ᵈ | +109ᵈ | +109ᵈ | -190 | -14 | +4 | -12 | -14 | 3 | 3 | 3 | 3 | 632 | 871 | 1,035 | 871 | 871 |
| 2 | 33 | 1,249 | +33ᵈ | +33ᵈ | +33ᵈ | +33ᵈ | -33 | -3 | -3 | +24 | -3 | 359 | 359 | 359 | 359 | 1,100 | 1,249 | 1,249 | 359 | 1,249 |
| 3 | 18 | 1,209 | +18ᵈ | +18ᵈ | +18ᵈ | +18ᵈ | -270 | -10 | -10 | -84 | -10 | 25 | 25 | 25 | 25 | 0 | 1,189 | 1,189 | 2,528 | 1,189 |
| 4 | 57 | 135 | +57ᵈ | +57ᵈ | +57ᵈ | +57ᵈ | -245 | -88 | -88 | -87 | -88 | 14 | 14 | 14 | 14 | 16,723 | 2,360 | 2,360 | 2,360 | 2,360 |
| 5 | 72 | 635 | +72ᵈ | +72ᵈ | +72ᵈ | +72ᵈ | -78 | -33 | -78 | -46 | -33 | 156 | 156 | 156 | 156 | 2,360 | 1,428 | 2,360 | 1,509 | 1,428 |
| 6 | 127 | 1,506 | +127ᵈ | +127ᵈ | +127ᵈ | +127ᵈ | -119 | +18 | +35 | +17 | +1 | 3 | 3 | 3 | 3 | 4,432 | 938 | 794 | 1,159 | 1,159 |
| 7 | 106 | 534 | +106ᵈ | +106ᵈ | +106ᵈ | +106ᵈ | -136 | -26 | -136 | -29 | -26 | 35 | 35 | 35 | 35 | 869 | 537 | 869 | 537 | 537 |
| 8 | 145 | 694 | +145ᵈ | +145ᵈ | +145ᵈ | +145ᵈ | -147 | -31 | -11 | -58 | -50 | 171 | 171 | 171 | 171 | 5,957 | 2,086 | 694 | 1,055 | 1,055 |
| 9 | 62 | 1,435 | +62ᵈ | +62ᵈ | +62ᵈ | +62ᵈ | -26 | -26 | -26 | -24 | -26 | 148 | 148 | 148 | 148 | 9,504 | 9,504 | 9,504 | 9,504 | 9,504 |
| 10 | 54 | 1,274 | +54ᵈ | +54ᵈ | +54ᵈ | +54ᵈ | -14 | -6 | -6 | -17 | -6 | 74 | 74 | 74 | 74 | 1,274 | 1,274 | 1,274 | 2,104 | 1,274 |
| 11 | 100 | 979 | +100ᵈ | +100ᵈ | +100ᵈ | +100ᵈ | -141 | -17 | -17 | -17 | -17 | 16 | 16 | 16 | 16 | 9,252 | 2,027 | 2,027 | 2,027 | 2,027 |
| 12 | 56 | 1,137 | +56ᵈ | +56ᵈ | +56ᵈ | +56ᵈ | -136 | -43 | -43 | -60 | -43 | 108 | 108 | 108 | 108 | 9,252 | 2,282 | 2,282 | 5,297 | 2,282 |
| 13 | 79 | 813 | +79ᵈ | +79ᵈ | +79ᵈ | +72 | -52 | -41 | -36 | -29 | -41 | 3 | 3 | 3 | 8 | 2,634 | 2,426 | 2,426 | 2,255 | 2,426 |
| 14 | 166 | 260 | +166ᵈ | +166ᵈ | +166ᵈ | +166ᵈ | -111 | -89 | -3 | -53 | -89 | 1 | 1 | 1 | 1 | 2,850 | 3,738 | 260 | 1,412 | 3,738 |
| 15 | 123 | 1,617 | +123ᵈ | +123ᵈ | +120 | +123ᵈ | -274 | +16 | +16 | +147ᵈ | +16 | 62 | 62 | 62 | 62 | 2,711 | 2,330 | 2,330 | 62 | 2,330 |
| 16 | 112 | 1,093 | +112ᵈ | +112ᵈ | +112ᵈ | +112ᵈ | none | -64 | -111 | -68 | -64 | 44 | 44 | 44 | 44 | – | 4,026 | 6,372 | 4,026 | 4,026 |
| 17 | 72 | 1,593 | +72ᵈ | +72ᵈ | +72ᵈ | +68 | +1 | +1 | +1 | +36 | +1 | 93 | 93 | 93 | 31 | 1,593 | 1,593 | 1,593 | 56 | 1,593 |
| 18 | 30 | 1,450 | +30ᵈ | +30ᵈ | +30ᵈ | +30ᵈ | -72 | -7 | -7 | -24 | -7 | 406 | 406 | 406 | 406 | 2,552 | 1,450 | 1,450 | 2,068 | 1,450 |
| 19 | 62 | 3,269 | +62ᵈ | +62ᵈ | +62ᵈ | +62ᵈ | -18 | -1 | -1 | +12 | -1 | 184 | 184 | 184 | 184 | 3,705 | 3,269 | 3,269 | 1,760 | 3,269 |
| 20 | 89 | 480 | +89ᵈ | +89ᵈ | +87 | +89ᵈ | -104 | -38 | -23 | -77 | -38 | 3 | 3 | 4 | 3 | 6,259 | 743 | 1,175 | 2,775 | 743 |
| 21 | 65 | 2,409 | +65ᵈ | +65ᵈ | +57 | +65ᵈ | -131 | -3 | +1 | +24 | -3 | 34 | 34 | 117 | 34 | 8,297 | 2,409 | 2,409 | 324 | 2,409 |
| 22 | 46 | 1,110 | +46ᵈ | +46ᵈ | +46ᵈ | +46ᵈ | -133 | -26 | -85 | -48 | -26 | 97 | 97 | 97 | 97 | 7,021 | 1,286 | 5,050 | 3,876 | 1,286 |
| 23 | 59 | 1,757 | +59ᵈ | +59ᵈ | +59ᵈ | +59ᵈ | -99 | +19 | -99 | -12 | +19 | 1,009 | 1,009 | 1,009 | 1,009 | 8,659 | 1,520 | 8,659 | 1,448 | 1,520 |
| 24 | 18 | 1,292 | +18ᵈ | +18ᵈ | +18ᵈ | +18ᵈ | -64 | -42 | -64 | -70 | -42 | 630 | 630 | 630 | 630 | 8,343 | 1,710 | 8,343 | 5,461 | 1,710 |
| 25 | 6 | 724 | +6ᵈ | +6ᵈ | +6ᵈ | +6ᵈ | -84 | -29 | -29 | -34 | -29 | 320 | 320 | 320 | 320 | 3,815 | 1,293 | 1,293 | 1,293 | 1,293 |
| 26 | 60 | 688 | +60ᵈ | +60ᵈ | +60ᵈ | +60ᵈ | -112 | -112 | -112 | -118 | -112 | 60 | 60 | 60 | 60 | 1,168 | 1,168 | 1,168 | 3,583 | 1,168 |
| 27 | 27 | 597 | +27ᵈ | +27ᵈ | +27ᵈ | +27ᵈ | -183 | -40 | -40 | -51 | -40 | 321 | 321 | 321 | 321 | 7,463 | 2,422 | 2,422 | 2,422 | 2,422 |
| 28 | 53 | 4,462 | +53ᵈ | +53ᵈ | +53ᵈ | +53ᵈ | -25 | -25 | -25 | -60 | -25 | 147 | 147 | 147 | 147 | 2,422 | 2,422 | 2,422 | 9,339 | 2,422 |
| 29 | 85 | 802 | +85ᵈ | +85ᵈ | +74 | +85ᵈ | -278 | -37 | -201 | -36 | -37 | 16 | 16 | 16 | 16 | 1,421 | 1,288 | 1,654 | 1,288 | 1,288 |
| 30 | 57 | 217 | +57ᵈ | +57ᵈ | +57ᵈ | +57ᵈ | -212 | -69 | -136 | -24 | -69 | 17 | 17 | 17 | 17 | 1,421 | 1,329 | 1,654 | 702 | 1,329 |
| 31 | 25 | 1,608 | +25ᵈ | +25ᵈ | +25ᵈ | +25ᵈ | -170 | -22 | -22 | -63 | -22 | 209 | 209 | 209 | 209 | 1,421 | 3,077 | 3,077 | 2,678 | 3,077 |
| 32 | 92 | 1,110 | +82 | +81 | +78 | +92ᵈ | -65 | -26 | -81 | -58 | -26 | 103 | 103 | 103 | 8 | 1,194 | 1,140 | 1,276 | 1,194 | 1,140 |
| 33 | 49 | 307 | +49ᵈ | +49ᵈ | +49ᵈ | +49ᵈ | -45 | -45 | -25 | -89 | -45 | 33 | 33 | 33 | 33 | 1,276 | 1,276 | 1,082 | 2,023 | 1,276 |
| 34 | 105 | 919 | +105ᵈ | +105ᵈ | +105ᵈ | +105ᵈ | -163 | -13 | -108 | -17 | -13 | 34 | 34 | 34 | 34 | 128 | 948 | 1,225 | 948 | 948 |
| 35 | 92 | 1,118 | +92ᵈ | +92ᵈ | +92ᵈ | +92ᵈ | -203 | -3 | -6 | -17 | -3 | 2 | 2 | 2 | 2 | 265 | 1,118 | 1,118 | 1,715 | 1,118 |
| 36 | 116 | 1,083 | +116ᵈ | +116ᵈ | +116ᵈ | +116ᵈ | -168 | -16 | +17 | -17 | -16 | 63 | 63 | 63 | 63 | 1,159 | 877 | 932 | 877 | 877 |
| 37 | 19 | 689 | +19ᵈ | +19ᵈ | +19ᵈ | +19ᵈ | -139 | -139 | -97 | -213 | -139 | 199 | 199 | 199 | 199 | 28 | 28 | 13 | 1,159 | 28 |
| 38 | 49 | 588 | +49ᵈ | +47 | +44 | +49ᵈ | -102 | -96 | -55 | -119 | -96 | 7 | 7 | 16 | 7 | 970 | 970 | 798 | 1,116 | 970 |
| 39 | 93 | 937 | +93ᵈ | +93ᵈ | +93ᵈ | +93ᵈ | -127 | -14 | -79 | -106 | -14 | 7 | 7 | 7 | 7 | 987 | 700 | 1,144 | 970 | 700 |
| 40 | 38 | 1,042 | +38ᵈ | +38ᵈ | +23 | +38ᵈ | -83 | -1 | -1 | +0 | -1 | 63 | 63 | 233 | 63 | 1,659 | 1,209 | 1,209 | 1,042 | 1,209 |
| 41 | 25 | 2,143 | +25ᵈ | +25ᵈ | +25ᵈ | +25ᵈ | -92 | -18 | -18 | -29 | -18 | 34 | 34 | 34 | 34 | 1,659 | 2,215 | 2,215 | 2,904 | 2,215 |
| 42 | 35 | 159 | +35ᵈ | +35ᵈ | +35ᵈ | +35ᵈ | -149 | -4 | -4 | -36 | -4 | 29 | 29 | 29 | 29 | 10,310 | 767 | 767 | 1,689 | 767 |
| 43 | 55 | 132 | +55ᵈ | +55ᵈ | +55ᵈ | +55ᵈ | -155 | -54 | -85 | -51 | -54 | 11 | 11 | 11 | 11 | 3,066 | 862 | 1,529 | 862 | 862 |
| 44 | 96 | 894 | +96ᵈ | +96ᵈ | +96ᵈ | +96ᵈ | -148 | +0 | +0 | -17 | +0 | 13 | 13 | 13 | 13 | 38 | 894 | 894 | 1,532 | 894 |
| 45 | 143 | 846 | +143ᵈ | +143ᵈ | +143ᵈ | +143ᵈ | -83 | +22 | -9 | +29 | +22 | 12 | 12 | 12 | 12 | 3,189 | 419 | 846 | 705 | 419 |
| 46 | 88 | 460 | +88ᵈ | +88ᵈ | +88ᵈ | +88ᵈ | -110 | -110 | -65 | -123 | -110 | 23 | 23 | 23 | 23 | 2,262 | 2,262 | 433 | 2,501 | 2,262 |
| 47 | 13 | 1,060 | +13ᵈ | +13ᵈ | +13ᵈ | +13ᵈ | -60 | -60 | -60 | -65 | -60 | 753 | 753 | 753 | 753 | 10,630 | 10,630 | 10,630 | 10,630 | 10,630 |
| 48 | 89 | 1,262 | +89ᵈ | +89ᵈ | +89ᵈ | +89ᵈ | -112 | +4 | +50 | +17 | +4 | 8 | 8 | 8 | 8 | 1,763 | 1,680 | 335 | 1,025 | 1,680 |
| 49 | 114 | 389 | +108 | +104 | +98 | +102 | -58 | -58 | -58 | -75 | -58 | 15 | 15 | 60 | 60 | 0 | 0 | 0 | 1,596 | 0 |
| 50 | 144 | 859 | +144ᵈ | +144ᵈ | +144ᵈ | +144ᵈ | -94 | -40 | -40 | -84 | -40 | 73 | 73 | 73 | 73 | 2,756 | 882 | 882 | 2,756 | 882 |
| 51 | 55 | 256 | +55ᵈ | +55ᵈ | +55ᵈ | +55ᵈ | -37 | -37 | -37 | -46 | -37 | 101 | 101 | 101 | 101 | 1,310 | 1,310 | 1,310 | 1,310 | 1,310 |
| 52 | 129 | 713 | +129ᵈ | +129ᵈ | +129ᵈ | +129ᵈ | -66 | +69 | -42 | -17 | +69 | 106 | 106 | 106 | 106 | 2,510 | 827 | 2,776 | 432 | 827 |
| 53 | 113 | 728 | +113ᵈ | +113ᵈ | +113ᵈ | +113ᵈ | -107 | -51 | -27 | -77 | -51 | 97 | 97 | 97 | 97 | 1,494 | 1,360 | 777 | 1,765 | 1,360 |
| 54 | 63 | 627 | +63ᵈ | +63ᵈ | +63ᵈ | +63ᵈ | -136 | -136 | +28 | -53 | -136 | 325 | 325 | 325 | 325 | 1,756 | 1,756 | 474 | 787 | 1,756 |
| 55 | 64 | 398 | +64ᵈ | +64ᵈ | +64ᵈ | +64ᵈ | -126 | -109 | -126 | -70 | -109 | 160 | 160 | 160 | 160 | 1,993 | 1,551 | 1,993 | 637 | 1,551 |
| 56 | 18 | 291 | +18ᵈ | +18ᵈ | +18ᵈ | +18ᵈ | -55 | -55 | -13 | -51 | -58 | 414 | 414 | 414 | 414 | 1,228 | 1,228 | 164 | 1,228 | 1,228 |
| 57 | 28 | 353 | +28ᵈ | +28ᵈ | +28ᵈ | +28ᵈ | -70 | -10 | -10 | -17 | -96 | 290 | 290 | 290 | 290 | 1,013 | 503 | 503 | 503 | 1,228 |
| 58 | 65 | 1,055 | +65ᵈ | +65ᵈ | +65ᵈ | +65ᵈ | -46 | -6 | -48 | -34 | -6 | 70 | 70 | 70 | 70 | 1,245 | 1,055 | 1,245 | 1,087 | 1,055 |
| 59 | 38 | 1,276 | +38ᵈ | +38ᵈ | +38ᵈ | +38ᵈ | -122 | -18 | -18 | -126 | -123 | 131 | 131 | 131 | 131 | 1,245 | 783 | 783 | 1,245 | 1,245 |
| 60 | 105 | 808 | +105ᵈ | +105ᵈ | +105ᵈ | +105ᵈ | -159 | -3 | +10 | -12 | -16 | 1 | 1 | 1 | 1 | 377 | 808 | 1,036 | 2,412 | 2,412 |
| 61 | 65 | 647 | +65ᵈ | +51 | +48 | +54 | -104 | -36 | -63 | -29 | -36 | 22 | 87 | 87 | 87 | 377 | 1,269 | 1,811 | 1,269 | 1,269 |
| 62 | 98 | 750 | +98ᵈ | +98ᵈ | +98ᵈ | +98ᵈ | -3 | -33 | -3 | -34 | -33 | 31 | 31 | 31 | 31 | 750 | 811 | 750 | 811 | 811 |
| 63 | 150 | 288 | +150ᵈ | +150ᵈ | +150ᵈ | +150ᵈ | -26 | -26 | -26 | -41 | -26 | 28 | 28 | 28 | 28 | 3,908 | 3,908 | 3,908 | 2,651 | 3,908 |
| 64 | 73 | 1,092 | +73ᵈ | +73ᵈ | +73ᵈ | +73ᵈ | -70 | -13 | -2 | -36 | -13 | 13 | 13 | 13 | 13 | 3,137 | 1,380 | 1,092 | 3,348 | 1,380 |

### Appendix C. Figures

I rendered and looked at every figure. Fixed after looking: two overlapping panel titles in figure 1; a legend covering points in figure
2; fractional iteration ticks and a caption slip in figure 3, which also gained the per-iteration distance panel; the legend crowding the
caption in figure 7; in figure 8 a legend covering a bar and a model's U/D line, and another lying on the agreement line. The figures as committed have no overlapping text that I can see.

- **Figure 1. Which grid scale reproduces M&D's own head measurements?** `figures/a27/fig1_scale.png` (0.27 MB)
  - How to read: Each panel is plotted against the block size to which the 1 m lidar is averaged before routing. Left: the score of the directive's scale rule, the sum of three misfits to M&D Table 1 (median area, spread of area, area–slope exponent); lower is better. The four panels to the right are the items themselves, measured at Steve's 64 mapped heads with the M&D-style measurement (black, slope over 10 m; grey dashed, slope over 20 m), with M&D's own value as the orange line; item 4 is reported but is not part of the score. Bars on the exponent are the 68 % bootstrap interval over picks. The dotted blue line marks the chosen scale. All axes linear.
  - What it shows: The chosen scale is 12 m (score 0.28); 12 m scores 0.28 (within 10 % of the best). M&D Table 1: median area 7,400 m², spread 2.16, exponent 1.65, median area × slope² 1,500 m². By scale: 3 m: score 2.37 (area 1,166 m², spread 13.92, b 2.90, area × slope² 142 m²); 4 m: score 2.07 (area 1,480 m², spread 11.85, b 2.70, area × slope² 219 m²); 6 m: score 2.07 (area 2,394 m², spread 9.85, b 3.16, area × slope² 474 m²); 8 m: score 1.22 (area 3,936 m², spread 4.67, b 2.66, area × slope² 616 m²); 10 m: score 0.96 (area 5,050 m², spread 4.09, b 2.49, area × slope² 680 m²); 12 m: score 0.28 (area 6,120 m², spread 2.96, b 1.75, area × slope² 876 m²); 16 m: score 0.43 (area 8,064 m², spread 3.30, b 1.99, area × slope² 1,004 m²); 20 m: score 0.33 (area 8,200 m², spread 3.12, b 1.86, area × slope² 1,001 m²); 24 m: score 0.31 (area 10,368 m², spread 2.63, b 1.78, area × slope² 1,146 m²). With the 20 m slope the chosen scale is 24 m.
- **Figure 2. Do the mapped heads follow M&D's area–slope relation at the chosen scale?** `figures/a27/fig2_area_slope.png` (0.18 MB)
  - How to read: Each point is one channel head: its source area against the slope of the valley just above it, both on log axes. Open black circles are M&D's 63 field measurements (Table 1); orange triangles are Steve's 64 mapped heads measured on the 12 m grid with the M&D-style measurement (the largest-area cell within one cell of the pick; slope over the first 10 m of the path above it). The black line has the slope of M&D's equation 10; the dashed orange line is the least-squares fit to the picks.
  - What it shows: The picks' exponent is 1.75 (68 % 1.41 to 2.05) against M&D's 1.65; their median area is 6,120 m² against 7,400 and their median slope 0.35 against 0.47; 0 of the 64 picks have no positive slope on this grid and are not drawn. This is a calibration of our measurement to theirs, not an identity: the picks are not M&D's 63 heads and a lidar slope is not a Brunton reading.
- **Figure 3. Does the split model's own channel network settle?** `figures/a27/fig3_selfconsistent.png` (0.34 MB)
  - How to read: Each panel follows the self-consistent split model from one iteration to the next. An iteration takes the model's own surface, finds channel heads on it with the M&D-style rule at the chosen scale and threshold, runs channels downstream of them, re-fits K and D and solves again. Left: the size of the channel mask; middle: the misfit inside the M&D study area (lower is better); right: the fitted K over the measured K₀ (1 = the channel-profile value); far right: where the channels of that iteration start relative to the mapped heads (orange line = at the heads). Iteration 0 is the Addendum 23 split model whose channels were copied from the lidar. The dotted line marks the iteration used. Linear axes from zero.
  - What it shows: It neither converged nor repeated an earlier mask (no cycle), and the mask size did not drift: 20 iterations run (b* 12 m, C* 876 m²). Start: 20,995 cells, K/K₀ 0.89, D 0.0198, misfit 416 m². By iteration: 1: 21,206 cells, 187 heads, change 44.2%, K/K₀ 0.85, D 0.0314, misfit 440 m²; 2: 16,562 cells, 136 heads, change 34.8%, K/K₀ 0.88, D 0.0336, misfit 436 m²; 3: 15,335 cells, 148 heads, change 29.4%, K/K₀ 0.87, D 0.0353, misfit 432 m²; 4: 15,039 cells, 126 heads, change 23.2%, K/K₀ 0.86, D 0.0361, misfit 461 m²; 5: 14,231 cells, 130 heads, change 24.9%, K/K₀ 0.85, D 0.0377, misfit 456 m²; 6: 13,647 cells, 100 heads, change 19.5%, K/K₀ 0.86, D 0.0363, misfit 481 m²; 7: 13,922 cells, 120 heads, change 15.8%, K/K₀ 0.86, D 0.0371, misfit 495 m²; 8: 14,233 cells, 140 heads, change 17.1%, K/K₀ 0.87, D 0.0367, misfit 510 m²; 9: 14,268 cells, 132 heads, change 17.4%, K/K₀ 0.88, D 0.0355, misfit 569 m²; 10: 14,504 cells, 153 heads, change 17.4%, K/K₀ 0.88, D 0.0351, misfit 533 m²; 11: 14,522 cells, 153 heads, change 18.0%, K/K₀ 0.88, D 0.0351, misfit 538 m²; 12: 14,608 cells, 159 heads, change 15.9%, K/K₀ 0.88, D 0.0345, misfit 545 m²; 13: 14,304 cells, 144 heads, change 15.8%, K/K₀ 0.88, D 0.0347, misfit 531 m²; 14: 14,616 cells, 148 heads, change 17.1%, K/K₀ 0.88, D 0.0343, misfit 523 m²; 15: 14,660 cells, 163 heads, change 17.4%, K/K₀ 0.88, D 0.0345, misfit 522 m²; 16: 14,268 cells, 142 heads, change 15.4%, K/K₀ 0.88, D 0.0344, misfit 570 m²; 17: 14,095 cells, 151 heads, change 14.8%, K/K₀ 0.87, D 0.0349, misfit 522 m²; 18: 14,206 cells, 142 heads, change 14.0%, K/K₀ 0.87, D 0.0351, misfit 530 m²; 19: 13,980 cells, 144 heads, change 15.6%, K/K₀ 0.87, D 0.0361, misfit 485 m²; 20: 13,927 cells, 134 heads, change 15.4%, K/K₀ 0.87, D 0.0360, misfit 481 m². Median signed distance of the channel starts by iteration (m): 1: -59, 2: -107, 3: -110, 4: -111, 5: -111, 6: -112, 7: -110, 8: -111, 9: -104, 10: -110, 11: -107, 12: -107, 13: -107, 14: -107, 15: -107, 16: -107, 17: -107, 18: -107, 19: -107, 20: -107.
- **Figure 4. How far up or down its hollow does each model start its channel?** `figures/a27/fig4_signed_distance.png` (0.32 MB)
  - How to read: One row per model, one dot per hollow (64 hollows, each read along the same axis on the ground). The horizontal position is the distance along the hollow from Steve's mapped head to the place where the model starts its channel: positive (right) means the model's channel starts upslope of the mapped head, negative (left) downslope; zero is a perfect match. The black bar is the middle half and the tick the median. The shaded band is ±25 m. The bottom row is the spread M&D's own 63 heads would show about a single threshold (the Table 1 ideal of Addendum 24), the best any threshold rule could do. Dots are jittered vertically only. Linear axis.
  - What it shows: AD model, fitted (1 m): median +65 m (middle half +48 to +101), median |distance| 65 m, within 25 m 0.11, within 50 m 0.28, starts at the divide 62, no channel 0; AD model at 2 m: median +65 m (middle half +47 to +101), median |distance| 65 m, within 25 m 0.11, within 50 m 0.28, starts at the divide 60, no channel 0; AD model at 4 m: median +64 m (middle half +46 to +99), median |distance| 64 m, within 25 m 0.12, within 50 m 0.30, starts at the divide 55, no channel 0; AD model at 8 m: median +65 m (middle half +48 to +101), median |distance| 65 m, within 25 m 0.11, within 50 m 0.28, starts at the divide 60, no channel 0; Split model, self-consistent: median -107 m (middle half -144 to -65), median |distance| 107 m, within 25 m 0.06, within 50 m 0.17, starts at the divide 0, no channel 1; Split model as fitted (channels copied from the lidar; reference): median -26 m (middle half -43 to -6), median |distance| 26 m, within 25 m 0.44, within 50 m 0.75, starts at the divide 0, no channel 0; Nonlinear split model, one pass: median -26 m (middle half -65 to -4), median |distance| 27 m, within 25 m 0.44, within 50 m 0.67, starts at the divide 0, no channel 0; Real landscape, 12 m method (reference): median -36 m (middle half -66 to -17), median |distance| 38 m, within 25 m 0.31, within 50 m 0.56, starts at the divide 1, no channel 0; Real landscape through the same rule (reference, added): median -26 m (middle half -52 to -7), median |distance| 27 m, within 25 m 0.41, within 50 m 0.72, starts at the divide 0, no channel 0. The Table 1 ideal: median |distance| 21.7 m, 0.57 within 25 m, 0.92 within 50 m. Reading H-1 asks for a median |distance| of at most 33 m, at least 0.6 within 50 m and fewer than 10 hollows starting at the divide or without a channel. Lateral tolerance 5 m.
- **Figure 5 (the main figure). What would M&D have measured where each model starts its channels?** `figures/a27/fig5_area_slope2_at_starts.png` (0.31 MB)
  - How to read: One panel per model. The filled histogram counts the 64 hollows by the area × slope² that the M&D-style measurement gives on the real lidar at the spot where that model starts its channel: 'if the channel started here, what would M&D have measured?'. The orange outline, the same in every panel, is that measurement at Steve's mapped heads; the dashed black outline is M&D's own Table 1. The green band is the range M&D (1992) report, 500 to 4,000 m². A model that starts its channels where the field does has a filled histogram lying on the orange outline. The x axis is logarithmic; values below 10 m² (including zero) are drawn in the first bin.
  - What it shows: At the mapped heads: median 876 m² (middle half 595 to 1,219; 0.77 in the M&D range); Table 1: median 1,500 m². AD model, fitted (1 m): median 61 m² (0.07 × the picks'), middle half 15 to 150, Kolmogorov–Smirnov distance 0.80 (p 2e-20), in the 500–4,000 m² range 0.05; AD model at 2 m: median 62 m² (0.07 × the picks'), middle half 15 to 150, Kolmogorov–Smirnov distance 0.80 (p 2e-20), in the 500–4,000 m² range 0.05; AD model at 4 m: median 67 m² (0.08 × the picks'), middle half 16 to 157, Kolmogorov–Smirnov distance 0.78 (p 1e-19), in the 500–4,000 m² range 0.05; AD model at 8 m: median 60 m² (0.07 × the picks'), middle half 15 to 150, Kolmogorov–Smirnov distance 0.80 (p 2e-20), in the 500–4,000 m² range 0.05; Split model, self-consistent: median 1,756 m² (2.00 × the picks'), middle half 1,164 to 3,760, Kolmogorov–Smirnov distance 0.50 (p 1e-07), in the 500–4,000 m² range 0.64; Split model as fitted (channels copied from the lidar; reference): median 1,287 m² (1.47 × the picks'), middle half 891 to 2,118, Kolmogorov–Smirnov distance 0.39 (p 0.0001), in the 500–4,000 m² range 0.91; Nonlinear split model, one pass: median 1,247 m² (1.42 × the picks'), middle half 863 to 2,337, Kolmogorov–Smirnov distance 0.34 (p 0.0009), in the 500–4,000 m² range 0.80; Real landscape, 12 m method (reference): median 1,430 m² (1.63 × the picks'), middle half 965 to 2,442, Kolmogorov–Smirnov distance 0.39 (p 0.0001), in the 500–4,000 m² range 0.83; Real landscape through the same rule (reference, added): median 1,287 m² (1.47 × the picks'), middle half 1,034 to 2,227, Kolmogorov–Smirnov distance 0.44 (p 7e-06), in the 500–4,000 m² range 0.91. The p-values are descriptive (n = 64 each, the same hollows).
- **Figure 6. How long is the unchanneled valley above each model's channel start?** `figures/a27/fig6_source_basin_length.png` (0.23 MB)
  - How to read: One row per set, one dot per hollow: the length of the valley between the divide and the place where a channel starts, measured along the hollow's axis. The top row is M&D's field measurement (Table 1), the second Steve's mapped heads on the lidar, then each model. The black bar is the middle half and the tick the median; the green band and dashed line are Table 1's middle half and median. A model whose channels start where the field heads are lies on the second row. This quantity needs no drainage area and no slope. Linear axis from zero.
  - What it shows: M&D Table 1: median 120 m (100 to 170). Mapped heads: median 65 m (middle half 48 to 101). AD model, fitted (1 m): median 0 m (middle half 0 to 0); AD model at 2 m: median 0 m (middle half 0 to 0); AD model at 4 m: median 0 m (middle half 0 to 0); AD model at 8 m: median 0 m (middle half 0 to 0); Split model, self-consistent: median 184 m (middle half 114 to 240); Split model as fitted (channels copied from the lidar; reference): median 103 m (middle half 68 to 131); Nonlinear split model, one pass: median 103 m (middle half 66 to 153); Real landscape, 12 m method (reference): median 113 m (middle half 78 to 144); Real landscape through the same rule (reference, added): median 107 m (middle half 71 to 132).
- **Figure 7. Where on the ground does each model start its channels?** `figures/a27/fig7_map.png` (0.89 MB)
  - How to read: Three windows of the 1 m lidar hillshade (light from the upper left), each 400 m on a side, chosen as the three non-overlapping windows inside the study area holding the most mapped heads. Orange triangles are Steve's mapped heads; the thin yellow line through each is its hollow axis, from the divide to 300 m below the head. Along each axis, one marker per model shows where that model starts its channel (legend). A marker on the triangle is a match; a marker up the yellow line towards the ridge is a channel that starts too high. Roads are grey. North is up. Above a head the axis follows single D8 directions on the smoothed surface, hence the straight segments.
  - What it shows: The windows hold 11, 10, 9 mapped heads. The numbers for all 64 hollows are in figures 4 to 6 and the per-pick table.
- **Figure 8. Four checks left from Addendum 26.** `figures/a27/fig8_part_a.png` (0.53 MB)
  - How to read: Top left (A1): misfit of the nonlinear split model against K ÷ K₀, stepped away from K₀ by continuation at two critical slopes; filled points are steady solutions and open points are solved with 1 % or more of interior cells at the slope clip, both from the added chain whose start is carried to the new channel elevations; crosses are the evaluations from the start as the directive wrote it, none of which converged; the dotted line is the minimum of the parabola through the three best steady points; the grey band is the reading's range; lower misfit is better. Top right (A2): the share of interior hillslope cells at the clip against S_c along each run's continuation chain; a rule's floor is where a curve crosses its dashed line; only solved evaluations of this addendum's chains are drawn (runs A2 and A3 stopped at 0.676). Bottom left (A3): crest curvature of five surfaces measured three ways; the dotted line is each model's U/D. Bottom right (A4): fitted D over the D measured from each grid's own block-mean lidar (solid) and over the 1 m value (faint dashed); 1 is agreement. All axes linear.
  - What it shows: A1: S_c 0.561: with the start as written 6 of 6 evaluations did not converge and no step was taken; with the carried start the ladder reached 0.7 and 1.2375 (3 of 15 not converged), best K/K₀ 0.916 by the parabola through the three best steady points (1, 1.05, 1.1; extrapolated beyond them) and 0.953 through the three best solved points (0.9, 0.95, 1); S_c 0.724: with the start as written 6 of 6 evaluations did not converge and no step was taken; with the carried start the ladder reached 0.9375 and 1.4 (5 of 17 not converged), best K/K₀ 1.004 by the parabola through the three best steady points (1, 1.025, 1.0375; bracketed) and 1.004 through the three best solved points (1, 1.025, 1.0375); reading C-K has no value with the start as written and holds with the carried start. A2: run A1: 0.5% rule: S_c 0.643, misfit 579.3 m², 1.0% rule: S_c 0.552, misfit 548.9 m², 2.0% rule: S_c 0.474, misfit 549.2 m² (not bracketed); run A2: 0.5% rule: S_c 0.676, misfit 574.1 m², 1.0% rule: S_c 0.676, misfit 574.1 m², 2.0% rule: S_c 0.516, misfit 543.3 m² (not bracketed); run A3: 0.5% rule: S_c 0.676, misfit 542.5 m², 1.0% rule: S_c 0.561, misfit 537.2 m², 2.0% rule: S_c 0.474, misfit 556.8 m² (not bracketed). A3 (11 m at lidar pixels / 5 m at lidar pixels / 11 m on own crests, m⁻¹): Real landscape (lidar): 0.0139 / 0.0133 / 0.0138; Nonlinear A1 (U 65, D 0.0025): 0.0123 / 0.0121 / 0.0238; Nonlinear A2 (U 65, D 0.0032): 0.0137 / 0.0136 / 0.0195; Nonlinear A3 (U 35, D 0.0025): 0.0100 / 0.0099 / 0.0134; Linear split, field D, U 35: 0.0140 / 0.0140 / 0.0140; reading C-W holds (A1: 5 m ÷ 11 m 0.99, own crests ÷ lidar pixels 1.93; rule 1.5). A4: 1 m: split D ÷ relief D 0.99 (relief D 0.0200), AD D ÷ crest D 0.20 (crest D 0.0046, window 11 m); 2 m: split D ÷ relief D 1.19 (relief D 0.0178), AD D ÷ crest D 0.29 (crest D 0.0035, window 10 m); 4 m: split D ÷ relief D 1.56 (relief D 0.0174), AD D ÷ crest D 0.31 (crest D 0.0041, window 12 m); 8 m: split D ÷ relief D 1.73 (relief D 0.0163), AD D ÷ crest D 0.27 (crest D 0.0053, window 24 m).

### Appendix D. Run ids and Slurm accounting

Run directory `$GROUP_HOME/lemcvt_results/20261202T172144Z_a27_ttv_head_test/` (`nl/`, `surfaces/`, `scale/`, `heads/`, `parta/`, `post/`,
`viewer/`). Inputs: Addendum 23 `20261124T173105Z_a23_ttv_domain_roads_heads_channelization`, Addendum 24
`20261130T224654Z_a24_ttv_head_finder_diagnostics`, Addendum 25 `20261201T175636Z_a25_ttv_independent_D`, Addendum 26
`20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing`. All jobs on `serc`, no `--account`, at most 11 CPUs at once, every time limit at most
2 × a printed estimate.

| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |
|---|---|---|---|---|---|---|---|---|
| 54443603 | a27_tests_start | COMPLETED | 00:03:46 | 01:00:00 | 2 | 0.126 | 1214596K |  |
| 54444136 | a27_nl | COMPLETED | 01:41:17 | 02:55:00 | 1 | 1.688 | 15206360K | a27_nl --stage kchain --sc 0.561321 --direction down (A1 K chain, 6 targets x ~10 it x 88 s = 1.5 h, 1 CPU; limit 02:55:00) |
| 54444137 | a27_nl | COMPLETED | 01:36:33 | 03:50:00 | 1 | 1.609 | 14961560K | a27_nl --stage kchain --sc 0.561321 --direction up (A1 K chain, 8 targets = 2.0 h; limit 03:50:00) |
| 54444143 | a27_nl | COMPLETED | 01:15:25 | 02:55:00 | 1 | 1.257 | 15305244K | a27_nl --stage kchain --sc 0.723728 --direction down (A1 K chain, 1.5 h; limit 02:55:00) |
| 54444147 | a27_nl | COMPLETED | 01:40:37 | 03:50:00 | 1 | 1.677 | 14946384K | a27_nl --stage kchain --sc 0.723728 --direction up (A1 K chain, 2.0 h; limit 03:50:00) |
| 54444154 | a27_nl | COMPLETED | 03:30:53 | 09:30:00 | 1 | 3.515 | 15113444K | a27_nl --stage scchain --run A1 (A2 S_c chain, ~28 steps x ~7 it x 88 s = 4.8 h, 1 CPU; limit 09:30:00) |
| 54444162 | a27_nl | COMPLETED | 01:03:50 | 09:30:00 | 1 | 1.064 | 14660672K | a27_nl --stage scchain --run A2 (A2 S_c chain, ~28 steps x ~7 it x 88 s = 4.8 h, 1 CPU; limit 09:30:00) |
| 54444168 | a27_nl | COMPLETED | 01:08:04 | 09:30:00 | 1 | 1.134 | 14736072K | a27_nl --stage scchain --run A3 (A2 S_c chain, ~28 steps x ~7 it x 88 s = 4.8 h, 1 CPU; limit 09:30:00) |
| 54444736 | a27_py | CANCELLED by 313293 | 00:04:17 | 00:40:00 | 2 | 0.143 | 8769856K | a27_scale (step 1: nine full-site grids, the M&D-style measurement at the picks; ~10-20 min estimated, limit 40 min) |
| 54445476 | a27_py | COMPLETED | 00:04:27 | 00:40:00 | 1 | 0.074 | 2468292K | a27_parta crest + spacing (A3 and A4; ~10 min estimated, limit 40 min) |
| 54445574 | a27_py | COMPLETED | 00:01:54 | 00:40:00 | 2 | 0.063 | 7937252K | a27_scale, second submission (numba fill; ~10 min estimated, limit 40 min) |
| 54445833 | a27_py | COMPLETED | 00:10:31 | 00:40:00 | 2 | 0.351 | 7866172K | a27_heads all (axes, self-consistent split model, channel starts; ~20 min estimated, limit 40 min) |
| 54446105 | a27_py | COMPLETED | 00:00:27 | 00:20:00 | 2 | 0.015 | 807192K | figs 1-7 after heads |
| 54446799 | a27_py | COMPLETED | 00:11:26 | 00:30:00 | 4 | 0.762 | 7852772K | a27_heads all, second run (identical; also saves every iteration's mask and the channel starts per iteration; ~11 min, limit 30 min) |
| 54446800 | a27_py | COMPLETED | 00:00:26 | 00:20:00 | 2 | 0.014 | 1021564K | figs 2-7 (the first figure job ran only figure 1: the comma in --export cut the argument) |
| 54447560 | a27_py | COMPLETED | 00:00:36 | 00:20:00 | 2 | 0.020 | 967028K | figs 1-7 re-rendered after looking at them (overlapping titles, legend positions, per-iteration panel) + viewer build |
| 54447622 | a27_browser | COMPLETED | 00:00:26 | 00:30:00 | 2 | 0.014 | 1213528K | a27_browser (Playwright test of the viewer in headless Chromium; ~10 min, limit 30 min) |
| 54447702 | a27_nl | COMPLETED | 01:22:36 | 02:20:00 | 1 | 1.377 | 16235784K | a27_nl --stage kchain --sc 0.561321 --direction down --carried (added: K chain with the start carried to the new channel elevations; 1 CPU; limit 02:20:00) |
| 54447704 | a27_nl | COMPLETED | 01:46:16 | 03:10:00 | 1 | 1.771 | 16047320K | a27_nl --stage kchain --sc 0.561321 --direction up --carried (added: K chain with the start carried to the new channel elevations; 1 CPU; limit 03:10:00) |
| 54447711 | a27_nl | COMPLETED | 01:14:06 | 02:20:00 | 1 | 1.235 | 15408308K | a27_nl --stage kchain --sc 0.723728 --direction down --carried (added: K chain with the start carried to the new channel elevations; 1 CPU; limit 02:20:00) |
| 54447713 | a27_nl | COMPLETED | 02:33:41 | 03:10:00 | 1 | 2.561 | 16535452K | a27_nl --stage kchain --sc 0.723728 --direction up --carried (added: K chain with the start carried to the new channel elevations; 1 CPU; limit 03:10:00) |
| 54448072 | a27_py | COMPLETED | 00:00:24 | 00:10:00 | 1 | 0.007 | 753872K | a27_parta collect (after every chain; ~1 min) |
| 54467570 | a27_py | COMPLETED | 00:00:23 | 00:10:00 | 1 | 0.006 | 294844K | figure 8 (Part A; ~1 min) |
| 54467789 | a27_py | COMPLETED | 00:00:22 | 00:10:00 | 1 | 0.006 | 243084K | figure 8 re-rendered after looking (legends over a bar and over the 1.0 line) |

Core-hours used (sacct CPU time over every job): **20.49**, of which Part A (the nonlinear chains and the crest and spacing measures) 18.97 and Part B and everything else 1.52; the directive expected at most 30 for each part.

### Appendix E. Every choice made in applying the directive

Part A
1. A1 ladder: K ÷ K₀ in additive steps of 0.05 from 1.0 to 0.70 and to 1.40, at S_c = 0.561321 and 0.723728 (the Addendum 26 grid values); a halved step is the midpoint tried from the same start; a third failure at one ladder target ends that direction. "Converged" is the Addendum 26 class (Newton's stopping test and under 1 % of interior cells at the clip).
2. **Added, not in the directive:** a second K chain whose start is the previous converged surface plus the difference of the linear split surfaces at the new and old K (the same D and network). I added it after every first step of the chain as written had failed, and before any result of the variant was seen; both are reported, and the C-K verdict says which it rests on. The parabola is reported twice: through the three lowest-misfit steady points (the directive's "converged"), and through the three lowest-misfit points that Newton solved whatever their clipped share.
3. A2: one chain per run from the converged S_c = 0.724 surface of Addendum 26 downward, in equal log steps of at most 2 % that land on the Addendum 26 grid values, **continued below 0.561** until the first solved evaluation with 2 % or more of interior cells at the clip. The directive asked for reruns of the non-converged values only; the 1 % and 2 % rules cannot be stated without evaluations below 0.561.
4. Nonlinear jobs ran on 1 CPU each (the Newton solve is serial).
5. A3: the linear split surface at the field D with U = 35 is Addendum 25's `SP_f35_25`. "Own crest set" is the Addendum 23 crest rule applied to each model surface.
6. A4: each grid's crest and relief D are measured by the Addendum 23 measures on that grid (crest window as close to 11 m as the grid allows).

Part B
7. Coarse grids: block means on the full-site lattice (origin as Addendum 21); filled with the Addendum 14 numba priority flood instead of the package's pure-Python one, after a first job (54444736) was cancelled as too slow; the two fills are identical on the 24 m grid.
8. The pick statistic is "the largest-area cell within one cell of the pick's cell", as the directive words it.
9. Slope: up the largest-area donor chain until the centre-to-centre path first reaches 10 m (20 m for the sensitivity); a chain that ends earlier uses what it has. No pick lacked a positive slope at any scale.
10. Score: Table 1's interquartile ratio (2.156) and b by least squares on its 63 rows (1.647; the directive's 1.65 is used in the score); bootstrap over picks, 2,000 draws, seed 20261202.
11. Axes: as Addendum 24 (the smoothed-surface D8 was checked equal to Addendum 24's stored one).
12. **Lateral tolerance** (not in the directive): the condition is read within r of the axis, r = the 90th percentile of the distance from axis cells 50–300 m below the picks to the lidar's flow lines carrying ≥ 2,000 m², clipped to 3–12 m; it came out at 5 m. Sensitivities at r/2 and 2r.
13. AD condition: K A^m S with S the D8 slope of the AD surface to its receiver, K the fitted K of that grid; coarse grids are read at the cell holding each axis cell.
14. Self-consistent iteration: model surfaces are block-averaged on the full-site lattice (the box cropped to whole blocks), filled and routed with the data edge as outlets; seeds are the largest-area 1 m cell of each head block; channels run downstream on the lidar's D8; the re-fit is the Addendum 23 closed form with its bounds. Cycle test: a network within 0.5 % of any network before the previous one. Drift test: network size below 0.25 × or above 4 × the first iteration's. **Twenty iterations with none of these: the last iteration is used and flagged** (fixed in code before the run).
15. The one-pass nonlinear model: the rule applied once to the Addendum 26 A1 surface (S_c 0.561).
16. **Added reference row** "real landscape through the same rule": the lidar passed through the same function as the model surfaces, to separate the rule's own bias from the models'.
17. The head job was run twice (54445833, 54446799); the second saved every iteration's network for the per-iteration column. Figures were rendered three times (one job ran only figure 1 because a comma in `--export` cut its argument).
18. Viewer: built from the Addendum 24 page with the M&D traced layers left out (barred); the page is 11.83 × 10⁶ bytes, under 12 MB on either reading of MB.
19. H-1's "fewer than 10 axes" counts "starts at the divide" plus "no channel".
