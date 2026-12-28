# Tennessee Valley: do the results depend on which pass of the network loop we report?

Addendum 41, paste a41-2. Stored surfaces only; no model was solved.

## 1. Summary

- The published values reproduce exactly, and every scored pass stays inside every band: N-1, N-2, N-3, N-4 and N-6 hold.
- N-5 (no drift) is UNREADABLE: only three nonlinear passes can be scored (3, 4 and 5).
- No new nonlinear pass exists. Pass 6 was already attempted on 2026-12-08 under the same rules, and its solve failed the acceptance rule. I did not repeat it.
- So pass 5 was not chosen: it is the last pass the nonlinear loop accepted.
- The F ranges do not overlap (nonlinear 0.23 to 0.28, linear 0.18 to 0.22). The planner expected them to overlap.
- By the fixed meanings: keep the published passes and add the ranges. The drift question stays open.

## 2. Step 0: inventory

State: `v2.3-tiles` equaled origin (2e89f30) and no job was running.

**What is stored** in `20261208T203543Z_a34c_ttv_K_D_scorecard/du71/`:

| Loop | Surfaces | Networks | Also stored |
|---|---|---|---|
| Nonlinear split | passes 0 to 5 | passes 0 to 6 | the two unaccepted solves of pass 6 |
| Linear split | passes 1 to 20 | passes 0 to 20 | none |

The linear loop's pass 0 surface is not in that directory. It is the stored Addendum 25 surface at the same K and D on the lidar's network, and I read it from there.

**Why the nonlinear loop ended at pass 5.** It did not reach a pass cap (the cap was 20). Pass 6 was started and its solve failed:

| Solve of pass 6 | Result | Relative residual (limit 1e-5) | Mass-balance error (limit 1e-4; tolerance 1e-2) |
|---|---|---|---|
| First solve, S_c 0.50 | Newton reached its 60-iteration cap | 2.2e-5 | 5.5e-4 |
| Retry through S_c 0.65, 0.60, 0.55 | line search failed at each | 1.8e-4, 5.7e-5, 3.0e-5 | not judged |
| Retry, last step, S_c 0.50 | line search failed | 3.1e-5 | 3.6e-2 |

Neither S_c 0.50 solve met the residual limit, so the mass-balance tolerance could not accept one either. The loop's record says `solve_failed_after_retry`. Pass 5 was reported because the loop's rule is to report the last accepted pass when it neither settles nor cycles. Nobody picked it.

The linear loop ran to its 20-pass cap without settling, and pass 20 is its last pass.

**Published values.** All reproduce, on the same head cells as the published sets:

| Model and pass | Heads | Median distance (m) | F | Gradient ÷ lidar |
|---|---|---|---|---|
| Nonlinear, pass 5: published | 45 | 128 | 0.23 | 0.96 |
| Nonlinear, pass 5: measured here | 45 | 127.9 | 0.232 | 0.961 |
| Linear, pass 20: published | 436 | 65 | 0.21 | 1.51 |
| Linear, pass 20: measured here | 436 | 65.0 | 0.208 | 1.513 |

## 3. Step 1: every stored pass

Heads are inside the study area. Distance is the divide-to-head distance. Hit rate, accuracy and F are at 50 m against the 67 mapped heads. "Channel cells solved on" is the network the pass was solved on; its "% changed" is the loop's own measure against the pass before. "Channel cells found" is the network the head rule finds on that pass's surface, which is the network the heads belong to and the one the next pass is solved on.

**Nonlinear split.**

| Pass | Heads | Median distance (m) | Middle half (m) | 5th to 95th percentile (m) | Hit rate (of 67) | Accuracy (heads) | F | Gradient ÷ lidar | Crest curvature ÷ lidar | Channel cells solved on | % changed from the pass before | Channel cells found on its surface | Solve |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (spin-up) | 46 | 129 | 99 to 197 | 55 to 295 | 0.22 (15) | 0.33 (15) | 0.27 | 0.95 | 0.96 | 20,648 | n/a | 17,677 | converged, on the retry |
| 1 (spin-up) | 49 | 126 | 94 to 171 | 38 to 254 | 0.22 (15) | 0.31 (15) | 0.26 | 0.97 | 0.94 | 17,677 | 28.0 | 18,257 | converged, on the retry |
| 2 (spin-up) | 51 | 126 | 95 to 164 | 49 to 237 | 0.25 (17) | 0.33 (17) | 0.29 | 0.96 | 0.94 | 18,257 | 9.5 | 18,008 | converged |
| 3 | 46 | 129 | 103 to 163 | 40 to 229 | 0.19 (13) | 0.28 (13) | 0.23 | 0.96 | 0.94 | 18,008 | 6.0 | 18,297 | converged |
| 4 | 48 | 123 | 98 to 155 | 40 to 224 | 0.24 (16) | 0.33 (16) | 0.28 | 0.96 | 0.94 | 18,297 | 6.6 | 18,230 | converged |
| 5 **reported** | 45 | 128 | 99 to 171 | 36 to 250 | 0.19 (13) | 0.29 (13) | 0.23 | 0.96 | 0.94 | 18,230 | 5.1 | 18,810 | converged |
| 6 | none | | | | | | | | | 18,810 | 11.2 | | **failed** |

No pass was "accepted and flagged". Every accepted pass converged to a relative residual near 1e-15.

**Linear split.** Each pass is one direct linear solve, so there is no acceptance rule to fail.

| Pass | Heads | Median distance (m) | Middle half (m) | 5th to 95th percentile (m) | Hit rate (of 67) | Accuracy (heads) | F | Gradient ÷ lidar | Crest curvature ÷ lidar | Channel cells solved on | % changed from the pass before | Channel cells found on its surface |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (spin-up) | 921 | 53 | 24 to 89 | 0 to 182 | 0.67 (45) | 0.12 (112) | 0.21 | 2.01 | 1.02 | 20,995 | n/a | 66,877 |
| 1 (spin-up) | 554 | 63 | 34 to 97 | 0 to 198 | 0.51 (34) | 0.13 (72) | 0.21 | 1.60 | 1.02 | 66,877 | 223.8 | 48,644 |
| 2 (spin-up) | 444 | 68 | 41 to 101 | 0 to 211 | 0.49 (33) | 0.13 (58) | 0.21 | 1.51 | 1.02 | 48,644 | 49.7 | 42,260 |
| 3 | 458 | 68 | 42 to 102 | 0 to 189 | 0.40 (27) | 0.12 (55) | 0.19 | 1.52 | 1.02 | 42,260 | 33.4 | 41,811 |
| 4 | 425 | 68 | 41 to 102 | 0 to 199 | 0.46 (31) | 0.14 (61) | 0.22 | 1.50 | 1.02 | 41,811 | 26.1 | 40,054 |
| 5 | 427 | 65 | 36 to 99 | 0 to 183 | 0.42 (28) | 0.11 (49) | 0.18 | 1.51 | 1.02 | 40,054 | 18.1 | 39,943 |
| 6 | 431 | 68 | 41 to 104 | 0 to 209 | 0.46 (31) | 0.13 (57) | 0.21 | 1.51 | 1.02 | 39,943 | 18.7 | 40,349 |
| 7 | 433 | 65 | 36 to 99 | 0 to 187 | 0.42 (28) | 0.12 (53) | 0.19 | 1.51 | 1.02 | 40,349 | 16.5 | 40,175 |
| 8 | 444 | 65 | 36 to 102 | 0 to 201 | 0.46 (31) | 0.13 (57) | 0.20 | 1.52 | 1.02 | 40,175 | 12.0 | 40,084 |
| 9 | 443 | 68 | 36 to 101 | 0 to 184 | 0.43 (29) | 0.12 (55) | 0.19 | 1.51 | 1.02 | 40,084 | 12.0 | 40,559 |
| 10 | 432 | 68 | 36 to 104 | 0 to 198 | 0.45 (30) | 0.13 (56) | 0.20 | 1.52 | 1.02 | 40,559 | 10.6 | 39,232 |
| 11 | 438 | 66 | 36 to 99 | 0 to 184 | 0.42 (28) | 0.12 (54) | 0.19 | 1.51 | 1.02 | 39,232 | 10.9 | 40,354 |
| 12 | 431 | 68 | 36 to 102 | 0 to 198 | 0.45 (30) | 0.13 (57) | 0.20 | 1.51 | 1.02 | 40,354 | 11.9 | 39,453 |
| 13 | 439 | 65 | 36 to 99 | 0 to 186 | 0.42 (28) | 0.12 (54) | 0.19 | 1.51 | 1.02 | 39,453 | 11.6 | 39,780 |
| 14 | 430 | 65 | 36 to 99 | 0 to 189 | 0.45 (30) | 0.13 (57) | 0.20 | 1.51 | 1.02 | 39,780 | 10.2 | 39,295 |
| 15 | 445 | 68 | 36 to 102 | 0 to 189 | 0.43 (29) | 0.13 (56) | 0.19 | 1.52 | 1.02 | 39,295 | 10.9 | 40,057 |
| 16 | 437 | 68 | 36 to 102 | 0 to 203 | 0.45 (30) | 0.14 (59) | 0.21 | 1.51 | 1.02 | 40,057 | 11.5 | 39,738 |
| 17 | 451 | 65 | 36 to 102 | 0 to 187 | 0.42 (28) | 0.12 (55) | 0.19 | 1.51 | 1.02 | 39,738 | 11.8 | 40,162 |
| 18 | 429 | 68 | 36 to 102 | 0 to 216 | 0.45 (30) | 0.14 (59) | 0.21 | 1.51 | 1.02 | 40,162 | 11.7 | 38,822 |
| 19 | 434 | 66 | 36 to 100 | 0 to 184 | 0.42 (28) | 0.13 (56) | 0.20 | 1.51 | 1.02 | 38,822 | 10.8 | 39,451 |
| 20 **reported** | 436 | 65 | 36 to 102 | 0 to 200 | 0.45 (30) | 0.14 (59) | 0.21 | 1.51 | 1.02 | 39,451 | 10.4 | 39,343 |

Observations:

- The linear split's median distance takes only a few values (65, 66, 68 m) because distances are counted in 12 m block steps.
- From pass 8 on, the linear split's hit rate alternates between 0.42 or 0.43 on odd passes and 0.45 or 0.46 on even passes. The loop is flipping between two similar networks.
- The nonlinear split's values at passes 0 to 2 are close to those at passes 3 to 5.

## 4. Step 2: more nonlinear passes

None could be made. Continuing from pass 5 with unchanged rules is pass 6, and pass 6 is the solve in section 2 that failed. The solver is deterministic and starts from the same stored surface on the same network, so repeating it would spend about 5 core-hours to fail again. The paste says to stop the loop at a failed solve and not to change S_c, the threshold or the solver to get past it. The loop therefore stops where it stopped on 2026-12-08, with passes 0 to 5.

For information only, not a pass and not scored: the two unaccepted pass 6 surfaces give the same heads as each other, 49 heads, median distance 123 m (middle half 96 to 152), F 0.29, gradient ÷ lidar 0.96. These surfaces are not steady solutions.

## 5. Figure

![Do the results depend on the pass?](figures/a41/figS_do_the_results_depend_on_the_pass.png)

**Figure S. Do the results depend on the pass?** What it shows: head count (a), median divide-to-head distance with the middle half (b) and hillslope gradient relative to the lidar (c) at every stored pass of the nonlinear and linear split loops; dashed lines are the real landscape (98 heads, 147 m, 1), filled markers are the reported passes, and the shaded passes are spin-up.

## 6. Readings

Scored nonlinear passes: 3, 4, 5. Scored linear passes: 3 to 20.

| Reading | Result | Numbers |
|---|---|---|
| N-1, head count 36 to 54 | Holds | 45 to 48 |
| N-2, median distance 109 to 147 m | Holds | 123 to 129 m |
| N-3, gradient ÷ lidar 0.91 to 1.01 | Holds | 0.961 to 0.964 |
| N-4, F 0.18 to 0.28 | Holds | 0.230 to 0.278 |
| N-5, no drift | UNREADABLE | three scored passes; six needed |
| N-6, the order holds | Holds | nonlinear 123 to 129 m; linear 65 to 68 m; AD 34 m |

F ranges (no pass mark): nonlinear 0.230 to 0.278, linear 0.180 to 0.219. They do not overlap.

Linear split ranges over passes 3 to 20: heads 425 to 458, median distance 65 to 68 m, gradient ÷ lidar 1.50 to 1.52, hit rate 0.40 to 0.46, accuracy 0.11 to 0.14.

**What this means, by the meanings fixed in the paste.** N-1 to N-4 and N-6 hold and N-5 could not be read, so the "all hold" outcome is not fully met. The nearest fixed outcome is to keep the published passes and add the ranges above. Nothing in the paste says what an unreadable N-5 means; that is for Steve. The rule "F ranges overlap: do not say nonlinear creep locates heads better" does not apply, because they do not overlap.

**Planner's expectations.**

| Expectation | Result |
|---|---|
| N-3 holds | Held |
| N-6 holds | Held |
| N-1 probably holds | Held |
| N-2 probably holds | Held |
| N-5 probably holds | Not read (UNREADABLE) |
| F ranges probably overlap | Did not: they are separate |

## 7. Where it is weak

- **Three scored nonlinear passes.** Every nonlinear reading rests on passes 3, 4 and 5. Drift cannot be tested, and a range from three values is narrow by construction.
- **The nonlinear loop cannot go further.** The pass 6 solve fails under the rules. Whether later passes would stay in the bands is unknown, and this paste forbids the changes that might get past it.
- **N-4 holds by 0.002.** Pass 4 has F 0.278 against a limit of 0.28. Spin-up pass 2 has 0.29, and the unaccepted pass 6 surfaces also give 0.29.
- **The F gap is small.** The ranges are separated by 0.011. One more mapped head hit, or missed, moves the nonlinear F by about 0.02, since it has only 45 to 48 heads. Both models are also far below a useful F.
- **The reported nonlinear heads sit on a network that changed more than 5 %.** The 5.1 % is the change of the network pass 5 was solved on. The 45 heads are the heads the rule finds on the pass 5 surface, and that network differs from the solved one by 11.2 %. The same is true of the linear split at 10 %.
- **The linear loop alternates.** It is not converging; it flips between two networks. Its ranges are stable, but they are the ranges of that alternation.
- **Linear pass 0** comes from another run directory (Addendum 25). It is spin-up and is not scored.

## 8. Run ids, cost and choices

**Runs.** Job 57337097 (`serc`, 2 CPUs, 32 GB): 24 min 20 s, about 0.81 core-hours. Estimate printed first: 27 min; limit 50 min. No other job. Guard of 25 core-hours not approached.

**Run directory.** `20261228T215321Z_a41b_ttv_loop_passes/` (`measure.json`, `tables.md`, `arrays.npz`, `passes/`, `pub/`). Nothing was written into the a34c run directory.

**Code.** `reports/v2/scripts/a41b_measure.py`, `a41b_post.py`. Figure in `reports/v2/figures/a41/`.

**Choices made.**

1. Step 2 was not run, for the reason in section 4. The stored record of the failed pass 6 is reported in its place.
2. "Heads" at a pass are the heads the rule finds on that pass's surface (for the nonlinear split, after the minimum-area rule). This is the definition behind the published 45 and 436, checked cell by cell against the published sets.
3. Distance is `a40c_measure.py` measure 1 (longest upslope path on the lidar's 12 m blocks). Hit rate, accuracy, gradient and curvature use the scorecard functions (`a33b_hitrate.rates`, `a25_common.own_crest_set`, `gradient_sigma`), unchanged.
4. F = 2 x hit rate x accuracy / (hit rate + accuracy) at 50 m, which reproduces 0.23 and 0.21.
5. Two network columns are reported (solved on, and found on the surface), because the "% changed" in the paste is the first and the heads belong to the second.
6. The linear loop's start surface is reported as its pass 0.
7. N-6 uses AD's 34 m as given in the paste (33.9 m in the Addendum 40 record).
8. The two unaccepted pass 6 surfaces were measured for information. They are not in the figure and not in any reading.
9. The head-count panel of the figure has a log axis, because the two models differ tenfold.

Stopped here for Steve.
