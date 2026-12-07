# Tennessee Valley: the nonlinear split model on its own channel network, with a minimum channel area (Addendum 32)

Directive: `reports/directives/2026-12-04T0830PST_v2_addendum_32_ttv_nonlinear_selfconsistent_amin.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. No package change.
Run directory: `$GROUP_HOME/lemcvt_results/20261204T162808Z_a32_ttv_nonlinear_selfconsistent/`.

Names used here. **Nonlinear split model, self-consistent**: the nonlinear split model (field D, K₀, S_c = 0.561321, nothing re-fitted) solved on the channel network that the head rule finds on its own previous surface. **Minimum-area rule**: a channel cell whose 1 m lidar drainage area is under A_min = 692.5 m² becomes hillslope. **Pass 0**: the lidar's network with that rule. **Real landscape**: the lidar read through the same channel-start rule as the models. **Too high**: a connected channel runs more than 10 m above the head line. **p**: position in metres from the mapped head, positive upslope. **Δ**: a model's p less the real landscape's p in the same hollow. **At the limit**: an interior cell whose slope is held at S_c. **Control**: the lidar's network without the minimum-area rule (Addendum 29).

## 1. Summary

1. **The run stopped at pass 2 under the solve rule.** Passes 0 and 1 were solved. At pass 2 the solve and its one retry through S_c 0.65, 0.60, 0.58, 0.561321 all failed the acceptance rule, so the loop stopped as the directive says. The scored pass is pass 1, flagged: it is two passes, not a self-consistent network.
2. **L-1, the network settles: does not hold.** The run neither settled nor cycled. The network changed by 35.9 % from pass 0 to pass 1 and by 25.8 % from pass 1 to the pass-2 network (settled is under 0.5 %). Only 2 of the 20 allowed passes could be solved, so the reading failed on the solver, not on 20 passes of evidence.
3. **L-2, the hillslopes stay off the limit: holds at the scored pass.** Inside the study area 0.74 % of interior hillslope cells are at the limit (pass mark 1.0 %, control 0.66 %). Valley floor, no pass mark: 15.60 % of interior floor cells (11,924 cells) against the control's 8.27 % (6,383).
4. **L-3, too high: does not hold**, as expected. Too high in 18 of 67 hollows against the real landscape's 16 (+0.03 in share; 0.3 needed).
5. **P-2 (descriptive).** Median Δ against the real landscape +0 m (middle half −17 to +28), within 10 m in 19 of 67 (29 higher, 19 lower). Beside it: linear self-consistent −8 m and 30; nonlinear one-pass +1 m and 18.
6. **The minimum-area rule did what the 3 Dec checks predicted.** It removes 196 cells from the lidar's network (120 inside the study area) and 1,227 from the first network the model finds. On that network the hillslope share at the limit is 0.74 %; without the rule it was 2.46 % (Addendum 29).
7. **Misfit.** 550.9 m² at pass 0 and 606.1 m² at pass 1, inside the study area (the fit on the lidar's network without the rule is 550.6).
8. **An added solver, not in the directive, did not get further.** A pseudo-transient solver converged fully at pass 0 (where Newton was accepted and flagged) and reproduced pass 1 exactly, then failed at pass 2 as well.
9. **Cost.** 10.8 core-hours in all (guard 40). This report was written on 7 Dec by a second session from the first session's code and stored results (appendix F).

## 2. State check

**At the start (4 Dec, first session, from its job logs).** The start-of-work test job (54692838) passed: ruff clean, mypy clean, 293 tests passed. The jobs ran at commit `543e867`. No job was running before the loop was submitted.

**The commits of directive §0.5.** The Addendum 29 report and the three quick checks are committed, each as its own commit: `0236fc6` (1605, clip location), `55d3dd3` (1615, steep channels), `135bd22` (1840, trimmed solve), `543e867` (Addendum 29). When I checked today, `origin/v2.3-tiles` was still at `78c3974` (Addendum 28), so the branch was four commits ahead of `origin`, not equal to it. They go up with this report's push.

**Today (7 Dec).** No job queued or running before the post-processing job. Working tree: the Addendum 30 and 31 reports, scripts and figures are still untracked (other sessions; not part of this directive, left as they are). No Addendum 32 script imports an untracked Addendum 30 or 31 module; the scoring reads the stored Addendum 31 table from its run directory and reproduces it.

**Barred layers.** No Addendum 32 script reads the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`.

**Where the repo and the directive differed.** Nothing that stops the work. The cell counts the directive gives are reproduced and asserted in code: 20,995 cells on the lidar's network, 196 removed by the rule at pass 0, A_min 692.52 m², k_s 4.8591.

## 3. The run

**Estimate printed first:** 12.7 h on 1 CPU for 21 passes (worst case 26.6 h without retries). The run used 5.3 core-hours of solves before it stopped.

**Table 1. Per pass.** "Kept" cells are also on the lidar's network; "gained" are not. Share changed is against the network of the pass before, both after the minimum-area rule.

| pass | heads by the rule | channel cells traced | removed by the minimum-area rule (inside the study area) | channel cells solved on (kept / gained) | upper ends | share changed | solve | Newton iterations | relative residual | mass-balance error | largest last update (m) | misfit inside the study area (m²) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | – | 20,995 | 196 (120) | 20,799 (20,799 / 0) | 113 | – | **accepted and flagged** | 18 | 1.9e-06 | +3.6e-05 | 2.9e-03 | 550.9 |
| 1 | 111 | 22,370 | 1,227 (624) | 21,143 (17,239 / 3,904) | 94 | 35.89% | converged (retry) | 7 | 1.3e-15 | -8.5e-13 | 8.7e-07 | 606.1 |
| 2 (stopped: the solve and its retry failed) | 149 | 23,574 | 1,309 (703) | 22,265 (17,480 / 4,785) | 108 | 25.80% | – | – | – | – | – | – |

**Table 2. Interior cells at the slope limit.** The bold column is L-2's measure.

| pass | study area: hillslope cells at the limit (share of interior hillslope cells) | study area: valley-floor cells at the limit (share of interior floor cells) | study area: all (share of interior cells) | domain: hillslope | domain: valley floor | domain: all |
|---|---|---|---|---|---|---|
| 0 | 7,370 (**0.39%**) | 6,265 (8.12%) | 13,635 (0.69%) | 11,837 (0.40%) | 6,502 (5.03%) | 18,339 (0.59%) |
| 1 | 14,018 (**0.74%**) | 11,924 (15.60%) | 25,942 (1.32%) | 25,252 (0.85%) | 14,323 (11.18%) | 39,575 (1.28%) |
| control (the lidar's network without the rule, Addendum 29) | 12,446 (**0.66%**) | 6,383 (8.27%) | 18,829 (0.96%) | 20,913 (0.71%) | 6,650 (5.14%) | 27,563 (0.89%) |

**Table 3. Every solve.** One retry per pass, only after a failed first solve; in a retry only the last rung (0.561321) is judged. "Accepted and flagged": not converged, relative residual at most 1 × 10⁻⁵ and mass-balance error at most 1 × 10⁻⁴.

| pass | attempt | S_c | start | outcome | Newton stop | iterations | relative residual | mass-balance error | largest last update (m) | interior cells at the limit | misfit (m²) | wall (s) | job |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 0.561321 | the previous pass's surface with the smooth correction | **accepted and flagged** | line search failed | 18 | 1.9e-06 | +3.6e-05 | 2.9e-03 | 0.59% | 550.9 | 1430 | 54692997 |
| 1 | 1 | 0.561321 | the previous pass's surface with the smooth correction | **failed** | line search failed | 17 | 8.3e-06 | +4.6e-03 | 5.8e-03 | 1.29% | 606.2 | 1303 | 54692997 |
| 1 | 2 | 0.65 | the previous pass's surface with the smooth correction (retry) | converged | tolerance met | 25 | 1.3e-15 | +4.3e-13 | 1.5e-09 | 0.96% | 639.9 | 1858 | 54692997 |
| 1 | 2 | 0.6 | the last iterate at S_c 0.65 | converged | tolerance met | 9 | 1.2e-15 | +1.0e-12 | 1.2e-08 | 1.11% | 617.6 | 664 | 54692997 |
| 1 | 2 | 0.58 | the last iterate at S_c 0.6 | converged | tolerance met | 7 | 1.2e-15 | +1.0e-12 | 5.4e-08 | 1.19% | 611.0 | 526 | 54692997 |
| 1 | 2 | 0.561321 | the last iterate at S_c 0.58 | converged | tolerance met | 7 | 1.3e-15 | -8.5e-13 | 8.7e-07 | 1.28% | 606.1 | 525 | 54692997 |
| 2 | 1 | 0.561321 | the previous pass's surface with the smooth correction | **failed** | line search failed | 43 | 1.5e-05 | -2.4e-03 | 4.6e-03 | 0.87% | 595.8 | 3292 | 54692997 |
| 2 | 2 | 0.65 | the previous pass's surface with the smooth correction (retry) | **failed** | cap of 60 reached | 60 | 6.5e-06 | +2.5e-04 | 1.2e-02 | 0.64% | 623.7 | 4673 | 54692997 |
| 2 | 2 | 0.6 | the last iterate at S_c 0.65 | **failed** | line search failed | 23 | 4.1e-06 | +3.8e-02 | 8.5e-03 | 0.71% | 605.1 | 1774 | 54692997 |
| 2 | 2 | 0.58 | the last iterate at S_c 0.6 | **failed** | line search failed | 22 | 7.6e-06 | +2.3e-03 | 9.4e-02 | 0.78% | 599.5 | 1680 | 54692997 |
| 2 | 2 | 0.561321 | the last iterate at S_c 0.58 | **failed** | line search failed | 17 | 2.1e-06 | +7.2e-03 | 3.8e-03 | 0.87% | 595.6 | 1267 | 54692997 |

Observations on the solves:

1. **Pass 0** stopped on the line search after 18 iterations at a relative residual of 1.9 × 10⁻⁶ and a mass-balance error of 3.6 × 10⁻⁵: inside both limits, accepted and flagged. It is the only flagged solve.
2. **Pass 1** failed its first solve (mass-balance error 4.6 × 10⁻³), then converged at every rung of the retry, to a residual of about 10⁻¹⁵. This network is close to the one the 1840 check could not converge on (21,143 cells here, 21,164 there); stepping S_c down from 0.65 is what made the difference.
3. **Pass 2** failed all five solves. The residuals are small (2 × 10⁻⁶ to 1.5 × 10⁻⁵) but the mass-balance errors are not (2.5 × 10⁻⁴ to 3.8 × 10⁻²). The last rung ended at a residual of 2.1 × 10⁻⁶ and a mass-balance error of 7.2 × 10⁻³, 72 times the limit. The first rung of the retry ran to the cap of 60; the others stopped on the line search.
4. The pass-2 failures cost 3.5 of the 5.3 core-hours.

**Added, not in the directive: a pseudo-transient solver** (`a32_ptc.py`; the first session tried it because Newton kept stopping on its line search near 10⁻⁶). It takes implicit time steps of the same discrete equations with the package's own residual and Jacobian, and lengthens the step as the residual falls; no package file is changed. Results:

- From the flagged pass-0 surface it converged in 24 steps (residual 8 × 10⁻¹⁶). The surface moved by at most 1.02 m, by more than 1 cm at 10,886 cells and more than 10 cm at 400; the misfit moved from 550.945 to 550.940 m², and the cells at the limit are the same count (18,339 over the domain).
- The whole loop repeated with it gave the same pass-1 and pass-2 networks (identical cell for cell, by hash), the same pass-1 misfit (606.114) and the same counts at the limit. Pass 0 converged; pass 1 converged on the retry, from the 0.60 rung.
- At pass 2 it failed sooner than Newton: from the carried start the residual rose at every trial step down to a time step under 1 yr, at every rung.

So the flag on pass 0 changes nothing that is reported, and the stop at pass 2 does not depend on which of the two solvers is used.

**Figure 1. Does the nonlinear model's own network settle?**

![Figure 1. Does the nonlinear model's own network settle?](figures/a32/fig1_does_the_network_settle.png)

*How to read.* Each panel shows one quantity for every pass of the self-consistent run of the nonlinear split model. In a pass the model finds its channel heads on its own current surface, removes channel cells with a drainage area under the minimum of 693 m², and is solved again on that network. Pass 0 is the lidar's network with the same minimum-area rule. Filled markers are solves that converged; open markers are solves accepted with a flag (not converged, but with a relative residual of at most 1e-5 and a mass-balance error of at most 1e-4). Top right: the dashed line is the 0.5 % line under which the network counts as settled. A grey cross is the network of the pass at which the run stopped, found and counted but with no accepted solve (top panels only). Bottom right: red is hillslope cells and blue is valley-floor cells; the red dashed line is the 1 % pass mark for hillslope cells; the dotted lines are the control (the lidar's network without the minimum-area rule).

*What it shows.* The run stopped at pass 2, whose solve and its one retry both failed the acceptance rule; the last solved pass is pass 1; the scored pass is pass 1. Channel cells: 20,799 at pass 0, 21,143 at the last solved pass, 22,265 on the network of the stopped pass (25.80 % changed) (solved range 20,799 to 21,143). Share changed at the last solved pass: 35.89 %. Misfit: 550.9 m² at pass 0, 606.1 m² at the scored pass (range 550.9 to 606.1). At the scored pass, inside the study area, 0.74 % of interior hillslope cells and 15.60 % of interior valley-floor cells (11,924 cells) are at the slope limit; the control has 0.66 % and 8.27 %. 1 of 2 solves were accepted with a flag.

## 4. Scoring, on the scored pass (pass 1)

The model's channel set is the network pass 1 was solved on (found by the head rule on the pass-0 surface, then the minimum-area rule), as Addendum 28 scored its self-consistent runs. Before the new row was measured, the scoring code reproduced the stored Addendum 29 rows and the stored Addendum 31 rows exactly (asserted). One descriptive row is added: the network the same rule finds on the pass-1 surface itself, which is the pass-2 network.

**Table 4. Classes at 876.3 m², upper hollow (flow version).** Fewer too high is better only down to the real landscape's count.

| model | too high | at the mapped head | within the fill | retreated | median p (m) | middle half of p | no channel within 300 m | too-high share less the real landscape's (5 m / 10 m / 15 m tolerance) |
|---|---|---|---|---|---|---|---|---|
| Real landscape through the same rule | **16** | 10 | 19 | 22 | -23 | -49 to +0 | 0 | – |
| AD model | **66** | 1 | 0 | 0 | +80 | +57 to +120 | 0 | +0.73 / **+0.75** / +0.79 |
| Linear split model, self-consistent, K and D held | **7** | 4 | 20 | 36 | -52 | -106 to -20 | 0 | -0.16 / **-0.13** / -0.10 |
| Nonlinear split model, one pass | **20** | 12 | 16 | 19 | -13 | -59 to +19 | 0 | +0.09 / **+0.06** / +0.07 |
| Nonlinear split model, self-consistent | **18** | 11 | 17 | 21 | -18 | -62 to +14 | 0 | +0.04 / **+0.03** / +0.04 |
| Nonlinear split model, self-consistent: the network found on the scored surface (descriptive) | **20** | 10 | 15 | 22 | -20 | -64 to +22 | 0 | +0.06 / **+0.06** / +0.09 |

**Table 5. Δ against the real landscape, hollow by hollow.** Within the band is better.

| model | hollows compared (left out) | median Δ (m) | middle half | within 5 m / higher / lower | within 10 m / higher / lower | within 15 m / higher / lower | one start above the head line, the other not |
|---|---|---|---|---|---|---|---|
| AD model | 67 (0) | +107 | +83 to +138 | 0 / 67 / 0 | 0 / 67 / 0 | 0 / 67 / 0 | 50 |
| Linear split model, self-consistent, K and D held | 67 (0) | -8 | -59 to +0 | 26 / 6 / 35 | 30 / 5 / 32 | 34 / 3 / 30 | 11 |
| Nonlinear split model, one pass | 67 (0) | +1 | -16 to +35 | 17 / 32 / 18 | 18 / 31 / 18 | 23 / 27 / 17 | 16 |
| Nonlinear split model, self-consistent | 67 (0) | +0 | -17 to +28 | 19 / 29 / 19 | 19 / 29 / 19 | 26 / 23 / 18 | 16 |
| Nonlinear split model, self-consistent: the network found on the scored surface (descriptive) | 67 (0) | +0 | -19 to +39 | 18 / 28 / 21 | 19 / 28 / 20 | 23 / 26 / 18 | 18 |

**Table 6. The same scoring on every network of the run.**

| pass | channel cells | too high / at head / within fill / retreated | median p (m) | median Δ (m) | within 5 / 10 / 15 m | no channel |
|---|---|---|---|---|---|---|
| 0 | 20,799 | 19 / 10 / 19 / 19 | -20 | +0 | 59 / 59 / 62 | 0 |
| 1 | 21,143 | 18 / 11 / 17 / 21 | -18 | +0 | 19 / 19 / 26 | 0 |
| 2 | 22,265 | 20 / 10 / 15 / 22 | -20 | +0 | 18 / 19 / 23 | 0 |

**Figure 2. Where does each model start relative to the real landscape in the same hollow?**

![Figure 2. Where does each model start relative to the real landscape in the same hollow?](figures/a32/fig2_delta_vs_real_landscape.png)

*How to read.* One row per model, one dot per hollow: how far the model's channel start is from the start that the same rule finds on the real lidar in the same hollow, so that the rule's own error cancels. Positive (right) means the model starts higher up the hollow. The thick bar under each row of dots is the middle half and the black tick the median; the green band is within 10 m, which is best. Every start uses the field threshold of 876 m² on both surfaces. The axis is linear; values beyond ±300 m are drawn at its edge. A start is measured as a flow length above the head line when the channel reaches up into the hollow and as a distance down the path otherwise, so Δ mixes the two where one start is above the line and the other below. The blue row is the nonlinear split model on the network of its scored pass, with the minimum-area rule.

*What it shows.* AD model: median +107 m (middle half +83 to +138), 0 of 67 within 10 m, 67 higher, 0 lower; Linear split model, self-consistent, K and D held: median -8 m (middle half -59 to +0), 30 of 67 within 10 m, 5 higher, 32 lower; Nonlinear split model, one pass: median +1 m (middle half -16 to +35), 18 of 67 within 10 m, 31 higher, 18 lower; Nonlinear split model, self-consistent: median +0 m (middle half -17 to +28), 19 of 67 within 10 m, 29 higher, 19 lower. Hollows where either has no channel within 300 m are left out (the counts say how many remain).

**Table 7. Area and slope at the channel starts (Addendum 31's rule, read on the lidar).**

| points | inside M&D's Table 1 band | below it | above it | inside the same-width band centred on the mapped heads | below it | above it | zero slope (under 0.005) | no channel within 300 m |
|---|---|---|---|---|---|---|---|---|
| The 67 mapped heads | 37 (0.55) | 28 | 2 | 48 (0.72) | 13 | 6 | 0 | 0 |
| Real landscape through the same rule | 51 (0.76) | 9 | 7 | 46 (0.69) | 3 | 18 | 1 | 0 |
| AD model | 2 (0.03) | 65 | 0 | 5 (0.07) | 62 | 0 | 0 | 0 |
| Linear split model, self-consistent, K and D held | 42 (0.63) | 10 | 15 | 33 (0.49) | 4 | 30 | 1 | 0 |
| Nonlinear split model, one pass | 39 (0.58) | 21 | 7 | 40 (0.60) | 11 | 16 | 1 | 0 |
| Nonlinear split model, self-consistent | 41 (0.61) | 18 | 8 | 42 (0.63) | 8 | 17 | 1 | 0 |
| Nonlinear split model, self-consistent (the network found on the scored surface) | 35 (0.52) | 22 | 10 | 39 (0.58) | 10 | 18 | 1 | 0 |

**Figure 4. Do its heads fall where the field heads do?**

![Figure 4. Do its heads fall where the field heads do?](figures/a32/fig4_area_slope.png)

*How to read.* Each panel plots drainage area (up) against local slope (across) at channel heads, as M&D's (1992) Fig. 4 does; both axes are logarithmic. The same background is in every panel: grey dots are the 63 field heads of M&D's (1989) Table 1; the grey band between the two lines is the range they define (lines of constant area × slope² through Table 1's 5th and 95th percentiles); orange open circles are the 67 mapped heads read on the 12 m lidar blocks. Filled coloured dots are the panel's own channel starts, one per hollow, read the same way on the lidar. Our lidar measurement reads lower than M&D's field measurement at the same heads (median area × slope² 894 against 1,500 m²), so the orange circles show where a correct head plots on our measurement. A model whose dots fall among the orange circles starts its channels where the field heads are, which is better; dots below and to the left of them are starts with too little area for their slope (too far upslope). The last panel is the new model, on the network of its scored pass; the other panels are Addendum 31's, unchanged. Starts on a flat of the filled surface (slope under 0.005) are drawn as triangles at the left edge (real landscape through the same rule 1; linear split model, self-consistent, K and D held 1; nonlinear split model, one pass 1; nonlinear split model, self-consistent 1).

*What it shows.* Inside M&D's Table 1 band (805 to 2,977 m²): mapped heads alone 37 of 67 (28 below, 2 above); real landscape through the same rule 51 of 67 (9 below, 7 above); AD model 2 of 67 (65 below, 0 above); linear split model, self-consistent, K and D held 42 of 67 (10 below, 15 above); nonlinear split model, one pass 39 of 67 (21 below, 7 above); nonlinear split model, self-consistent 41 of 67 (18 below, 8 above). Inside the band of the same width centred on the mapped heads' median (465 to 1,719 m²): mapped heads alone 48 (13 below, 6 above); real landscape through the same rule 46 (3 below, 18 above); AD model 5 (62 below, 0 above); linear split model, self-consistent, K and D held 33 (4 below, 30 above); nonlinear split model, one pass 40 (11 below, 16 above); nonlinear split model, self-consistent 42 (8 below, 17 above).

**Table 8. The 1 m drainage area at the upper ends of each network** (a channel cell that no channel cell drains into), inside the study area.

| network | upper ends (inside the study area) | 1 m D8 area at the upper ends inside the study area: median (m²) | middle half | share under 1.05 A_min |
|---|---|---|---|---|
| The 67 mapped heads (head cell, Addendum 28) | 67 | 729 | 246 to 4073 | – |
| Real landscape through the same rule | 114 (85) | 3999 | 1620 to 6753 | 12% |
| Linear split model, self-consistent, K and D held | 104 (58) | 6117 | 986 to 11228 | 16% |
| Nonlinear split model, one pass | 102 (67) | 885 | 411 to 4278 | 36% |
| Nonlinear split model, self-consistent | 94 (63) | 1777 | 870 to 5568 | 6% |
| the same, the network found on the scored surface | 108 (71) | 1697 | 822 to 3946 | 10% |
| pass 0 (the lidar's network with the minimum-area rule) | 113 (84) | 3828 | 2030 to 6625 | 0% |

**Figure 3. Where are its channels and the cells at the limit?**

![Figure 3. Where are its channels and the cells at the limit?](figures/a32/fig3_channels_and_limit_cells.png)

*How to read.* The Addendum 23 domain on the 1 m lidar hillshade (light from the upper left, north up); the black line is the M&D study area. The channel network is the one the nonlinear split model was solved on at its scored pass (pass 1): found by the head rule on the model's own previous surface, traced down the lidar's flow paths, less the cells with a drainage area under 693 m² (yellow, hillslope in the solve). Dark blue: channel cells also on the lidar's network. Cyan: channel cells the model gained. Red: interior hillslope cells held at the slope limit. Blue: the same on a valley floor (12 m slope under 0.10, joined to a channel of the lidar's network). Fewer red cells is better. Compare with Figure 1 of the 1840 report (the trimmed first-pass network).

*What it shows.* Network: 21,143 channel cells, 17,239 kept and 3,904 gained; 3,756 cells of the lidar's network are not in it; 1,227 cells removed by the minimum-area rule (624 inside the study area). The solve converged. Cells at the limit inside the study area: 25,942 (1.32% of interior cells), of them 14,018 hillslope (0.74% of interior hillslope cells) and 11,924 valley floor (15.60% of interior floor cells). Whole domain: 39,575 (1.28%), of them 25,252 hillslope (0.85%) and 14,323 valley floor (11.18%).

Observations:

1. **Classes barely differ from the one-pass model.** Too high 18 against 20; at the head 11 against 12; retreated 21 against 19. The three networks of this run give 19, 18 and 20 too high.
2. **Δ is centred but wide.** The median is 0 m and 19 hollows are within 10 m; 29 are higher and 19 lower by more than 10 m. All 19 within 10 m are also within 5 m: in 16 of them Δ is exactly 0, that is, the model's start is the real landscape's start. The linear self-consistent model has more hollows within 10 m (30) and a lower median (−8 m).
3. **Against the one-pass model, 11 hollows changed position** (3, 14, 17, 18, 34, 35, 46, 48, 56, 57, 64), by 4 to 154 m; every change is downslope. The other 56 are unchanged. That is the direction the planner expected from removing the steepest tips. The largest is hollow 14 (from at the head to 154 m below it).
4. **Area and slope.** 41 of 67 starts are inside M&D's Table 1 band (one-pass 39, real landscape 51, mapped heads 37), and 42 inside the same-width band centred on the mapped heads (one-pass 40, real landscape 46, mapped heads 48).
5. **Upper ends.** The network's upper ends inside the study area have a median 1 m drainage area of 1,777 m² (middle half 870 to 5,568); the mapped heads' head cells have 729 m² (246 to 4,073) and the one-pass network's upper ends 885 m². None is under A_min, by construction; 6 % are within 5 % of it (one-pass, without the rule: 36 %).
6. **On the map** the cells at the limit are compact patches: the trunk valley floor and the fan above it (the largest), and patches at the upper ends of several gained channels, inside and outside the study area. It looks like Figure 1 of the 1840 report.

## 5. The planner's expectations

| expectation | result | held |
|---|---|---|
| The minimum-area rule removes under 300 cells at pass 0 | 196 | yes |
| L-1 does not hold | does not hold | yes, but because the run stopped at pass 2, not because 20 passes failed to settle |
| The network size and classes stabilise within about 5 passes | not testable: two passes solved. Over the three networks found: 20,799, 21,143, 22,265 cells; too high 19, 18, 20 | not tested |
| L-2 holds | 0.74 % at the scored pass | yes (on a flagged pass) |
| L-3 does not hold | 18 of 67 against 16 | yes |
| Median Δ within ±15 m of the real landscape, a little lower than the one-pass model | +0 m against +1 m | yes |
| Some solves accepted and flagged | one (pass 0) | yes |
| Not stated: that the loop might be stopped by a failed solve | it was, at pass 2 | – |

## 6. What the evidence supports and where it is weak

**Observations.**

1. With the minimum-area rule the model has a converged solution on the first network it finds, with hillslope cells at the limit close to the control's (0.74 % against 0.66 % inside the study area; 0.85 % against 0.71 % over the domain).
2. The valley-floor cells at the limit do not respond to the rule: 11,924 inside the study area, the same count as on the trimmed and untrimmed first-pass networks of 3 Dec (11,924 and 11,920), against 6,383 for the control and 6,265 at pass 0.
3. The network is not close to settling after two passes: 35.9 % and then 25.8 % of cells change, and it grows (20,799, 21,143, 22,265 cells; 113, 94, 108 upper ends).
4. On the pass-2 network neither solver produced an acceptable solve from the carried start, with or without the S_c ladder.
5. The scoring of the pass-1 network is close to the one-pass model's in every measure.

**Interpretation.**

1. **L-2 holding is a statement about the first-pass network with the rule, not about a self-consistent model.** The scored pass is the 1840 check's network in all but 21 cells, now with a converged solve. It confirms that check's unconverged numbers (0.75 % there, 0.74 % here; floor cells identical). It is not evidence that a settled network would stay under 1 %.
2. **The row in Tables 4 to 8 is best read as "one pass with the minimum-area rule".** It differs from the Addendum 29 one-pass row by the rule and by pass 0 having the rule too. Calling it self-consistent would overstate it.
3. **Why pass 2 fails is not established.** The residuals are small while the mass-balance errors are large, and the pseudo-transient steps diverge from the carried start. That is what a start far from any solution, or a problem with no solution at this S_c on this network, would both look like; these runs do not tell them apart. Speculation, not tested: the carried start moves new channel cells by up to 69 m, and 4,785 of the pass-2 network's cells are gained (3,904 at pass 1). The 3 Dec check and pass 1 both show that a solve that stalls from one start can converge from another, so a failed solve here says little about whether a solution exists.

**Where this is weak.**

- One scored pass, flagged. L-1 was not given a fair test.
- The retry ladder is the directive's; no other start was tried at pass 2 with Newton (the rule allows one retry).
- The added solver is new code, checked only by its agreement with Newton at passes 0 and 1.
- Upper ends in Table 8 are network tips, which include tips made by the minimum-area rule's cut; they are not the head rule's seeds.
- Δ mixes a flow length above the head line with a path distance below it in 16 of 67 hollows.
- I did not look into why the valley floor is at the limit on the model's networks and not on the control.

## 7. Decisions needed

1. **How the nonlinear model appears in the paper's head comparison.** As run, there is no self-consistent nonlinear network. I recommend reporting the pass-1 row as "nonlinear split model, one pass, with the minimum-area rule" beside the linear self-consistent row, and saying that the loop could not be continued. Its scoring is nearly the same as the existing one-pass row.
2. **Whether to try to get past pass 2, and how.** Options, none run: (a) a different start for pass 2, for instance adding the gained channel cells in stages so each solve starts near a solution; (b) a longer ladder starting above 0.65; (c) loosening the mass-balance limit, which I do not recommend, since the pass-2 iterates miss it by a factor of 2 to 400. Option (a) is the one I would try first; a pilot on the pass-2 network is about 2 to 4 core-hours.
3. **The valley floor.** 15.6 % of interior floor cells inside the study area are at the limit on the model's network, about twice the control's share, and the minimum-area rule does not touch them. Say if this needs its own check before the model is used further.
4. **The added pseudo-transient solver.** It is in this addendum's scripts only. Say if it should be kept as a tool for later addenda or dropped.
5. **Addenda 30 and 31** are still untracked in the working tree. Say if they should be committed.

## 8. Appendices

### A. Rules and verdicts

Rules were fixed in `a32_common.py` on 4 Dec before any result.

| reading | rule | value | verdict |
|---|---|---|---|
| **L-1** | the run settles (under 0.5 % of network cells change in a pass) or cycles with period at most 3, within 20 passes | stopped at pass 2 (solve and retry failed); changes 35.89 % and 25.80 % | **does not hold** |
| **L-2** | at the scored pass, inside the study area, interior hillslope cells at the limit at most 1.0 % of interior hillslope cells | 0.74 % (control 0.66 %); valley floor 15.60 % (control 8.27 %) | **holds**, on a flagged pass |
| **L-3** | too-high share at least 0.3 above the real landscape's (16 of 67) | 18 of 67 (+0.03; +0.04 at 5 m and at 15 m) | **does not hold** |
| **P-2** | descriptive: median Δ and the count within 10 m | +0 m; 19 of 67 (within 5 m 19, within 15 m 26) | no pass mark |

L-3's "robust" is judged on the three tolerances with the flow version only; the geometric version was not recomputed.

### B. Figures

All four were rendered and looked at. Figure 1 was changed after the first render: its caption said the run stopped at pass 1 and printed a status code; it now says pass 2 in plain words and shows the pass-2 network (size and share changed) as a grey cross. No number changed. Figures 2 to 4 are as first rendered. Files in `reports/v2/figures/a32/`.

### C. Per-hollow table

| hollow | real landscape p (m) | nonlinear one-pass p | nonlinear self-consistent p | class | Δ against the real landscape (m) | linear self-consistent Δ | nonlinear one-pass Δ |
|---|---|---|---|---|---|---|---|
| 1 | -11 | +22 | +22 | too high | +33 | +0 | +33 |
| 2 | +28 | +42 | +42 | too high | +14 | +0 | +14 |
| 3 | -5 | +19 | +14 | too high | +19 | +0 | +24 |
| 4 | -81 | -81 | -81 | retreated | +0 | -63 | +0 |
| 5 | -33 | -77 | -77 | retreated | -45 | -45 | -45 |
| 6 | +0 | +45 | +45 | too high | +45 | +0 | +45 |
| 7 | -23 | -133 | -133 | retreated | -110 | -110 | -110 |
| 8 | -46 | -7 | -7 | at the head | +39 | +11 | +39 |
| 9 | -20 | -20 | -20 | within the fill | +0 | +0 | +0 |
| 10 | +66 | +78 | +78 | too high | +12 | -3 | +12 |
| 11 | -13 | -13 | -13 | within the fill | +0 | +0 | +0 |
| 12 | -9 | +22 | +22 | too high | +31 | +0 | +31 |
| 13 | -36 | -32 | -32 | within the fill | +4 | +0 | +4 |
| 14 | -154 | +0 | -154 | retreated | +0 | +0 | +154 |
| 15 | +140 | +26 | +26 | too high | -114 | -194 | -114 |
| 16 | -62 | -107 | -107 | retreated | -45 | -45 | -45 |
| 17 | +43 | +102 | +84 | too high | +41 | +2 | +59 |
| 18 | +23 | +47 | +38 | too high | +15 | +4 | +24 |
| 19 | +44 | +45 | +45 | too high | +1 | -20 | +1 |
| 20 | -33 | -18 | -18 | within the fill | +15 | -67 | +15 |
| 21 | +0 | +55 | +55 | too high | +55 | +27 | +55 |
| 22 | +22 | +37 | +37 | too high | +15 | -97 | +15 |
| 23 | +34 | -96 | -96 | retreated | -130 | -130 | -130 |
| 24 | -38 | -60 | -60 | retreated | -21 | -21 | -21 |
| 25 | -27 | -27 | -27 | within the fill | +0 | -55 | +0 |
| 26 | -108 | -108 | -108 | retreated | +0 | +0 | +0 |
| 27 | -36 | -36 | -36 | retreated | +0 | -142 | +0 |
| 28 | -55 | -55 | -55 | retreated | +0 | +0 | +0 |
| 29 | -32 | -196 | -196 | retreated | -164 | -240 | -164 |
| 30 | -32 | -150 | -150 | retreated | -118 | -195 | -118 |
| 31 | +13 | +13 | +13 | too high | +0 | -178 | +0 |
| 32 | +33 | -76 | -76 | retreated | -110 | -68 | -110 |
| 33 | -43 | -20 | -20 | within the fill | +23 | +6 | +23 |
| 34 | -7 | -103 | -137 | retreated | -130 | -151 | -96 |
| 35 | +13 | +22 | -4 | at the head | -17 | -42 | +9 |
| 36 | -20 | +37 | +37 | too high | +57 | -33 | +57 |
| 37 | -133 | -94 | -94 | retreated | +40 | +0 | +40 |
| 38 | -93 | -52 | -52 | within the fill | +41 | +0 | +41 |
| 39 | -9 | -122 | -122 | retreated | -113 | -14 | -113 |
| 40 | +0 | +26 | +26 | too high | +26 | -173 | +26 |
| 41 | -14 | +38 | +38 | too high | +52 | +0 | +52 |
| 42 | -4 | -4 | -4 | at the head | +0 | -8 | +0 |
| 43 | -52 | -83 | -83 | within the fill | -31 | -101 | -31 |
| 44 | +0 | +0 | +0 | at the head | +0 | -123 | +0 |
| 45 | +38 | -3 | -3 | at the head | -41 | -79 | -41 |
| 46 | -105 | -60 | -64 | within the fill | +41 | +0 | +45 |
| 47 | -21 | -21 | -21 | within the fill | +0 | -34 | +0 |
| 48 | +20 | +57 | +32 | too high | +12 | -44 | +37 |
| 49 | -57 | -57 | -57 | retreated | +0 | +0 | +0 |
| 50 | -33 | -16 | -16 | within the fill | +17 | -6 | +17 |
| 51 | -32 | -32 | -32 | within the fill | +0 | +0 | +0 |
| 52 | +90 | -38 | -38 | retreated | -128 | -152 | -128 |
| 53 | -46 | +0 | +0 | at the head | +46 | -10 | +46 |
| 54 | -130 | +19 | +19 | too high | +149 | +130 | +149 |
| 55 | -104 | -121 | -121 | retreated | -17 | -17 | -17 |
| 56 | -53 | -8 | -18 | within the fill | +35 | +4 | +45 |
| 57 | -93 | -7 | -25 | within the fill | +67 | +67 | +85 |
| 58 | +20 | -48 | -48 | retreated | -68 | -36 | -68 |
| 59 | -121 | -12 | -12 | within the fill | +109 | +11 | +109 |
| 60 | -13 | +0 | +0 | at the head | +13 | -31 | +13 |
| 61 | -32 | -59 | -59 | within the fill | -27 | -27 | -27 |
| 62 | -28 | -3 | -3 | at the head | +25 | +1 | +25 |
| 63 | -24 | -24 | -24 | within the fill | +0 | +0 | +0 |
| 64 | -8 | +10 | -4 | at the head | +4 | -13 | +18 |
| 65 | -85 | -85 | -85 | retreated | +0 | +0 | +0 |
| 66 | +13 | -1 | -1 | at the head | -15 | +0 | -15 |
| 67 | -139 | +0 | +0 | at the head | +139 | +0 | +139 |

### D. Run ids and files

- This addendum: `20261204T162808Z_a32_ttv_nonlinear_selfconsistent` (`loop/` `NLS.json`, one row per solve in `NLS_rows.parquet`, every network before and after the rule, the surfaces of passes 0 and 1, cells at the limit; the same with prefix `NLP` for the added solver's loop; `ptc/` the pass-0 test of the added solver; `score/` `score.json`, `per_hollow.parquet`, `bands.json`, `points.parquet`; `post/` `tables.md`, `captions.json`, `control.json`).
- Read from earlier runs: Addendum 29 (stored scoring, the control's cells at the limit), Addendum 31 `20261203T190125Z_a31_ttv_fig4_area_slope` (band table), Addendum 28 (field geometry, channel masks), Addendum 27 (head rule), Addendum 26 (start surface A1 at S_c 0.561321), Addendum 23 (domain, lidar network).
- Scripts: `reports/v2/scripts/a32_common.py`, `a32_loop.py`, `a32_ptc.py`, `a32_score.py`, `a32_figs.py`, `a32_tables.py`.

### E. Slurm accounting

All on `serc`, no account flag, at most 2 CPUs at once.

| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |
|---|---|---|---|---|---|---|---|---|
| 54692838 | a32_tests_start | COMPLETED | 00:04:08 | 01:00:00 | 2 | 0.138 | 1.2 GB | ruff, mypy, full test suite at the start of work |
| 54692997 | a32_loop | COMPLETED | 05:18:16 | 25:00:00 | 1 | 5.304 | 14.5 GB | the directive's run (estimate 12.7 h; stopped at pass 2) |
| 54699336 | a32_ptc0 | COMPLETED | 00:31:39 | 02:30:00 | 1 | 0.528 | 14.3 GB | added: pseudo-transient solver on the pass-0 network (estimate 1.3 h worst case) |
| 54705075 | a32_loop_ptc | COMPLETED | 04:47:29 | 24:00:00 | 1 | 4.791 | 14.7 GB | added: the same loop with the pseudo-transient solver (estimate 12.7 h; stopped at pass 2) |
| 55034218 | a32_post | COMPLETED | 00:01:55 | 00:20:00 | 2 | 0.064 | 1.9 GB | scoring, four figures, tables (estimate 10 min; 7 Dec) |

Core-hours: **10.83**, of which the directive's loop 5.30 and the added solver 5.32. Guard 40. Figure 1 was re-rendered on a login node from the stored JSON (a few seconds, no array work).

### F. Every choice made

Items 1 to 9 were fixed in the code on 4 Dec before any result; 10 to 14 are the first session's additions during the run; 15 to 18 are mine on 7 Dec.

1. **A_min** = (k_s / S_c)^(1/m) with k_s = U / K₀ from the Addendum 23 record; asserted 692.5 ± 1 m². The rule removes every channel cell whose Addendum 23 1 m lidar D8 area is under it; the result is checked to be closed downstream.
2. **Share changed** = cells that differ between this pass's network and the previous one (both after the rule) ÷ the previous network's cells.
3. **Settled** under 0.5 % at a pass of at least 1; **cycle**: within 0.5 % of the network of a pass at least two back.
4. **Converged** by the package's test (relative residual at most 10⁻¹⁰ and largest update at most 10⁻⁶ m); **accepted and flagged** and **failed** as the directive says.
5. **Start of a solve**: the previous pass's surface as stored plus Addendum 28's smooth correction; cells that leave the network keep their elevation.
6. **Retry**: from the same start, S_c 0.65, 0.60, 0.58, 0.561321, each from the last iterate of the one before whatever its outcome; only the last is judged.
7. **Interior cell, cell at the limit**: the Addendum 29 pilot's. **Valley floor**: the 1605 report's rule, on the lidar with the lidar's untrimmed network.
8. **Scored pass when the run stops on a failed solve**: the last solved pass, flagged (Addendum 28's "else the last, flagged").
9. **The model's channel set for scoring**: the network the scored surface was solved on.
10. **The pseudo-transient solver** was added after pass 0 was flagged: first time step 10⁴ yr in the pass-0 test and 10 yr in the loop, growth capped at 10 × per step, a step rejected if it raises the residual more than 2 ×, stop when the step falls under 1 yr.
11. **Its loop (code NLP)** uses the same rules, cap and ladder as the directive's.
12. **The directive's run (code NLS) is the one scored**; the added loop is reported in section 3 only.
13. **The next-network row** (the network found on the scored surface) is descriptive.
14. **Upper ends** (Table 8): channel cells that no channel cell drains into, on the lidar's 1 m D8.
15. **Figure 1**: the stopped pass shown as a grey cross; caption in plain words.
16. **Solver stop codes** in Table 3 written in words.
17. **Addenda 30 and 31 left untracked**; only Addendum 32 files are committed with this report.
18. **The push** carries the four earlier local commits (Addendum 29 and the three quick checks) with this one.
