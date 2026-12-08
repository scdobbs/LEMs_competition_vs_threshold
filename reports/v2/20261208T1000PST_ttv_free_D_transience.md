# Tennessee Valley: does the nonlinear split model recover D, and is the hillslope form transience? (Addendum 34)

Directive: `reports/directives/2026-12-07T1015PST_v2_addendum_34_ttv_free_D_and_transience.md`. Branch `v2.3-tiles`. Nothing merged, nothing tagged. No package change.
Run directory: `$GROUP_HOME/lemcvt_results/20261207T221048Z_a34_ttv_free_D_transience/`.

Names used here. **Nonlinear split model**: channels fixed on the lidar's network, hillslopes with the nonlinear flux law (flux form, tangent clip), U = 65 m/Myr, K = K₀. **Misfit**: the mean squared elevation error inside the M&D study area, in m²; lower is better. **At the limit**: a hillslope cell whose slope is above 0.99 S_c, where the clip acts. **S_c,1%**: at one D, the lowest critical slope on the ladder with a converged solve and at most 1 % of interior hillslope cells of the study area (valley floor excluded) at the limit; this is the primary fit. **S_c,best**: at one D, the converged ladder solve with the lowest misfit, whatever its share at the limit. **Field D**: 0.0025 m²/yr. **Transient linear form**: a 1D hillslope with linear transport, steady at 35 m/Myr, whose channel then lowers at 65 m/Myr. **Nonlinear steady form**: the 1D steady hillslope under the nonlinear law.

## 1. Summary

1. **D-1, the elevations pick out a D: does not hold.** At S_c,1% the misfit is lowest at D = 0.0030 m²/yr (543.5 m²), and every ladder D from 0.0015 to 0.0065 is within 5 % of it: a factor of 4.3 against the factor of 2 allowed. From 0.0020 to 0.0050 the misfit changes by 1.2 %.
2. **D-2, the best D is near a field value: (a) holds, (b) does not.** 0.0030 is 1.2 × the field D of 0.0025 and 0.65 × the scaled value 0.0046. With D-1 failing this says little: both 0.0025 (misfit 1.004 × the lowest) and 0.0050 (1.012 ×) are inside the flat part.
3. **The minimum is made by the 1 % rule, not by the misfit.** At S_c,best the misfit keeps falling to the top of the ladder: 507.6 m² at D = 0.0100 with S_c = 1.00, with no cell at the limit. Left free, the elevations prefer a large D and almost no nonlinearity.
4. **T-1, a transient linear hillslope never looks like a nonlinear steady one: holds.** At the median hillslope length of 143 m the closest the two shapes come is 12.2 % of relief (2 % needed for T-1 to fail); 9.4 % at half that length and 14.3 % at twice.
5. **T-2, which form the lidar's hillslopes follow: nonlinear steady on 30 of 30 profiles, transient linear on 0.** Median RMS 0.81 m (1.9 % of relief) against 82 m (187 %). With the transient's relief also set free (added), nonlinear is better on 29 of 30 and the transient's median RMS is 2.40 m (6.2 %).
6. **The check passed.** At D = 0.0025, S_c 0.561321 gives 0.8941 % at the limit by Addendum 26's rule and a misfit of 550.60 m² (0.89 % and 550.6 expected).
7. **K is within 10 % of K₀ but the misfit is more sensitive to K than to D.** With D = 0.0030 and S_c = 0.52 held, the fitted K is 0.93 × K₀ and the misfit falls from 543.5 to about 496 m² (9 % lower): more than the whole change across the factor of 4.3 in D.
8. **Crests.** At the best D the model's crest curvature on its own crests is 1.44 × the lidar's (1.73 × at the Addendum 26 fit).
9. **Cost.** Part A used 48.3 core-hours of the 60 allowed (169 solves, 101 converged); the directive expected 15 to 30. Part B took seconds. A further 1.3 core-hours went on a solve cut off by a job's time limit and run again (section 2).

## 2. State check

- `v2.3-tiles` equalled `origin/v2.3-tiles` at `5372988` at the start. The Addendum 32 and 33 reports and the two Addendum 33 follow-ups were committed. I changed none of their files.
- The start-of-work test job (55067879) passed on `serc`: ruff clean, mypy clean, 293 tests passed.
- No Addendum 34 script, job or run directory existed at the start. My memory notes from the Addendum 33 session said Addendum 34 belonged to another agent; I found no trace of such work and ran it at Steve's request.
- Left as found and not in my commit: an uncommitted change to `reports/v2/scripts/a33_figs.py` with untracked `figures/a33/fig6` to `fig8` (another session's work), the untracked Addendum 30 and 31 files, and loose files in the repo root.
- **Two sessions.** The session that ran the work ended on the evening of 7 December with this report drafted and one ladder job (D = 0.0010) still running. That job reached its 9 hour limit during its last step, S_c 0.45; its 14 finished solves were kept. A second session on 8 December ran that one solve (job 55170627), made the profile, figures and tables again, checked the draft against the final data and corrected it where the two late solves had made it wrong, then committed and pushed.
- Nothing reads the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`.
- **Where the repo and the directive differed:** nothing that stops the work. Two points needed a choice. (i) The directive's ladder has S_c 0.56, not 0.561321, so the check cannot be read from the ladder; I added one solve at 0.561321 at D = 0.0025, started from the 0.58 surface as in the Addendum 29 pilot, kept off the ladder. (ii) The printed estimate was 50 core-hours (165 solves at the pilot's 1,100 s), above the directive's 15 to 30 but under the 60 core-hour guard; I ran it and told Steve at submission.
- The mask N0 has 20,995 cells (asserted in every job). The D = 0.0025 ladder reproduced the Addendum 29 pilot's ten solves to the printed digits before going below S_c 0.56.

## 3. Part A: D free on the lidar's network

### 3.1 What was run

Eleven values of D, one job each. At each D the critical slope steps down the ladder 1.00, 0.90, 0.80, 0.75, 0.70, 0.65, 0.62, 0.60, 0.58, 0.56, 0.54, 0.52, 0.50, 0.48, 0.45, each solve starting from the last converged surface at that D, the first from the Addendum 26 surface; Newton cap 60. Every solve is in Appendix C.

**Observations on the solves.**

- 101 of 169 solves converged. Of the 68 ladder solves that did not converge, 66 stopped on a failed line search, with mass-balance errors of 10⁻⁶ to 5 × 10⁻²; converged solves are below 10⁻¹¹. The other two ran to the cap of 60: D = 0.0010 at S_c 0.48 (mass-balance error 0.30) and at S_c 0.45 (5.8, with 64 % of hillslope cells at the limit). Those two are not near a solution and their misfits and shares should not be read.
- S_c 1.00 converged at every D. S_c 0.90 and 0.80 converged at no D, as in the Addendum 29 pilot. Below that the pattern differs by D: D = 0.0035 and 0.0040 have no converged solve between 0.70 and 0.52; D = 0.0080 and 0.0100 none between 1.00 and 0.65.
- **D = 0.0010 is not resolved.** It converged only at S_c 1.00, 0.75 and 0.70. Its S_c,1% entry (0.70, misfit 708 m²) is where the solver stopped converging, not where the 1 % rule binds. Its unconverged solves reach 1 % at the limit between S_c 0.58 and 0.56 with misfits of 580 to 593 m², so the true value is probably near 590 m², still outside the 5 % range (570.7 m²). The verdicts do not depend on it.
- At D = 0.0025 and 0.0030 the S_c 0.50 solve did not converge; its share at the limit was 1.03 % and 1.01 %, so it would probably not have qualified. S_c,1% is 0.52 there and 0.50 at every D from 0.0035 up, where the share at 0.50 is 0.98 to 0.99 %. The 1 % rule is nearly binding between two ladder steps over this whole range.

### 3.2 The misfit profile

**Table 1. Misfit against D.** "÷ the lowest" is the misfit at S_c,1% divided by the lowest such misfit (543.5 m²); values at or below 1.05 count as within 5 %.

| D (m²/yr) | ladder solves converged | S_c,1% | misfit at S_c,1% (m²) | ÷ the lowest | share at the limit there | S_c,1% by Addendum 26's rule | S_c,best | misfit at S_c,best (m²) | share at the limit there |
|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 3 of 15 | 0.7 | 708.3 | 1.303 | 0.50 % | 0.7 | 0.7 | 708.3 | 0.50 % |
| 0.0015 | 10 of 15 | 0.54 | 559.6 | 1.030 | 0.91 % | 0.58 | 0.48 | 550.1 | 1.39 % |
| 0.002 | 10 of 15 | 0.52 | 549.2 | 1.011 | 0.92 % | 0.56 | 0.48 | 548.6 | 1.25 % |
| 0.0025 | 9 of 15 | 0.52 | 545.7 | 1.004 | 0.88 % | 0.56 | 0.52 | 545.7 | 0.88 % |
| 0.003 | 8 of 15 | 0.52 | 543.5 | 1.000 | 0.86 % | 0.56 | 0.54 | 543.5 | 0.75 % |
| 0.0035 | 7 of 15 | 0.5 | 545.2 | 1.003 | 0.99 % | 0.7 | 0.52 | 542.4 | 0.85 % |
| 0.004 | 7 of 15 | 0.5 | 546.1 | 1.005 | 0.99 % | 0.7 | 0.52 | 542.3 | 0.84 % |
| 0.005 | 11 of 15 | 0.5 | 549.9 | 1.012 | 0.98 % | 0.56 | 0.62 | 534.0 | 0.35 % |
| 0.0065 | 10 of 15 | 0.5 | 559.5 | 1.029 | 0.98 % | 0.56 | 0.7 | 526.5 | 0.22 % |
| 0.008 | 11 of 15 | 0.5 | 572.3 | 1.053 | 0.98 % | 0.54 | 1 | 524.9 | 0.00 % |
| 0.01 | 11 of 15 | 0.5 | 592.7 | 1.091 | 0.98 % | 0.54 | 1 | 507.6 | 0.00 % |

**Figure 1. Do the elevations pick out a D?**

![Figure 1. Do the elevations pick out a D?](figures/a34/fig1_misfit_against_D.png)

*How to read.* Each point is one value of D at which the nonlinear split model was solved on the lidar's channel network, with U = 65 m/Myr and K = K₀ held and the critical slope S_c stepped down a ladder from 1.00 to 0.45. The D axis is logarithmic in all three panels. Left: the misfit of the model's elevations; lower is better. Filled red circles use S_c,1%, the fitting rule of the original fit; open squares use the S_c with the lowest misfit on the ladder. A D is picked out if the red curve has a clear minimum: the dotted red line is 5 % above its lowest point, and the values of D under that line are the ones the elevations cannot tell apart. The green and purple lines mark the two values the field D could take. Middle: the S_c that goes with each point. Right: for the open squares, the share of hillslope cells at the slope limit; the dotted line is the 1 % rule.

*What it shows.* At S_c,1% the misfit is lowest at D = 0.003 m²/yr (543.5 m², S_c 0.52); the ladder values of D within 5 % of that are 0.0015 to 0.0065 (a factor of 4.33). Misfit at S_c,1% by D: 0.001: 708.3 (S_c 0.7), 0.0015: 559.6 (S_c 0.54), 0.002: 549.2 (S_c 0.52), 0.0025: 545.7 (S_c 0.52), 0.003: 543.5 (S_c 0.52), 0.0035: 545.2 (S_c 0.5), 0.004: 546.1 (S_c 0.5), 0.005: 549.9 (S_c 0.5), 0.0065: 559.5 (S_c 0.5), 0.008: 572.3 (S_c 0.5), 0.01: 592.7 (S_c 0.5). At S_c,best the misfit is lowest at D = 0.01 (507.6 m²). By D, S_c,best and its share at the limit: 0.001: 708.3 m² (S_c 0.7, 0.50 %), 0.0015: 550.1 m² (S_c 0.48, 1.39 %), 0.002: 548.6 m² (S_c 0.48, 1.25 %), 0.0025: 545.7 m² (S_c 0.52, 0.88 %), 0.003: 543.5 m² (S_c 0.54, 0.75 %), 0.0035: 542.4 m² (S_c 0.52, 0.85 %), 0.004: 542.3 m² (S_c 0.52, 0.84 %), 0.005: 534.0 m² (S_c 0.62, 0.35 %), 0.0065: 526.5 m² (S_c 0.7, 0.22 %), 0.008: 524.9 m² (S_c 1, 0.00 %), 0.01: 507.6 m² (S_c 1, 0.00 %).

**Observations.**

- **Best D at S_c,1%: 0.0030 m²/yr**, S_c 0.52, misfit 543.5 m². **Range within 5 %: 0.0015 to 0.0065**, closed at both ends (0.0010 and 0.0080 are outside), a factor of 4.3.
- **D/U** at the best D is 46.2 m. At a lowering rate of 35 m/Myr the same D/U is **D = 0.0016 m²/yr**. The range 0.0015 to 0.0065 at 65 m/Myr is 0.0008 to 0.0035 at 35 m/Myr.
- **S_c,1% falls as D rises**, but only from 0.54 (D = 0.0015) to 0.50 (D ≥ 0.0035), which is two ladder steps.
- **At a fixed S_c the misfit's trend with S_c reverses with D.** At D ≤ 0.0030 the misfit falls as S_c is lowered, down to about 0.52. At D = 0.0050 it is lowest at S_c 0.62; at 0.0065, at 0.70; at 0.0080 and 0.0100, at 1.00.
- **At S_c,best the profile has no interior minimum.** It falls from 550 m² at D = 0.0015 to 507.6 m² at D = 0.0100 and is still falling at the top of the ladder.
- **By Addendum 26's rule** (every interior hillslope cell of the domain) the S_c,1% values are 0.54 to 0.58 and the lowest misfit is at D = 0.0050 (537.3 m²). The entries at D = 0.0035 and 0.0040 under that rule are solver gaps (S_c 0.70), so this column is not a clean profile.

### 3.3 Crests

Method of Addendum 27 part A: each surface's own crest set, the 11 m crest curvature, the median over crest cells inside the study area. The lidar value and the Addendum 27 ratio of 1.726 at the Addendum 26 fit were reproduced exactly before the new rows were read.

| surface | crest cells (own crests, study area) | 11 m crest curvature, median (1/m) | 68 % interval | ÷ the lidar's | curvature ÷ (U / D) |
|---|---|---|---|---|---|
| Real landscape (lidar) | 1,654 | 0.01378 | 0.01317 to 0.01451 | 1.00 |  |
| Nonlinear split model at the best D 0.003, S_c 0.52 | 1,611 | 0.01990 | 0.01680 to 0.02047 | 1.44 | 0.92 |
| Nonlinear split model at D 0.0025, S_c 0.52 | 1,662 | 0.02350 | 0.02018 to 0.02414 | 1.70 | 0.90 |
| Nonlinear split model at D 0.0025, S_c 0.561321 (the Addendum 26 fit, solved again here) | 1,569 | 0.02380 | 0.02133 to 0.02447 | 1.73 | 0.92 |

At the best D the model's crests are 1.44 × as sharp as the lidar's. The model's crest curvature is 0.90 to 0.92 of U/D on all three model surfaces.

### 3.4 K check

D = 0.0030 and S_c = 0.52 held; K/K₀ stepped by 0.05 each way from 1.0 while the misfit fell, each solve from the previous surface carried to the new channel elevations.

| K ÷ K₀ | converged | Newton iterations | misfit (m²) | mass-balance error | time (s) |
|---|---|---|---|---|---|
| 0.9 | yes | 10 | 508.1 | -1.0e-13 | 748 |
| 0.95 | yes | 13 | 498.5 | +1.2e-13 | 970 |
| 1.05 | yes | 10 | 628.3 | +3.0e-13 | 745 |
| 1 (the ladder's solve) | yes | | 543.5 | | |

The parabola through the three lowest points has its vertex at **K/K₀ = 0.93** (misfit about 496 m² there). That is within 10 % of K₀. The misfit is steeply asymmetric: 16 % higher at 1.05 and 8 % lower at 0.95.

## 4. Part B: is the nonlinear form transience?

### 4.1 The lidar's ridge-to-channel length

From Addendum 25's crest cells inside the study area (1,569), the lidar's 1 m steepest descent to the first cell of the lidar's network. 22 paths were shorter than 40 m, 457 longer than 200 m and 70 came within 5 m of a road, leaving 1,020. **Median length 142.7 m** (middle half 106.3 to 163.7 m); median relief 40.7 m; median mean slope 0.30.

### 4.2 The 1D comparison

**Figure 2. Does a transient linear hillslope look like a nonlinear steady one?**

![Figure 2. Does a transient linear hillslope look like a nonlinear steady one?](figures/a34/fig2_transient_linear_vs_nonlinear_steady.png)

*How to read.* A one-dimensional hillslope from a divide (left end) to a channel (right end). Red: the steady profile under nonlinear transport. Dotted grey: the steady profile under linear transport at the ridgetop rate, 35 m/Myr, which is where the transient starts. Blue, light to dark: the linear hillslope 100, 500 and 2,000 kyr after the channel's lowering rate rises to 65 m/Myr. Dashed black: where the transient ends. Left: every profile divided by its own relief, so that only shape is compared; the two linear steady profiles are the same parabola here and lie on top of each other. Middle: the same profiles in metres. Right: the RMS difference between the transient and the red profile in the left panel's units, against time, for three hillslope lengths; the time axis is logarithmic; lower means the two shapes are more alike, and the dotted line is the 2 % level of reading T-1.

*What it shows.* At the median hillslope length of 143 m the transient linear profile is never closer to the nonlinear steady profile than 12.2 % of relief (at 0 kyr), against the 2 % line; at 0.5 × and 2 × that length the closest approaches are 9.4 % and 14.3 %. Relief at 143 m: nonlinear steady 63 m; linear steady 143 m at 35 m/Myr and 266 m at 65 m/Myr; the transient reaches within 1 % of its new steady state after 12.8 Myr. Mean slope of the lower half: nonlinear 0.51; transient 1.50 at the start, 1.70 at 500 kyr, 2.76 at the end. Crest curvature × D: nonlinear 65 m/Myr; transient 35 at the start, 35 at 500 kyr, 64 m/Myr at the end (for linear transport this equals the crest's lowering rate). With Part A's best D the closest approach at 143 m is 11.8 %.

**Table 4. The forms compared.** RMS differences are between relief-normalised profiles, as a share of relief.

| hillslope length | form | relief (m) | mean slope of the lower half | crest curvature × D (m/Myr) | closest transient time | RMS difference at the closest time | at the start | at the new steady state |
|---|---|---|---|---|---|---|---|---|
| 72 m | Nonlinear steady state, D 0.0025 m²/yr, S_c 0.561 | 26.6 | 0.457 | 64.9 | 0 kyr | 9.4 % | 9.4 % | 9.4 % |
| 72 m | Nonlinear steady state, Part A's best D 0.003 m²/yr, S_c 0.52 | 23.8 | 0.414 | 64.9 | 0 kyr | 8.9 % | 8.9 % | 9.0 % |
| 72 m | Linear steady state at 35 m/Myr | 36.3 | 0.756 | 35.0 | | | | |
| 72 m | Linear steady state at 65 m/Myr | 67.4 | 1.404 | 65.0 | | | | |
| 143 m | Nonlinear steady state, D 0.0025 m²/yr, S_c 0.561 | 62.5 | 0.506 | 64.9 | 0 kyr | 12.2 % | 12.2 % | 12.2 % |
| 143 m | Nonlinear steady state, Part A's best D 0.003 m²/yr, S_c 0.52 | 56.7 | 0.463 | 64.9 | 0 kyr | 11.8 % | 11.8 % | 11.9 % |
| 143 m | Linear steady state at 35 m/Myr | 143.1 | 1.502 | 35.0 | | | | |
| 143 m | Linear steady state at 65 m/Myr | 265.8 | 2.789 | 65.0 | | | | |
| 286 m | Nonlinear steady state, D 0.0025 m²/yr, S_c 0.561 | 138.7 | 0.533 | 64.9 | 0 kyr | 14.3 % | 14.3 % | 14.4 % |
| 286 m | Nonlinear steady state, Part A's best D 0.003 m²/yr, S_c 0.52 | 126.9 | 0.491 | 64.9 | 0 kyr | 14.1 % | 14.1 % | 14.1 % |
| 286 m | Linear steady state at 35 m/Myr | 572.6 | 3.003 | 35.0 | | | | |
| 286 m | Linear steady state at 65 m/Myr | 1063.3 | 5.577 | 65.0 | | | | |

**Table 5. The transient through time.**

| hillslope length | time after the rise | relief (m) | mean slope of the lower half | crest curvature × D (m/Myr) | crest lowering rate (m/Myr) | RMS difference from the nonlinear steady form |
|---|---|---|---|---|---|---|
| 72 m | 0 kyr | 36.3 | 0.756 | 35.0 | 35.0 | 9.4 % |
| 72 m | 5 kyr | 36.4 | 0.760 | 35.0 | 35.0 | 9.5 % |
| 72 m | 50 kyr | 37.8 | 0.797 | 35.0 | 35.0 | 10.4 % |
| 72 m | 100 kyr | 39.3 | 0.836 | 35.1 | 35.1 | 10.9 % |
| 72 m | 250 kyr | 43.6 | 0.934 | 37.5 | 37.5 | 11.1 % |
| 72 m | 500 kyr | 49.7 | 1.056 | 44.0 | 44.0 | 10.6 % |
| 72 m | 1,000 kyr | 57.6 | 1.212 | 53.4 | 53.4 | 10.0 % |
| 72 m | 2,000 kyr | 64.4 | 1.346 | 61.5 | 61.5 | 9.6 % |
| 72 m | 3,250 kyr | 66.7 | 1.391 | 64.2 | 64.2 | 9.4 % |
| 143 m | 0 kyr | 143.1 | 1.502 | 35.0 | 35.0 | 12.2 % |
| 143 m | 5 kyr | 143.3 | 1.504 | 35.0 | 35.0 | 12.2 % |
| 143 m | 50 kyr | 144.6 | 1.523 | 35.0 | 35.0 | 12.5 % |
| 143 m | 100 kyr | 146.1 | 1.543 | 35.0 | 35.0 | 12.8 % |
| 143 m | 250 kyr | 150.6 | 1.605 | 35.0 | 35.0 | 13.3 % |
| 143 m | 500 kyr | 158.1 | 1.700 | 35.3 | 35.3 | 13.8 % |
| 143 m | 1,000 kyr | 172.5 | 1.859 | 37.6 | 37.6 | 13.9 % |
| 143 m | 2,000 kyr | 196.6 | 2.103 | 44.2 | 44.2 | 13.4 % |
| 143 m | 5,000 kyr | 237.8 | 2.511 | 56.5 | 56.5 | 12.6 % |
| 143 m | 12,810 kyr | 263.2 | 2.762 | 64.2 | 64.2 | 12.2 % |
| 286 m | 0 kyr | 572.6 | 3.003 | 35.0 | 35.0 | 14.3 % |
| 286 m | 5 kyr | 572.7 | 3.004 | 35.0 | 35.0 | 14.3 % |
| 286 m | 50 kyr | 574.1 | 3.013 | 35.0 | 35.0 | 14.4 % |
| 286 m | 100 kyr | 575.6 | 3.024 | 35.0 | 35.0 | 14.5 % |
| 286 m | 250 kyr | 580.1 | 3.055 | 35.0 | 35.0 | 14.7 % |
| 286 m | 500 kyr | 587.6 | 3.108 | 35.0 | 35.0 | 15.0 % |
| 286 m | 1,000 kyr | 602.6 | 3.211 | 35.0 | 35.0 | 15.4 % |
| 286 m | 2,000 kyr | 632.5 | 3.400 | 35.3 | 35.3 | 15.9 % |
| 286 m | 5,000 kyr | 716.6 | 3.856 | 39.2 | 39.2 | 15.9 % |
| 286 m | 51,235 kyr | 1052.7 | 5.524 | 64.2 | 64.2 | 14.4 % |

**Observations.**

- The transient linear profile is a parabola at the start and at the end, and between them it differs from a parabola by little: its distance from the nonlinear steady shape stays between 12.2 % and 13.9 % of relief at 143 m. The closest approach is at the start.
- The two forms differ in size as much as in shape. At 143 m and D = 0.0025 the linear hillslope has 143 m of relief at 35 m/Myr and 266 m at 65 m/Myr; the nonlinear steady hillslope has 63 m. The lidar's median relief at this length is 41 m.
- The mean slope of the lower half is 0.51 for the nonlinear form and 1.50 to 2.76 for the transient.
- The transient's crest curvature × D stays at 35 m/Myr for the first 500 kyr at 143 m: the crest does not feel the change for a long time. The new steady state is reached after 12.8 Myr.
- With Part A's best D and S_c (0.0030, 0.52) for the nonlinear form the closest approach is 11.8 %.

### 4.3 The lidar profiles

T-1 holds, so 30 of the 1,020 profiles were drawn (seed 34) and both forms fitted to each. Nonlinear steady: D/U and S_c free. Transient linear, as the directive has it: D = 0.0025 and both rates held, the time since the change free. **Added:** the same transient with its relief free as well, so that only shape is compared and both forms have two free numbers.

**Figure 3. Which form do Tennessee Valley hillslopes follow?**

![Figure 3. Which form do Tennessee Valley hillslopes follow?](figures/a34/fig3_lidar_profiles_two_forms.png)

*How to read.* Left: the 1 m lidar hillshade (light from the upper left, north up) with the 30 profiles (orange, numbered at the ridge end), each following the lidar's steepest descent from a ridge-crest cell to the first cell of the lidar's channel network (blue). Yellow dots are the ridge-crest cells of every profile that passed the rules, from which the 30 were drawn at random; the black line is the edge of the M&D study area. Right: one row per profile (its number and length), with the RMS difference between the lidar profile and each fitted form as a share of the profile's relief, on a logarithmic axis; further left is a better fit. Red circles: the steady nonlinear form with two free numbers. Blue squares: the transient linear form of the directive, with one free number (the time since the rate change) and D and both rates fixed. Open squares, added: the same transient form with its relief also free, so that only its shape is tested and both forms have two free numbers.

*What it shows.* The nonlinear steady form fits better on 30 of 30 profiles and the transient linear form on 0. Median RMS: nonlinear 0.81 m (1.9 % of relief); transient linear 82 m (187 %), every fit at time zero (30 of 30), because a linear hillslope with D = 0.0025 m²/yr has far more relief than the lidar's at these lengths (median length 149 m, median relief 43 m). With the transient's relief free: nonlinear better on 29, transient on 1; median RMS of the relief-free transient 2.40 m (6.2 %). Median fitted nonlinear values: S_c 0.49, D / U 79 m (D = 0.0051 m²/yr at 65 m/Myr).

**Table 6. The 30 profiles.** "better" compares the nonlinear form with the directive's transient form.

| profile | length (m) | relief (m) | nonlinear: D ÷ U (m) | nonlinear: S_c | nonlinear RMS (m) | (% of relief) | transient linear: time (yr) | transient linear RMS (m) | (% of relief) | added, relief free: RMS (m) | (% of relief) | better |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 194 | 55.9 | 35.7 | 0.330 | 1.13 | 2.0 % | 0 | 156.5 | 280 % | 5.08 | 9.1 % | nonlinear |
| 2 | 182 | 24.3 | 71.3 | 0.145 | 0.45 | 1.9 % | 0 | 154.8 | 636 % | 1.85 | 7.6 % | nonlinear |
| 3 | 145 | 43.1 | 109.0 | 0.470 | 0.34 | 0.8 % | 0 | 79.1 | 184 % | 2.41 | 5.6 % | nonlinear |
| 4 | 79 | 10.6 | 154.5 | 0.221 | 0.24 | 2.3 % | 0 | 24.9 | 236 % | 0.53 | 5.0 % | nonlinear |
| 5 | 71 | 10.0 | 85.8 | 0.205 | 0.21 | 2.1 % | 0 | 18.7 | 186 % | 0.66 | 6.6 % | nonlinear |
| 6 | 149 | 44.3 | 125.9 | 0.518 | 0.58 | 1.3 % | 0 | 84.3 | 190 % | 2.38 | 5.4 % | nonlinear |
| 7 | 173 | 53.7 | 87.7 | 0.443 | 1.47 | 2.7 % | 0 | 117.3 | 219 % | 4.24 | 7.9 % | nonlinear |
| 8 | 44 | 11.3 | 9.5 | 0.296 | 0.20 | 1.8 % | 0 | 3.0 | 27 % | 1.02 | 9.1 % | nonlinear |
| 9 | 164 | 57.6 | 67.6 | 0.471 | 0.69 | 1.2 % | 0 | 99.3 | 172 % | 3.85 | 6.7 % | nonlinear |
| 10 | 154 | 57.0 | 48.3 | 0.464 | 0.84 | 1.5 % | 0 | 84.7 | 149 % | 3.94 | 6.9 % | nonlinear |
| 11 | 122 | 48.6 | 90.7 | 0.738 | 0.77 | 1.6 % | 0 | 43.5 | 90 % | 2.25 | 4.6 % | nonlinear |
| 12 | 115 | 47.2 | 72.4 | 0.693 | 0.74 | 1.6 % | 0 | 36.4 | 77 % | 2.47 | 5.2 % | nonlinear |
| 13 | 85 | 42.6 | 44.3 | 0.894 | 0.27 | 0.6 % | 0 | 8.1 | 19 % | 2.13 | 5.0 % | nonlinear |
| 14 | 109 | 53.9 | 53.0 | 0.849 | 0.71 | 1.3 % | 0 | 24.0 | 45 % | 3.11 | 5.8 % | nonlinear |
| 15 | 148 | 54.0 | 123.4 | 0.681 | 1.16 | 2.1 % | 0 | 75.4 | 140 % | 2.39 | 4.4 % | nonlinear |
| 16 | 149 | 53.7 | 137.0 | 0.737 | 1.00 | 1.9 % | 0 | 76.9 | 143 % | 2.13 | 4.0 % | nonlinear |
| 17 | 121 | 44.6 | 86.9 | 0.642 | 0.41 | 0.9 % | 0 | 45.3 | 101 % | 2.12 | 4.8 % | nonlinear |
| 18 | 74 | 33.3 | 6.7 | 0.519 | 1.29 | 3.9 % | 0 | 7.8 | 24 % | 3.60 | 10.8 % | nonlinear |
| 19 | 77 | 33.2 | 14.7 | 0.537 | 1.36 | 4.1 % | 0 | 9.6 | 29 % | 3.37 | 10.1 % | nonlinear |
| 20 | 133 | 39.4 | 19.4 | 0.337 | 0.59 | 1.5 % | 0 | 64.8 | 164 % | 3.59 | 9.1 % | nonlinear |
| 21 | 197 | 59.3 | 0.1 | 0.306 | 3.50 | 5.9 % | 0 | 166.6 | 281 % | 8.32 | 14.0 % | nonlinear |
| 22 | 185 | 57.4 | 0.1 | 0.300 | 3.25 | 5.7 % | 0 | 145.2 | 253 % | 7.87 | 13.7 % | nonlinear |
| 23 | 141 | 40.1 | 61.8 | 0.370 | 0.41 | 1.0 % | 0 | 75.6 | 188 % | 2.88 | 7.2 % | nonlinear |
| 24 | 191 | 40.4 | 502.7 | 2.288 | 1.59 | 3.9 % | 0 | 161.1 | 399 % | 1.58 | 3.9 % | nonlinear |
| 25 | 177 | 36.6 | 420.9 | 0.801 | 0.92 | 2.5 % | 0 | 136.2 | 372 % | 1.00 | 2.7 % | nonlinear |
| 26 | 172 | 34.8 | 435.8 | 1.107 | 0.81 | 2.3 % | 0 | 127.8 | 367 % | 0.83 | 2.4 % | nonlinear |
| 27 | 165 | 38.5 | 258.0 | 0.612 | 1.18 | 3.1 % | 0 | 111.5 | 289 % | 1.71 | 4.4 % | nonlinear |
| 28 | 166 | 46.5 | 181.2 | 0.581 | 1.06 | 2.3 % | 0 | 108.2 | 232 % | 2.30 | 5.0 % | nonlinear |
| 29 | 186 | 43.1 | 0.1 | 0.213 | 3.88 | 9.0 % | 0 | 157.0 | 365 % | 7.17 | 16.7 % | nonlinear |
| 30 | 159 | 43.3 | 107.5 | 0.394 | 0.81 | 1.9 % | 0 | 102.3 | 236 % | 2.99 | 6.9 % | nonlinear |

**Observations.**

- The nonlinear steady form is the better fit on 30 of 30. The directive's transient form fits at time zero on all 30, because any later time only adds relief to a hillslope that already has three or more times the lidar's.
- With relief free the transient's RMS is 2.4 to 16.7 % of relief (median 6.2 %); the nonlinear form's is 0.6 to 9.0 % (median 1.9 %). The one profile the relief-free transient wins (24) it wins by 0.01 m.
- The fitted nonlinear values scatter widely: S_c from 0.15 to 2.3 (median 0.49), D/U from the lower bound 0.1 m (three profiles) to 503 m (median 79 m, which is D = 0.0051 m²/yr at 65 m/Myr).

## 5. The planner's expectations

| expectation | result |
|---|---|
| D-1 holds, loosely | Does not hold: factor 4.3. |
| Best D around 0.004 to 0.005 | No: 0.0030, though 0.004 and 0.005 are within 1.2 % of it. |
| D-2 (b) holds and (a) does not | The reverse: (a) holds, (b) does not. |
| S_c,1% falls as D rises | Yes, weakly: 0.54 to 0.50. |
| K within 10 % of K₀ | Yes: 0.93. The misfit gain from K is larger than expected (9 %). |
| T-1 holds | Yes: 12.2 % against 2 %. |
| T-2: most profiles favour the transient form | No: 0 of 30 (1 of 30 with relief free). |

## 6. What the evidence supports and where it is weak

**Supported.**

- The elevations inside the study area do not constrain D in the nonlinear split model to better than a factor of about 4 when S_c is set by the 1 % rule. The field D of 0.0025 and the scaled value of 0.0046 are both inside the flat part.
- A linear hillslope adjusting from 35 to 65 m/Myr does not take the shape of a nonlinear steady hillslope at any time, at any of the three lengths. The straight lower slopes of the nonlinear form are not produced by this transient.
- On the sampled profiles the lidar's hillslopes are closer to the nonlinear steady form, in shape alone and by a factor of about 3 in RMS.

**Interpretation.**

- D and S_c trade off. Lowering S_c and raising D both reduce relief, so the misfit can be held nearly constant along a line in the two. The 1 % rule fixes S_c near 0.50 to 0.52 at every D, and that is what turns the trade-off into a shallow minimum. Without the rule the fit moves to large D and no nonlinearity, which is the linear split model's known preference for a large D (Addendum 25).
- The crest curvature is a more direct reading of D than the elevation misfit. The model's crests follow 0.9 × U/D, so matching the lidar's crest curvature at 65 m/Myr would take D of about 0.0030 × 1.44 = 0.0043 m²/yr, close to the scaled field value of 0.0046. That is one number from one method and was not a reading of this addendum.
- The K result suggests the misfit is mostly about where the channels sit: a 5 % change in K moves the misfit more than a fourfold change in D.

**Weak points.**

- **Ladder resolution.** S_c,1% is read on steps of 0.02. The step from 0.52 to 0.50 moves the misfit by 2 to 10 m², the same size as the differences between D = 0.0020 and 0.0050. The location of the minimum inside the flat range (0.0030) is not resolved; the width of the range is.
- **Unconverged solves.** 68 of the 166 ladder solves did not converge. D = 0.0010 is unresolved (section 3.1). The gaps did not fall at S_c,1% for any other D, but the S_c,best and Addendum 26 rule columns are affected by them.
- **K was held at K₀ along the ladder.** The K check was run at one point only. A fit with K free might move the D profile.
- **The 30 profiles are clustered.** Addendum 25's crest cells lie on a few ridges in the centre of the study area (figure 3), so the 30 profiles sample those ridges and many share a crest. They are not 30 independent hillslopes and do not cover the study area.
- **The T-2 comparison as written is lopsided.** The transient form has one free number and a relief fixed far above the lidar's by D = 0.0025; the result on that form says the size is wrong, not the shape. The added relief-free variant is the fairer test, and it was not in the directive.
- **Steepest-descent paths are not straight hillslope profiles.** They bend, converge and are measured along the path; a 1D form is an approximation to them.
- **Only one transient was tested**: linear transport, a single step from 35 to 65 m/Myr, D fixed. A transient with nonlinear transport, or a different history, was not tested.

## 7. Decisions needed

1. **Which D to carry forward.** The elevations do not choose between 0.0025 and 0.0046. Options: keep the field D of 0.0025; use the scaled 0.0046, which the crest curvature favours; or state the range.
2. **Whether the 1 % rule stays as the fitting rule for S_c.** It creates the minimum in D. Without it the fit goes to the linear model with a large D.
3. **Whether to fit K with D and S_c.** K moves the misfit more than D does. A joint fit would cost roughly one ladder per K value (4 core-hours per D).
4. **Whether to redo the profile test over the whole study area**, with a crest set that covers it and with the relief-free transient as the stated comparison.
5. **Whether D = 0.0010 needs resolving.** It would take a different start (for example the D = 0.0015 surfaces); it does not affect a verdict.

## 8. Appendices

### A. Rules and verdicts

| reading | rule, fixed before the results | result | verdict |
|---|---|---|---|
| D-1 | ladder values of D with misfit at S_c,1% within 5 % of the lowest span at most a factor of 2 | 0.0015 to 0.0065, factor 4.33 | does not hold |
| D-2 (a) | best D within a factor of 1.5 of 0.0025 | 0.0030, ratio 1.20 | holds |
| D-2 (b) | best D within a factor of 1.5 of 0.0046 | 0.0030, ratio 0.65 | does not hold |
| T-1 | at the median length no saved transient time is within 2 % of relief (RMS) of the nonlinear steady form | closest 12.2 % | holds |
| T-2 | count of the 30 profiles better fit by each form | nonlinear 30, transient 0 | reported |
| check | at D = 0.0025, S_c 0.561321: 0.89 % by Addendum 26's rule, misfit 550.6 m² | 0.8941 %, 550.60 m² | passed |

### B. Figures

I rendered and looked at all three figures, and looked at them again after the last rerun on 8 December. Figure 1: three panels, legend and caption clear of the data. Figure 2: redrawn twice for a legend over the curves and a cut-off axis label; clear now. Figure 3: redrawn twice for the legend, the north arrow and overlapping labels; a few profile numbers on the central ridge still touch (15 and 16, 21 and 22, 25 and 26), which I left because the rows on the right identify them; the row labels for profiles 12 and 13 touch the map's right edge.

### C. Every solve, by D

Mass-balance error is the relative difference between sediment out and uplift in. Times are wall seconds on one CPU.

**D = 0.001 m²/yr** (15 solves, 3 converged, 9.14 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 19 | tolerance | -9.2e-15 | 1281.2 | 0.12 % | 0.21 % | 1,583 |  |
| 0.9 | S_c 1 | no | 9 | line search failed | +2.3e-02 | 1059.7 | 0.17 % | 0.30 % | 801 |  |
| 0.8 | S_c 1 | no | 11 | line search failed | -7.5e-04 | 857.7 | 0.32 % | 0.51 % | 915 |  |
| 0.75 | S_c 1 | yes | 18 | tolerance | -2.0e-14 | 777.4 | 0.41 % | 0.66 % | 1,493 |  |
| 0.7 | S_c 0.75 | yes | 8 | tolerance | -3.8e-14 | 708.3 | 0.50 % | 0.79 % | 660 | **S_c,1%**; **S_c,best** |
| 0.65 | S_c 0.7 | no | 10 | line search failed | +3.0e-03 | 651.4 | 0.63 % | 0.96 % | 846 |  |
| 0.62 | S_c 0.7 | no | 18 | line search failed | +5.2e-04 | 622.5 | 0.73 % | 1.09 % | 1,573 |  |
| 0.6 | S_c 0.7 | no | 32 | line search failed | +6.1e-03 | 606.8 | 0.84 % | 1.23 % | 2,815 |  |
| 0.58 | S_c 0.7 | no | 21 | line search failed | +1.2e-02 | 593.4 | 0.99 % | 1.41 % | 1,789 |  |
| 0.56 | S_c 0.7 | no | 18 | line search failed | +6.9e-03 | 580.2 | 1.12 % | 1.62 % | 1,534 |  |
| 0.54 | S_c 0.7 | no | 26 | line search failed | +3.4e-03 | 569.6 | 1.27 % | 1.88 % | 2,247 |  |
| 0.52 | S_c 0.7 | no | 31 | line search failed | -8.5e-06 | 561.2 | 1.43 % | 2.16 % | 2,629 |  |
| 0.5 | S_c 0.7 | no | 43 | line search failed | +2.8e-03 | 555.9 | 1.64 % | 2.49 % | 3,634 |  |
| 0.48 | S_c 0.7 | no | 60 | max iter | +3.0e-01 | 556.4 | 2.43 % | 3.59 % | 5,199 |  |
| 0.45 | S_c 0.7 | no | 60 | max iter | +5.8e+00 | 556.5 | 64.11 % | 64.47 % | 5,196 |  |

**D = 0.0015 m²/yr** (15 solves, 10 converged, 4.14 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 18 | tolerance | +1.7e-14 | 1135.1 | 0.04 % | 0.09 % | 1,636 |  |
| 0.9 | S_c 1 | no | 9 | line search failed | +2.4e-02 | 954.4 | 0.07 % | 0.14 % | 870 |  |
| 0.8 | S_c 1 | no | 12 | line search failed | -7.7e-04 | 791.6 | 0.18 % | 0.30 % | 1,114 |  |
| 0.75 | S_c 1 | yes | 13 | tolerance | -4.0e-14 | 726.0 | 0.25 % | 0.41 % | 1,157 |  |
| 0.7 | S_c 0.75 | yes | 8 | tolerance | -5.1e-14 | 669.7 | 0.32 % | 0.50 % | 721 |  |
| 0.65 | S_c 0.7 | no | 10 | line search failed | +3.5e-03 | 623.7 | 0.40 % | 0.61 % | 961 |  |
| 0.62 | S_c 0.7 | no | 16 | line search failed | +6.9e-05 | 600.6 | 0.48 % | 0.70 % | 1,525 |  |
| 0.6 | S_c 0.7 | yes | 12 | tolerance | +3.0e-14 | 587.5 | 0.57 % | 0.81 % | 1,095 |  |
| 0.58 | S_c 0.6 | yes | 7 | tolerance | -1.2e-13 | 576.3 | 0.69 % | 0.95 % | 642 |  |
| 0.56 | S_c 0.58 | yes | 7 | tolerance | -1.6e-14 | 567.0 | 0.79 % | 1.12 % | 637 |  |
| 0.54 | S_c 0.56 | yes | 8 | tolerance | +1.6e-13 | 559.6 | 0.91 % | 1.33 % | 720 | **S_c,1%** |
| 0.52 | S_c 0.54 | yes | 10 | tolerance | +7.1e-14 | 554.3 | 1.04 % | 1.54 % | 915 |  |
| 0.5 | S_c 0.52 | no | 12 | line search failed | +7.3e-03 | 551.1 | 1.20 % | 1.81 % | 1,167 |  |
| 0.48 | S_c 0.52 | yes | 10 | tolerance | -1.2e-13 | 550.1 | 1.39 % | 2.06 % | 914 | **S_c,best** |
| 0.45 | S_c 0.48 | yes | 9 | tolerance | -2.5e-13 | 553.1 | 1.75 % | 2.68 % | 814 |  |

**D = 0.002 m²/yr** (15 solves, 10 converged, 4.12 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 16 | tolerance | -1.0e-15 | 1017.0 | 0.02 % | 0.05 % | 1,475 |  |
| 0.9 | S_c 1 | no | 10 | line search failed | +2.1e-02 | 868.5 | 0.04 % | 0.09 % | 990 |  |
| 0.8 | S_c 1 | no | 18 | line search failed | +1.6e-02 | 742.9 | 0.14 % | 0.24 % | 1,770 |  |
| 0.75 | S_c 1 | yes | 14 | tolerance | +4.6e-14 | 683.9 | 0.20 % | 0.34 % | 1,280 |  |
| 0.7 | S_c 0.75 | yes | 8 | tolerance | -1.7e-14 | 638.3 | 0.26 % | 0.42 % | 730 |  |
| 0.65 | S_c 0.7 | no | 10 | line search failed | +3.5e-03 | 601.2 | 0.34 % | 0.51 % | 963 |  |
| 0.62 | S_c 0.7 | no | 12 | line search failed | +2.6e-02 | 585.1 | 0.41 % | 0.58 % | 1,166 |  |
| 0.6 | S_c 0.7 | yes | 12 | tolerance | +2.3e-13 | 572.9 | 0.49 % | 0.68 % | 1,101 |  |
| 0.58 | S_c 0.6 | yes | 7 | tolerance | -3.1e-13 | 564.4 | 0.60 % | 0.81 % | 642 |  |
| 0.56 | S_c 0.58 | yes | 7 | tolerance | -6.6e-14 | 557.5 | 0.70 % | 0.97 % | 643 |  |
| 0.54 | S_c 0.56 | yes | 9 | tolerance | +1.1e-13 | 552.5 | 0.81 % | 1.16 % | 823 |  |
| 0.52 | S_c 0.54 | yes | 9 | tolerance | +1.1e-13 | 549.2 | 0.92 % | 1.35 % | 826 | **S_c,1%** |
| 0.5 | S_c 0.52 | no | 7 | line search failed | +8.1e-03 | 547.9 | 1.08 % | 1.60 % | 675 |  |
| 0.48 | S_c 0.52 | yes | 10 | tolerance | -2.2e-13 | 548.6 | 1.25 % | 1.82 % | 914 | **S_c,best** |
| 0.45 | S_c 0.48 | yes | 9 | tolerance | +4.4e-14 | 553.7 | 1.58 % | 2.39 % | 825 |  |

**D = 0.0025 m²/yr** (16 solves, 10 converged, 4.62 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 16 | tolerance | -9.7e-15 | 920.6 | 0.01 % | 0.03 % | 1,405 |  |
| 0.9 | S_c 1 | no | 10 | line search failed | +1.7e-02 | 798.8 | 0.03 % | 0.07 % | 926 |  |
| 0.8 | S_c 1 | no | 17 | line search failed | +3.1e-03 | 694.9 | 0.13 % | 0.21 % | 1,575 |  |
| 0.75 | S_c 1 | yes | 14 | tolerance | -5.0e-14 | 649.4 | 0.19 % | 0.31 % | 1,204 |  |
| 0.7 | S_c 0.75 | yes | 8 | tolerance | -5.0e-14 | 612.6 | 0.24 % | 0.38 % | 688 |  |
| 0.65 | S_c 0.7 | no | 10 | line search failed | +3.0e-03 | 583.0 | 0.31 % | 0.46 % | 914 |  |
| 0.62 | S_c 0.7 | no | 24 | line search failed | +2.8e-02 | 570.3 | 0.38 % | 0.53 % | 2,282 |  |
| 0.6 | S_c 0.7 | no | 11 | line search failed | +2.0e-02 | 562.4 | 0.46 % | 0.63 % | 1,005 |  |
| 0.58 | S_c 0.7 | yes | 12 | tolerance | -2.9e-13 | 555.1 | 0.57 % | 0.75 % | 1,038 |  |
| 0.561321 | S_c 0.58 | yes | 7 | tolerance | +8.1e-14 | 550.6 | 0.66 % | 0.89 % | 605 | the check solve, not on the ladder |
| 0.56 | S_c 0.58 | yes | 7 | tolerance | -2.9e-13 | 550.3 | 0.66 % | 0.90 % | 606 |  |
| 0.54 | S_c 0.56 | yes | 8 | tolerance | -3.9e-14 | 547.2 | 0.77 % | 1.09 % | 693 |  |
| 0.52 | S_c 0.54 | yes | 9 | tolerance | -7.0e-15 | 545.7 | 0.88 % | 1.28 % | 778 | **S_c,1%**; **S_c,best** |
| 0.5 | S_c 0.52 | no | 15 | line search failed | -8.9e-06 | 546.0 | 1.03 % | 1.51 % | 1,351 |  |
| 0.48 | S_c 0.52 | yes | 9 | tolerance | +1.3e-13 | 548.1 | 1.19 % | 1.73 % | 776 |  |
| 0.45 | S_c 0.48 | yes | 9 | tolerance | -3.1e-13 | 555.0 | 1.52 % | 2.28 % | 771 |  |

**D = 0.003 m²/yr** (15 solves, 8 converged, 3.66 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 17 | tolerance | -1.9e-14 | 841.2 | 0.01 % | 0.02 % | 1,369 |  |
| 0.9 | S_c 1 | no | 11 | line search failed | +1.3e-02 | 741.7 | 0.03 % | 0.06 % | 956 |  |
| 0.8 | S_c 1 | no | 14 | line search failed | +6.2e-03 | 657.3 | 0.12 % | 0.20 % | 1,177 |  |
| 0.75 | S_c 1 | yes | 13 | tolerance | -4.0e-14 | 620.9 | 0.18 % | 0.29 % | 1,028 |  |
| 0.7 | S_c 0.75 | yes | 8 | tolerance | -2.0e-13 | 591.5 | 0.23 % | 0.36 % | 634 |  |
| 0.65 | S_c 0.7 | no | 10 | line search failed | +2.6e-03 | 568.4 | 0.30 % | 0.44 % | 848 |  |
| 0.62 | S_c 0.7 | no | 8 | line search failed | +2.8e-02 | 558.4 | 0.37 % | 0.51 % | 671 |  |
| 0.6 | S_c 0.7 | no | 9 | line search failed | +1.9e-02 | 552.7 | 0.44 % | 0.60 % | 746 |  |
| 0.58 | S_c 0.7 | no | 10 | line search failed | +2.2e-02 | 548.6 | 0.55 % | 0.72 % | 837 |  |
| 0.56 | S_c 0.7 | yes | 12 | tolerance | -2.7e-13 | 545.0 | 0.65 % | 0.87 % | 956 |  |
| 0.54 | S_c 0.56 | yes | 8 | tolerance | -1.1e-13 | 543.5 | 0.75 % | 1.05 % | 637 | **S_c,best** |
| 0.52 | S_c 0.54 | yes | 8 | tolerance | +1.7e-13 | 543.5 | 0.86 % | 1.24 % | 633 | **S_c,1%** |
| 0.5 | S_c 0.52 | no | 15 | line search failed | +6.2e-04 | 545.1 | 1.01 % | 1.47 % | 1,266 |  |
| 0.48 | S_c 0.52 | yes | 9 | tolerance | -4.9e-13 | 548.5 | 1.17 % | 1.68 % | 712 |  |
| 0.45 | S_c 0.48 | yes | 9 | tolerance | -3.9e-13 | 557.0 | 1.49 % | 2.22 % | 711 |  |

**D = 0.0035 m²/yr** (15 solves, 7 converged, 3.97 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 16 | tolerance | -5.2e-14 | 775.6 | 0.01 % | 0.02 % | 1,298 |  |
| 0.9 | S_c 1 | no | 10 | line search failed | +1.0e-02 | 694.6 | 0.02 % | 0.05 % | 880 |  |
| 0.8 | S_c 1 | no | 11 | line search failed | +1.6e-02 | 627.8 | 0.12 % | 0.19 % | 925 |  |
| 0.75 | S_c 1 | yes | 12 | tolerance | -3.8e-14 | 597.6 | 0.18 % | 0.28 % | 962 |  |
| 0.7 | S_c 0.75 | yes | 8 | tolerance | -1.4e-13 | 574.4 | 0.23 % | 0.35 % | 638 |  |
| 0.65 | S_c 0.7 | no | 10 | line search failed | +2.1e-03 | 556.7 | 0.30 % | 0.43 % | 843 |  |
| 0.62 | S_c 0.7 | no | 10 | line search failed | +2.2e-02 | 549.1 | 0.36 % | 0.50 % | 842 |  |
| 0.6 | S_c 0.7 | no | 10 | line search failed | +1.7e-02 | 545.4 | 0.44 % | 0.58 % | 849 |  |
| 0.58 | S_c 0.7 | no | 11 | line search failed | +2.0e-02 | 542.8 | 0.54 % | 0.71 % | 930 |  |
| 0.56 | S_c 0.7 | no | 12 | line search failed | +3.3e-02 | 541.5 | 0.64 % | 0.85 % | 1,006 |  |
| 0.54 | S_c 0.7 | no | 18 | line search failed | +2.6e-02 | 541.4 | 0.74 % | 1.03 % | 1,544 |  |
| 0.52 | S_c 0.7 | yes | 16 | tolerance | +4.9e-13 | 542.4 | 0.85 % | 1.22 % | 1,285 | **S_c,best** |
| 0.5 | S_c 0.52 | yes | 12 | tolerance | +3.7e-13 | 545.2 | 0.99 % | 1.45 % | 969 | **S_c,1%** |
| 0.48 | S_c 0.5 | yes | 8 | tolerance | +4.3e-13 | 549.6 | 1.16 % | 1.65 % | 631 |  |
| 0.45 | S_c 0.48 | yes | 9 | tolerance | +5.2e-13 | 559.5 | 1.47 % | 2.19 % | 701 |  |

**D = 0.004 m²/yr** (15 solves, 7 converged, 4.11 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 16 | tolerance | -4.4e-14 | 721.4 | 0.00 % | 0.02 % | 1,288 |  |
| 0.9 | S_c 1 | no | 11 | line search failed | +8.5e-03 | 655.8 | 0.02 % | 0.05 % | 966 |  |
| 0.8 | S_c 1 | no | 10 | line search failed | +5.3e-03 | 601.3 | 0.12 % | 0.19 % | 828 |  |
| 0.75 | S_c 1 | yes | 12 | tolerance | +8.9e-14 | 578.5 | 0.17 % | 0.28 % | 955 |  |
| 0.7 | S_c 0.75 | yes | 8 | tolerance | +2.4e-13 | 560.6 | 0.23 % | 0.35 % | 635 |  |
| 0.65 | S_c 0.7 | no | 10 | line search failed | +1.7e-03 | 547.5 | 0.29 % | 0.42 % | 840 |  |
| 0.62 | S_c 0.7 | no | 19 | line search failed | +1.7e-02 | 542.1 | 0.36 % | 0.49 % | 1,632 |  |
| 0.6 | S_c 0.7 | no | 10 | line search failed | +1.5e-02 | 539.9 | 0.43 % | 0.58 % | 833 |  |
| 0.58 | S_c 0.7 | no | 11 | line search failed | +1.8e-02 | 538.7 | 0.54 % | 0.70 % | 921 |  |
| 0.56 | S_c 0.7 | no | 11 | line search failed | +4.8e-02 | 538.4 | 0.63 % | 0.84 % | 913 |  |
| 0.54 | S_c 0.7 | no | 21 | line search failed | +3.6e-02 | 539.6 | 0.73 % | 1.02 % | 1,795 |  |
| 0.52 | S_c 0.7 | yes | 15 | tolerance | +5.9e-13 | 542.3 | 0.84 % | 1.21 % | 1,193 | **S_c,best** |
| 0.5 | S_c 0.52 | yes | 9 | tolerance | +5.7e-13 | 546.1 | 0.99 % | 1.43 % | 710 | **S_c,1%** |
| 0.48 | S_c 0.5 | yes | 8 | tolerance | +9.6e-13 | 551.4 | 1.15 % | 1.64 % | 619 |  |
| 0.45 | S_c 0.48 | yes | 9 | tolerance | -1.6e-13 | 562.4 | 1.46 % | 2.17 % | 680 |  |

**D = 0.005 m²/yr** (15 solves, 11 converged, 3.97 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 15 | tolerance | +8.8e-14 | 639.4 | 0.00 % | 0.02 % | 1,208 |  |
| 0.9 | S_c 1 | no | 13 | line search failed | +6.3e-03 | 597.5 | 0.02 % | 0.05 % | 1,150 |  |
| 0.8 | S_c 1 | no | 28 | line search failed | +1.4e-02 | 563.8 | 0.12 % | 0.18 % | 2,421 |  |
| 0.75 | S_c 1 | no | 15 | line search failed | +1.6e-03 | 550.6 | 0.17 % | 0.27 % | 1,226 |  |
| 0.7 | S_c 1 | no | 20 | line search failed | -4.5e-06 | 541.0 | 0.22 % | 0.34 % | 1,667 |  |
| 0.65 | S_c 1 | yes | 14 | tolerance | -1.7e-14 | 535.2 | 0.29 % | 0.42 % | 1,103 |  |
| 0.62 | S_c 0.65 | yes | 7 | tolerance | +4.0e-14 | 534.0 | 0.35 % | 0.48 % | 546 | **S_c,best** |
| 0.6 | S_c 0.62 | yes | 7 | tolerance | -1.7e-13 | 534.2 | 0.43 % | 0.57 % | 554 |  |
| 0.58 | S_c 0.6 | yes | 7 | tolerance | +1.8e-13 | 535.2 | 0.53 % | 0.69 % | 559 |  |
| 0.56 | S_c 0.58 | yes | 7 | tolerance | +2.3e-13 | 537.3 | 0.63 % | 0.83 % | 552 |  |
| 0.54 | S_c 0.56 | yes | 8 | tolerance | -7.2e-13 | 540.3 | 0.73 % | 1.01 % | 635 |  |
| 0.52 | S_c 0.54 | yes | 8 | tolerance | -9.6e-14 | 544.5 | 0.83 % | 1.19 % | 637 |  |
| 0.5 | S_c 0.52 | yes | 9 | tolerance | +8.8e-13 | 549.9 | 0.98 % | 1.42 % | 711 | **S_c,1%** |
| 0.48 | S_c 0.5 | yes | 8 | tolerance | +2.3e-13 | 556.6 | 1.14 % | 1.62 % | 625 |  |
| 0.45 | S_c 0.48 | yes | 9 | tolerance | -7.0e-13 | 569.5 | 1.45 % | 2.15 % | 702 |  |

**D = 0.0065 m²/yr** (15 solves, 10 converged, 3.55 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 16 | tolerance | -6.3e-14 | 563.7 | 0.00 % | 0.01 % | 1,302 |  |
| 0.9 | S_c 1 | no | 12 | line search failed | +4.5e-03 | 544.8 | 0.02 % | 0.05 % | 1,059 |  |
| 0.8 | S_c 1 | no | 12 | line search failed | -3.1e-04 | 531.4 | 0.11 % | 0.18 % | 1,003 |  |
| 0.75 | S_c 1 | yes | 14 | tolerance | +2.6e-13 | 527.8 | 0.17 % | 0.27 % | 1,137 |  |
| 0.7 | S_c 0.75 | yes | 8 | tolerance | +6.9e-13 | 526.5 | 0.22 % | 0.34 % | 641 | **S_c,best** |
| 0.65 | S_c 0.7 | no | 10 | line search failed | +7.3e-04 | 528.3 | 0.29 % | 0.41 % | 846 |  |
| 0.62 | S_c 0.7 | no | 13 | line search failed | +5.1e-03 | 530.8 | 0.35 % | 0.48 % | 1,099 |  |
| 0.6 | S_c 0.7 | no | 10 | line search failed | +7.4e-03 | 533.3 | 0.43 % | 0.56 % | 853 |  |
| 0.58 | S_c 0.7 | yes | 13 | tolerance | +4.5e-14 | 537.2 | 0.53 % | 0.68 % | 1,028 |  |
| 0.56 | S_c 0.58 | yes | 7 | tolerance | +4.6e-13 | 541.3 | 0.62 % | 0.83 % | 555 |  |
| 0.54 | S_c 0.56 | yes | 8 | tolerance | -3.2e-13 | 546.4 | 0.72 % | 1.00 % | 634 |  |
| 0.52 | S_c 0.54 | yes | 8 | tolerance | -5.5e-13 | 552.4 | 0.83 % | 1.19 % | 637 |  |
| 0.5 | S_c 0.52 | yes | 9 | tolerance | +1.8e-13 | 559.5 | 0.98 % | 1.41 % | 724 | **S_c,1%** |
| 0.48 | S_c 0.5 | yes | 8 | tolerance | +1.1e-12 | 567.7 | 1.14 % | 1.61 % | 641 |  |
| 0.45 | S_c 0.48 | yes | 8 | tolerance | +5.3e-13 | 582.5 | 1.45 % | 2.14 % | 639 |  |

**D = 0.008 m²/yr** (15 solves, 11 converged, 3.11 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 15 | tolerance | +4.5e-14 | 524.9 | 0.00 % | 0.01 % | 1,133 | **S_c,best** |
| 0.9 | S_c 1 | no | 12 | line search failed | +3.9e-03 | 519.5 | 0.02 % | 0.05 % | 999 |  |
| 0.8 | S_c 1 | no | 8 | line search failed | +2.7e-02 | 517.3 | 0.11 % | 0.18 % | 636 |  |
| 0.75 | S_c 1 | no | 16 | line search failed | +1.2e-03 | 520.4 | 0.17 % | 0.27 % | 1,264 |  |
| 0.7 | S_c 1 | no | 13 | line search failed | -5.9e-06 | 524.5 | 0.22 % | 0.34 % | 1,029 |  |
| 0.65 | S_c 1 | yes | 12 | tolerance | -2.5e-14 | 530.9 | 0.29 % | 0.41 % | 911 |  |
| 0.62 | S_c 0.65 | yes | 7 | tolerance | -4.7e-14 | 536.2 | 0.35 % | 0.47 % | 541 |  |
| 0.6 | S_c 0.62 | yes | 7 | tolerance | +4.6e-13 | 540.4 | 0.43 % | 0.56 % | 541 |  |
| 0.58 | S_c 0.6 | yes | 7 | tolerance | +6.4e-13 | 545.3 | 0.53 % | 0.68 % | 537 |  |
| 0.56 | S_c 0.58 | yes | 7 | tolerance | -4.3e-13 | 550.8 | 0.62 % | 0.82 % | 521 |  |
| 0.54 | S_c 0.56 | yes | 8 | tolerance | +7.5e-13 | 557.1 | 0.72 % | 1.00 % | 611 |  |
| 0.52 | S_c 0.54 | yes | 8 | tolerance | -1.1e-13 | 564.3 | 0.83 % | 1.18 % | 619 |  |
| 0.5 | S_c 0.52 | yes | 9 | tolerance | +9.7e-13 | 572.3 | 0.98 % | 1.41 % | 699 | **S_c,1%** |
| 0.48 | S_c 0.5 | yes | 7 | tolerance | +3.2e-13 | 581.5 | 1.14 % | 1.61 % | 542 |  |
| 0.45 | S_c 0.48 | yes | 8 | tolerance | -1.9e-13 | 597.4 | 1.45 % | 2.14 % | 606 |  |

**D = 0.01 m²/yr** (15 solves, 11 converged, 3.27 core-h)

| S_c | started from | converged | Newton iterations | why it stopped | mass-balance error | misfit (m²) | at the limit: hillslope, study area | at the limit: Addendum 26's rule | time (s) | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | the Addendum 26 A1 surface | yes | 11 | tolerance | +1.6e-14 | 507.6 | 0.00 % | 0.01 % | 830 | **S_c,best** |
| 0.9 | S_c 1 | no | 13 | line search failed | +3.3e-03 | 511.9 | 0.02 % | 0.04 % | 1,090 |  |
| 0.8 | S_c 1 | no | 8 | line search failed | +1.8e-02 | 519.0 | 0.11 % | 0.18 % | 636 |  |
| 0.75 | S_c 1 | no | 25 | line search failed | +7.7e-03 | 525.6 | 0.17 % | 0.27 % | 2,011 |  |
| 0.7 | S_c 1 | no | 15 | line search failed | -2.8e-06 | 534.0 | 0.22 % | 0.34 % | 1,182 |  |
| 0.65 | S_c 1 | yes | 13 | tolerance | +8.6e-13 | 543.8 | 0.29 % | 0.41 % | 979 |  |
| 0.62 | S_c 0.65 | yes | 7 | tolerance | -7.8e-13 | 551.0 | 0.35 % | 0.47 % | 525 |  |
| 0.6 | S_c 0.62 | yes | 7 | tolerance | +8.6e-13 | 556.4 | 0.43 % | 0.56 % | 526 |  |
| 0.58 | S_c 0.6 | yes | 7 | tolerance | +3.4e-13 | 562.3 | 0.53 % | 0.68 % | 527 |  |
| 0.56 | S_c 0.58 | yes | 7 | tolerance | +3.4e-13 | 568.8 | 0.62 % | 0.82 % | 527 |  |
| 0.54 | S_c 0.56 | yes | 8 | tolerance | +5.9e-13 | 576.0 | 0.72 % | 1.00 % | 601 |  |
| 0.52 | S_c 0.54 | yes | 7 | tolerance | +2.4e-12 | 584.0 | 0.83 % | 1.18 % | 531 |  |
| 0.5 | S_c 0.52 | yes | 9 | tolerance | +1.3e-12 | 592.7 | 0.98 % | 1.40 % | 682 | **S_c,1%** |
| 0.48 | S_c 0.5 | yes | 7 | tolerance | +2.1e-13 | 602.4 | 1.14 % | 1.61 % | 527 |  |
| 0.45 | S_c 0.48 | yes | 8 | tolerance | -1.4e-13 | 619.0 | 1.45 % | 2.13 % | 598 |  |

### D. Run ids and files

- Run directory `20261207T221048Z_a34_ttv_free_D_transience`: `ladder/` (rows and surfaces per D), `kcheck/`, `parta/` (summary, crests, K check), `partb/` (profiles, 1D runs, fits), `post/` (captions, tables).
- Earlier runs read: Addendum 23 (domain, mask, roads), 25 (crest cells), 26 (starting surface), 27 (crest method), 28 (carried start), 29 (pilot, valley floor).
- Scripts: `reports/v2/scripts/a34_common.py`, `a34_ladder.py`, `a34_post.py`, `a34_1d.py`, `a34_figs.py`, `a34_tables.py`.

### E. Slurm accounting

All on `serc`, no `--account`. Largest concurrent use 11 CPUs.

| job | name | state | CPUs | elapsed | core-hours |
|---|---|---|---|---|---|
| 55067879 | a34_tests_start | completed | 2 | 00:04:29 | 0.15 |
| 55068117_0 | a34_ladder | timeout | 1 | 09:00:40 | 9.01 |
| 55068117_1 | a34_ladder | completed | 1 | 04:09:23 | 4.16 |
| 55068117_2 | a34_ladder | completed | 1 | 04:08:10 | 4.14 |
| 55068117_3 | a34_ladder | completed | 1 | 04:38:04 | 4.63 |
| 55068117_4 | a34_ladder | completed | 1 | 03:40:42 | 3.68 |
| 55068117_5 | a34_ladder | completed | 1 | 03:59:23 | 3.99 |
| 55068117_6 | a34_ladder | completed | 1 | 04:07:51 | 4.13 |
| 55068117_7 | a34_ladder | completed | 1 | 03:59:24 | 3.99 |
| 55068117_8 | a34_ladder | completed | 1 | 03:34:28 | 3.57 |
| 55068117_9 | a34_ladder | completed | 1 | 03:07:36 | 3.13 |
| 55068117_10 | a34_ladder | completed | 1 | 03:17:19 | 3.29 |
| 55068339 | a34_partb | completed | 2 | 00:00:59 | 0.03 |
| 55068822 | a34_figs23 | completed | 2 | 00:00:31 | 0.02 |
| 55069562 | a34_figs23b | completed | 2 | 00:00:34 | 0.02 |
| 55101909 | a34_finish | cancelled | 0 | 00:00:00 | 0.00 |
| 55106303 | a34_finish | completed | 2 | 00:46:04 | 1.54 |
| 55114006 | a34_final | completed | 2 | 00:01:20 | 0.04 |
| 55170627_0 | a34_ladder | completed | 1 | 01:27:46 | 1.46 |
| 55170631 | a34_final | completed | 2 | 00:00:44 | 0.02 |
| total | | | | | 51.0 |

### F. Every choice made

Part A

- One evaluation is the Addendum 29 pilot's, with D an argument. Converged means the package's Newton test (relative residual at most 10⁻¹⁰ and largest update at most 10⁻⁶ m).
- The first solve at each D starts from the Addendum 26 surface as stored. A solve that does not converge is recorded and the next starts from the last converged surface at that D.
- The check solve at S_c 0.561321 is off the ladder: nothing starts from it and it is not a candidate for S_c,1% or S_c,best.
- At the limit means slope above 0.99 S_c. This addendum's share: interior hillslope cells inside the study area that are not valley floor (the floor of the Addendum 29 follow-up, 138,244 cells). Addendum 26's share: every interior hillslope cell of the domain. Interior means not 4-adjacent to a channel or outlet cell.
- S_c,1% and S_c,best use converged solves only.
- Within 5 %: misfit at most 1.05 × the lowest misfit at S_c,1%; the range is the contiguous run of ladder values around the best D, with no interpolation.
- Guard: the summed wall time of every Part A solve, the K check included, against 60 core-hours, tested before each solve.
- K check: steps of 0.05 in K/K₀ each way from 1.0 while the misfit falls; the fitted value is the vertex of the parabola through the three lowest points.
- The crest comparison also reports D = 0.0025 at its S_c,1% of 0.52, for a like-for-like row.
- The D = 0.0010 job's time limit of 9 h was under 2 × the printed 4.6 h, as the standing rule requires; its unconverged solves took 1,500 to 5,200 s each against the 1,100 s of the estimate. The resumed job ran only the missing solve (estimate 1.5 h, limit 3 h, took 1.46 h).
- The finishing job (profile, crests, K check) was started before the D = 0.0010 ladder ended, because that ladder was past its 1 % point; the profile, figures and tables were made again after it ended.

Part B

- 1D finite volume, 1 m cells, no flux at the divide, the channel node held at base level. Backward Euler at 100 yr steps; checked against the exact cosine series (largest difference 5 × 10⁻⁵ of relief).
- Within 1 % of the new steady state: the largest elevation difference over the profile at most 1 % of the new steady relief.
- The nonlinear steady profile is in closed form from flux = U x.
- RMS difference: over the nodes of the two profiles, each divided by its own relief.
- Profiles: Addendum 25's crest cells inside the study area; the lidar's 1 m D8 path to the first cell of the lidar's network; length along the path; a road crossing is any path cell within 5 m of a road line. 40 to 200 m kept. 30 drawn with seed 34.
- Fits: nonlinear form by least squares in D/U (0.1 to 10⁴ m) and S_c (0.05 to 20); transient form by a search over time; the relief-free transient is an addition.
