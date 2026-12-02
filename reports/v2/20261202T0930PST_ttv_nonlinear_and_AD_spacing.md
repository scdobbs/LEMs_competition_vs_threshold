# [2026-12-02 09:30 PST] Addendum 26: Tennessee Valley, nonlinear hillslopes at the field diffusivity, and the AD fit against grid spacing

Directive: `reports/directives/2026-12-01T1225PST_v2_addendum_26_ttv_nonlinear_and_AD_spacing.md` (outline fixed by its section 7). Branch
`v2.3-tiles` (from e544769, the Addendum 25 report). **One package change (N15, section 2).** Everything in Part A is on the Addendum 23
domain (the four outlets held, every other edge a no-flux divide, the 876 m² channel set of the M&D area × slope² rule) at 1 m; Part B
repeats the Addendum 23 fits on the same domain cut on 2, 4 and 8 m grids. Every number is tied to the run directory
`$GROUP_HOME/lemcvt_results/20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing/` or to a Slurm job (Appendix D). Scripts
`reports/v2/scripts/a26_{common,nonlinear,erstar,grids,fit_grid,measures,post,figs,assemble_report}.py`; figures `reports/v2/figures/a26/`;
the machine-generated tables are in Appendix F and the state check with every choice made in applying the directive is Appendix E.
**This is the addendum's stop.**

Plain names: "the field D" is Heimsath et al.'s (1999) 0.0025 m²/yr (0.0032 with their measured densities); "the nonlinear split model" is
the split model (stream power on the 876 m² network, as before) whose hillslope cells obey the flux-form critical-slope law of Roering et al.
(1999), q = −D ∇z / (1 − (|∇z|/S_c)²), solved to steady state; "S_c" is its critical slope; "the E*–R* S_c" is the critical slope the lidar's
crest curvature, hillslope length and relief give on the steady nonlinear curve (Roering et al. 2007), with no model run; "K₀" is U / k_s from
the channel profiles (1.338 × 10⁻⁵ at U = 65 m/Myr); "the linear split best fit" is Addendum 23's 416.0 m², "the AD best fit" its 611.6 m²;
"misfit" is the mean squared elevation error inside the M&D study area.

## 1. Summary

**N-1 holds: the split model with nonlinear hillslopes fits at the field D and the measured K₀, with only S_c fitted.** Run A1 (U = 65 m/Myr,
D = 0.0025 m²/yr, K = K₀) has a converged steady solution misfitting 550.6 m², 1.32 × the linear split best fit (limit 1.5 ×) and 0.90 × the AD
best fit, against 16,150 m² for linear hillslopes at the same D. **G-1 holds: the AD model's fitted K depends on grid spacing**, 8.58 × K₀ at 1 m
falling to 2.26 × at 8 m (a factor 3.8).

1. The best S_c is 0.561 in A1 and A3 and 0.724 in A2, each the lowest S_c with a converged steady solution, not an interior minimum. A1 passes at that one evaluation only (1.51 × at S_c = 0.724).
2. **N-2 fails:** the A1 S_c is 1.63 × the lidar's E*–R* value of 0.345 (limit 1.5 ×). It is also below 0.8. At S_c = 0.345 (run A5) there is no steady solution.
3. **N-3 holds for A1** (crests 0.89 ×, slopes 1.17 × the lidar's) **and A3** (0.72 ×, 1.02 ×); it fails for A2 on slopes (1.30 ×). These are the first surfaces in the crest-and-slope box.
4. A3 (U = 35 m/Myr) misfits 537.2 m² (1.29 ×), A2 (D = 0.0032) 597.0 m² (1.44 ×); both pass the N-1 test.
5. **A4 (K fitted) was stopped by the stop rule:** 7 of 15 evaluations did not converge and none converged at K ≠ K₀, so no K was fitted.
6. **G-2 fails, on D only:** the split model's K stays within 0.88–0.96 × its 1 m value, but its D rises 1.37 × at 4 m and 1.43 × at 8 m.
7. The AD channel-cell load falls as 1/Δx (6.6, 3.7, 2.3, 1.4 U at 1, 2, 4, 8 m), the direction the AD K moves.
8. One package change (N15); 293 tests pass; the Addendum 18 regression gate passes. 67 core-hours used, 50 of them in Part A (guard 150).

## 2. The solver: what existed, what changed, the tests and the regression gate

**What existed (directive 2.1, "first, find out what exists").** The Addendum 9 flux-form Newton solver (`lemcvt.models.nonlinear_newton`,
N11; the Addendum 10 driver used it on the Gabilan Mesa tiles) did not accept the Addendum 23 domain route: `partitioned_threshold_model_nonlinear`
called `extract_grid_data(Z0, A, FD, dx)` without the `outlets` and `noflux_outside` options, so on a NaN-embedded domain it had no anchor
(no valid grid-edge cell) and the fixed cells could not be the four outlets. Three further gaps: the call took only an area threshold
(`A >= A_crit`), not the 876 m² channel set, which is a 12 m-seeded network and not an area threshold; the flux-form divergence itself
already carried no flux across an invalid face (its face weight is zero there), but the cell-centre slope stencil that feeds D_eff was
one-sided beside a missing neighbour, which puts twice the gradient at a no-flux divide that a mirror-symmetric landscape has there; and the
Newton iteration could not leave a clipped state (below). None of these was reported before any run; all were found by the four tests the
directive requires, before the domain runs were submitted.

**What changed (N15 in `docs/numerics_changes.md`; every default bit-identical, `tests/test_addendum26.py`, 11 tests).**
1. `partitioned_threshold_model_nonlinear(..., outlets=, noflux_outside=)` carries the N14 domain options; the call takes `channel_mask=`
   (a grid or a flat array over the valid cells) in place of the threshold.
2. Under `noflux_outside` the slope stencil mirrors the cell's own value across a missing face (the one-sided difference is halved), in
   the model and in the Jacobian; this is what makes the half of a mirror-symmetric strip reproduce the full strip with nonlinear flux
   (test 4, an exact discrete identity, which the one-sided stencil breaks at the 10⁻⁴ m level). The v1 stencil is unchanged without the option.
3. **The tangent clip.** The flat clip of Addendum 9 holds D_eff at D/(1 − 0.99²) above 0.99 S_c with zero derivative. On the domain at the
   field D the linear solution, the Newton start, has hillslope gradients above S_c on most cells (its toe slope is U L_H / D ≈ 4.5), so the
   first iterate is clipped almost everywhere and the Jacobian sees a linear problem of huge diffusivity: the line search fails and the
   evaluation ends `not_converged` (the 1-D test shows the same from a start with 60 % of its cells clipped). The alternative, continuation
   down a ladder of S_c fine enough that the previous solution never clips, needs steps of a few per cent near the solution. With
   `clip="tangent"` D_eff continues along its tangent at the clip, so the Jacobian keeps pulling clipped cells back; wherever no cell is
   clipped the two clips are the same function, so an unclipped root is the same root (the flat-clip ladder and the direct tangent solve agree
   to 10⁻⁹ of the relief in the tests), and a root with clipped cells is `no_steady_solution` under either. Newton only; the Picard iteration
   and every Addendum 9–10 result keep the flat clip (the default).
4. `newton_solve` returns at iteration 0 when the start already satisfies the residual test (the linear limit; a restart from a converged
   surface), instead of taking a round-off-sized step whose Armijo test could fail; a Newton call with `z_init` no longer solves the linear
   system it would discard.
5. `flux_to_fixed`: the discrete hillslope flux into each fixed cell, for the mass check.

**The tests (directive 2.1).** (1) The 1-D steady hillslope against Roering et al.'s closed form z(x) = (S_c² D / 2U)[ln(½(1 + √(1 + u²))) −
√(1 + u²) + 1], u = 2Ux/(DS_c), at u = 5 at the toe: second-order convergence (the error falls by about 4 per halving of the cell) and 1.7 ×
10⁻⁶ of the relief at 500 cells, below 10⁻⁶ at 4,000 (the directive's tolerance), solved directly from the clipped linear start with the
tangent clip. (2) The linear limit on a NaN-embedded basin domain cut from a synthetic tile (hillslope cells beside NaN present): S_c = 10¹²
reproduces `partitioned_threshold_model` with the same domain options bit for bit (D_eff == D exactly and the start is the root); S_c = 10⁶
to 10⁻⁸ of the relief. (3) The mass check: Σ (flux into channel and outlet cells) = U × hillslope area to 10⁻⁸ relative, at S_c = 10¹² and at
S_c = 0.7 with D_eff up to more than 1.2 D (the identity follows from summing the hillslope equations, so it holds to the Newton residual,
10⁻¹⁰). (4) The mirror strip of `tests/test_domain.py` with nonlinear flux (S_c = 3, D_eff up to 2.6 D): the half with no-flux at the centre
line reproduces the full strip to 10⁻⁹ of the relief. Plus: the edge ring as outlets reproduces the default nonlinear solution bit for bit for
Newton and for Picard with either no-flux setting; an explicit channel mask equal to `A >= A_crit` reproduces the threshold call bit for bit;
the flat-clip ladder equals the tangent direct solve; continuation from `z_init` and the converged-at-start return.

**The suite and the gate.** Full suite on `serc` before any edit at e544769 (54335147, sh04-06n17): ruff, mypy clean, 283 passed, exit 0 (the
node-dependent Addendum 7 failure did not occur on that node); after the change (54336404, sh04-06n24): 293 passed, exit 0. The Addendum 18
regression gate (GM1 at m = 0.31 and AP2 PAMAP, partitioned and AD, against v2.0.0 at 10⁻⁹): **passes** (array 54336408, check 54336409): GM1 and AP2, partitioned and AD, reproduce the stored A_crit, K, D and r with relative difference 0 and the misfit to 4 × 10⁻¹⁵.


## 3. E*–R* on the lidar (directive 2.2)

Measured on the lidar alone (no model run): the 1,569 Addendum 23 crest pixels inside the polygon (285 segments), C_ht the 11 m quadratic
curvature at each, L_H and R along the lidar's D8 to the mapped-head network (the Addendum 23 relief-D route; every pixel reaches it), S̄ = R / L_H,
E* = 2 C_ht L_H / S_c and R* = S̄ / S_c on the steady nonlinear curve of Roering et al. (2007), verified against the integrated 1-D profile to
8 × 10⁻¹² before use (figure 1).

| network traced to | L_H median (m) | R median (m) | 2 S̄ / (C_ht L_H), median (68 %); 1 = linear | S_c (68 %) | E* median at the fit |
| --- | --- | --- | --- | --- | --- |
| **the mapped-head network (primary)** | 173 | 49.4 | **0.246 (0.232–0.258)** | **0.345 (0.327–0.363)** | 13.9 |
| the 876 m² network | 159 | 43.4 | 0.266 (0.251–0.283) | 0.354 (0.336–0.371) | 11.6 |
| A ≥ 10³ m² | 101 | 26.6 | 0.402 (0.382–0.425) | 0.389 (0.373–0.404) | 6.8 |
| A ≥ 10⁴ m² | 172 | 55.1 | 0.240 (0.229–0.252) | 0.365 (0.348–0.381) | 13.2 |

**The linear-limit test.** On a steady linear-diffusion hillslope S̄ = C_ht L_H / 2, so the normalised ratio 2 S̄ / (C_ht L_H) is 1 (Addendum 8
wrote the limit as S̄ = C_ht L_H; `er_star.py` records the correction and the figure's dashed line is R* = E*/4). The lidar's median is 0.246
with its 68 % interval entirely below 0.26: the hillslopes have a quarter of the mean gradient their crest curvature and length would give
under linear diffusion, on every network (0.24–0.40). This is the planner's first expectation, held by a wide margin, and it is the same fact
as Addendum 25's "crests 4.3 × the flanks' median curvature" seen through hillslope length and relief rather than through curvature bins.

**S_c.** The least-squares fit of log R* against the curve gives S_c = 0.345 (68 % 0.327–0.363) on the primary network and 0.35–0.39 on the
three others; every fit is interior to its bounds. At that S_c the crest pixels sit at E* ≈ 14 (16–84 % 4.7–25.5), far up the curve where R*
approaches 1: the hillslopes' mean gradient is close to S_c itself (S̄ median 0.281, so S̄ / S_c ≈ 0.81), and the fit is a statement that the
flanks are near-planar at a gradient of about 0.35 while the crests are sharp. This S_c is a quarter of the commonly quoted 1.25 and below the
lowest value of the directive's grid (0.4); it depends on neither U nor D. It is also well below the lidar's median hillslope gradient (0.370,
Addendum 25, over all hillslope cells) and its 84th percentile (0.56): on a steady nonlinear hillslope no cell can be steeper than S_c, so an
S_c of 0.345 can only be the critical slope of the crest-to-channel paths the E*–R* method samples (mean gradient along the D8 from a crest
pixel), not of every cell; section 7 returns to this.


## 4. Part A: the nonlinear split model at the field D (directive 2.3–2.4); readings N-1 to N-3

**The runs.** Each run is a descent in S_c from the linear solution: S_c = 10¹² (the linear check), five continuation steps from 16 to 3.0, then
the directive's 20 grid values from 2.0 downward, each started from the nearest converged surface. The linear check reproduces the Addendum 25
field-value misfits to 10⁻¹² relative (16,150.5, 8,996.9 and 3,430.5 m² for A1, A2, A3). Figure 2 shows misfit against S_c.

| run | U (m/Myr) | D (m²/yr) | best S_c | ÷ E*–R* S_c | misfit in polygon (m²) | ÷ linear split best (416.0) | ÷ AD best (611.6) | whole domain (m²) | interior cells at the clip | converged / no steady / not converged | N-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A1 (primary)** | 65 | 0.0025 | 0.561 | 1.63 | **550.6** | **1.32** | 0.90 | 813.3 | 0.89 % | 18 / 3 / 4 | **holds** |
| A2 | 65 | 0.0032 | 0.724 | 2.10 | 597.0 | 1.44 | 0.98 | 1,033.7 | 0.32 % | 17 / 2 / 5 | passes the same test |
| A3 | 35 | 0.0025 | 0.561 | 1.63 | 537.2 | 1.29 | 0.88 | 760.5 | 0.83 % | 18 / 2 / 4 | passes the same test |
| A4 (K fitted) | 65 | 0.0025 | – | – | – | – | – | – | – | 1 / 7 / 7 | stopped (below) |
| A5 (S_c = 0.345, nothing fitted) | 65 | 0.0025 | 0.345 | 1.00 | no steady solution | – | – | – | 75 % | – | no steady solution |

**N-1 holds.** A1's best converged solution misfits 550.6 m², 1.32 × the linear split best fit, under the 624 m² limit. The nonlinear law
lowers the misfit 29-fold from the linear field-value run (16,150 m²). It does not reach the linear split model fitted with a free D (416.0 m²).

**The best S_c is set by the steady floor, not by a minimum.** In A1 the misfit falls monotonically with S_c down to the last converged value:

| S_c (A1) | 1.016 | 0.857 | 0.788 | 0.724 | 0.665 | 0.611 | 0.561 | 0.516 | 0.474 | 0.345 (A5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| outcome | converged | converged | converged | converged | not converged | not converged | **converged** | no steady | no steady | no steady |
| misfit (m²) | 941.5 | 749.7 | 681.5 | 629.2 | (591.3) | (565.5) | **550.6** | (545.6) | (549.2) | (580.6) |
| interior cells at the clip | 0.03 % | 0.12 % | 0.23 % | 0.35 % | 0.44 % | 0.56 % | 0.89 % | 1.33 % | 1.80 % | 75 % |

Values in brackets are the solver's last iterate, not a steady solution. The interior clipped share crosses the 1 % rule between 0.561 and 0.516
in all three runs. The bracketed values bottom out near 546 m² at S_c ≈ 0.52, so lower S_c would gain at most about 1 % in misfit. The parabolic
refinement did not run for any of A1 to A3, because the minimum is at the edge of the converged range. In A2 the three values below 0.724
(0.665, 0.611, 0.561) did not converge, so its best S_c is 0.724 by solver failure, not by the steady floor; its last iterate at 0.561 misfits 544.0 m². In A3 the last iterates suggest a shallow minimum near S_c = 0.61 (535.3 m², not converged), 0.4 % below the converged best.

**N-2 fails.** The A1 S_c of 0.561 is 1.63 × the E*–R* S_c of 0.345; the limit is 1.5 × (0.518). Stated plainly, as the directive asks: N-1 holds
only at an S_c below 0.8. It also holds at one converged evaluation only: the next converged S_c, 0.724, misfits 629.2 m² (1.51 ×), just over the limit, and the two values between (0.665 and 0.611) did not converge. At the commonly quoted S_c of 1.25 the misfit is about 1,300 m² (3.1 ×).

**A5: no steady solution at the E*–R* S_c.** The descent ends after two no-steady outcomes in a row, so S_c = 0.345 was not reached; it was run
separately (54439851) from the 0.561 surface. Newton's line search failed after 23 iterations with 75 % of the interior hillslope cells at the
clip. The last iterate misfits 580.6 m², but it is not a solution (its mass check is off by a factor 33), so A5 has no misfit to report.

**A4: stopped by the stop rule.** A4 took K/K₀ on {0.7, 0.85, 1.0, 1.2, 1.4} at S_c = 0.611, 0.561 and 0.516, each started from the A1 surface
at that S_c. Seven of the 15 evaluations ended `not_converged` (47 %, over the 30 % rule); Newton met its stopping test on only 2, both at K = K₀.
The one converged evaluation is A1's own best. No K was fitted and no A4 surface is reported. The stage did not test the stop rule between K
values, so it ran to the end (6.6 h, 13.3 core-hours); this is a deviation (Appendix E). The cause is the start: a changed K moves every channel
elevation, and Newton from the A1 surface cannot follow at S_c values this close to the steady floor.

**The solver record.** 73 evaluations in A1 to A3 (25, 24, 24) and 15 in A4. In A1 to A3, 13 ended `not_converged` (16 %, 21 %, 17 %; under the stop rule):
S_c = 1.425, 0.933, 0.665 and 0.611 failed in all three runs and 0.561 in A2. Their neighbours converged, so the failures are the line search
from a particular start, not the absence of a solution. The mass check holds to 7 × 10⁻¹³ relative on every Newton-converged evaluation.

**Crests and slopes (N-3; figure 3).** Measured as in Addendum 25: 1,569 lidar crest pixels, 1,937,402 hillslope cells inside the study area.

| surface | S_c | crest curvature, m⁻¹ (68 %) | ÷ lidar | ÷ U/D | median hillslope gradient (16–84 %) | ÷ lidar | mean hillslope residual (m) | N-3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real landscape (lidar) | – | 0.0139 (0.0132–0.0147) | 1.00 | – | 0.370 (0.220–0.563) | 1.00 | 0.0 | – |
| **A1** | 0.561 | 0.0123 (0.0111–0.0131) | 0.89 | 0.47 | 0.433 (0.332–0.494) | 1.17 | +0.7 | **holds** |
| A2 | 0.724 | 0.0137 (0.0127–0.0143) | 0.98 | 0.67 | 0.481 (0.342–0.582) | 1.30 | +4.8 | fails (slopes) |
| A3 | 0.561 | 0.0100 (0.0093–0.0104) | 0.72 | 0.71 | 0.376 (0.278–0.449) | 1.02 | −1.8 | **holds** |
| A5, last iterate (not a solution) | 0.345 | 0.0053 | 0.38 | 0.21 | 0.352 | 0.95 | −5.5 | fails |
| A1 linear check (Addendum 25 field values) | ∞ | 0.0260 | 1.87 | 1.00 | 1.296 (0.655–2.268) | 3.50 | +92.2 | fails |

**N-3 holds for A1 and A3 and fails for A2.** A1 and A3 are the first surfaces of Addenda 25 and 26 inside the crest-and-slope box. The mean
hillslope residual falls from +92 m (linear, field D) to +0.7 m in A1. Two things differ from the lidar. The model's hillslope gradients are
narrower: the 16–84 % range is 0.33–0.49 in A1 against 0.22–0.56 in the lidar, because no steady cell can exceed S_c. And the crest curvature
read at the lidar's crest pixels is 0.47 × U/D in A1, not U/D as on every linear surface (section 6).

**Curvature against gradient (figure 4).** On the A1 surface the median curvature falls from 0.025 m⁻¹ on the gentlest cells (gradient below
0.05; U/D is 0.026) to zero at a gradient of 0.5, as a critical-slope law requires. The lidar's does not: it stays at 0.001–0.009 m⁻¹ in every
bin up to 0.75. The overall medians are close (A1 0.0041 m⁻¹ at a median gradient of 0.433; lidar 0.0032 at 0.370), but the model reaches them by a
decline that the lidar does not show. Above a gradient of 0.55 the model's bins hold few cells, those beside channels, and are noisy.

## 5. Part B: the AD and split fits against grid spacing (directive 3); readings G-1 and G-2

**The grids (directive 3.1).** The full-site filled 1 m lidar block-meaned to 2, 4 and 8 m, pit-filled and D8-routed over the whole site, and
the domain cut on each grid by the Addendum 23 rule (polygon exits with A ≥ 10⁴ m², the basins above them): four fixed outlets on every grid,
3.07–3.09 km² against 3.145 at 1 m, 0.996 / 0.993 / 0.987 of each coarse domain inside the 1 m domain (the 1 m domain's share covered 0.973 /
0.971 / 0.967). The 876 m² channel set, seeded from the same 137 Addendum 23 head cells, holds 20,995 / 9,907 / 4,705 / 2,308 cells at 1 / 2 /
4 / 8 m (the cell count halves per doubling, as a line of cells should). One 8 m cell (area 19,648 m²) is joined to the rest of the domain only
diagonally and is held at its observed elevation (Appendix E, item 7). k_s re-measured by χ–z on the coarse grids rises from 4.86 to 5.18, 5.47
and 5.66 (K₀ on the grid 0.94, 0.89, 0.86 × the 1 m value): the reference K₀ stays the 1 m measurement, as the directive fixes, and the
grid-measured values are shown beside it (figure 5, grey crosses).

**The fits (directive 3.2–3.3; figures 5 and 6).**

| spacing (m) | AD K ÷ K₀ | AD D (m²/yr) | AD r = K/D | AD misfit (m²) | split K ÷ K₀ | split D (m²/yr) | split D ÷ relief D | split misfit (m²) | split ÷ AD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (Addendum 23) | 8.58 | 0.00091 | 0.126 | 611.6 | 0.893 | 0.0198 | 0.99 | 416.0 | 0.68 |
| 2 | 5.18 | 0.00101 | 0.069 | 593.3 | 0.858 | 0.0212 | 1.06 | 472.0 | 0.80 |
| 4 | 3.36 | 0.00126 | 0.036 | 510.2 | 0.805 | 0.0271 | 1.35 | 430.5 | 0.84 |
| 8 | 2.26 | 0.00140 | 0.021 | 472.4 | 0.784 | 0.0283 | 1.41 | 421.5 | 0.89 |

**G-1 holds.** The AD model's fitted K falls from 8.58 × K₀ at 1 m to 5.18, 3.36 and 2.26 × at 2, 4 and 8 m, a factor 3.8 between 1 and 8 m
(the rule asks for 2), close to K ∝ Δx^(−0.64); its D rises only from 0.00091 to 0.00140 m²/yr, so the ratio r = K/D that the elevation
field fixes (Addendum 25) falls six-fold. The AD optimum is interior to the box on every grid. Extrapolating the power law, the AD K would reach K₀
at a spacing of about 30 m; the two values do not meet at any spacing the lidar resolves.

**G-2 fails, on D.** The split model's K stays within 0.88–0.96 × its 1 m value (0.78–0.86 × K₀ at every spacing, inside the directive's 0.8–1.25
band on K), but its D rises from 0.0198 to 0.0212, 0.0271 and 0.0283 m²/yr: 1.07 × at 2 m (inside), 1.37 and 1.43 × at 4 and 8 m (outside
the 0.8–1.25 band). The split D is tied to the hillslope relief (Addendum 25), and the block mean lowers the crests and raises the hollows: on
an 8 m grid the lidar's hillslopes are smoother than at 1 m (the lidar resampled from 8 m back to 1 m has 0.79 × the 1 m crest curvature,
table above), so a linear hillslope needs a larger D to reproduce the same relief with less curvature. The change is a property of the
coarsened lidar, not of the channel cells' load; the AD K change is the opposite kind: it goes the way the per-cell load goes.

**The channel-cell load (directive 3.3, the structural explanation of Addendum 25).** On the AD surface of each grid the diffusive influx per
unit cell area into the cells with A ≥ 10⁴ m², D ∇²z, has a median of 6.6 U at 1 m, 3.7 U at 2 m, 2.3 U at 4 m and 1.4 U at 8 m (6.0, 3.4, 2.1,
1.3 U on the 876 m² network): close to 1/Δx, as a fixed hillslope flux U L_H per metre of channel delivered into a cell of width Δx must be. Each
channel cell removes that load plus its own U with the stream-power term K A^m S, so the K the fit needs falls with the load, and would reach
the channel-profile K₀ only when the load per cell became comparable with U. The hillslope cells of the same surface (A < 10³ m²) have a
median load of −0.3 U (they export sediment, as hillslopes do; the AD model's K A^m S term carries the rest of their lowering, which is why
its D is small). The AD channel steepness over the lidar's on the 10⁴ m² network (the resolution-sweep estimator, θ = 0.33) is 0.84, 0.83, 0.87
and 0.87 at 1, 2, 4 and 8 m: the fitted AD channels are about 15 % less steep than the real ones on every grid, a constant, not the 1/Δx fall
the manuscript's sweep shows at the per-tile *measured* K and D (that sweep held K at K₀; here K is re-fitted at each spacing and absorbs the
load). The AD crest curvature at the lidar's crest pixels falls from 3.14 × the lidar's at 1 m to 2.94, 2.51 and 1.76 × at 2, 4 and 8 m (the
coarsened lidar itself reads 0.98, 0.97 and 0.79 × its 1 m value through the same resampling): as the channel cells widen and K falls, (U − K A^m S)/D at the crests falls with it.

**Misfit against spacing (figure 6).** The AD misfit falls from 612 to 593, 510 and 472 m² and the split misfit moves from 416 to 472, 431 and
422 m²; the split model beats the AD model on every grid (0.68, 0.80, 0.84, 0.89 ×) and the gap narrows as the cells widen. The four values of
a model are on different cell sets (each grid's own polygon cells), so the trend mixes the models' behaviour with the smoothing of the target;
the ratio between the models at a given spacing is the comparison that holds.


## 6. The planner's expectations (directive section 6)

| expectation | value | held |
| --- | --- | --- |
| E*–R*: the lidar's median S̄ / (C_ht L_H) well below 1 | 0.246 (68 % 0.232–0.258) on the normalised ratio | held |
| A1: misfit falls well below the linear field-value run (16,150 m²) | 550.6 m², 0.034 × | held |
| A1: crests stay about 1.9 × the lidar's at U = 65, since crest curvature is set by U/D | 0.89 × (0.47 × U/D) | **not held** |
| A3 (U = 35): crests close to the lidar's; misfit no worse than A1 | crests 0.72 ×; 537.2 against 550.6 m² | held |
| S_c below the commonly quoted 1.25, possibly well below | 0.561 | held |
| AD: fitted K ÷ K₀ falls as spacing grows | 8.58, 5.18, 3.36, 2.26 at 1, 2, 4, 8 m | held |
| Split model: K ÷ K₀ and D nearly unchanged with spacing | K 0.96, 0.90, 0.88 ×; D 1.07, 1.37, 1.43 × the 1 m values | **not held** (D) |

Five of seven held. The operational form of each is in Appendix A.

**The crest expectation.** The planner expected crest curvature to stay at U/D whatever S_c is. At the very crest it does: the gentlest cells of
the A1 surface have a median curvature of 0.025 m⁻¹ against U/D = 0.026 (figure 4). But the convex cap of a nonlinear hillslope is narrow. The
distance from the crest at which the gradient reaches about half of S_c is D S_c / 2U, 10.8 m in A1, the width of the 11 m window that
measures curvature. The window therefore averages the cap with the planar flanks, and the lidar's crest pixels are not exactly the model's
crests. The measure reads 0.0123 m⁻¹, 0.47 × U/D.

## 7. What the evidence supports, and where it is weak

**Observations.**
1. With the field D, the measured K₀ and U = 65 m/Myr, the nonlinear split model has a converged steady solution within 1.32 × the linear split
   best fit, at S_c = 0.561. That is the only converged A1 evaluation under the 1.5 × limit; at S_c = 0.724 the misfit is 1.51 ×.
2. The same surface has 0.89 × the lidar's crest curvature and 1.17 × its median hillslope gradient, with a mean hillslope residual of +0.7 m.
3. Over the converged evaluations the misfit falls monotonically with S_c to the lowest value that has a steady solution; the best S_c is the steady floor in A1 and A3.
4. The lidar's E*–R* S_c is 0.345 on the primary network and 0.35–0.39 on three others. No steady solution exists there: 75 % of cells reach the clip.
5. The best nonlinear fit (550.6 m²) is worse than the linear split model with a free D (416.0 m²) and better than the AD best fit (611.6 m²).
6. The AD model's fitted K falls 3.8-fold from 1 to 8 m spacing and its channel-cell load falls as 1/Δx; the split model's K changes by 12 %.
7. The split model's fitted D rises 1.43 × from 1 to 8 m; the coarsened lidar has 0.79 × the 1 m crest curvature at 8 m.

**Interpretation.**
- The conflict Addendum 25 found between the field D and the relief D is removed by a critical-slope hillslope law, at the cost of one fitted
  parameter. The relief is then set by S_c and the crests by U/D, so the field D no longer has to carry the relief.
- Addendum 25 needed U = 35 m/Myr to match the lidar's crests at the field D. That may be a measurement effect: on a nonlinear surface the
  11 m window reads about half of U/D, so U = 65 m/Myr gives 0.89 × the lidar's value. This is one surface and one window; it is not tested.
- The fitted S_c is lower than hillslope transport studies usually report (about 1.0–1.25), and N-1 holds only below 0.8. This is the same
  pattern the earlier Gabilan Mesa work found.
- The AD model's K is a grid-dependent quantity, as Addendum 25's load argument predicted. It should not be compared with K₀ at any one spacing.

**Where the evidence is weak.**
- **The fitted S_c is a floor, not a minimum.** It depends on the 1 % rule for "no steady solution" and on which evaluations the solver
  happened to converge. At S_c = 0.561, 0.89 % of interior cells are at the clip, just under the rule. A2's best S_c (0.724) is set by three
  solver failures below it.
- **N-2 rests on an E*–R* value that may not be a valid reference here.** In figure 1 the bin medians of R* are flat at about 0.8 over two
  decades of E*; the data do not follow the curve's rise, so the fit reads a level, the hillslopes' mean gradient. The fitted 0.345 is below the
  lidar's own median hillslope gradient (0.370), which a steady critical-slope surface cannot have. The model fit and the lidar both say S_c is low; they disagree by 1.6 ×.
- **The lidar has steeper cells than any steady solution allows.** Its 84th percentile gradient is 0.56, the A1 S_c. The model matches the median
  gradient by having a narrower distribution, and the lidar's curvature does not decline with gradient as the model's does (figure 4).
- **A4 gives no information on K.** Whether a fitted K would stay near K₀ with nonlinear hillslopes is untested.
- **N-1 holds at a single evaluation.** A1 passes at S_c = 0.561 (1.32 ×) and misses at 0.724 (1.51 ×); the passing solution has 0.89 % of interior cells at the clip against a rule of 1 %.
- **Solver robustness.** 13 of 73 evaluations in A1 to A3 failed at S_c values whose neighbours converged. The Newton cap on the domain was 25
  iterations, not Addendum 9's 50.
- **A3 beats A1 by 2 % in misfit** (537.2 against 550.6 m²). That is not a basis for preferring U = 35 m/Myr.
- **G-2's failure on D mixes two things:** the model and the block-mean smoothing of the target. The four spacings are fitted to different surfaces.

## 8. Decisions needed

1. **A4.** Rerun with continuation in K (small steps from K₀, each started from the previous converged surface) at S_c = 0.561 to 0.724, or
   drop it? I recommend the rerun, at about 10–15 core-hours, because it is the only test of whether K stays at K₀.
2. **The S_c floor.** Accept S_c ≈ 0.56 as "the lowest steady value", or resolve it? Resolving means re-running the failed values 0.665 and 0.611
   in A1 to A3 and 0.561 in A2 from a different start, and stating the result against the 1 % rule at two other thresholds (0.5 % and 2 %).
3. **The reference for N-2.** Keep the E*–R* S_c as the independent value, given that it is below the lidar's median gradient and the data do
   not follow the curve? An alternative is an upper percentile of the lidar's hillslope gradient.
4. **The crest measure.** Re-measure the lidar and the Part A surfaces with Heimsath's 5 m Laplacian and on each surface's own crest set, to test
   whether the U = 35 crest match of Addendum 25 is a window effect?
5. **G-2.** Restate it against each grid's own relief D, which would separate the smoothing of the target from the model?
6. **N15.** The package change is on `v2.3-tiles` only, with the gate passing. Merge to `main` now or with the next release? Nothing is merged or tagged.

## 9. Appendices

### A. Rules and verdicts (directive section 6)

| reading | rule | value | result |
| --- | --- | --- | --- |
| N-1, the split model works at the field D with nonlinear hillslopes | A1 (U = 65, D = 0.0025, K = K₀, S_c fitted) misfit ≤ 1.5 × the linear split best fit (624 m²), converged | 550.6 m², 1.32 × (converged, S_c 0.561); A2 1.44 ×, A3 1.29 ×, A5 no steady solution at S_c 0.345 | **holds** |
| N-2, a plausible S_c | the A1 S_c within a factor 1.5 of the E*–R* S_c (0.345: 0.230–0.518) | A1 S_c 0.561, 1.63 × the E*–R* value; below 0.8 | **fails** |
| N-3, crests and slopes: A1 | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139) and median gradient within 0.8–1.25 × (0.370) | crests 0.89 ×, slopes 1.17 × | **holds** |
| N-3, crests and slopes: A2 | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139) and median gradient within 0.8–1.25 × (0.370) | crests 0.98 ×, slopes 1.30 × | **fails** |
| N-3, crests and slopes: A3 | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139) and median gradient within 0.8–1.25 × (0.370) | crests 0.72 ×, slopes 1.02 × | **holds** |
| N-3, crests and slopes: A5 | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139) and median gradient within 0.8–1.25 × (0.370) | crests 0.38 ×, slopes 0.95 × on the last iterate; no steady solution | **fails** |
| G-1, AD depends on grid spacing | the AD fitted K ÷ K₀ changes by more than a factor 2.0 between 1 and 8 m | K ÷ K₀: 1 m 8.58, 2 m 5.18, 4 m 3.36, 8 m 2.26; 8 m ÷ 1 m = 0.26 | **holds** |
| G-2, the split model does not | the split model's fitted K ÷ K₀ and D each within 0.8–1.25 × their 1 m values at 2, 4 and 8 m | 2 m: K ÷ K₀ 0.96 ×, D 1.07 × the 1 m values; 4 m: K ÷ K₀ 0.90 ×, D 1.37 × the 1 m values (outside); 8 m: K ÷ K₀ 0.88 ×, D 1.43 × the 1 m values (outside) | **fails** |

The planner's expectations (directive section 6):

| expectation | as operationalised | value | held |
| --- | --- | --- | --- |
| E*–R*: the lidar's median S̄ / (C_ht L_H) well below 1 (crests 4.3 × the flanks) | normalised ratio median < 0.67 with the 68 % interval below 1 (the Addendum 8 rule) | 0.246 (68 % 0.232–0.258) | held |
| A1: misfit falls well below the linear field-value run (16,150 m²) | best A1 misfit < 0.5 × 16,150 | 550.6 m², 0.034 × | held |
| A1: crests stay about 1.9 × the lidar's at U = 65 (crest curvature set by U/D) | crest ratio (a) within 1.9 ± 25 % (1.4–2.4) | 0.89 × (0.47 × U/D) | not held |
| S_c below the commonly quoted 1.25, possibly well below | A1 S_c < 1.25 | 0.561 | held |
| A3 (U = 35): crests close to the lidar's; misfit no worse than A1 | crest ratio within 0.67–1.5 and A3 best misfit ≤ A1 best | crests 0.72 ×; misfit 537.2 against A1 550.6 | held |
| AD: fitted K ÷ K₀ falls as spacing grows | K ÷ K₀ decreasing from 1 to 2 to 4 to 8 m | 1 m 8.58, 2 m 5.18, 4 m 3.36, 8 m 2.26 | held |
| Split model: K ÷ K₀ and D nearly unchanged with spacing | G-2 holds | 2 m: K ÷ K₀ 0.96 ×, D 1.07 × the 1 m values; 4 m: K ÷ K₀ 0.90 ×, D 1.37 × the 1 m values (outside); 8 m: K ÷ K₀ 0.88 ×, D 1.43 × the 1 m values (outside) | not held |

### B. The checks

- Linear check, A1: the nonlinear model at S_c = 10¹² (tolerance_at_start, converged) misfits 16150.5 m² inside the polygon against the Addendum 25 field-value run's 16150.5 (relative difference +2.4e-12).
- Linear check, A2: the nonlinear model at S_c = 10¹² (tolerance_at_start, converged) misfits 8996.9 m² inside the polygon against the Addendum 25 field-value run's 8996.9 (relative difference +1.0e-12).
- Linear check, A3: the nonlinear model at S_c = 10¹² (tolerance_at_start, converged) misfits 3430.5 m² inside the polygon against the Addendum 25 field-value run's 3430.5 (relative difference +3.5e-12).
- Mass check, A1: the hillslope flux into the channel and outlet cells equals U × the hillslope area to a relative 3.7e-13 at worst over the Newton-converged evaluations of the run's 25 (the sum of the hillslope equations at the Newton residual).
- Mass check, A2: the hillslope flux into the channel and outlet cells equals U × the hillslope area to a relative 5.4e-13 at worst over the Newton-converged evaluations of the run's 24 (the sum of the hillslope equations at the Newton residual).
- Mass check, A3: the hillslope flux into the channel and outlet cells equals U × the hillslope area to a relative 7.0e-13 at worst over the Newton-converged evaluations of the run's 24 (the sum of the hillslope equations at the Newton residual).
- Mass check, A4: the hillslope flux into the channel and outlet cells equals U × the hillslope area to a relative 1.7e-13 at worst over the Newton-converged evaluations of the run's 15 (the sum of the hillslope equations at the Newton residual).
- The E*–R* curve: the published form against the integrated 1-D steady profile, max relative difference 7.9e-12 over E* = 0.01–50 (tolerance 1e-6); linear limit R*/E* → 0.2500.
- The Part A pilot: 7 nonlinear evaluations; the first (from the linear solution) 80 min, continuation mean 14 min (88 s per Newton iteration, 10.6 iterations mean); estimate 60 core-hours for Part A at 2 CPUs (35 without A2 and A4) against the guard of 150.
- AD profile at 2 m: 216 factorisations at 12.6 s; optimum interior.
- Grid 2 m: 1 4-connected components of the domain, 0 without an outlet (0 cells held at the observed elevation; 0 in the polygon, 0 on the 876 m² network).
- AD profile at 4 m: 214 factorisations at 1.7 s; optimum interior.
- Grid 4 m: 1 4-connected components of the domain, 0 without an outlet (0 cells held at the observed elevation; 0 in the polygon, 0 on the 876 m² network).
- AD profile at 8 m: 213 factorisations at 0.3 s; optimum interior.
- Grid 8 m: 3 4-connected components of the domain, 1 without an outlet (1 cells held at the observed elevation; 1 in the polygon, 0 on the 876 m² network).

### C. Run ids, inputs and checksums

- Run directory `$GROUP_HOME/lemcvt_results/20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing/`: `erstar/` (erstar.json, erstar_pixels.parquet),
  `nl/` (A1_rows.parquet, A2_rows.parquet, A3_rows.parquet, A4_rows.parquet: one row per evaluation; pilot_A1.json, grid_*.json, refine_*.json,
  a4.json, summary.json), `surfaces/` (every evaluation's surface, float32), `grids/dx{2,4,8}/` (grid.npz, grid.json), `fits/`
  (dx{2,4,8}_{AD,split}.json, the AD profiles and the surfaces), `measures/` (measures_A.json, measures_B.json), `post/` (metrics.json,
  rules.json, tables.md, captions.json); every job wrote a `job.json`.
- Addendum 23 run (read only: the domain, the polygon, the four outlets, the crest pixel set, the 876 m² and mapped-head networks, the 12 m
  statistics through Addendum 21, the AD and split fits): `$GROUP_HOME/lemcvt_results/20261124T173105Z_a23_ttv_domain_roads_heads_channelization/`.
- Addendum 25 run (read only: the field-value misfits for the linear check, the lidar's crest and steepness measures, the baselines, the
  figure-1 and figure-5 surfaces): `$GROUP_HOME/lemcvt_results/20261201T175636Z_a25_ttv_independent_D/`.
- TTV full-site 1 m grids (the Part B block means): `$GROUP_HOME/lemcvt_results/20261118T160326Z_a15_stage_b/grid_TTV/`.
- Git: every job ran with the working tree of this addendum at e544769 plus the N15 change (`git=e544769` in every job log); the change and the
  scripts are committed with this report.


### D. Slurm accounting

| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |
|---|---|---|---|---|---|---|---|---|
| 54335147 | a26_tests_start | COMPLETED | 00:04:26 | 01:00:00 | 2 | 0.148 | 1235744K | a26_tests_start (state check at e544769: ruff, mypy, pytest without data) |
| 54336399 | a26_nl | CANCELLED by 313293 | 00:49:27 | 05:00:00 | 2 | 1.648 | 14641604K | a26_nl A1 pilot (5 evaluations: the linear check and 4 nonlinear; no estimate exists yet, 5 h limit) |
| 54336402 | a26_erstar | COMPLETED | 00:00:28 | 00:40:00 | 1 | 0.008 | 1231280K | a26_erstar (section 2.2: S_c from the lidar) |
| 54336404 | a26_tests_after | COMPLETED | 00:04:07 | 01:00:00 | 2 | 0.137 | 1219036K | a26_tests_after (full suite with the N15 package change) |
| 54336408_0 | a26_gate | COMPLETED | 03:19:18 | 12:00:00 | 1 | 3.322 | 2796964K | a26_gate (the Addendum 18 regression gate: GM1 v2m and AP2 pamap, partitioned and AD, after N15) |
| 54336408_1 | a26_gate | COMPLETED | 06:20:11 | 12:00:00 | 1 | 6.336 | 2509520K | a26_gate (the Addendum 18 regression gate: GM1 v2m and AP2 pamap, partitioned and AD, after N15) |
| 54336408_2 | a26_gate | COMPLETED | 02:02:31 | 12:00:00 | 1 | 2.042 | 3397012K | a26_gate (the Addendum 18 regression gate: GM1 v2m and AP2 pamap, partitioned and AD, after N15) |
| 54336408_3 | a26_gate | COMPLETED | 02:05:21 | 12:00:00 | 1 | 2.089 | 3486636K | a26_gate (the Addendum 18 regression gate: GM1 v2m and AP2 pamap, partitioned and AD, after N15) |
| 54336409 | a26_gatecheck | COMPLETED | 00:00:17 | 00:30:00 | 1 | 0.005 | 40512K | a26_gatecheck (afterany:54336408: the gate verdict at 1e-9) |
| 54336670 | a26_grids | COMPLETED | 00:01:17 | 01:30:00 | 2 | 0.043 | 10502960K | a26_grids dx 2 (block mean, fill, D8, domain, networks, k_s; no estimate: 90 M cells, the Addendum 15 full-site routing took 3-4 min) |
| 54336673 | a26_grids | COMPLETED | 00:00:51 | 01:30:00 | 2 | 0.028 | 7728072K | a26_grids dx 4 |
| 54336677 | a26_grids | COMPLETED | 00:00:37 | 01:30:00 | 2 | 0.021 | 8170456K | a26_grids dx 8 |
| 54336685 | a26_fit | COMPLETED | 00:00:33 | 01:00:00 | 1 | 0.009 | 1736348K | a26_fit split dx 2 (afterok:54336670) |
| 54336698 | a26_fit | COMPLETED | 00:00:29 | 01:00:00 | 1 | 0.008 | 980516K | a26_fit split dx 4 (afterok:54336673) |
| 54336699 | a26_fit | FAILED | 00:00:31 | 01:00:00 | 1 | 0.009 | 779976K | a26_fit split dx 8 (afterok:54336677) |
| 54336701 | a26_fit | COMPLETED | 00:02:32 | 01:00:00 | 1 | 0.042 | 2344564K | a26_fit AD pilot dx 2 (afterok:54336670; 10 factorisations, the estimate) |
| 54337222 | a26_grids | COMPLETED | 00:01:17 | 01:30:00 | 2 | 0.043 | 11007636K | a26_grids dx 2 (rebuilt: unanchored 4-connected components held fixed; 1 cell at 8 m) |
| 54337224 | a26_fit | COMPLETED | 00:00:34 | 01:00:00 | 1 | 0.009 | 1572268K | a26_fit split dx 2 (afterok:54337222) |
| 54337246 | a26_fit | COMPLETED | 00:46:30 | 01:40:00 | 1 | 0.775 | 2384536K | a26_fit AD profile dx 2 (afterok:54337222; pilot 12.2 s per factorisation at 2 m -> 0.78 h; limit 01:40:00) |
| 54337250 | a26_grids | COMPLETED | 00:00:45 | 01:30:00 | 2 | 0.025 | 7586348K | a26_grids dx 4 (rebuilt: unanchored 4-connected components held fixed; 1 cell at 8 m) |
| 54337264 | a26_fit | COMPLETED | 00:00:30 | 01:00:00 | 1 | 0.008 | 585472K | a26_fit split dx 4 (afterok:54337250) |
| 54337266 | a26_fit | COMPLETED | 00:06:38 | 00:45:00 | 1 | 0.111 | 845816K | a26_fit AD profile dx 4 (afterok:54337250; pilot 12.2 s per factorisation at 2 m -> 0.78 h; limit 00:45:00) |
| 54337271 | a26_grids | COMPLETED | 00:00:35 | 01:30:00 | 2 | 0.019 | 7812596K | a26_grids dx 8 (rebuilt: unanchored 4-connected components held fixed; 1 cell at 8 m) |
| 54337273 | a26_fit | COMPLETED | 00:00:30 | 01:00:00 | 1 | 0.008 | 780116K | a26_fit split dx 8 (afterok:54337271) |
| 54337275 | a26_fit | COMPLETED | 00:01:26 | 00:45:00 | 1 | 0.024 | 556776K | a26_fit AD profile dx 8 (afterok:54337271; pilot 12.2 s per factorisation at 2 m -> 0.78 h; limit 00:45:00) |
| 54339502 | a26_probe | CANCELLED by 313293 | 00:45:20 | 01:30:00 | 2 | 1.511 | 42391180K | a26_probe (timing of one Newton iteration's Jacobian assembly, LU under three orderings; informs the estimate) |
| 54341310 | a26_nl | COMPLETED | 01:48:41 | 03:00:00 | 2 | 3.623 | 14828228K | a26_nl A1 pilot, second submission (54336399 cancelled after 42 min on the direct start at S_c 2; now the linear check, the ladder 16-3.0 and S_c 2.0; Newton capped at 25; probe: 75 s per iteration) |
| 54341340 | a26_measB | COMPLETED | 00:00:51 | 01:00:00 | 1 | 0.014 | 2006856K | a26_measures part B (afterok:54337246, the 2 m AD profile; crest curvature, steepness ratio, channel-cell load at 1, 2, 4, 8 m) |
| 54342702 | a26_post | COMPLETED | 00:00:19 | 00:20:00 | 1 | 0.005 | 423000K | a26_post (first pass: E*-R* and Part B tables and readings; Part A pending) |
| 54342708 | a26_figs | COMPLETED | 00:00:25 | 00:30:00 | 1 | 0.007 | 1325832K | a26_figs (afterok:54342702; first pass: figures 1, 5, 6 and the Addendum 25 figure 4 re-render) |
| 54351561 | a26_nl | COMPLETED | 04:15:48 | 08:00:00 | 2 | 8.527 | 14969732K | a26_nl A1 grid (afterok:54341310 the pilot; ~20 evaluations x 12 min estimated from the ladder's 11 iterations at 85-90 s; limit 8 h) |
| 54351569 | a26_nl | COMPLETED | 05:19:20 | 12:00:00 | 2 | 10.644 | 15140044K | a26_nl A2 grid (afterok:54341310; linear check + ladder + 21 grid values, ~6 h estimated; limit 12 h) |
| 54351571 | a26_nl | COMPLETED | 05:27:34 | 12:00:00 | 2 | 10.919 | 15055444K | a26_nl A3 grid (afterok:54341310; as A2; limit 12 h) |
| 54351574 | a26_nl | COMPLETED | 00:00:29 | 02:30:00 | 2 | 0.016 | 1355872K | a26_nl A1 refine (afterok:54351561; <= 6 evaluations, ~1.2 h; limit 2.5 h) |
| 54351579 | a26_nl | COMPLETED | 00:00:29 | 02:30:00 | 2 | 0.016 | 1319760K | a26_nl A2 refine (afterok:54351569) |
| 54351582 | a26_nl | COMPLETED | 00:00:29 | 02:30:00 | 2 | 0.016 | 1320664K | a26_nl A3 refine (afterok:54351571) |
| 54351589 | a26_nl | COMPLETED | 06:38:01 | 09:00:00 | 2 | 13.267 | 16097424K | a26_nl A4 (afterok:54351574 the A1 refine; 5 K values x (3 + refine) + K vertex, ~22 evaluations, ~4.4 h; limit 9 h) |
| 54369258 | a26_finish | COMPLETED | 00:00:49 | 00:40:00 | 1 | 0.014 | 1998856K | a26_finish dry run (collect, measures A, post, figs on the partial Part A rows, to test the chain; outputs overwritten by the final run) |
| 54369564 | a26_finish | COMPLETED | 00:00:48 | 00:40:00 | 1 | 0.013 | 2020812K | a26_finish (afterany: A4 54351589, the A2/A3 refines, the gate check; collect, measures A, post, figures on the complete Part A; < 2 min of work, one job for four short steps; limit 40 min) |
| 54439851 | a26_nl | COMPLETED | 00:30:25 | 01:10:00 | 2 | 1.014 | 14616728K | a26_nl A5 (A1 at the E*-R* S_c 0.345 alone: the descent's steady floor skipped it; at most 25 Newton iterations x 85 s = 35 min; limit 1 h 10) |
| 54439854 | a26_finish | COMPLETED | 00:00:45 | 00:40:00 | 1 | 0.013 | 2021052K | a26_finish final (afterany: A5 54439851; collect with the stop rule applied to A4, measures A, post, figures) |
| 54442153 | a26_finish | COMPLETED | 00:00:36 | 00:40:00 | 1 | 0.010 | 1136684K | a26_finish, last pass (the A5 surface marked as not a solution in figure 3 and the N-3 table; no new computation) |
| 54442154 | wrap | COMPLETED | 00:00:06 | 00:05:00 | 1 | 0.002 | 1044K | wrap (an empty job used only to wait on 54442153; 6 s; should have been sbatch --wait on the job itself) |

Core-hours used (sacct CPU time over every job and array task): **66.55**; the Part A guard was 150 core-hours.

### E. State check, decisions as applied, deviations

**At the start (2026-12-01 12:30 PST, sh03-ln01).** `v2.3-tiles` = `origin` = e544769 (the Addendum 25 report); working tree clean apart
from untracked files of earlier sessions and this directive; no job running; `/etc/agents/AGENTS.md` and its Slurm, storage and policy topic
files read. Tests on `serc` at e544769: 283 passed (54335147). The directive and the repo were compared on every number the directive quotes:
the best fits (416.0 and 611.6 m²), the field-value misfit 16,150 m², the crest curvatures 0.0139 and 0.0032 m⁻¹, K₀ 1.338 × 10⁻⁵ all agree.
The directive's expectation that the flux-form solver might accept the domain route "unchanged" did not hold (section 2); the change was made
under directive 1 ("a package change is allowed only where Part A needs it") with the four required tests. Nothing required a stop.

**Decisions as applied.** Every choice the directive left open (the same list heads `a26_common.py`):

1. **The solver.** Flux form, Newton (N11) with the tangent clip (N15); rtol 10⁻¹⁰ on the relative residual and 10⁻⁶ m on the update, as Addendum 9; the cap is
   25 iterations on the domain (Addendum 9 used 50; one iteration costs 75–90 s here). Every evaluation records the clip fraction two ways: over every hillslope cell (the Addendum 9 class) and
   over the hillslope cells not 4-adjacent to a channel or outlet cell (the Addendum 10 class, which decides the outcome); a NaN neighbour is
   a divide, not a fixed cell, and does not exclude a cell. `converged` needs the Newton stopping test and an interior clipped share below
   1 %; `no_steady_solution` is an interior clipped share of 1 % or more; `not_converged` anything else. The stop rule: more than 30 % of a
   run's evaluations `not_converged` ends it. Two `no_steady_solution` outcomes in a row end the descent in S_c (the lower values are
   recorded as skipped), since each further evaluation would cost a Newton run that cannot converge to an unclipped root.
2. **The S_c list.** The 20 log-spaced values from 0.4 to 2.0 plus the E*–R* value, visited from the largest down, each started from the
   previous converged surface (continuation); S_c = 10¹² first as the linear check, which must reproduce the Addendum 25 field-value
   misfit. Refinement: a parabola in log S_c through the three points around the grid minimum, evaluated and iterated up to 6 times, stopped
   when the vertex is within 0.5 % of an evaluated value or the minimum sits at the edge of the converged range.
3. **A4.** K/K₀ on {0.7, 0.85, 1.0, 1.2, 1.4} at the A1 best S_c and its two grid neighbours (started from the A1 surface at that S_c), a
   parabolic refinement in S_c per K, then one in log K through the three best K.
4. **A5** is the A1 evaluation at the E*–R* S_c (that value is on A1's list), not a separate run.
5. **Misfit** inside the polygon over the domain cells (the Addendum 23 objective, 2,012,633 cells), the whole domain beside it; the
   surfaces of every evaluation are kept (`surfaces/`).
6. **E*–R*** on the Addendum 23 crest set inside the polygon (1,569 pixels, 285 segments) with C_ht the 11 m quadratic curvature, L_H and R
   along the lidar D8 to the mapped-head network (primary; the 876 m² network and the 10³ and 10⁴ m² networks as sensitivities), S_c by
   least squares of log₁₀ R* against the curve with the 2,000-draw segment bootstrap (seed 20261124); the linear-limit ratio reported as
   2 S̄ / (C_ht L_H) (1 on a linear hillslope; the literal ratio, 0.5 on a linear hillslope, beside it), the correction `er_star.py`
   records to Addendum 8's E*/2.
7. **Part B grids.** The full-site filled 1 m lidar block-meaned (NaN-aware, remainder rows and columns dropped, lattice origin the
   full-site origin) to 2, 4 and 8 m, pit-filled with the Addendum 14 numba priority flood and D8-routed over the full site with the lemcvt
   conventions (data-edge cells as outlets, areas in m²); the polygon rasterised with cell centres on each lattice; outlets = polygon cells
   with A ≥ 10⁴ m² whose receiver is outside the polygon; the domain their basins; nested exits domain cells; the box cut with one NaN cell.
   A domain cell whose 4-connected component holds no outlet (joined to the rest only diagonally, through the D8) has no anchor in the no-flux
   Laplacian (a singular block, found by the first 8 m fit); such cells, one at 8 m (area 19,648 m²) and none at 2 or 4 m, are held at
   their observed elevation in the model's fixed set and recorded beside the true outlets.
8. **Part B networks.** The 876 m² channel set on each grid: the Addendum 23 1 m seeds (the largest-area 1 m domain cell of each of the 137
   12 m head cells' blocks, recomputed by the same code) mapped to the coarse cell holding them, then everything downstream on the coarse D8.
9. **Part B fits.** AD exactly as Addendum 23 (200 log-uniform r, closed-form U/D on the polygon cells, bounded Brent, both objectives from
   the same LU); the split model closed form from the Gram terms of one reduction (Addendum 25 E item 2); the Addendum 18 K/D box; K₀ the
   1 m value as the reference and k_s re-measured by χ–z on each grid (A ≥ 10³ m², m = 0.33, basins by fixed outlet, 200 basin bootstraps) as
   the sensitivity.
10. **Part B measures.** The AD surface of each grid resampled to 1 m by bilinear interpolation on the 1 m domain lattice for the crest
    curvature at the lidar's crest pixels (the lidar on the same grid, resampled the same way, as a control); the channel steepness ratio
    with the resolution-sweep estimators (`ks_mod_from_modeled` / `ks_obs_from_observed`, θ = 0.33, vertical interval 10 m) on each grid's
    own area and D8 above 10⁴ m²; the channel-cell load D ∇²z_AD (the five-point Laplacian with the model's no-flux faces; m/yr, the
    diffusive influx per unit cell area) at the cells with A ≥ 10⁴ m², on the 876 m² network and on the hillslope cells (A < 10³ m²).
11. **Figures.** Every figure rendered and looked at; the Addendum 25 figure 4 re-rendered with each panel's elevations scaled to the lidar's
    relief in the window (the factor in the panel title and the caption), written in place with a copy here; the new caption is in Appendix G of
    this report and the Addendum 25 report's text is unchanged; no other Addendum 25 output changed.
12. **Jobs.** `serc`; the Part A pilot 2 CPUs and 60 GB (no memory estimate existed for the 13-point Jacobian on 3.1 M cells: Addendum 9
    used 10 GB on 1 M); time limits at most twice the pilot's estimate once it existed (the pilot itself and the grid builds were given
    first-job limits without an estimate, stated in Appendix D).


**Deviations and late changes.**
- **Two sessions.** The work was started on 2026-12-01 and finished by a second session on 2026-12-02, which read the job logs, the draft and the
  scripts, and re-read `/etc/agents/AGENTS.md` and its Slurm and policy files. Nothing was resubmitted that had already run.
- **A4 and the stop rule.** The A4 stage did not test the stop rule between K values and ran all 15 evaluations (54351589). The rule is applied
  to the finished record in `collect`; A4 is reported as stopped and its only converged evaluation (A1's own best at K = K₀) is not shown as a fit.
- **A5 run separately.** The descent's steady floor (item 1) skipped S_c = 0.435, 0.4 and 0.345. S_c = 0.345 was then run alone (54439851, stage
  `a5`) because the directive names A5 as a run. The grid values 0.435 and 0.4 were not evaluated in any run.
- **"No steady solution" includes unconverged iterates.** The label is given whenever 1 % or more of interior cells are at the clip, whether or
  not Newton met its test. Of the 14 such evaluations, 8 are Newton-unconverged (6 in A4, A2 at 0.474, A5). Section 4 states which.
- **The mass check** is quoted over Newton-converged evaluations only; an unconverged iterate does not satisfy it.
- **Directive 2.1, "report what you find before any run".** The solver findings (section 2) were not reported to the planner before the runs;
  the required tests were written and passed first, and the findings are reported here.
- **Short jobs.** The three refine jobs (29 s each) and the finishing jobs (under 1 min) are below the cluster's 10-minute guidance; the
  refinements ended at once because each minimum is at the edge of the converged range.
- **Figure 2** has its legend at the lower right; **figure 3** shows A5 as an open marker labelled as not a solution.

### F. Machine-generated tables (`post/tables.md`, verbatim; headings demoted)

## Fixed values and the Part A runs (directive 2.3)

| quantity | value | source |
| --- | --- | --- |
| U | 65 m/Myr (primary); 35 (A3) | Heimsath et al. 1999 |
| field D | 0.0025 m²/yr (A1, A3, A4, A5); 0.0032 (A2) | 50 cm²/yr × 0.5; × 1.4 / 2.2 |
| k_s (domain, m = 0.33) | 4.859 | Addendum 23 |
| K₀ = U / k_s | 1.338e-05 at U = 65; 7.203e-06 at U = 35 | |
| channel set | the 876 m² area × slope² rule, 20,995 cells (Addendum 23 12 m-seeded network) | Addendum 21–23 |
| hillslope law | flux form ∇·(D ∇z / (1 − (|∇z|/S_c)²)) = −U, Newton, tangent clip (N15) | Roering et al. 1999; Addendum 9 N11 |
| references | linear split best fit 416.0 m²; AD best fit 611.6; plane 870.7 | Addendum 23, 25 |
| E*–R* S_c (section 2.2) | 0.345 | this addendum |

| run | U (m/Myr) | D (m²/yr) | K | fitted |
| --- | --- | --- | --- | --- |
| A1 (primary) | 65 | 0.0025 | K₀ | S_c |
| A2 | 65 | 0.0032 | K₀ | S_c |
| A3 | 35 | 0.0025 | K₀ | S_c |
| A4 | 65 | 0.0025 | fitted | S_c, K |
| A5 | 65 | 0.0025 | K₀ | none |

#### E*–R* on the lidar (directive 2.2)

| network traced to | pixels used | L_H median (m) | R median (m) | 2 S̄ / (C_ht L_H), median (68 %); 1 = linear | S̄ / (C_ht L_H) literal | S_c (68 %) | E* median at the fit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the mapped-head network (primary) | 1569 of 1569 | 173 | 49.4 | 0.246 (0.232–0.258) | 0.123 | 0.345 (0.327–0.363) | 13.9 |
| the 876 m² network | 1569 of 1569 | 159 | 43.4 | 0.266 (0.251–0.283) | 0.133 | 0.354 (0.336–0.371) | 11.6 |
| A ≥ 10³ m² | 1569 of 1569 | 101 | 26.6 | 0.402 (0.382–0.425) | 0.201 | 0.389 (0.373–0.404) | 6.8 |
| A ≥ 10⁴ m² | 1569 of 1569 | 172 | 55.1 | 0.240 (0.229–0.252) | 0.120 | 0.365 (0.348–0.381) | 13.2 |

Curve verification: published form against the integrated 1-D profile, max relative difference 7.9e-12 (tolerance 1e-6); linear limit R*/E* → 0.2500 (= 1/4 at these definitions, not 1/2 as Addendum 8 wrote; the normalised ratio reads 1 on a linear hillslope).

#### Part A runs (directive 2.4): the best converged point of each run

| run | fitted | best S_c | ÷ E*–R* S_c | K ÷ K₀ | misfit in polygon (m²) | ÷ linear split best (416.0) | ÷ AD best (611.6) | whole domain (m²) | outcome | clipped all / interior | evaluations (converged / no steady / not converged) | N-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | S_c | 0.561 | 1.63 | 1.000 | 550.6 | 1.32 | 0.90 | 813.3 | converged | 0.0095 / 0.0089 | 18 / 3 / 4 | holds (primary) |
| A2 | S_c | 0.724 | 2.10 | 1.000 | 597.0 | 1.44 | 0.98 | 1033.7 | converged | 0.0035 / 0.0032 | 17 / 2 / 5 | holds |
| A3 | S_c | 0.561 | 1.63 | 1.000 | 537.2 | 1.29 | 0.88 | 760.5 | converged | 0.0088 / 0.0083 | 18 / 2 / 4 | holds |
| A4 | S_c, K | – | – | not fitted | – | – | – | – | **stopped by the stop rule**: 7 of 15 evaluations not converged (47 %; Newton met its test on 2); 0 converged at K ≠ K₀ | – | 1 / 7 / 7 | – |
| A5 (A1 at the E*–R* S_c) | none | 0.345 | 1.00 | 1.000 | 580.6 | 1.40 | 0.95 | 696.1 | no_steady_solution | 0.7499 / 0.7521 | – | – |

#### The solver on the domain: every evaluation

| run | K ÷ K₀ | S_c | kind | outcome (a10 rule) | outcome (a9 rule) | Newton iterations | stop | clipped all / interior | max |∇z| / S_c | misfit in polygon (m²) | whole domain (m²) | mass check (relative) | wall (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 1.000 | ∞ (linear) | linear_check | converged | converged | 0 | tolerance_at_start | 0.0000 / 0.0000 | 0.000 | 16150.5 | 57479.0 | +2.4e-15 | 0.4 |
| A1 | 1.000 | 16.0000 | ladder | converged | converged | 12 | tolerance | 0.0000 / 0.0000 | 0.957 | 14230.4 | 45446.0 | -2.7e-15 | 15.7 |
| A1 | 1.000 | 10.5561 | ladder | converged | converged | 10 | tolerance | 0.0000 / 0.0000 | 0.979 | 12608.9 | 37591.7 | -7.5e-15 | 14.9 |
| A1 | 1.000 | 6.9644 | ladder | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 0.989 | 10277.0 | 28177.4 | -5.6e-15 | 16.4 |
| A1 | 1.000 | 4.5948 | ladder | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 0.997 | 7499.2 | 18889.7 | -4.3e-15 | 16.4 |
| A1 | 1.000 | 3.0314 | ladder | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 1.009 | 4817.7 | 11297.6 | -4.4e-16 | 16.3 |
| A1 | 1.000 | 2.0000 | grid | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 1.028 | 2729.3 | 6070.3 | -5.6e-15 | 16.4 |
| A1 | 1.000 | 1.8376 | grid | converged | converged | 8 | tolerance | 0.0000 / 0.0000 | 1.033 | 2399.2 | 5287.1 | -1.6e-15 | 12.0 |
| A1 | 1.000 | 1.6883 | grid | converged | converged | 8 | tolerance | 0.0000 / 0.0000 | 1.063 | 2102.0 | 4589.5 | -1.0e-15 | 10.6 |
| A1 | 1.000 | 1.5512 | grid | converged | converged | 9 | tolerance | 0.0001 / 0.0000 | 1.201 | 1836.8 | 3972.1 | +2.0e-15 | 12.0 |
| A1 | 1.000 | 1.4252 | grid | not_converged | not_converged | 12 | line_search_failed | 0.0001 / 0.0001 | 1.318 | 1602.5 | 3429.4 | +8.7e-05 | 16.8 |
| A1 | 1.000 | 1.3095 | grid | converged | converged | 11 | tolerance | 0.0001 / 0.0001 | 1.433 | 1397.7 | 2955.4 | -7.0e-15 | 14.6 |
| A1 | 1.000 | 1.2031 | grid | converged | converged | 8 | tolerance | 0.0002 / 0.0001 | 1.564 | 1220.5 | 2544.3 | +2.0e-15 | 10.6 |
| A1 | 1.000 | 1.1054 | grid | converged | converged | 9 | tolerance | 0.0003 / 0.0002 | 1.706 | 1069.0 | 2190.4 | -1.5e-14 | 11.9 |
| A1 | 1.000 | 1.0156 | grid | converged | converged | 12 | tolerance | 0.0004 / 0.0003 | 1.860 | 941.5 | 1888.1 | +9.5e-15 | 16.1 |
| A1 | 1.000 | 0.9331 | grid | not_converged | not_converged | 25 | max_iter | 0.0006 / 0.0005 | 2.026 | 835.7 | 1632.2 | +2.0e-04 | 34.7 |
| A1 | 1.000 | 0.8573 | grid | converged | converged | 10 | tolerance | 0.0013 / 0.0012 | 2.207 | 749.7 | 1417.5 | +3.5e-14 | 13.2 |
| A1 | 1.000 | 0.7877 | grid | converged | converged | 8 | tolerance | 0.0026 / 0.0023 | 2.404 | 681.5 | 1239.5 | +1.1e-14 | 10.6 |
| A1 | 1.000 | 0.7237 | grid | converged | converged | 9 | tolerance | 0.0037 / 0.0035 | 2.618 | 629.2 | 1093.9 | +9.2e-14 | 12.0 |
| A1 | 1.000 | 0.6649 | grid | not_converged | not_converged | 9 | line_search_failed | 0.0047 / 0.0044 | 2.851 | 591.3 | 978.4 | +9.2e-03 | 12.5 |
| A1 | 1.000 | 0.6109 | grid | not_converged | not_converged | 18 | line_search_failed | 0.0061 / 0.0056 | 3.104 | 565.5 | 885.0 | +1.2e-03 | 25.3 |
| A1 | 1.000 | 0.5613 | grid | converged | converged | 14 | tolerance | 0.0095 / 0.0089 | 3.379 | 550.6 | 813.3 | -3.7e-13 | 18.5 |
| A1 | 1.000 | 0.5157 | grid | no_steady_solution | no_steady_solution | 11 | tolerance | 0.0140 / 0.0133 | 3.679 | 545.6 | 761.0 | -1.4e-13 | 14.6 |
| A1 | 1.000 | 0.4738 | grid | no_steady_solution | no_steady_solution | 16 | tolerance | 0.0189 / 0.0180 | 4.005 | 549.2 | 725.4 | +2.2e-13 | 21.2 |
| A1 | 1.000 | 0.3453 | a5 | no_steady_solution | no_steady_solution | 23 | line_search_failed | 0.7499 / 0.7521 | 5.499 | 580.6 | 696.1 | +3.3e+01 | 29.8 |
| A2 | 1.000 | ∞ (linear) | linear_check | converged | converged | 0 | tolerance_at_start | 0.0000 / 0.0000 | 0.000 | 8996.9 | 33992.3 | -5.4e-13 | 0.4 |
| A2 | 1.000 | 16.0000 | ladder | converged | converged | 12 | tolerance | 0.0000 / 0.0000 | 0.933 | 8272.3 | 28861.9 | -1.0e-15 | 15.0 |
| A2 | 1.000 | 10.5561 | ladder | converged | converged | 10 | tolerance | 0.0000 / 0.0000 | 0.968 | 7584.7 | 24972.5 | -1.0e-15 | 12.5 |
| A2 | 1.000 | 6.9644 | ladder | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 0.984 | 6496.2 | 19785.3 | -4.7e-15 | 13.8 |
| A2 | 1.000 | 4.5948 | ladder | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 0.992 | 5046.6 | 14076.8 | -1.1e-16 | 13.7 |
| A2 | 1.000 | 3.0314 | ladder | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 1.001 | 3475.3 | 8919.1 | -3.8e-15 | 13.8 |
| A2 | 1.000 | 2.0000 | grid | converged | converged | 13 | tolerance | 0.0000 / 0.0000 | 1.016 | 2115.0 | 5054.3 | -3.1e-15 | 16.3 |
| A2 | 1.000 | 1.8376 | grid | converged | converged | 8 | tolerance | 0.0000 / 0.0000 | 1.020 | 1887.2 | 4447.9 | -1.0e-15 | 10.0 |
| A2 | 1.000 | 1.6883 | grid | converged | converged | 8 | tolerance | 0.0000 / 0.0000 | 1.063 | 1678.7 | 3900.7 | -1.2e-15 | 10.0 |
| A2 | 1.000 | 1.5512 | grid | converged | converged | 9 | tolerance | 0.0000 / 0.0000 | 1.201 | 1489.9 | 3410.6 | +3.1e-15 | 11.2 |
| A2 | 1.000 | 1.4252 | grid | not_converged | not_converged | 12 | line_search_failed | 0.0001 / 0.0000 | 1.318 | 1320.8 | 2974.6 | +1.3e-04 | 15.8 |
| A2 | 1.000 | 1.3095 | grid | converged | converged | 10 | tolerance | 0.0001 / 0.0000 | 1.433 | 1171.1 | 2589.8 | -1.0e-14 | 12.5 |
| A2 | 1.000 | 1.2031 | grid | converged | converged | 8 | tolerance | 0.0001 / 0.0001 | 1.564 | 1040.2 | 2252.6 | -4.4e-16 | 9.9 |
| A2 | 1.000 | 1.1054 | grid | converged | converged | 9 | tolerance | 0.0002 / 0.0001 | 1.706 | 927.4 | 1959.7 | -6.0e-15 | 11.2 |
| A2 | 1.000 | 1.0156 | grid | converged | converged | 10 | tolerance | 0.0003 / 0.0002 | 1.860 | 831.6 | 1707.3 | -1.1e-14 | 12.5 |
| A2 | 1.000 | 0.9331 | grid | not_converged | not_converged | 7 | line_search_failed | 0.0005 / 0.0003 | 2.026 | 751.9 | 1492.0 | +2.6e-04 | 9.0 |
| A2 | 1.000 | 0.8573 | grid | converged | converged | 11 | tolerance | 0.0012 / 0.0010 | 2.207 | 687.0 | 1310.1 | -8.6e-14 | 13.7 |
| A2 | 1.000 | 0.7877 | grid | converged | converged | 8 | tolerance | 0.0024 / 0.0022 | 2.404 | 635.8 | 1158.4 | -3.0e-14 | 10.0 |
| A2 | 1.000 | 0.7237 | grid | converged | converged | 8 | tolerance | 0.0035 / 0.0032 | 2.618 | 597.0 | 1033.7 | -7.2e-14 | 10.0 |
| A2 | 1.000 | 0.6649 | grid | not_converged | not_converged | 10 | line_search_failed | 0.0045 / 0.0041 | 2.851 | 569.5 | 934.4 | +7.2e-03 | 13.4 |
| A2 | 1.000 | 0.6109 | grid | not_converged | not_converged | 9 | line_search_failed | 0.0057 / 0.0053 | 3.104 | 552.2 | 855.3 | +4.7e-03 | 11.7 |
| A2 | 1.000 | 0.5613 | grid | not_converged | not_converged | 14 | line_search_failed | 0.0091 / 0.0086 | 3.379 | 544.0 | 796.6 | +1.4e-02 | 18.7 |
| A2 | 1.000 | 0.5157 | grid | no_steady_solution | no_steady_solution | 17 | tolerance | 0.0135 / 0.0129 | 3.679 | 543.3 | 748.2 | +3.0e-13 | 21.4 |
| A2 | 1.000 | 0.4738 | grid | no_steady_solution | no_steady_solution | 25 | max_iter | 0.0183 / 0.0174 | 4.005 | 550.3 | 718.4 | +4.8e-04 | 32.1 |
| A3 | 1.000 | ∞ (linear) | linear_check | converged | converged | 0 | tolerance_at_start | 0.0000 / 0.0000 | 0.000 | 3430.5 | 14657.5 | +8.9e-15 | 0.4 |
| A3 | 1.000 | 16.0000 | ladder | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 0.868 | 3291.9 | 13410.9 | +5.8e-15 | 13.7 |
| A3 | 1.000 | 10.5561 | ladder | converged | converged | 10 | tolerance | 0.0000 / 0.0000 | 0.937 | 3140.7 | 12271.7 | -4.4e-16 | 13.6 |
| A3 | 1.000 | 6.9644 | ladder | converged | converged | 10 | tolerance | 0.0000 / 0.0000 | 0.970 | 2867.5 | 10503.3 | +4.9e-15 | 14.6 |
| A3 | 1.000 | 4.5948 | ladder | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 0.985 | 2440.6 | 8194.5 | +3.1e-15 | 16.0 |
| A3 | 1.000 | 3.0314 | ladder | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 0.992 | 1886.4 | 5724.6 | +5.6e-15 | 16.0 |
| A3 | 1.000 | 2.0000 | grid | converged | converged | 11 | tolerance | 0.0000 / 0.0000 | 1.002 | 1313.6 | 3573.7 | +4.2e-15 | 15.9 |
| A3 | 1.000 | 1.8376 | grid | converged | converged | 8 | tolerance | 0.0000 / 0.0000 | 1.005 | 1207.6 | 3207.0 | +5.3e-15 | 11.7 |
| A3 | 1.000 | 1.6883 | grid | converged | converged | 8 | tolerance | 0.0000 / 0.0000 | 1.063 | 1107.8 | 2868.0 | +3.8e-15 | 11.3 |
| A3 | 1.000 | 1.5512 | grid | converged | converged | 9 | tolerance | 0.0000 / 0.0000 | 1.201 | 1014.9 | 2557.4 | +2.4e-15 | 11.5 |
| A3 | 1.000 | 1.4252 | grid | not_converged | not_converged | 10 | line_search_failed | 0.0000 / 0.0000 | 1.318 | 929.9 | 2276.2 | +2.9e-04 | 13.3 |
| A3 | 1.000 | 1.3095 | grid | converged | converged | 10 | tolerance | 0.0000 / 0.0000 | 1.433 | 852.8 | 2020.9 | -4.8e-15 | 12.4 |
| A3 | 1.000 | 1.2031 | grid | converged | converged | 8 | tolerance | 0.0001 / 0.0000 | 1.564 | 784.3 | 1794.0 | +4.3e-14 | 10.0 |
| A3 | 1.000 | 1.1054 | grid | converged | converged | 9 | tolerance | 0.0002 / 0.0001 | 1.706 | 724.6 | 1593.4 | -1.2e-14 | 11.7 |
| A3 | 1.000 | 1.0156 | grid | converged | converged | 22 | tolerance | 0.0002 / 0.0002 | 1.860 | 673.6 | 1417.8 | +1.1e-13 | 28.6 |
| A3 | 1.000 | 0.9331 | grid | not_converged | not_converged | 10 | line_search_failed | 0.0004 / 0.0003 | 2.026 | 631.1 | 1265.9 | +2.5e-04 | 13.2 |
| A3 | 1.000 | 0.8573 | grid | converged | converged | 10 | tolerance | 0.0011 / 0.0009 | 2.207 | 597.0 | 1136.0 | +1.6e-13 | 12.5 |
| A3 | 1.000 | 0.7877 | grid | converged | converged | 8 | tolerance | 0.0023 / 0.0021 | 2.404 | 570.8 | 1026.6 | +3.9e-14 | 9.9 |
| A3 | 1.000 | 0.7237 | grid | converged | converged | 8 | tolerance | 0.0034 / 0.0031 | 2.618 | 552.2 | 936.0 | +7.3e-14 | 10.0 |
| A3 | 1.000 | 0.6649 | grid | not_converged | not_converged | 9 | line_search_failed | 0.0043 / 0.0039 | 2.851 | 540.7 | 862.8 | -3.4e-04 | 11.8 |
| A3 | 1.000 | 0.6109 | grid | not_converged | not_converged | 19 | line_search_failed | 0.0055 / 0.0051 | 3.104 | 535.3 | 810.4 | +3.9e-02 | 25.8 |
| A3 | 1.000 | 0.5613 | grid | converged | converged | 12 | tolerance | 0.0088 / 0.0083 | 3.379 | 537.2 | 760.5 | +2.8e-13 | 15.0 |
| A3 | 1.000 | 0.5157 | grid | no_steady_solution | no_steady_solution | 11 | tolerance | 0.0132 / 0.0125 | 3.679 | 544.3 | 729.0 | +7.0e-13 | 13.9 |
| A3 | 1.000 | 0.4738 | grid | no_steady_solution | no_steady_solution | 11 | tolerance | 0.0178 / 0.0170 | 4.005 | 556.8 | 709.0 | -4.3e-13 | 13.9 |
| A4 | 0.700 | 0.6109 | a4_grid | no_steady_solution | no_steady_solution | 25 | max_iter | 0.0431 / 0.0321 | 26.878 | 1830.4 | 2650.5 | -1.0e+03 | 33.2 |
| A4 | 0.700 | 0.5613 | a4_grid | no_steady_solution | no_steady_solution | 25 | max_iter | 0.0542 / 0.0432 | 17.435 | 1682.4 | 2402.2 | -9.4e+02 | 32.7 |
| A4 | 0.700 | 0.5157 | a4_grid | no_steady_solution | no_steady_solution | 25 | max_iter | 0.0680 / 0.0573 | 18.491 | 1549.7 | 2182.2 | -8.5e+02 | 32.5 |
| A4 | 0.850 | 0.6109 | a4_grid | no_steady_solution | no_steady_solution | 25 | max_iter | 0.0284 / 0.0173 | 21.340 | 677.2 | 1161.1 | -9.5e+02 | 32.9 |
| A4 | 0.850 | 0.5613 | a4_grid | no_steady_solution | no_steady_solution | 25 | max_iter | 0.0334 / 0.0217 | 12.817 | 610.5 | 1020.1 | -2.8e+03 | 32.9 |
| A4 | 0.850 | 0.5157 | a4_grid | no_steady_solution | no_steady_solution | 25 | max_iter | 0.0408 / 0.0301 | 28.075 | 564.5 | 916.4 | -7.2e+02 | 33.0 |
| A4 | 1.000 | 0.6109 | a4_grid | not_converged | not_converged | 1 | line_search_failed | 0.0061 / 0.0056 | 3.104 | 565.5 | 885.0 | +1.2e-03 | 1.5 |
| A4 | 1.000 | 0.5613 | a4_grid | converged | converged | 2 | tolerance | 0.0095 / 0.0089 | 3.379 | 550.6 | 813.3 | +6.8e-14 | 2.5 |
| A4 | 1.000 | 0.5157 | a4_grid | no_steady_solution | no_steady_solution | 2 | tolerance | 0.0140 / 0.0133 | 3.679 | 545.6 | 761.0 | -1.7e-13 | 2.5 |
| A4 | 1.200 | 0.6109 | a4_grid | not_converged | no_steady_solution | 25 | max_iter | 0.0100 / 0.0044 | 5.070 | 927.3 | 1106.4 | +5.3e+01 | 32.3 |
| A4 | 1.200 | 0.5613 | a4_grid | not_converged | no_steady_solution | 25 | max_iter | 0.0147 / 0.0057 | 7.495 | 964.5 | 1104.4 | +1.4e+02 | 32.2 |
| A4 | 1.200 | 0.5157 | a4_grid | not_converged | no_steady_solution | 25 | max_iter | 0.0101 / 0.0071 | 8.427 | 1012.9 | 1121.1 | +1.6e+01 | 32.3 |
| A4 | 1.400 | 0.6109 | a4_grid | not_converged | not_converged | 25 | max_iter | 0.0046 / 0.0026 | 7.760 | 1510.4 | 1614.1 | +2.1e+01 | 32.2 |
| A4 | 1.400 | 0.5613 | a4_grid | not_converged | not_converged | 25 | max_iter | 0.0078 / 0.0041 | 5.174 | 1586.0 | 1661.7 | +3.6e+01 | 32.3 |
| A4 | 1.400 | 0.5157 | a4_grid | not_converged | not_converged | 25 | max_iter | 0.0057 / 0.0049 | 8.312 | 1669.0 | 1723.9 | +6.6e+00 | 32.0 |

#### Crests and slopes on the Part A surfaces (inside the polygon; 1,569 lidar crest pixels, 1,937,402 hillslope cells)

| surface | S_c | crest curvature (a), m⁻¹ (68 %) | ÷ lidar | ÷ U/D | median hillslope gradient (16–84 %) | ÷ lidar | hillslope residual, mean (m) | N-3 (crests 0.67–1.5 and slopes 0.8–1.25) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real landscape (lidar) | – | 0.0139 (0.0132–0.0147) | 1.00 | – | 0.370 (0.220–0.563) | 1.00 | +0.0 | – |
| A1 (primary): U = 65 m/Myr, D = 0.0025 m²/yr, K = K₀, S_c fitted (best: S_c = 0.561) | 0.561 | 0.0123 (0.0111–0.0131) | 0.89 | 0.47 | 0.433 (0.332–0.494) | 1.17 | +0.7 | holds |
| A2: U = 65 m/Myr, D = 0.0032 m²/yr, K = K₀, S_c fitted (best: S_c = 0.724) | 0.724 | 0.0137 (0.0127–0.0143) | 0.98 | 0.67 | 0.481 (0.342–0.582) | 1.30 | +4.8 | crests only |
| A3: U = 35 m/Myr, D = 0.0025 m²/yr, K = K₀(35) = 35 / k_s, S_c fitted (best: S_c = 0.561) | 0.561 | 0.0100 (0.0093–0.0104) | 0.72 | 0.71 | 0.376 (0.278–0.449) | 1.02 | -1.8 | holds |
| A5: U = 65 m/Myr, D = 0.0025 m²/yr, K = K₀, S_c from E*–R* (nothing fitted) (S_c = 0.345) | 0.345 | 0.0053 (0.0038–0.0067) | 0.38 | 0.21 | 0.352 (0.303–0.367) | 0.95 | -5.5 | fails: no steady solution (the last iterate measured) |
| A1 linear check (S_c → ∞: the Addendum 25 split model at field values) | ∞ | 0.0260 (0.0260–0.0260) | 1.87 | 1.00 | 1.296 (0.655–2.268) | 3.50 | +92.2 | fails |

#### Part B: the grids and the fits against spacing (directive 3.3; misfit inside the polygon on each grid's own cells)

| spacing (m) | domain cells | area (km²) | share inside the 1 m domain | 876 m² network cells (seeds) | k_s re-measured (K₀ on this grid ÷ 1 m K₀) | AD K ÷ K₀ | AD D (m²/yr) | AD r = K/D | AD misfit (m²) | split K ÷ K₀ | split D (m²/yr) | split D ÷ relief D | split misfit (m²) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3,145,269 | 3.145 | 1.000 | 20,995 (137) | 4.859 (1.00) | 8.58 | 0.00091 | 0.1264 | 611.6 | 0.893 | 0.0198 | 0.99 | 416.0 |
| 2 | 768,175 | 3.073 | 0.996 | 9,907 (137) | 5.181 (0.94) | 5.18 | 0.00101 | 0.0685 | 593.3 | 0.858 | 0.0212 | 1.06 | 472.0 |
| 4 | 192,315 | 3.077 | 0.993 | 4,705 (137) | 5.468 (0.89) | 3.36 | 0.00126 | 0.0358 | 510.2 | 0.805 | 0.0271 | 1.35 | 430.5 |
| 8 | 48,203 | 3.085 | 0.987 | 2,308 (137) | 5.656 (0.86) | 2.26 | 0.00140 | 0.0215 | 472.4 | 0.784 | 0.0283 | 1.41 | 421.5 |

Measures on the AD surface of each grid:

| spacing (m) | AD crest curvature at the lidar's crest pixels (resampled to 1 m), m⁻¹ (68 %) | ÷ lidar | lidar on this grid, resampled, ÷ 1 m lidar | AD channel steepness ÷ lidar's (10⁴ m² network) | AD channel-cell load at A ≥ 10⁴ m², median (m/yr) | ÷ U | on the 876 m² network ÷ U | on hillslope cells ÷ U |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0436 (0.0408–0.0463) | 3.14 | – | 0.84 | 4.269e-04 | 6.57 | 6.04 | -0.30 |
| 2 | 0.0408 (0.0389–0.0427) | 2.94 | 0.98 | 0.83 | 2.421e-04 | 3.72 | 3.40 | -0.14 |
| 4 | 0.0348 (0.0332–0.0359) | 2.51 | 0.97 | 0.87 | 1.519e-04 | 2.34 | 2.13 | -0.08 |
| 8 | 0.0245 (0.0234–0.0254) | 1.76 | 0.79 | 0.87 | 9.078e-05 | 1.40 | 1.28 | -0.10 |

#### The planner's expectations (directive section 6), held or not

| expectation | as operationalised | value | held |
| --- | --- | --- | --- |
| E*–R*: the lidar's median S̄ / (C_ht L_H) well below 1 (crests 4.3 × the flanks) | normalised ratio median < 0.67 with the 68 % interval below 1 (the Addendum 8 rule) | 0.246 (68 % 0.232–0.258) | held |
| A1: misfit falls well below the linear field-value run (16,150 m²) | best A1 misfit < 0.5 × 16,150 | 550.6 m², 0.034 × | held |
| A1: crests stay about 1.9 × the lidar's at U = 65 (crest curvature set by U/D) | crest ratio (a) within 1.9 ± 25 % (1.4–2.4) | 0.89 × (0.47 × U/D) | not held |
| S_c below the commonly quoted 1.25, possibly well below | A1 S_c < 1.25 | 0.561 | held |
| A3 (U = 35): crests close to the lidar's; misfit no worse than A1 | crest ratio within 0.67–1.5 and A3 best misfit ≤ A1 best | crests 0.72 ×; misfit 537.2 against A1 550.6 | held |
| AD: fitted K ÷ K₀ falls as spacing grows | K ÷ K₀ decreasing from 1 to 2 to 4 to 8 m | 1 m 8.58, 2 m 5.18, 4 m 3.36, 8 m 2.26 | held |
| Split model: K ÷ K₀ and D nearly unchanged with spacing | G-2 holds | 2 m: K ÷ K₀ 0.96 ×, D 1.07 × the 1 m values; 4 m: K ÷ K₀ 0.90 ×, D 1.37 × the 1 m values (outside); 8 m: K ÷ K₀ 0.88 ×, D 1.43 × the 1 m values (outside) | not held |

#### Rules and verdicts

| reading | rule | value | result |
| --- | --- | --- | --- |
| N-1, the split model works at the field D with nonlinear hillslopes | A1 (U = 65, D = 0.0025, K = K₀, S_c fitted) misfit ≤ 1.5 × the linear split best fit (624 m²), converged | 550.6 m², 1.32 × (converged, S_c 0.561); A2 1.44 ×, A3 1.29 ×, A5 no steady solution at S_c 0.345 | **holds** |
| N-2, a plausible S_c | the A1 S_c within a factor 1.5 of the E*–R* S_c (0.345: 0.230–0.518) | A1 S_c 0.561, 1.63 × the E*–R* value; below 0.8 | **fails** |
| N-3, crests and slopes: A1 | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139) and median gradient within 0.8–1.25 × (0.370) | crests 0.89 ×, slopes 1.17 × | **holds** |
| N-3, crests and slopes: A2 | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139) and median gradient within 0.8–1.25 × (0.370) | crests 0.98 ×, slopes 1.30 × | **fails** |
| N-3, crests and slopes: A3 | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139) and median gradient within 0.8–1.25 × (0.370) | crests 0.72 ×, slopes 1.02 × | **holds** |
| N-3, crests and slopes: A5 | crest curvature (a) within 0.67–1.5 × the lidar's (0.0139) and median gradient within 0.8–1.25 × (0.370) | crests 0.38 ×, slopes 0.95 × on the last iterate; no steady solution | **fails** |
| G-1, AD depends on grid spacing | the AD fitted K ÷ K₀ changes by more than a factor 2.0 between 1 and 8 m | K ÷ K₀: 1 m 8.58, 2 m 5.18, 4 m 3.36, 8 m 2.26; 8 m ÷ 1 m = 0.26 | **holds** |
| G-2, the split model does not | the split model's fitted K ÷ K₀ and D each within 0.8–1.25 × their 1 m values at 2, 4 and 8 m | 2 m: K ÷ K₀ 0.96 ×, D 1.07 × the 1 m values; 4 m: K ÷ K₀ 0.90 ×, D 1.37 × the 1 m values (outside); 8 m: K ÷ K₀ 0.88 ×, D 1.43 × the 1 m values (outside) | **fails** |


### G. Figures (`reports/v2/figures/a26/`; captions as printed on each figure, from `post/captions.json`)

- **Figure 1. Is Tennessee Valley's hillslope transport nonlinear?** `figures/a26/fig1_erstar.png` (0.23 MB)
  - How to read: Each grey dot is one crest pixel of the real landscape: E* (its crest curvature times its hillslope length, over S_c) against R* (its mean hillslope gradient over S_c), both at the fitted S_c, log axes. The green curve is the steady nonlinear hillslope of Roering et al. (2007); the dashed line is linear diffusion (R* = E*/4 with these definitions, the correction stated in Addendum 8's code); red squares are the bin medians of R* with the interquartile range. Points below the dashed line are hillslopes whose mean gradient is smaller than their crest curvature times their length would give under linear diffusion: sharp crests over gentle flanks.
  - What it shows: S_c = 0.345 (68 % segment bootstrap 0.327–0.363) from 1,569 crest pixels traced to the mapped-head network (hillslope length median 173 m, relief median 49.4 m). The linear-limit ratio 2 S̄ / (C_ht L_H) has median 0.246 (68 % 0.232–0.258; 1 = linear). E* median 13.9: the hillslopes sit far up the nonlinear curve, where R* approaches 1.
- **Figure 2. Does the split model with nonlinear hillslopes fit at the field D?** `figures/a26/fig2_misfit_vs_Sc.png` (0.27 MB)
  - How to read: Misfit inside the study area against the critical slope S_c for the split model with nonlinear (Roering) hillslopes at the field D and the measured K₀, both axes logarithmic: solid line A1 (primary), dashed A2 (D = 0.0032), dash-dot A3 (U = 35 m/Myr). Filled markers are converged steady solutions; open markers are evaluations where more than 1 % of the interior hillslope cells reached the clip (no steady solution; the misfit is that of the clipped iterate); red crosses did not converge. Horizontal dotted lines: the linear split best fit, the AD best fit and the plane baseline (Addendum 23, 25); thin lines at the top: each run's linear limit. Vertical dashed line: the S_c the lidar's E*–R* relation gives.
  - What it shows: A1: best 551 m² at S_c 0.561 (1.32 × the linear split best fit); A2: best 597 m² at S_c 0.724 (1.44 × the linear split best fit); A3: best 537 m² at S_c 0.561 (1.29 × the linear split best fit). E*–R* S_c 0.345.
- **Figure 3. Which surfaces have the real crests and slopes?** `figures/a26/fig3_crests_vs_steepness.png` (0.23 MB)
  - How to read: One marker per surface: the median crest curvature at the lidar's crest pixels (x, log axis) against the median gradient of the hillslope cells (y), as Addendum 25 figure 1. The star is the real landscape; the dark box is where a surface has both the real crests (0.67–1.5 ×) and the real slopes (0.8–1.25 ×). Blue and orange: the Addendum 25 linear surfaces (filled fitted, open field values; the four AD field-value surfaces, with gradients of 3–4, are off the axes). Green with black edges: the best surfaces of this addendum's nonlinear split runs (circle A1, square A2, triangle A3), with the 68 % segment-bootstrap bar on the crest curvature; the open plus is A5 (S_c from the lidar's E*–R* relation), which has no steady solution: its marker is the solver's last iterate, shown for position only.
  - What it shows: Lidar: crest curvature 0.0139 m⁻¹, median gradient 0.370. Nonlinear surfaces: A1: crests 0.89 ×, slopes 1.17 ×; A2: crests 0.98 ×, slopes 1.30 ×; A3: crests 0.72 ×, slopes 1.02 ×; A5: crests 0.38 ×, slopes 0.95 × (no steady solution; the last iterate, not a solution). In the box: A1, A3.
- **Figure 4. Does curvature fall with gradient on the nonlinear surface?** `figures/a26/fig4_curvature_vs_gradient.png` (0.30 MB)
  - How to read: On the hillslope cells (lidar drainage area below 1,000 m², more than 10 m from a crest), the median 11 m curvature in each 0.05-wide bin of gradient: black the real landscape (grey band 16–84 %), green the best surfaces of the nonlinear split runs (solid A1 with its 16–84 % band, dash-dot A3, dashed A2), blue the Addendum 25 linear surfaces for comparison (a linear model has one curvature U/D everywhere, so its line is flat). Dotted lines: U/D for the field D at the two U values, the curvature a nonlinear model has at its crests. Curvature falling towards zero as the gradient rises is what a critical-slope law produces: sharp crests, planar flanks.
  - What it shows: Real landscape: overall median curvature +0.0032 m⁻¹ at a median gradient of 0.370. A1 (S_c 0.561): overall median curvature +0.0041 m⁻¹ at a median gradient of 0.433; A3 (S_c 0.561): overall median curvature +0.0045 m⁻¹ at a median gradient of 0.376; A2 (S_c 0.724): overall median curvature +0.0062 m⁻¹ at a median gradient of 0.481.
- **Figure 5. Do the fitted parameters depend on grid spacing?** `figures/a26/fig5_parameters_vs_spacing.png` (0.18 MB)
  - How to read: Left: the fitted K divided by the measured K₀ (the 1 m channel-profile value) against grid spacing for the AD model (orange circles) and the split model with the 876 m² rule (blue squares); grey band within a factor 2; grey crosses, K₀ re-measured by χ–z on each grid. Right: the fitted D of each model against spacing, with the field D, the crest D and the relief D marked. Both axes logarithmic on both panels. Every fit is on the same domain cut on each grid, misfit inside the study area on the grid's own cells.
  - What it shows: 1 m: AD K ÷ K₀ 8.58, D 0.00091; split K ÷ K₀ 0.893, D 0.0198; 2 m: AD K ÷ K₀ 5.18, D 0.00101; split K ÷ K₀ 0.858, D 0.0212; 4 m: AD K ÷ K₀ 3.36, D 0.00126; split K ÷ K₀ 0.805, D 0.0271; 8 m: AD K ÷ K₀ 2.26, D 0.00140; split K ÷ K₀ 0.784, D 0.0283.
- **Figure 6. How does each model's misfit change with grid spacing?** `figures/a26/fig6_misfit_vs_spacing.png` (0.12 MB)
  - How to read: The best misfit of each model inside the study area against grid spacing, both axes logarithmic (orange AD, blue split). The misfit is the mean squared elevation error over the polygon cells of each grid, so the four values of a model are on different cell sets (each grid's own), and the plane baseline is the 1 m value.
  - What it shows: 1 m: AD 612 m², split 416 m² (0.68 × AD); 2 m: AD 593 m², split 472 m² (0.80 × AD); 4 m: AD 510 m², split 431 m² (0.84 × AD); 8 m: AD 472 m², split 422 m² (0.89 × AD).
- **Addendum 25 figure 4, re-rendered (housekeeping, directive section 4). What do the crests look like?** `figures/a26/a25_fig4_crest_hillshades_rerendered.png` (0.53 MB)
  - How to read: Five hillshades of the same 300 m × 300 m window (upper-left corner x = 539965, y = 4191184, EPSG:6339; the window inside the study area with the most crest pixels), lit from azimuth 315°, altitude 45°. Re-rendered by Addendum 26: each panel's elevations are scaled by the factor in its title (the lidar's relief in the window ÷ the panel's) before shading, so that a surface with several times the lidar's relief is not saturated to black and white and its crest shapes can be read; the lidar panel is unscaled (factor 1). Red dots the lidar's crest pixels; scale bar 100 m; north up. Sharper crests show as narrower bright-to-dark transitions along the ridges.
  - What it shows: Relief inside the window (and the vertical scale applied): Real landscape (lidar) 101 m (× 1.00); Split model, M&D area × slope² rule, fitted 94 m (× 1.07); AD model, fitted 74 m (× 1.37); Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) 473 m (× 0.21); AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) 1192 m (× 0.08). Crest curvature at the lidar's crest pixels over the whole study area (11 m quadratic): Real landscape (lidar) 0.0139 m⁻¹ (1.00 × the lidar); Split model, M&D area × slope² rule, fitted 0.0033 m⁻¹ (0.24 × the lidar); AD model, fitted 0.0436 m⁻¹ (3.14 × the lidar); Split model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) 0.0260 m⁻¹ (1.87 × the lidar); AD model, field values (U = 65 m/Myr, D = 0.0025 m²/yr) 0.0047 m⁻¹ (0.34 × the lidar). 622 crest pixels in the window.
