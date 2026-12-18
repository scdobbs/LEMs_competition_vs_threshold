# [2026-12-18 08:40 PST] Addendum 39: Allegheny Plateau and Gabilan Mesa, does S_c explain the gentle nonlinear hillslopes, and what makes the slope–area dip?

A small follow-up to Addendum 38. Two parts: (1) rerun the nonlinear split model at a second S_c to test one explanation; (2) find which cells make the dip near 400 to 500 m² in the nonlinear slope–area curves. One stop, at the end. Readings are in section 4, written before any result.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) argues that the co-located AD model is structurally flawed and that partitioning channels from hillslopes is required, with nonlinear creep on the hillslopes. Tennessee Valley (TTV) is the main result. Addendum 38 repeated the field-value test at the Allegheny Plateau (AP) and Gabilan Mesa (GM) as supporting evidence: AD fails at both, as at TTV; both split models are within 1.5 × of the lidar; but the nonlinear split model's hillslopes are too gentle (gradient 0.78 × at AP, 0.81 × at GM) while the linear split model's are too steep (1.26 ×, 1.33 ×).

### 0.2 What is settled (do not reopen)

- Everything in the Addendum 38 report (`reports/v2/20261217T0930PST_ap_gm_field_values.md`) and paste a38-4 (its appendix C): domains, θ, K₀, D, C_site = 876 m², the loops, scoring, measures and figure styles.
- The Addendum 38 results stand as the field-value results. **Nothing in this addendum replaces them.** Part 1 is a test of an explanation, chosen after those results were seen, and must be labeled that way everywhere.

### 0.3 Read, in order

1. The Addendum 38 report, sections 3.4, 4 and 5 (the S_c table, the results, the agent's reading of why the nonlinear model is too gentle).
2. `reports/v2/scripts/a38_parta.py`, `a38_measure.py`, `a38_figs.py`.
3. This file.

### 0.4 Standing rules

- `serc`, no `--account`; at most 300 concurrent CPUs; no submission over 300 core-hours; time limits at most 2 × a printed estimate; nothing heavy on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters, point clouds, `working-with-steve.md`, `cry_for_help.txt` or the geology map.
- Code `reports/v2/scripts/a39_*.py`, figures `reports/v2/figures/a39/`, run directory `$GROUP_HOME/lemcvt_results/*_a39_ap_gm_sc/`. Reuse the Addendum 38 code by import. Do not change any earlier addendum's files or outputs.
- No package change.
- **Before starting:** confirm `v2.3-tiles` against `origin`; no job running. Where this file and the repo disagree, the repo wins: report and stop.
- Commit on `v2.3-tiles`. Never merge or tag.

### 0.5 How Steve wants results reported

Simple first. Plain names ("real landscape", "AD model", "linear split model", "nonlinear split model"). Figure titles are questions; captions "What it shows" only, short. No em dashes. American spelling. Render and look at every figure and say so. Every choice goes in an appendix.

## 1. Part 1: the nonlinear split model at the second S_c

**The explanation being tested.** E*–R* put S_c within 4 % (AP) and 8 % (GM) of the lidar's median hillslope gradient, against 34 % above it at TTV. A steady surface under the nonlinear law has no slope above S_c, so its median gradient must fall below the lidar's. The S_c values depend on where the crest traces stop: tracing to cells with A ≥ 10³ m² gives 0.312 (AP) and 0.561 (GM) in place of 0.288 and 0.400 (Addendum 38 Table 6).

1. **Runs.** At each site, the nonlinear split model's own-network loop exactly as in Addendum 38 (same domain, θ, K₀, Perron's D, C_site 876 m², minimum-area rule recomputed at the new S_c, continuation of paste a37-2, Addendum 32 loop, at most 10 passes, same stop and scoring rules), with S_c = **0.312 at AP** and **0.561 at GM**. Keep pass 0 (the lidar's network) beside the scored pass. If a steady solve cannot reach the new S_c, report it and stop that site; do not use a fallback.
2. **The mechanism, checked directly (no solve).** For the lidar, report the share of interior hillslope cells (Addendum 38 appendix A item 8 mask) steeper than S_c, at each S_c used: AP 0.288 and 0.312; GM 0.400 and 0.561; TTV 0.50 from the stored TTV surfaces. This is the share of the real landscape the model cannot reproduce at that S_c.
3. **Table per site:** rows for the real landscape, linear split (Addendum 38, stored), nonlinear split at the Addendum 38 S_c (stored), nonlinear split at the new S_c (own network and pass 0). Columns as Addendum 38 Tables 9 and 10: channel steepness ratio, hillslope gradient ÷ lidar, crest curvature ÷ lidar, relief in the study area, slope–area factors below and above 10⁴ m². Add the loop outcome (settled or cycle, scored pass).
4. **Figure per site (supplement only, not a paper figure):** "Does a higher S_c bring the nonlinear split model onto the lidar?" The Addendum 38 Figure A style: lidar density and median, linear split, nonlinear split at the Addendum 38 S_c (solid green), nonlinear split at the new S_c (dashed green). No AD curve, so the axis shows the split models' range.

## 2. Part 2: the dip near 400 to 500 m²

The nonlinear split model's slope–area curves dip to about 0.12 near 400 to 500 m² at both sites (both AP runs and the GM run); the lidar has no such dip. The channel law alone gives about 0.4 there (k_s A^−θ at 450 m²), so the dip is probably not channel cells following the channel law. Find out what it is; do not fix it.

1. For the stored Addendum 38 nonlinear surfaces (AP at Perron's D, AP at D = 0.0033, GM), take the cells in the slope–area bins from 200 to 1,000 m². For each bin, split the cells by class: channel cells of the scored pass's network; hillslope cells next to the network (within 2 cells); other hillslope cells; cells next to held cells. Report, per bin and class: cell count and median slope. Do the same for the lidar and the linear split model for comparison.
2. Map the cells in those bins whose slope is below half the lidar's median for that bin (one map per site, on the hillshade, with the scored network drawn).
3. Check TTV: does the stored TTV nonlinear split curve (Addendum 35) have the same dip? Report the bin medians from 200 to 1,000 m² beside the lidar's.
4. State in plain words which cells make the dip and why, if the numbers show it. If they do not, say so and list what was ruled out.

## 3. Small fix

In the Addendum 38 Figure D for AP, the left profile panel's label mentions a gray band, but no band is drawn (GM's has one). Redraw `fig_pub_D_landscapes_AP` with the band, nothing else changed, and confirm by looking.

## 4. Readings (written now)

- **T-1 (GM):** at S_c = 0.561 the nonlinear split model's hillslope gradient is within 15 % of the lidar's (0.85 to 1.15 ×) and its slope–area factor below 10⁴ m² is below the linear split model's (1.22). If both hold, S_c explains the GM miss.
- **T-2 (AP):** at S_c = 0.312 the nonlinear split model's gradient stays below 0.85 ×. If this holds, S_c does not explain the AP miss, and the AP result rests with the D question (the run at D = 0.0033 gave 0.91 ×).
- **T-3 (mechanism):** the share of lidar hillslope cells steeper than S_c is at least twice as large at AP and GM (Addendum 38 S_c) as at TTV.
- **Planner's expectations:** T-1, T-2 and T-3 all hold. The dip comes from hillslope cells next to the network rather than from channel cells, and TTV's curve shows a weaker version of it.
- **Whatever the outcome,** the Addendum 38 numbers remain the field-value results. Part 1 shows only whether S_c can explain the miss.

## 5. Cost

Two nonlinear loops: from Addendum 38, about 2.4 core-hours at AP and 5.5 at GM. Part 2 and the redraw: under 1. Print an estimate first. **Guard: stop and report at 20 core-hours.**

## 6. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ap_gm_sc_test_dip.md`. Outline: (1) plain summary, at most 8 lines; (2) state check; (3) Part 1: the mechanism check, the tables, the figures, T-1 to T-3; (4) Part 2: the dip; (5) the redrawn AP Figure D; (6) the planner's expectations, held or not; (7) where it is weak; (8) appendices: every choice, run ids, Slurm accounting.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
