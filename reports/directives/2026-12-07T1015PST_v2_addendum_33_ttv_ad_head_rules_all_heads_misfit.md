# [2026-12-07 10:15 PST] Addendum 33: Tennessee Valley, a field-calibrated head rule for the AD model, and a head misfit over all heads

Post-processing on stored surfaces; no new model solve. One stop, at the end. Readings are written in §4, before any result. It runs beside Addendum 34; §0.5 says how.

## 0. Orientation (you are a new agent instance)

### 0.1 The project

The paper (Dobbs & Hilley) compares the **AD model** (incision and diffusion in every cell) with the **split model** (stream-power incision on channel cells, hillslope creep elsewhere) at Tennessee Valley (TTV), where Montgomery & Dietrich (1989, 1992; "M&D") mapped channel heads in the field. Steve picked 67 heads and traced 67 colluvial hollows on M&D's Fig. 3, registered to the 2019 lidar. After a meeting on 4 Dec, Tennessee Valley is the paper's central test, because the mapped heads are independent of the fitted topography.

This addendum answers two requests from George Hilley:
1. **Give the AD model its fairest head rule.** AD's heads have so far come from a chosen rule (incision at least half of uplift; also tried at a quarter and three-quarters, and at 2, 4 and 8 m). All put heads far above the mapped heads. Calibrate the rule at the mapped heads instead of choosing it.
2. **Score heads over all heads, not one per hollow.** The current scoring takes one start per traced hollow, so extra model heads in unmapped hollows or on hillslopes are never counted. That favours a model that makes many heads.

### 0.2 What is settled (do not reopen)

- **Fits (Addendum 23; Addendum 26 for 2, 4, 8 m).** U = 65 m/Myr, K₀ = 1.338 × 10⁻⁵ (k_s = 4.859), m = 0.33. AD at 1 m: K = 8.58 × K₀, D = 0.00091 m²/yr, misfit 611.6 m². Linear split model: K = 0.893 × K₀, D = 0.0198 m²/yr. Nonlinear split model: D = 0.0025 m²/yr, K = K₀, S_c = 0.561321.
- **The head rule (Addendum 27 §4.3).** 12 m block means on the full-site lattice, fill, D8, a statistic with the M&D-style slope rule, its upstream maximum; a channel starts where the upstream maximum first reaches a threshold; seed at the largest-area 1 m cell of the block; trace downstream on the lidar's 1 m D8. For area × slope² the threshold is **876.3 m²** (453 m² is a sensitivity, Addendum 29).
- **Scoring (Addendum 29).** Upper hollow, flow version; position p; classes; "too high"; Δ against the real landscape through the same rule, hollow by hollow. Real landscape at 876.3 m²: too high 16 of 67, median p −23 m.
- **Addendum 31's area–slope band count** and **Addendum 32's row**, labelled "nonlinear split model, one pass, with the minimum-area rule" (not "self-consistent").
- **Dropped:** AD rule 2 (incision above its own diffusion term, as a fixed threshold); the bracket classes as a pass mark; the M&D Fig. 5 zone map.
- **Barred:** never read the `channels` or `channel_heads` layers of `md1989_fig3.gpkg`. The `study_area` polygon is fine.

### 0.3 Read, in order

1. The Addendum 32 report §4; the Addendum 29 report §4 and §5; the Addendum 31 report; the Addendum 28 report §2 (why rule 2 equals rule 1 on a steady AD surface).
2. Scripts: `a27_heads.py` (the head rule), `a29_common.py` and `a29_hollow.py` (scoring), `a31_*.py` (the band count), `a32_score.py`.
3. This file.

### 0.4 Paths

| what | where |
| --- | --- |
| Addendum 32 run (pass-1 network and surface) | `$GROUP_HOME/lemcvt_results/20261204T162808Z_a32_ttv_nonlinear_selfconsistent/` |
| Addendum 31 run (band table) | `$GROUP_HOME/lemcvt_results/20261203T190125Z_a31_ttv_fig4_area_slope/` |
| Addendum 29 run (scoring, U_L, C_self) | `$GROUP_HOME/lemcvt_results/20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot/` |
| Addendum 28 run (head cells, paths, SCF network) | `$GROUP_HOME/lemcvt_results/20261203T010403Z_a28_ttv_hollow_bracket_test/` |
| Addendum 27 run (AD and split surfaces, masks) | `$GROUP_HOME/lemcvt_results/20261202T172144Z_a27_ttv_head_test/` |
| Addendum 26 run (AD at 2, 4, 8 m) | `$GROUP_HOME/lemcvt_results/20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing/` |
| Steve's heads and hollows | `data/ttv/` (hashes checked in code, as Addendum 29) |

### 0.5 Standing rules, and working beside Addendum 34

- `serc`, no `--account`; at most 300 concurrent CPUs counting Addendum 34's jobs (this addendum needs at most 4); no submission over 300 core-hours; time limits at most 2 × a printed estimate; nothing heavy on login nodes.
- Never commit `papers/`, PDFs, manuscripts, rasters or point clouds.
- Code `reports/v2/scripts/a33_*.py`, figures `reports/v2/figures/a33/`, run directory `*_a33_ttv_ad_heads_all_heads/`. Do not touch any Addendum 34 job, script or output. Commit only your own files; never amend or rebase the other addendum's commits.
- **Before starting:** confirm `v2.3-tiles` against `origin`; the Addendum 32 report must be committed. Run the tests on `serc`. Where this file and the repo disagree, the repo wins: report and stop.

### 0.6 How Steve wants results reported

Plain names ("AD model", "real landscape through the same rule", "mapped heads (Steve's picks)"); codes only in appendices. Figure titles are questions; captions "How to read" and "What it shows"; numbers in captions, not on plots; say which way is better; maps on the 1 m hillshade with scale bar and north arrow. Render and look at every figure and say so. Observations separate from interpretation. No em dashes.

## 1. A field-calibrated head rule for the AD model (George)

**The statistic.** The ratio of incision to diffusion, **R = K A^m S / (D |∇²z|)**, with the AD model's fitted K and D at the spacing being scored. On a steady AD surface E = U + D∇²z, so R is a fixed function of incision as a share of uplift; on the real lidar it is not constrained that way. Calibrating R at the mapped heads therefore calibrates the share-of-uplift rule to the field instead of choosing 50 %.

**How it is computed.** Exactly as the head rule's statistic: on the 12 m block-mean surface (full-site lattice), filled, with D8 area A, the M&D-style slope S, and ∇²z by the 5-point stencil on the 12 m blocks. Cells with ∇²z = 0 take R = +∞. The rule uses the upstream maximum of R, as for area × slope².

**Calibration.** R_cal = the median, over the mapped heads, of the upstream maximum of R at the 12 m block holding each Addendum 28 head cell, on the **lidar**, with AD's 1 m K and D. Report the middle half and the 5th to 95th percentiles. Heads where R is undefined are listed and left out (Addendum 29 lost four heads this way for area × slope²).

**Apply it** with the head rule's procedure (start where the upstream maximum first reaches R_cal, seed, trace on the lidar's 1 m D8) to:
- the **real landscape**, the reference for this rule;
- the **AD model at 1 m** (primary);
- the AD model at 2, 4 and 8 m, each recalibrated with its own fitted K and D (sensitivity);
- sensitivities at the 25th and 75th percentiles of R at the heads.

**Also apply the area × slope² rule (876.3 m²; 453 m² as a sensitivity) to the AD surface at 1 m.** This judges AD by the same rule as the split models.

**Score** every new row with the Addendum 29 scoring (classes, p, too high, Δ against the real landscape through the same rule) and the Addendum 31 band count. For the R rule, Δ is against the real landscape through the R rule; for the area × slope² rule, against the real landscape at 876.3 m².

## 2. A head misfit over all heads (George)

**Heads.** For each surface and rule, its heads are the seeds of its channel network (for AD under the share-of-uplift rule: the upper end of each connected set of channel cells on the lidar's 1 m D8). Only heads inside the M&D study area count, because M&D mapped only there. The mapped heads are Steve's 67.

**Distance.** The flow-path distance between two heads on the lidar's 1 m D8: the sum of the D8 path lengths from each down to the first cell their paths share. Two heads whose paths do not meet inside the domain are not a pair.

**Pairing.** Of the two sets (model heads, mapped heads), the larger is the source. Each source head is paired with the nearest head of the other set by flow-path distance. Report also the pairing in the other direction as a check.

**Misfit.** H = the sum of squared flow-path distances over the number of pairs (m²); also its square root (m), the median distance, the number of model heads, the number of pairs and the number of source heads with no partner.

**Surfaces:** real landscape (876.3 and 453 m²; R rule); AD at 1 m under the share-of-uplift rule, the R rule and the area × slope² rule; AD at 2, 4 and 8 m under the share-of-uplift and R rules; linear split model (self-consistent, K and D held); nonlinear split model, one pass; nonlinear split model, one pass, with the minimum-area rule (Addendum 32 pass 1).

## 3. Figures (rules of §0.6)

1. **Where do the mapped heads sit in incision-to-diffusion ratio?** R at the 67 mapped heads on the lidar (log axis, stated), with R_cal and the percentile lines, beside R over all lidar blocks inside the study area.
2. **Where does each model start relative to the real landscape in the same hollow?** Addendum 32 Figure 2 with the new AD rows (R rule; area × slope² rule).
3. **Do AD's heads fall where the field heads do under a fair rule?** The Addendum 31 area–slope plot with panels for AD under the R rule and the area × slope² rule.
4. **How far is each surface's set of heads from the mapped heads?** The all-heads misfit (square root, in metres) per surface and rule, with the number of model heads beside it; the real landscape on top.
5. **What do the heads look like?** Two 400 m windows on the hillshade: mapped heads, the real landscape's heads, and AD's heads under the three rules.

## 4. Readings (written now)

- **R-1, the calibration works on the real landscape:** under the R rule the real landscape's median p is within ±15 m of the mapped heads.
- **R-2, AD is too high even under a calibrated rule:** under the R rule at 1 m, AD's too-high share exceeds the real landscape's (under the same rule) by at least 0.3. Report at 2, 4 and 8 m and at the 25th and 75th percentiles.
- **R-3, AD under the split models' rule:** the same test with the area × slope² rule at 876.3 m².
- **M-1, all-heads misfit:** AD's H under every rule is at least 2 × the real landscape's (same rule); the linear split model's and the nonlinear one-pass models' H is at most 1.5 × the real landscape's at 876.3 m².

**Planner's expectations:** R_cal is several times larger than R on AD's own surface near the mapped heads, because AD's surface is smoother there; R-1 holds; R-2 holds at every spacing and percentile (George expects AD to fail); R-3 holds; AD makes far more heads than were mapped, so its H is much larger than its one-per-hollow scores suggested; M-1 holds.

## 5. Report and STOP

`reports/v2/<YYYYMMDDTHHMM>PST_ttv_ad_heads_all_heads.md`. Outline: (1) plain summary, at most 10 lines, starting with R-1, R-2, R-3, then M-1; (2) state check; (3) the calibration (R at the heads, R_cal, undefined heads); (4) AD under the new rules, with the comparison rows; (5) the all-heads misfit; (6) the planner's expectations, held or not; (7) what the evidence supports and where it is weak; (8) decisions needed; (9) appendices: rules and verdicts, per-hollow table, per-surface head counts, run ids, Slurm accounting, every choice made.

**Stop.** Do not merge or tag. Push after the Addendum 2 §5 check.
