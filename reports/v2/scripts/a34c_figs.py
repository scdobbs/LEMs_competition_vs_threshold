#!/usr/bin/env python3
"""Addendum 34 scorecard (a34c): the two figures and the table of ratios, from the a34b measures file and <A34C run>/extras.json
(a34c_measure.py). No solve. Titles are questions; captions "How to read" / "What it shows".

Figure 1, the scorecard: one row per model, three ratios per row on one logarithmic axis (K / K0, crest sharpness / the lidar's,
hillslope gradient / the lidar's), each in its own lane of the row with a shaded bar for how well the field value is known (68 %):
  - K: the 68 % interval of the channel-profile steepness k_s (Addendum 23, basin bootstrap), as K0 = U / k_s;
  - crest: the segment-bootstrap interval of the lidar's median crest curvature over that median;
  - gradient: the block-bootstrap interval of the lidar's median hillslope gradient over that median (a34c_boot.py, 150 m blocks).
Each crest and gradient marker carries the model's own 68 % interval by the same method. A ratio is a match when the model's
interval overlaps the field bar (K has no stored interval: when the value is inside the bar). The lidar's 10th to 90th percentile
spreads stay in the table as context and are not drawn.
Markers are hollow where the parameter behind the ratio was held and not fitted: K for the K marker, D for the crest and gradient
markers. A value off the axis is an arrow at the edge with the value beside it.
Held rows use the same field values for every model (K0 and Heimsath's D/U of 71 m); the nonlinear held rows are interpolated
between the stored runs at D 0.004 and 0.005 (pale markers). A surface with fewer than MIN_CREST crest cells gets no crest marker
and no crest match.
Figure 2: crest sharpness / the lidar's against D / U for the nonlinear ladder.
Figure 1 itself (paste a34c-3) is the simple scorecard: the three models at K0 and Heimsath's D/U only, crest and gradient markers only;
the ten-row figure above is kept as fig1_scorecard_full.png.
Paste a34c-4 replaced it again with a two-panel figure (one dot per model per panel, no bars or intervals, caption "What it shows"
only); the three-row figure is kept as fig1_scorecard_3rows.png.
Paste a34c-5 added a shaded-relief panel to each row (one window, WINDOW, from <A34C run>/tiles/surfaces_bbox.npz, a34c_tiles.py) and a
second figure of the fitted models, fig3_scorecard_fitted.png; the two-panel figure is kept as fig1_scorecard_2panels.png.
Writes reports/v2/figures/a34c/ and <A34C run>/post/{captions.json, table.md}.
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a17_common import hillshade  # noqa: E402
from a23_common import RESULTS_ROOT, a23_run_dir, dump, load_json  # noqa: E402
from a34_common import D_FIELD, REPO, U_CHANNEL, U_RIDGE  # noqa: E402
from a34c_measure import A34B_RUN, run_dir  # noqa: E402

FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a34c")
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 9, "figure.titlesize": 12.5})
K_C, CREST_C, GRAD_C = "#2166ac", "#b2182b", "#d95f02"
XLIM = (0.2, 10.0)
MIN_CREST = 50
WINDOW = (580, 520, 400)      # the shaded-relief window: first row, first column on the 1 m domain lattice, side in m
CAPTIONS: dict[str, dict[str, str]] = {}
RELIEF_NOTES: dict[str, tuple[float, float, float]] = {}
OBLIQUE_NOTES: dict[str, dict[str, float]] = {}
Z_CAP = 0.6      # the tallest an oblique panel is drawn, as a fraction of the window's side


def num(x: float | None) -> str:
    if x is None:
        return "none"
    return f"{x:,.0f}" if abs(x) >= 100 else (f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}")


def save(fig, name: str, how: str, what: str, y: float = -0.02) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, y, f"How to read: {how}\nWhat it shows: {what}" if how else f"What it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    CAPTIONS[name] = {"how": how, "what": what}


def main() -> None:
    M = load_json(os.path.join(RESULTS_ROOT, A34B_RUN, "measures.json"))
    X = load_json(os.path.join(run_dir(), "extras.json"))
    per = M["per_surface"]
    sp = X["lidar_spread"]
    missing: list[str] = []

    # ---- the field bars: the 68 % uncertainty of the field value, as a ratio to it
    B = load_json(os.path.join(run_dir(), "boot.json"))
    bs = B["per_surface"]
    lid = per["lidar"]
    meas = load_json(os.path.join(a23_run_dir(), "domain", "domain.json"))["measured"]["ks_1000"]
    ks = meas["ks"]
    k_band68 = (ks / meas["ks_ci68"][1], ks / meas["ks_ci68"][0])
    bands = {"K": k_band68, "crest": (lid["crest_ci68"][0] / lid["crest_curvature"], lid["crest_ci68"][1] / lid["crest_curvature"]),
             "gradient": (bs["lidar"]["ci68"][0] / lid["gradient"], bs["lidar"]["ci68"][1] / lid["gradient"])}
    spreads = {"crest": (sp["crest_cells"]["p10_over_median"], sp["crest_cells"]["p90_over_median"]), "gradient": (sp["gradient_cells"]["p10_over_median"], sp["gradient_cells"]["p90_over_median"])}

    # ---- the rows
    # the two interpolated nonlinear rows: not stored surfaces. Every value is interpolated linearly in log D between the ladder
    # surfaces at D 0.004 and 0.005 (the intervals' ends the same way): at the D where the crest ratio is 1 (a34b rule 3, "D matched
    # to crests") and at Heimsath's D scaled to 65 m/Myr (D/U 71 m, the held row at the field values).
    cm = M["crest_match"]
    D_HEIM = D_FIELD * U_CHANNEL / U_RIDGE
    extra: dict = {}

    def interp_row(key: str, D: float) -> None:
        qa, qb = per["NL_D0.0040"], per["NL_D0.0050"]
        tt = float(np.log(D / qa["D"]) / np.log(qb["D"] / qa["D"]))
        assert 0.0 <= tt <= 1.0, tt

        def lin(u: float, v: float) -> float:
            return u + tt * (v - u)

        extra[key] = {"D": D, "K_over_K0": 1.0, "K_fitted": False, "interp": True, "t": tt, "crest_ratio": lin(qa["crest_ratio"], qb["crest_ratio"]),
                      "gradient_ratio": lin(qa["gradient_ratio"], qb["gradient_ratio"]), "crest_ci68": [lin(qa["crest_ci68"][k], qb["crest_ci68"][k]) for k in (0, 1)]}
        bs[key] = {"ci68": [lin(bs["NL_D0.0040"]["ci68"][k], bs["NL_D0.0050"]["ci68"][k]) for k in (0, 1)]}

    if "D_crest" in cm:
        interp_row("NL_interp", cm["D_crest"])
        assert abs(extra["NL_interp"]["crest_ratio"] - 1) < 1e-9
    interp_row("NL_heim", D_HEIM)
    # each model's fitted rows first, then its held rows
    spec = [("AD_1m", "AD model, K and D fitted at 1 m", True), ("AD_8m", "AD model, K and D fitted at 8 m", True),
            ("AD_scaled", "AD model, K₀ and Heimsath's D/U held", False), ("AD_field", "AD model, context: Heimsath's D, unscaled", False),
            ("LS_fit", "Linear split model, K and D fitted", True), ("LS_scaled", "Linear split model, K₀ and Heimsath's D/U held", False),
            ("NL_Kcheck", "Nonlinear split model, K fitted, D held", False), ("NL_interp", "Nonlinear split model, D matched to crests\n(interpolated between D 0.004 and 0.005)", True),
            ("NL_heim", "Nonlinear split model, K₀ and Heimsath's D/U held\n(interpolated between D 0.004 and 0.005)", False),
            ("NL_a26", "Nonlinear split model, context: Heimsath's D,\nunscaled (the Addendum 26 fit)", False)]
    table_only = [("NL_D0.0040", "Nonlinear split model, stored run used in the interpolation", False), ("NL_D0.0050", "Nonlinear split model, stored run used in the interpolation", False)]
    rows = []
    for key, name, d_fitted in spec + table_only:
        q = X[key] if key in ("LS_scaled", "AD_scaled") else (extra.get(key) or per.get(key))
        if q is None:
            missing.append(name.replace("\n", " "))
            continue
        r = {"key": key, "name": name, "q": q, "D_fitted": d_fitted, "on_figure": (key, name, d_fitted) in spec, "full": name.replace("\n", " ") + (f", D {q['D']:.2g}" if key.startswith("NL_") else "")}
        if key in ("AD_scaled", "LS_scaled", "NL_heim"):
            r["full"] = r["full"].replace(", D 0.0046", "") + " (D 0.0046, D/U 71 m)"
        # each ratio: value, its own 68 % interval as a ratio to the field value (None where there is none), and the verdict
        ci_c = [v / lid["crest_curvature"] for v in q["crest_ci68"]] if q.get("crest_ci68") else None
        ci_g = [v / lid["gradient"] for v in bs[key]["ci68"]] if key in bs else None
        # a crest set of fewer than MIN_CREST cells is not a crest measurement: no marker, no match (the value stays in the table)
        r["few_crests"] = q.get("n_crest") is not None and q["n_crest"] < MIN_CREST
        r["ratio"] = {"K": (q["K_over_K0"], None), "crest": (None if r["few_crests"] else q["crest_ratio"], ci_c), "gradient": (q["gradient_ratio"], ci_g)}
        r["match"] = {}
        for ln, (v, ci) in r["ratio"].items():
            if v is None:
                r["match"][ln] = False
                continue
            lo, hi = ci if ci else (v, v)
            r["match"][ln] = bool(lo <= bands[ln][1] and hi >= bands[ln][0])
        rows.append(r)
    all_rows = rows
    rows = [r for r in all_rows if r["on_figure"]]
    n = len(rows)

    fig, ax = plt.subplots(figsize=(11.5, 0.78 * n + 1.6))
    lanes = (("K", "K_over_K0", K_C, "s", 0.26), ("crest", "crest_ratio", CREST_C, "o", 0.0), ("gradient", "gradient_ratio", GRAD_C, "^", -0.26))
    notes: list[str] = []
    for i, r in enumerate(rows):
        y0 = n - 1 - i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color="0.965", zorder=0)
        q = r["q"]
        for lane, _field, col, mk, dy in lanes:
            y = y0 + dy
            lo, hi = bands[lane]
            ax.add_patch(Rectangle((lo, y - 0.11), hi - lo, 0.22, facecolor=col, alpha=0.3, edgecolor="none", zorder=1))
            v, ci = r["ratio"][lane]
            if v is None:
                ax.text(XLIM[1] / 1.05, y, f"no crest set to measure ({q['n_crest']} cells)", ha="right", va="center", fontsize=8.5, color=col, zorder=5)
                notes.append(f"{r['full']}: no crest ratio, because its surface has only {q['n_crest']} crest cells against the lidar's {lid['n_crest']:,}")
                continue
            fitted = q.get("K_fitted", False) if lane == "K" else r["D_fitted"]
            if v > XLIM[1] or v < XLIM[0]:
                high = v > XLIM[1]
                xe = XLIM[1] / 1.03 if high else XLIM[0] * 1.03
                ax.annotate("", xy=(xe, y), xytext=(xe / 1.22 if high else xe * 1.22, y), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.8}, zorder=5)
                ax.text(xe / 1.26 if high else xe * 1.26, y, num(v), ha="right" if high else "left", va="center", fontsize=8.5, color="0.15", zorder=5)
            else:
                interp = bool(q.get("interp"))
                if ci:
                    ax.plot([max(ci[0], XLIM[0]), min(ci[1], XLIM[1])], [y, y], color=col, lw=2.2, solid_capstyle="butt", zorder=3)
                    for e in ci:
                        if XLIM[0] < e < XLIM[1] and ci[1] / ci[0] > 1.10:      # caps only where the line is longer than the marker
                            ax.plot([e, e], [y - 0.07, y + 0.07], color=col, lw=1.4, zorder=3)
                face = "w" if not fitted else (to_rgba(col, 0.4) if interp else col)
                ax.plot(v, y, marker=mk, color=col, mfc=face, mec=col, mew=1.6, ms=8.5, ls="none", zorder=4)
    ax.axvline(1.0, color="k", lw=1.0, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    xt = [0.2, 0.5, 1, 2, 5, 10]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{t:g}" for t in xt])
    ax.minorticks_off()
    ax.set_ylim(-0.55, n - 0.45)
    ax.set_yticks([n - 1 - i for i in range(n)])
    ax.set_yticklabels([f"{r['name']}\nD {r['q']['D']:.2g} m²/yr, D/U {r['q']['D'] / U_CHANNEL:.0f} m" for r in rows], fontsize=8.8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("model value ÷ field value (logarithmic axis); 1 is a match")
    ax.grid(axis="x", color="0.88", zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    leg = [Line2D([], [], marker="s", color=K_C, ms=8, ls="none", label="K ÷ K₀ (channel coefficient)"),
           Line2D([], [], marker="o", color=CREST_C, ms=8, ls="none", label="crest sharpness ÷ the lidar's"),
           Line2D([], [], marker="^", color=GRAD_C, ms=8, ls="none", label="hillslope gradient ÷ the lidar's"),
           Line2D([], [], marker="o", color="0.3", mfc="w", mew=1.6, ms=8, ls="none", label="hollow: the parameter was held, not fitted"),
           Line2D([], [], marker="o", color="0.3", mfc=to_rgba("0.3", 0.4), mew=1.6, ms=8, ls="none", label="pale: interpolated between two runs, not a stored surface"),
           Line2D([], [], marker="|", color="0.3", ms=8, lw=2.2, label="line through a marker: the model's 68 % interval"),
           Patch(facecolor="0.5", alpha=0.35, label="shaded bar: the 68 % uncertainty of the field value"),
           Line2D([], [], marker=">", color="0.3", ms=7, lw=1.6, label="arrow: off the axis, value beside it")]
    fig.legend(handles=leg, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle("Which model gets K, crest shape and slope right at once?", y=0.995)
    fig.tight_layout(rect=(0, 0.11, 1, 0.98))

    def iv(ci: list[float] | None) -> str:
        return f" ({num(ci[0])} to {num(ci[1])})" if ci else ""

    def verdict(r: dict) -> str:
        return "yes" if all(r["match"].values()) else "no: " + ", ".join(ln for ln, ok in r["match"].items() if not ok)

    vals = "; ".join(f"{r['full']}: K {num(r['ratio']['K'][0])}{'' if r['q'].get('K_fitted') else ' (held)'}, crest {'not measurable' if r['few_crests'] else num(r['ratio']['crest'][0]) + iv(r['ratio']['crest'][1])}, "
                     f"gradient {num(r['ratio']['gradient'][0])}{iv(r['ratio']['gradient'][1])}" for r in rows)
    inside = [r["full"] for r in rows if all(r["match"].values())]
    how = ("One row per model, labelled with its D and the D/U that implies at 65 m/Myr. Each row has three markers on one logarithmic axis, each the model's value divided by the field's, so 1 (the black "
           "line) is a match and a marker to the right is too high. Blue square: the channel coefficient K over K₀, the value read from the lidar's channel profiles. Red circle: crest sharpness, the "
           "median curvature of the model's own ridge crests over the lidar's. Orange triangle: the median hillslope gradient on the model's own hillslopes over the lidar's. A filled marker means the "
           "parameter behind it was fitted (K for the square; D for the circle and the triangle); a hollow marker means it was held at the stated value. Each model's fitted rows come first, then its held rows. "
           "Held rows use the same field values for every model: K₀ and Heimsath's D/U of 71 m, which is D = 0.0046 m²/yr at 65 m/Myr; the rows marked context use Heimsath's D unscaled (D/U 38 m). "
           "What D was fitted to differs by model: the AD and linear split models' D was fitted to the elevations; the nonlinear split model's D, in the row \"D matched to crests\", was set so that its crest sharpness "
           "equals the lidar's, so that row's crest marker is on 1 by construction. That row and the nonlinear held row are not stored surfaces: their values are interpolated between the runs at D 0.004 and 0.005, and their markers are pale. "
           "In the row \"K fitted, D held\" the nonlinear model's K was fitted to the elevations at D 0.003, the ladder value with the lowest elevation misfit, with D not fitted further. The shaded bar behind each marker is how well the "
           "field value itself is known, at 68 %: for K, the bootstrap over the channel basins of the profile steepness; for crest sharpness, the bootstrap over ridge segments of the lidar's median; for "
           f"gradient, a bootstrap over {B['block_m']} m square blocks of hillslope of the lidar's median. The line through a crest or gradient marker is the model's own 68 % interval by the same method; most "
           "are shorter than the marker is wide. K markers have no line because no interval was stored with the fits. A ratio counts as a match when the model's interval overlaps the shaded bar (for K, "
           "when the marker is inside it). An arrow at the edge is a value off the axis, with the value beside it. Where a surface has fewer than 50 crest cells there is no crest marker, and the row says so.")
    what = (f"The shaded bars: K {bands['K'][0]:.2f} to {bands['K'][1]:.2f}; crest sharpness {bands['crest'][0]:.2f} to {bands['crest'][1]:.2f}; hillslope gradient "
            f"{bands['gradient'][0]:.2f} to {bands['gradient'][1]:.2f}. By row, with the model's 68 % interval in brackets: " + vals + ". "
            + ("All three ratios match: " + ", ".join(inside) + ". " if inside else "No row matches on all three ratios. ")
            + "Matches by row: " + "; ".join(f"{r['full']}: " + (", ".join(ln for ln, ok in r["match"].items() if ok) or "none") for r in rows) + ". "
            + "A K marker on 1 that is hollow matches by construction, because K was set to K₀. "
            + ""
            + ("Left out because not stored: " + "; ".join(missing) + ". " if missing else "") + ("Rows without all three ratios: " + "; ".join(notes) + "." if notes else "Every row has all three ratios."))
    save(fig, "fig1_scorecard_full.png", how, what, y=0.0)

    # ---- figure 1, the simple scorecard (paste a34c-3): the three models at the field's K and D only, crest and gradient only
    by = {r["key"]: r for r in all_rows}
    srows = [(by["AD_scaled"], "AD model"), (by["LS_scaled"], "Linear split model"), (by["NL_heim"], "Nonlinear split model\n(interpolated between\nD 0.004 and 0.005)")]
    xl = (0.5, 12.0)
    ns = len(srows)
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for i, (r, _lab) in enumerate(srows):
        y0 = ns - 1 - i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color="0.965", zorder=0)
        for lane, col, mk, dy in (("crest", CREST_C, "o", 0.17), ("gradient", GRAD_C, "^", -0.17)):
            y = y0 + dy
            lo, hi = bands[lane]
            ax.add_patch(Rectangle((lo, y - 0.1), hi - lo, 0.2, facecolor=col, alpha=0.3, edgecolor="none", zorder=1))
            v, ci = r["ratio"][lane]
            if v is None:
                ax.text(xl[1] / 1.05, y, f"too few crests to measure ({r['q']['n_crest']} cells)", ha="right", va="center", fontsize=8.5, color="0.15", zorder=5)
                continue
            if v > xl[1] or v < xl[0]:
                high = v > xl[1]
                xe = xl[1] / 1.03 if high else xl[0] * 1.03
                ax.annotate("", xy=(xe, y), xytext=(xe / 1.22 if high else xe * 1.22, y), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.8}, zorder=5)
                ax.text(xe / 1.26 if high else xe * 1.26, y, num(v), ha="right" if high else "left", va="center", fontsize=8.5, color="0.15", zorder=5)
                continue
            if ci:
                ax.plot([max(ci[0], xl[0]), min(ci[1], xl[1])], [y, y], color=col, lw=2.2, solid_capstyle="butt", zorder=3)
                for e in ci:
                    if xl[0] < e < xl[1] and ci[1] / ci[0] > 1.10:
                        ax.plot([e, e], [y - 0.07, y + 0.07], color=col, lw=1.4, zorder=3)
            ax.plot(v, y, marker=mk, color=col, mfc=to_rgba(col, 0.35) if r["q"].get("interp") else col, mec=col, mew=1.6, ms=8.5, ls="none", zorder=4)
    ax.axvline(1.0, color="k", lw=1.0, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(*xl)
    xt = [0.5, 1, 2, 5, 10]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{t:g}" for t in xt])
    ax.minorticks_off()
    ax.set_ylim(-0.5, ns - 0.5)
    ax.set_yticks([ns - 1 - i for i in range(ns)])
    ax.set_yticklabels([lab for _r, lab in srows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("model ÷ lidar (logarithmic axis); 1 is a match")
    ax.grid(axis="x", color="0.88", zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    leg = [Line2D([], [], marker="o", color=CREST_C, ms=8, ls="none", label="crest sharpness ÷ the lidar's"),
           Line2D([], [], marker="^", color=GRAD_C, ms=8, ls="none", label="hillslope gradient ÷ the lidar's"),
           Line2D([], [], marker="|", color="0.3", ms=8, lw=2.2, label="line: the model's 68 % interval"),
           Patch(facecolor="0.5", alpha=0.35, label="shaded bar: the field value's 68 % uncertainty"),
           Line2D([], [], marker="o", color="0.3", mfc=to_rgba("0.3", 0.35), mew=1.6, ms=8, ls="none", label="pale: interpolated, not a stored run")]
    fig.legend(handles=leg, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle("With the field's K and D, which model looks like the real landscape?", y=0.995)
    fig.tight_layout(rect=(0, 0.2, 1, 0.97))
    ad, ls_, nl = (r for r, _lab in srows)
    how_s = ("Each row is a model at the field's K₀ and Heimsath's D/U (71 m). Circle: crest sharpness over the lidar's. Triangle: hillslope gradient over the lidar's. "
             "1 is a match; right is too sharp or steep.")
    what_s = (f"Hillslopes: AD {num(ad['ratio']['gradient'][0])} × the lidar's, linear split {num(ls_['ratio']['gradient'][0])} ×, nonlinear split {num(nl['ratio']['gradient'][0])} ×. "
              f"Crests: linear split {num(ls_['ratio']['crest'][0])} ×, nonlinear split {num(nl['ratio']['crest'][0])} ×; "
              + (f"the AD surface has {ad['q']['n_crest']} crest cells, too few to measure." if ad["few_crests"] else f"AD {num(ad['ratio']['crest'][0])} ×."))
    nwords = len((how_s + " " + what_s).split()) + 7      # the two lead-ins
    assert nwords < 80, nwords
    print("simple caption words:", nwords)
    save(fig, "fig1_scorecard_3rows.png", how_s, what_s, y=0.0)

    # ---- figure 1, two panels (paste a34c-4): one dot per model per panel, the value beside it, nothing else
    def times(v: float) -> str:
        return f"{v:.1f}×" if v >= 1.95 else f"{v:.2f}×"

    AXIS = (0.1, 10.0)      # the one log axis of the landscape scorecards' dot panels

    labs = ("AD", "Linear split", "Nonlinear split")
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.9), sharey=True)
    for ax, lane, ttl in zip(axs, ("crest", "gradient"), ("Ridge crests", "Hillslope steepness"), strict=True):
        for i, (r, _lab) in enumerate(srows):
            y = ns - 1 - i
            v = r["ratio"][lane][0]
            if v is None:
                ax.text(1.12, y, "no ridges formed", ha="left", va="center", fontsize=9.5, color="0.15")
                continue
            assert 0.5 <= v <= 10.0, v
            ax.plot(v, y, marker="o", color=K_C, ms=10, ls="none", zorder=4)
            ax.annotate(times(v), (v, y), xytext=(-9, 0) if (v < 1 or v > 5) else (9, 0), textcoords="offset points", ha="right" if (v < 1 or v > 5) else "left", va="center", fontsize=9.5, color="0.15")
        ax.axvline(1.0, color="k", lw=1.2, zorder=2)
        ax.text(1.0, ns - 0.42, "matches the real landscape", ha="center", va="bottom", fontsize=8.5)
        ax.set_xscale("log")
        ax.set_xlim(0.5, 10.0)
        ax.set_xticks([0.5, 1, 2, 5, 10])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
        ax.set_ylim(-0.5, ns - 0.45)
        ax.set_yticks([ns - 1 - i for i in range(ns)])
        ax.set_yticklabels(labs)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("model ÷ lidar")
        ax.set_title(ttl, pad=20)
        ax.grid(axis="x", color="0.9", zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    fig.suptitle("With the field's K and D, which model looks like the real landscape?", y=1.0)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97), w_pad=3.0)
    save(fig, "fig1_scorecard_2panels.png", "",
         f"With K₀ and Heimsath's D/U of 71 m, only the nonlinear split model is near the lidar on both (crests {times(nl['ratio']['crest'][0])}, steepness {times(nl['ratio']['gradient'][0])}). "
         f"The linear split model has the crests ({times(ls_['ratio']['crest'][0])}) but hillslopes {times(ls_['ratio']['gradient'][0])} as steep; the AD model forms no ridges and is {times(ad['ratio']['gradient'][0])} as steep.", y=0.0)

    # ---- figures 1 and 3 with landscapes (paste a34c-5): each row is a model's shaded relief in one window, then its two dots
    T = np.load(os.path.join(run_dir(), "tiles", "surfaces_bbox.npz"))
    wr, wc = WINDOW[0] - int(T["box"][0]), WINDOW[1] - int(T["box"][2])
    assert T["poly"][wr:wr + WINDOW[2], wc:wc + WINDOW[2]].all(), "the window is not wholly inside the M&D study area"
    wx0, wy1 = float(T["origin"][0]) + WINDOW[1], float(T["origin"][1]) - WINDOW[0]      # upper-left corner of the window

    def relief(key: str):
        """Hillshade of the window (same sun for every surface) and its extent in metres from the window's upper-left corner."""
        if key == "AD_8m_own_grid":
            x8, y8 = (float(v) for v in T["origin8"])
            j0, j1 = int(np.floor((wx0 - x8) / 8)) - 1, int(np.ceil((wx0 + WINDOW[2] - x8) / 8)) + 1
            i0, i1 = int(np.floor((y8 - wy1) / 8)) - 1, int(np.ceil((y8 - wy1 + WINDOW[2]) / 8)) + 1
            hs = hillshade(T[key][i0:i1, j0:j1].astype(float), 8.0)
            return hs, (x8 + 8 * j0 - wx0, x8 + 8 * j1 - wx0, y8 - 8 * i1 - wy1 + WINDOW[2], y8 - 8 * i0 - wy1 + WINDOW[2])
        pad = 2
        hs = hillshade(T[key][wr - pad:wr + WINDOW[2] + pad, wc - pad:wc + WINDOW[2] + pad].astype(float), 1.0)
        return hs[pad:-pad, pad:-pad], (0, WINDOW[2], 0, WINDOW[2])

    def window_mesh(key: str):
        """The window as a mesh: x east and y north in metres from its south-west corner, elevation, and the cell size."""
        n = WINDOW[2]
        if key == "AD_8m_own_grid":
            x8, y8 = (float(v) for v in T["origin8"])
            jj = np.arange(T[key].shape[1])
            ii = np.arange(T[key].shape[0])
            xc, yc = x8 + 8 * (jj + 0.5) - wx0, (y8 - 8 * (ii + 0.5)) - (wy1 - n)
            js, is_ = jj[(xc >= 0) & (xc <= n)], ii[(yc >= 0) & (yc <= n)]
            X, Y = np.meshgrid(xc[js], yc[is_])
            return X, Y, T[key][np.ix_(is_, js)].astype(float), 8.0
        X, Y = np.meshgrid(np.arange(n) + 0.5, n - (np.arange(n) + 0.5))
        return X, Y, T[key][wr:wr + n, wc:wc + n].astype(float), 1.0

    def oblique(fig, spec, key: str, scale_bar: bool) -> None:
        """An oblique view of the window in the manner of the manuscript's Figure 4: coloured by the panel's own elevation range,
        shaded with the sun from the northwest, seen from the south-east. Heights are true to scale (no vertical exaggeration)
        unless the relief is more than Z_CAP of the window's side, when the height is compressed to Z_CAP and the panel says so."""
        from matplotlib.colors import LightSource, Normalize
        X, Y, Z, cell = window_mesh(key)
        zlo, zhi = float(np.nanmin(Z)), float(np.nanmax(Z))
        rel = (zhi - zlo) / WINDOW[2]
        zr = min(rel, Z_CAP)
        norm = Normalize(zlo, zhi)
        rgb = LightSource(315, 45).shade(Z, cmap=plt.get_cmap("terrain"), norm=norm, vert_exag=zr / rel, dx=cell, dy=cell, blend_mode="soft")
        st = 2 if cell == 1.0 else 1
        ax = fig.add_subplot(spec, projection="3d", computed_zorder=False)
        sf = ax.plot_surface(X[::st, ::st], Y[::st, ::st], Z[::st, ::st], facecolors=rgb[::st, ::st][:-1, :-1], rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        ax.set_xlim(0, WINDOW[2])
        ax.set_ylim(0, WINDOW[2])
        ax.set_zlim(zlo, zhi)
        sf.set_clip_on(False)
        ax.set_box_aspect((1, 1, zr), zoom=1.22 if zr < 0.5 else 0.98)
        ax.view_init(elev=32, azim=-55)
        ax.set_axis_off()
        if scale_bar:
            ax.plot([40, 90], [-18, -18], [float(Z[-1, 65])] * 2, color="k", lw=3, solid_capstyle="butt", zorder=10, clip_on=False)
            ax.text(40, -40, float(Z[-1, 65]), "50 m", ha="right", va="top", fontsize=8, zorder=10, clip_on=False)
        pos = ax.get_position()
        cax = fig.add_axes((pos.x1 + 0.004, pos.y0 + 0.25 * pos.height, 0.009, 0.45 * pos.height))
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="terrain"), cax=cax)
        cb.set_ticks([zlo, zhi])
        cb.set_ticklabels([f"{zlo:,.0f}", f"{zhi:,.0f} m"])
        cb.ax.tick_params(labelsize=7, length=2)
        cb.outline.set_linewidth(0.5)
        OBLIQUE_NOTES[key] = {"z_min": zlo, "z_max": zhi, "relief": zhi - zlo, "height_compressed_by": rel / zr}
        if rel > Z_CAP:
            fig.text(pos.x0 + 0.5 * pos.width, pos.y0 - 0.005 * pos.height, f"height compressed {rel / zr:.1f}× to fit", ha="center", va="bottom", fontsize=7.5, color="0.15")

    lidar_heads_label = ""

    def landscape_card(name: str, title: str, card: list[tuple], what_l: str, three_d: bool = False) -> None:
        nr = len(card)
        fig = plt.figure(figsize=(10.4, 1.92 * nr + 1.05))
        gs = fig.add_gridspec(nr, 5, width_ratios=(1.05, 1.2, 1.1, 1.1, 1.1) if three_d else (1.15, 1.0, 1.2, 1.2, 1.2), left=0.01, right=0.975, top=1 - 1.1 / (1.92 * nr + 1.05), bottom=0.62 / (1.92 * nr + 1.05), hspace=0.07, wspace=0.34 if three_d else 0.2)
        for i, (lab, sub, key, vc, vg, vh) in enumerate(card):
            axl = fig.add_subplot(gs[i, 0])
            axl.axis("off")
            axl.text(0.97, 0.56 if sub else 0.5, lab, ha="right", va="bottom" if sub else "center", fontsize=9.5, transform=axl.transAxes)
            if sub:
                axl.text(0.97, 0.5, sub, ha="right", va="top", fontsize=8.5, color="0.3", transform=axl.transAxes)
            if three_d:
                oblique(fig, gs[i, 1], key, i == 0)
                if i == 0:
                    fig.text(sum(gs[0, 1].get_position(fig).intervalx) / 2, gs[0, 1].get_position(fig).y1 + 0.3 / (1.92 * nr + 1.05), "Oblique view,\ncoloured by elevation", ha="center", va="bottom", fontsize=10.5)
            else:
                axr = fig.add_subplot(gs[i, 1])
                hs, ext = relief(key)
                axr.imshow(hs, cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="nearest")
                axr.set_xlim(0, WINDOW[2])
                axr.set_ylim(0, WINDOW[2])
                axr.set_xticks([])
                axr.set_yticks([])
                if np.nanmean(hs) < 0.05:
                    # a panel that is black under the common sun and scale: say why (one face sloping away from the light)
                    zw = T[key][wr:wr + WINDOW[2], wc:wc + WINDOW[2]]
                    zl = T["lidar"][wr:wr + WINDOW[2], wc:wc + WINDOW[2]]
                    RELIEF_NOTES[key] = (float(np.nanmax(zw) - np.nanmin(zw)), float(np.nanmax(zl) - np.nanmin(zl)), float(np.nanmean(hs == 0)))
                    axr.text(WINDOW[2] / 2, WINDOW[2] / 2, f"one slope facing away\nfrom the light:\n{RELIEF_NOTES[key][0]:,.0f} m of relief here\n(lidar: {RELIEF_NOTES[key][1]:,.0f} m)", ha="center", va="center", fontsize=8, color="w")
                if i == 0:
                    axr.plot([25, 75], [22, 22], color="w", lw=5, solid_capstyle="butt")
                    axr.plot([25, 75], [22, 22], color="k", lw=2.5, solid_capstyle="butt")
                    axr.text(50, 34, "50 m", ha="center", va="bottom", fontsize=8, color="k", bbox={"facecolor": "w", "edgecolor": "none", "pad": 1.2, "alpha": 0.85})
                    axr.set_title("Shaded relief", fontsize=10.5, pad=20)
            panels = ((vc, "Hilltop curvature,\n∇²z at crests", "model ÷ lidar", "too few ridge crests\nto measure"), (vg, "Hillslope gradient,\n|∇z|", "model ÷ lidar", ""),
                      (vh, "Channel heads,\nF score", "model ÷ real landscape", "not scored\n(lidar network)"))
            for j, (v, ttl, xlab, none_text) in enumerate(panels):
                ax = fig.add_subplot(gs[i, 2 + j])
                ax.set_facecolor("none")
                fabs = None
                if isinstance(v, tuple):
                    v, fabs = v
                if v is None:
                    ax.text(1.15, 0, none_text, ha="left", va="center", fontsize=8.5, color="0.15")
                elif v < AXIS[0] or v > AXIS[1]:
                    low = v < AXIS[0]
                    xe = AXIS[0] * 1.03 if low else AXIS[1] / 1.03
                    ax.annotate("", xy=(xe, 0), xytext=(xe * 1.6 if low else xe / 1.6, 0), arrowprops={"arrowstyle": "-|>", "color": K_C, "lw": 2.2, "mutation_scale": 16}, zorder=5)
                    ax.text(xe * 1.7 if low else xe / 1.7, 0, times(v), ha="left" if low else "right", va="center", fontsize=9.5, color="0.15")
                else:
                    ax.plot(v, 0, marker="o", color=K_C, ms=10, ls="none", zorder=4)
                    if i > 0:
                        left = v < 1 or v > 4
                        ax.annotate(times(v), (v, 0), xytext=(-9, 0) if left else (9, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=9.5, color="0.15")
                    if fabs is not None and i > 0:
                        left = v < 1 or v > 4
                        ax.annotate(f"F {fabs:.2f}", (v, 0), xytext=(-9, -11) if left else (9, -11), textcoords="offset points", ha="right" if left else "left", va="top", fontsize=8, color="0.3")
                    elif fabs is not None:
                        ax.annotate(lidar_heads_label, (v, 0), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=7.5, color="0.3")
                ax.axvline(1.0, color="k", lw=1.2, zorder=2)
                ax.set_xscale("log")
                ax.set_xlim(*AXIS)
                ax.set_ylim(-1, 1)
                ax.set_xticks([0.1, 0.3, 1, 3, 10])
                ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"] if i == nr - 1 else [])
                ax.minorticks_off()
                ax.set_yticks([])
                ax.grid(axis="x", color="0.9", zorder=0)
                for s in ("top", "right", "left"):
                    ax.spines[s].set_visible(False)
                if i < nr - 1:
                    ax.spines["bottom"].set_visible(False)
                    ax.tick_params(axis="x", length=0)
                else:
                    ax.set_xlabel(xlab)
                if i == 0:
                    ax.set_title(ttl, fontsize=10, pad=20)
                    ax.text(1.0, 1.04, "matches the real landscape", ha="center", va="bottom", fontsize=8)
        fig.suptitle(title, y=0.997)
        save(fig, name, "", what_l, y=0.012)

    def ratios(key: str) -> tuple[float | None, float]:
        r = by[key]
        return r["ratio"]["crest"][0], r["ratio"]["gradient"][0]

    def kx(key: str) -> str:
        v = by[key]["q"]["K_over_K0"]
        return f"K {v:.1f} × field" if v >= 1.95 else f"K {v:.2f} × field"

    # channel heads (a34c_heads.py): F at 50 m divided by the real landscape's F under the same head rule. AD rows use the
    # incision-to-diffusion rule calibrated at the mapped heads (the AD model's best); a split surface solved on the lidar's
    # network is not scored.
    HT = load_json(os.path.join(run_dir(), "heads", "table.json"))["rows"]

    def heads(code: str | None) -> tuple[float, float] | None:
        if code is None:
            return None
        q = HT[code]["rates"]["50"]
        return float(q["F_over_real"]), float(q["F"])

    f_obs, f_obsr = HT["OBS"]["rates"]["50"]["F"], HT["OBSR"]["rates"]["50"]["F"]
    lid_row = ("Real landscape\n(lidar)", "", "lidar", 1.0, 1.0, (1.0, f_obs))
    lidar_heads_label = f"F {f_obs:.2f} (area × slope²)\nF {f_obsr:.2f} (AD's rule)"
    hf, h1, h8 = heads("ADF_R"), heads("ADR"), heads("ADR_dx8")
    heads_note = (f"under the AD model's best head rule the real landscape itself scores F {f_obsr:.2f} (against {f_obs:.2f} under area × slope²), and the split surfaces, solved on the lidar's channel network, are not scored")
    landscape_card("fig1_scorecard.png", "With the field's K and D, which model looks like the real landscape?",
                   [lid_row, ("AD", "", "AD_scaled", *ratios("AD_scaled"), hf), ("Linear split", "", "LS_scaled", *ratios("LS_scaled"), None),
                    ("Nonlinear split", "relief: the stored run at\nD/U 77 m, the nearest", "NL_D0.0050", *ratios("NL_heim"), None)],
                   f"With K₀ and Heimsath's D/U of 71 m the nonlinear split model is near the lidar in curvature ({times(nl['ratio']['crest'][0])}) and gradient ({times(nl['ratio']['gradient'][0])}), the linear split model "
                   f"has the curvature ({times(ls_['ratio']['crest'][0])}) but {times(ls_['ratio']['gradient'][0])} the gradient, and the AD model has too few crests to measure and {times(ad['ratio']['gradient'][0])} the gradient. "
                   f"The AD model's head score is {times(hf[0])} the real landscape's (F {hf[1]:.2f}), but {heads_note}.", three_d=True)
    fit = {k: ratios(k) for k in ("AD_1m", "AD_8m", "LS_fit", "NL_Kcheck")}
    landscape_card("fig3_scorecard_fitted.png", "When K and D are fitted, can any model look like the real landscape?",
                   [lid_row, ("AD, K and D fitted\nat 1 m", kx("AD_1m"), "AD_1m", *fit["AD_1m"], h1), ("AD, K and D fitted\nat 8 m", kx("AD_8m"), "AD_8m_own_grid", *fit["AD_8m"], h8),
                    ("Linear split,\nK and D fitted", kx("LS_fit"), "LS_fit", *fit["LS_fit"], None),
                    ("Nonlinear split, K fitted,\nD set at 0.003 (elevations\ncan't pick D)", kx("NL_Kcheck"), "NL_Kcheck", *fit["NL_Kcheck"], None)],
                   f"No fitted model matches the lidar in both curvature and gradient: AD {times(fit['AD_1m'][0])} and {times(fit['AD_1m'][1])} at 1 m, {times(fit['AD_8m'][0])} and {times(fit['AD_8m'][1])} at 8 m; linear split "
                   f"{times(fit['LS_fit'][0])} and {times(fit['LS_fit'][1])}; nonlinear split, the nearest, {times(fit['NL_Kcheck'][0])} and {times(fit['NL_Kcheck'][1])}. "
                   f"The AD model's head scores are {times(h1[0])} (1 m, F {h1[1]:.2f}) and {times(h8[0])} (8 m, F {h8[1]:.2f}) the real landscape's, but {heads_note}.", three_d=True)

    # ---- figure 2
    lad = sorted((q for q in per.values() if q.get("ladder")), key=lambda q: q["D"])
    du = np.array([q["D"] / U_CHANNEL for q in lad])
    rr = np.array([q["crest_ratio"] for q in lad])
    cm = M["crest_match"]
    heim = D_FIELD / U_RIDGE
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(du, rr, "o-", color=CREST_C, lw=1.8, ms=6, zorder=4, label="nonlinear split model, D stepped")
    ax.axhline(1.0, color="k", lw=1.2, zorder=2)
    ax.axvline(heim, color="#1b7837", lw=1.6, zorder=3, label="Heimsath (0.0025 m²/yr at 35 m/Myr)")
    if "D_crest" in cm:
        xc = cm["D_crest_over_U_m"]
        ax.plot(xc, 1.0, marker="X", color="k", ms=11, ls="none", zorder=6, label="where the model's crests match the lidar's")
        ax.annotate(f"D/U = {xc:.0f} m", (xc, 1.0), xytext=(10, 10), textcoords="offset points", ha="left", fontsize=9.5)
    ax.set_yscale("log")
    yt = [0.5, 1, 2, 3]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{t:g}" for t in yt])
    ax.minorticks_off()
    ax.set_ylim(0.38, 3.3)
    ax.set_xlim(0, 165)
    ax.set_xlabel("D/U of the model (m): D divided by 65 m/Myr")
    ax.set_ylabel("crest sharpness ÷ the lidar's\n(logarithmic axis); 1 is a match")
    ax.set_title("Does the model's D/U match Heimsath's?")
    ax.grid(color="0.92", zorder=0)
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)
    fig.tight_layout()
    cross = (f"The model's crests match the lidar's at D/U = {cm['D_crest_over_U_m']:.0f} m, between the runs at {cm['crossings'][0]['between'][0] / U_CHANNEL:.0f} m (ratio "
             f"{cm['crossings'][0]['ratios'][0]:.2f}) and {cm['crossings'][0]['between'][1] / U_CHANNEL:.0f} m ({cm['crossings'][0]['ratios'][1]:.2f}); Heimsath's value is {heim:.0f} m, so the model's is "
             f"{cm['D_crest_over_U_m'] / heim:.2f} × Heimsath's. ") if "D_crest" in cm else f"The ratio never reaches 1; the closest is {cm['closest']['ratio']:.2f}. "
    save(fig, "fig2_D_over_U.png",
         "Each red point is one run of the nonlinear split model. Across: the run's D divided by the lowering rate it was run at, 65 m/Myr, in metres. Up: the curvature of the model's own ridge crests "
         "divided by the lidar's, on a logarithmic axis; on the black line the model's crests are as sharp as the real ones, above it they are too sharp. The green line is the D/U of Heimsath's field "
         "measurements, 0.0025 m²/yr with ridgetops lowering at 35 m/Myr. The black cross is where the red line meets 1.",
         cross + "Hillslope shape fixes only D/U, not D. "
         f"The same D/U gives D of about {cm.get('D_at_35', float('nan')):.4f} m²/yr if the hillslopes lower at 35 m/Myr and about {cm.get('D_crest', float('nan')):.4f} m²/yr if they lower at 65 m/Myr; "
         "which rate is right is not settled. By run (D/U in m: ratio): " + ", ".join(f"{a:.0f}: {b:.2f}" for a, b in zip(du, rr, strict=True)) + ".", y=-0.01)

    # ---- the table behind figure 1
    t = ["| model | D (m²/yr) | D/U at 65 m/Myr (m) | K ÷ K₀ | crest sharpness ÷ the lidar's (68 %) | hillslope gradient ÷ the lidar's (68 %) | matches on | all three match |", "|---|---|---|---|---|---|---|---|"]
    for r in all_rows:
        q = r["q"]
        t.append(f"| {r['full']}{'' if r['on_figure'] else ' (table only)'} | {q['D']:.4g}{(' (matched to crests, interpolated)' if q.get('interp') else ' (fitted)') if r['D_fitted'] else (' (held, interpolated)' if q.get('interp') else ' (held)')} | {q['D'] / U_CHANNEL:.0f} | {num(q['K_over_K0'])}{' (fitted)' if q.get('K_fitted') else ' (held)'} | "
                 f"{(num(q['crest_ratio']) + ' from ' + str(q['n_crest']) + ' crest cells, not a measurement') if r['few_crests'] else num(r['ratio']['crest'][0]) + (iv(r['ratio']['crest'][1]) or ' (no interval)')} | {num(r['ratio']['gradient'][0])}{iv(r['ratio']['gradient'][1])} | "
                 f"{', '.join(ln for ln, ok in r['match'].items() if ok) or 'none'} | {'yes' if all(r['match'].values()) else 'no'} |")
    t.append(f"| The field value's 68 % uncertainty (the shaded bars) | | | {bands['K'][0]:.2f} to {bands['K'][1]:.2f} | {bands['crest'][0]:.2f} to {bands['crest'][1]:.2f} | {bands['gradient'][0]:.2f} to {bands['gradient'][1]:.2f} | | |")
    t.append(f"| For context, not on the figure: the lidar's 10th to 90th percentile ÷ its median | | | | {spreads['crest'][0]:.2f} to {spreads['crest'][1]:.2f} | {spreads['gradient'][0]:.2f} to {spreads['gradient'][1]:.2f} | | |")
    os.makedirs(os.path.join(run_dir(), "post"), exist_ok=True)
    open(os.path.join(run_dir(), "post", "table.md"), "w").write("\n".join(t) + "\n")
    dump(CAPTIONS, os.path.join(run_dir(), "post", "captions.json"))
    dump({"bands": bands, "spreads": spreads, "missing": missing, "notes": notes, "matches": {r["full"]: r["match"] for r in all_rows}, "interp_t": {k: v["t"] for k, v in extra.items()}, "relief_notes": RELIEF_NOTES, "oblique_notes": OBLIQUE_NOTES, "window": {"row0": WINDOW[0], "col0": WINDOW[1], "side_m": WINDOW[2], "x_min": wx0, "x_max": wx0 + WINDOW[2], "y_min": wy1 - WINDOW[2], "y_max": wy1}, "boot": {k: B[k] for k in B if k != "per_surface"}}, os.path.join(run_dir(), "post", "bands.json"))
    print("\n".join(t))
    print("bands", bands, "missing", missing, "notes", notes)


if __name__ == "__main__":
    main()
