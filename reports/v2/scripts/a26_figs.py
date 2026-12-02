#!/usr/bin/env python3
"""Addendum 26 figures (directive section 5: titles as questions, two-part captions, plain names, numbers in the captions, every figure
rendered and looked at), in reports/v2/figures/a26/; captions to <run>/post/captions.json. Also the housekeeping re-render of Addendum
25 figure 4 (section 4: per-panel vertical scaling so that the two field-value panels are readable), written in place in
reports/v2/figures/a25/ with a copy here. usage: a26_figs.py [--only N] (N = 1..6, 7 = the Addendum 25 figure 4)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a25_common import (  # noqa: E402
    COLOUR25,
    D2_RANGE,
    D3_RANGE,
    FIELD_KEYS,
    MARKER25,
    PLAIN25,
    WINDOW_M,
    best_window,
    load_a23_surfaces,
    load_field_surfaces,
)
from a25_common import FIG_DIR as FIG_DIR25  # noqa: E402
from a26_common import (  # noqa: E402
    AD_C,
    ALL_SPACINGS,
    FIG_DIR,
    SC_LINEAR,
    SC_RUNS,
    SPLIT_C,
    U_PRIMARY,
    U_SENS,
    a25_path,
    crest_sets,
    dump,
    fixed_values,
    hillshade,
    load_domain,
    load_json,
    out_path,
)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7.5, "figure.titlesize": 12})
CAPTIONS: dict[str, dict[str, str]] = {}
NL_C = "#1b7837"          # the nonlinear split model
RUN_LS = {"A1": "-", "A2": "--", "A3": "-."}
RUN_MK = {"A1": "o", "A2": "s", "A3": "^", "A4": "D", "A5": "P"}


def save(fig, name: str, how: str, what: str, fig_dir: str = FIG_DIR) -> str:
    os.makedirs(fig_dir, exist_ok=True)
    fig.text(0.01, -0.01, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    path = os.path.join(fig_dir, name)
    for sc in (1.0, 0.8, 0.6, 0.45):
        fig.savefig(path, dpi=int(160 * sc), bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    CAPTIONS[name] = {"how": how, "what": what}
    return path


def metrics() -> dict[str, Any]:
    return load_json(out_path("post", "metrics.json"))


# ----------------------------------------------------------------------------- figure 1: E*-R*

def fig1() -> None:
    ers = load_json(out_path("erstar", "erstar.json"))
    px = pd.read_parquet(out_path("erstar", "erstar_pixels.parquet"))
    p = ers["primary"]
    sc = p["S_c_fit"]["S_c"]
    d = px[(px.network == "mapped") & px.used]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.plot(d.E_star, d.R_star, ".", color="0.6", ms=3, alpha=0.5, label=f"crest pixels of the real landscape ({len(d):,}), at the fitted S_c", zorder=2)
    E = np.array(ers["curve"]["E"])
    ax.plot(E, ers["curve"]["R"], color=NL_C, lw=2, label="steady nonlinear hillslope (Roering et al. 2007)", zorder=4)
    ax.plot(E, ers["curve"]["linear_R"], color="k", lw=1.2, ls="--", label="linear diffusion: R* = E*/4 at these definitions", zorder=3)
    b = pd.DataFrame(p["bins"])
    ax.errorbar(b.E_median, b.R_median, yerr=np.vstack([b.R_median - b.R_q25, b.R_q75 - b.R_median]), fmt="s", color="#d7301f", ms=6, capsize=3, lw=1.2,
                label="bin medians with the interquartile range", zorder=5)
    ax.axhline(1.0, color="0.4", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 200)
    ax.set_ylim(0.02, 3)
    ax.set_xlabel("E* = 2 C_ht L_H / S_c (dimensionless, log axis)")
    ax.set_ylabel("R* = S̄ / S_c (dimensionless, log axis)")
    ax.set_title(f"Is Tennessee Valley's hillslope transport nonlinear? (lidar only; S_c fitted = {sc:.3f})")
    ax.legend(loc="lower right", framealpha=0.95)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    rn = p["ratio_normalised"]
    save(fig, "fig1_erstar.png",
         "Each grey dot is one crest pixel of the real landscape: E* (its crest curvature times its hillslope length, over S_c) against R* (its mean hillslope gradient over S_c), both at the "
         "fitted S_c, log axes. The green curve is the steady nonlinear hillslope of Roering et al. (2007); the dashed line is linear diffusion (R* = E*/4 with these definitions, the "
         "correction stated in Addendum 8's code); red squares are the bin medians of R* with the interquartile range. Points below the dashed line are hillslopes whose mean gradient is "
         "smaller than their crest curvature times their length would give under linear diffusion: sharp crests over gentle flanks.",
         f"S_c = {sc:.3f} (68 % segment bootstrap {p['S_c_fit']['S_c_ci68'][0]:.3f}–{p['S_c_fit']['S_c_ci68'][1]:.3f}) from {p['n_used']:,} crest pixels traced to the mapped-head network "
         f"(hillslope length median {p['L_H_median_m']:.0f} m, relief median {p['R_median_m']:.1f} m). The linear-limit ratio 2 S̄ / (C_ht L_H) has median {rn['median']:.3f} "
         f"(68 % {rn['ci68'][0]:.3f}–{rn['ci68'][1]:.3f}; 1 = linear). E* median {p['E_star_median_at_fit']:.1f}: the hillslopes sit far up the nonlinear curve, where R* approaches 1.")


# ----------------------------------------------------------------------------- figure 2: misfit against S_c

def fig2() -> None:
    met = metrics()
    best = met["best"]
    sc_e = met.get("S_c_erstar")
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    for run in SC_RUNS:
        p = out_path("nl", f"{run}_rows.parquet")
        if not os.path.exists(p):
            continue
        df = pd.read_parquet(p)
        df = df[df.S_c < SC_LINEAR].sort_values("S_c")
        lab = {"A1": "A1: U = 65 m/Myr, D = 0.0025 m²/yr (primary)", "A2": "A2: U = 65, D = 0.0032", "A3": "A3: U = 35, D = 0.0025"}[run]
        c = df[df.outcome == "converged"]
        ax.plot(c.S_c, c.mse_poly, ls=RUN_LS[run], color=NL_C, lw=1.6, marker=RUN_MK[run], ms=5, label=lab + " (converged)", zorder=4)
        ns = df[df.outcome == "no_steady_solution"]
        if len(ns):
            ax.plot(ns.S_c, ns.mse_poly, ls="none", marker=RUN_MK[run], ms=7, markerfacecolor="none", color=NL_C, markeredgewidth=1.2, label=lab + ": no steady solution (open)", zorder=4)
        nc = df[df.outcome == "not_converged"]
        if len(nc):
            ax.plot(nc.S_c, nc.mse_poly, ls="none", marker="x", ms=7, color="#d7301f", label=lab + ": not converged", zorder=4)
        lin = pd.read_parquet(p)
        lin = lin[lin.S_c >= SC_LINEAR]
        if len(lin):
            ax.axhline(float(lin.mse_poly.iloc[0]), color=NL_C, lw=0.8, ls=RUN_LS[run], alpha=0.5)
            ax.text(2.05, float(lin.mse_poly.iloc[0]), f"{run} linear (S_c → ∞): {float(lin.mse_poly.iloc[0]):,.0f}", fontsize=7, va="center", color=NL_C)
    for v, lab, col in ((best["split"], f"linear split best fit ({best['split']:.0f} m²)", SPLIT_C), (best["AD"], f"AD best fit ({best['AD']:.0f} m²)", AD_C), (best["plane"], f"plane baseline ({best['plane']:.0f} m²)", "0.3")):
        ax.axhline(v, color=col, lw=1.3, ls=":", zorder=2)
        ax.text(0.405, v, lab, fontsize=7.5, color=col, va="bottom")
    if sc_e:
        ax.axvline(sc_e, color="#d7301f", lw=1.2, ls="--", zorder=2)
        ax.text(sc_e, 0.97, f"E*–R* S_c = {sc_e:.3f}", rotation=90, ha="right", va="top", fontsize=8, color="#d7301f", transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("critical slope S_c (dimensionless, log axis)")
    ax.set_ylabel("misfit inside the M&D study area (m², log axis)")
    ax.set_title("Does the split model with nonlinear hillslopes fit at the field D? (misfit against S_c, K = K₀)")
    ax.annotate("lower is better", xy=(0.02, 0.08), xytext=(0.02, 0.3), textcoords="axes fraction", xycoords="axes fraction", ha="left", fontsize=8.5, arrowprops={"arrowstyle": "-|>", "color": "k"})
    ax.legend(loc="lower right", framealpha=0.95)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    pa = met.get("part_A", {})
    bits = []
    for run in SC_RUNS:
        b = pa.get(run, {}).get("best")
        if b:
            bits.append(f"{run}: best {b['mse_poly']:.0f} m² at S_c {b['S_c']:.3f} ({b['mse_poly'] / best['split']:.2f} × the linear split best fit)")
        else:
            bits.append(f"{run}: no converged evaluation")
    save(fig, "fig2_misfit_vs_Sc.png",
         "Misfit inside the study area against the critical slope S_c for the split model with nonlinear (Roering) hillslopes at the field D and the measured K₀, both axes logarithmic: "
         "solid line A1 (primary), dashed A2 (D = 0.0032), dash-dot A3 (U = 35 m/Myr). Filled markers are converged steady solutions; open markers are evaluations where more than 1 % of the "
         "interior hillslope cells reached the clip (no steady solution; the misfit is that of the clipped iterate); red crosses did not converge. Horizontal dotted lines: the linear split "
         "best fit, the AD best fit and the plane baseline (Addendum 23, 25); thin lines at the top: each run's linear limit. Vertical dashed line: the S_c the lidar's E*–R* relation gives.",
         "; ".join(bits) + f". E*–R* S_c {sc_e:.3f}." if sc_e else "; ".join(bits) + ".")


# ----------------------------------------------------------------------------- figure 3: crests against steepness with the Part A surfaces

def fig3() -> None:
    mb = load_json(a25_path("measures", "measures_B.json"))
    ma = load_json(out_path("measures", "measures_A.json"))
    per = mb["per_surface"]
    lid = per["obs"]
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    ax.axvspan(D2_RANGE[0] * lid["curv_a"]["median"], D2_RANGE[1] * lid["curv_a"]["median"], color="0.9", zorder=0)
    ax.axhspan(D3_RANGE[0] * lid["steepness"]["median"], D3_RANGE[1] * lid["steepness"]["median"], color="0.9", zorder=0)
    ax.add_patch(plt.Rectangle((D2_RANGE[0] * lid["curv_a"]["median"], D3_RANGE[0] * lid["steepness"]["median"]), (D2_RANGE[1] - D2_RANGE[0]) * lid["curv_a"]["median"],
                               (D3_RANGE[1] - D3_RANGE[0]) * lid["steepness"]["median"], facecolor="0.78", edgecolor="k", lw=0.8, zorder=1))
    handles = []
    for k in mb["surfaces"]:
        q = per[k]
        x, y = q["curv_a"]["median"], q["steepness"]["median"]
        if k == "obs":
            ax.plot(x, y, marker="*", color="k", ms=20, ls="none", zorder=6)
            handles.append(Line2D([], [], marker="*", color="k", ms=14, ls="none", label=PLAIN25[k]))
            continue
        if k.startswith("AD_f"):
            continue                                       # the AD field-value surfaces are not landscapes (Addendum 25): off the axes
        col, mk = COLOUR25[k], MARKER25[k]
        fc = "none" if k in FIELD_KEYS else ("0.6" if k == "F2_relief" else col)
        ax.plot(x, y, marker=mk, color=col, markerfacecolor=fc, ms=9, ls="none", zorder=5, markeredgewidth=1.3, alpha=0.9)
        handles.append(Line2D([], [], marker=mk, color=col, markerfacecolor=fc, ms=8, ls="none", markeredgewidth=1.3, label=PLAIN25[k] + " (Addendum 25)"))
    new = []
    for k, q in ma["per_surface"].items():
        if k == "A1_linear":
            continue
        x, y = q["curv_a"]["median"], q["steepness"]["median"]
        xerr = np.array([[x - q["curv_a"]["ci68"][0]], [q["curv_a"]["ci68"][1] - x]]) if q["curv_a"].get("ci68") else None
        ax.errorbar(x, y, xerr=xerr, fmt="none", ecolor=NL_C, elinewidth=0.8, capsize=2, zorder=6)
        steady = q.get("outcome") == "converged"
        fc = NL_C if steady else "none"
        ax.plot(x, y, marker=RUN_MK.get(k, "o"), color=NL_C, markerfacecolor=fc, ms=11, ls="none", zorder=7, markeredgecolor="k" if steady else NL_C, markeredgewidth=1.0 if steady else 1.6)
        handles.append(Line2D([], [], marker=RUN_MK.get(k, "o"), color=NL_C, markerfacecolor=fc, ms=9, ls="none", markeredgecolor="k" if steady else NL_C,
                              label=f"Nonlinear split model, {q['plain'].split(':')[0].split(' (')[0]} (S_c = {q['S_c']:.3f})" + ("" if steady else ": no steady solution (last iterate)")))
        new.append(f"{k}: crests {q['ratio_a']:.2f} ×, slopes {q['ratio_steep']:.2f} ×" + ("" if steady else " (no steady solution; the last iterate, not a solution)"))
    ax.set_xscale("log")
    ax.set_xlabel("crest curvature at the lidar's crest pixels, 11 m quadratic (m⁻¹; log axis)")
    ax.set_ylabel("median hillslope gradient (dimensionless)")
    ax.set_title("Which surfaces have the real crests and slopes? (Addendum 25 figure 1 with the nonlinear split surfaces added, in green)")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.95)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    inbox = [k for k, q in ma["per_surface"].items() if k != "A1_linear" and q.get("outcome") == "converged" and D2_RANGE[0] <= q["ratio_a"] <= D2_RANGE[1] and D3_RANGE[0] <= q["ratio_steep"] <= D3_RANGE[1]]
    save(fig, "fig3_crests_vs_steepness.png",
         "One marker per surface: the median crest curvature at the lidar's crest pixels (x, log axis) against the median gradient of the hillslope cells (y), as Addendum 25 figure 1. "
         "The star is the real landscape; the dark box is where a surface has both the real crests (0.67–1.5 ×) and the real slopes (0.8–1.25 ×). Blue and orange: the Addendum 25 linear "
         "surfaces (filled fitted, open field values; the four AD field-value surfaces, with gradients of 3–4, are off the axes). Green with black edges: the best surfaces of this addendum's "
         "nonlinear split runs (circle A1, square A2, triangle A3), with the 68 % segment-bootstrap bar on the crest curvature; the open plus is A5 (S_c from the lidar's E*–R* relation), "
         "which has no steady solution: its marker is the solver's last iterate, shown for position only.",
         f"Lidar: crest curvature {lid['curv_a']['median']:.4f} m⁻¹, median gradient {lid['steepness']['median']:.3f}. Nonlinear surfaces: " + "; ".join(new) + f". In the box: {', '.join(inbox) if inbox else 'none'}.")


# ----------------------------------------------------------------------------- figure 4: curvature against gradient with the A1 surface

def fig4() -> None:
    ma = load_json(out_path("measures", "measures_A.json"))
    per25 = load_json(a25_path("measures", "measures_B.json"))["per_surface"]
    dom = load_domain()
    fv = fixed_values(dom)
    fig, ax = plt.subplots(figsize=(10, 6))
    edges = np.array(ma["lidar"]["relation"]["bin_edges"])
    mid = 0.5 * (edges[:-1] + edges[1:])

    def series(rel):
        med = np.array([np.nan if v is None else v for v in rel["median"]])
        p16 = np.array([np.nan if v is None else v for v in rel["p16"]])
        p84 = np.array([np.nan if v is None else v for v in rel["p84"]])
        return med, p16, p84, np.array(rel["n"])

    med, p16, p84, n = series(ma["lidar"]["relation"])
    ok = np.isfinite(med)
    ax.fill_between(mid[ok], p16[ok], p84[ok], color="0.85", zorder=1, label="real landscape, 16–84 % of cells in the bin")
    ax.plot(mid[ok], med[ok], color="k", lw=2.5, marker="o", ms=4, label="real landscape (lidar), median per bin", zorder=5)
    for k, (col, ls, lab) in {"PF_C": (SPLIT_C, "-", "Split model, linear, fitted (Addendum 25)"), "SP_f65_25": (SPLIT_C, "--", "Split model, linear, field values U = 65, D = 0.0025 (Addendum 25)")}.items():
        if k in per25:
            m_, *_r = series(per25[k]["relation"])
            o = np.isfinite(m_)
            ax.plot(mid[o], m_[o], color=col, ls=ls, lw=1.3, label=lab, zorder=3)
    shown = []
    for k, ls in (("A1", "-"), ("A3", "-."), ("A2", "--")):
        if k in ma["per_surface"]:
            q = ma["per_surface"][k]
            m_, q16, q84, _n = series(q["relation"])
            o = np.isfinite(m_)
            if k == "A1":
                ax.fill_between(mid[o], q16[o], q84[o], color=NL_C, alpha=0.15, zorder=2, label="A1, 16–84 % of cells in the bin")
            ax.plot(mid[o], m_[o], color=NL_C, ls=ls, lw=2, label=f"Nonlinear split model, {q['plain']}", zorder=4)
            shown.append(f"{k} (S_c {q['S_c']:.3f}): overall median curvature {q['relation']['overall_median_curvature']:+.4f} m⁻¹ at a median gradient of {q['relation']['overall_median_gradient']:.3f}")
    for val, lab, col in ((U_PRIMARY / fv["D_field"], "U/D for the field D at U = 65 m/Myr (0.026)", "#e31a1c"), (U_SENS / fv["D_field"], "U/D for the field D at U = 35 m/Myr (0.014)", "#fb6a4a")):
        ax.axhline(val, color=col, lw=1, ls=":", zorder=2, label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-0.02, 0.07)
    ax.set_xlabel("gradient of the σ = 2 m smoothed surface (dimensionless), bins of 0.05")
    ax.set_ylabel("curvature, 11 m quadratic, positive = convex (m⁻¹)")
    ax.set_title("Does curvature fall with gradient on the nonlinear surface? (hillslope cells inside the study area)")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    rl = ma["lidar"]["relation"]
    save(fig, "fig4_curvature_vs_gradient.png",
         "On the hillslope cells (lidar drainage area below 1,000 m², more than 10 m from a crest), the median 11 m curvature in each 0.05-wide bin of gradient: black the real landscape (grey "
         "band 16–84 %), green the best surfaces of the nonlinear split runs (solid A1 with its 16–84 % band, dash-dot A3, dashed A2), blue the Addendum 25 linear surfaces for comparison "
         "(a linear model has one curvature U/D everywhere, so its line is flat). Dotted lines: U/D for the field D at the two U values, the curvature a nonlinear model has at its crests. "
         "Curvature falling towards zero as the gradient rises is what a critical-slope law produces: sharp crests, planar flanks.",
         f"Real landscape: overall median curvature {rl['overall_median_curvature']:+.4f} m⁻¹ at a median gradient of {rl['overall_median_gradient']:.3f}. " + "; ".join(shown) + ".")


# ----------------------------------------------------------------------------- figures 5 and 6: against spacing

def _part_b():
    met = metrics()
    g = met.get("part_B", {})
    rows = []
    for b in ALL_SPACINGS:
        q = g.get(str(b)) or g.get(b)
        if not q:
            continue
        rows.append({"dx": b, "AD_K": q.get("AD", {}).get("K_over_K0"), "AD_D": q.get("AD", {}).get("D"), "AD_mse": q.get("AD", {}).get("mse_poly"), "AD_r": q.get("AD", {}).get("r"),
                     "split_K": q.get("split", {}).get("K_over_K0"), "split_D": q.get("split", {}).get("D"), "split_mse": q.get("split", {}).get("mse_poly"),
                     "K0_grid_ratio": (q["grid"]["measured"]["ks"]["K0"] / met["fixed"]["K0_primary"]) if q["grid"]["measured"]["ks"].get("K0") else None})
    return pd.DataFrame(rows), met


def fig5() -> None:
    df, met = _part_b()
    fv = met["fixed"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5))
    a1.axhspan(0.5, 2.0, color="0.88", zorder=0)
    a1.axhline(1.0, color="k", lw=0.8)
    a1.plot(df.dx, df.AD_K, marker="o", color=AD_C, lw=2, ms=8, label="AD model, fitted K ÷ K₀ (the 1 m K₀)")
    a1.plot(df.dx, df.split_K, marker="s", color=SPLIT_C, lw=2, ms=8, label="Split model (876 m² rule), fitted K ÷ K₀")
    a1.plot(df.dx, df.K0_grid_ratio, marker="x", color="0.4", lw=1, ls=":", ms=7, label="K₀ re-measured on each grid ÷ the 1 m K₀ (χ–z sensitivity)")
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xticks(ALL_SPACINGS)
    a1.set_xticklabels([str(b) for b in ALL_SPACINGS])
    a1.xaxis.set_minor_formatter(NullFormatter())
    a1.set_xlabel("grid spacing (m; log axis)")
    a1.set_ylabel("fitted K ÷ measured K₀ (log axis)")
    a1.set_title("K ÷ K₀ against spacing (grey band: within a factor 2)")
    a1.legend(loc="best", framealpha=0.95)
    a1.grid(alpha=0.3, which="both")
    a2.plot(df.dx, df.AD_D, marker="o", color=AD_C, lw=2, ms=8, label="AD model, fitted D")
    a2.plot(df.dx, df.split_D, marker="s", color=SPLIT_C, lw=2, ms=8, label="Split model, fitted D")
    for D, lab, col, ls in ((fv["D_field"], "field D (Heimsath et al. 1999)", "#e31a1c", "--"), (fv["D_crest"], "crest D", "0.35", "-."), (fv["D_relief"], "relief D", "k", ":")):
        a2.axhline(D, color=col, ls=ls, lw=1.1)
        a2.text(8.3, D, lab, fontsize=7.5, color=col, va="bottom", ha="right")
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xticks(ALL_SPACINGS)
    a2.set_xticklabels([str(b) for b in ALL_SPACINGS])
    a2.xaxis.set_minor_formatter(NullFormatter())
    a2.set_xlabel("grid spacing (m; log axis)")
    a2.set_ylabel("fitted D (m²/yr; log axis)")
    a2.set_title("D against spacing")
    a2.legend(loc="best", framealpha=0.95)
    a2.grid(alpha=0.3, which="both")
    fig.suptitle("Do the fitted parameters depend on grid spacing? (AD and split models on the same domain at 1, 2, 4 and 8 m)")
    fig.tight_layout()
    vals = "; ".join(f"{int(r.dx)} m: AD K ÷ K₀ {r.AD_K:.2f}, D {r.AD_D:.5f}; split K ÷ K₀ {r.split_K:.3f}, D {r.split_D:.4f}" for r in df.itertuples() if r.AD_K is not None and r.split_K is not None)
    save(fig, "fig5_parameters_vs_spacing.png",
         "Left: the fitted K divided by the measured K₀ (the 1 m channel-profile value) against grid spacing for the AD model (orange circles) and the split model with the 876 m² rule (blue "
         "squares); grey band within a factor 2; grey crosses, K₀ re-measured by χ–z on each grid. Right: the fitted D of each model against spacing, with the field D, the crest D and the "
         "relief D marked. Both axes logarithmic on both panels. Every fit is on the same domain cut on each grid, misfit inside the study area on the grid's own cells.",
         vals + ".")


def fig6() -> None:
    df, met = _part_b()
    best = met["best"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(df.dx, df.AD_mse, marker="o", color=AD_C, lw=2, ms=8, label="AD model, K and D fitted")
    ax.plot(df.dx, df.split_mse, marker="s", color=SPLIT_C, lw=2, ms=8, label="Split model (876 m² rule), K and D fitted")
    ax.axhline(best["plane"], color="0.3", lw=1, ls=":")
    ax.text(1.0, best["plane"], f"plane baseline on the 1 m grid ({best['plane']:.0f} m²)", fontsize=7.5, color="0.3", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ALL_SPACINGS)
    ax.set_xticklabels([str(b) for b in ALL_SPACINGS])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("grid spacing (m; log axis)")
    ax.set_ylabel("misfit inside the M&D study area on the grid's own cells (m²; log axis)")
    ax.set_title("How does each model's misfit change with grid spacing?")
    ax.annotate("lower is better", xy=(0.02, 0.08), xytext=(0.02, 0.3), textcoords="axes fraction", xycoords="axes fraction", ha="left", fontsize=8.5, arrowprops={"arrowstyle": "-|>", "color": "k"})
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    save(fig, "fig6_misfit_vs_spacing.png",
         "The best misfit of each model inside the study area against grid spacing, both axes logarithmic (orange AD, blue split). The misfit is the mean squared elevation error over the "
         "polygon cells of each grid, so the four values of a model are on different cell sets (each grid's own), and the plane baseline is the 1 m value.",
         "; ".join(f"{int(r.dx)} m: AD {r.AD_mse:.0f} m², split {r.split_mse:.0f} m² ({r.split_mse / r.AD_mse:.2f} × AD)" for r in df.itertuples() if r.AD_mse is not None and r.split_mse is not None) + ".")


# ----------------------------------------------------------------------------- housekeeping: Addendum 25 figure 4 re-rendered

def fig7_a25() -> None:
    dom = load_domain()
    S = load_a23_surfaces(dom)
    S.update(load_field_surfaces())
    meas = load_json(a25_path("measures", "measures_B.json"))["per_surface"]
    panels = [k for k in ("obs", "PF_C", "AD", "SP_f65_25", "AD_f65_25") if k in S]
    cs = crest_sets(dom)
    valid = dom["domain"] & dom["poly"] & np.isfinite(dom["Z"])
    r0, c0, side = best_window(cs["in_poly"], valid, WINDOW_M)
    sl = (slice(r0, r0 + side), slice(c0, c0 + side))
    cm = cs["in_poly"][sl]
    crr, ccc = np.nonzero(cm)
    rel_lid = float(np.nanmax(S["obs"][sl]) - np.nanmin(S["obs"][sl]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 5.4))
    reliefs, factors = {}, {}
    for ax, k in zip(axes, panels, strict=True):
        Z = S[k][sl]
        rel = float(np.nanmax(Z) - np.nanmin(Z))
        zf = rel_lid / rel if rel > 0 else 1.0
        reliefs[k], factors[k] = rel, zf
        hs = np.nan_to_num(hillshade(Z, 1.0, z_factor=zf), nan=1.0)
        ax.imshow(hs, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.plot(ccc, crr, ",", color="#e31a1c", ms=2, zorder=5)
        ax.set_title(PLAIN25[k].replace(", field values", ",\nfield values").replace(" rule, fitted", " rule,\nfitted") + f"\nrelief {rel:.0f} m; vertical scale × {zf:.2f}", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        x0, y0 = side * 0.05, side * 0.94
        ax.plot([x0, x0 + 100], [y0, y0], color="k", lw=3, solid_capstyle="butt")
        ax.plot([x0, x0 + 100], [y0, y0], color="w", lw=1, solid_capstyle="butt")
        ax.text(x0 + 50, y0 - side * 0.02, "100 m", ha="center", va="bottom", fontsize=7.5, bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1})
    xa, ya = side * 0.93, side * 0.2
    axes[0].annotate("", xy=(xa, ya - side * 0.1), xytext=(xa, ya), arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.5})
    axes[0].text(xa, ya - side * 0.11, "N", ha="center", va="bottom", fontsize=9, fontweight="bold", bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1})
    fig.suptitle("What do the crests look like? One 300 m × 300 m window, 1 m hillshades lit from the north-west, each panel vertically scaled to the lidar's relief, the lidar's crest pixels in red", fontsize=10.5)
    fig.legend(handles=[Line2D([], [], marker="s", color="#e31a1c", ls="none", ms=5, label="crest pixels of the real landscape (Addendum 23 set)")], loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    x_m, y_m = dom["x0"] + c0, dom["y1"] - r0
    how = (f"Five hillshades of the same 300 m × 300 m window (upper-left corner x = {x_m:.0f}, y = {y_m:.0f}, EPSG:6339; the window inside the study area with the most crest pixels), lit from "
           "azimuth 315°, altitude 45°. Re-rendered by Addendum 26: each panel's elevations are scaled by the factor in its title (the lidar's relief in the window ÷ the panel's) before shading, so "
           "that a surface with several times the lidar's relief is not saturated to black and white and its crest shapes can be read; the lidar panel is unscaled (factor 1). Red dots the lidar's "
           "crest pixels; scale bar 100 m; north up. Sharper crests show as narrower bright-to-dark transitions along the ridges.")
    what = ("Relief inside the window (and the vertical scale applied): " + "; ".join(f"{PLAIN25[k]} {reliefs[k]:.0f} m (× {factors[k]:.2f})" for k in panels) +
            ". Crest curvature at the lidar's crest pixels over the whole study area (11 m quadratic): " + "; ".join(f"{PLAIN25[k]} {meas[k]['curv_a']['median']:.4f} m⁻¹ ({meas[k]['ratio_a']:.2f} × the lidar)" for k in panels if k in meas) +
            f". {crr.size} crest pixels in the window.")
    path = save(fig, "fig4_crest_hillshades.png", how, what, fig_dir=FIG_DIR25)
    os.makedirs(FIG_DIR, exist_ok=True)
    shutil.copy(path, os.path.join(FIG_DIR, "a25_fig4_crest_hillshades_rerendered.png"))
    cap25 = a25_path("post", "captions.json")
    old = load_json(cap25)
    old["fig4_crest_hillshades.png"] = {"how": how, "what": what}
    dump(old, cap25)
    CAPTIONS["a25_fig4_crest_hillshades_rerendered.png"] = CAPTIONS.pop("fig4_crest_hillshades.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, default=0)
    a = p.parse_args()
    t0 = time.time()
    todo = [a.only] if a.only else [1, 2, 3, 4, 5, 6, 7]
    for n, fn in ((1, fig1), (2, fig2), (3, fig3), (4, fig4), (5, fig5), (6, fig6), (7, fig7_a25)):
        if n in todo:
            try:
                fn()
                print(f"figure {n} done [{time.time() - t0:.0f} s]", flush=True)
            except FileNotFoundError as e:
                print(f"figure {n} skipped: {e}", flush=True)
    cap_p = out_path("post", "captions.json")
    old = load_json(cap_p) if os.path.exists(cap_p) and a.only else {}
    dump(old | CAPTIONS, cap_p)
    print(f"figures {todo} done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
