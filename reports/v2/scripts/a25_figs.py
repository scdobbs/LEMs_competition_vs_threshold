#!/usr/bin/env python3
"""Addendum 25 figures (directive section 5: plain words, titles as questions, two-part captions, numbers in the captions, every figure
rendered and looked at). Figures 1-4 of section 5 plus the added figure 5 (curvature against gradient on the real hillslopes), in
reports/v2/figures/a25/; captions to <run>/post/captions.json. usage: a25_figs.py [--only N]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a25_common import (  # noqa: E402
    COLOUR25,
    D2_RANGE,
    D3_RANGE,
    FIELD_KEYS,
    FIG_DIR,
    K_BAND,
    MARKER25,
    PLAIN25,
    U_PRIMARY,
    U_SENS,
    WINDOW_M,
    best_window,
    crest_sets,
    dump,
    hillshade,
    load_a23_surfaces,
    load_domain,
    load_field_surfaces,
    load_json,
    out_path,
)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7.5, "figure.titlesize": 12})
CAPTIONS: dict[str, dict[str, str]] = {}
SPLIT_C, AD_C = COLOUR25["PF_C"], COLOUR25["AD"]


def save(fig, name: str, how: str, what: str) -> str:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, -0.01, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    path = os.path.join(FIG_DIR, name)
    for sc in (1.0, 0.8, 0.6, 0.45):
        fig.savefig(path, dpi=int(160 * sc), bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    CAPTIONS[name] = {"how": how, "what": what}
    return path


def measures() -> dict[str, Any]:
    p = out_path("measures", "measures_B.json")
    return load_json(p if os.path.exists(p) else out_path("measures", "measures_A.json"))


def is_field(k: str) -> bool:
    return k in FIELD_KEYS


# ----------------------------------------------------------------------------- figure 1

def fig1(MEAS: dict[str, Any]) -> None:
    per = MEAS["per_surface"]
    lid = per["obs"]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.axvspan(D2_RANGE[0] * lid["curv_a"]["median"], D2_RANGE[1] * lid["curv_a"]["median"], color="0.9", zorder=0)
    ax.axhspan(D3_RANGE[0] * lid["steepness"]["median"], D3_RANGE[1] * lid["steepness"]["median"], color="0.9", zorder=0)
    ax.add_patch(plt.Rectangle((D2_RANGE[0] * lid["curv_a"]["median"], D3_RANGE[0] * lid["steepness"]["median"]), (D2_RANGE[1] - D2_RANGE[0]) * lid["curv_a"]["median"],
                               (D3_RANGE[1] - D3_RANGE[0]) * lid["steepness"]["median"], facecolor="0.78", edgecolor="k", lw=0.8, zorder=1))
    handles = []
    for k in MEAS["surfaces"]:
        q = per[k]
        x, y = q["curv_a"]["median"], q["steepness"]["median"]
        xerr = np.array([[x - q["curv_a"]["ci68"][0]], [q["curv_a"]["ci68"][1] - x]]) if q["curv_a"].get("ci68") else None
        if k == "obs":
            ax.plot(x, y, marker="*", color="k", ms=20, ls="none", zorder=6, markeredgecolor="k")
            handles.append(Line2D([], [], marker="*", color="k", ms=14, ls="none", label=PLAIN25[k]))
            continue
        col, mk = COLOUR25[k], MARKER25[k]
        fc = "none" if is_field(k) else ("0.6" if k == "F2_relief" else col)
        ax.errorbar(x, y, xerr=xerr, fmt="none", ecolor=col, elinewidth=0.8, capsize=2, zorder=4)
        ax.plot(x, y, marker=mk, color=col, markerfacecolor=fc, ms=10 if is_field(k) else 9, ls="none", zorder=5, markeredgewidth=1.4)
        handles.append(Line2D([], [], marker=mk, color=col, markerfacecolor=fc, ms=8, ls="none", markeredgewidth=1.4, label=PLAIN25[k]))
    ax.set_xscale("log")
    ax.set_xlabel("crest curvature at the lidar's crest pixels, 11 m quadratic (m⁻¹; log axis)")
    ax.set_ylabel("median hillslope gradient (dimensionless)")
    ax.set_title("Which surfaces have the real landscape's crests and slopes? (the box: crests within 0.67–1.5 × and slopes within 0.8–1.25 × the lidar's)")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.95)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    hold = [PLAIN25[k] for k in MEAS["surfaces"] if k != "obs" and D2_RANGE[0] <= per[k]["ratio_a"] <= D2_RANGE[1] and D3_RANGE[0] <= per[k]["ratio_steep"] <= D3_RANGE[1]]
    vals = "; ".join(f"{PLAIN25[k]}: crests {per[k]['ratio_a']:.2f} ×, slopes {per[k]['ratio_steep']:.2f} ×" for k in MEAS["surfaces"] if k != "obs")
    save(fig, "fig1_crests_vs_steepness.png",
         "One marker per surface: the median crest curvature at the lidar's crest pixels (x, log axis; bars are the 68 % segment-bootstrap interval) against the median gradient of the hillslope "
         "cells (y). The large star is the real landscape; the dark box is where a surface has both the real crests (0.67–1.5 ×) and the real slopes (0.8–1.25 ×); the light bands are each "
         "condition alone. Filled markers are fitted runs, open markers the nothing-fitted field-value runs, the grey-filled marker the nothing-fitted relief-D run. Blue: split model; "
         "orange: AD model. Marker shape for the field-value runs: circle U = 65 D = 0.0025, square U = 65 D = 0.0032, up-triangle U = 35 D = 0.0025, down-triangle U = 35 D = 0.0032.",
         f"Lidar crest curvature {lid['curv_a']['median']:.4f} m⁻¹ (68 % {lid['curv_a']['ci68'][0]:.4f}–{lid['curv_a']['ci68'][1]:.4f}), median hillslope gradient {lid['steepness']['median']:.3f}. "
         f"Surfaces in the box: {', '.join(hold) if hold else 'none'}. Ratios to the lidar: {vals}.")


# ----------------------------------------------------------------------------- figures 2 and 3

def profiles() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    SP = pd.read_parquet(out_path("fits", "split_profile.parquet"))
    AP = pd.read_parquet(out_path("fits", "AD_profile_D.parquet"))
    AK0 = pd.read_parquet(out_path("fits", "AD_K0fixed.parquet")).sort_values("D")
    SF, AF = load_json(out_path("fits", "split_field.json")), load_json(out_path("fits", "AD_field.json"))
    return SP, AP, AK0, SF, AF, SF["fixed"]


def vlines(ax, fv: dict[str, Any], ymax_frac: float = 0.97) -> None:
    for D, lab, col, ls in ((fv["D_field"], "field D (Heimsath et al. 1999)", "#e31a1c", "--"), (fv["D_field_sens"], "field D, measured densities", "#e31a1c", ":"),
                            (fv["D_crest"], "crest D", "0.35", "-."), (fv["D_relief"], "relief D", "k", ":")):
        ax.axvline(D, color=col, ls=ls, lw=1.1, zorder=2)
        ax.text(D, ymax_frac, lab, rotation=90, ha="right", va="top", fontsize=7.5, color=col, transform=ax.get_xaxis_transform())


def fig2(MEAS: dict[str, Any]) -> None:
    SP, AP, AK0, SF, AF, fv = profiles()
    base = MEAS.get("baseline") or load_json(out_path("measures", "measures_A.json"))["baseline"]
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    ax.plot(SP.D, SP.mse_poly, color=SPLIT_C, lw=2, label="Split model, M&D area × slope² rule, K re-fitted at each D")
    ax.plot(AP.D, AP.mse_poly, color=AD_C, lw=2, label="AD model, K re-fitted at each D")
    ax.plot(SP.D, SP.mse_K0_poly, color=SPLIT_C, lw=1.2, ls="--", label="Split model, K = K₀ (nothing fitted)")
    ak = AK0[(AK0.D >= SP.D.min()) & (AK0.D <= SP.D.max())]
    ax.plot(ak.D, ak.mse_poly, color=AD_C, lw=1.2, ls="--", label="AD model, K = K₀ (nothing fitted)")
    for runs, col in ((SF["runs"], SPLIT_C), (AF["runs"], AD_C)):
        for k, v in runs.items():
            if abs(v["U"] - U_PRIMARY) < 1e-12:
                ax.plot(v["D"], v["mse_poly"], marker=MARKER25[k], color=col, markerfacecolor="none", ms=9, ls="none", markeredgewidth=1.4, zorder=6)
    ax.axhline(base["rows"]["smooth50"]["mse"], color="0.5", lw=1, ls=(0, (1, 2)), zorder=1)
    ax.text(SP.D.max(), base["rows"]["smooth50"]["mse"], "lidar smoothed 50 m (reference)", ha="right", va="bottom", fontsize=7.5, color="0.4")
    vlines(ax, fv)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("D (m²/yr; log axis)")
    ax.set_ylabel("misfit inside the M&D study area (m²; log axis)")
    ax.set_title("How does each model's misfit change with D?")
    ax.annotate("lower is better", xy=(0.02, 0.08), xytext=(0.02, 0.3), textcoords="axes fraction", xycoords="axes fraction", ha="left", fontsize=8.5,
                arrowprops={"arrowstyle": "-|>", "color": "k"})
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.06), framealpha=0.95)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    js, ja = int(np.argmin(SP.mse_poly.to_numpy())), int(np.argmin(AP.mse_poly.to_numpy()))
    sf, af = SP[np.isclose(SP.D, fv["D_field"])].iloc[0], AP[np.isclose(AP.D, fv["D_field"])].iloc[0]
    save(fig, "fig2_misfit_vs_D.png",
         "Misfit inside the study area against D for the split model (blue) and the AD model (orange), both axes logarithmic. Solid: K re-fitted at each D (the best each model can do at that D); "
         "dashed: K held at the measured K₀ (nothing fitted); the open markers on the dashed curves are the field-value runs at U = 65 m/Myr (circle D = 0.0025, square D = 0.0032). "
         "Vertical lines: the field D of Heimsath et al. (1999) with the two density conversions, the crest D and the relief D. The grey dotted line is the lidar smoothed with a 50 m Gaussian, a reference, not a model.",
         f"Split model: minimum {SP.mse_poly[js]:.1f} m² at D = {SP.D[js]:.4f}, {sf.mse_poly:.1f} m² at the field D with K re-fitted ({sf.K_over_K0_poly:.2f} × K₀), "
         f"{SF['runs']['SP_f65_25']['mse_poly']:.1f} m² at the field values. AD model: minimum {AP.mse_poly[ja]:.1f} m² at D = {AP.D[ja]:.4f}, {af.mse_poly:.1f} m² at the field D with K re-fitted "
         f"({af.K_over_K0_poly:.2f} × K₀), {AF['runs']['AD_f65_25']['mse_poly']:.1f} m² at the field values. Smoothed-lidar reference {base['rows']['smooth50']['mse']:.1f} m².")


def fig3() -> None:
    SP, AP, _AK0, _SF, _AF, fv = profiles()
    fig, ax = plt.subplots(figsize=(10.5, 6))
    ax.axhspan(K_BAND[0], K_BAND[1], color="0.88", zorder=0)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.plot(SP.D, SP.K_over_K0_poly, color=SPLIT_C, lw=2, label="Split model, M&D area × slope² rule")
    ax.plot(AP.D, AP.K_over_K0_poly, color=AD_C, lw=2, label="AD model")
    vlines(ax, fv)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("D (m²/yr; log axis)")
    ax.set_ylabel("K needed at that D ÷ measured K₀ (log axis)")
    ax.set_title("What K does each model need at each D? (grey band: within a factor of 2 of the measured K₀)")
    ax.legend(loc="upper left", framealpha=0.95)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    inb = lambda df: df.D[(df.K_over_K0_poly >= K_BAND[0]) & (df.K_over_K0_poly <= K_BAND[1])]  # noqa: E731
    sb, ab = inb(SP), inb(AP)
    sf, af = SP[np.isclose(SP.D, fv["D_field"])].iloc[0], AP[np.isclose(AP.D, fv["D_field"])].iloc[0]
    save(fig, "fig3_K_vs_D.png",
         "For each D on the x axis, the K that minimises each model's misfit, divided by the K measured from the channel profiles (K₀ = U / k_s); both axes logarithmic. "
         "The grey band is a factor of 2 either way; the vertical lines are as in figure 2.",
         f"Split model: K within the band for D from {sb.min():.4f} to {sb.max():.4f} m²/yr" + (" (every D of the profile)" if sb.size == SP.shape[0] else "") +
         f"; {sf.K_over_K0_poly:.2f} × K₀ at the field D. AD model: " + (f"K within the band for D from {ab.min():.4f} to {ab.max():.4f} m²/yr" if ab.size else "K never within the band") +
         f"; {af.K_over_K0_poly:.2f} × K₀ at the field D, {AP.K_over_K0_poly[int(np.argmin(AP.mse_poly.to_numpy()))]:.2f} × at its own best D.")


# ----------------------------------------------------------------------------- figure 4

def fig4(dom: dict[str, Any], MEAS: dict[str, Any]) -> None:
    S = load_a23_surfaces(dom)
    S.update(load_field_surfaces())
    panels = [k for k in ("obs", "PF_C", "AD", "SP_f65_25", "AD_f65_25") if k in S]
    cs = crest_sets(dom)
    valid = dom["domain"] & dom["poly"] & np.isfinite(dom["Z"])
    r0, c0, side = best_window(cs["in_poly"], valid, WINDOW_M)
    sl = (slice(r0, r0 + side), slice(c0, c0 + side))
    cm = cs["in_poly"][sl]
    crr, ccc = np.nonzero(cm)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 5.2))
    reliefs = {}
    for ax, k in zip(axes, panels, strict=True):
        Z = S[k][sl]
        hs = np.nan_to_num(hillshade(Z, 1.0), nan=1.0)
        ax.imshow(hs, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.plot(ccc, crr, ",", color="#e31a1c", ms=2, zorder=5)
        reliefs[k] = float(np.nanmax(Z) - np.nanmin(Z))
        ax.set_title(PLAIN25[k].replace(", field values", ",\nfield values").replace(" rule, fitted", " rule,\nfitted"), fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        x0, y0 = side * 0.05, side * 0.94
        ax.plot([x0, x0 + 100], [y0, y0], color="k", lw=3, solid_capstyle="butt")
        ax.plot([x0, x0 + 100], [y0, y0], color="w", lw=1, solid_capstyle="butt")
        ax.text(x0 + 50, y0 - side * 0.02, "100 m", ha="center", va="bottom", fontsize=7.5, bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1})
    xa, ya = side * 0.93, side * 0.2
    axes[0].annotate("", xy=(xa, ya - side * 0.1), xytext=(xa, ya), arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.5})
    axes[0].text(xa, ya - side * 0.11, "N", ha="center", va="bottom", fontsize=9, fontweight="bold", bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1})
    fig.suptitle("What do the crests look like? One 300 m × 300 m window, 1 m hillshades lit from the north-west, the lidar's crest pixels in red", fontsize=11)
    fig.legend(handles=[Line2D([], [], marker="s", color="#e31a1c", ls="none", ms=5, label="crest pixels of the real landscape (Addendum 23 set)")], loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    per = MEAS["per_surface"]
    x_m, y_m = dom["x0"] + c0, dom["y1"] - r0
    save(fig, "fig4_crest_hillshades.png",
         f"Five hillshades of the same 300 m × 300 m window (upper-left corner x = {x_m:.0f}, y = {y_m:.0f}, EPSG:6339; the window inside the study area with the most crest pixels), same lighting "
         "(azimuth 315°, altitude 45°, no vertical exaggeration), red dots the lidar's crest pixels. Sharper crests show as narrower bright-to-dark transitions along the ridges; "
         "smoother crests as broad, soft ridges. Scale bar 100 m; north up.",
         "Relief inside the window: " + "; ".join(f"{PLAIN25[k]} {reliefs[k]:.0f} m" for k in panels) + ". Crest curvature at the lidar's crest pixels over the whole study area (11 m quadratic): " +
         "; ".join(f"{PLAIN25[k]} {per[k]['curv_a']['median']:.4f} m⁻¹ ({per[k]['ratio_a']:.2f} × the lidar)" for k in panels if k in per) + f". {crr.size} crest pixels in the window.")


# ----------------------------------------------------------------------------- figure 5 (added)

def fig5(MEAS: dict[str, Any]) -> None:
    per = MEAS["per_surface"]
    fv = MEAS["fixed"]
    fig, ax = plt.subplots(figsize=(10, 6))
    edges = np.array(per["obs"]["relation"]["bin_edges"])
    mid = 0.5 * (edges[:-1] + edges[1:])

    def series(k):
        rel = per[k]["relation"]
        med = np.array([np.nan if v is None else v for v in rel["median"]])
        p16 = np.array([np.nan if v is None else v for v in rel["p16"]])
        p84 = np.array([np.nan if v is None else v for v in rel["p84"]])
        return med, p16, p84, np.array(rel["n"])

    med, p16, p84, n = series("obs")
    ok = np.isfinite(med)
    ax.fill_between(mid[ok], p16[ok], p84[ok], color="0.85", zorder=1, label="real landscape, 16–84 % of cells in the bin")
    ax.plot(mid[ok], med[ok], color="k", lw=2.5, marker="o", ms=4, label="real landscape (lidar), median per bin", zorder=5)
    styles = {"PF_C": (SPLIT_C, "-", "Split model, M&D area × slope² rule, fitted"), "AD": (AD_C, "-", "AD model, fitted"),
              "SP_f65_25": (SPLIT_C, "--", "Split model, field values (U = 65, D = 0.0025)"), "SP_f35_25": (SPLIT_C, "-.", "Split model, field values (U = 35, D = 0.0025)")}
    for k, (col, ls, lab) in styles.items():
        if k in per:
            m_, _p1, _p8, _n = series(k)
            o = np.isfinite(m_)
            ax.plot(mid[o], m_[o], color=col, ls=ls, lw=1.5, label=lab, zorder=4)
    for val, lab, col in ((U_PRIMARY / fv["D_field"], "U/D for the field D at U = 65 m/Myr (0.026)", "#e31a1c"), (U_SENS / fv["D_field"], "U/D for the field D at U = 35 m/Myr (0.014)", "#fb6a4a"),
                          (U_PRIMARY / fv["D_relief"], "U/D for the relief D at U = 65 m/Myr (0.0032)", "0.4")):
        ax.axhline(val, color=col, lw=1, ls=":", zorder=2, label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-0.02, 0.07)
    ax.set_xlabel("gradient of the σ = 2 m smoothed surface (dimensionless), bins of 0.05")
    ax.set_ylabel("curvature, 11 m quadratic, positive = convex (m⁻¹)")
    ax.set_title("Do the real hillslopes have the constant curvature a linear diffusion model needs? (hillslope cells inside the study area)")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    rel = per["obs"]["relation"]
    lo_b = [f"{mid[i]:.3f}: {med[i]:+.4f} (n {n[i]:,})" for i in range(mid.size) if ok[i]]
    save(fig, "fig5_curvature_vs_gradient.png",
         "On the hillslope cells of the real landscape (lidar drainage area below 1,000 m², more than 10 m from a crest), the median 11 m curvature in each 0.05-wide bin of gradient (black, "
         "with the 16–84 % band); bins with fewer than 50 cells are not drawn. A steady linear diffusion model has the same curvature U/D on every hillslope cell whatever its gradient, so its "
         "line is flat: the fitted and the split field-value model surfaces are drawn for comparison (the AD field-value surface, with curvatures up to 64 m⁻¹, is left out), and the dotted "
         "horizontal lines mark U/D for the field D at both U values and for the relief D. "
         "Curvature falling towards zero as the gradient rises is the signature of transport that increases faster than linearly with slope.",
         f"Real landscape: overall median curvature {rel['overall_median_curvature']:+.4f} m⁻¹ at a median gradient of {rel['overall_median_gradient']:.3f}; per bin (gradient: curvature): " + "; ".join(lo_b) + ".")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, default=0)
    a = p.parse_args()
    t0 = time.time()
    dom = load_domain()
    MEAS = measures()
    todo = [a.only] if a.only else [1, 2, 3, 4, 5]
    if 1 in todo:
        fig1(MEAS)
    if 2 in todo:
        fig2(MEAS)
    if 3 in todo:
        fig3()
    if 4 in todo:
        fig4(dom, MEAS)
    if 5 in todo:
        fig5(MEAS)
    cap_p = out_path("post", "captions.json")
    old = load_json(cap_p) if os.path.exists(cap_p) and a.only else {}
    dump(old | CAPTIONS, cap_p)
    print(f"figures {todo} done [{time.time() - t0:.0f} s]", flush=True)


_ = Patch

if __name__ == "__main__":
    main()
