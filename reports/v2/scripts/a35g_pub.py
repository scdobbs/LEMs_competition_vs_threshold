#!/usr/bin/env python3
"""Paste a35-8 (10 December): publication versions of the two paper figures. Stored results only; layout and style only; no number
is recomputed except the count of bins the 200-cell rule drops. 2 CPUs.

(A) slope against area, no heads: the lidar's cells as grey density (a35b_figs.figure_density's histogram, smoothed the same way,
    four levels), the lidar's median and the three models' medians from <A35 run>/sa/sa.json (2 m version). A bin is drawn only
    where it holds at least 200 cells; the bin at 1 m2 is not drawn; a line runs straight across a dropped bin.
(B) the field heads: the density of Montgomery and Dietrich's 63 Table 1 heads (kernel estimate as a35e_heads_final, levels
    enclosing 50, 75 and 95 %) and the medians of the rule-made heads from <A35 run>/a35e/final.json (Table 6, unsnapped).
Writes reports/v2/figures/a35/fig_pub_A_slope_area.png, fig_pub_B_field_heads.png, fig_pub_AB.png (600 dpi) and, in
<A35 run>/pub/, the vector PDFs (not committed: the repository carries no PDFs), grayscale previews and pub.json.
"""
from __future__ import annotations

import os
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
from a35_common import FIG_DIR, ORDER, out_path  # noqa: E402
from a35b_figs import SMOOTH_BINS  # noqa: E402
from a23_common import dump, json_ready, load_json, slurm_record  # noqa: E402

MIN_CELLS_PUB = 200
A_LEVELS = (3, 30, 300, 3000)
A_GREYS = ("0.95", "0.89", "0.82", "0.74")
B_FRACS = (0.95, 0.75, 0.50)
B_GREYS = ("0.90", "0.80", "0.68")
CHANNEL_A = 1.0e4
WITH = "--with-hergarten" in sys.argv      # paste a35-11: adds Hergarten's fix with nonlinear creep (a35j_hergarten.py); new file names
SUF = "_with_hergarten" if WITH else ""
A_C = 5000.0
HEADS = (("LID", "LID", False), ("NL71", "NL71", False), ("LS71", "LS71", False), ("AD", "AD", False), ("ADP", "AD", True))


def kept_bins(bins: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cand = [b for b in bins if b["bin"] > 0]
    keep = [b for b in cand if b["n"] >= MIN_CELLS_PUB]
    drop = [b for b in cand if b["n"] < MIN_CELLS_PUB]
    return keep, {"n_stored": len(bins), "n_drawn": len(keep), "n_dropped": len(drop), "n_dropped_above_1e5": sum(b["area_mid_m2"] > 1e5 for b in drop),
                  "dropped": [[b["area_mid_m2"], b["n"]] for b in drop], "bin_at_1_m2_not_drawn": bool(any(b["bin"] == 0 for b in bins))}


def panel_a(ax: Any, info: dict[str, Any]) -> None:
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from scipy.ndimage import gaussian_filter
    sa = load_json(out_path("sa", "sa.json"))
    H = np.load(out_path("sa", "hist.npz"))
    ver = sa["used"]
    per = sa["versions"][ver]["per_surface"]
    ea, es = H["edges_log10_area"], H["edges_log10_slope"]
    Hk = H[f"{ver}_LID"].astype(float)
    amax_bin = int(np.flatnonzero(Hk.sum(axis=1) > 0).max())
    empty = [i for i in range(amax_bin) if Hk[i].sum() == 0]
    for i in empty:                                  # as a35b_figs.figure_density: drawing only
        lo = max(j for j in range(i) if j not in empty)
        hi = min(j for j in range(i + 1, amax_bin + 1) if j not in empty)
        t = (i - lo) / (hi - lo)
        Hk[i] = (1 - t) * Hk[lo] + t * Hk[hi]
    G = 10 ** gaussian_filter(np.log10(Hk + 1.0), SMOOTH_BINS, mode="nearest") - 1.0
    xa, xs = 10 ** (0.5 * (ea[:-1] + ea[1:])), 10 ** (0.5 * (es[:-1] + es[1:]))
    cmap = ListedColormap(list(A_GREYS[:-1]))
    cmap.set_over(A_GREYS[-1])
    ax.contourf(xa, xs, G.T, levels=A_LEVELS, cmap=cmap, norm=BoundaryNorm(A_LEVELS, cmap.N), extend="max", zorder=1)
    kept: dict[str, list[dict[str, Any]]] = {}
    info["bins"] = {}
    for k in ORDER:
        kept[k], info["bins"][k] = kept_bins(per[k]["bins"])
    for k in ("AD", "LS71", "NL71", "LID"):
        ax.plot([b["area_mid_m2"] for b in kept[k]], [b["median"] for b in kept[k]], color=ps.COLOR[k], lw=ps.LW_DATA, zorder=6 if k == "LID" else 5, solid_joinstyle="round")
    if WITH:
        hn = load_json(out_path("hergarten", "hn.json"))["sa"]
        assert hn["used"] == ver
        kept["HN"], info["bins"]["HN"] = kept_bins(hn["versions"][ver]["per_surface"]["bins"])
        info["hn_table"] = hn["versions"][ver]["table"]
        ax.plot([b["area_mid_m2"] for b in kept["HN"]], [b["median"] for b in kept["HN"]], color=ps.COLOR["HN"], lw=ps.LW_DATA, zorder=5, solid_joinstyle="round")
        ax.text(*HN_LABEL_A[:2], "Hergarten's fix,\nnonlinear creep", color=ps.COLOR["HN"], ha=HN_LABEL_A[2], va=HN_LABEL_A[3], fontsize=ps.PT_LABEL, linespacing=1.05, zorder=9)
        xl = HN_LEADER_A[0]
        yl = float(np.interp(np.log10(xl), [np.log10(b["area_mid_m2"]) for b in kept["HN"]], [b["median"] for b in kept["HN"]]))
        ax.plot([xl, xl], [HN_LEADER_A[1], 1.04 * yl], color=ps.COLOR["HN"], lw=0.5, zorder=7, solid_capstyle="butt")
    x_hi = max(10 ** ((b["bin"] + 1) * 0.1) for k in kept for b in kept[k])
    y_top = 1.25 * max(b["median"] for b in kept["AD"])
    ps.log_axes(ax)
    ax.set_xlim(2.0, x_hi)
    ax.set_ylim(1.0e-2, y_top)
    ax.set_xlabel(r"Drainage area, $\mathit{A}$ (m$^{2}$)")
    ax.set_ylabel(r"Slope, $\mathit{S}$ (m m$^{-1}$)")
    # direct labels (positions set after looking at the render)
    ax.text(2.6, 1.72, "AD", color=ps.COLOR["AD"], ha="left", va="bottom", fontsize=ps.PT_LABEL, zorder=9)
    ax.text(2.6, 0.62, "Linear split", color=ps.COLOR["LS71"], ha="left", va="bottom", fontsize=ps.PT_LABEL, zorder=9)
    ax.text(2.6, 0.205, "Nonlinear split", color=ps.COLOR["NL71"], ha="left", va="top", fontsize=ps.PT_LABEL, zorder=9)
    ax.text(3.0e4, 0.40, "Lidar median", color="k", ha="left", va="bottom", fontsize=ps.PT_LABEL, zorder=9)
    yb = 1.05
    ax.plot([CHANNEL_A, CHANNEL_A, x_hi, x_hi], [yb / 1.12, yb, yb, yb / 1.12], color="0.25", lw=0.5, zorder=7, solid_capstyle="butt", clip_on=False)
    ax.text(np.sqrt(CHANNEL_A * x_hi), yb * 1.1, "channels: $\\mathit{K}$ from\nlidar profiles", color="0.25", ha="center", va="bottom", fontsize=ps.PT_LABEL, linespacing=1.05, zorder=9)
    info["a_limits"] = {"x": [2.0, x_hi], "y": [1.0e-2, y_top]}
    info["a_levels_cells_per_bin"] = list(A_LEVELS)
    info["a_max_cells_per_bin_smoothed"] = float(G.max())


def panel_b(ax: Any, info: dict[str, Any]) -> None:
    from a27_common import table1
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.stats import gaussian_kde
    rec = load_json(out_path("a35e", "final.json"))["sets"]
    t1 = table1()
    gx, gy = np.linspace(np.log10(0.05), np.log10(10.0), 320), np.linspace(np.log10(100.0), np.log10(3.0e5), 320)
    kde = gaussian_kde(np.vstack([np.log10(t1["tan"]), np.log10(t1["A"])]))
    X, Y = np.meshgrid(gx, gy)
    D = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    v = np.sort(D.ravel())[::-1]
    cum = np.cumsum(v) / v.sum()
    lev = [float(v[np.searchsorted(cum, f)]) for f in B_FRACS] + [float(v[0]) * 1.001]
    ax.contourf(10 ** X, 10 ** Y, D, levels=lev, colors=list(B_GREYS), zorder=1)
    ax.plot(t1["tan"], t1["A"], ls="none", marker="o", ms=2.0, mfc="0.25", mec="none", zorder=3)
    for code, base, is_open in HEADS:
        r = rec[code]
        ps.whisker_marker(ax, tuple(r["slope_q"]), tuple(r["area_q"]), base, is_open=is_open, color=ps.COLOR["LID_heads"] if code == "LID" else None, z=7 if code == "LID" else 8)
    if WITH:
        r = load_json(out_path("hergarten", "hn.json"))["reading"]
        ax.axhline(A_C, color=ps.COLOR["HN"], lw=0.5, ls=(0, (4, 2.5)), zorder=2)
        ax.text(*HN_LABEL_AC[:2], "Hergarten's $\\mathit{A}_{c}$", color=ps.COLOR["HN"], ha=HN_LABEL_AC[2], va=HN_LABEL_AC[3], fontsize=ps.PT_LABEL, zorder=9)
        ps.whisker_marker(ax, tuple(r["slope_q"]), tuple(r["area_q"]), "HN", ms=5.6, z=8)
        ax.text(*HN_LABEL_B[:2], "Hergarten's fix,\nnonlinear creep", color=ps.COLOR["HN"], ha=HN_LABEL_B[2], va=HN_LABEL_B[3], fontsize=ps.PT_LABEL, linespacing=1.05, zorder=9)
        info["hn_reading"] = r
    ps.log_axes(ax, plain_x=(0.2, 0.5, 1.0, 2.0, 5.0))
    ax.set_xlim(0.13, 5.0)
    ax.set_ylim(200.0, 6.0e4)
    ax.set_xlabel(r"Slope, $\mathit{S}$ (m m$^{-1}$)")
    ax.set_ylabel(r"Drainage area, $\mathit{A}$ (m$^{2}$)")
    f = ps.PT_LABEL
    ax.text(0.30, 7400.0, "Nonlinear split", color=ps.COLOR["NL71"], ha="right", va="center", fontsize=f, zorder=9)
    ax.text(0.33, 3700.0, "Real landscape", color=ps.COLOR["LID_heads"], ha="right", va="center", fontsize=f, zorder=9)
    ax.text(0.97, 900.0, "Linear split", color=ps.COLOR["LS71"], ha="right", va="top", fontsize=f, zorder=9)
    ax.text(1.42, 430.0, r"AD, $\mathit{A}\,\mathit{S}^{2}$ rule", color=ps.COLOR["AD"], ha="left", va="center", fontsize=f, zorder=9)
    ax.text(2.03, 2250.0, "AD, Péclet rule", color=ps.COLOR["AD"], ha="center", va="bottom", fontsize=f, zorder=9)
    hs = [Line2D([], [], ls="none", marker="o", ms=2.0, mfc="0.25", mec="none")] + [Patch(facecolor=c, edgecolor="none") for c in B_GREYS[::-1]]
    leg = ax.legend(hs, [f"field head ({t1['A'].size})", "50 % of field heads", "75 %", "95 %"], loc="upper right", frameon=False, fontsize=ps.PT_TICK, handlelength=1.2, handleheight=0.8, labelspacing=0.3,
                    borderpad=0.1, borderaxespad=0.2, handletextpad=0.5)
    leg.set_zorder(9)
    info["b_limits"] = {"x": [0.13, 5.0], "y": [200.0, 6.0e4]}
    info["b_fractions_enclosed"] = list(B_FRACS)


# label positions of the added surface (set after looking at the render): x, y, ha, va
HN_LABEL_A = (1.25e4, 0.56, "left", "bottom")
HN_LEADER_A = (1.7e4, 0.545)                 # a thin leader from the label down to the line: x, upper y
HN_LABEL_AC = (4.6, 5300.0, "right", "bottom")
HN_LABEL_B = (1.0, 7900.0, "left", "bottom")


def main() -> None:
    slurm_record(os.path.dirname(out_path("pub", "x")))
    print("ESTIMATE a35g_pub: three small figures from stored arrays, each saved as PDF, 600 dpi PNG and a grayscale preview: about 1 min on 2 CPUs.", flush=True)
    font = ps.apply()
    info: dict[str, Any] = {"font": font, "sizes_cm": {"one_column": 8.7, "two_column": 17.8}, "min_cells": MIN_CELLS_PUB,
                            "luminance": {k: ps.luminance(c) for k, c in ps.COLOR.items()}}
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    h1 = 7.4 * ps.CM
    files = {}
    fig, ax = plt.subplots(figsize=(ps.W1, h1))
    panel_a(ax, info)
    fig.subplots_adjust(left=0.155, right=0.975, bottom=0.14, top=0.97)
    files["A"] = ps.save(fig, FIG_DIR, pdf_dir, "fig_pub_A_slope_area" + SUF)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(ps.W1, h1))
    panel_b(ax, {})
    fig.subplots_adjust(left=0.155, right=0.975, bottom=0.14, top=0.97)
    files["B"] = ps.save(fig, FIG_DIR, pdf_dir, "fig_pub_B_field_heads" + SUF)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(ps.W2, 7.6 * ps.CM))
    panel_a(axes[0], {})
    panel_b(axes[1], info)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.135, top=0.93, wspace=0.26)
    ps.panel_letter(axes[0], "A", dx=-0.17)
    ps.panel_letter(axes[1], "B", dx=-0.17)
    files["AB"] = ps.save(fig, FIG_DIR, pdf_dir, "fig_pub_AB" + SUF)
    plt.close(fig)
    info["files"] = files
    dump(json_ready(info), out_path("pub", f"pub{SUF}.json"))
    print("font:", font, flush=True)
    for k in info["bins"]:
        print(k, info["bins"][k], flush=True)
    print("limits", info["a_limits"], info["b_limits"], "max smoothed cells per bin", info["a_max_cells_per_bin_smoothed"], "luminance", info["luminance"], flush=True)
    for v in files.values():
        print(v, flush=True)


if __name__ == "__main__":
    main()
