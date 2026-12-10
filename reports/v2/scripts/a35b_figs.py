#!/usr/bin/env python3
"""Paste a35-2 (10 December): a check of the AD heads against the domain edge, and two redrawn figures. Stored results of
a35_compute.py only; no routing, no solve; under 2 min on 2 CPUs.

1. edge    For the AD surface's heads and the real landscape's heads inside the study area (the a35 heads, unchanged): how many
           lie within 25, 50 and 100 m of the domain edge. Distance: straight-line, from the head's 1 m cell centre to the centre
           of the nearest cell that is not in the domain (the edge of the box counts as outside). Context row: the same share
           for every cell of the study area. Writes <A35 run>/a35b/edge.json and edge.md.
2. george  fig_B1_heads_map_george.png: one map on the lidar's hillshade with the study-area outline; mapped heads as solid black
           circles, AD heads as small red triangles, nonlinear split heads as green squares; no networks.
3. density fig_A1_slope_area_density.png: Figure A1 with the real landscape drawn as filled density contours of every cell
           (the 2D histogram of a35_compute, 0.1 decade of area by 0.05 decade of slope) in place of the points and band; the three
           model lines kept; no head-rule line. For drawing only: the area bins that hold no whole number of 1 m2 cells (between
           1 and 2, 2 and 3, 3 and 4 m2) are filled across from their neighbours, and log10(count + 1) is smoothed over 0.8 bin. Contour levels from 3 cells per bin.
The earlier a35 figures are not written.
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
from a35_common import COL, FIG_DIR, MARGIN_M, ORDER, SCALE_BAR_M, SHORT, out_path  # noqa: E402
from a35_figs import split_runs, xy  # noqa: E402
from a23_common import dump, json_ready, load_json, slurm_record  # noqa: E402

FIG_G, FIG_D = "fig_B1_heads_map_george.png", "fig_A1_slope_area_density.png"
EDGE_M = (25.0, 50.0, 100.0)
SMOOTH_BINS = 0.8
LEVELS = (3, 10, 30, 100, 300, 1000, 3000, 10000, 30000)      # cells per bin


def save(fig, name: str, what: str, y: float, dpi: int = 200) -> None:
    assert name in (FIG_G, FIG_D)
    fig.text(0.01, y, f"What it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def edge(dom: dict[str, Any], Z: Any) -> dict[str, Any]:
    from scipy.ndimage import distance_transform_edt
    ny, nx = dom["shape"]
    d = distance_transform_edt(np.pad(dom["domain"], 1, constant_values=False))[1:-1, 1:-1]
    poly = dom["poly"] & dom["domain"]
    rows: dict[str, Any] = {}
    for k in ("AD", "LID"):
        h = Z[f"{k}_heads"]
        dh = d.ravel()[h]
        rows[k] = {"name": SHORT[k], "n": int(h.size), "median_m": float(np.median(dh)), "within": {f"{x:g}": int(np.sum(dh <= x)) for x in EDGE_M}}
    dp = d[poly]
    rows["cells"] = {"name": "Every cell of the study area (context)", "n": int(dp.size), "median_m": float(np.median(dp)), "within": {f"{x:g}": int(np.sum(dp <= x)) for x in EDGE_M}}
    md = ["| set | number | within 25 m of the domain edge | within 50 m | within 100 m | median distance to the edge (m) |", "|---|---|---|---|---|---|"]
    for k in ("AD", "LID", "cells"):
        r = rows[k]
        md.append(f"| {r['name']}{' heads' if k != 'cells' else ''} | {r['n']:,} | " + " | ".join(f"{r['within'][f'{x:g}']:,} ({r['within'][f'{x:g}'] / r['n']:.2f})" for x in EDGE_M) + f" | {r['median_m']:.0f} |")
    open(out_path("a35b", "edge.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    dump(json_ready({"rows": rows, "distance": "straight-line, cell centre to the centre of the nearest cell outside the domain"}), out_path("a35b", "edge.json"))
    return rows


def figure_george(dom: dict[str, Any], hd: dict[str, Any], Z: Any) -> str:
    from a24_common import hillshade
    from a24_common import out_path as a24_out
    ny, nx = dom["shape"]
    rr, cc = np.nonzero(dom["poly"] & dom["domain"])
    m = int(MARGIN_M)
    r0, r1, c0, c1 = max(rr.min() - m, 0), min(rr.max() + 1 + m, ny), max(cc.min() - m, 0), min(cc.max() + 1 + m, nx)
    hs = hillshade(dom["Z"], 1.0)[r0:r1, c0:c1]
    pxy = np.array(load_json(a24_out("georef", "georef.json"))["polygon_vertices_xy"])
    pr, pc = dom["y1"] - pxy[:, 1], pxy[:, 0] - dom["x0"]
    h, w = r1 - r0, c1 - c0
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12})
    fw = 9.0
    fig, ax = plt.subplots(figsize=(fw, fw * h / w + 1.2))
    ax.imshow(hs, cmap="gray", vmin=0.0, vmax=1.0, extent=(c0, c1, r1, r0), interpolation="bilinear", alpha=0.7, zorder=0)
    ax.plot(np.append(pc, pc[0]), np.append(pr, pr[0]), color="k", lw=1.1, ls=(0, (5, 3)), zorder=3)

    def rc(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return cells % nx + 0.5, cells // nx + 0.5
    x, y = rc(Z["AD_heads"])
    ax.scatter(x, y, marker="^", s=16, color="#d7191c", edgecolors="w", linewidths=0.3, zorder=5)
    x, y = rc(Z["NL71_heads"])
    ax.scatter(x, y, marker="s", s=34, color="#1a9641", edgecolors="k", linewidths=0.5, zorder=6)
    x, y = rc(Z["mapped"])
    ax.scatter(x, y, marker="o", s=30, color="k", edgecolors="w", linewidths=0.5, zorder=7)
    ax.set_xlim(c0, c1)
    ax.set_ylim(r1, r0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    bx, by = c0 + 0.04 * w, r1 - 0.05 * h
    ax.plot([bx, bx + SCALE_BAR_M], [by, by], color="k", lw=3, solid_capstyle="butt", zorder=9)
    ax.text(bx + SCALE_BAR_M / 2, by - 0.015 * h, f"{SCALE_BAR_M:.0f} m", ha="center", va="bottom", fontsize=9, zorder=9)
    ax.annotate("N", xy=(c1 - 0.05 * w, r0 + 0.04 * h), xytext=(c1 - 0.05 * w, r0 + 0.17 * h), ha="center", va="center", fontsize=10, fontweight="bold", zorder=9, arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.6})
    from matplotlib.lines import Line2D
    S = hd["surfaces"]
    handles = [Line2D([], [], marker="o", ls="none", ms=6.5, mfc="k", mec="w", mew=0.5, label=f"mapped heads ({hd['n_mapped']})"),
               Line2D([], [], marker="^", ls="none", ms=5.5, mfc="#d7191c", mec="w", mew=0.3, label=f"AD model heads ({S['AD']['n_heads']})"),
               Line2D([], [], marker="s", ls="none", ms=6.5, mfc="#1a9641", mec="k", mew=0.5, label=f"nonlinear split model heads ({S['NL71']['n_heads']})"),
               Line2D([], [], color="k", lw=1.1, ls=(0, (5, 3)), label="study area")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.02))
    ax.set_title("Where do the AD model and the nonlinear split model put their channel heads,\nagainst the mapped heads?", pad=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    a, n = S["AD"]["rates"]["50"], S["NL71"]["rates"]["50"]
    what = (f"The {hd['n_mapped']} mapped heads, the AD model's {S['AD']['n_heads']} heads and the nonlinear split model's {S['NL71']['n_heads']} heads inside the study area. Within 50 m along the flow paths the AD "
            f"model hits {a['mapped_hit']} mapped heads with {a['heads_within']} of its heads near one; the nonlinear split model hits {n['mapped_hit']} with {n['heads_within']} of its heads near one.")
    save(fig, FIG_G, what, 0.0, dpi=220)
    return what


def figure_density(sa: dict[str, Any], H: Any) -> str:
    from matplotlib.colors import BoundaryNorm
    from scipy.ndimage import gaussian_filter
    ver = sa["used"]
    u = sa["versions"][ver]
    per = u["per_surface"]
    ea, es = H["edges_log10_area"], H["edges_log10_slope"]
    Hk = H[f"{ver}_LID"].astype(float)
    n_all = int(Hk.sum())
    # for drawing only: the area columns that can hold no whole number of 1 m2 cells are filled across from their neighbours
    amax_bin = int(np.flatnonzero(Hk.sum(axis=1) > 0).max())
    empty = [i for i in range(amax_bin) if Hk[i].sum() == 0]
    assert all(10 ** ea[i + 1] <= 4.0 + 1e-9 for i in empty), empty
    for i in empty:
        lo = max(j for j in range(i) if j not in empty)
        hi = min(j for j in range(i + 1, amax_bin + 1) if j not in empty)
        t = (i - lo) / (hi - lo)
        Hk[i] = (1 - t) * Hk[lo] + t * Hk[hi]
    G = 10 ** gaussian_filter(np.log10(Hk + 1.0), SMOOTH_BINS, mode="nearest") - 1.0
    xa, xs = 10 ** (0.5 * (ea[:-1] + ea[1:])), 10 ** (0.5 * (es[:-1] + es[1:]))
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 9.5})
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    cmap = plt.get_cmap("Greys")
    norm = BoundaryNorm(LEVELS, cmap.N * 0.8, extend="max")
    cf = ax.contourf(xa, xs, G.T, levels=LEVELS, cmap=cmap, norm=norm, extend="max", zorder=1)
    for k in ORDER[1:]:
        first = True
        for run in split_runs(per[k]["bins"]):
            ra, rm, _l, _h = xy(run)
            ax.plot(ra, rm, color=COL[k], lw=2.0, marker="o" if len(run) == 1 else None, ms=3, zorder=4, label=SHORT[k] if first else None)
            first = False
    amax = max(per[k]["area_max_m2"] for k in ORDER)
    ymax = max(b["median"] for k in ORDER for b in per[k]["bins"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, amax * 1.5)
    ax.set_ylim(4e-3, ymax * 1.6)
    ax.set_xlabel("drainage area (m²)")
    ax.set_ylabel("slope (m/m)")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(loc="lower left", frameon=False, title="median slope of each model")
    cb = fig.colorbar(cf, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label("real landscape: cells per bin")
    ax.set_title("Does each model's slope–area relation look like the real landscape's,\nfrom the hillslopes to the trunk valleys?", pad=10)
    t = u["table"]
    surf = "the 1 m surfaces" if ver == "1m" else "the surfaces smoothed at 2 m"
    what = (f"The grey contours are the density of the real landscape's {n_all:,} study-area cells in slope and drainage area; the lines are each model's median slope in bins of area, all on {surf}. "
            f"Below 10⁴ m² the nonlinear split model's medians differ from the real landscape's by a median factor of {10 ** t['NL71']['below']['median_abs_dlog10']:.2f}, the linear split model's by "
            f"{10 ** t['LS71']['below']['median_abs_dlog10']:.2f} and the AD model's by {10 ** t['AD']['below']['median_abs_dlog10']:.1f}.")
    fig.tight_layout()
    save(fig, FIG_D, what, -0.005)
    return what


def main() -> None:
    from a24_common import load_box
    slurm_record(os.path.dirname(out_path("a35b", "x")))
    print("ESTIMATE a35b_figs: one distance transform on the 5.4 million cell box and two figures: about 1 min on 2 CPUs.", flush=True)
    dom = load_box()
    sa = load_json(out_path("sa", "sa.json"))
    hd = load_json(out_path("heads", "heads.json"))
    Z = np.load(out_path("heads", "heads.npz"))
    assert (Z["AD_heads"].size, Z["LID_heads"].size, Z["NL71_heads"].size, Z["mapped"].size) == (320, 98, 45, 67)
    edge(dom, Z)
    caps = {FIG_G: figure_george(dom, hd, Z), FIG_D: figure_density(sa, np.load(out_path("sa", "hist.npz")))}
    dump(caps, out_path("a35b", "captions.json"))
    for k, v in caps.items():
        print(k, "|", v, flush=True)


if __name__ == "__main__":
    main()
