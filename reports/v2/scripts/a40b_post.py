#!/usr/bin/env python3
"""Addendum 40, paste a40-2 (explanation test): the two figures, from a40b_measure.py's record and the stored 1 m surfaces.

  fig3_which_models_have_hollows.png   concave shares (upper hollows, outside) and strength, each model beside its paired lidar
  fig4_what_hollows_look_like.png      the a40-1 Figure 2 window: the 11 m Laplacian of the lidar, the nonlinear split (own network),
                                       the linear split (own network) and plain AD on one shared scale centered on zero
(numbered 3 and 4 so that the a40-1 figure files are not overwritten). PDFs and grayscale previews go to <A40B run>/pub/.
usage: a40b_post.py
"""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a40b_measure import W_CURV, c36, dump, fit_fields, json_ready, outb, rpath  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a40")
VLIM = 0.03                      # 1/m, about 2 x U/D
ORDER = [("NLo", "Nonlinear split,\nown network", "NL71"), ("NLc", "Nonlinear split,\nlidar's network", "NL71"), ("LSo", "Linear split,\nown network", "LS71"), ("LSc", "Linear split,\nlidar's network", "LS71"), ("AD", "AD model", "AD")]


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import a35_pubstyle as ps
    import matplotlib.pyplot as plt
    from a23_common import load_json
    from a28_common import unpack
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(outb("pub", "x"))
    M = load_json(outb("measure.json"))
    rec: dict[str, Any] = {"font": font}

    # ---- Figure 3
    fig = plt.figure(figsize=(ps.W2, 8.2 * ps.CM))
    ax = fig.add_axes([0.075, 0.25, 0.50, 0.60])
    ax2 = fig.add_axes([0.665, 0.25, 0.32, 0.60])
    keys = [(k, lab, ck) for k, lab, ck in ORDER if k in M["pairs"]]
    for i, (k, _lab, ck) in enumerate(keys):
        q = M["pairs"][k]
        c = ps.COLOR[ck]
        mk = ps.MARKER[ck]
        mo, li = q["model"]["all"], q["lidar"]["all"]
        ax.plot([i - 0.16, i - 0.16], [mo["concave"]["hill_out"], mo["concave"]["UL"]], color=c, lw=ps.LW_WHISKER, zorder=3)
        ax.plot([i + 0.16, i + 0.16], [li["concave"]["hill_out"], li["concave"]["UL"]], color="0.0", lw=ps.LW_WHISKER, zorder=3)
        ax.plot([i - 0.16], [mo["concave"]["UL"]], ls="none", marker=mk, ms=5.5, mfc=c, mec=c, zorder=5)
        ax.plot([i - 0.16], [mo["concave"]["hill_out"]], ls="none", marker=mk, ms=5.5, mfc="w", mec=c, mew=0.9, zorder=5)
        ax.plot([i + 0.16], [li["concave"]["UL"]], ls="none", marker="D", ms=4.5, mfc="0.0", mec="0.0", zorder=5)
        ax.plot([i + 0.16], [li["concave"]["hill_out"]], ls="none", marker="D", ms=4.5, mfc="w", mec="0.0", mew=0.9, zorder=5)
        ax2.plot([i - 0.16], [mo["strength"]["over_U_over_D"]], ls="none", marker=mk, ms=5.5, mfc=c, mec=c, zorder=5)
        ax2.plot([i + 0.16], [li["strength"]["over_U_over_D"]], ls="none", marker="D", ms=4.5, mfc="0.0", mec="0.0", zorder=5)
        rec[f"fig3_{k}"] = {"model": [mo["concave"]["UL"], mo["concave"]["hill_out"], mo["strength"]["over_U_over_D"]], "lidar": [li["concave"]["UL"], li["concave"]["hill_out"], li["strength"]["over_U_over_D"]]}
    for a_ in (ax, ax2):
        a_.set_xticks(range(len(keys)))
        a_.set_xticklabels([lab for _k, lab, _c in keys], rotation=40, ha="right", rotation_mode="anchor")
        a_.set_xlim(-0.6, len(keys) - 0.4)
        a_.tick_params(axis="x", length=0)
    ax.set_ylim(-0.03, 0.72)
    ax.set_ylabel("Share of cells that are concave (11 m window)")
    h = [plt.Line2D([], [], ls="none", marker="s", ms=5, mfc="0.45", mec="0.45", label="model, upper hollows"), plt.Line2D([], [], ls="none", marker="s", ms=5, mfc="w", mec="0.45", mew=0.9, label="model, hillslope outside the hollows"),
         plt.Line2D([], [], ls="none", marker="D", ms=4.5, mfc="0.0", mec="0.0", label="lidar on the same cells, upper hollows"), plt.Line2D([], [], ls="none", marker="D", ms=4.5, mfc="w", mec="0.0", mew=0.9, label="lidar on the same cells, outside")]
    ax.legend(handles=h, loc="upper center", ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.0, bbox_to_anchor=(0.5, 1.02))
    ps.panel_letter(ax, "a", dx=-0.13, dy=1.05)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Median Laplacian of concave upper-hollow cells ÷ (U/D)")
    ax2.legend(handles=[plt.Line2D([], [], ls="none", marker="s", ms=5, mfc="0.45", mec="0.45", label="model"), plt.Line2D([], [], ls="none", marker="D", ms=4.5, mfc="0.0", mec="0.0", label="lidar on the same cells")],
               loc="upper center", ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.0, bbox_to_anchor=(0.5, 1.02))
    ps.panel_letter(ax2, "b", dx=-0.2, dy=1.05)
    fig.text(0.075, 0.975, "Which models have hollows like the real ones?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig3"] = ps.save(fig, FIG_DIR, pdf_dir, "fig3_which_models_have_hollows")
    plt.close(fig)

    # ---- Figure 4
    from a25_common import full_window_mask
    w1 = load_json(rpath("A40_RUN", "post", "figs.json"))["fig2_window"]
    r0, c0, w = int(w1["row0"]), int(w1["col0"]), int(w1["size_m"])
    G = c36.load_grid(1)
    dom = G["a23"]
    ny, nx = dom["shape"]
    x0, y1 = dom["x0"], dom["y1"]
    du = lambda *p: rpath("A34C_RUN", "du71", *p)  # noqa: E731
    pad = 60
    sl = (slice(max(r0 - pad, 0), min(r0 + w + pad, ny)), slice(max(c0 - pad, 0), min(c0 + w + pad, nx)))
    inner = (slice(r0 - sl[0].start, r0 - sl[0].start + w), slice(c0 - sl[1].start, c0 - sl[1].start + w))
    panels = [("Real landscape (1 m lidar)", dom["Z"], None), ("Nonlinear split, own network", np.load(du("NL71_it5.npy")).astype(float), unpack(np.load(du("NL71_masks.npz"))["it5"], (ny, nx))),
              ("Linear split, own network", np.load(du("LS71_it20.npy")).astype(float), unpack(np.load(du("LS71_masks.npz"))["it20"], (ny, nx))), ("AD model", np.load(rpath("A36_RUN", "fit", "dx1_plain.npy")).astype(float), None)]
    geo = load_json(rpath("A40_RUN", "measure", "measure.json"))["geometry"]
    fz = np.load(rpath("A28_RUN", "bracket", "field.npz"))
    ext = [x0 + c0, x0 + c0 + w, y1 - r0 - w, y1 - r0]
    fig = plt.figure(figsize=(ps.W2, ps.W2 * 1.09))
    im = None
    for i, (name, Z, net) in enumerate(panels):
        Zw = np.where(dom["domain"][sl], Z[sl], np.nan)
        lap = fit_fields(Zw)["lap"]
        lap[~full_window_mask(Zw, W_CURV)] = np.nan
        lap = lap[inner]
        ax = fig.add_axes([0.01 + 0.495 * (i % 2), 0.53 - 0.455 * (i // 2), 0.485, 0.445])
        ax.set_facecolor("0.8")
        im = ax.imshow(lap, cmap="RdBu", vmin=-VLIM, vmax=VLIM, extent=ext, interpolation="nearest")
        if net is not None:
            rgba = np.zeros((w, w, 4))
            rgba[net[r0:r0 + w, c0:c0 + w]] = (0.0, 0.0, 0.0, 1.0)
            ax.imshow(rgba, extent=ext, interpolation="nearest", zorder=3)
        for g in geo:
            hx, hy = g["head_xy"]
            if not (ext[0] - 80 <= hx <= ext[1] + 80 and ext[2] - 80 <= hy <= ext[3] + 80):
                continue
            ring = fz[f"ring_{g['pick_id']}"]
            ax.plot(ring[:, 0], ring[:, 1], color="0.0", lw=0.6, zorder=4)
            ax.plot([hx], [hy], ls="none", marker="o", ms=3.0, mfc="w", mec="k", mew=0.6, zorder=6)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(ps.LW_AXIS)
        ax.text(0.02, 0.975, "abcd"[i], transform=ax.transAxes, fontsize=ps.PT_PANEL, fontweight="bold", ha="left", va="top", bbox={"fc": "w", "ec": "none", "pad": 1.5, "alpha": 0.9}, zorder=8)
        ax.text(0.075, 0.972, name, transform=ax.transAxes, fontsize=ps.PT_LABEL, ha="left", va="top", bbox={"fc": "w", "ec": "none", "pad": 1.5, "alpha": 0.9}, zorder=8)
        ok = np.isfinite(lap)
        rec[f"fig4_{i}"] = {"name": name, "share_concave": float((lap[ok] > 0).mean()), "share_beyond_scale": float((np.abs(lap[ok]) > VLIM).mean()), "p1_p99": [float(v) for v in np.percentile(lap[ok], [1, 99])]}
        if i == 2:
            xb, yb = ext[0] + 12, ext[2] + 14
            ax.plot([xb, xb + 50], [yb, yb], color="k", lw=1.6, zorder=8, solid_capstyle="butt")
            ax.text(xb + 25, yb + 4, "50 m", fontsize=ps.PT_TICK, ha="center", va="bottom", bbox={"fc": "w", "ec": "none", "pad": 1.0, "alpha": 0.9}, zorder=8)
    cax = fig.add_axes([0.30, 0.035, 0.40, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("Laplacian over an 11 m window (1/m): convex (red), concave (blue)", fontsize=ps.PT_TICK)
    cb.ax.tick_params(labelsize=ps.PT_TICK)
    cb.outline.set_linewidth(ps.LW_AXIS)
    h = [plt.Line2D([], [], color="0.0", lw=0.8, label="traced hollows"), plt.Line2D([], [], ls="none", marker="o", ms=3.5, mfc="w", mec="k", mew=0.6, label="mapped heads"),
         plt.Line2D([], [], ls="none", marker="s", ms=3.5, mfc="k", mec="k", label="the split model's channel cells")]
    fig.legend(handles=h, loc="upper right", bbox_to_anchor=(0.995, 0.999), ncol=3, frameon=False, handletextpad=0.4, columnspacing=1.2)
    fig.text(0.01, 0.992, "What do the hollows look like?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig4"] = ps.save(fig, FIG_DIR, pdf_dir, "fig4_what_hollows_look_like")
    rec["fig4_window"] = w1
    plt.close(fig)
    dump(json_ready(rec), outb("figs.json"))
    print(rec, flush=True)


if __name__ == "__main__":
    main()
