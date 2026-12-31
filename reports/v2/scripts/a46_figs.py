#!/usr/bin/env python3
"""Addendum 46: the three figures, from <run>/fit.json, <run>/heads/ and <run>/networks/.

  fig1_which_threshold_fits_the_topography_best.png   misfit against the start area: main and second misfit, nonlinear and linear
                                                      creep, the best value and its interval, the mapped heads' band, the valley start
  fig2_does_the_answer_depend_on_the_inputs.png       best start area and interval: main case, the 4 m repeat, S1 to S4
  fig3_where_do_the_fitted_channels_begin.png         the study area on the lidar's hillshade: the best network, its starts, the 67 heads
PDF and grayscale previews go to <run>/pub/.
usage: a46_figs.py
main(interim=fit) (called by a46_interim.py) draws the same three figures from a snapshot of the finished solves, before fit.json
exists: file names start with interim_, and no mapped head, head band or valley start is read or drawn.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

import a46_common as c
from a46_common import FIG_DIR, dump, json_ready, load_json, out_path

C_NL, C_LIN, C_HEAD, C_VAL = "#009E73", "#0072B2", "0.45", "#D55E00"
NAME = {"nonlinear": "partitioned, nonlinear creep", "linear": "partitioned, linear creep"}


def main(interim: dict[str, Any] | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import a35_pubstyle as ps
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    pre = "interim_" if interim is not None else ""
    if interim is not None:
        fit, H, hz, ha, va = interim, None, None, None, None
    else:
        fit = load_json(os.path.join(c.run_dir(), "fit.json"))
        H = load_json(out_path("heads", "heads.json"))
        hz = np.load(out_path("heads", "heads.npz"))
        ha, va = H["heads"]["area"], H["valley_start"]["area"]
    rec: dict[str, Any] = {"font": font}
    plain = FuncFormatter(lambda v, _p: f"{v:,.0f}")

    def band(ax: Any, vertical: bool = True, label: bool = True) -> None:
        if ha is None:                                         # interim: the heads have not been read
            return
        f = ax.axvspan if vertical else ax.axhspan
        g = ax.axvline if vertical else ax.axhline
        f(ha["q25"], ha["q75"], color="0.86", lw=0, zorder=0, label="mapped heads, middle half" if label else None)
        g(ha["median"], color=C_HEAD, lw=1.0, zorder=1, label="mapped heads, median" if label else None)
        g(va["median"], color=C_VAL, lw=1.0, ls=(0, (4, 2)), zorder=1, label="valley start, median" if label else None)

    # ---- figure 1
    g = fit["groups"]["v1_dx1_main"]
    fig, axes = plt.subplots(1, 2, figsize=(ps.W2, 7.4 * ps.CM))
    fig.suptitle("Which threshold fits the topography best?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    for ax, nm, lab, letter in zip(axes, ("main", "second"), ("Mean squared elevation difference (m$^2$)", "The same after removing each surface's\n50 m Gaussian mean (m$^2$)"), ("A", "B"), strict=True):
        band(ax)
        key = "mse" if nm == "main" else "mse_second"
        for kind, short, col, mk in (("nonlinear", "nl", C_NL, "s"), ("linear", "lin", C_LIN, "o")):
            rows = [r for r in g["rows"] if short in r]
            x = np.array([r["A_start"] for r in rows])
            y = np.array([r[short][key] for r in rows])
            ax.plot(x, y, color=col, lw=ps.LW_DATA, marker=mk, ms=3.2, mfc=col, mec="w", mew=0.4, label=NAME[kind], zorder=5)
            failed = [r for r in g["rows"] if short == "nl" and r["status"] == "failed"]
            if failed and kind == "nonlinear":
                for k, r in enumerate(failed):
                    ax.axvline(r["A_start"], color=col, lw=0.5, ls=":", zorder=2, label="nonlinear solve failed" if k == 0 else None)
            if kind == "nonlinear":
                for k, r in enumerate(q for q in g["rows"] if q["status"] not in ("done", "failed")):
                    ax.axvline(r["A_start"], color="0.35", lw=0.5, ls=(0, (4, 2)), zorder=2, label="nonlinear solve not finished" if k == 0 else None)
            o = g[kind][nm] if g[kind] else None
            if o:
                yb = float(np.exp(np.interp(np.log(o["best_A_start"]), np.log(x), np.log(y))))
                iv = o.get("interval_A_start")
                if iv:
                    ax.errorbar([o["best_A_start"]], [yb], xerr=[[o["best_A_start"] - iv[0]], [iv[1] - o["best_A_start"]]], ecolor="k", elinewidth=ps.LW_WHISKER, capsize=2.2, capthick=ps.LW_WHISKER, ls="none", zorder=7)
                ax.plot([o["best_A_start"]], [yb], ls="none", marker="D", ms=4.6, mfc="w", mec=col, mew=1.1, zorder=8, label="best value and 95 % interval" if kind == "nonlinear" else None)
        ps.log_axes(ax)
        ax.set_xlabel("Drainage area where the model's channels begin (m$^2$)")
        ax.set_ylabel(lab)
        ps.panel_letter(ax, letter, dx=-0.16)
    hs_, ls_ = axes[0].get_legend_handles_labels()
    if interim is None:
        axes[1].legend(hs_, ls_, loc="upper left", frameon=False, handletextpad=0.5, labelspacing=0.3, fontsize=ps.PT_TICK)
    else:                                                      # no head band: the free corner is the upper left of panel A
        axes[0].legend(hs_, ls_, loc="upper left", frameon=True, framealpha=0.9, edgecolor="none", handletextpad=0.5, labelspacing=0.3, fontsize=ps.PT_TICK)
    fig.tight_layout(rect=(0, 0, 1, 0.96), w_pad=1.6)
    rec["fig1"] = ps.save(fig, FIG_DIR, pdf_dir, pre + "fig1_which_threshold_fits_the_topography_best")
    plt.close(fig)

    # ---- figure 2
    order = [("v1_dx1_main", "Main case, 1 m grid")] + [(f"v1_dx{c.SENS_DX}_{k}", {"main": "Main case, 4 m grid", "S1": "S1: $S_c$ 0.494", "S2": "S2: $S_c$ 0.640", "S3": "S3: $k_s$ 3.95", "S4": "S4: $D$ 0.0025, $S_c$ 0.442"}[k]) for k in c.CASES]
    fig = plt.figure(figsize=(ps.W1 * 1.35, 6.6 * ps.CM))
    fig.suptitle("Does the answer depend on the inputs?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    ax = fig.add_subplot(111)
    band(ax)
    ylab = []
    for i, (grp, lab) in enumerate(order):
        gg = fit["groups"].get(grp)
        y = len(order) - 1 - i
        ylab.append((y, lab))
        if not gg or not gg["nonlinear"]:
            ax.text(ha["median"] if ha else 2e4, y, "not completed", fontsize=ps.PT_TICK, va="center", ha="center")
            continue
        o = gg["nonlinear"]["main"]
        iv = o["interval_A_start"]
        ax.errorbar([o["best_A_start"]], [y], xerr=[[o["best_A_start"] - iv[0]], [iv[1] - o["best_A_start"]]], ecolor=C_NL, elinewidth=ps.LW_WHISKER, capsize=2.2, capthick=ps.LW_WHISKER, ls="none", zorder=6)
        ax.plot([o["best_A_start"]], [y], ls="none", marker="s", ms=4.6, mfc=C_NL if i == 0 else "w", mec=C_NL, mew=1.0, zorder=7)
    ax.set_xscale("log")
    ax.set_xticks([5000, 10000, 20000, 50000, 100000])
    ax.xaxis.set_major_formatter(plain)
    ax.set_yticks([y for y, _ in ylab])
    ax.set_yticklabels([lab for _, lab in ylab])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Best drainage area where the model's channels begin (m$^2$)")
    if ha is not None:
        ax.legend(loc="lower right", frameon=False, fontsize=ps.PT_TICK, handletextpad=0.5, labelspacing=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    rec["fig2"] = ps.save(fig, FIG_DIR, pdf_dir, pre + "fig2_does_the_answer_depend_on_the_inputs")
    plt.close(fig)

    # ---- figure 3
    from a17_common import hillshade
    G = c.load_grid(1)
    ny, nx = G["Z"].shape
    x0, y1 = G["x0"], G["y1"]
    poly = G["poly"] & G["domain"]
    thr = g["nonlinear"]["main"]["lowest_ladder_threshold"]
    nets = np.load(out_path("networks", "v1_dx1_main.npz"))
    net = np.unpackbits(nets[f"T{thr:g}"])[: ny * nx].reshape(ny, nx).astype(bool)
    if hz is not None:
        starts = hz["starts_v1_dx1_main"]
    else:                                                      # as a46_heads.py defines them: uppermost channel cells inside the study area
        from a32_common import channel_tops
        tops = channel_tops(net, G)
        starts = tops[poly.ravel()[tops]]
    rr, cc = np.nonzero(poly)
    r0, r1, c0, c1 = max(rr.min() - 40, 0), min(rr.max() + 40, ny), max(cc.min() - 40, 0), min(cc.max() + 40, nx)
    hs = hillshade(np.where(G["domain"], G["Z"], np.nan), 1.0)
    w = ps.W2
    asp = (r1 - r0) / (c1 - c0)
    fig = plt.figure(figsize=(w, w * asp + 1.3 * ps.CM))
    fig.suptitle("Where do the fitted channels begin?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    ax = fig.add_axes((0.01, 0.01, 0.98, (w * asp) / (w * asp + 1.3 * ps.CM) - 0.01))
    ext = (x0 + c0, x0 + c1, y1 - r1, y1 - r0)
    ax.imshow(hs[r0:r1, c0:c1], cmap="gray", vmin=0.1, vmax=1.0, extent=ext, interpolation="bilinear", zorder=0)
    from scipy.ndimage import binary_dilation
    wide = binary_dilation(net, iterations=2)[r0:r1, c0:c1]
    rgba = np.zeros(wide.shape + (4,))
    rgba[wide] = (0.0, 0.447, 0.698, 1.0)
    ax.imshow(rgba, extent=ext, interpolation="nearest", zorder=2)
    ax.contour(np.arange(c0, c1) + x0 + 0.5, y1 - np.arange(r0, r1) - 0.5, poly[r0:r1, c0:c1].astype(float), levels=[0.5], colors="k", linewidths=0.6, zorder=3)
    ax.plot(x0 + starts % nx + 0.5, y1 - starts // nx - 0.5, ls="none", marker="o", ms=3.6, mfc="#56B4E9", mec="k", mew=0.4, zorder=5, label=f"start of a fitted channel ({starts.size})")
    if hz is not None:
        ax.plot(hz["head_x"], hz["head_y"], ls="none", marker="^", ms=3.8, mfc="#E69F00", mec="k", mew=0.4, zorder=6, label="mapped head (67)")
    ax.plot([], [], color=(0.0, 0.447, 0.698), lw=1.6, label=f"fitted network (threshold {thr:,.0f} m$^2$)")
    ax.plot([], [], color="k", lw=0.6, label="study area")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    xb, yb = ext[0] + 0.04 * (ext[1] - ext[0]), ext[2] + 0.05 * (ext[3] - ext[2])
    ax.plot([xb, xb + 500], [yb, yb], color="k", lw=1.5, zorder=9)
    ax.text(xb + 250, yb + 0.015 * (ext[3] - ext[2]), "500 m", ha="center", va="bottom", fontsize=ps.PT_TICK, zorder=9)
    ax.legend(loc="upper left", frameon=True, framealpha=0.85, edgecolor="none", fontsize=ps.PT_TICK, handletextpad=0.5, labelspacing=0.3)
    rec["fig3"] = ps.save(fig, FIG_DIR, pdf_dir, pre + "fig3_where_do_the_fitted_channels_begin")
    plt.close(fig)
    _ = plain
    dump(json_ready(rec), out_path("pub", f"{pre}figs.json"))
    print(rec)


if __name__ == "__main__":
    main()
