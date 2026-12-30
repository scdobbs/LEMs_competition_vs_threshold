#!/usr/bin/env python3
"""Addendum 45: the three figures, from <run>/parta/ (partA_sc.json, blocks.npz) and <run>/partbc/ (partbc.json, arrays.npz).

  fig1_do_the_side_slopes_level_off.png          slope against distance from the divide on the Part A blocks (binned medians and
                                                 middle halves), the linear law and the fitted nonlinear law with its interval;
                                                 inset: the blocks used
  fig2_where_does_creep_meet_the_threshold.png   slope against distance: the threshold curve on the paths' median area, both creep
                                                 curves, the 67 mapped heads and the crossings
  fig3_which_rule_places_unseen_heads.png        mean error of R0 to R3 and the two creep predictions under both splits, with
                                                 95 % intervals (draws of heads, or of groups for the spatial split)
PDF and grayscale previews go to <run>/pub/.
usage: a45_figs.py
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

import a45_common as c
from a45_common import FIG_DIR, dump, json_ready, load_json, out_path

C_LIN, C_NL, C_THR = "#0072B2", "#009E73", "#D55E00"


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import a35_pubstyle as ps
    import matplotlib.pyplot as plt
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    pa = load_json(out_path("parta", "partA_sc.json"))
    Bk = np.load(out_path("parta", "blocks.npz"))
    R = load_json(out_path("partbc", "partbc.json"))
    Z = np.load(out_path("partbc", "arrays.npz"))
    rec: dict[str, Any] = {"font": font}
    sc = pa["A1"]["S_c"]
    lo, hi = pa["A1"]["interval95"]

    # ---- figure 1
    fig = plt.figure(figsize=(ps.W2, 7.6 * ps.CM))
    ax = fig.add_axes([0.075, 0.15, 0.50, 0.75])
    bins = pa["bins"]
    x = np.array([b["L_median"] for b in bins])
    q1, md, q3 = (np.array([b[k] for b in bins]) for k in ("S_q25", "S_median", "S_q75"))
    xx = np.linspace(0.0, max(x.max() * 1.05, 150.0), 400)
    ax.plot(xx, c.s_linear(xx / c.LAM), color=C_LIN, lw=1.0, ls="--", zorder=3, label="Linear creep (nothing fitted)")
    ax.fill_between(xx, c.s_nonlinear(xx / c.LAM, lo), c.s_nonlinear(xx / c.LAM, hi), color=C_NL, alpha=0.22, lw=0, zorder=2)
    ax.plot(xx, c.s_nonlinear(xx / c.LAM, sc), color=C_NL, lw=1.2, zorder=4, label=f"Nonlinear creep, S$_c$ = {sc:.2f} ({lo:.2f} to {hi:.2f})")
    ax.errorbar(x, md, yerr=[md - q1, q3 - md], ls="none", marker="D", ms=3.6, mfc="0.0", mec="w", mew=0.4, ecolor="0.0", elinewidth=ps.LW_WHISKER, capsize=ps.CAP, capthick=ps.LW_WHISKER, zorder=6,
                label=f"{pa['n_blocks']:,} side-slope blocks: median, middle half")
    ax.set_xlim(0, xx[-1])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Distance from the divide, L (m)")
    ax.set_ylabel("Slope")
    ax.legend(loc="upper right", frameon=False, handletextpad=0.5, labelspacing=0.3, bbox_to_anchor=(1.0, 1.0))
    rec["fig1_bins"] = bins
    from a17_common import hillshade
    from a24_common import load_box
    dom = load_box()
    x0, y1 = dom["x0"], dom["y1"]
    ny, nx = dom["shape"]
    keep = Bk["keep"]
    nyb, nxb = keep.shape
    bx0, by1 = float(Bk["x0"]), float(Bk["y1"])
    rr, cc = np.nonzero(Bk["inside"])
    xa, xb = bx0 + cc.min() * c.B - 30, bx0 + (cc.max() + 1) * c.B + 30
    ya, yb = by1 - (rr.max() + 1) * c.B - 30, by1 - rr.min() * c.B + 30
    axm = fig.add_axes([0.60, 0.10, 0.39, 0.80])
    hs = hillshade(np.where(dom["domain"], dom["Z"], np.nan), 1.0)
    axm.imshow(hs, cmap="gray", vmin=0.1, vmax=1.0, extent=(x0, x0 + nx, y1 - ny, y1), interpolation="bilinear", zorder=0)
    rgba = np.zeros((nyb, nxb, 4))
    rgba[keep] = matplotlib.colors.to_rgba(C_THR, 0.85)
    axm.imshow(rgba, extent=(bx0, bx0 + nxb * c.B, by1 - nyb * c.B, by1), interpolation="nearest", zorder=3)
    chan = np.zeros((nyb, nxb, 4))
    chan[Bk["chan"]] = matplotlib.colors.to_rgba("#56B4E9", 0.9)
    axm.imshow(chan, extent=(bx0, bx0 + nxb * c.B, by1 - nyb * c.B, by1), interpolation="nearest", zorder=2)
    axm.plot(Z["xy"][:, 0], Z["xy"][:, 1], ls="none", marker="o", ms=1.8, mfc="w", mec="0.0", mew=0.4, zorder=5)
    axm.set_xlim(xa, xb)
    axm.set_ylim(ya, yb)
    axm.set_aspect("equal")
    axm.set_xticks([])
    axm.set_yticks([])
    for sp in axm.spines.values():
        sp.set_visible(False)
    axm.plot([xa + 60, xa + 560], [ya + 40, ya + 40], color="0.0", lw=1.6, solid_capstyle="butt", zorder=8)
    axm.text(xa + 310, ya + 55, "500 m", fontsize=ps.PT_TICK, ha="center", va="bottom", zorder=8)
    axm.text(0.0, 1.0, "Blocks used (orange), channels (blue), mapped heads (circles)", transform=axm.transAxes, fontsize=ps.PT_TICK, ha="left", va="bottom")
    fig.text(0.012, 0.985, "Do the side slopes level off?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig1"] = ps.save(fig, FIG_DIR, pdf_dir, "fig1_do_the_side_slopes_level_off")
    plt.close(fig)

    # ---- figure 2
    fig = plt.figure(figsize=(ps.W1 * 1.35, 8.2 * ps.CM))
    ax = fig.add_axes([0.12, 0.14, 0.85, 0.76])
    C = R["heads"]["C_all_heads"]
    sg, Am, A1, A3 = Z["sg"], Z["A_med"], Z["A_q25"], Z["A_q75"]
    ok = np.isfinite(Am) & (sg > 0) & (sg <= 350)
    ax.fill_between(sg[ok], np.sqrt(C / A3[ok]), np.sqrt(C / A1[ok]), color=C_THR, alpha=0.15, lw=0, zorder=1)
    ax.plot(sg[ok], np.sqrt(C / Am[ok]), color=C_THR, lw=1.2, zorder=4, label=f"Threshold, area x slope$^2$ = {C:,.0f} m$^2$,\non the paths' median area (band: middle half)")
    xx = np.linspace(0.0, 350.0, 500)
    ax.plot(xx, c.s_linear(xx / c.LAM), color=C_LIN, lw=1.0, ls="--", zorder=3, label="Linear creep")
    ax.fill_between(xx, c.s_nonlinear(xx / c.LAM, lo), c.s_nonlinear(xx / c.LAM, hi), color=C_NL, alpha=0.22, lw=0, zorder=2)
    ax.plot(xx, c.s_nonlinear(xx / c.LAM, sc), color=C_NL, lw=1.2, zorder=4, label=f"Nonlinear creep, S$_c$ = {sc:.2f} ({lo:.2f} to {hi:.2f})")
    ax.plot(Z["H"], Z["S_h"], ls="none", marker="o", ms=3.0, mfc="w", mec="0.0", mew=0.6, zorder=6, label="Mapped channel heads (67)")
    for k, col, mk in (("CL", C_LIN, "s"), ("CN", C_NL, "D")):
        t = R["typical"][k]
        if not t["never"]:
            ax.plot([t["crossing_m"]], [t["slope_at_crossing"]], ls="none", marker=mk, ms=5.2, mfc=col, mec="0.0", mew=0.6, zorder=8)
            ax.annotate(f"{t['crossing_m']:.0f} m", (t["crossing_m"], t["slope_at_crossing"]), xytext=(6, 4) if k == "CL" else (-4, -11), textcoords="offset points", fontsize=ps.PT_TICK, color=col, zorder=9)
    hq = R["heads"]["H"]
    ax.axvline(hq["median"], color="0.6", lw=0.6, zorder=1)
    ax.text(hq["median"] + 3, 0.985, f"median mapped head, {hq['median']:.0f} m", fontsize=ps.PT_TICK, ha="left", va="top", color="0.35")
    ax.set_xlim(0, 350)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Distance from the divide (m)")
    ax.set_ylabel("Slope")
    ax.legend(loc="upper right", frameon=False, handletextpad=0.5, labelspacing=0.35, bbox_to_anchor=(1.01, 0.95))
    fig.text(0.012, 0.985, "Where does a creep-built slope meet the threshold?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig2"] = ps.save(fig, FIG_DIR, pdf_dir, "fig2_where_does_creep_meet_the_threshold")
    rec["fig2_typical"] = R["typical"]
    plt.close(fig)

    # ---- figure 3
    names = Z["names"].tolist()
    order = ["R0", "R1", "R2", "R3", "CL", "CN"]
    labels = ["R0: distance", "R1: area", "R2: area x slope$^2$\n(threshold)", "R3: K A$^m$ L / D\n(competition)", "Linear creep\nand threshold", "Nonlinear creep\nand threshold"]
    rng = np.random.default_rng(c.SEED)
    n = Z["H"].size
    hd = rng.integers(0, n, size=(c.N_COMPARE, n))
    gd = rng.integers(0, c.K_GROUPS, size=(c.N_COMPARE, c.K_GROUPS))
    gm = [np.flatnonzero(Z["group"] == g_) for g_ in range(c.K_GROUPS)]
    fig = plt.figure(figsize=(ps.W1 * 1.35, 7.4 * ps.CM))
    ax = fig.add_axes([0.30, 0.15, 0.67, 0.75])
    rec["fig3"] = {}
    for j, k in enumerate(order):
        y = len(order) - 1 - j
        for split, dy, is_open in (("main", 0.14, False), ("spatial", -0.14, True)):
            e = Z[f"{split}_e"][names.index(k)]
            bs = e[hd].mean(axis=1) if split == "main" else np.array([e[np.concatenate([gm[g_] for g_ in dr])].mean() for dr in gd])
            a, b = np.percentile(bs, [2.5, 97.5])
            col = {"R2": C_THR, "R3": "#CC79A7", "CL": C_LIN, "CN": C_NL}.get(k, "0.0")
            ax.errorbar([e.mean()], [y + dy], xerr=[[e.mean() - a], [b - e.mean()]], ls="none", ecolor=col, elinewidth=ps.LW_WHISKER, capsize=ps.CAP, capthick=ps.LW_WHISKER, zorder=4)
            ax.plot([e.mean()], [y + dy], ls="none", marker="o" if not is_open else "s", ms=4.6, mfc="w" if is_open else col, mec=col, mew=0.9, zorder=5,
                    label=("Random halves" if not is_open else "Neighboring groups left out") if j == 0 else None)
            rec["fig3"][f"{k}_{split}"] = [float(a), float(e.mean()), float(b)]
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels[::-1])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(0, None)
    ax.set_xlabel("Mean error, |ln(predicted ÷ mapped distance to the head)|")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.3, labelspacing=0.3)
    fig.text(0.012, 0.985, "Which rule best places heads it has not seen?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig3_files"] = ps.save(fig, FIG_DIR, pdf_dir, "fig3_which_rule_places_unseen_heads")
    plt.close(fig)
    dump(json_ready(rec), out_path("partbc", "figs.json"))
    print(json_ready({k: v for k, v in rec.items() if k != "fig1_bins"}), flush=True)


if __name__ == "__main__":
    main()
